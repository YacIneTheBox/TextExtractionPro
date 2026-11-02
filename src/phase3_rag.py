from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

from src.config import AppConfig
from src.phase2_llm import Phase2LLMProcessor

logger = logging.getLogger(__name__)


@dataclass
class RAGChunk:
    chunk_id: str
    doc_name: str
    section_title: str
    content: str
    metadata: Dict[str, Any]


@dataclass
class Phase3Result:
    chunks_json_path: Path
    num_chunks: int
    chunks: List[RAGChunk]
    indexed_in_chromadb: bool
    elapsed_seconds: float


class Phase3RAGManager:
    """
    Phase 3 : Découpage sémantique par balises Markdown (MarkdownHeaderTextSplitter),
    export JSON et indexation dans ChromaDB local avec embeddings multilingues français,
    re-ranking Cross-Encoder et moteur de Q&A RAG haute précision.
    """

    def __init__(self, config: AppConfig):
        self.config = config
        self._chroma_client: Any = None
        self._collection: Any = None
        self._embedding_fn: Any = None
        self._reranker: Any = None

    def _get_embedding_function(self) -> Any:
        if self._embedding_fn is not None:
            return self._embedding_fn
        try:
            from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

            model_name = self.config.rag_settings.get(
                "embedding_model",
                "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            )
            # Exécution sur CPU pour laisser 100% de la VRAM (8 Go) à Ollama et Docling
            self._embedding_fn = SentenceTransformerEmbeddingFunction(
                model_name=model_name,
                device="cpu",
            )
            return self._embedding_fn
        except Exception as e:
            logger.warning(
                f"Impossible d'initialiser SentenceTransformerEmbeddingFunction ({e}), repli sur embeddings par défaut."
            )
            return None

    def _get_reranker(self) -> Any:
        if self._reranker is not None:
            return self._reranker
        if not self.config.rag_settings.get("use_reranker", True):
            return None
        try:
            from sentence_transformers import CrossEncoder

            reranker_model = self.config.rag_settings.get(
                "reranker_model",
                "corrius/cross-encoder-mmarco-mMiniLMv2-L12-H384-v1",
            )
            # Exécution sur CPU (ultra rapide, ~150ms pour 20 paires, 0 Mo VRAM consommés)
            self._reranker = CrossEncoder(reranker_model, device="cpu")
            return self._reranker
        except Exception as e:
            logger.warning(f"Impossible de charger CrossEncoder ({e}) : repli sans reranker.")
            return None

    def _get_collection(self) -> Any:
        if self._collection is not None:
            return self._collection

        import chromadb

        db_path = str(self.config.get_path("chromadb_dir"))
        self._chroma_client = chromadb.PersistentClient(path=db_path)
        col_name = self.config.rag_settings.get("collection_name", "documents_copro_rag_v2")
        emb_fn = self._get_embedding_function()

        kwargs: Dict[str, Any] = {
            "name": col_name,
            "metadata": {"hnsw:space": "cosine"},
        }
        if emb_fn is not None:
            kwargs["embedding_function"] = emb_fn

        try:
            self._collection = self._chroma_client.get_or_create_collection(**kwargs)
        except ValueError as e:
            if "conflict" in str(e).lower() or "already exists" in str(e).lower():
                logger.info(
                    f"Recréation de la collection '{col_name}' pour appliquer le modèle d'embeddings multilingue..."
                )
                try:
                    self._chroma_client.delete_collection(col_name)
                except Exception:
                    pass
                self._collection = self._chroma_client.create_collection(**kwargs)
            else:
                raise
        return self._collection

    def count(self) -> int:
        """Retourne le nombre total de chunks indexés dans la collection courante."""
        try:
            return self._get_collection().count()
        except Exception:
            return 0

    def delete_document(self, doc_name: str) -> None:
        """Supprime tous les chunks associés à un document."""
        try:
            col = self._get_collection()
            col.delete(where={"doc_name": doc_name})
        except Exception as e:
            logger.warning(f"Erreur lors de la suppression de {doc_name} : {e}")

    def split_structured_markdown(
        self,
        structured_markdown: str,
        doc_name: str,
        doc_type: str = "general",
    ) -> List[RAGChunk]:
        """
        Découpe le Markdown structuré en se basant sur les titres ## générés en Phase 2.
        Chaque chunk représente une entité logique complète (une résolution d'AG entière ou un poste de devis complet).
        """
        rag_cfg = self.config.rag_settings
        headers_cfg = rag_cfg.get(
            "headers_to_split_on",
            [["#", "Document"], ["##", "Section"], ["###", "Sous_Section"]],
        )
        headers_to_split_on = [(h[0], h[1]) for h in headers_cfg]

        md_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=headers_to_split_on,
            strip_headers=False,
        )
        header_docs = md_splitter.split_text(structured_markdown)

        max_chunk_size = int(rag_cfg.get("max_chunk_size", 3500))
        chunk_overlap = int(rag_cfg.get("chunk_overlap", 250))

        secondary_splitter = RecursiveCharacterTextSplitter(
            chunk_size=max_chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
        )

        rag_chunks: List[RAGChunk] = []
        idx = 0
        for d in header_docs:
            meta = dict(d.metadata)
            section_title = (
                meta.get("Section")
                or meta.get("Sous_Section")
                or meta.get("Document")
                or "Section Générale"
            )
            text = d.page_content.strip()
            if not text:
                continue

            # Si une section dépasse la taille max, on la sous-découpe tout en rappelant le titre de la section
            if len(text) > max_chunk_size:
                sub_texts = secondary_splitter.split_text(text)
            else:
                sub_texts = [text]

            for sub_idx, sub_text in enumerate(sub_texts):
                idx += 1
                # On s'assure que le titre de la section/résolution figure bien en tête du chunk
                if section_title not in sub_text[:200]:
                    enriched_content = f"## {section_title}\n\n{sub_text}"
                else:
                    enriched_content = sub_text

                chunk_id = f"{doc_name}_chunk_{idx:04d}"
                chunk_meta = {
                    "doc_name": doc_name,
                    "doc_type": doc_type,
                    "section": str(section_title),
                    "sub_part": sub_idx + 1,
                    "char_count": len(enriched_content),
                }
                m_res = re.search(r"\[(?:Résolution|Point d'information)\s+(\d+)\]", str(section_title), flags=re.I)
                if m_res:
                    chunk_meta["res_num"] = str(m_res.group(1))

                for k, v in meta.items():
                    chunk_meta[str(k)] = str(v)

                rag_chunks.append(
                    RAGChunk(
                        chunk_id=chunk_id,
                        doc_name=doc_name,
                        section_title=str(section_title),
                        content=enriched_content,
                        metadata=chunk_meta,
                    )
                )

        return rag_chunks

    def ingest_markdown(
        self,
        structured_markdown: str,
        doc_stem: str,
        doc_type: str = "general",
        index_in_chroma: bool = True,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> Phase3Result:
        start_time = time.time()

        if progress_callback:
            progress_callback("Phase 3 (RAG) : Découpage sémantique par résolutions / sections Markdown...")

        chunks = self.split_structured_markdown(
            structured_markdown=structured_markdown,
            doc_name=doc_stem,
            doc_type=doc_type,
        )

        # Si une fiche de synthèse existe, on l'indexe en chunk_0000 pour répondre aux questions d'ensemble
        sum_file = self.config.get_path("output_summary_dir") / f"{doc_stem}_synthese.md"
        if sum_file.exists():
            sum_text = sum_file.read_text(encoding="utf-8")
            summary_chunk = RAGChunk(
                chunk_id=f"{doc_stem}_chunk_0000_synthese",
                doc_name=doc_stem,
                section_title="[Synthèse Exécutive] - Tableau Récapitulatif Officiel des Résolutions",
                content=f"## [Synthèse Exécutive] - Tableau Récapitulatif Officiel des Résolutions\n\n{sum_text[:4500]}",
                metadata={
                    "doc_name": doc_stem,
                    "doc_type": doc_type,
                    "section": "[Synthèse Exécutive] - Tableau Récapitulatif Officiel des Résolutions",
                    "is_summary": "true",
                    "char_count": min(len(sum_text), 4500),
                },
            )
            chunks.insert(0, summary_chunk)

        # Export JSON des chunks
        chunks_dir = self.config.get_path("output_chunks_dir")
        chunks_json_path = chunks_dir / f"{doc_stem}_chunks.json"
        serializable = [asdict(c) for c in chunks]
        chunks_json_path.write_text(
            json.dumps(serializable, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        indexed = False
        if index_in_chroma and chunks:
            if progress_callback:
                progress_callback(
                    f"Phase 3 (RAG) : Indexation de {len(chunks)} chunks sémantiques dans ChromaDB..."
                )
            collection = self._get_collection()
            try:
                collection.delete(where={"doc_name": doc_stem})
            except Exception:
                pass

            collection.upsert(
                ids=[c.chunk_id for c in chunks],
                documents=[c.content for c in chunks],
                metadatas=[c.metadata for c in chunks],
            )
            indexed = True

        elapsed = round(time.time() - start_time, 2)
        logger.info(
            f"Phase 3 terminée pour {doc_stem} : {len(chunks)} chunks créés en {elapsed}s (ChromaDB={indexed})."
        )

        return Phase3Result(
            chunks_json_path=chunks_json_path,
            num_chunks=len(chunks),
            chunks=chunks,
            indexed_in_chromadb=indexed,
            elapsed_seconds=elapsed,
        )

    def list_indexed_documents(self) -> List[str]:
        """Retourne la liste des noms de documents présents dans ChromaDB."""
        try:
            collection = self._get_collection()
            data = collection.get(include=["metadatas"])
            metadatas = data.get("metadatas") or []
            docs = sorted({m.get("doc_name", "") for m in metadatas if m and m.get("doc_name")})
            return docs
        except Exception:
            return []

    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        filter_doc: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Recherche hybride intelligente (ChromaDB + injection ciblée des résolutions demandées + re-ranking lexical français).
        Garantit que si l'utilisateur demande la "Résolution 7", le chunk de la Résolution 7 est systématiquement récupéré et placé en tête.
        """
        import re

        collection = self._get_collection()
        total_count = collection.count()
        if total_count == 0:
            return []

        k = min(int(top_k or self.config.rag_settings.get("top_k_retrieval", 5)), total_count)
        where_clause = {"doc_name": filter_doc} if filter_doc else None

        # 1. Détection des résolutions ou points d'information explicitement visés dans la question
        target_nums = [
            int(m)
            for m in re.findall(
                r"\b(?:r[ée]solution|point\s+d['’]information|rés|res)\s*(?:n[°o\.]?\s*)?(\d+)\b",
                query,
                flags=re.IGNORECASE,
            )
        ]
        if not target_nums:
            target_nums = [
                int(m)
                for m in re.findall(r"\b(?:n°|no|num[ée]ro)\s*(\d+)\b", query, flags=re.IGNORECASE)
            ]

        # Détection des requêtes globales / d'ensemble
        overview_keywords = [
            "quelles", "quels", "liste", "toutes", "resume", "résumé", "synthese", "synthèse",
            "ordre du jour", "recapitulatif", "récapitulatif", "tableau", "bilan",
        ]
        is_overview = any(kw in query.lower() for kw in overview_keywords)

        # 2. Recherche vectorielle candidate
        candidate_k = min(max(k * 4, 25), total_count)
        res = collection.query(
            query_texts=[query],
            n_results=candidate_k,
            where=where_clause,
            include=["documents", "metadatas", "distances"],
        )

        docs = list((res.get("documents") or [[]])[0])
        metas = list((res.get("metadatas") or [[]])[0])
        dists = list((res.get("distances") or [[]])[0])
        ids = list((res.get("ids") or [[]])[0])

        existing_ids = set(ids)

        # 3. Injection garantie des résolutions ciblées si omises par la recherche vectorielle pure
        if target_nums or is_overview:
            all_pool = collection.get(where=where_clause, include=["documents", "metadatas"])
            all_ids = all_pool.get("ids") or []
            all_docs = all_pool.get("documents") or []
            all_metas = all_pool.get("metadatas") or []

            for cid, cdoc, cmeta in zip(all_ids, all_docs, all_metas):
                sec = cmeta.get("section", "")
                should_inject = False

                if target_nums:
                    for t_num in target_nums:
                        if (
                            f"[résolution {t_num}]" in sec.lower()
                            or f"résolution {t_num}" in sec.lower()
                            or cmeta.get("res_num") == str(t_num)
                        ):
                            should_inject = True
                            break

                if is_overview and cmeta.get("is_summary") == "true":
                    should_inject = True

                if should_inject and cid not in existing_ids:
                    ids.append(cid)
                    docs.append(cdoc)
                    metas.append(cmeta)
                    dists.append(0.3)  # distance arbitraire moyenne
                    existing_ids.add(cid)

        # 4. Re-ranking sémantique Cross-Encoder multilingue (si activé)
        reranker = self._get_reranker()
        ce_scores_dict: Dict[str, float] = {}
        if reranker is not None and docs:
            try:
                pairs = [[query, doc_text[:1200]] for doc_text in docs]
                raw_scores = reranker.predict(pairs)
                for cid, raw_score in zip(ids, raw_scores):
                    # Sigmoïde pour ramener les logits Cross-Encoder vers l'intervalle [0, 1]
                    norm_score = 1.0 / (1.0 + math.exp(-float(raw_score)))
                    ce_scores_dict[cid] = round(norm_score, 4)
            except Exception as e:
                logger.warning(f"Erreur lors du calcul CrossEncoder : {e}")

        # 5. Mots-clés lexicaux (conserve les chiffres et termes importants)
        stopwords = {
            "le", "la", "les", "un", "une", "des", "du", "de", "d", "et", "ou", "est", "sont",
            "quel", "quelle", "quels", "quelles", "dans", "sur", "pour", "par", "avec", "aux",
            "au", "ce", "ces", "cette", "ete", "été", "elle", "il", "on", "qui", "que", "quoi",
            "donne", "moi", "infos", "info", "sur", "c",
        }
        query_tokens = [
            tok
            for tok in re.findall(r"[a-zA-ZÀ-ÿ0-9]+", query.lower())
            if (tok.isdigit() or len(tok) >= 2) and tok not in stopwords
        ]

        # Détection des requêtes à caractère financier / chiffres
        fin_keywords = [
            "prix", "montant", "budget", "devis", "coût", "cout", "total", "tableau",
            "tableaux", "chiffre", "facture", "tva", "ttc", "ht", "tantieme", "tantième",
        ]
        is_fin_query = any(kw in query.lower() for kw in fin_keywords)

        hits = []
        for cid, doc_text, meta, dist in zip(ids, docs, metas, dists):
            vec_score = (1.0 - float(dist)) if dist is not None else 0.0
            sec_title = meta.get("section", "").lower()
            haystack = f"{sec_title} {doc_text}".lower()

            if query_tokens:
                matched = sum(1 for tok in query_tokens if tok in haystack)
                lex_score = matched / len(query_tokens)
            else:
                lex_score = 0.0

            # Boost ciblé : si l'utilisateur demande explicitement la résolution X
            res_boost = 0.0
            if target_nums:
                for t_num in target_nums:
                    if f"[résolution {t_num}]" in sec_title or f"résolution {t_num}" in sec_title or meta.get("res_num") == str(t_num):
                        res_boost += 2.0
                    else:
                        other_m = re.search(r"\[résolution\s+(\d+)\]", sec_title)
                        if other_m and int(other_m.group(1)) != t_num:
                            res_boost -= 0.5

            summary_boost = 1.5 if (is_overview and meta.get("is_summary") == "true") else 0.0
            table_boost = 0.4 if (is_fin_query and ("|" in doc_text or "€" in doc_text)) else 0.0

            ce_score = ce_scores_dict.get(cid)
            if ce_score is not None:
                base_score = 0.5 * ce_score + 0.3 * vec_score + 0.2 * lex_score
            else:
                base_score = 0.6 * vec_score + 0.4 * lex_score

            final_score = round(base_score + res_boost + summary_boost + table_boost, 4)
            hits.append(
                {
                    "chunk_id": cid,
                    "content": doc_text,
                    "metadata": meta,
                    "score": final_score,
                    "vec_score": round(vec_score, 4),
                    "lex_score": round(lex_score, 4),
                    "ce_score": ce_score,
                }
            )

        hits.sort(key=lambda x: x["score"], reverse=True)
        return hits[:k]

    def ask(
        self,
        question: str,
        top_k: Optional[int] = None,
        filter_doc: Optional[str] = None,
        model_override: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Interroge la base RAG locale et génère une réponse sourcée via Ollama."""
        hits = self.search(query=question, top_k=top_k, filter_doc=filter_doc)
        if not hits:
            return {
                "answer": "Aucun document n'est encore indexé dans la base RAG ou aucun passage pertinent n'a été trouvé.",
                "sources": [],
                "model": "none",
            }

        context_blocks = []
        for i, h in enumerate(hits, start=1):
            meta = h["metadata"]
            source_label = f"[Source {i} | Document: {meta.get('doc_name')} | Section: {meta.get('section')}]"
            context_blocks.append(f"{source_label}\n{h['content']}")

        context_str = "\n\n---\n\n".join(context_blocks)

        llm = Phase2LLMProcessor(self.config)
        model = llm.select_best_model(model_override)

        system_prompt = (
            "Tu es un assistant expert en analyse de documents (copropriété, PV d'AG, devis financiers, contrats).\n"
            "Réponds à la question de l'utilisateur UNIQUEMENT à partir des extraits de documents fournis ci-dessous.\n"
            "Cite systématiquement la résolution ou la section source (ex: [Résolution X] ou [Poste Y]) et donne les montants exacts.\n"
            "Si l'information ne figure pas dans les extraits, indique-le clairement sans inventer."
        )
        user_prompt = f"EXTRAITS DU DOCUMENT :\n\n{context_str}\n\nQUESTION : {question}"

        answer = llm._call_ollama(model=model, system_prompt=system_prompt, user_content=user_prompt)
        return {
            "answer": answer,
            "sources": hits,
            "model": model,
        }
