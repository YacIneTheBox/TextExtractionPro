from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from src.config import AppConfig, detect_gpu
from src.phase2_llm import Phase2LLMProcessor
from src.phase3_rag import Phase3RAGManager
from src.pipeline import ExtractionPipeline

st.set_page_config(
    page_title="TextExtractionPro - OCR Sémantique, Synthèse & RAG Local",
    page_icon="📄",
    layout="wide",
)


def init_state() -> None:
    if "profile_key" not in st.session_state:
        cfg = AppConfig()
        st.session_state.profile_key = cfg.active_profile_key
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "last_result" not in st.session_state:
        st.session_state.last_result = None


init_state()
config = AppConfig(profile_override=st.session_state.profile_key)
gpu_info = detect_gpu()
llm_proc = Phase2LLMProcessor(config)
rag_mgr = Phase3RAGManager(config)

# ==============================================================================
# BARRE LATÉRALE : PROFIL GPU (RTX 3070 8GB / RTX 5070 16GB) & PARAMÈTRES
# ==============================================================================
with st.sidebar:
    st.title("⚙️ Configuration Locale")

    st.subheader("🖥️ Carte Graphique & VRAM")
    if gpu_info.available:
        st.success(
            f"**{gpu_info.name}**\n\n"
            f"VRAM Totale : **{gpu_info.total_vram_mb} Mo** ({gpu_info.total_vram_gb} Go)\n\n"
            f"VRAM Libre : **{gpu_info.free_vram_mb} Mo**"
        )
    else:
        st.warning("Aucun GPU NVIDIA détecté (Exécution CPU)")

    profile_options = list(config.profiles.keys())
    profile_labels = {
        "rtx3070_8gb": "RTX 3070 (8 Go VRAM) - Actuel",
        "rtx5070_16gb": "RTX 5070 (16 Go VRAM) - Futur",
    }
    selected_profile = st.selectbox(
        "Profil Matériel",
        options=profile_options,
        index=profile_options.index(st.session_state.profile_key),
        format_func=lambda k: profile_labels.get(k, k),
        help="Le profil RTX 3070 8 Go décharge automatiquement Docling de la VRAM avant de lancer Ollama pour éviter tout dépassement mémoire.",
    )
    if selected_profile != st.session_state.profile_key:
        st.session_state.profile_key = selected_profile
        config.set_profile(selected_profile, persist=True)
        st.rerun()

    st.divider()
    st.subheader("🔍 Phase 1 : Extraction Visuelle & OCR")
    pipeline_engine = st.selectbox(
        "Moteur visuel (Option C)",
        options=["auto", "docling", "pymupdf4llm"],
        format_func=lambda x: {
            "auto": "⚡ Auto (Scan -> Docling, Numérique -> PyMuPDF)",
            "docling": "🔬 IBM Docling (TableFormer + Full Page OCR)",
            "pymupdf4llm": "🚀 PyMuPDF4LLM (Haute vitesse, 0 VRAM)",
        }[x],
        help="Le mode Auto choisit intelligemment entre IBM Docling et PyMuPDF4LLM selon que le document est un scan ou un PDF vectoriel.",
    )
    doc_type = st.selectbox(
        "Type de document",
        options=["auto", "copropriete_ag", "devis_facture", "general"],
        format_func=lambda x: {
            "auto": "Détection Automatique",
            "copropriete_ag": "PV d'AG de Copropriété",
            "devis_facture": "Devis / Facture / Tableau Financier",
            "general": "Document Général",
        }[x],
    )
    ocr_engine = st.selectbox(
        "Moteur OCR petits caractères (Docling)",
        options=["easyocr", "rapidocr"],
        index=0 if config.ocr_settings.get("ocr_engine") == "easyocr" else 1,
        help="EasyOCR est très précis sur le français et les petits caractères ; RapidOCR est plus rapide.",
    )
    images_scale = st.slider(
        "Échelle de résolution (Zoom OCR)",
        min_value=1.5,
        max_value=3.5,
        value=float(config.ocr_settings.get("images_scale", 2.5)),
        step=0.25,
        help="Augmentez à 2.5 ou 3.0 pour lire les écritures minuscules (clauses, bas de page).",
    )
    force_full_ocr = st.checkbox(
        "Forcer l'OCR pleine page (Scans images)",
        value=bool(config.ocr_settings.get("force_full_page_ocr", False)),
    )

    st.divider()
    st.subheader("🧠 Phase 2 : LLM Ollama")
    installed_models = llm_proc.list_installed_models()
    default_model = llm_proc.select_best_model()
    if installed_models:
        default_idx = installed_models.index(default_model) if default_model in installed_models else 0
        selected_model = st.selectbox("Modèle Ollama actif", options=installed_models, index=default_idx)
    else:
        selected_model = st.text_input("Modèle Ollama", value=default_model)
        st.caption("⚠️ Aucun modèle détecté. Lancez `ollama pull qwen2.5:7b-instruct`.")

    st.caption(
        f"Fenêtre de contexte : **{config.llm_settings.get('num_ctx')} tokens** | "
        f"Déchargement VRAM auto : **{'Oui' if config.unload_between_phases else 'Non'}**"
    )

# ==============================================================================
# EN-TÊTE PRINCIPAL & ONGLETS
# ==============================================================================
st.title("📄 TextExtractionPro — Pipeline OCR Sémantique, Synthèse & RAG")
st.markdown(
    "**Phase 1 :** Extraction visuelle & tableaux via **IBM Docling** &nbsp;|&nbsp; "
    "**Phase 2 :** Structuration & Synthèse via **Ollama LLM** &nbsp;|&nbsp; "
    "**Phase 3 :** Découpage Markdown & RAG via **ChromaDB**"
)

tab_extract, tab_rag, tab_library = st.tabs(
    [
        "🚀 1. Extraction & Synthèse PDF",
        "💬 2. Recherche & Questions RAG (ChromaDB)",
        "📚 3. Bibliothèque des Fichiers Générés",
    ]
)

# ==============================================================================
# ONGLET 1 : EXTRACTION & SYNTHÈSE PDF
# ==============================================================================
with tab_extract:
    col_up, col_demo = st.columns([3, 1])

    with col_up:
        uploaded_file = st.file_uploader(
            "Déposez votre fichier PDF (PV d'AG, Devis, Contrat avec petits caractères...)",
            type=["pdf"],
        )

    with col_demo:
        st.markdown("##### Pas de PDF sous la main ?")
        if st.button("🛠️ Générer un PDF de test (AG + Devis)", use_container_width=True):
            from tests.generate_sample_pdf import generate_copro_sample_pdf

            sample_path = config.get_path("input_dir") / "PV_AG_et_Devis_Copropriete_Test.pdf"
            generate_copro_sample_pdf(sample_path)
            st.success(f"PDF de test créé : `{sample_path.name}`")

    input_dir = config.get_path("input_dir")
    existing_pdfs = sorted(input_dir.glob("*.pdf"))
    selected_existing = None
    if existing_pdfs:
        selected_existing = st.selectbox(
            "Ou sélectionnez un PDF présent dans `data/input/` :",
            options=[None] + existing_pdfs,
            format_func=lambda p: "-- Choisir un fichier existant --" if p is None else f"{p.name} ({round(p.stat().st_size / 1024, 1)} Ko)",
        )

    target_pdf_path = None
    if uploaded_file is not None:
        target_pdf_path = input_dir / uploaded_file.name
        target_pdf_path.write_bytes(uploaded_file.getvalue())
    elif selected_existing is not None:
        target_pdf_path = selected_existing

    if target_pdf_path is not None:
        st.info(f"📌 Fichier prêt à être traité : **{target_pdf_path.name}**")
        if st.button("▶️ Lancer la Pipeline Complète (Phases 1, 2 & 3)", type="primary", use_container_width=True):
            status_box = st.status("Exécution de la pipeline d'extraction et de synthèse...", expanded=True)
            try:
                pipeline = ExtractionPipeline(config=config)

                def update_ui(msg: str) -> None:
                    status_box.write(f"⏳ {msg}")

                res = pipeline.run(
                    pdf_path=target_pdf_path,
                    doc_type=doc_type,
                    model_override=selected_model,
                    force_full_page_ocr=force_full_ocr,
                    ocr_engine=ocr_engine,
                    pipeline_engine=pipeline_engine,
                    images_scale=images_scale,
                    index_in_chroma=True,
                    progress_callback=update_ui,
                )
                st.session_state.last_result = res
                status_box.update(
                    label=f"✅ Traitement terminé en {res.total_elapsed_seconds}s !",
                    state="complete",
                    expanded=False,
                )
            except Exception as e:
                status_box.update(label="❌ Erreur pendant le traitement", state="error")
                st.error(f"Erreur : {e}")

    # Affichage des résultats du dernier traitement
    if st.session_state.last_result is not None:
        res = st.session_state.last_result
        st.divider()
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Pages extraites (Phase 1)", f"{res.phase1.num_pages} page(s)", f"{res.phase1.elapsed_seconds}s")
        m2.metric("Tableaux financiers détectés", f"{res.phase1.num_tables} tableau(x)")
        m3.metric("Modèle LLM (Phase 2)", res.phase2.model_used, f"{res.phase2.elapsed_seconds}s")
        m4.metric("Chunks RAG créés (Phase 3)", f"{res.phase3.num_chunks} chunks", f"Type: {res.phase2.detected_doc_type}")

        sub_faq, sub_sum, sub_struct, sub_json, sub_tables, sub_raw, sub_chunks = st.tabs(
            [
                "💡 L'Essentiel en 2 min (FAQ Débutant)",
                "📋 Fiche de Synthèse (.md / .txt)",
                "🏛️ Markdown Structuré (Phase 2)",
                "🏷️ Données Typées JSON (Pydantic)",
                "📊 Tableaux Financiers & Votes (Excel / SQLite)",
                "🔬 Markdown Brut OCR (Phase 1)",
                "🧩 Découpage Chunks RAG (Phase 3)",
            ]
        )

        with sub_faq:
            faq_items = getattr(res, "faq_items", None)
            if not faq_items:
                faq_file = config.get_path("output_summary_dir") / f"{res.pdf_path.stem}_faq.json"
                if faq_file.exists():
                    faq_items = json.loads(faq_file.read_text(encoding="utf-8"))

            if faq_items:
                st.markdown("### 💡 L'Essentiel en 2 minutes — Questions & Réponses Vulgarisées")
                st.caption("Comprenez les décisions majeures, les travaux et le budget sans jargon technique.")
                for item in faq_items:
                    with st.expander(f"{item.get('icon', '❓')} **{item['question']}**", expanded=True):
                        st.markdown(item["answer"])
            else:
                st.info("Aucune FAQ disponible pour ce document.")

        with sub_sum:
            dl1, dl2 = st.columns(2)
            dl1.download_button(
                "⬇️ Télécharger la Synthèse (.md)",
                data=res.phase2.executive_summary,
                file_name=res.phase2.summary_md_path.name,
                mime="text/markdown",
                use_container_width=True,
            )
            dl2.download_button(
                "⬇️ Télécharger la Synthèse (.txt)",
                data=res.phase2.summary_txt_path.read_text(encoding="utf-8"),
                file_name=res.phase2.summary_txt_path.name,
                mime="text/plain",
                use_container_width=True,
            )
            st.markdown(res.phase2.executive_summary)

        with sub_struct:
            st.download_button(
                "⬇️ Télécharger le Markdown Structuré (.md)",
                data=res.phase2.structured_markdown,
                file_name=res.phase2.structured_md_path.name,
                mime="text/markdown",
            )
            st.markdown(res.phase2.structured_markdown)

        with sub_json:
            json_p = getattr(res, "structured_json_path", None)
            if json_p and Path(json_p).exists():
                json_text = Path(json_p).read_text(encoding="utf-8")
                st.download_button(
                    "⬇️ Télécharger le JSON Certifié Pydantic (.json)",
                    data=json_text,
                    file_name=Path(json_p).name,
                    mime="application/json",
                    use_container_width=True,
                )
                try:
                    parsed_json = json.loads(json_text)
                    doc_type_extracted = parsed_json.get("type_document")
                    if doc_type_extracted == "copropriete_ag":
                        col_j1, col_j2, col_j3, col_j4 = st.columns(4)
                        col_j1.metric("Copropriété", str(parsed_json.get("nom_copropriete") or "Non spécifié")[:25])
                        col_j2.metric("Date de l'AG", str(parsed_json.get("date_ag") or "Non spécifiée"))
                        col_j3.metric("Syndic", str(parsed_json.get("syndic") or "Non spécifié"))
                        col_j4.metric(
                            "Total Budget / Travaux Votés",
                            f"{parsed_json.get('total_budget_ou_travaux_votes_ttc', 0):,.2f} €",
                        )
                        st.markdown("##### 🏛️ Liste Typée Pydantic des Résolutions")
                        res_list = parsed_json.get("resolutions", [])
                        if res_list:
                            import pandas as pd
                            df_res = pd.DataFrame(res_list)
                            display_cols = [c for c in ["numero", "titre", "statut", "majorite", "votes_pour", "votes_contre", "abstentions", "montant_vote_ttc"] if c in df_res.columns]
                            st.dataframe(df_res[display_cols], use_container_width=True)
                    st.markdown("##### 📄 Contenu JSON Validé")
                    st.json(parsed_json)
                except Exception as e:
                    st.code(json_text, language="json")
            else:
                st.info("Aucun JSON structuré disponible.")

        with sub_tables:
            tbl_paths = getattr(res, "table_paths", {}) or {}
            excel_p = tbl_paths.get("excel")
            sqlite_p = tbl_paths.get("sqlite") or tbl_paths.get("db")

            if excel_p and Path(excel_p).exists():
                st.markdown("#### 📊 Export automatique des tableaux financiers et votes")
                st.caption("Chaque tableau détecté est typé et exporté en onglet Excel, table SQLite et fichier CSV.")
                col_ex1, col_ex2 = st.columns(2)
                with col_ex1:
                    with open(excel_p, "rb") as f:
                        st.download_button(
                            "⬇️ Télécharger le classeur Excel (.xlsx)",
                            data=f.read(),
                            file_name=Path(excel_p).name,
                            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                            use_container_width=True,
                        )
                with col_ex2:
                    if sqlite_p and Path(sqlite_p).exists():
                        with open(sqlite_p, "rb") as f:
                            st.download_button(
                                "⬇️ Télécharger la base SQLite (.db)",
                                data=f.read(),
                                file_name=Path(sqlite_p).name,
                                mime="application/x-sqlite3",
                                use_container_width=True,
                            )
                st.info(f"📁 Fichiers exportés dans : `{Path(excel_p).parent}`")
            else:
                st.info("Aucun tableau financier ou de vote extrait dans ce document.")

        with sub_raw:
            st.download_button(
                "⬇️ Télécharger le Markdown Brut Docling (.md)",
                data=res.phase1.markdown_content,
                file_name=res.phase1.raw_markdown_path.name,
                mime="text/markdown",
            )
            st.text_area("Sortie brute Docling", value=res.phase1.markdown_content, height=450)

        with sub_chunks:
            st.download_button(
                "⬇️ Télécharger les Chunks RAG (.json)",
                data=res.phase3.chunks_json_path.read_text(encoding="utf-8"),
                file_name=res.phase3.chunks_json_path.name,
                mime="application/json",
            )
            for c in res.phase3.chunks:
                with st.expander(f"Chunk `{c.chunk_id}` — Section : **{c.section_title}** ({len(c.content)} car.)"):
                    st.json(c.metadata)
                    st.markdown(c.content)

# ==============================================================================
# ONGLET 2 : RECHERCHE & QUESTIONS RAG (CHROMADB)
# ==============================================================================
with tab_rag:
    indexed_docs = rag_mgr.list_indexed_documents()
    col_f1, col_f2 = st.columns([2, 1])
    with col_f1:
        filter_doc = st.selectbox(
            "Filtrer la recherche sur un document spécifique :",
            options=["Tous les documents"] + indexed_docs,
        )
    with col_f2:
        top_k = st.slider("Nombre d'extraits (Chunks) à consulter", min_value=2, max_value=10, value=5)

    if not indexed_docs:
        st.info("Aucun document n'est encore indexé dans ChromaDB. Traitez un PDF dans l'onglet 1 pour activer le RAG.")
    else:
        doc_filter_val = None if filter_doc == "Tous les documents" else filter_doc

        # Suggestions FAQ Débutant rapides ("L'Essentiel en 2 minutes")
        target_doc = doc_filter_val or (indexed_docs[0] if len(indexed_docs) == 1 else None)
        suggested_faq = None
        if target_doc:
            faq_path = config.get_path("output_summary_dir") / f"{target_doc}_faq.json"
            if faq_path.exists():
                try:
                    suggested_faq = json.loads(faq_path.read_text(encoding="utf-8"))
                except Exception:
                    pass

        if suggested_faq:
            st.markdown("💡 **Questions rapides suggérées (L'Essentiel en 2 minutes) :**")
            cols = st.columns(min(len(suggested_faq), 4))
            for i, item in enumerate(suggested_faq[:4]):
                with cols[i]:
                    if st.button(f"{item.get('icon', '❓')} {item['question']}", key=f"faq_btn_{i}", use_container_width=True):
                        st.session_state.pending_question = item["question"]
                        st.rerun()

        chat_input_val = st.chat_input("Posez une question en langage simple ou technique (ex: Quels sont les travaux sur le toit ? Total des budgets votés ?)")
        active_question = chat_input_val
        if "pending_question" in st.session_state and st.session_state.pending_question:
            active_question = st.session_state.pending_question
            del st.session_state.pending_question

        if active_question:
            st.session_state.chat_history.append({"role": "user", "content": active_question})
            with st.spinner(f"Recherche et analyse via {selected_model}..."):
                ans = rag_mgr.ask(
                    question=active_question,
                    top_k=top_k,
                    filter_doc=doc_filter_val,
                    model_override=selected_model,
                )
                st.session_state.chat_history.append(
                    {
                        "role": "assistant",
                        "content": ans["answer"],
                        "sources": ans.get("sources", []),
                        "model": ans.get("model", "unknown"),
                        "confidence_badge": ans.get("confidence_badge"),
                        "confidence_score": ans.get("confidence_score"),
                        "is_sql": ans.get("is_sql", False),
                        "sql_query": ans.get("sql_query"),
                        "concepts": ans.get("concepts", []),
                    }
                )

        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                if msg["role"] == "assistant":
                    badge = msg.get("confidence_badge")
                    if badge:
                        st.markdown(f"**Indicateur de fiabilité :** {badge}")
                    if msg.get("is_sql") and msg.get("sql_query"):
                        st.info(f"🔢 **Calcul exact Text-to-SQL exécuté sur SQLite :** `{msg.get('sql_query')}`")
                    if msg.get("concepts"):
                        st.caption(f"🏷️ Thèmes & concepts traduits : {', '.join(msg.get('concepts'))}")

                st.markdown(msg["content"])
                if msg.get("sources"):
                    with st.expander(f"📚 Voir les {len(msg['sources'])} extraits sources (Chunks Markdown)"):
                        for s in msg["sources"]:
                            meta = s["metadata"]
                            score_label = f"**Score RAG :** `{s.get('score')}`"
                            if s.get("ce_score") is not None:
                                score_label += f" | **Cross-Encoder :** `{s.get('ce_score')}`"
                            if s.get("vec_score") is not None:
                                score_label += f" | **Vecteur :** `{s.get('vec_score')}`"

                            st.markdown(
                                f"**Document :** `{meta.get('doc_name')}` | **Section :** `{meta.get('section')}` | {score_label}"
                            )
                            st.markdown(s["content"])
                            st.divider()

# ==============================================================================
# ONGLET 3 : BIBLIOTHÈQUE DES FICHIERS GÉNÉRÉS
# ==============================================================================
with tab_library:
    st.subheader("📂 Synthèses, Documents Structurés & Tableaux sur le disque")
    sum_files = sorted(config.get_path("output_summary_dir").glob("*_synthese.md"))
    if not sum_files:
        st.caption("Aucune synthèse générée pour le moment.")
    else:
        chosen_sum = st.selectbox(
            "Sélectionnez un document traité :",
            options=sum_files,
            format_func=lambda p: p.name.replace("_synthese.md", ""),
        )
        if chosen_sum:
            stem = chosen_sum.name.replace("_synthese.md", "")
            txt_file = config.get_path("output_summary_dir") / f"{stem}_synthese.txt"
            struct_file = config.get_path("output_structured_md_dir") / f"{stem}_structured.md"
            raw_file = config.get_path("output_raw_md_dir") / f"{stem}_raw.md"
            chunks_file = config.get_path("output_chunks_dir") / f"{stem}_chunks.json"
            excel_file = config.get_path("output_tables_dir") / f"{stem}_tableaux.xlsx"
            sqlite_file = config.get_path("output_tables_dir") / f"{stem}_tables.db"
            json_file = config.get_path("output_json_dir") / f"{stem}_structured.json"
            faq_file = config.get_path("output_summary_dir") / f"{stem}_faq.json"

            if excel_file.exists() or sqlite_file.exists() or json_file.exists() or faq_file.exists():
                st.markdown("#### 📊 Exports Typés & Tableaux (Pydantic / Excel / SQLite / FAQ)")
                col_tab1, col_tab2, col_tab3, col_tab4 = st.columns(4)
                with col_tab1:
                    if json_file.exists():
                        st.download_button(
                            "⬇️ Télécharger JSON Pydantic",
                            data=json_file.read_text(encoding="utf-8"),
                            file_name=json_file.name,
                            mime="application/json",
                            use_container_width=True,
                        )
                with col_tab2:
                    if excel_file.exists():
                        with open(excel_file, "rb") as f:
                            st.download_button(
                                "⬇️ Télécharger Excel (.xlsx)",
                                data=f.read(),
                                file_name=excel_file.name,
                                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                use_container_width=True,
                            )
                with col_tab3:
                    if sqlite_file.exists():
                        with open(sqlite_file, "rb") as f:
                            st.download_button(
                                "⬇️ Télécharger SQLite (.db)",
                                data=f.read(),
                                file_name=sqlite_file.name,
                                mime="application/x-sqlite3",
                                use_container_width=True,
                            )
                with col_tab4:
                    if faq_file.exists():
                        st.download_button(
                            "⬇️ Télécharger FAQ (.json)",
                            data=faq_file.read_text(encoding="utf-8"),
                            file_name=faq_file.name,
                            mime="application/json",
                            use_container_width=True,
                        )
                st.divider()

            c1, c2 = st.columns(2)
            with c1:
                st.markdown("#### 📋 Synthèse Exécutive")
                if txt_file.exists():
                    st.download_button(
                        "⬇️ Télécharger .txt",
                        data=txt_file.read_text(encoding="utf-8"),
                        file_name=txt_file.name,
                    )
                st.markdown(chosen_sum.read_text(encoding="utf-8"))
            with c2:
                st.markdown("#### 🏛️ Document Structuré (Prêt pour RAG)")
                if struct_file.exists():
                    st.download_button(
                        "⬇️ Télécharger Structuré .md",
                        data=struct_file.read_text(encoding="utf-8"),
                        file_name=struct_file.name,
                    )
                    st.markdown(struct_file.read_text(encoding="utf-8"))
