from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from src.config import AppConfig
from src.faq_generator import generate_faq
from src.phase1_ocr import OCRResult, Phase1DoclingExtractor
from src.phase2_llm import Phase2LLMProcessor, Phase2Result
from src.phase3_rag import Phase3RAGManager, Phase3Result
from src.schemas import StructuredDocument
from src.sql_query_engine import SqlQueryEngine
from src.structured_extractor import StructuredExtractor
from src.table_exporter import ExtractedTable, TableExporter

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    pdf_path: Path
    phase1: OCRResult
    phase2: Phase2Result
    phase3: Phase3Result
    table_paths: dict[str, Path]
    structured_json_path: Path
    structured_data: Optional[StructuredDocument]
    faq_items: Optional[list[dict]]
    total_elapsed_seconds: float
    profile_used: str


class ExtractionPipeline:
    """Orchestrateur complet : OCR Docling -> LLM Ollama -> RAG ChromaDB + Export Excel/SQLite + Schéma Pydantic JSON."""

    def __init__(self, config: Optional[AppConfig] = None, profile_override: Optional[str] = None):
        self.config = config or AppConfig(profile_override=profile_override)
        self.phase1 = Phase1DoclingExtractor(self.config)
        self.phase2 = Phase2LLMProcessor(self.config)
        self.phase3 = Phase3RAGManager(self.config)
        self.table_exporter = TableExporter(self.config.get_path("output_tables_dir"))
        self.structured_extractor = StructuredExtractor(self.config)

    def run(
        self,
        pdf_path: Path | str,
        doc_type: str = "auto",
        model_override: Optional[str] = None,
        force_full_page_ocr: Optional[bool] = None,
        ocr_engine: Optional[str] = None,
        pipeline_engine: Optional[str] = None,
        images_scale: Optional[float] = None,
        index_in_chroma: bool = True,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> PipelineResult:
        start_total = time.time()
        pdf_path = Path(pdf_path).resolve()

        # Phase 1 : Extraction visuelle & OCR sémantique (Multi-moteur Option C : Docling / PyMuPDF4LLM / Auto)
        p1_res = self.phase1.extract_pdf(
            pdf_path=pdf_path,
            force_full_page_ocr=force_full_page_ocr,
            ocr_engine=ocr_engine,
            pipeline_engine=pipeline_engine,
            images_scale=images_scale,
            progress_callback=progress_callback,
        )

        # Phase 2 : Structuration Markdown & Fiche de Synthèse (.md + .txt) via LLM local (Ollama)
        p2_res = self.phase2.process_markdown(
            raw_markdown=p1_res.markdown_content,
            doc_stem=pdf_path.stem,
            doc_type=doc_type,
            model_override=model_override,
            progress_callback=progress_callback,
        )

        # Phase 3 : Découpage sémantique MarkdownHeaderTextSplitter & Indexation ChromaDB
        p3_res = self.phase3.ingest_markdown(
            structured_markdown=p2_res.structured_markdown,
            doc_stem=pdf_path.stem,
            doc_type=p2_res.detected_doc_type,
            index_in_chroma=index_in_chroma,
            progress_callback=progress_callback,
        )

        # Export automatique des tableaux en Excel multi-feuilles (.xlsx), SQLite (.db) et CSVs
        if progress_callback:
            progress_callback("Extraction et export automatique des tableaux en Excel (.xlsx) et SQLite...")
        extracted_tables = self.table_exporter.extract_from_markdown(p2_res.structured_markdown)
        table_paths = self.table_exporter.export_all(pdf_path.stem, extracted_tables)

        # Extraction structurée stricte selon schémas Pydantic (Option B : JSON certifié)
        if progress_callback:
            progress_callback("Extraction structurée stricte selon schéma Pydantic (JSON certifié)...")
        structured_data = self.structured_extractor.extract(
            raw_markdown=p1_res.markdown_content,
            structured_markdown=p2_res.structured_markdown,
            doc_stem=pdf_path.stem,
            doc_type=p2_res.detected_doc_type,
        )
        structured_json_path = self.structured_extractor.save_json(structured_data, pdf_path.stem)

        # Initialisation de la table relationnelle SQL (Text-to-SQL exact sans hallucination)
        sql_engine = SqlQueryEngine(self.config)
        sql_engine.ensure_master_table(pdf_path.stem)

        # Génération automatique de la FAQ Débutant ("L'Essentiel en 2 minutes")
        if progress_callback:
            progress_callback("Génération de la FAQ Débutant 'L\'Essentiel en 2 minutes'...")
        faq_items = generate_faq(pdf_path.stem, self.config)

        total_elapsed = round(time.time() - start_total, 2)
        if progress_callback:
            progress_callback(f"Pipeline terminée avec succès en {total_elapsed}s !")

        return PipelineResult(
            pdf_path=pdf_path,
            phase1=p1_res,
            phase2=p2_res,
            phase3=p3_res,
            table_paths=table_paths,
            structured_json_path=structured_json_path,
            structured_data=structured_data,
            faq_items=faq_items,
            total_elapsed_seconds=total_elapsed,
            profile_used=self.config.active_profile_key,
        )
