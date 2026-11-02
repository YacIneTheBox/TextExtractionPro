from __future__ import annotations

import logging
import re
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from src.config import AppConfig
from src.vram_manager import clear_torch_vram, unload_ollama_models

logger = logging.getLogger(__name__)


@dataclass
class OCRResult:
    pdf_path: Path
    raw_markdown_path: Path
    markdown_content: str
    num_pages: int
    num_tables: int
    elapsed_seconds: float
    tables_preview: List[str] = field(default_factory=list)


def _strip_accents(s: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn"
    )


def _format_vote_table_row(cells: List[str]) -> Optional[str]:
    """
    Reconnaît et nettoie les lignes des tableaux de vote de PV d'AG (type Nexity/Foncia)
    à 5 ou 6 colonnes : [Catégorie | Nb copropriétaires | Nb voix | 'voix /' | '100000' | 'voix']
    afin d'éviter que le LLM ne confonde '/ 100000 voix' avec 100 000 voix contre quand les cellules sont vides.
    """
    if len(cells) < 5:
        return None

    joined_tail = " ".join(cells[3:]).lower()
    if "voix" not in joined_tail or not re.search(r"1[0o]{4,5}", joined_tail):
        return None

    label = cells[0].strip()
    nb_copro = cells[1].strip()
    nb_voix = cells[2].strip()

    # Correction de '1oo000' ou 'TOOOOO' en '100000'
    total_match = re.search(r"\b1[0oO]{4,5}\b", joined_tail)
    total_tantiemes = "100000" if total_match else "100000"

    if not nb_copro and not nb_voix:
        return f"| {label} | 0 copropriétaire | 0 / {total_tantiemes} voix |"
    if not nb_copro and nb_voix:
        return f"| {label} | - | {nb_voix} / {total_tantiemes} voix |"
    if nb_copro and not nb_voix:
        return f"| {label} | {nb_copro} copropriétaire(s) | 0 / {total_tantiemes} voix |"
    return f"| {label} | {nb_copro} copropriétaire(s) | {nb_voix} / {total_tantiemes} voix |"


def clean_docling_raw_markdown(md_text: str) -> str:
    """
    Nettoie de manière déterministe les artefacts de Docling sur les PDF scannés :
    1. Déduplique les cellules fusionnées répétées N fois sur une même ligne de tableau Markdown.
    2. Clarifie les lignes de tableaux de vote (évite la confusion sur les lignes vides '0 voix / 100000').
    3. Supprime les balises <!-- image --> et pieds de page répétitifs (Paraphes, etc.).
    4. Normalise les numéros de résolution mal lus par l'OCR ("Résolution n%14", "RESOLUTION N' 8", "RESOLUTION 10")
       et rétablit les numéros manquants grâce à l'Ordre du Jour (ex: Résolution N° 3).
    """
    cleaned_lines: List[str] = []

    for line in md_text.splitlines():
        stripped = line.strip()

        # 1. Supprimer les balises d'image vides et mentions de paraphes/pieds de page isolées
        if stripped == "<!-- image -->":
            continue
        if re.match(r"^(Paraphes\s*)+$", stripped, flags=re.IGNORECASE):
            continue
        if re.match(
            r"^Proc[èe]s-verbal\s+conforme\s+[àa]\s+l['’]?original",
            stripped,
            flags=re.IGNORECASE,
        ):
            continue
        if stripped in ("PV AG AGATE", "nexity fr"):
            continue

        # 2. Nettoyer et dédupliquer les tableaux Markdown
        if stripped.startswith("|") and stripped.endswith("|"):
            if re.match(r"^\|[\s\-:|]+\|$", stripped):
                # Adapter le séparateur de colonnes si on réduit à 3 colonnes ou garder tel quel
                cleaned_lines.append(line)
                continue

            cells = [c.strip() for c in stripped.split("|")[1:-1]]
            if len(cells) >= 2:
                deduped_cells: List[str] = []
                for idx, cell in enumerate(cells):
                    if idx > 0 and cell and len(cell) > 10 and cell == cells[idx - 1]:
                        deduped_cells.append("")
                    else:
                        deduped_cells.append(cell)

                # Si toute la ligne est une liste de noms fusionnée sur les 6 colonnes
                non_empty = [c for c in deduped_cells if c]
                if len(non_empty) == 1 and len(deduped_cells) >= 4 and len(non_empty[0]) > 25:
                    line = f"| {non_empty[0]} |  |  |"
                else:
                    formatted_vote = _format_vote_table_row(deduped_cells)
                    if formatted_vote is not None:
                        line = formatted_vote
                    else:
                        line = "| " + " | ".join(deduped_cells) + " |"

        # 3. Normaliser les numéros de résolution et points d'information
        # Cas avec N°/n'/n%/NP
        line = re.sub(
            r"\b(R[ÉE]SOLUTION|Resolution|Résolution)\s*(?:n[°'’%pP\*]?|N[°'’%pP\*]?)\s*(\d+)\b",
            r"RESOLUTION N° \2",
            line,
        )
        # Cas en début de ligne/titre sans N° (ex: "## RESOLUTION 10 ..." ou "RESOLUTION 15 :")
        line = re.sub(
            r"^(\s*(?:##\s*)?)(?:R[ÉE]SOLUTION|Resolution|Résolution)\s+(\d+)\b",
            r"\1RESOLUTION N° \2",
            line,
        )
        line = re.sub(
            r"\b(POINT\s+D['’]INFORMATION)\s*(?:n[°'’%pP\*]?|N[°'’%pP\*]?)?\s*(\d+)\b",
            r"POINT D'INFORMATION N° \2",
            line,
            flags=re.IGNORECASE,
        )

        # Si "RESOLUTION N° X :" est en début de ligne sans "## ", ajouter "## "
        if re.match(r"^(RESOLUTION|POINT D'INFORMATION)\s+N°\s*\d+\b", line.strip(), flags=re.IGNORECASE):
            line = "## " + line.strip()

        cleaned_lines.append(line)

    # 4. Ajuster les lignes séparatrices de tableaux réduits à 3 colonnes
    for idx in range(len(cleaned_lines)):
        if re.match(r"^\|[\s\-:|]+\|$", cleaned_lines[idx].strip()):
            # Regarder la ligne précédente ou suivante pour compter le nombre de colonnes
            ref_line = cleaned_lines[idx - 1] if idx > 0 else ""
            if ref_line.strip().startswith("|") and ref_line.strip().endswith("|"):
                col_count = len(ref_line.strip().split("|")) - 2
                if col_count == 3:
                    cleaned_lines[idx] = "| --- | --- | --- |"

    # 5. Rétablir les numéros de résolution manquants dans le corps du PV grâce à l'Ordre du Jour
    odj_titles: Dict[int, str] = {}
    for l in cleaned_lines[:130]:
        m = re.search(r"RESOLUTION\s+N°\s*(\d+)\s*[:\-]?\s*([^|]+)", l, flags=re.IGNORECASE)
        if m:
            num = int(m.group(1))
            title_candidate = m.group(2).strip()
            if len(title_candidate) > 5 and num not in odj_titles:
                odj_titles[num] = title_candidate

    # Trouver le début du corps du PV (première ligne "## RESOLUTION N° 1")
    start_body_idx = None
    for idx, l in enumerate(cleaned_lines):
        if re.match(r"^##\s+RESOLUTION\s+N°\s*1\b", l.strip(), flags=re.IGNORECASE):
            start_body_idx = idx
            break

    if start_body_idx is not None and odj_titles:
        current_num = 0
        for idx in range(start_body_idx, len(cleaned_lines)):
            s = cleaned_lines[idx].strip()
            m = re.match(
                r"^##\s+(RESOLUTION|POINT D'INFORMATION)\s+N°\s*(\d+)\b",
                s,
                flags=re.IGNORECASE,
            )
            if m:
                num = int(m.group(2))
                if num > current_num:
                    current_num = num
            elif s.startswith("## ") and (current_num + 1) in odj_titles:
                expected_norm = _strip_accents(odj_titles[current_num + 1].lower())
                heading_norm = _strip_accents(s[3:].strip().lower())
                words = [w for w in re.findall(r"[a-z]{4,}", expected_norm)]
                if words and sum(1 for w in words if w in heading_norm) >= max(2, int(len(words) * 0.6)):
                    current_num += 1
                    cleaned_lines[idx] = f"## RESOLUTION N° {current_num} : {s[3:].strip()}"

    result = "\n".join(cleaned_lines)
    result = re.sub(r"\n{3,}", "\n\n", result)
    return result.strip() + "\n"


def is_scanned_pdf(pdf_path: Path) -> bool:
    """Détecte si un PDF est un scan image (sans couche texte native sur les premières pages)."""
    try:
        import pypdfium2 as pdfium

        doc = pdfium.PdfDocument(str(pdf_path))
        pages_to_check = min(3, len(doc))
        total_chars = 0
        for i in range(pages_to_check):
            total_chars += len(doc[i].get_textpage().get_text_range().strip())
        return total_chars < 50
    except Exception:
        return True


class Phase1DoclingExtractor:
    """
    Phase 1 : Extraction visuelle et OCR sémantique via IBM Docling.
    - Active automatiquement OcrMode.FULL_PAGE avec seuil de confiance abaissé (0.25)
      sur les PDF scannés afin de ne jamais perdre le texte recouvert par des tampons/paraphes.
    - Déduplique les cellules de tableaux fusionnées et normalise les tableaux de vote.
    """

    def __init__(self, config: AppConfig):
        self.config = config
        self._converter: Any = None
        self._last_opts_key: Any = None

    def _build_converter(
        self,
        force_full_page_ocr: bool = True,
        ocr_engine: Optional[str] = None,
        images_scale: Optional[float] = None,
    ) -> Any:
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import (
            AcceleratorDevice,
            AcceleratorOptions,
            EasyOcrOptions,
            OcrMode,
            PdfPipelineOptions,
            RapidOcrOptions,
            TableFormerMode,
        )
        from docling.document_converter import DocumentConverter, PdfFormatOption

        ocr_cfg = self.config.ocr_settings
        scale = float(images_scale if images_scale is not None else ocr_cfg.get("images_scale", 2.5))
        engine_name = (ocr_engine or ocr_cfg.get("ocr_engine", "easyocr")).lower()
        langs = ocr_cfg.get("languages", ["fr", "en"])

        device_str = ocr_cfg.get("device", "cuda").lower()
        if device_str == "cuda" and self.config.gpu_info.available:
            acc_device = AcceleratorDevice.CUDA
        else:
            acc_device = AcceleratorDevice.CPU

        accelerator_options = AcceleratorOptions(
            num_threads=4,
            device=acc_device,
        )

        pipeline_options = PdfPipelineOptions()
        pipeline_options.accelerator_options = accelerator_options
        pipeline_options.do_ocr = bool(ocr_cfg.get("do_ocr", True))
        pipeline_options.do_table_structure = bool(ocr_cfg.get("do_table_structure", True))
        pipeline_options.images_scale = scale

        if hasattr(pipeline_options, "ocr_batch_size"):
            pipeline_options.ocr_batch_size = int(ocr_cfg.get("ocr_batch_size", 2))
        if hasattr(pipeline_options, "layout_batch_size"):
            pipeline_options.layout_batch_size = int(ocr_cfg.get("layout_batch_size", 2))
        if hasattr(pipeline_options, "table_batch_size"):
            pipeline_options.table_batch_size = int(ocr_cfg.get("table_batch_size", 2))

        table_mode_str = str(ocr_cfg.get("table_mode", "accurate")).lower()
        pipeline_options.table_structure_options.do_cell_matching = True
        pipeline_options.table_structure_options.mode = (
            TableFormerMode.ACCURATE if table_mode_str == "accurate" else TableFormerMode.FAST
        )

        ocr_mode = OcrMode.FULL_PAGE if force_full_page_ocr else OcrMode.DEFAULT

        if engine_name == "rapidocr":
            ocr_options = RapidOcrOptions(
                mode=ocr_mode,
                text_score=0.3,
            )
        else:
            ocr_options = EasyOcrOptions(
                lang=langs,
                mode=ocr_mode,
                confidence_threshold=0.25,
            )
        pipeline_options.ocr_options = ocr_options

        converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
            }
        )
        return converter

    def _extract_with_pymupdf(
        self,
        pdf_path: Path,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> OCRResult:
        """
        Moteur d'extraction ultra-rapide PyMuPDF4LLM (Option C).
        Idéal pour les PDFs numériques vectoriels : extrait le texte natif, la mise en page
        multi-colonnes et les tableaux en < 1 seconde avec 0 Mo de VRAM consommée.
        """
        import pymupdf
        import pymupdf4llm

        start_time = time.time()
        if progress_callback:
            progress_callback(f"Extraction ultra-rapide PyMuPDF4LLM sur '{pdf_path.name}'...")

        doc_fitz = pymupdf.open(str(pdf_path))
        num_pages = len(doc_fitz)
        doc_fitz.close()

        raw_exported = pymupdf4llm.to_markdown(str(pdf_path))
        markdown_content = clean_docling_raw_markdown(raw_exported)

        # Détection des tableaux dans le markdown
        table_matches = re.findall(r"^\|[\s\-:|]+\|$", markdown_content, re.MULTILINE)
        num_tables = len(table_matches)

        out_dir = self.config.get_path("output_raw_md_dir")
        raw_md_path = out_dir / f"{pdf_path.stem}_raw.md"
        raw_md_path.write_text(markdown_content, encoding="utf-8")

        elapsed = round(time.time() - start_time, 2)
        logger.info(
            f"Phase 1 (PyMuPDF4LLM) terminée pour {pdf_path.name} en {elapsed}s ({num_pages} pages, {num_tables} tableaux, {len(markdown_content)} car.)."
        )

        return OCRResult(
            pdf_path=pdf_path,
            raw_markdown_path=raw_md_path,
            markdown_content=markdown_content,
            num_pages=num_pages,
            num_tables=num_tables,
            elapsed_seconds=elapsed,
            tables_preview=[],
        )

    def extract_pdf(
        self,
        pdf_path: Path | str,
        force_full_page_ocr: Optional[bool] = None,
        ocr_engine: Optional[str] = None,
        pipeline_engine: Optional[str] = None,
        images_scale: Optional[float] = None,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> OCRResult:
        pdf_path = Path(pdf_path).resolve()
        if not pdf_path.exists():
            raise FileNotFoundError(f"Fichier PDF introuvable : {pdf_path}")

        engine = (
            pipeline_engine
            or self.config.ocr_settings.get("pipeline_engine", "auto")
        ).lower()

        scanned = is_scanned_pdf(pdf_path)

        # Routage intelligent (Option C : auto)
        if engine == "auto":
            if scanned:
                chosen_engine = "docling"
                if progress_callback:
                    progress_callback(
                        f"Scan détecté sans couche texte -> Routage automatique vers IBM Docling (TableFormer + Full Page OCR)..."
                    )
            else:
                chosen_engine = "pymupdf4llm"
                if progress_callback:
                    progress_callback(
                        f"PDF numérique vectoriel détecté -> Routage automatique vers PyMuPDF4LLM (haute vitesse, 0 VRAM)..."
                    )
        else:
            chosen_engine = engine

        if chosen_engine == "pymupdf4llm":
            return self._extract_with_pymupdf(pdf_path, progress_callback=progress_callback)

        start_time = time.time()
        use_full_ocr = True if scanned else bool(
            force_full_page_ocr
            if force_full_page_ocr is not None
            else self.config.ocr_settings.get("force_full_page_ocr", True)
        )

        if self.config.unload_between_phases:
            if progress_callback:
                progress_callback("Optimisation VRAM (RTX 3070 8 Go) : libération mémoire avant OCR...")
            unload_ollama_models(self.config.llm_settings.get("ollama_host", "http://127.0.0.1:11434"))
            clear_torch_vram()

        if progress_callback:
            mode_str = "OCR Pleine Page (Scan détecté)" if use_full_ocr else "OCR Hybride"
            progress_callback(
                f"Initialisation de Docling ({mode_str}, échelle {images_scale or self.config.ocr_settings.get('images_scale')}x)..."
            )

        opts_key = (use_full_ocr, ocr_engine, images_scale)
        if self._converter is None or self._last_opts_key != opts_key:
            self._converter = self._build_converter(
                force_full_page_ocr=use_full_ocr,
                ocr_engine=ocr_engine,
                images_scale=images_scale,
            )
            self._last_opts_key = opts_key

        if progress_callback:
            progress_callback(f"Analyse de la mise en page, des tableaux et OCR haute précision sur '{pdf_path.name}'...")

        conv_result = self._converter.convert(str(pdf_path))
        doc = conv_result.document

        raw_exported = doc.export_to_markdown()
        markdown_content = clean_docling_raw_markdown(raw_exported)

        num_pages = len(getattr(doc, "pages", {})) or 1
        tables = getattr(doc, "tables", [])
        num_tables = len(tables)
        tables_preview: List[str] = []
        for tbl in tables[:5]:
            try:
                tables_preview.append(tbl.export_to_markdown(doc=doc))
            except Exception:
                try:
                    tables_preview.append(tbl.export_to_markdown())
                except Exception:
                    pass

        out_dir = self.config.get_path("output_raw_md_dir")
        raw_md_path = out_dir / f"{pdf_path.stem}_raw.md"
        raw_md_path.write_text(markdown_content, encoding="utf-8")

        if self.config.unload_between_phases:
            if progress_callback:
                progress_callback("Libération de la VRAM occupée par Docling avant la Phase 2 (LLM)...")
            self.unload()

        elapsed = round(time.time() - start_time, 2)
        logger.info(
            f"Phase 1 terminée pour {pdf_path.name} en {elapsed}s ({num_pages} pages, {num_tables} tableaux, {len(markdown_content)} car.)."
        )

        return OCRResult(
            pdf_path=pdf_path,
            raw_markdown_path=raw_md_path,
            markdown_content=markdown_content,
            num_pages=num_pages,
            num_tables=num_tables,
            elapsed_seconds=elapsed,
            tables_preview=tables_preview,
        )

    def unload(self) -> None:
        """Décharge le modèle Docling de la mémoire GPU."""
        self._converter = None
        self._last_opts_key = None
        clear_torch_vram()
