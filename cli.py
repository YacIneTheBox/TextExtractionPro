#!/usr/bin/env python3
"""
Interface en ligne de commande (CLI) pour TextExtractionPro.
Exemples :
  - Traiter un PDF :
      .venv/bin/python cli.py process data/input/mon_document.pdf
  - Traiter un dossier complet de PDFs :
      .venv/bin/python cli.py batch data/input/
  - Poser une question RAG sur les documents indexés :
      .venv/bin/python cli.py ask "Quel est le montant du devis toiture et la résolution a-t-elle été votée ?"
  - Voir l'état du GPU, des profils (RTX 3070 8GB / RTX 5070 16GB) et d'Ollama :
      .venv/bin/python cli.py status
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.config import AppConfig, detect_gpu
from src.phase2_llm import Phase2LLMProcessor
from src.phase3_rag import Phase3RAGManager
from src.pipeline import ExtractionPipeline

console = Console()


def cmd_status(args: argparse.Namespace) -> None:
    cfg = AppConfig(profile_override=args.profile)
    gpu = detect_gpu()
    llm = Phase2LLMProcessor(cfg)
    rag = Phase3RAGManager(cfg)

    table = Table(title="État du Système TextExtractionPro", show_header=True, header_style="bold cyan")
    table.add_column("Composant", style="bold")
    table.add_column("Valeur / Statut")

    table.add_row(
        "GPU Détecté",
        f"{gpu.name} ({gpu.total_vram_mb} Mo total | {gpu.free_vram_mb} Mo libres)"
        if gpu.available
        else "Aucun GPU NVIDIA détecté (Mode CPU)",
    )
    table.add_row(
        "Profil Matériel Actif",
        f"[bold green]{cfg.active_profile_key}[/bold green] - {cfg.profile.get('name')}",
    )
    table.add_row(
        "Gestion VRAM inter-phases",
        "Activée (Déchargement auto Docling <-> Ollama pour 8 Go VRAM)"
        if cfg.unload_between_phases
        else "Désactivée (16 Go VRAM : modèles gardés en mémoire)",
    )
    table.add_row(
        "Moteur Phase 1 (OCR)",
        f"IBM Docling ({cfg.ocr_settings.get('ocr_engine')}, TableFormer={cfg.ocr_settings.get('table_mode')}, scale={cfg.ocr_settings.get('images_scale')}x)",
    )

    models = llm.list_installed_models()
    selected_model = llm.select_best_model()
    table.add_row(
        "Modèles Ollama installés",
        ", ".join(models) if models else "[yellow]Aucun modèle détecté[/yellow]",
    )
    table.add_row("Modèle LLM sélectionné (Phase 2)", f"[bold magenta]{selected_model}[/bold magenta]")

    indexed_docs = rag.list_indexed_documents()
    table.add_row(
        "Documents indexés (Phase 3 ChromaDB)",
        f"{len(indexed_docs)} document(s) : {', '.join(indexed_docs)}" if indexed_docs else "0 document indexé",
    )

    console.print(table)


def cmd_process(args: argparse.Namespace) -> None:
    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        console.print(f"[bold red]Erreur :[/bold red] Fichier introuvable : {pdf_path}")
        sys.exit(1)

    pipeline = ExtractionPipeline(profile_override=args.profile)
    console.print(
        Panel.fit(
            f"[bold cyan]Traitement de :[/bold cyan] {pdf_path.name}\n"
            f"[bold cyan]Profil GPU :[/bold cyan] {pipeline.config.profile.get('name')}\n"
            f"[bold cyan]Type de document :[/bold cyan] {args.doc_type}",
            title="TextExtractionPro - Pipeline 3 Phases",
        )
    )

    def on_progress(msg: str) -> None:
        console.print(f"[cyan]➜[/cyan] {msg}")

    result = pipeline.run(
        pdf_path=pdf_path,
        doc_type=args.doc_type,
        model_override=args.model,
        force_full_page_ocr=args.full_ocr if args.full_ocr else None,
        ocr_engine=args.ocr_engine,
        pipeline_engine=args.engine,
        images_scale=args.scale,
        progress_callback=on_progress,
    )

    summary_table = Table(title="Résultats de l'Extraction & Synthèse", header_style="bold green")
    summary_table.add_column("Phase / Sortie", style="bold")
    summary_table.add_column("Détails / Chemin du fichier")

    summary_table.add_row(
        "Phase 1 : OCR Docling",
        f"{result.phase1.num_pages} page(s), {result.phase1.num_tables} tableau(x) en {result.phase1.elapsed_seconds}s\n"
        f"Fichier : {result.phase1.raw_markdown_path}",
    )
    summary_table.add_row(
        "Phase 2 : Markdown Structuré",
        f"Modèle : {result.phase2.model_used} (Type : {result.phase2.detected_doc_type}) en {result.phase2.elapsed_seconds}s\n"
        f"Fichier : {result.phase2.structured_md_path}",
    )
    summary_table.add_row(
        "Phase 2 : Synthèse Exécutive (.md & .txt)",
        f"MD  : {result.phase2.summary_md_path}\nTXT : {result.phase2.summary_txt_path}",
    )
    summary_table.add_row(
        "Phase 3 : Chunks RAG & ChromaDB",
        f"{result.phase3.num_chunks} chunks sémantiques créés en {result.phase3.elapsed_seconds}s\n"
        f"JSON : {result.phase3.chunks_json_path}",
    )
    if getattr(result, "table_paths", None):
        excel_p = result.table_paths.get("excel")
        sqlite_p = result.table_paths.get("sqlite") or result.table_paths.get("db")
        csvs = result.table_paths.get("csvs", [])
        if excel_p:
            summary_table.add_row(
                "Export Tableaux (Excel / SQLite / CSV)",
                f"Excel  : {excel_p}\nSQLite : {sqlite_p}\nCSVs   : {len(csvs)} tableau(x) exporté(s)",
            )
    if getattr(result, "structured_json_path", None) and result.structured_json_path.exists():
        summary_table.add_row(
            "Export JSON Typé (Schéma Pydantic)",
            f"Fichier : {result.structured_json_path}",
        )
    if getattr(result, "faq_items", None):
        faq_path = pipeline.config.get_path("output_summary_dir") / f"{pdf_path.stem}_faq.json"
        summary_table.add_row(
            "FAQ Débutant ('L'Essentiel en 2 min')",
            f"{len(result.faq_items)} questions vulgarisées générées\nFichier : {faq_path}",
        )
    summary_table.add_row("Temps Total", f"[bold]{result.total_elapsed_seconds} secondes[/bold]")

    console.print(summary_table)
    console.print(Panel(result.phase2.executive_summary, title="Aperçu de la Synthèse Exécutive", border_style="green"))


def cmd_batch(args: argparse.Namespace) -> None:
    folder = Path(args.folder)
    if not folder.exists() or not folder.is_dir():
        console.print(f"[bold red]Erreur :[/bold red] Dossier introuvable : {folder}")
        sys.exit(1)

    pdfs = sorted(folder.glob("*.pdf"))
    if not pdfs:
        console.print(f"[yellow]Aucun fichier .pdf trouvé dans {folder}[/yellow]")
        return

    console.print(f"[bold cyan]{len(pdfs)} fichier(s) PDF trouvé(s) dans {folder}. Démarrage du lot...[/bold cyan]")
    pipeline = ExtractionPipeline(profile_override=args.profile)

    for idx, pdf in enumerate(pdfs, start=1):
        console.rule(f"[bold]Document {idx}/{len(pdfs)} : {pdf.name}[/bold]")
        pipeline.run(
            pdf_path=pdf,
            doc_type=args.doc_type,
            model_override=args.model,
            progress_callback=lambda m: console.print(f"  [cyan]•[/cyan] {m}"),
        )
    console.print("[bold green]Traitement par lot terminé avec succès ![/bold green]")


def cmd_ask(args: argparse.Namespace) -> None:
    cfg = AppConfig(profile_override=args.profile)
    rag = Phase3RAGManager(cfg)

    console.print(f"[bold cyan]Question :[/bold cyan] {args.question}")
    res = rag.ask(
        question=args.question,
        top_k=args.top_k,
        filter_doc=args.doc,
        model_override=args.model,
    )

    badge = res.get("confidence_badge")
    if badge:
        console.print(f"[bold]{badge}[/bold]")
    if res.get("is_sql"):
        console.print(f"[cyan]🔢 Calcul exact Text-to-SQL (SQLite) :[/cyan] {res.get('sql_query')}")
    if res.get("concepts"):
        console.print(f"[yellow]🏷️ Concepts & thèmes traduits :[/yellow] {', '.join(res.get('concepts'))}")

    console.print(Panel(res["answer"], title=f"Réponse (Moteur : {res['model']})", border_style="green"))

    if res["sources"]:
        src_table = Table(title="Sources utilisées (Chunks Markdown)", header_style="bold magenta")
        src_table.add_column("Document")
        src_table.add_column("Section / Résolution")
        src_table.add_column("Score")
        for s in res["sources"]:
            meta = s["metadata"]
            src_table.add_row(
                str(meta.get("doc_name", "")),
                str(meta.get("section", "")),
                str(s.get("score", "")),
            )
        console.print(src_table)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="TextExtractionPro - Pipeline OCR Sémantique (Docling), Synthèse LLM (Ollama) & RAG (ChromaDB)"
    )
    parser.add_argument(
        "--profile",
        choices=["rtx3070_8gb", "rtx5070_16gb"],
        default=None,
        help="Forcer un profil GPU (rtx3070_8gb ou rtx5070_16gb)",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # Commande status
    subparsers.add_parser("status", help="Afficher l'état du GPU, des profils, d'Ollama et de la base RAG")

    # Commande process
    p_proc = subparsers.add_parser("process", help="Traiter un fichier PDF (Phases 1, 2 et 3)")
    p_proc.add_argument("pdf", help="Chemin vers le fichier PDF à traiter")
    p_proc.add_argument(
        "--doc-type",
        choices=["auto", "copropriete_ag", "devis_facture", "general"],
        default="auto",
        help="Type de document (défaut: auto)",
    )
    p_proc.add_argument("--model", default=None, help="Modèle Ollama à utiliser (ex: qwen3.5:9b, qwen2.5:14b)")
    p_proc.add_argument(
        "--engine",
        choices=["auto", "docling", "pymupdf4llm"],
        default=None,
        help="Moteur d'extraction visuelle (Option C: auto, docling, pymupdf4llm)",
    )
    p_proc.add_argument("--full-ocr", action="store_true", help="Forcer l'OCR pleine page sur toutes les pages")
    p_proc.add_argument("--ocr-engine", choices=["easyocr", "rapidocr"], default=None, help="Moteur OCR")
    p_proc.add_argument("--scale", type=float, default=None, help="Échelle de résolution PDF (ex: 2.5 ou 3.0)")

    # Commande batch
    p_batch = subparsers.add_parser("batch", help="Traiter tous les PDF d'un dossier")
    p_batch.add_argument("folder", help="Dossier contenant les fichiers PDF")
    p_batch.add_argument(
        "--doc-type",
        choices=["auto", "copropriete_ag", "devis_facture", "general"],
        default="auto",
        help="Type de document (défaut: auto)",
    )
    p_batch.add_argument("--model", default=None, help="Modèle Ollama à utiliser")

    # Commande ask
    p_ask = subparsers.add_parser("ask", help="Interroger la base vectorielle RAG locale")
    p_ask.add_argument("question", help="Votre question en langage naturel")
    p_ask.add_argument("--doc", default=None, help="Filtrer sur un document précis (nom sans extension)")
    p_ask.add_argument("--top-k", type=int, default=5, help="Nombre de chunks à récupérer")
    p_ask.add_argument("--model", default=None, help="Modèle Ollama à utiliser")

    args = parser.parse_args()
    if args.command == "status":
        cmd_status(args)
    elif args.command == "process":
        cmd_process(args)
    elif args.command == "batch":
        cmd_batch(args)
    elif args.command == "ask":
        cmd_ask(args)


if __name__ == "__main__":
    main()
