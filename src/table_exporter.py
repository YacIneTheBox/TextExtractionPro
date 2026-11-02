from __future__ import annotations

import io
import logging
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class ExtractedTable:
    table_index: int
    title: str
    category: str  # "devis_financier", "vote_resolution", "budget_comptes", "general"
    dataframe: pd.DataFrame
    markdown: str


def parse_markdown_tables(md_text: str) -> List[Tuple[str, str]]:
    """
    Détecte et extrait tous les tableaux Markdown d'un document texte,
    avec le titre ou la section qui les précède immédiatement.
    """
    lines = md_text.splitlines()
    tables: List[Tuple[str, str]] = []

    current_title = "Tableau Général"
    in_table = False
    table_lines: List[str] = []

    for line in lines:
        stripped = line.strip()

        # Mémoriser le dernier titre rencontré
        if stripped.startswith("#"):
            current_title = stripped.lstrip("#").strip()

        # Ligne de tableau
        if stripped.startswith("|") and stripped.endswith("|"):
            in_table = True
            table_lines.append(stripped)
        else:
            if in_table:
                # Fin du tableau en cours
                if len(table_lines) >= 2:
                    raw_tbl = "\n".join(table_lines)
                    tables.append((current_title, raw_tbl))
                table_lines = []
                in_table = False

    if in_table and len(table_lines) >= 2:
        tables.append((current_title, "\n".join(table_lines)))

    return tables


def markdown_to_dataframe(table_md: str) -> Optional[pd.DataFrame]:
    """Convertit une chaîne Markdown de tableau en DataFrame Pandas propre."""
    lines = [l.strip() for l in table_md.strip().splitlines() if l.strip().startswith("|")]
    if len(lines) < 2:
        return None

    try:
        # Extraire les en-têtes (1ère ligne)
        header_cells = [c.strip() for c in lines[0].split("|")[1:-1]]
        header_cells = [c if c else f"Col_{i+1}" for i, c in enumerate(header_cells)]

        # Ignorer la ligne de séparation |---|---|
        data_rows = []
        for line in lines[1:]:
            if re.match(r"^\|[\s\-:|]+\|$", line):
                continue
            cells = [c.strip() for c in line.split("|")[1:-1]]
            # Aligner la taille des cellules sur les en-têtes
            if len(cells) < len(header_cells):
                cells.extend([""] * (len(header_cells) - len(cells)))
            elif len(cells) > len(header_cells):
                cells = cells[: len(header_cells)]
            data_rows.append(cells)

        if not data_rows:
            return None

        # Rendre les noms de colonnes uniques
        unique_headers = []
        counts: Dict[str, int] = {}
        for h in header_cells:
            h_clean = re.sub(r"[\*\`]", "", h).strip() or "Colonne"
            if h_clean in counts:
                counts[h_clean] += 1
                unique_headers.append(f"{h_clean}_{counts[h_clean]}")
            else:
                counts[h_clean] = 1
                unique_headers.append(h_clean)

        df = pd.DataFrame(data_rows, columns=unique_headers)
        # Supprimer les lignes entièrement vides
        df = df.replace("", pd.NA).dropna(how="all").fillna("")
        return df
    except Exception as e:
        logger.debug(f"Impossible de parser le tableau markdown en DataFrame : {e}")
        return None


def categorize_table(df: pd.DataFrame, title: str) -> str:
    """Détermine si le tableau est un devis financier, un tableau de vote, un budget ou général."""
    text = (title + " " + " ".join(df.columns.astype(str)) + " " + " ".join(df.astype(str).values.flatten())).lower()

    if any(k in text for k in ["total ht", "total ttc", "prix unitaire", "pu ht", "poste", "lot 1", "échafaudage", "tva"]):
        return "devis_financier"
    if any(k in text for k in ["vote", "scrutin", "ont voté", "abstention", "abstentions", "tantième", "tantièmes", "présents et représentés", "voix sur"]):
        return "vote_resolution"
    if any(k in text for k in ["budget", "charges nettes", "exercice", "dépenses hors budget", "appel de fonds"]):
        return "budget_comptes"
    return "general"


class TableExporter:
    """
    Extrait tous les tableaux d'un document (Docling et Markdown),
    les nettoie et les exporte automatiquement en Excel multi-feuilles (.xlsx),
    en CSV (.csv) et dans une base SQLite (.db) pour interrogations SQL directes.
    """

    def __init__(self, output_dir_or_config: Any):
        from src.config import AppConfig

        if isinstance(output_dir_or_config, AppConfig):
            self.output_dir = output_dir_or_config.get_path("output_tables_dir")
        else:
            self.output_dir = Path(output_dir_or_config)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def extract_from_markdown(self, markdown_text: str) -> List[ExtractedTable]:
        raw_tables = parse_markdown_tables(markdown_text)
        extracted: List[ExtractedTable] = []

        for idx, (title, tbl_md) in enumerate(raw_tables, start=1):
            df = markdown_to_dataframe(tbl_md)
            if df is not None and not df.empty and len(df.columns) >= 2:
                cat = categorize_table(df, title)
                extracted.append(
                    ExtractedTable(
                        table_index=idx,
                        title=title,
                        category=cat,
                        dataframe=df,
                        markdown=tbl_md,
                    )
                )
        return extracted

    def export_all(
        self,
        doc_stem: str,
        tables: Union[List[ExtractedTable], str],
    ) -> Dict[str, Any]:
        """Exporte les tables en Excel (.xlsx), CSVs et base SQLite (.db)."""
        if isinstance(tables, str):
            tables_list = self.extract_from_markdown(tables)
        else:
            tables_list = tables

        paths: Dict[str, Any] = {}
        if not tables_list:
            return paths

        doc_dir = self.output_dir / doc_stem
        doc_dir.mkdir(parents=True, exist_ok=True)

        # 1. Export Excel multi-feuilles
        excel_path = self.output_dir / f"{doc_stem}_tableaux.xlsx"
        try:
            with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
                used_sheet_names: set = set()
                for tbl in tables_list:
                    # Nom de feuille propre (max 31 caractères dans Excel)
                    clean_name = re.sub(r"[\\/*?:\[\]]", "_", tbl.title)[:25].strip() or f"Tableau_{tbl.table_index}"
                    sheet_name = clean_name
                    c = 1
                    while sheet_name.lower() in used_sheet_names:
                        sheet_name = f"{clean_name[:22]}_{c}"
                        c += 1
                    used_sheet_names.add(sheet_name.lower())

                    tbl.dataframe.to_excel(writer, sheet_name=sheet_name, index=False)
            paths["excel"] = excel_path
            logger.info(f"Export Excel généré : {excel_path} ({len(tables_list)} tableaux)")
        except Exception as e:
            logger.warning(f"Erreur export Excel pour {doc_stem} : {e}")

        # 2. Export SQLite pour requêtes SQL instantanées
        db_path = self.output_dir / f"{doc_stem}_tables.db"
        try:
            conn = sqlite3.connect(str(db_path))
            for tbl in tables_list:
                table_name = f"table_{tbl.table_index}_{tbl.category}"
                tbl.dataframe.to_sql(table_name, conn, if_exists="replace", index=False)
            conn.close()
            paths["sqlite"] = db_path
            paths["db"] = db_path
            logger.info(f"Export SQLite généré : {db_path}")
        except Exception as e:
            logger.warning(f"Erreur export SQLite pour {doc_stem} : {e}")

        # 3. Export CSV individuel par tableau
        csv_paths = []
        for tbl in tables_list:
            clean_title = re.sub(r"[^a-zA-Z0-9_\-]", "_", tbl.title)[:30].strip("_")
            csv_path = doc_dir / f"table_{tbl.table_index}_{clean_title}.csv"
            tbl.dataframe.to_csv(csv_path, index=False, encoding="utf-8")
            csv_paths.append(csv_path)
        paths["csv_dir"] = doc_dir
        paths["csvs"] = csv_paths

        return paths

    def query_tables_sql(self, db_path: Path, sql_query: str) -> pd.DataFrame:
        """Exécute une requête SQL directe sur les tables financières du document."""
        conn = sqlite3.connect(str(db_path))
        try:
            df = pd.read_sql_query(sql_query, conn)
            return df
        finally:
            conn.close()
