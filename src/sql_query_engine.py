from __future__ import annotations

import json
import logging
import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from src.config import AppConfig
from src.query_expander import detect_sql_intent

logger = logging.getLogger(__name__)


class SqlQueryEngine:
    """
    Moteur Text-to-SQL sur la base SQLite locale générée pour le document.
    Permet des réponses mathématiquement infaillibles (sommes, moyennes, extrêmes)
    avec ZÉRO hallucination sur les calculs financiers et les statistiques de vote.
    """

    def __init__(self, config: AppConfig):
        self.config = config
        self.tables_dir = self.config.get_path("output_tables_dir")
        self.json_dir = self.config.get_path("output_json_dir")

    def _get_db_path(self, doc_stem: str) -> Path:
        return self.tables_dir / f"{doc_stem}_tables.db"

    def ensure_master_table(self, doc_stem: str) -> bool:
        """
        S'assure que la table relationnelle principale 'master_resolutions' (ou 'master_lignes_devis')
        est bien initialisée dans la base SQLite à partir des données typées JSON.
        """
        db_path = self._get_db_path(doc_stem)
        json_path = self.json_dir / f"{doc_stem}_structured.json"

        if not json_path.exists():
            return False

        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
            doc_type = data.get("type_document", "copropriete_ag")
            conn = sqlite3.connect(str(db_path))

            if doc_type == "copropriete_ag" and "resolutions" in data:
                df = pd.DataFrame(data["resolutions"])
                df.to_sql("master_resolutions", conn, if_exists="replace", index=False)
            elif doc_type == "devis_facture" and "lignes" in data:
                df = pd.DataFrame(data["lignes"])
                df.to_sql("master_lignes_devis", conn, if_exists="replace", index=False)

            conn.close()
            return True
        except Exception as e:
            logger.warning(f"Impossible d'initialiser master_table dans {db_path} : {e}")
            return False

    def execute_safe_sql(self, doc_stem: str, sql_query: str) -> Optional[pd.DataFrame]:
        """Exécute une requête SQL en lecture seule sécurisée (interdiction d'écritures)."""
        clean_q = sql_query.strip().strip(";")
        upper_q = clean_q.upper()

        # Sécurité : seules les requêtes de lecture sont autorisées
        if not upper_q.startswith("SELECT") and not upper_q.startswith("WITH"):
            logger.warning(f"Requête SQL non autorisée (seul SELECT est permis) : {sql_query}")
            return None

        forbidden = ["INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "CREATE", "ATTACH", "DETACH", "PRAGMA"]
        for word in forbidden:
            if re.search(rf"\b{word}\b", upper_q):
                logger.warning(f"Mot-clé interdit dans la requête SQL : {word}")
                return None

        db_path = self._get_db_path(doc_stem)
        if not db_path.exists():
            return None

        conn = sqlite3.connect(str(db_path))
        try:
            df = pd.read_sql_query(clean_q, conn)
            return df
        except Exception as e:
            logger.debug(f"Erreur d'exécution SQL : {e}")
            return None
        finally:
            conn.close()

    def answer_calculation_query(self, query: str, doc_stem: str) -> Optional[Dict[str, Any]]:
        """
        Détecte et traite les questions arithmétiques complexes via SQL direct.
        Retourne la réponse formatée et les données chiffrées exactes.
        """
        if not detect_sql_intent(query):
            return None

        self.ensure_master_table(doc_stem)
        q_low = query.lower()

        # 1. Total des travaux ou budgets votés
        if any(w in q_low for w in [
            "total des travaux", "somme des travaux", "total des budgets", "somme des budgets",
            "montant total", "budget total", "total voté", "somme totale", "combien au total",
            "total de l'ensemble", "total général", "cumul des"
        ]):
            sql = "SELECT SUM(montant_vote_ttc) as total_votes, COUNT(*) as nb_resolutions FROM master_resolutions WHERE statut = 'Voté' AND montant_vote_ttc IS NOT NULL;"
            df = self.execute_safe_sql(doc_stem, sql)
            if df is not None and not df.empty and pd.notna(df.iloc[0]["total_votes"]):
                total = float(df.iloc[0]["total_votes"])
                nb = int(df.iloc[0]["nb_resolutions"])
                answer = (
                    f"💡 **Calcul exact vérifié (Base SQLite) :**\n\n"
                    f"Le montant total cumulé de l'ensemble des budgets et travaux **votés et approuvés** "
                    f"s'élève exactement à **{total:,.2f} € TTC** (réparti sur {nb} résolutions financières approuvées)."
                )
                return {
                    "answer": answer,
                    "sql_query": sql,
                    "result_data": df.to_dict(orient="records"),
                    "confidence": 1.0,
                    "is_sql": True,
                }

        # 2. Plus gros montant / projet le plus cher
        if any(w in q_low for w in ["plus cher", "plus gros", "plus élevé", "montant le plus", "plus important", "budget le plus"]):
            sql = "SELECT numero, titre, statut, montant_vote_ttc FROM master_resolutions WHERE montant_vote_ttc IS NOT NULL ORDER BY montant_vote_ttc DESC LIMIT 1;"
            df = self.execute_safe_sql(doc_stem, sql)
            if df is not None and not df.empty:
                row = df.iloc[0]
                num = int(row["numero"])
                titre = str(row["titre"])
                statut = str(row["statut"])
                montant = float(row["montant_vote_ttc"])
                answer = (
                    f"💡 **Calcul exact vérifié (Base SQLite) :**\n\n"
                    f"Le projet avec le montant financier le plus important est la **Résolution {num}** "
                    f"(*{titre}*) pour un montant de **{montant:,.2f} € TTC**.\n\n"
                    f"👉 **Statut officiel du vote :** **{statut}**."
                )
                return {
                    "answer": answer,
                    "sql_query": sql,
                    "result_data": df.to_dict(orient="records"),
                    "confidence": 1.0,
                    "is_sql": True,
                }

        # 3. Répartition des statuts de vote (Combien de votés, refusés...)
        if any(w in q_low for w in ["combien de résolutions", "répartition des votes", "bilan des votes"]):
            sql = "SELECT statut, COUNT(*) as nombre FROM master_resolutions GROUP BY statut ORDER BY nombre DESC;"
            df = self.execute_safe_sql(doc_stem, sql)
            if df is not None and not df.empty:
                lines = []
                for _, row in df.iterrows():
                    lines.append(f"- **{row['statut']}** : {row['nombre']} résolution(s)")
                details = "\n".join(lines)
                answer = (
                    f"💡 **Calcul exact vérifié (Base SQLite) :**\n\n"
                    f"Voici le bilan officiel des décisions prises lors de cette réunion :\n\n"
                    f"{details}"
                )
                return {
                    "answer": answer,
                    "sql_query": sql,
                    "result_data": df.to_dict(orient="records"),
                    "confidence": 1.0,
                    "is_sql": True,
                }

        # 4. Projets refusés
        if any(w in q_low for w in ["quelles résolutions ont été refusées", "projets refusés", "travaux refusés"]):
            sql = "SELECT numero, titre, montant_vote_ttc FROM master_resolutions WHERE statut = 'Refusé';"
            df = self.execute_safe_sql(doc_stem, sql)
            if df is not None and not df.empty:
                lines = []
                for _, row in df.iterrows():
                    amt_str = f" ({float(row['montant_vote_ttc']):,.2f} €)" if pd.notna(row["montant_vote_ttc"]) else ""
                    lines.append(f"- **Résolution {int(row['numero'])}** : {row['titre']}{amt_str}")
                details = "\n".join(lines)
                answer = (
                    f"💡 **Recherche exacte vérifiée (Base SQLite) :**\n\n"
                    f"Voici la liste des projets rejetés lors de cette séance :\n\n"
                    f"{details}"
                )
                return {
                    "answer": answer,
                    "sql_query": sql,
                    "result_data": df.to_dict(orient="records"),
                    "confidence": 1.0,
                    "is_sql": True,
                }

        return None
