from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.config import AppConfig

logger = logging.getLogger(__name__)


def generate_faq(doc_stem: str, config: AppConfig) -> List[Dict[str, str]]:
    """
    Génère automatiquement une foire aux questions vulgarisée ("L'Essentiel en 2 minutes")
    permettant à un novice de comprendre les enjeux majeurs du document sans rien chercher.
    Sauvegarde le résultat dans data/output/summaries/<doc_stem>_faq.json.
    """
    json_path = config.get_path("output_json_dir") / f"{doc_stem}_structured.json"
    faq_items: List[Dict[str, str]] = []

    if json_path.exists():
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
            doc_type = data.get("type_document", "copropriete_ag")

            if doc_type == "copropriete_ag":
                nom = data.get("nom_copropriete") or "Copropriété"
                date_ag = data.get("date_ag") or "Date non spécifiée"
                syndic = data.get("syndic") or "Cabinet gestionnaire"
                tot_budget = data.get("total_budget_ou_travaux_votes_ttc", 0.0)
                resolutions = data.get("resolutions", [])

                votes = [r for r in resolutions if r.get("statut") == "Voté"]
                refuses = [r for r in resolutions if r.get("statut") == "Refusé"]
                sans_objet = [r for r in resolutions if r.get("statut") == "Sans objet"]

                # 1. Décisions majeures adoptées
                top_votes = [
                    f"- **Résolution {r['numero']}** : {r['titre']}"
                    + (f" ({r['montant_vote_ttc']:,.2f} €)" if r.get("montant_vote_ttc") else "")
                    for r in votes[:5]
                ]
                faq_items.append(
                    {
                        "icon": "✅",
                        "question": "Quelles sont les principales décisions adoptées ?",
                        "answer": (
                            f"Au cours de cette séance, **{len(votes)} résolutions** ont été approuvées par les copropriétaires. "
                            f"Voici les décisions principales :\n\n" + "\n".join(top_votes)
                        ),
                    }
                )

                # 2. Travaux refusés ou annulés
                if refuses or sans_objet:
                    details_refus = []
                    for r in refuses:
                        amt_str = f" pour un montant de **{r['montant_vote_ttc']:,.2f} € TTC**" if r.get("montant_vote_ttc") else ""
                        details_refus.append(f"- ❌ **Résolution {r['numero']}** ({r['titre']}){amt_str} : **Rejetée par vote majoritaire**.")
                    for r in sans_objet:
                        details_refus.append(f"- ⚪ **Résolution {r['numero']}** ({r['titre'][:50]}...) : **Devenue sans objet** (non soumise au vote).")

                    faq_items.append(
                        {
                            "icon": "🚫",
                            "question": "Y a-t-il des travaux ou projets refusés ou annulés ?",
                            "answer": (
                                f"Oui, certains projets n'ont pas abouti :\n\n" + "\n".join(details_refus)
                            ),
                        }
                    )

                # 3. Budget total
                faq_items.append(
                    {
                        "icon": "💶",
                        "question": "Quel est le budget total et les montants financiers votés ?",
                        "answer": (
                            f"Le montant total cumulé de l'ensemble des budgets et travaux adoptés s'élève à "
                            f"**{tot_budget:,.2f} € TTC** (engagés sur les comptes de charges et travaux approuvés)."
                        ),
                    }
                )

                # 4. Syndic et tenue de séance
                faq_items.append(
                    {
                        "icon": "🏢",
                        "question": "Qui gère l'immeuble et quand s'est tenue l'assemblée ?",
                        "answer": (
                            f"L'assemblée générale de la **{nom}** s'est réunie le **{date_ag}** sous la convocation du syndic **{syndic}**."
                        ),
                    }
                )

            elif doc_type == "devis_facture":
                num = data.get("numero_document") or "Non spécifié"
                date_doc = data.get("date_document") or "Date non spécifiée"
                emetteur = data.get("emetteur_nom") or "Prestataire"
                siret = data.get("emetteur_siret") or "Non précisé"
                tot_ht = data.get("total_ht", 0.0)
                tot_ttc = data.get("total_ttc", 0.0)
                acompte = data.get("acompte_demande") or 0.0
                acompte_pct = data.get("acompte_pourcentage") or 0.0
                lignes = data.get("lignes", [])

                faq_items.append(
                    {
                        "icon": "💶",
                        "question": "Quel est le montant global de ce devis (HT et TTC) ?",
                        "answer": (
                            f"Le montant total s'élève à **{tot_ht:,.2f} € HT** soit **{tot_ttc:,.2f} € TTC** "
                            f"(incluant la TVA applicable sur les travaux)."
                        ),
                    }
                )

                if acompte or acompte_pct:
                    faq_items.append(
                        {
                            "icon": "💳",
                            "question": "Quel est l'acompte demandé à la commande ?",
                            "answer": (
                                f"Un acompte de **{acompte_pct}%** est requis à la signature, "
                                f"soit un versement initial de **{acompte:,.2f} € TTC**."
                            ),
                        }
                    )

                if lignes:
                    top_lignes = [
                        f"- **{l.get('designation', '')}** : {l.get('total_ht', 0):,.2f} € HT"
                        for l in lignes[:4]
                    ]
                    faq_items.append(
                        {
                            "icon": "🛠️",
                            "question": "Quelles sont les prestations principales prévues ?",
                            "answer": "Voici les principaux postes chiffrés du devis :\n\n" + "\n".join(top_lignes),
                        }
                    )

                faq_items.append(
                    {
                        "icon": "📑",
                        "question": "Qui est l'émetteur du document et quelles sont ses références ?",
                        "answer": f"Devis n°**{num}** émis le **{date_doc}** par la société **{emetteur}** (SIRET : `{siret}`).",
                    }
                )

        except Exception as e:
            logger.warning(f"Erreur lors de la génération de la FAQ pour {doc_stem} : {e}")

    # Sauvegarde sur disque
    out_dir = config.get_path("output_summary_dir")
    faq_file = out_dir / f"{doc_stem}_faq.json"
    try:
        faq_file.write_text(json.dumps(faq_items, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info(f"FAQ Débutant générée : {faq_file} ({len(faq_items)} questions)")
    except Exception as e:
        logger.warning(f"Impossible de sauvegarder la FAQ : {e}")

    return faq_items
