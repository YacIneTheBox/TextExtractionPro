from __future__ import annotations

import re
from typing import Dict, List, Set, Tuple


# Lexique thématique spécialisé : associe les termes du langage courant (profane)
# aux termes juridiques, techniques et comptables réels des documents de copropriété et devis.
THEMATIC_LEXICON: Dict[str, List[str]] = {
    # Bâtiment & Travaux
    "facade": ["ravalement", "façade", "imperméabilité", "peinture extérieure", "enduit", "pierre de taille"],
    "toit": ["toiture", "étanchéité", "terrasse", "complexe bicouche", "infiltration", "fuite", "chéneau", "gouttière"],
    "fuite": ["étanchéité", "recherche de fuite", "infiltration", "dégât des eaux", "toiture"],
    "fenetre": ["menuiserie", "vitrage", "double vitrage", "volet", "fenêtre", "persienne"],
    "peinture": ["ravalement", "revêtement", "peinture", "cage d'escalier", "parties communes"],
    "porte": ["contrôle d'accès", "digicode", "interphone", "vigik", "serrurerie", "ferme-porte"],
    "camera": ["vidéosurveillance", "vidéo protection", "sécurité", "caméra"],
    "ascenseur": ["appareil élévateur", "ascenseur", "contrat d'entretien", "cabine", "machinerie", "mise en conformité"],
    "chauffage": ["chaufferie", "chauffage collectif", "sous-station", "contrat d'exploitation", "radiateur", "température"],
    "eau": ["compteurs d'eau", "compteurs divisionnaires", "télérelève", "eau froide", "eau chaude", "consommation"],
    "voiture": ["stationnement", "parking", "garage", "borne de recharge", "IRVE", "véhicule électrique"],
    "borne": ["IRVE", "recharge électrique", "borne", "stationnement"],
    
    # Gestion, Personnes & Rôles
    "gestion": ["syndic", "conseil syndical", "contrat de syndic", "gestionnaire"],
    "syndic": ["syndic", "cabinet", "mandat", "gestion", "honoraires"],
    "gardien": ["gardiennage", "employé d'immeuble", "loge", "concierge", "entretien ménager"],
    "conseil": ["conseil syndical", "membres du conseil", "président du conseil syndical"],
    "president": ["président de séance", "désignation du président"],
    
    # Finances, Charges & Comptes
    "argent": ["budget prévisionnel", "charges", "dépenses", "comptes", "montant", "trésorerie"],
    "prix": ["montant", "devis", "total ttc", "total ht", "budget", "coût"],
    "cout": ["montant", "devis", "total ttc", "total ht", "budget", "charges"],
    "charges": ["budget prévisionnel", "charges communes", "répartition", "tantièmes", "exercice"],
    "devis": ["offre de prix", "marché de travaux", "estimation", "proposition financière"],
    "facture": ["appel de fonds", "paiement", "règlement", "situation de travaux"],
    "dette": ["impayés", "recouvrement", "contentieux", "saisie immobilière", "retard de paiement"],
    
    # Votes & Décisions juridiques
    "vote": ["résolution", "scrutin", "majorité", "pour", "contre", "abstention", "adopté", "rejeté"],
    "decision": ["résolution", "décision", "adoptée", "rejetée", "votée", "refusée"],
    "refuse": ["rejeté", "refusé", "non adopté", "rejet"],
    "annule": ["sans objet", "retiré", "rejeté"],
    "loi": ["article 24", "article 25", "article 26", "majorité simple", "majorité absolue"],
    "part": ["tantièmes", "quotes-parts", "voix", "millièmes"],
}

# Détection d'intention de calcul mathématique ou d'agrégation globale
CALCULATION_KEYWORDS: Set[str] = {
    "combien au total",
    "somme totale",
    "total des",
    "total de",
    "somme des",
    "addition",
    "calcul",
    "le plus cher",
    "la plus chère",
    "le plus gros",
    "la plus grosse",
    "le plus élevé",
    "le montant le plus",
    "moyenne",
    "combien de résolutions",
    "combien de votes",
}


def clean_query_text(text: str) -> str:
    """Nettoie et normalise la chaîne de recherche (minuscules, sans ponctuation excessive)."""
    text = text.lower()
    text = re.sub(r"[^\w\s\u00C0-\u017F]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def expand_query(query: str, doc_type: str = "copropriete_ag") -> Tuple[str, List[str]]:
    """
    Traduit et enrichit la question d'un profane avec les termes techniques équivalents.
    Retourne :
      - query_enrichie (str) : question originale augmentée des mots-clés techniques ciblés.
      - concepts_detectes (List[str]) : liste des thèmes reconnus (ex: ['façade', 'argent']).
    """
    norm_query = clean_query_text(query)
    words = norm_query.split()

    detected_concepts: List[str] = []
    expansion_terms: Set[str] = set()

    for word in words:
        # Correspondance exacte ou préfixe (ex: 'facades' -> 'facade')
        for key, synonyms in THEMATIC_LEXICON.items():
            if word == key or word.startswith(key) or key.startswith(word) and len(word) >= 4:
                if key not in detected_concepts:
                    detected_concepts.append(key)
                expansion_terms.update(synonyms[:4])

    if not expansion_terms:
        return query, []

    # Construire la requête enrichie en préservant la question originelle
    expansion_str = " ".join(sorted(expansion_terms))
    enriched_query = f"{query} ({expansion_str})"
    return enriched_query, detected_concepts


def detect_sql_intent(query: str) -> bool:
    """Détecte si une question nécessite un calcul mathématique exact (Text-to-SQL)."""
    q_low = query.lower()
    for kw in CALCULATION_KEYWORDS:
        if kw in q_low:
            return True
    if re.search(r"\b(combien\s+au\s+total|somme|total\s+général|plus\s+gros\s+budget)\b", q_low):
        return True
    return False
