from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Union
from pydantic import BaseModel, Field


# ==============================================================================
# SCHÉMAS PYDANTIC : COPROPRIÉTÉ & PROCÈS-VERBAUX D'AG
# ==============================================================================

class ResolutionData(BaseModel):
    """Représente une résolution d'Assemblée Générale de copropriété avec ses votes et montants."""
    numero: int = Field(description="Numéro officiel séquentiel de la résolution (ex: 1, 2, 7...)")
    titre: str = Field(description="Intitulé ou objet clair de la résolution")
    statut: Literal[
        "Voté",
        "Refusé",
        "Sans objet",
        "Point d'information",
        "Sans vote",
        "Vote multiple",
    ] = Field(description="Décision finale officielle prise en séance")
    majorite: Optional[str] = Field(
        default=None,
        description="Type de majorité requise (ex: 'Article 24', 'Article 25', 'Article 26', 'Majorité simple')",
    )
    votes_pour: Optional[int] = Field(default=None, description="Nombre de voix ou tantièmes POUR")
    votes_contre: Optional[int] = Field(default=None, description="Nombre de voix ou tantièmes CONTRE")
    abstentions: Optional[int] = Field(default=None, description="Nombre de voix ou tantièmes ABSTENTION")
    total_voix_exprimees: Optional[int] = Field(
        default=None, description="Total des voix exprimées (Pour + Contre) ou tantièmes votants"
    )
    montant_vote_ttc: Optional[float] = Field(
        default=None,
        description="Montant financier exact voté ou budget approuvé en euros TTC (ou HT si non spécifié)",
    )
    prestataire_retenu: Optional[str] = Field(
        default=None, description="Nom de l'entreprise ou du syndic retenu si applicable"
    )
    synthese: str = Field(
        description="Résumé fidèle et factuel de la résolution et des conditions adoptées en 1 à 3 phrases"
    )


class CoproAGDocument(BaseModel):
    """Document complet représentant un Procès-Verbal d'AG de Copropriété."""
    type_document: Literal["copropriete_ag"] = "copropriete_ag"
    nom_copropriete: Optional[str] = Field(
        default=None, description="Nom ou adresse de la copropriété / résidence"
    )
    date_ag: Optional[str] = Field(default=None, description="Date de tenue de l'assemblée générale")
    syndic: Optional[str] = Field(default=None, description="Nom du cabinet de syndic de copropriété")
    total_tantiemes_immeuble: Optional[int] = Field(
        default=100000, description="Total des tantièmes de la copropriété (souvent 10 000 ou 100 000)"
    )
    tantiemes_presents_representes: Optional[int] = Field(
        default=None, description="Total des tantièmes présents ou représentés en début de séance"
    )
    nombre_resolutions: int = Field(description="Nombre total de résolutions et points d'information traités")
    nombre_resolutions_votees: int = Field(default=0, description="Nombre de résolutions adoptées")
    nombre_resolutions_refusees: int = Field(default=0, description="Nombre de résolutions rejetées")
    total_budget_ou_travaux_votes_ttc: Optional[float] = Field(
        default=0.0,
        description="Somme cumulée des budgets ou travaux approuvés lors de cette séance (en €)",
    )
    resolutions: List[ResolutionData] = Field(
        default_factory=list, description="Liste exhaustive et ordonnée de toutes les résolutions"
    )


# ==============================================================================
# SCHÉMAS PYDANTIC : DEVIS & FACTURES FINANCIÈRES
# ==============================================================================

class LigneDevisFacture(BaseModel):
    """Ligne de détail d'un devis ou d'une facture."""
    poste: Optional[str] = Field(default=None, description="Numéro ou code du poste / lot (ex: '01', 'Lot 2')")
    designation: str = Field(description="Description de la prestation ou du matériau")
    quantite: Optional[float] = Field(default=None, description="Quantité mesurée")
    unite: Optional[str] = Field(default=None, description="Unité de mesure (ex: m², forfait, u, ml, h)")
    prix_unitaire_ht: Optional[float] = Field(default=None, description="Prix unitaire hors taxe en €")
    total_ht: Optional[float] = Field(default=None, description="Montant total hors taxe pour cette ligne en €")
    taux_tva_pct: Optional[float] = Field(default=None, description="Taux de TVA en pourcentage (ex: 10.0 ou 20.0)")
    total_ttc: Optional[float] = Field(default=None, description="Montant total TTC pour cette ligne en €")


class DevisFactureDocument(BaseModel):
    """Document complet représentant un devis, une facture ou une situation de travaux."""
    type_document: Literal["devis_facture"] = "devis_facture"
    nature: Literal["Devis", "Facture", "Avoir", "Situation de travaux", "Autre"] = "Devis"
    numero_document: Optional[str] = Field(default=None, description="Numéro de devis ou facture")
    date_document: Optional[str] = Field(default=None, description="Date d'émission du document")
    emetteur_nom: Optional[str] = Field(default=None, description="Raison sociale du prestataire ou fournisseur")
    emetteur_siret: Optional[str] = Field(default=None, description="Numéro SIRET / SIREN de l'émetteur")
    emetteur_adresse: Optional[str] = Field(default=None, description="Adresse ou coordonnées de l'émetteur")
    client_nom: Optional[str] = Field(default=None, description="Nom du client ou du syndicat de copropriétaires")
    client_adresse: Optional[str] = Field(default=None, description="Adresse de facturation ou du chantier")
    objet_travaux: Optional[str] = Field(default=None, description="Objet principal des travaux ou prestations")
    total_ht: Optional[float] = Field(default=None, description="Montant global Total Hors Taxes en €")
    total_tva: Optional[float] = Field(default=None, description="Montant global de TVA en €")
    total_ttc: Optional[float] = Field(default=None, description="Montant global Total TTC en €")
    acompte_demande: Optional[float] = Field(default=None, description="Montant de l'acompte à la commande en €")
    acompte_pourcentage: Optional[float] = Field(default=None, description="Pourcentage d'acompte (ex: 30.0%)")
    garantie_decennale: Optional[str] = Field(
        default=None, description="Référence du contrat d'assurance décennale ou responsabilité civile"
    )
    conditions_reglement: Optional[str] = Field(
        default=None, description="Modalités de paiement (ex: 30 jours fin de mois, comptant)"
    )
    lignes: List[LigneDevisFacture] = Field(
        default_factory=list, description="Liste détaillée des postes ou lignes chiffrées"
    )


# ==============================================================================
# SCHÉMAS PYDANTIC : DOCUMENTS GÉNÉRAUX & CONTRATS
# ==============================================================================

class GeneralDocument(BaseModel):
    """Document général structuré pour synthèse universelle."""
    type_document: Literal["general"] = "general"
    titre_document: str = Field(description="Titre identifié du document")
    date: Optional[str] = Field(default=None, description="Date principale du document")
    parties_prenantes: List[str] = Field(
        default_factory=list, description="Personnes physiques, entreprises ou organismes concernés"
    )
    chiffres_cles: List[Dict[str, Any]] = Field(
        default_factory=list, description="Indicateurs chiffrés majeurs (montants, pourcentages, dates)"
    )
    points_principaux: List[str] = Field(
        default_factory=list, description="Points clés ou clauses essentielles du document"
    )
    resume: str = Field(description="Résumé global en quelques paragraphes clairs")


StructuredDocument = Union[CoproAGDocument, DevisFactureDocument, GeneralDocument]
