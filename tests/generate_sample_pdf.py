from __future__ import annotations

from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def generate_copro_sample_pdf(output_path: Path | str) -> Path:
    """
    Génère un PDF réaliste de copropriété (Procès-Verbal d'AG + Devis financier détaillé + clauses en très petits caractères)
    pour valider les 3 phases (Docling OCR + Ollama LLM + ChromaDB RAG).
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Heading1"],
        fontSize=15,
        leading=18,
        spaceAfter=10,
    )
    h2_style = ParagraphStyle(
        "ResHeader",
        parent=styles["Heading2"],
        fontSize=11.5,
        leading=14,
        spaceBefore=10,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontSize=9.5,
        leading=12.5,
        spaceAfter=6,
    )
    tiny_style = ParagraphStyle(
        "TinyClause",
        parent=styles["Normal"],
        fontSize=6.5,
        leading=8.0,
        textColor=colors.HexColor("#333333"),
        spaceBefore=4,
        spaceAfter=6,
    )

    story = []

    # PAGE 1 : PV D'ASSEMBLÉE GÉNÉRALE DE COPROPRIÉTÉ
    story.append(
        Paragraph(
            "PROCÈS-VERBAL DE L'ASSEMBLÉE GÉNÉRALE ORDINAIRE DU 15 OCTOBRE 2026",
            title_style,
        )
    )
    story.append(
        Paragraph(
            "<b>Immeuble :</b> Résidence Les Jardins d'Haussmann — 42 Avenue de la République, 75011 Paris<br/>"
            "<b>Syndic en exercice :</b> Cabinet GestionPro Immobilier (Carte Pro CPI 7501 2024 000 123)<br/>"
            "<b>Copropriétaires présents ou représentés :</b> 18 sur 22 copropriétaires, totalisant 8 450 / 10 000 tantièmes.",
            body_style,
        )
    )

    story.append(
        Paragraph(
            "Résolution n°1 : Approbation des comptes de l'exercice clos le 31/12/2025 (Majorité Article 24)",
            h2_style,
        )
    )
    story.append(
        Paragraph(
            "L'Assemblée Générale, après avoir pris connaissance du rapport financier, approuve les comptes de charges "
            "de l'exercice du 01/01/2025 au 31/12/2025 pour un montant total de <b>64 280,50 € TTC</b>.<br/>"
            "<b>Résultat du vote :</b> POUR : 8 120 tantièmes | CONTRE : 330 tantièmes (M. Leblanc) | ABSTENTION : 0 tantième.<br/>"
            "<b>Décision : Cette résolution est ADOPTÉE à la majorité de l'Article 24.</b>",
            body_style,
        )
    )

    story.append(
        Paragraph(
            "Résolution n°2 : Vote du budget prévisionnel 2027 (Majorité Article 24)",
            h2_style,
        )
    )
    story.append(
        Paragraph(
            "L'Assemblée Générale fixe le budget prévisionnel pour l'exercice du 01/01/2027 au 31/12/2027 à la somme de "
            "<b>68 500,00 € TTC</b>. Les appels de fonds seront exigibles les 1er janvier, 1er avril, 1er juillet et 1er octobre 2027.<br/>"
            "<b>Résultat du vote :</b> POUR : 8 450 tantièmes | CONTRE : 0 | ABSTENTION : 0.<br/>"
            "<b>Décision : Cette résolution est ADOPTÉE à l'unanimité des présents et représentés.</b>",
            body_style,
        )
    )

    story.append(
        Paragraph(
            "Résolution n°3 : Travaux de réfection complète de l'étanchéité de la toiture-terrasse (Majorité Article 25)",
            h2_style,
        )
    )
    story.append(
        Paragraph(
            "Après étude comparative des offres, l'Assemblée Générale décide de confier les travaux d'étanchéité de la toiture-terrasse "
            "à l'entreprise <b>TOITURE & ÉTANCHÉITÉ ÎLE-DE-FRANCE</b> selon le devis n°DEV-2026-884 d'un montant de "
            "<b>42 680,00 € HT soit 46 948,00 € TTC</b> (TVA 10%). Les honoraires de suivi syndic sont fixés à 2,0% HT (920,81 € TTC).<br/>"
            "<b>Résultat du vote :</b> POUR : 7 600 tantièmes | CONTRE : 850 tantièmes | ABSTENTION : 0.<br/>"
            "<b>Décision : Cette résolution est ADOPTÉE à la majorité absolue de l'Article 25.</b>",
            body_style,
        )
    )

    story.append(
        Paragraph(
            "Résolution n°4 : Installation d'un système de vidéosurveillance dans le hall d'entrée (Majorité Article 25)",
            h2_style,
        )
    )
    story.append(
        Paragraph(
            "Proposition d'installation de 3 caméras IP selon devis SecuritéPlus d'un montant de 6 490,00 € TTC.<br/>"
            "<b>Résultat du vote :</b> POUR : 2 100 tantièmes | CONTRE : 6 350 tantièmes | ABSTENTION : 0.<br/>"
            "<b>Décision : Cette résolution est REJETÉE (Refusée).</b>",
            body_style,
        )
    )

    story.append(Spacer(1, 6))
    story.append(
        Paragraph(
            "Clause légale (Article 42 alinéa 2 de la loi du 10 juillet 1965) - Note en très petits caractères : "
            "Les actions qui ont pour objet de contester les décisions des assemblées générales doivent, à peine de déchéance, "
            "être introduites par les copropriétaires opposants ou défaillants, dans un délai de deux mois à compter de la notification "
            "desdites décisions qui leur est faite à la diligence du syndic dans un délai d'un mois à compter de la tenue de l'assemblée générale.",
            tiny_style,
        )
    )

    # PAGE 2 : DEVIS DÉTAILLÉ AVEC TABLEAU FINANCIER & CLAUSES EN PETITS CARACTÈRES
    story.append(PageBreak())
    story.append(
        Paragraph(
            "ANNEXE : DEVIS N° DEV-2026-884 — TOITURE & ÉTANCHÉITÉ ÎLE-DE-FRANCE",
            title_style,
        )
    )
    story.append(
        Paragraph(
            "<b>Prestataire :</b> SAS Toiture & Étanchéité IDF — SIRET : 842 991 304 00018 — Qualification Qualibat 3212<br/>"
            "<b>Client :</b> Syndicat des Copropriétaires Résidence Les Jardins d'Haussmann (Représenté par Cabinet GestionPro)<br/>"
            "<b>Date d'émission :</b> 28/09/2026 — <b>Validité de l'offre :</b> 90 jours",
            body_style,
        )
    )

    table_data = [
        ["Poste", "Désignation des ouvrages", "Qté", "Unité", "P.U. HT (€)", "Total HT (€)"],
        ["Lot 1", "Installation de chantier, échafaudage périphérique et grutage", "1", "Forfait", "4 200,00", "4 200,00"],
        ["Lot 2", "Arrachage et évacuation de l'ancien complexe d'étanchéité bitumineux", "280", "m²", "28,00", "7 840,00"],
        ["Lot 3", "Fourniture et pose d'isolant thermique polyuréthane 120mm (R=5,45)", "280", "m²", "45,00", "12 600,00"],
        ["Lot 4", "Étanchéité bicouche élastomère SBS autoprotégée ardoisée Norme NF", "280", "m²", "56,00", "15 680,00"],
        ["Lot 5", "Remplacement des 6 entrées d'eaux pluviales (EEP) en plomb + crapaudines", "6", "U", "393,33", "2 360,00"],
        ["", "TOTAL HORS TAXES (HT)", "", "", "", "42 680,00 €"],
        ["", "TVA applicable (Taux réduit rénovation énergétique 10,0 %)", "", "", "", "4 268,00 €"],
        ["", "TOTAL TOUTES TAXES COMPRISES (TTC)", "", "", "", "46 948,00 €"],
    ]

    fin_table = Table(
        table_data,
        colWidths=[18 * mm, 76 * mm, 14 * mm, 16 * mm, 24 * mm, 26 * mm],
    )
    fin_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f4e78")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("ALIGN", (2, 1), (-1, -1), "RIGHT"),
                ("FONTNAME", (0, -3), (-1, -1), "Helvetica-Bold"),
                ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#e8f1f8")),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(fin_table)
    story.append(Spacer(1, 10))

    story.append(
        Paragraph(
            "<b>Échéancier de règlement des appels de fonds travaux :</b><br/>"
            "- 1er appel (30% à la commande, le 15/11/2026) : 14 084,40 € TTC<br/>"
            "- 2e appel (40% au démarrage chantier, le 15/01/2027) : 18 779,20 € TTC<br/>"
            "- Solde (30% à la réception des travaux, le 15/03/2027) : 14 084,40 € TTC",
            body_style,
        )
    )

    story.append(
        Paragraph(
            "Conditions particulières et assurances (Mentions obligatoires en petits caractères) : "
            "Assurance Responsabilité Civile et Décennale souscrite auprès d'AXA France IARD sous le contrat n° 00001092837465, "
            "valable en France métropolitaine. Retenue de garantie légale de 5% applicable jusqu'à la levée des réserves ou "
            "remplacée par une caution bancaire solidaire. Pénalités de retard chantier fixées à 150,00 € HT par jour ouvré de retard "
            "au-delà du délai contractuel de 6 semaines hors intempéries certifiées par la caisse Congés Intempéries BTP.",
            tiny_style,
        )
    )

    doc.build(story)
    return output_path


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "data" / "input" / "PV_AG_et_Devis_Copropriete_Test.pdf"
    generate_copro_sample_pdf(out)
    print(f"PDF de test généré : {out}")
