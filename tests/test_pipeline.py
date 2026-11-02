from __future__ import annotations

from pathlib import Path
from src.config import AppConfig, detect_gpu
from src.phase1_ocr import clean_docling_raw_markdown
from src.phase2_llm import (
    Phase2LLMProcessor,
    _build_deterministic_resolution_table,
    segment_pv_ag_resolutions,
)
from src.phase3_rag import Phase3RAGManager


def test_config_profiles():
    cfg_3070 = AppConfig(profile_override="rtx3070_8gb")
    assert cfg_3070.active_profile_key == "rtx3070_8gb"
    assert cfg_3070.unload_between_phases is True
    assert cfg_3070.llm_settings["num_ctx"] == 8192

    cfg_5070 = AppConfig(profile_override="rtx5070_16gb")
    assert cfg_5070.active_profile_key == "rtx5070_16gb"
    assert cfg_5070.unload_between_phases is False
    assert cfg_5070.llm_settings["num_ctx"] == 16384


def test_gpu_detection():
    gpu = detect_gpu()
    assert isinstance(gpu.available, bool)
    if gpu.available:
        assert gpu.total_vram_mb > 0


def test_doc_type_detection():
    cfg = AppConfig(profile_override="rtx3070_8gb")
    llm = Phase2LLMProcessor(cfg)

    sample_ag = "Procès-verbal de l'assemblée générale des copropriétaires. Résolution 1 : budget du syndic à la majorité de l'article 24 avec 8500 tantièmes."
    assert llm.detect_document_type(sample_ag) == "copropriete_ag"

    sample_devis = "Devis n°2026-884. SIRET 842991304. Garantie décennale. Prix unitaire HT, Total HT 42680 €, TVA 10%, Total TTC 46948 €, Acompte 30%."
    assert llm.detect_document_type(sample_devis) == "devis_facture"


def test_clean_docling_raw_markdown_and_vote_tables():
    noisy_md = """<!-- image -->
Paraphes Paraphes
## RAPPEL DE L'ORDRE DU JOUR
| Résolution n%1 Désignation du Président | Page 4 |
| Résolution n'2 Désignation des Scrutateurs | Page 4 |
| Résolution n'3 Désignation du Secrétaire de séance | Page 4 |

## RESOLUTION N' 1 DESIGNATION DU PRESIDENT
| Présents et Représentés | 148 | 62917 | voix / | 100000 | voix |
|---|---|---|---|---|---|
| Ont voté contre |  |  | voix | 100000 | voix |
| Mme ARBEY-KATO Mayumi (225) | Mme ARBEY-KATO Mayumi (225) | Mme ARBEY-KATO Mayumi (225) | Mme ARBEY-KATO Mayumi (225) | Mme ARBEY-KATO Mayumi (225) | Mme ARBEY-KATO Mayumi (225) |

## RESOLUTION NP 2 DESIGNATION DES SCRUTATEURS
Cette résolution est adoptée.

## DESIGNATION DU SECRETAIRE DE SEANCE
Cette résolution est adoptée.
"""
    cleaned = clean_docling_raw_markdown(noisy_md)
    assert "<!-- image -->" not in cleaned
    assert "Paraphes Paraphes" not in cleaned
    assert "| Ont voté contre | 0 copropriétaire | 0 / 100000 voix |" in cleaned
    assert "## RESOLUTION N° 1 DESIGNATION DU PRESIDENT" in cleaned
    assert "## RESOLUTION N° 2 DESIGNATION DES SCRUTATEURS" in cleaned
    assert "## RESOLUTION N° 3 : DESIGNATION DU SECRETAIRE DE SEANCE" in cleaned

    _, segments, _ = segment_pv_ag_resolutions(cleaned)
    assert [s.num for s in segments] == [1, 2, 3]
    table = _build_deterministic_resolution_table(segments)
    assert "**Résolution 1**" in table
    assert "**Résolution 2**" in table
    assert "**Résolution 3**" in table


def test_phase3_markdown_chunking():
    cfg = AppConfig(profile_override="rtx3070_8gb")
    rag = Phase3RAGManager(cfg)

    sample_structured_md = """# Document Structuré : PV_AG_Test

## [Résolution 1] - [Approbation des comptes 2025] - [Voté]
L'Assemblée Générale approuve les comptes de l'exercice clos pour un montant de 64 280,50 € TTC.
Vote : 8120 tantièmes POUR.

## [Résolution 2] - [Travaux d'étanchéité toiture] - [Voté]
Travaux confiés à Toiture IDF selon devis de 46 948,00 € TTC.
| Poste | Désignation | Total HT |
| --- | --- | --- |
| Lot 1 | Échafaudage | 4 200,00 € |
| Lot 2 | Étanchéité | 38 480,00 € |

## [Résolution 3] - [Vidéosurveillance hall] - [Refusé]
Rejeté à 6350 tantièmes contre.
"""

    chunks = rag.split_structured_markdown(
        structured_markdown=sample_structured_md,
        doc_name="PV_AG_Test",
        doc_type="copropriete_ag",
    )
    assert len(chunks) == 3
    assert "[Résolution 1]" in chunks[0].section_title
    assert "64 280,50 €" in chunks[0].content
    assert "[Résolution 2]" in chunks[1].section_title
    assert "| Lot 1 | Échafaudage |" in chunks[1].content
    assert "[Résolution 3]" in chunks[2].section_title
    assert "Refusé" in chunks[2].section_title


def test_targeted_resolution_rag_search():
    cfg = AppConfig(profile_override="rtx3070_8gb")
    rag = Phase3RAGManager(cfg)

    sample_md = """# Document Structuré : PV_Test_RAG

## [Résolution 1] - [Approbation des comptes 2025] - [Voté]
L'Assemblée Générale approuve les comptes de l'exercice pour un montant de 64 280,50 € TTC.

## [Résolution 7] - [Travaux d'étanchéité toiture terrasse] - [Voté]
Travaux confiés à la société Toiture IDF selon devis n°2026-884 d'un montant de 46 948,00 € TTC.
| Poste | Total HT |
| Échafaudage | 4 200 € |
| Étanchéité | 38 480 € |

## [Résolution 12] - [Installation de bornes de recharge électrique] - [Refusé]
L'assemblée générale décide de rejeter ce projet de bornes de recharge.
"""
    rag.ingest_markdown(sample_md, doc_stem="PV_Test_RAG", doc_type="copropriete_ag")

    # Tester les requêtes ciblées sur résolutions
    res7_hits = rag.search("résolution 7", top_k=2, filter_doc="PV_Test_RAG")
    assert len(res7_hits) > 0
    assert "[Résolution 7]" in res7_hits[0]["metadata"].get("section", "")
    assert res7_hits[0]["score"] > 1.0

    res12_hits = rag.search("c est quoi la resolution 12 ?", top_k=2, filter_doc="PV_Test_RAG")
    assert len(res12_hits) > 0
    assert "[Résolution 12]" in res12_hits[0]["metadata"].get("section", "")


def test_table_exporter():
    from src.table_exporter import TableExporter

    cfg = AppConfig(profile_override="rtx3070_8gb")
    exporter = TableExporter(cfg)

    sample_text = """
## [Résolution 2] Devis Travaux Toiture
| Poste | Désignation | Montant HT | TVA | Total TTC |
| --- | --- | --- | --- | --- |
| 01 | Dépose ancien complexe | 4 200 € | 10 % | 4 620 € |
| 02 | Étanchéité bicouche | 38 480 € | 10 % | 42 328 € |

## Résultat Vote
| Résolution | Pour | Contre | Abstention |
| --- | --- | --- | --- |
| Résolution 2 | 8 120 | 500 | 200 |
"""
    parsed = exporter.extract_from_markdown(sample_text)
    assert len(parsed) == 2
    assert parsed[0].category == "devis_financier"
    assert parsed[1].category == "vote_resolution"

    paths = exporter.export_all("test_export", parsed)
    assert paths["excel"].exists()
    assert paths["db"].exists()
    assert len(paths["csvs"]) == 2


def test_structured_extractor_and_pydantic_schemas():
    from src.schemas import CoproAGDocument, DevisFactureDocument
    from src.structured_extractor import StructuredExtractor, parse_french_amount, parse_votes_from_body

    # Test parseurs déterministes
    assert parse_french_amount("Le montant s'élève à 965.047,79 € TTC.") == 965047.79
    assert parse_french_amount("Total TTC : 46 948,00 euros") == 46948.00

    vote_body = """
| Présents et Représentés | 151 copropriétaire(s) | 63899 / 100000 voix |
| --- | --- | --- |
| Ont voté contre | - | 654 / 100000 voix |
| Abstentions | 3 copropriétaire(s) | 1349 / 100000 voix |
| Ont voté pour | 147 copropriétaire(s) | 61896 / 100000 voix |
"""
    pour, contre, abst, total = parse_votes_from_body(vote_body)
    assert pour == 61896
    assert contre == 654
    assert abst == 1349
    assert total == 63899

    cfg = AppConfig(profile_override="rtx3070_8gb")
    extractor = StructuredExtractor(cfg)

    sample_raw = """
## NEXITY PARIS IGH - Syndic
ADRESSE DE L'IMMEUBLE AGATE 19 RUE BOBILLOT 75013 PARIS
Le mercredi 13 avril 2022

## RESOLUTION N° 1 DESIGNATION DU PRESIDENT DE SEANCE
Clé 0003-1 Charges communes
Ont voté pour : 61120 voix. Ont voté contre : 0 voix. Abstentions : 1797 voix. Total voix : 62917.
Cette résolution est adoptée.

## RESOLUTION N° 2 TRAVAUX DE REFECTION DE TOITURE
L'assemblée générale approuve les travaux selon devis de 46 948,00 € TTC.
Ont voté pour : 58000 voix. Ont voté contre : 3000 voix. Abstentions : 1000 voix.
Cette résolution est adoptée.

## RESOLUTION N° 3 VIDEOSURVEILLANCE
Cette résolution est rejetée.
Ont voté contre : 45000 voix.
"""
    doc = extractor.extract_copro_ag(sample_raw, sample_raw, doc_stem="test_ag")
    assert isinstance(doc, CoproAGDocument)
    assert "AGATE" in doc.nom_copropriete
    assert "75013" in doc.nom_copropriete
    assert doc.syndic == "NEXITY PARIS IGH"
    assert doc.nombre_resolutions == 3
    assert doc.nombre_resolutions_votees == 2
    assert doc.nombre_resolutions_refusees == 1
    assert doc.total_budget_ou_travaux_votes_ttc == 46948.00

    assert doc.resolutions[0].numero == 1
    assert doc.resolutions[0].statut == "Voté"
    assert doc.resolutions[0].votes_pour == 61120

    assert doc.resolutions[1].numero == 2
    assert doc.resolutions[1].statut == "Voté"
    assert doc.resolutions[1].montant_vote_ttc == 46948.00

    assert doc.resolutions[2].numero == 3
    assert doc.resolutions[2].statut == "Refusé"

    # Test export et re-lecture JSON certifié
    json_path = extractor.save_json(doc, "test_ag")
    assert json_path.exists()
    reloaded = CoproAGDocument.model_validate_json(json_path.read_text(encoding="utf-8"))
    assert reloaded.nombre_resolutions == 3
    assert reloaded.total_budget_ou_travaux_votes_ttc == 46948.00


def test_option_c_multi_engine_and_smart_router():
    from src.phase1_ocr import Phase1DoclingExtractor, is_scanned_pdf
    from tests.generate_sample_pdf import generate_copro_sample_pdf

    cfg = AppConfig(profile_override="rtx3070_8gb")
    p1 = Phase1DoclingExtractor(cfg)

    # 1. Générer et tester le PDF vectoriel de test
    test_pdf = cfg.get_path("input_dir") / "test_option_c_sample.pdf"
    generate_copro_sample_pdf(test_pdf)

    # Vérifier le routeur intelligent
    assert is_scanned_pdf(test_pdf) is False

    # 2. Test du moteur PyMuPDF4LLM (haute vitesse, 0 VRAM)
    res_mupdf = p1.extract_pdf(test_pdf, pipeline_engine="pymupdf4llm")
    assert res_mupdf.num_pages >= 2
    assert len(res_mupdf.markdown_content) > 1000
    assert "RESOLUTION N° 1" in res_mupdf.markdown_content
    assert res_mupdf.elapsed_seconds < 10.0  # Ultra rapide

    # 3. Test du mode 'auto' (doit router automatiquement vers pymupdf4llm sur PDF numérique)
    res_auto = p1.extract_pdf(test_pdf, pipeline_engine="auto")
    assert res_auto.num_pages >= 2
    assert len(res_auto.markdown_content) > 1000
    assert "RESOLUTION N° 1" in res_auto.markdown_content


def test_query_expander_and_lexicon():
    from src.query_expander import detect_sql_intent, expand_query

    # Test expansion vocabulaire profane -> technique
    expanded, concepts = expand_query("C'est quoi les travaux sur le toit et la fuite ?")
    assert "toit" in concepts or "fuite" in concepts
    assert "toiture" in expanded or "étanchéité" in expanded

    # Test détection d'intention SQL
    assert detect_sql_intent("Quel est le total des travaux votés ?") is True
    assert detect_sql_intent("Combien au total ?") is True
    assert detect_sql_intent("Quel est le projet le plus cher ?") is True
    assert detect_sql_intent("Qui a été désigné président de séance ?") is False


def test_sql_query_engine():
    from src.sql_query_engine import SqlQueryEngine

    cfg = AppConfig(profile_override="rtx3070_8gb")
    engine = SqlQueryEngine(cfg)

    # Sécurité SQL : rejet des modifications
    assert engine.execute_safe_sql("PV_AG2022", "DROP TABLE master_resolutions;") is None
    assert engine.execute_safe_sql("PV_AG2022", "DELETE FROM master_resolutions;") is None

    # Test calcul exact sur PV_AG2022 s'il existe
    res_calc = engine.answer_calculation_query("Quel est le total des travaux votés ?", "PV_AG2022")
    if res_calc is not None:
        assert res_calc["is_sql"] is True
        assert res_calc["confidence"] == 1.0
        assert "€ TTC" in res_calc["answer"]


def test_faq_generator():
    from src.faq_generator import generate_faq

    cfg = AppConfig(profile_override="rtx3070_8gb")
    faq = generate_faq("PV_AG2022", cfg)
    assert isinstance(faq, list)
    if faq:
        assert "question" in faq[0]
        assert "answer" in faq[0]
        assert "icon" in faq[0]





