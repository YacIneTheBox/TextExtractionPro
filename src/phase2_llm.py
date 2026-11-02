from __future__ import annotations

import logging
import re
import subprocess
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from src.config import AppConfig
from src.vram_manager import unload_ollama_models

logger = logging.getLogger(__name__)


@dataclass
class Phase2Result:
    structured_md_path: Path
    summary_md_path: Path
    summary_txt_path: Path
    structured_markdown: str
    executive_summary: str
    model_used: str
    detected_doc_type: str
    elapsed_seconds: float


@dataclass
class ResolutionSegment:
    num: int
    kind: str           # "Résolution" ou "Point d'information"
    raw_title: str
    raw_body: str
    status: str         # "Voté", "Refusé", "Sans objet", "Sans vote (Point d'information)", "Vote multiple"


PROMPT_PREAMBULE_AG = """Tu es un expert en syndic de copropriété en France.
Voici le préambule d'un Procès-Verbal d'Assemblée Générale (avant la Résolution n°1).
Restructure uniquement les informations d'en-tête et la feuille de présence (Copropriété, Adresse, Date, Syndic, Nombre de copropriétaires présents/représentés et absents avec leurs tantièmes, liste des absents).
IMPORTANT :
- Ne recopie PAS le tableau "Rappel de l'ordre du jour" (car toutes les résolutions détaillées suivent juste après).
- N'utilise que des sous-titres de niveau 3 (`###`). N'utilise JAMAIS `##`.
- Conserve intégralement la liste des copropriétaires absents et leurs tantièmes.
- Réponds uniquement en Markdown pur sans texte d'introduction."""

PROMPT_BATCH_RESOLUTIONS_AG = """Tu es un expert juridique et comptable en copropriété en France.
On te fournit une ou plusieurs résolutions d'un Procès-Verbal d'Assemblée Générale balisées par `<RES id="X"> ... </RES>`.

RÈGLES ABSOLUES ET STRICTES :
1. Pour chaque bloc `<RES id="X">`, tu dois renvoyer le contenu restructuré à l'intérieur des MÊMES balises `<RES id="X"> ... </RES>`.
2. NE MODIFIE JAMAIS l'attribut `id="X"`, ne fusionne jamais deux `<RES>`, et n'en saute aucun.
3. À l'intérieur d'un bloc `<RES id="X">`, n'utilise JAMAIS de titre `##` (niveau 2). Utilise uniquement `###` (niveau 3) pour les sous-votes ou sous-parties (ex: `### Vote sur la candidature de...`, `### Programme A / B / C`, `### Vote sur la proposition 1 / 2 / 3`).
4. INTERPRÉTATION DES TABLEAUX DE VOTE :
   - Dans `| Catégorie | X copropriétaire(s) | Y / 100000 voix |`, `X` est le nombre de copropriétaires et `Y` est le nombre de voix (tantièmes) sur 100 000.
   - Quand une ligne indique `0 copropriétaire | 0 / 100000 voix`, cela signifie **0 voix** (et NON 100 000 voix !).
   - Ne recalcule pas et n'invente aucune note d'incohérence mathématique : reproduis fidèlement les chiffres de vote (Pour, Contre, Abstentions), les majorités (Article 24, 25, 26), les montants en euros (€) et les listes de copropriétaires opposants ou abstentionnistes.
5. Si une résolution comporte plusieurs propositions ou programmes chiffrés (ex: Programme A, B, C ou plusieurs candidats), conserve TOUS les détails chiffrés et TOUS les sous-votes dans l'ordre exact.
6. Réponds uniquement avec les blocs `<RES id="X"> ... </RES>` successifs, sans aucun commentaire autour."""

PROMPTS_STRUCTURATION_AUTRES = {
    "devis_facture": """Tu es un expert en analyse financière et technique de devis/factures du bâtiment et de copropriété.
Ta mission est de nettoyer et restructurer ce texte Markdown issu d'un OCR de devis ou facture.

RÈGLES STRICTES :
1. Supprime le bruit d'OCR (en-têtes répétés à chaque page, numéros de page isolés), mais CONSERVE les informations importantes écrites en petits caractères (SIRET, assurances décennales, pénalités, conditions de règlement, retenues de garantie).
2. Structure le document avec des titres de niveau 2 (`##`) clairs :
   - ## [Identification] - [Nom du Prestataire & Client] - [Devis N° / Date]
   - ## [Poste / Lot X] - [Intitulé des travaux ou prestations] - [Sous-total HT/TTC]
   - ## [Récapitulatif Financier] - [Total HT / TVA / Total TTC]
   - ## [Conditions & Garanties] - [Validité, Acompte, Assurance Décennale]
3. PRÉSERVE INTÉGRALEMENT tous les tableaux financiers en format tableau Markdown (Désignation, Quantité, Unité, Prix Unitaire HT, Total HT, TVA). Vérifie que chaque ligne chiffrée est conservée.
4. Réponds UNIQUEMENT avec le Markdown restructuré, sans texte d'introduction ni bloc de code englobant.""",

    "general": """Tu es un expert en structuration documentaire pour système RAG (Retrieval-Augmented Generation).
Ta mission est de nettoyer et restructurer ce texte Markdown issu d'un OCR.

RÈGLES STRICTES :
1. Supprime le bruit d'OCR (en-têtes/pieds de page répétés, artefacts de scan).
2. Structure logiquement chaque partie du document avec des titres de niveau 2 explicites :
   ## [Section X] - [Titre thématique précis]
3. Si le document contient des tableaux financiers ou devis, conserve-les INTÉGRALEMENT en tableaux Markdown propres.
4. Conserve toutes les données chiffrées, dates, noms propres et clauses spécifiques (même issues de notes en bas de page).
5. Réponds UNIQUEMENT avec le Markdown restructuré, sans texte d'introduction.""",
}

PROMPT_SYNTHESE = """Tu es un analyste expert en gestion immobilière, copropriété et finance.
À partir des données complètes du document ci-dessous, rédige une SYNTHÈSE EXÉCUTIVE claire, fidèle et 100% exhaustive permettant de retrouver n'importe quelle information en quelques secondes.

RÈGLES STRICTES :
1. CONSERVE LES NUMÉROS EXACTS DES RÉSOLUTIONS (de la 1ère à la dernière résolution, sans jamais en sauter ni changer leur numéro).
2. Ne modifie aucun montant financier en euros (€) ni aucun résultat de vote (Adoptée / Rejetée / Sans objet).
3. Structure ta synthèse ainsi :
   - **1. Fiche d'Identité** (Type de document, Date, Immeuble/Adresse, Syndic, Présence en tantièmes, Président/Scrutateurs/Secrétaire élus).
   - **2. Décisions Financières, Budgets & Travaux Majeurs** (Comptes approuvés, budgets prévisionnels, travaux votés ou rejetés avec détail des programmes/montants TTC, emprunts, saisies immobilières, etc.).
   - **3. Gouvernance & Vie de l'Immeuble** (Conseil syndical élu, seuils de consultation et mise en concurrence, quitus, autorisations diverses).
   - **4. Points d'Attention & Clauses Légales** (Délais de contestation art. 42, conditions d'emprunt, assurances, etc.)."""


def _strip_thinking_and_fences(text: str) -> str:
    """Supprime les blocs <think>...</think> et les balises ```markdown englobantes."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if cleaned.startswith("```markdown"):
        cleaned = cleaned[len("```markdown") :].strip()
    elif cleaned.startswith("```md"):
        cleaned = cleaned[len("```md") :].strip()
    elif cleaned.startswith("```"):
        cleaned = cleaned[3:].strip()
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3].strip()
    return cleaned


def _markdown_to_readable_txt(md_text: str) -> str:
    """Convertit une synthèse Markdown en fichier texte (.txt) propre et agréable à lire."""
    lines = []
    for line in md_text.splitlines():
        if line.startswith("# "):
            title = line[2:].strip().upper()
            lines.append("=" * len(title))
            lines.append(title)
            lines.append("=" * len(title))
        elif line.startswith("## "):
            subtitle = line[3:].strip()
            lines.append("")
            lines.append(subtitle)
            lines.append("-" * len(subtitle))
        elif line.startswith("### "):
            lines.append(f"\n>> {line[4:].strip()}")
        else:
            lines.append(line.replace("**", ""))
    return "\n".join(lines).strip() + "\n"


def _detect_resolution_status(kind: str, body: str) -> str:
    """Détermine de manière fiable le statut de vote d'une résolution à partir de son texte OCR."""
    low = body.lower()
    if "point d'information" in kind.lower():
        return "Sans vote (Point d'information)"
    if "devient sans objet" in low or "sans objet" in low:
        return "Sans objet"

    # Compter les mentions d'adoption et de rejet
    adopted = len(
        re.findall(
            r"cette\s+r[ée]solution\s+est\s+adopt[ée]e|l['’]assembl[ée]e\s+g[ée]n[ée]rale\s+d[ée]signe",
            low,
        )
    )
    rejected = len(
        re.findall(r"cette\s+r[ée]solution\s+est\s+rejet[ée]e|cette\s+r[ée]solution\s+est\s+refus[ée]e", low)
    )

    if adopted > 0 and rejected > 0:
        return "Vote multiple (Adopté / Rejeté selon proposition)"
    if rejected > 0 and adopted == 0:
        return "Refusé"
    if adopted > 0:
        return "Voté"
    if "prend acte" in low or "prend bonne note" in low:
        return "Sans vote (Prise d'acte)"
    return "Voté"


def _clean_resolution_title(raw_title: str, num: int) -> str:
    """Nettoie le titre d'une résolution (supprime les répétitions OCR du type 'RESOLUTION N° 2 : ...')."""
    t = re.sub(
        rf"^\s*(?:##\s*)?(?:RESOLUTION|POINT\s+D['’]INFORMATION)\s*(?:N[°oO'’%pP\*]?|n[°oO'’%pP\*]?)?\s*{num}\b\s*[:\-]?",
        "",
        raw_title,
        flags=re.IGNORECASE,
    ).strip()
    t = re.sub(
        rf"\b(RESOLUTION|POINT D['’]INFORMATION)\s*(?:N[°oO'’%pP\*]?|n[°oO'’%pP\*]?)?\s*{num}\b\s*[:\-]?",
        "",
        t,
        flags=re.IGNORECASE,
    ).strip()
    t = re.sub(r"\s+", " ", t).strip(" :-")
    half = len(t) // 2
    if half > 10 and t[:half].strip().lower() == t[half:].strip(" :-").lower():
        t = t[:half].strip()
    if not t:
        return f"Résolution n°{num}"
    if t.isupper() and len(t) > 12:
        t = t.capitalize()
    return t


def segment_pv_ag_resolutions(raw_markdown: str) -> Tuple[str, List[ResolutionSegment], str]:
    """
    Découpe de façon 100% déterministe un PV d'AG en :
      1. Préambule (avant la Résolution N° 1 du procès-verbal)
      2. Liste ordonnée des Résolutions [1..N] avec leurs numéros officiels verrouillés
      3. Clôture / Signatures (après la dernière résolution)
    """
    lines = raw_markdown.splitlines()

    # Trouver les titres dans le Rappel de l'Ordre du Jour pour enrichir les titres tronqués si besoin
    odj_titles: Dict[int, str] = {}
    for l in lines[:130]:
        m = re.search(
            r"(?:RESOLUTION|POINT D'INFORMATION)\s+N°\s*(\d+)\s*[:\-]?\s*([^|]+)",
            l,
            flags=re.IGNORECASE,
        )
        if m:
            num = int(m.group(1))
            cand = m.group(2).strip()
            if len(cand) > 5 and num not in odj_titles:
                odj_titles[num] = cand

    # Trouver la ligne où commence réellement la Résolution N° 1 du corps du PV
    start_idx = None
    for i, l in enumerate(lines):
        if re.match(r"^##\s+RESOLUTION\s+N°\s*1\b", l.strip(), flags=re.IGNORECASE):
            start_idx = i
            break

    if start_idx is None:
        return "", [], ""

    preambule = "\n".join(lines[:start_idx]).strip()

    # Repérer toutes les entêtes de résolutions dans l'ordre croissant
    res_starts: List[Tuple[int, int, str, str]] = []
    current_num = 0
    for i in range(start_idx, len(lines)):
        s = lines[i].strip()
        m = re.match(
            r"^##\s+(RESOLUTION|POINT D'INFORMATION)\s+N°\s*(\d+)\b\s*[:\-]?\s*(.*)$",
            s,
            flags=re.IGNORECASE,
        )
        if m:
            kind_raw = m.group(1).upper()
            num = int(m.group(2))
            rest_title = m.group(3).strip()
            if num > current_num:
                current_num = num
                kind_label = (
                    "Point d'information" if "INFORMATION" in kind_raw else "Résolution"
                )
                if len(rest_title) < 5 and num in odj_titles:
                    rest_title = odj_titles[num]
                res_starts.append((i, num, kind_label, rest_title))

    if not res_starts:
        return "", [], ""

    # Trouver où commence la clôture finale (ex: "L'ordre du jour étant épuisé" ou "RAPPEL DE L'ARTICLE 42")
    cloture_start_idx = len(lines)
    last_res_line = res_starts[-1][0]
    for i in range(last_res_line + 1, len(lines)):
        s = lines[i].strip()
        if re.search(
            r"l['’]ordre\s+du\s+jour\s+[ée]tant\s+[ée]puis[ée]|rappel\s+de\s+l['’]article\s+42",
            s,
            flags=re.IGNORECASE,
        ):
            cloture_start_idx = i
            break

    segments: List[ResolutionSegment] = []
    for idx_pos, (line_idx, num, kind_label, raw_title) in enumerate(res_starts):
        next_line_idx = (
            res_starts[idx_pos + 1][0]
            if (idx_pos + 1) < len(res_starts)
            else cloture_start_idx
        )
        body_lines = lines[line_idx + 1 : next_line_idx]
        # Si le titre était sur la ligne suivante (ex: ligne "## RESOLUTION N° 16" suivie du titre)
        if not raw_title and body_lines:
            for b_i, bl in enumerate(body_lines[:4]):
                bl_s = bl.strip()
                if bl_s and not re.match(r"^Page\s+\d+", bl_s, flags=re.IGNORECASE):
                    raw_title = bl_s.lstrip("#").strip()
                    body_lines = body_lines[b_i + 1 :]
                    break

        body_text = "\n".join(body_lines).strip()
        clean_title = _clean_resolution_title(raw_title or odj_titles.get(num, ""), num)
        status = _detect_resolution_status(kind_label, body_text)
        segments.append(
            ResolutionSegment(
                num=num,
                kind=kind_label,
                raw_title=clean_title,
                raw_body=body_text,
                status=status,
            )
        )

    cloture = "\n".join(lines[cloture_start_idx:]).strip()
    return preambule, segments, cloture


def _demote_internal_h2(md_body: str, res_num: int) -> str:
    """
    Garantit qu'aucun titre '## ' interne généré par le LLM à l'intérieur d'une résolution
    ne puisse créer une fausse résolution ou décaler la numérotation :
    - Supprime un éventuel titre redondant répétant la résolution elle-même
    - Convertit tous les autres '#' ou '##' internes en '###'.
    """
    out_lines: List[str] = []
    for idx, line in enumerate(md_body.splitlines()):
        s = line.strip()
        if idx < 2 and re.match(
            rf"^#{{1,3}}\s*\[?(?:R[ée]solution|Point d'information)\s*(?:n°\s*)?{res_num}\b",
            s,
            flags=re.IGNORECASE,
        ):
            continue
        if s.startswith("## "):
            out_lines.append("### " + s[3:].strip())
        elif s.startswith("# "):
            out_lines.append("### " + s[2:].strip())
        else:
            out_lines.append(line)
    return "\n".join(out_lines).strip()


def _build_deterministic_resolution_table(segments: List[ResolutionSegment]) -> str:
    """
    Construit de manière 100% déterministe le tableau récapitulatif de TOUTES les résolutions (1 à N)
    avec leur numéro exact, leur intitulé officiel, les montants clés détectés et le statut exact.
    """
    rows = [
        "| N° Officiel | Type | Intitulé de la Résolution | Montant(s) / Chiffres Clés | Statut / Décision |",
        "| :---: | :--- | :--- | :--- | :--- |",
    ]
    for seg in segments:
        # Extraire jusqu'à 3 montants en € présents dans le corps ou le titre
        full_txt = f"{seg.raw_title}\n{seg.raw_body}"
        amounts = re.findall(r"\b\d[\d\s\.]*(?:,\d{2})?\s*€(?:\s*(?:HT|TTC))?", full_txt)
        clean_amounts: List[str] = []
        for a in amounts:
            a_norm = re.sub(r"\s+", " ", a.strip())
            if a_norm not in ("0.00 €", "0,00 €", "€") and a_norm not in clean_amounts:
                clean_amounts.append(a_norm)
        amounts_str = " / ".join(clean_amounts[:3]) if clean_amounts else "-"
        rows.append(
            f"| **Résolution {seg.num}** | {seg.kind} | {seg.raw_title} | {amounts_str} | **{seg.status}** |"
        )
    return "\n".join(rows)


class Phase2LLMProcessor:
    """
    Phase 2 : Nettoyage, structuration sémantique verrouillée par numéro de résolution
    (## [Résolution X]...) et synthèse exécutive complète via Ollama.
    """

    def __init__(self, config: AppConfig):
        self.config = config
        self.host = self.config.llm_settings.get("ollama_host", "http://127.0.0.1:11434")

    def ensure_ollama_running(self) -> bool:
        """Vérifie si le serveur Ollama répond, sinon le démarre automatiquement en arrière-plan."""
        if self._ping_ollama():
            return True

        logger.info("Serveur Ollama inactif. Démarrage automatique de 'ollama serve'...")
        try:
            subprocess.Popen(
                ["ollama", "serve"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            for _ in range(15):
                time.sleep(1)
                if self._ping_ollama():
                    logger.info("Serveur Ollama démarré avec succès.")
                    return True
        except Exception as e:
            logger.error(f"Impossible de démarrer 'ollama serve' : {e}")
        return False

    def _ping_ollama(self) -> bool:
        try:
            req = urllib.request.Request(f"{self.host.rstrip('/')}/api/tags", method="GET")
            with urllib.request.urlopen(req, timeout=2) as resp:
                return resp.status == 200
        except Exception:
            return False

    def list_installed_models(self) -> List[str]:
        """Retourne la liste des modèles Ollama installés localement."""
        self.ensure_ollama_running()
        try:
            import ollama

            client = ollama.Client(host=self.host)
            resp = client.list()
            models = getattr(resp, "models", None) or resp.get("models", [])
            names = []
            for m in models:
                name = getattr(m, "model", None) or getattr(m, "name", None) or m.get("model") or m.get("name")
                if name:
                    names.append(name)
            return names
        except Exception as e:
            logger.warning(f"Impossible de lister les modèles Ollama : {e}")
            return []

    def select_best_model(self, model_override: Optional[str] = None) -> str:
        """Sélectionne le meilleur modèle disponible selon le profil GPU actif."""
        if model_override:
            return model_override

        installed = self.list_installed_models()
        preferred = self.config.llm_settings.get("preferred_models", [])

        for pref in preferred:
            if pref in installed:
                return pref
            pref_base = pref.split(":")[0]
            for inst in installed:
                if inst.startswith(pref_base):
                    return inst

        if installed:
            return installed[0]

        return self.config.llm_settings.get("recommended_pull", "qwen3.5:9b")

    def detect_document_type(self, raw_markdown: str) -> str:
        """Détecte automatiquement s'il s'agit d'un PV d'AG de copropriété, d'un devis/facture, ou autre."""
        sample = raw_markdown[:15000].lower()
        ag_keywords = [
            "résolution", "resolution", "assemblée générale", "tantièmes",
            "syndic", "copropriétaires", "article 24", "article 25",
        ]
        devis_keywords = [
            "devis", "facture", "prix unitaire", "total ht",
            "total ttc", "tva", "acompte", "décennale", "siret",
        ]

        ag_score = sum(1 for kw in ag_keywords if kw in sample)
        devis_score = sum(1 for kw in devis_keywords if kw in sample)

        if ag_score >= 2 and ag_score >= devis_score:
            return "copropriete_ag"
        if devis_score >= 3:
            return "devis_facture"
        return "general"

    def _split_into_manageable_blocks(self, markdown_text: str, max_chars: int) -> List[str]:
        """Découpe un document général ou devis sans couper au milieu d'un tableau Markdown."""
        if len(markdown_text) <= max_chars:
            return [markdown_text]

        blocks: List[str] = []
        current_lines: List[str] = []
        current_len = 0
        in_table = False

        for line in markdown_text.splitlines():
            stripped = line.strip()
            is_table_line = stripped.startswith("|") and stripped.endswith("|")
            is_heading = stripped.startswith("#")

            should_split = (
                current_len + len(line) > max_chars
                and not in_table
                and (is_heading or current_len >= int(max_chars * 0.85))
            )

            if should_split and current_lines:
                blocks.append("\n".join(current_lines))
                current_lines = [line]
                current_len = len(line) + 1
            else:
                current_lines.append(line)
                current_len += len(line) + 1

            in_table = is_table_line

        if current_lines:
            blocks.append("\n".join(current_lines))

        return blocks

    def _call_ollama(self, model: str, system_prompt: str, user_content: str) -> str:
        import ollama

        self.ensure_ollama_running()
        client = ollama.Client(host=self.host)

        num_ctx = int(self.config.llm_settings.get("num_ctx", 8192))
        temperature = float(self.config.llm_settings.get("temperature", 0.1))
        keep_alive = self.config.llm_settings.get("keep_alive", "5m")

        kwargs = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "options": {
                "num_ctx": num_ctx,
                "temperature": temperature,
            },
            "keep_alive": keep_alive,
        }

        try:
            response = client.chat(**kwargs, think=False)
        except TypeError:
            response = client.chat(**kwargs)
        except Exception:
            response = client.chat(**kwargs)

        msg = getattr(response, "message", None) or response.get("message", {})
        content = getattr(msg, "content", None) or msg.get("content", "")
        return _strip_thinking_and_fences(content)

    def _process_pv_ag_with_locked_resolutions(
        self,
        raw_markdown: str,
        doc_stem: str,
        model: str,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> Tuple[str, str]:
        """
        Traitement spécialisé PV d'AG avec verrouillage déterministe des numéros et de l'ordre des résolutions :
        - Chaque résolution [1..N] garde son numéro officiel exact et sa position exacte.
        - Aucun sous-vote ne peut devenir une résolution de niveau 2.
        - La synthèse finale inclut le tableau exhaustif des N résolutions sans aucune omission.
        """
        preambule, segments, cloture = segment_pv_ag_resolutions(raw_markdown)

        # Si le document n'a pas de résolutions numérotées détectables, fallback sur le découpage classique
        if len(segments) < 2:
            return self._process_generic_blocks(
                raw_markdown=raw_markdown,
                doc_stem=doc_stem,
                detected_type="copropriete_ag",
                model=model,
                progress_callback=progress_callback,
            )

        structured_sections: List[str] = [f"# Document Structuré : {doc_stem}"]

        # 1. Structuration du préambule (Feuille de présence, Absents, Contexte)
        if preambule:
            if progress_callback:
                progress_callback(
                    f"Phase 2 (LLM {model}) : Structuration de l'en-tête et de la feuille de présence..."
                )
            preambule_clean = self._call_ollama(
                model=model,
                system_prompt=PROMPT_PREAMBULE_AG,
                user_content=preambule[:8000],
            )
            preambule_clean = _demote_internal_h2(preambule_clean, res_num=0)
            structured_sections.append(
                f"## [Informations Générales] - En-tête et Feuille de Présence\n\n{preambule_clean}"
            )

        # 2. Regroupement des résolutions complètes en lots de taille maîtrisée (~6500 car. max par lot)
        batches: List[List[ResolutionSegment]] = []
        current_batch: List[ResolutionSegment] = []
        current_chars = 0
        max_batch_chars = min(6500, int(self.config.llm_settings.get("max_section_chars", 12000) * 0.6))

        for seg in segments:
            seg_len = len(seg.raw_body) + len(seg.raw_title) + 100
            if current_batch and (current_chars + seg_len > max_batch_chars or len(current_batch) >= 4):
                batches.append(current_batch)
                current_batch = [seg]
                current_chars = seg_len
            else:
                current_batch.append(seg)
                current_chars += seg_len
        if current_batch:
            batches.append(current_batch)

        structured_by_num: Dict[int, str] = {}

        for b_idx, batch in enumerate(batches, start=1):
            nums_str = ", ".join(str(s.num) for s in batch)
            if progress_callback:
                progress_callback(
                    f"Phase 2 (LLM {model}) : Structuration verrouillée des Résolutions n° {nums_str} (lot {b_idx}/{len(batches)})..."
                )

            batch_input_parts = []
            for seg in batch:
                batch_input_parts.append(
                    f'<RES id="{seg.num}" type="{seg.kind}" titre="{seg.raw_title}" statut="{seg.status}">\n'
                    f"{seg.raw_body}\n"
                    f"</RES>"
                )
            batch_prompt = "\n\n".join(batch_input_parts)
            llm_out = self._call_ollama(
                model=model,
                system_prompt=PROMPT_BATCH_RESOLUTIONS_AG,
                user_content=batch_prompt,
            )

            # Extraire chaque <RES id="X">...</RES> renvoyé par le LLM
            for seg in batch:
                pattern = rf'<RES\s+id=["\']?{seg.num}["\']?[^>]*>(.*?)</RES>'
                m = re.search(pattern, llm_out, flags=re.DOTALL | re.IGNORECASE)
                if m and len(m.group(1).strip()) > 20:
                    body_cleaned = _demote_internal_h2(m.group(1).strip(), res_num=seg.num)
                elif len(batch) == 1 and len(llm_out.strip()) > 20:
                    # Si le lot ne contenait qu'une seule résolution et que le LLM a omis la balise <RES>
                    raw_stripped = re.sub(r"</?RES[^>]*>", "", llm_out).strip()
                    body_cleaned = _demote_internal_h2(raw_stripped, res_num=seg.num)
                else:
                    # Fallback individuel garanti sur cette résolution précise
                    single_out = self._call_ollama(
                        model=model,
                        system_prompt=PROMPT_BATCH_RESOLUTIONS_AG,
                        user_content=(
                            f'<RES id="{seg.num}" type="{seg.kind}" titre="{seg.raw_title}" statut="{seg.status}">\n'
                            f"{seg.raw_body}\n</RES>"
                        ),
                    )
                    raw_stripped = re.sub(r"</?RES[^>]*>", "", single_out).strip()
                    body_cleaned = _demote_internal_h2(raw_stripped, res_num=seg.num)

                structured_by_num[seg.num] = body_cleaned

        # 3. Assemblage dans l'ordre strict 1..N avec les en-têtes ## [Résolution X] verrouillés par Python
        for seg in segments:
            header_tag = (
                f"## [Résolution {seg.num}] - {seg.raw_title} - [{seg.status}]"
            )
            body_md = structured_by_num.get(seg.num, seg.raw_body)
            structured_sections.append(f"{header_tag}\n\n{body_md}")

        # 4. Clôture et signatures
        if cloture:
            structured_sections.append(
                f"## [Informations Générales] - Clôture de la Séance et Mentions Légales\n\n{cloture}"
            )

        structured_markdown = "\n\n---\n\n".join(structured_sections)

        # 5. Génération de la Synthèse Exécutive 100% complète (incluant le tableau déterministe des N résolutions)
        if progress_callback:
            progress_callback(
                f"Phase 2 (LLM {model}) : Génération de la synthèse exécutive sur les {len(segments)} résolutions..."
            )

        det_table = _build_deterministic_resolution_table(segments)

        # Construire un condensé riche mais compact de chaque résolution pour que le LLM voie les 19 résolutions d'un coup
        digest_lines = [
            f"PRÉAMBULE :\n{preambule[:2500]}",
            f"\nTABLEAU OFFICIEL DES {len(segments)} RÉSOLUTIONS :\n{det_table}\n",
            "\nDÉTAILS EXTRAITS PAR RÉSOLUTION :",
        ]
        for seg in segments:
            body_preview = structured_by_num.get(seg.num, seg.raw_body)[:1200]
            digest_lines.append(
                f"--- RÉSOLUTION {seg.num} ({seg.raw_title}) [Statut: {seg.status}] ---\n{body_preview}"
            )
        if cloture:
            digest_lines.append(f"--- CLÔTURE ---\n{cloture[:1000]}")

        full_digest = "\n\n".join(digest_lines)
        llm_summary_analysis = self._call_ollama(
            model=model,
            system_prompt=PROMPT_SYNTHESE,
            user_content=full_digest,
        )

        executive_summary = (
            f"# Synthèse Exécutive — {doc_stem}\n\n"
            f"## Tableau Récapitulatif Officiel des {len(segments)} Résolutions (Ordre et Numéros Certifiés)\n\n"
            f"{det_table}\n\n---\n\n"
            f"{llm_summary_analysis}"
        )

        return structured_markdown, executive_summary

    def _process_generic_blocks(
        self,
        raw_markdown: str,
        doc_stem: str,
        detected_type: str,
        model: str,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> Tuple[str, str]:
        system_prompt = PROMPTS_STRUCTURATION_AUTRES.get(
            detected_type, PROMPTS_STRUCTURATION_AUTRES["general"]
        )
        max_chars = int(self.config.llm_settings.get("max_section_chars", 12000))
        blocks = self._split_into_manageable_blocks(raw_markdown, max_chars=max_chars)

        structured_parts: List[str] = []
        total_blocks = len(blocks)

        for idx, block in enumerate(blocks, start=1):
            if progress_callback:
                progress_callback(
                    f"Phase 2 (LLM {model}) : Structuration du bloc {idx}/{total_blocks} (type : {detected_type})..."
                )
            prompt_user = (
                f"Voici la partie {idx}/{total_blocks} du document extrait par OCR.\n"
                f"Restructure-la proprement en Markdown selon les consignes :\n\n{block}"
            )
            part_result = self._call_ollama(
                model=model, system_prompt=system_prompt, user_content=prompt_user
            )
            structured_parts.append(part_result)

        structured_markdown = f"# Document Structuré : {doc_stem}\n\n" + "\n\n".join(
            structured_parts
        )

        if progress_callback:
            progress_callback(
                f"Phase 2 (LLM {model}) : Génération de la fiche de synthèse exécutive..."
            )

        summary_input = structured_markdown[: max_chars * 2]
        executive_summary = self._call_ollama(
            model=model,
            system_prompt=PROMPT_SYNTHESE,
            user_content=f"Voici le document structuré :\n\n{summary_input}",
        )
        return structured_markdown, executive_summary

    def process_markdown(
        self,
        raw_markdown: str,
        doc_stem: str,
        doc_type: str = "auto",
        model_override: Optional[str] = None,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> Phase2Result:
        start_time = time.time()
        model = self.select_best_model(model_override)

        if doc_type == "auto" or not doc_type:
            detected_type = self.detect_document_type(raw_markdown)
        else:
            detected_type = doc_type

        if detected_type == "copropriete_ag":
            structured_markdown, executive_summary = (
                self._process_pv_ag_with_locked_resolutions(
                    raw_markdown=raw_markdown,
                    doc_stem=doc_stem,
                    model=model,
                    progress_callback=progress_callback,
                )
            )
        else:
            structured_markdown, executive_summary = self._process_generic_blocks(
                raw_markdown=raw_markdown,
                doc_stem=doc_stem,
                detected_type=detected_type,
                model=model,
                progress_callback=progress_callback,
            )

        struct_dir = self.config.get_path("output_structured_md_dir")
        sum_dir = self.config.get_path("output_summary_dir")

        structured_md_path = struct_dir / f"{doc_stem}_structured.md"
        summary_md_path = sum_dir / f"{doc_stem}_synthese.md"
        summary_txt_path = sum_dir / f"{doc_stem}_synthese.txt"

        structured_md_path.write_text(structured_markdown, encoding="utf-8")
        summary_md_path.write_text(executive_summary, encoding="utf-8")
        summary_txt_path.write_text(
            _markdown_to_readable_txt(executive_summary), encoding="utf-8"
        )

        if self.config.unload_between_phases:
            unload_ollama_models(self.host)

        elapsed = round(time.time() - start_time, 2)
        logger.info(f"Phase 2 terminée avec {model} en {elapsed}s.")

        return Phase2Result(
            structured_md_path=structured_md_path,
            summary_md_path=summary_md_path,
            summary_txt_path=summary_txt_path,
            structured_markdown=structured_markdown,
            executive_summary=executive_summary,
            model_used=model,
            detected_doc_type=detected_type,
            elapsed_seconds=elapsed,
        )
