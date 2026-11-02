# 📄 TextExtractionPro — Pipeline OCR Sémantique, Synthèse LLM & RAG Local

Pipeline locale complète d'extraction de PDF complexes (PV d'Assemblée Générale de copropriété, devis avec tableaux financiers, contrats à très petits caractères), structuration/synthèse par LLM local (**Ollama**) et indexation RAG (**ChromaDB**).

Conçu et pré-configuré pour fonctionner immédiatement sur votre **NVIDIA RTX 3070 (8 Go VRAM)** avec bascule en 1 clic vers votre future **NVIDIA RTX 5070 (16 Go VRAM)**.

---

## 🏗️ Architecture en 3 Phases (Conforme à `Instructions.txt`)

1. **Phase 1 — Extraction visuelle & OCR sémantique (`src/phase1_ocr.py`)**
   - Propulsé par **IBM Docling** (`TableFormerMode.ACCURATE` + `EasyOCR` / `RapidOCR` sur GPU CUDA).
   - Analyse de la mise en page multi-colonnes et reconstruction fidèle des tableaux financiers de devis en tableaux Markdown purs.
   - Sur-échantillonnage haute résolution (`images_scale: 2.5x` à `3.0x`) pour lire les très petits caractères (clauses légales, notes de bas de page, tantièmes).

2. **Phase 2 — Nettoyage, Structuration & Synthèse via LLM Local (`src/phase2_llm.py`)**
   - Propulsé par **Ollama** en local.
   - Génère **deux sorties complémentaires** :
     - **Document Markdown Structuré (`data/output/structured_md/<nom>_structured.md`)** : nettoie le bruit d'OCR et standardise chaque résolution sous le format `## [Résolution X] - [Titre] - [Voté/Refusé]` ou chaque lot de devis sous `## [Poste / Lot X] - ...` tout en préservant les tableaux financiers.
     - **Fiche de Synthèse Exécutive (`data/output/summaries/<nom>_synthese.md` et `.txt`)** : synthèse claire (Fiche d'identité, tableau récapitulatif des résolutions/devis, chiffres clés, clauses en petits caractères) pour retrouver n'importe quelle information instantanément.

3. **Phase 3 — Découpage Sémantique Markdown & RAG Local (`src/phase3_rag.py`)**
   - Utilise `MarkdownHeaderTextSplitter` (LangChain) pour découper le document selon les titres `##` générés en Phase 2 : chaque chunk correspond à une résolution d'AG entière ou un lot de devis complet (aucun tableau coupé en deux).
   - Exporte les chunks dans `data/output/chunks/<nom>_chunks.json` et les indexe dans une base vectorielle locale **ChromaDB** (`data/chromadb/`) interrogeable en langage naturel.

---

## ⚡ Gestion intelligente RTX 3070 (8 Go) vs RTX 5070 (16 Go)

| Paramètre | Profil `rtx3070_8gb` (Actuel) | Profil `rtx5070_16gb` (Futur) |
| :--- | :--- | :--- |
| **Gestion VRAM inter-phases** | **Déchargement auto** de Docling avant de lancer Ollama (`torch.cuda.empty_cache()`) pour éviter tout *CUDA Out Of Memory* sur 8 Go | Modèles gardés en mémoire simultanément |
| **Modèle Ollama par défaut** | `qwen3.5:9b` / `qwen2.5:7b` (installé sur votre machine) | `qwen2.5:14b-instruct-q4_K_M` ou `mistral-nemo:12b` |
| **Fenêtre de contexte (`num_ctx`)** | `8192` tokens | `16384` tokens |
| **Résolution OCR (`images_scale`)** | `2.5x` (~180 DPI) | `3.0x` (~216 DPI) |

---

## 🚀 Utilisation Rapide

### 1. Lancer l'Interface Web (Streamlit)
```bash
./run.sh
```
Puis ouvrez **http://localhost:8501** dans votre navigateur.

### 2. Utiliser en Ligne de Commande (CLI)

- **Vérifier l'état du GPU, des modèles Ollama et de la base RAG :**
  ```bash
  ./run.sh cli status
  ```

- **Traiter un fichier PDF complet (Phases 1 + 2 + 3) :**
  ```bash
  ./run.sh cli process data/input/PV_AG_et_Devis_Copropriete_Test.pdf
  ```

- **Traiter tout un dossier de PDFs en lot :**
  ```bash
  ./run.sh cli batch data/input/
  ```

- **Poser une question RAG sur vos documents traités :**
  ```bash
  ./run.sh cli ask "Quel est le montant TTC des travaux de toiture et la résolution a-t-elle été votée ?"
  ```

- **Basculer sur le profil RTX 5070 (16 Go VRAM) plus tard :**
  - Dans l'interface Web : sélectionnez **RTX 5070 (16 Go VRAM)** dans le menu latéral gauche.
  - Ou en CLI : ajoutez `--profile rtx5070_16gb` (ou passez `active_profile: "rtx5070_16gb"` dans `config.yaml`).
