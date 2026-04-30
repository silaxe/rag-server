# rag-server

Système RAG (Retrieval-Augmented Generation) local pour interroger une base de PDF de presse.  
Fonctionne entièrement en local : aucune API cloud, aucune donnée ne quitte la machine.

---

## Fonctionnement général

Le système est composé de deux processus indépendants :

- **`watcher_indexer_ocr.py`** — surveille un répertoire de PDFs, les indexe automatiquement (avec OCR si nécessaire) dans FAISS et SQLite FTS5.
- **`rag_flask_server.py`** — expose une interface web pour interroger la base via un pipeline hybride FTS + FAISS + LLM.

### Pipeline d'une requête RAG

1. **FTS shortlist** — la question est transformée en requête FTS5 (avec expansion singulier/pluriel français) ; les PDFs qui contiennent les mots-clés sont shortlistés.
2. **FAISS retrieval** — les chunks sémantiquement proches sont récupérés, filtrés sur la shortlist FTS.
3. **Scoring LLM** — chaque PDF candidat est scoré 0-3 par le LLM (pertinence + evidence).
4. **Sélection** — politique configurable (score minimum, fallback, nombre max de PDFs).
5. **Synthèse** — le LLM génère une réponse structurée citant les sources utilisées.

---

## Prérequis système

| Composant | Version recommandée |
|---|---|
| Python | 3.11+ |
| Ollama | dernière version |
| ocrmypdf | 16+ (pour les PDFs scannés) |
| Tesseract | 5+ avec le pack langue `fra` |
| CUDA (optionnel) | pour accélérer les embeddings |

### Installer ocrmypdf et Tesseract

```bash
# Debian / Ubuntu
sudo apt install ocrmypdf tesseract-ocr tesseract-ocr-fra

# macOS
brew install ocrmypdf
```

### Installer et démarrer Ollama

```bash
# Voir https://ollama.com pour l'installation
ollama pull qwen2.5:14b
```

---

## Installation

```bash
git clone https://github.com/silaxe/rag-server.git
cd rag-server
pip install -r requirements.txt
```

Pour l'accélération GPU des embeddings :

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
# Remplacer cu121 par la version CUDA de votre système
pip install faiss-gpu   # à la place de faiss-cpu
```

---

## Configuration

Toutes les options se configurent via des **variables d'environnement** (ou directement dans `config.py`).

| Variable | Défaut | Description |
|---|---|---|
| `RAG_PDF_DIR` | `/home/alexis/presse` | Répertoire des PDFs à surveiller |
| `RAG_FAISS_DIR` | `/home/alexis/index/faiss` | Répertoire de l'index FAISS |
| `RAG_FTS_DB` | `/home/alexis/index/fts/articles.db` | Base SQLite FTS5 |
| `RAG_MANIFEST` | `/home/alexis/index/manifest.json` | Manifest de suivi d'indexation |
| `RAG_OLLAMA_MODEL` | `qwen2.5:14b` | Modèle LLM Ollama |
| `RAG_EMBEDDING_MODEL` | `sentence-transformers/all-mpnet-base-v2` | Modèle d'embeddings |
| `RAG_EMBEDDING_DEVICE` | `cuda` | `cuda` ou `cpu` |
| `RAG_FLASK_HOST` | `127.0.0.1` | Hôte d'écoute Flask |
| `RAG_FLASK_PORT` | `5000` | Port Flask |
| `RAG_FLASK_DEBUG` | `false` | Mode debug Flask (ne pas activer en production) |
| `RAG_CHUNK_SIZE` | `800` | Taille des chunks texte (caractères) |
| `RAG_CHUNK_OVERLAP` | `100` | Overlap entre chunks |
| `RAG_OCR_TIMEOUT` | `300` | Timeout OCR en secondes |
| `RAG_TOP_K_CHUNKS` | `200` | Chunks FAISS récupérés initialement |
| `RAG_MAX_PDFS_ANALYZED` | `20` | PDFs scorés par le LLM par requête |

### Exemple d'utilisation avec des chemins personnalisés

```bash
export RAG_PDF_DIR=/data/presse
export RAG_FAISS_DIR=/data/index/faiss
export RAG_FTS_DB=/data/index/fts/articles.db
export RAG_MANIFEST=/data/index/manifest.json
export RAG_EMBEDDING_DEVICE=cpu   # si pas de GPU
```

---

## Démarrage

### 1. Lancer l'indexeur (à maintenir en arrière-plan)

```bash
python watcher_indexer_ocr.py
```

L'indexeur effectue un scan initial du répertoire `RAG_PDF_DIR`, puis surveille les nouveaux fichiers en continu. Les PDFs scannés sont automatiquement traités par OCR.

### 2. Lancer le serveur de requêtes

```bash
python rag_flask_server.py
```

L'interface web est accessible à `http://127.0.0.1:5000` (ou selon `RAG_FLASK_HOST` / `RAG_FLASK_PORT`).

> **Note :** Le serveur charge l'index FAISS au démarrage. Si l'indexeur ajoute de nouveaux PDFs, redémarrer le serveur pour les rendre interrogeables.

---

## Interface web

L'UI propose deux onglets :

- **RAG** — questions explicatives (pipeline complet FTS → FAISS → LLM). Adapté aux questions du type *"quels sont les procédés de recyclage utilisés par la startup X ?"*
- **FTS** — recherche textuelle exhaustive. Adapté aux questions du type *"combien d'articles mentionnent X ?"* ou *"lister tous les articles sur Y"*.

### Options avancées (onglet RAG)

- **FTS query** — surcharger la requête FTS automatique (syntaxe FTS5 : `AND`, `OR`, guillemets pour phrase exacte).
- **min_score** — score minimum (0-3) pour qu'un PDF soit inclus dans la synthèse.
- **fallback_top_n** — nombre de PDFs à inclure en dernier recours si aucun ne passe le seuil.
- **max_selected** — nombre maximum de PDFs utilisés pour la synthèse finale.
- **max_pdfs_analyzed** — nombre maximum de PDFs soumis au scoring LLM (contrôle du coût).

---

## Structure du projet

```
rag-server/
├── config.py                 # Configuration centralisée (variables d'environnement)
├── rag_flask_server.py       # Serveur Flask + pipeline RAG
├── watcher_indexer_ocr.py    # Indexeur / watcher filesystem
├── requirements.txt          # Dépendances Python
└── README.md
```

### Répertoires créés à l'exécution

```
$RAG_FAISS_DIR/               # Index vectoriel FAISS
$RAG_FTS_DB                   # Base SQLite FTS5
$RAG_MANIFEST                 # Manifest JSON d'indexation
```

---

## Notes techniques

- **Accès concurrent** : l'indexeur écrit en FAISS et SQLite, le serveur lit. La base FTS est ouverte en lecture seule (`mode=ro`) par le serveur. L'index FAISS est chargé une fois au démarrage du serveur — un redémarrage est nécessaire après une réindexation.
- **Anti-garbage OCR** : les extraits OCR de mauvaise qualité (trop de caractères non-ASCII, densité d'espaces insuffisante) sont filtrés avant d'être envoyés au LLM.
- **Manifest** : chaque PDF est tracé par son SHA-256. Un fichier non modifié n'est jamais réindexé.

---

## Licence

Usage personnel. Aucune licence formelle définie.

