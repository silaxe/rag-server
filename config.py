#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
config.py — Configuration centrale de rag-server.

Toutes les variables d'environnement sont lues ici.
Les valeurs par défaut correspondent à l'installation originale
(/home/alexis/...) mais peuvent être surchargées sans toucher au code.

Usage:
    export RAG_PDF_DIR=/data/presse
    export RAG_FAISS_DIR=/data/index/faiss
    python rag_flask_server.py
"""

import os

# ---------------------------------------------------------------------------
# Répertoires
# ---------------------------------------------------------------------------

# Répertoire racine des PDFs à surveiller et indexer
PDF_DIR = os.environ.get("RAG_PDF_DIR", "/home/alexis/presse")

# Répertoire de l'index FAISS
FAISS_INDEX_DIR = os.environ.get("RAG_FAISS_DIR", "/home/alexis/index/faiss")

# Base de données SQLite FTS5
FTS_DB = os.environ.get("RAG_FTS_DB", "/home/alexis/index/fts/articles.db")

# Fichier manifest JSON (suivi de l'état d'indexation)
MANIFEST_FILE = os.environ.get("RAG_MANIFEST", "/home/alexis/index/manifest.json")

# ---------------------------------------------------------------------------
# Modèles
# ---------------------------------------------------------------------------

# Modèle d'embeddings HuggingFace
EMBEDDING_MODEL = os.environ.get(
    "RAG_EMBEDDING_MODEL",
    "sentence-transformers/all-mpnet-base-v2"
)

# Modèle LLM local (via Ollama)
OLLAMA_MODEL = os.environ.get("RAG_OLLAMA_MODEL", "qwen2.5:14b")

# Device pour les embeddings : "cuda" ou "cpu"
EMBEDDING_DEVICE = os.environ.get("RAG_EMBEDDING_DEVICE", "cuda")

# ---------------------------------------------------------------------------
# Indexation (watcher_indexer_ocr.py)
# ---------------------------------------------------------------------------

# Taille des chunks de texte (en caractères)
CHUNK_SIZE = int(os.environ.get("RAG_CHUNK_SIZE", "800"))

# Overlap entre chunks consécutifs
CHUNK_OVERLAP = int(os.environ.get("RAG_CHUNK_OVERLAP", "100"))

# Timeout OCR en secondes (ocrmypdf)
OCR_TIMEOUT = int(os.environ.get("RAG_OCR_TIMEOUT", "300"))

# Délai de debounce watchdog en secondes (évite les doublons sur copie)
DEBOUNCE_SECONDS = int(os.environ.get("RAG_DEBOUNCE_SECONDS", "3"))

# Intervalle de rescan périodique en secondes
RESCAN_INTERVAL = int(os.environ.get("RAG_RESCAN_INTERVAL", "600"))

# ---------------------------------------------------------------------------
# Retrieval (rag_flask_server.py)
# ---------------------------------------------------------------------------

# Nombre de chunks FAISS récupérés initialement
TOP_K_CHUNKS = int(os.environ.get("RAG_TOP_K_CHUNKS", "200"))

# Limite haute de chunks FAISS (si filtrage FTS trop restrictif)
TOP_K_CHUNKS_MAX = int(os.environ.get("RAG_TOP_K_CHUNKS_MAX", "1200"))

# Nombre max de PDFs scorés par le LLM
MAX_PDFS_ANALYZED = int(os.environ.get("RAG_MAX_PDFS_ANALYZED", "20"))

# Taille des batches de scoring
BATCH_SIZE = int(os.environ.get("RAG_BATCH_SIZE", "10"))

# Nombre max d'extraits par PDF envoyés au scoreur
MAX_EXCERPTS_PER_PDF = int(os.environ.get("RAG_MAX_EXCERPTS_PER_PDF", "12"))

# Limite de caractères pour le filtre de scoring
MAX_CHARS_FILTER = int(os.environ.get("RAG_MAX_CHARS_FILTER", "7000"))

# Limite de caractères pour la synthèse finale
MAX_CHARS_FINAL = int(os.environ.get("RAG_MAX_CHARS_FINAL", "24000"))

# ---------------------------------------------------------------------------
# FTS
# ---------------------------------------------------------------------------

# Nombre max de PDFs shortlistés par FTS
FTS_SHORTLIST_LIMIT = int(os.environ.get("RAG_FTS_SHORTLIST_LIMIT", "200"))

# Limite d'affichage FTS dans l'UI
FTS_DEFAULT_LIMIT_UI = int(os.environ.get("RAG_FTS_DEFAULT_LIMIT_UI", "50"))

# ---------------------------------------------------------------------------
# UI / Serveur Flask
# ---------------------------------------------------------------------------

# Intervalle de polling côté client (ms)
POLL_INTERVAL_MS = int(os.environ.get("RAG_POLL_INTERVAL_MS", "1100"))

# Hôte d'écoute Flask
FLASK_HOST = os.environ.get("RAG_FLASK_HOST", "127.0.0.1")

# Port Flask
FLASK_PORT = int(os.environ.get("RAG_FLASK_PORT", "5000"))

# Mode debug Flask (NE PAS activer en production)
FLASK_DEBUG = os.environ.get("RAG_FLASK_DEBUG", "false").lower() == "true"

# ---------------------------------------------------------------------------
# Politique de sélection des PDFs (valeurs par défaut)
# ---------------------------------------------------------------------------

DEFAULT_SELECTION = {
    "min_score": int(os.environ.get("RAG_SEL_MIN_SCORE", "2")),
    "fallback_top_n": int(os.environ.get("RAG_SEL_FALLBACK_TOP_N", "3")),
    "max_selected": int(os.environ.get("RAG_SEL_MAX_SELECTED", "20")),
    "max_pdfs_analyzed": MAX_PDFS_ANALYZED,
}
