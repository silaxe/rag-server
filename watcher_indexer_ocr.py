#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import time
import hashlib
import subprocess
import tempfile
import shutil
import threading
import logging
import sys
import sqlite3
from datetime import datetime

from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

from langchain_community.document_loaders import PyPDFLoader
try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# =========================
# CONFIGURATION
# =========================

PDF_DIR = "/home/alexis/presse"

INDEX_DIR = "/home/alexis/index/faiss"
MANIFEST_FILE = "/home/alexis/index/manifest.json"

# FTS5
FTS_DB = "/home/alexis/index/fts/articles.db"

EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100

OCR_TIMEOUT = 300          # seconds
DEBOUNCE_SECONDS = 3       # seconds
RESCAN_INTERVAL = 600      # seconds

# =========================
# STDOUT/ERR ENCODING (safe)
# =========================

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

# =========================
# LOGGING (ASCII-only)
# =========================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)

# =========================
# INITIALISATION
# =========================

os.makedirs(os.path.dirname(MANIFEST_FILE), exist_ok=True)
os.makedirs(os.path.dirname(FTS_DB), exist_ok=True)

embeddings = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL,
    model_kwargs={"device": "cuda"}
)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP
)

_last_event = {}  # debounce: path -> last_time
_idle_lock = threading.Lock()
_idle_printed = False

# =========================
# UTILITIES
# =========================

def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def load_manifest() -> dict:
    if os.path.exists(MANIFEST_FILE):
        with open(MANIFEST_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

def save_manifest(manifest: dict) -> None:
    with open(MANIFEST_FILE, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

def safe_relpath(path: str) -> str:
    try:
        return os.path.relpath(path, start=PDF_DIR)
    except Exception:
        return os.path.basename(path)

def safe_load_pdf(path_to_read: str):
    try:
        return PyPDFLoader(path_to_read).load()
    except Exception as e:
        logging.error(f"PDF read failed: {path_to_read} ({e})")
        return []

def docs_to_text(docs) -> str:
    return "\n".join(d.page_content for d in docs if getattr(d, "page_content", None)).strip()

def has_text(docs) -> bool:
    return any(d.page_content and d.page_content.strip() for d in docs)

# =========================
# FTS5 (SQLite)
# =========================

_FTS_INIT_ONCE = False
_FTS_INIT_LOCK = threading.Lock()

def fts_connect() -> sqlite3.Connection:
    conn = sqlite3.connect(FTS_DB, timeout=30)
    # WAL = permet lectures pendant écritures (utile si ton serveur RAG lit en même temps)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn

def fts_init():
    global _FTS_INIT_ONCE
    with _FTS_INIT_LOCK:
        if _FTS_INIT_ONCE:
            return
        conn = fts_connect()
        try:
            conn.execute("""
            CREATE TABLE IF NOT EXISTS docs (
              doc_id INTEGER PRIMARY KEY,
              source TEXT UNIQUE,
              path   TEXT,
              hash   TEXT,
              updated_at TEXT
            )
            """)
            conn.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS docs_fts
            USING fts5(
              source,
              content,
              tokenize='unicode61 remove_diacritics 2'
            )
            """)
            conn.commit()
            _FTS_INIT_ONCE = True
        finally:
            conn.close()

def fts_upsert(source: str, path: str, file_hash: str, content: str):
    if not content or not content.strip():
        return

    fts_init()
    now = datetime.now().isoformat(timespec="seconds")

    conn = fts_connect()
    try:
        conn.execute("""
          INSERT INTO docs(source, path, hash, updated_at)
          VALUES(?,?,?,?)
          ON CONFLICT(source) DO UPDATE SET
            path=excluded.path,
            hash=excluded.hash,
            updated_at=excluded.updated_at
        """, (source, path, file_hash, now))

        # remplacement simple (robuste)
        conn.execute("DELETE FROM docs_fts WHERE source=?", (source,))
        conn.execute("INSERT INTO docs_fts(source, content) VALUES(?,?)", (source, content))

        conn.commit()
    finally:
        conn.close()

# =========================
# FAISS INDEX (robust empty creation)
# =========================

def load_or_create_faiss():
    index_file = os.path.join(INDEX_DIR, "index.faiss")
    if os.path.exists(INDEX_DIR) and os.path.exists(index_file):
        return FAISS.load_local(
            INDEX_DIR,
            embeddings,
            allow_dangerous_deserialization=True
        )

    import faiss
    from langchain_community.docstore.in_memory import InMemoryDocstore

    dim = len(embeddings.embed_query("dimension probe"))
    index = faiss.IndexFlatL2(dim)
    docstore = InMemoryDocstore()
    index_to_docstore_id = {}

    os.makedirs(INDEX_DIR, exist_ok=True)

    return FAISS(
        embedding_function=embeddings,
        index=index,
        docstore=docstore,
        index_to_docstore_id=index_to_docstore_id,
    )

# =========================
# OCR
# =========================

def needs_ocr(original_path: str) -> bool:
    docs = safe_load_pdf(original_path)
    return not has_text(docs)

def run_ocr(original_path: str):
    tmpdir = tempfile.mkdtemp(prefix="watcher_ocr_tmp_")
    base = os.path.splitext(os.path.basename(original_path))[0]
    uniq = hashlib.sha256(original_path.encode("utf-8")).hexdigest()[:10]
    ocr_path = os.path.join(tmpdir, f"{base}_{uniq}_ocr.pdf")

    logging.info(f"OCR start: {safe_relpath(original_path)}")

    try:
        subprocess.run(
            [
                "ocrmypdf",
                "--force-ocr",
                "--deskew",
                "--optimize", "3",
                "--quiet",
                original_path,
                ocr_path
            ],
            check=True,
            timeout=OCR_TIMEOUT
        )
        return ocr_path, tmpdir
    except subprocess.TimeoutExpired:
        logging.error(f"OCR timeout: {safe_relpath(original_path)}")
    except Exception as e:
        logging.error(f"OCR failed: {safe_relpath(original_path)} ({e})")

    try:
        shutil.rmtree(tmpdir, ignore_errors=True)
    except Exception:
        pass
    return None, None

# =========================
# INDEXING (FAISS + Full text)
# =========================

def index_pdf(path_to_read: str, original_path: str, faiss_index):
    docs = safe_load_pdf(path_to_read)
    if not has_text(docs):
        logging.warning(f"No usable text: {safe_relpath(original_path)}")
        return False, ""

    full_text = docs_to_text(docs)
    if not full_text:
        logging.warning(f"No full text after load: {safe_relpath(original_path)}")
        return False, ""

    chunks = splitter.split_documents(docs)

    source = safe_relpath(original_path)
    for c in chunks:
        c.metadata["source"] = source
        c.metadata["path"] = original_path

    faiss_index.add_documents(chunks)
    return True, full_text

# =========================
# IDLE STATUS
# =========================

def set_idle_once():
    global _idle_printed
    with _idle_lock:
        if not _idle_printed:
            logging.info("All files processed.")
            logging.info("Watcher idle, waiting for new PDFs.")
            _idle_printed = True

def reset_idle():
    global _idle_printed
    with _idle_lock:
        _idle_printed = False

# =========================
# PROCESS
# =========================

def process(original_path: str, quiet: bool = False):
    reset_idle()

    if not os.path.isfile(original_path):
        return
    if not original_path.lower().endswith(".pdf"):
        return

    manifest = load_manifest()
    file_hash = sha256_file(original_path)
    entry = manifest.get(original_path)

    if isinstance(entry, dict) and entry.get("hash") == file_hash and entry.get("status") == "ok":
        return

    if not quiet:
        logging.info(f"Processing: {safe_relpath(original_path)}")

    faiss_index = load_or_create_faiss()

    pdf_to_read = original_path
    tmpdir = None

    try:
        if needs_ocr(original_path):
            ocr_path, tmpdir = run_ocr(original_path)
            if not ocr_path:
                manifest[original_path] = {
                    "hash": file_hash,
                    "status": "error",
                    "error": "OCR failed or timed out",
                    "updated": datetime.now().isoformat()
                }
                save_manifest(manifest)
                if not quiet:
                    logging.warning(f"Skipped (OCR failed): {safe_relpath(original_path)}")
                return
            pdf_to_read = ocr_path

        success, full_text = index_pdf(pdf_to_read, original_path, faiss_index)

        if success:
            # 1) Save FAISS
            faiss_index.save_local(INDEX_DIR)

            # 2) Update FTS5
            try:
                source = safe_relpath(original_path)
                fts_upsert(source=source, path=original_path, file_hash=file_hash, content=full_text)
            except Exception as e:
                # ne pas bloquer le watcher pour un souci sqlite
                logging.warning(f"FTS update failed: {safe_relpath(original_path)} ({e})")

            # 3) Update manifest
            manifest[original_path] = {
                "hash": file_hash,
                "status": "ok",
                "updated": datetime.now().isoformat()
            }
            save_manifest(manifest)

            if not quiet:
                logging.info(f"Indexed: {safe_relpath(original_path)}")
        else:
            manifest[original_path] = {
                "hash": file_hash,
                "status": "error",
                "error": "No text extracted",
                "updated": datetime.now().isoformat()
            }
            save_manifest(manifest)
            if not quiet:
                logging.warning(f"Skipped (no text): {safe_relpath(original_path)}")

    except Exception as e:
        logging.exception(f"Critical error: {safe_relpath(original_path)}")
        manifest[original_path] = {
            "hash": file_hash,
            "status": "error",
            "error": str(e),
            "updated": datetime.now().isoformat()
        }
        save_manifest(manifest)

    finally:
        if tmpdir:
            try:
                shutil.rmtree(tmpdir, ignore_errors=True)
            except Exception:
                pass

    if not quiet:
        set_idle_once()

# =========================
# SCAN
# =========================

def scan_existing_pdfs(quiet: bool = False):
    if not quiet:
        logging.info("Initial scan start...")

    for root, _, files in os.walk(PDF_DIR):
        for f in files:
            if f.lower().endswith(".pdf"):
                process(os.path.join(root, f), quiet=quiet)

    if not quiet:
        logging.info("Initial scan finished.")
        set_idle_once()

def periodic_rescan():
    while True:
        time.sleep(RESCAN_INTERVAL)
        logging.info("Periodic rescan...")
        scan_existing_pdfs(quiet=True)
        logging.info("Periodic rescan done.")
        set_idle_once()

# =========================
# WATCHDOG HANDLER
# =========================

class PDFHandler(FileSystemEventHandler):
    def _handle_path(self, path: str):
        now = time.time()
        last = _last_event.get(path, 0)
        if now - last < DEBOUNCE_SECONDS:
            return
        _last_event[path] = now
        process(path, quiet=False)

    def on_created(self, event):
        if not event.is_directory:
            self._handle_path(event.src_path)

    def on_modified(self, event):
        if not event.is_directory:
            self._handle_path(event.src_path)

# =========================
# MAIN
# =========================

if __name__ == "__main__":
    logging.info("Watcher started.")
    logging.info(f"Watching directory: {PDF_DIR}")
    logging.info(f"FAISS index dir: {INDEX_DIR}")
    logging.info(f"FTS db: {FTS_DB}")

    # initialise FTS once (optional, but gives early feedback)
    try:
        fts_init()
        logging.info("FTS init OK.")
    except Exception as e:
        logging.warning(f"FTS init failed at startup: {e}")

    scan_existing_pdfs(quiet=False)

    threading.Thread(target=periodic_rescan, daemon=True).start()

    observer = Observer()
    observer.schedule(PDFHandler(), PDF_DIR, recursive=True)
    observer.start()

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        observer.stop()

    observer.join()
