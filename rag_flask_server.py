#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import time
import uuid
import threading
import logging
import sqlite3
import re
from collections import defaultdict
from urllib.parse import unquote

from flask import Flask, request, jsonify, render_template_string, send_from_directory, abort, send_file, make_response

import ollama

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# ======================
# CONFIG
# ======================

PDF_BASE_DIR = os.path.abspath("/home/alexis/presse")

FAISS_INDEX_DIR = "/home/alexis/index/faiss"
FTS_DB = "/home/alexis/index/fts/articles.db"

EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"
OLLAMA_MODEL = "qwen2.5:14b"

# Retrieval
TOP_K_CHUNKS = 200                 # chunks FAISS init
TOP_K_CHUNKS_MAX = 1200            # augmente si filtrage par sources trop restrictif
MAX_PDFS_ANALYZED = 20             # nb max de PDFs scorés
BATCH_SIZE = 10                    # pour progression
MAX_EXCERPTS_PER_PDF = 12          # envoyés au scoreur
MAX_CHARS_FILTER = 7000
MAX_CHARS_FINAL = 24000

# Selection / exclusion policy (Proposition B)
# Defaults match the current behavior: keep score>=2, else score==1, else top 3.
DEFAULT_SELECTION = {
    "min_score": 2,          # 0..3
    "fallback_top_n": 3,     # if nothing passes, keep top N
    "max_selected": 20,      # cap number of PDFs used for final answer
    "max_pdfs_analyzed": MAX_PDFS_ANALYZED,  # cap number of PDFs scored (cost control)
}

# Hybrid retrieval via FTS
FTS_SHORTLIST_LIMIT = 200          # nb max de PDFs shortlistés par FTS (pour limiter le bruit)
FTS_DEFAULT_LIMIT_UI = 50

# UI / progress
POLL_INTERVAL_MS = 1100

# ======================
# LOGGING
# ======================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

# ======================
# APP
# ======================

app = Flask(__name__)

# ======================
# JOBS
# ======================

JOBS = {}
JOBS_LOCK = threading.Lock()

def new_job():
    job_id = str(uuid.uuid4())
    with JOBS_LOCK:
        JOBS[job_id] = {
            "state": "queued",
            "percent": 0,
            "message": "Job queued",
            "current_pdf": None,
            "done": False,
            "result": None,
            "error": None,
            "started_at": time.time(),
        }
    return job_id

def update_job(job_id, **kwargs):
    with JOBS_LOCK:
        if job_id in JOBS:
            JOBS[job_id].update(kwargs)

def get_job(job_id):
    with JOBS_LOCK:
        return JOBS.get(job_id)

# ======================
# LLM
# ======================

def llm(prompt: str) -> str:
    r = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    return (r.get("message", {}) or {}).get("content", "").strip()

# ======================
# LOAD FAISS
# ======================

embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

vectorstore = FAISS.load_local(
    FAISS_INDEX_DIR,
    embeddings,
    allow_dangerous_deserialization=True
)

# ======================
# FTS helpers
# ======================

def fts_connect():
    # ouverture en lecture seule
    conn = sqlite3.connect(f"file:{FTS_DB}?mode=ro", uri=True, timeout=30)
    conn.row_factory = sqlite3.Row
    # pas de PRAGMA journal_mode ici (peut provoquer une écriture)
    return conn

def fts_count(match_query: str, raw_query: str | None = None) -> int:
    """
    Compte le nombre de documents (PDF) distincts (= source) qui matchent,
    en appliquant le même boost "phrase exacte" que l'affichage (sans NEAR).
    """
    conn = fts_connect()
    try:
        raw = (raw_query or "").strip()
        phrase_q = build_phrase_query_from_raw(raw) if raw else ""

        row = conn.execute(
            """
            WITH hits AS (
              -- tier 2: phrase exacte
              SELECT source,
                     bm25(docs_fts) AS score,
                     2 AS tier
              FROM docs_fts
              WHERE ? != '' AND docs_fts MATCH ?

              UNION ALL

              -- tier 1: requête fuzzy/standard
              SELECT source,
                     bm25(docs_fts) AS score,
                     1 AS tier
              FROM docs_fts
              WHERE docs_fts MATCH ?
            ),
            ranked AS (
              SELECT source,
                     ROW_NUMBER() OVER (
                       PARTITION BY source
                       ORDER BY tier DESC, score ASC
                     ) AS rn
              FROM hits
            )
            SELECT COUNT(*) AS n
            FROM ranked
            WHERE rn = 1;
            """,
            (phrase_q, phrase_q, match_query)
        ).fetchone()

        return int(row["n"])
    finally:
        conn.close()

def build_phrase_query_from_raw(raw: str, max_terms: int = 8) -> str:
    """Build a strict phrase query ("...") from raw user text."""
    kws = tokenize_keywords(raw)
    if not kws:
        return ""
    return '"' + " ".join(kws[:max_terms]) + '"'

def fts_search(match_query: str, raw_query: str | None = None, limit: int = 50, offset: int = 0):
    """
    FTS search with proximity boosting (no NEAR):
      tier 2: strict phrase match from raw_query
      tier 1: match_query (often fuzzy)
    """
    conn = fts_connect()
    try:
        raw = (raw_query or "").strip()
        phrase_q = build_phrase_query_from_raw(raw) if raw else ""

        rows = conn.execute(
            """
            WITH hits AS (
              -- tier 2: phrase exacte
              SELECT docs_fts.rowid AS rid,
                     source,
                     snippet(docs_fts, 1, '[', ']', '...', 12) AS snippet,
                     bm25(docs_fts) AS score,
                     2 AS tier
              FROM docs_fts
              WHERE ? != '' AND docs_fts MATCH ?

              UNION ALL

              -- tier 1: requête fuzzy/standard
              SELECT docs_fts.rowid AS rid,
                     source,
                     snippet(docs_fts, 1, '[', ']', '...', 12) AS snippet,
                     bm25(docs_fts) AS score,
                     1 AS tier
              FROM docs_fts
              WHERE docs_fts MATCH ?
            ),
            ranked AS (
              SELECT *,
                     ROW_NUMBER() OVER (PARTITION BY rid ORDER BY tier DESC, score ASC) AS rn
              FROM hits
            )
            SELECT source, snippet
            FROM ranked
            WHERE rn = 1
            ORDER BY tier DESC, score ASC
            LIMIT ? OFFSET ?;
            """,
            (phrase_q, phrase_q, match_query, limit, offset)
        ).fetchall()

        return [{"source": r["source"], "snippet": r["snippet"]} for r in rows]
    finally:
        conn.close()

def fts_shortlist_sources(match_query: str, raw_query: str | None = None, limit: int = FTS_SHORTLIST_LIMIT):
    """Retourne une shortlist de `source` (PDF) avec boost phrase exacte (sans NEAR)."""
    conn = fts_connect()
    try:
        raw = (raw_query or "").strip()
        phrase_q = build_phrase_query_from_raw(raw) if raw else ""

        rows = conn.execute(
            """
            WITH hits AS (
              -- tier 2: phrase exacte
              SELECT source,
                     bm25(docs_fts) AS score,
                     2 AS tier
              FROM docs_fts
              WHERE ? != '' AND docs_fts MATCH ?

              UNION ALL

              -- tier 1: requête fuzzy/standard
              SELECT source,
                     bm25(docs_fts) AS score,
                     1 AS tier
              FROM docs_fts
              WHERE docs_fts MATCH ?
            )
            SELECT source
            FROM hits
            GROUP BY source
            ORDER BY MAX(tier) DESC, MIN(score) ASC
            LIMIT ?
            """,
            (phrase_q, phrase_q, match_query, limit)
        ).fetchall()

        return [r["source"] for r in rows]
    finally:
        conn.close()

# ======================
# Query heuristics (generalist)
# ======================

_FR_STOP = {
    "le","la","les","de","des","du","un","une","et","ou","au","aux","dans","sur","par",
    "pour","avec","sans","ce","ces","cette","cet","qui","que","quoi","dont","est","sont",
    "a","à","d","l","en","se","sa","son","ses","plus","moins","très","tres","quel","quels",
    "quelle","quelles","combien","liste","lister","tous","toutes","article","articles",
    "portant","sujet","thème","theme"
}

def looks_like_count_question(q: str) -> bool:
    ql = (q or "").strip().lower()
    return any(w in ql for w in ["combien", "nombre d", "nombre de", "combien d'articles", "combien de documents"])

def tokenize_keywords(q: str):
    q = (q or "").lower()
    words = re.findall(r"[a-z0-9àâäçéèêëîïôöùûüÿœ\-]{3,}", q, flags=re.IGNORECASE)
    kws = []
    for w in words:
        w2 = w.strip("-' ")
        if w2 and w2 not in _FR_STOP and len(w2) >= 3:
            kws.append(w2)
    # dédoublonnage en conservant l’ordre
    seen = set()
    out = []
    for w in kws:
        if w not in seen:
            out.append(w)
            seen.add(w)
    return out


def is_simple_fts_query(q: str) -> bool:
    """True si la query semble être du texte brut sans syntaxe FTS avancée."""
    if not q:
        return False
    q = q.strip()
    return not any(x in q for x in ['"', " OR ", " AND ", " NEAR ", "(", ")", "*", ":", "-", "NOT "])

def token_variants_fr(tok: str) -> list[str]:
    """
    Heuristique FR singulier/pluriel + wildcard de préfixe.
    Exemple: moyen -> (moyen OR moyens OR moyen*)
    """
    t = (tok or "").strip().lower()
    if not t:
        return []

    variants = {t}

    # singulier/pluriel basique (s)
    if len(t) >= 4:
        if t.endswith("s") and len(t) > 4:
            variants.add(t[:-1])    # moyens -> moyen
        else:
            variants.add(t + "s")   # moyen -> moyens

    # wildcard de préfixe (limité pour éviter trop de bruit)
    if len(t) >= 5:
        variants.add(t + "*")

    # ordre stable / lisible
    ordered: list[str] = []
    candidates = [t, t + "s", t[:-1] if t.endswith("s") else "", t + "*"]
    for v in candidates:
        if v and v in variants and v not in ordered:
            ordered.append(v)
    for v in sorted(variants):
        if v not in ordered:
            ordered.append(v)
    return ordered

def build_fts_query_fuzzy(text: str, max_terms: int = 8) -> str:
    """Construit une query FTS tolérante (variantes + wildcard) à partir d’un texte brut."""
    kws = tokenize_keywords(text)
    if not kws:
        return ""
    parts = []
    for kw in kws[:max_terms]:
        vars_ = token_variants_fr(kw)
        if not vars_:
            continue
        if len(vars_) == 1:
            parts.append(vars_[0])
        else:
            parts.append("(" + " OR ".join(vars_) + ")")
    return " AND ".join(parts)

def build_fts_query_from_question(question: str) -> str:
    """Construit une query FTS à partir de la question (avec expansion singulier/pluriel)."""
    return build_fts_query_fuzzy(question)

# ======================
# Anti-garbage OCR for excerpts
# ======================

def is_garbage_text(t: str) -> bool:
    if not t:
        return True
    t = t.strip()
    if len(t) < 60:
        return True

    weird = sum(1 for ch in t if ord(ch) > 127)
    weird_ratio = weird / max(len(t), 1)

    letters = sum(1 for ch in t if ch.isalpha())
    spaces = t.count(" ")

    if weird_ratio > 0.25:
        return True
    if letters < 20 and spaces < 5:
        return True
    if spaces / max(len(t), 1) < 0.04 and len(t) > 250:
        return True
    return False

def clean_excerpts(excerpts, max_keep=25):
    out = []
    for e in excerpts:
        if not is_garbage_text(e):
            out.append(e)
        if len(out) >= max_keep:
            break
    return out

# ======================
# FAISS retrieval with optional source filter
# ======================

def retrieve_chunks(question: str, k: int):
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    return retriever.invoke(question)

def retrieve_chunks_filtered(question: str, allowed_sources: set, target_k: int = TOP_K_CHUNKS):
    """
    Récupère des chunks FAISS et filtre par metadata['source'] ∈ allowed_sources.
    Augmente k progressivement jusqu’à avoir assez d’extraits ou atteindre TOP_K_CHUNKS_MAX.
    """
    k = max(50, target_k)
    kept = []

    while k <= TOP_K_CHUNKS_MAX:
        chunks = retrieve_chunks(question, k=k)
        kept = [c for c in chunks if c.metadata.get("source") in allowed_sources]
        if len(kept) >= min(target_k, 120) or len(kept) >= 30:
            return kept
        k = int(k * 1.8)

    return kept  # peut être faible, mais c'est le max qu'on a pu obtenir

# ======================
# Group by PDF
# ======================

def group_by_pdf(chunks):
    grouped = defaultdict(list)
    for c in chunks:
        src = c.metadata.get("source", "unknown")
        grouped[src].append(c.page_content)

    cleaned = {}
    for pdf, ex in grouped.items():
        ex2 = clean_excerpts(ex, max_keep=30)
        if ex2:
            cleaned[pdf] = ex2
    return cleaned

def top_pdfs_by_density(grouped: dict, max_pdfs: int):
    items = sorted(grouped.items(), key=lambda kv: len(kv[1]), reverse=True)
    return items[:max_pdfs]

# ======================
# Scoring (0..3 + evidence)
# ======================

def score_pdf(question: str, excerpts):
    sample = "\n\n".join(excerpts[:MAX_EXCERPTS_PER_PDF])[:MAX_CHARS_FILTER]
    prompt = f"""
Tu es un evaluateur de pertinence.
Tu dois repondre en JSON STRICT, sans aucun texte autour.

Question:
{question}

Extraits:
\"\"\"
{sample}
\"\"\"

Retourne EXACTEMENT:
{{"score": 0|1|2|3, "evidence": "une phrase courte COPIEE des extraits (ou vide si score=0)"}}

Regles:
- 3 = repond directement a la question
- 2 = contient des elements utiles mais incomplets
- 1 = mention superficielle
- 0 = hors sujet ou illisible
"""
    raw = llm(prompt).strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return 0, ""
    try:
        data = json.loads(raw[start:end+1])
        score = int(data.get("score", 0))
        evidence = (data.get("evidence") or "").strip()
        score = max(0, min(3, score))
        if score == 0:
            evidence = ""
        return score, evidence
    except Exception:
        return 0, ""

# ======================
# Selection policy (Proposition B)
# ======================

def clamp_int(v, lo: int, hi: int, default: int) -> int:
    try:
        iv = int(v)
        return max(lo, min(hi, iv))
    except Exception:
        return default

def parse_selection(sel: dict | None) -> dict:
    """Normalize and validate selection settings."""
    sel = sel or {}
    out = dict(DEFAULT_SELECTION)
    out["min_score"] = clamp_int(sel.get("min_score", out["min_score"]), 0, 3, out["min_score"])
    out["fallback_top_n"] = clamp_int(sel.get("fallback_top_n", out["fallback_top_n"]), 0, 50, out["fallback_top_n"])
    out["max_selected"] = clamp_int(sel.get("max_selected", out["max_selected"]), 1, 200, out["max_selected"])
    out["max_pdfs_analyzed"] = clamp_int(sel.get("max_pdfs_analyzed", out["max_pdfs_analyzed"]), 1, 500, out["max_pdfs_analyzed"])
    return out

def select_pdfs(scored: list[dict], selection: dict) -> list[dict]:
    """Select which PDFs are used for the final answer based on scores."""
    min_score = selection.get("min_score", DEFAULT_SELECTION["min_score"])
    fallback_top_n = selection.get("fallback_top_n", DEFAULT_SELECTION["fallback_top_n"])
    max_selected = selection.get("max_selected", DEFAULT_SELECTION["max_selected"])

    # Primary filter
    selected = [x for x in scored if x.get("score", 0) >= min_score]

    # Backward-compatible behavior: if min_score>=2 and nothing passes, try score==1 first
    if not selected and min_score >= 2:
        selected = [x for x in scored if x.get("score", 0) == 1]

    # Last resort fallback
    if not selected and fallback_top_n > 0:
        selected = scored[:min(fallback_top_n, len(scored))]

    return selected[:max_selected]

# ======================
# Final answer
# ======================

def final_answer(question: str, relevant_docs: dict):
    parts = []
    total_chars = 0

    for title, excerpts in relevant_docs.items():
        block = f"\n\n### Article: {title}\n" + "\n".join(excerpts[:6])
        parts.append(block)
        total_chars += len(block)
        if total_chars >= MAX_CHARS_FINAL:
            break

    context = "".join(parts)

    prompt = f"""
Tu es un analyste documentaire.

Question:
{question}

Regles:
- Reponds uniquement a partir des documents fournis.
- N'invente rien. Si une info n'est pas dans les extraits, dis "non precise".
- Structure la reponse (points clairs).
- Cite les articles utilises (titre/source) a chaque point important.

Documents:
{context}
"""
    return llm(prompt)

# ======================
# Worker job (Hybrid FTS -> FAISS -> Score -> Answer)
# ======================

def run_rag_job(job_id: str, question: str, fts_query: str | None = None, selection: dict | None = None):
    try:
        selection = parse_selection(selection)
        update_job(job_id, state="running", percent=2, message="Searching (FTS/FAISS)...", current_pdf=None)

        # 1) FTS shortlist (exhaustive-ish)
        raw_fts = (fts_query or "").strip()
        if raw_fts:
            # Expansion tout le temps pour les queries "simples" (texte brut).
            # On ne touche pas aux queries FTS avancées (OR/AND, guillemets, parenthèses, wildcard...).
            q_fts = build_fts_query_fuzzy(raw_fts) if is_simple_fts_query(raw_fts) else raw_fts
        else:
            q_fts = build_fts_query_from_question(question)

        allowed_sources = set()
        if q_fts:
            update_job(job_id, percent=8, message=f"FTS shortlist using: {q_fts}")
            try:
                sources = fts_shortlist_sources(q_fts, raw_query=(raw_fts or question), limit=FTS_SHORTLIST_LIMIT)
                allowed_sources = set(sources)
            except Exception as e:
                logging.warning(f"FTS shortlist failed: {e}")
                allowed_sources = set()

        # 2) FAISS retrieval
        if allowed_sources:
            update_job(job_id, percent=12, message=f"FAISS retrieval filtered to {len(allowed_sources)} shortlisted PDFs...")
            chunks = retrieve_chunks_filtered(question, allowed_sources, target_k=TOP_K_CHUNKS)
        else:
            update_job(job_id, percent=12, message="FAISS retrieval (no FTS filter)...")
            chunks = retrieve_chunks(question, k=TOP_K_CHUNKS)

        if not chunks:
            update_job(
                job_id, state="done", percent=100, done=True,
                message="No chunks found.",
                result={"answer": "Aucun passage pertinent trouve dans l'index.", "pdfs": []}
            )
            return

        update_job(job_id, percent=18, message=f"Retrieved {len(chunks)} chunks. Grouping by PDF...")

        # 3) Group by PDF + clean
        grouped = group_by_pdf(chunks)
        if not grouped:
            update_job(
                job_id, state="done", percent=100, done=True,
                message="No usable excerpts after cleaning.",
                result={"answer": "Les passages extraits sont insuffisants (OCR/texte illisible).", "pdfs": []}
            )
            return

        # 4) Candidate selection by density
        max_pdfs_analyzed = selection.get("max_pdfs_analyzed", MAX_PDFS_ANALYZED)
        candidates = top_pdfs_by_density(grouped, max_pdfs=max_pdfs_analyzed)
        total = len(candidates)
        update_job(job_id, percent=22, message=f"{total} candidate PDFs selected for scoring.")

        # 5) Score in batches (progress)
        scored = []
        processed = 0

        for i in range(0, total, BATCH_SIZE):
            batch = candidates[i:i+BATCH_SIZE]
            batch_num = (i // BATCH_SIZE) + 1
            update_job(job_id, message=f"Scoring batch {batch_num} ({i+1}-{min(i+BATCH_SIZE,total)}/{total})")

            for pdf, excerpts in batch:
                update_job(job_id, current_pdf=pdf)

                score, evidence = score_pdf(question, excerpts)
                scored.append({"pdf": pdf, "score": score, "evidence": evidence, "excerpts": excerpts})

                processed += 1
                pct = 22 + int(55 * (processed / max(total, 1)))  # 22 -> 77
                update_job(job_id, percent=pct)

        update_job(job_id, current_pdf=None)

        scored.sort(key=lambda x: (x["score"], len(x["excerpts"])), reverse=True)

        selected = select_pdfs(scored, selection)

        if not selected:
            update_job(
                job_id, state="done", percent=100, done=True,
                result={"answer": "Les documents indexes ne permettent pas de repondre clairement a la question.", "pdfs": []}
            )
            return

        relevant_docs = {x["pdf"]: x["excerpts"] for x in selected if x["excerpts"]}

        update_job(job_id, percent=82, message=f"Generating final answer from {len(relevant_docs)} PDFs...")

        answer = final_answer(question, relevant_docs)

        pdf_items = [{"pdf": x["pdf"], "score": x["score"], "evidence": x["evidence"]} for x in selected]

        update_job(
            job_id, state="done", percent=100, done=True,
            message="Done.",
            result={
                "answer": answer,
                "pdfs": pdf_items,
                "fts_query": q_fts,
                "selection": selection,
                "selection_stats": {"candidates_scored": len(scored), "selected": len(selected)}
            }
        )

    except Exception as e:
        logging.exception("Job failed")
        update_job(
            job_id, state="error", percent=100, done=True,
            error=str(e), message="Error"
        )
        return

# ======================
# HTML UI
# ======================

HOME_HTML = f"""
<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>RAG Presse (FAISS + FTS5)</title>
  <style>
    :root{{
      --bg: #ffffff;
      --fg: #101318;
      --muted: #5b6472;
      --card: #f6f7f9;
      --border: #e3e6ea;
      --shadow: 0 1px 10px rgba(0,0,0,.06);
      --radius: 14px;
      --gap: 12px;
      --font: system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, "Apple Color Emoji", "Segoe UI Emoji";
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
    }}

    html {{ font-size: 16px; }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--fg);
      font-family: var(--font);
      line-height: 1.45;
    }}

    .container {{
      width: min(980px, 100%);
      margin: 0 auto;
      padding: 16px;
      padding-bottom: 104px; /* room for sticky bar */
      box-sizing: border-box;
    }}

    h2 {{
      font-size: clamp(20px, 3.6vw, 28px);
      margin: 0 0 10px 0;
      line-height: 1.2;
    }}
    h3 {{
      font-size: clamp(16px, 3.0vw, 20px);
      margin: 18px 0 10px 0;
      line-height: 1.2;
    }}

    .hint {{
      color: var(--muted);
      font-size: 0.98rem;
      margin-top: 6px;
    }}

    /* Tabs */
    .tabs {{
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
      margin: 14px 0;
    }}
    .tabbtn {{
      appearance: none;
      border: 1px solid var(--border);
      background: #fff;
      padding: 10px 12px;
      border-radius: 999px;
      font-size: 1rem;
      cursor: pointer;
      min-height: 44px;
    }}
    .tabbtn.active {{
      background: var(--card);
      border-color: #cfd6de;
    }}
    .tab {{ display:none; }}
    .tab.active {{ display:block; }}

    /* Cards */
    .card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 14px;
      box-shadow: var(--shadow);
    }}

    .row {{ margin-top: 12px; }}

    label {{
      font-weight: 650;
      font-size: 1rem;
      display: inline-block;
      margin-bottom: 6px;
    }}

    input, textarea {{
      width: 100%;
      box-sizing: border-box;
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 12px 12px;
      font-size: 1.05rem;
      background: #fff;
      outline: none;
    }}
    input:focus, textarea:focus {{
      border-color: #b7c2d0;
      box-shadow: 0 0 0 4px rgba(59,130,246,.12);
    }}

    textarea {{
      min-height: 130px;
      resize: vertical;
    }}

    /* Buttons */
    .btn {{
      appearance: none;
      border: 1px solid #cfd6de;
      background: #111;
      color: #fff;
      padding: 12px 14px;
      border-radius: 12px;
      font-size: 1.02rem;
      cursor: pointer;
      min-height: 46px;
      width: 100%;
    }}
    .btn.secondary {{
      background: #fff;
      color: #111;
    }}

    /* Progress */
    progress {{
      width: 100%;
      height: 14px;
    }}
    #status {{
      margin-top: 8px;
      font-size: 0.98rem;
      color: var(--muted);
      word-break: break-word;
    }}
    #current {{
      margin-top: 6px;
      font-family: var(--mono);
      font-size: 0.92rem;
      color: #2e3440;
      word-break: break-word;
    }}

    /* Answer */
    pre {{
      white-space: pre-wrap;
      word-break: break-word;
      background: #fff;
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 12px;
      font-size: 1.04rem;
      line-height: 1.55;
      font-family: var(--font);
      margin: 0;
    }}

    /* Sources list -> cards */
    ul {{ padding-left: 0; list-style: none; margin: 0; }}
    li.source-card {{
      background: #fff;
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 12px;
      margin-top: 10px;
    }}
    li.source-card a {{
      display: inline-block;
      font-weight: 750;
      text-decoration: none;
      color: #0b57d0;
      word-break: break-word;
    }}
    .meta {{
      margin-top: 8px;
      color: #2f3640;
      font-size: 0.98rem;
      line-height: 1.35;
    }}
    .chip {{
      display: inline-block;
      padding: 4px 8px;
      border-radius: 999px;
      background: var(--card);
      border: 1px solid var(--border);
      font-size: 0.86rem;
      margin-right: 6px;
    }}
    .mono {{
      font-family: var(--mono);
      font-size: 0.95rem;
      color: #3b4252;
      word-break: break-word;
    }}

    /* Sticky action bar */
    .sticky-bar {{
      position: fixed;
      left: 0;
      right: 0;
      bottom: 0;
      background: rgba(255,255,255,.92);
      backdrop-filter: blur(8px);
      border-top: 1px solid var(--border);
      padding: 10px 14px;
      z-index: 9999;
    }}
    .sticky-inner {{
      width: min(980px, 100%);
      margin: 0 auto;
      display: grid;
      grid-template-columns: 1fr;
      gap: 10px;
      align-items: center;
    }}

    /* Desktop: better layout */
    @media (min-width: 820px) {{
      .grid-2 {{
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 12px;
      }}
      .btn {{ width: auto; }}
      .sticky-inner {{
        grid-template-columns: 1fr auto auto;
      }}
    }}
  </style>
</head>

<body>
  <div class="container">
    <h2>RAG Presse - FAISS + SQLite FTS5</h2>
    <div class="hint">
      - Questions "combien / lister tous": utilise l'onglet FTS (resultats exhaustifs).<br>
      - Questions explicatives: onglet RAG (FTS shortlist -&gt; FAISS passages -&gt; LLM synthese).
    </div>

    <div class="tabs">
      <button id="btn-rag" class="tabbtn active" onclick="showTab('rag')">RAG</button>
      <button id="btn-fts" class="tabbtn" onclick="showTab('fts')">FTS</button>
    </div>

    <div id="tab-rag" class="tab active card">
      <div class="row">
        <label for="question">Question</label>
        <textarea id="question" rows="4" placeholder="Ex: quels sont les procedes de recyclage utilises par la startup X ?"></textarea>
      </div>

      <div class="row">
        <label for="fts_query">FTS query (optionnel)</label>
        <input id="fts_query" placeholder="Ex: weeemet OR \\"metaux precieux\\"  (sinon auto depuis la question)">
        <div class="hint">Syntaxe FTS5: AND / OR / guillemets pour phrase exacte.</div>
      </div>

      <div class="row">
        <details>
          <summary style="cursor:pointer; font-weight:650;">Selection (avance) — niveau d'exclusion</summary>
          <div class="hint" style="margin-top:8px;">
            Cette section controle quels PDFs sont utilises pour la synthese.
            Defaults = comportement actuel (min_score=2, puis score==1 si besoin, sinon top 3).
          </div>
          <div class="row grid-2">
            <div>
              <label for="sel_min_score">min_score (0..3)</label>
              <input id="sel_min_score" type="number" min="0" max="3" value="2">
            </div>
            <div>
              <label for="sel_fallback_top_n">fallback_top_n</label>
              <input id="sel_fallback_top_n" type="number" min="0" max="50" value="3">
            </div>
          </div>
          <div class="row grid-2">
            <div>
              <label for="sel_max_selected">max_selected</label>
              <input id="sel_max_selected" type="number" min="1" max="200" value="20">
            </div>
            <div>
              <label for="sel_max_pdfs_analyzed">max_pdfs_analyzed</label>
              <input id="sel_max_pdfs_analyzed" type="number" min="1" max="500" value="20">
            </div>
          </div>
        </details>
      </div>

      <div class="row">
        <progress id="bar" value="0" max="100"></progress>
        <div id="status"></div>
        <div id="current"></div>
        <div id="used_fts" class="hint"></div>
      </div>

      <div class="row">
        <h3>Reponse</h3>
        <pre id="answer"></pre>
        <div class="row grid-2">
          <button class="btn secondary" onclick="copyAnswer()">Copier la reponse</button>
          <button class="btn secondary" onclick="scrollToSources()">Aller aux sources</button>
        </div>
      </div>

      <div class="row" id="sources_block">
        <h3>Articles utilises</h3>
        <ul id="sources"></ul>
      </div>
    </div>

    <div id="tab-fts" class="tab card">
      <div class="row">
        <label for="fts_q">FTS query</label>
        <input id="fts_q" placeholder="Ex: ArcelorMittal OR weeemet  /  \\"dechets electroniques\\"">
      </div>
      <div class="row grid-2">
        <div>
          <label for="fts_limit">Limit</label>
          <input id="fts_limit" value="{FTS_DEFAULT_LIMIT_UI}">
        </div>
        <div style="display:flex; align-items:end;">
          <button class="btn" onclick="ftsRun()">Rechercher (FTS)</button>
        </div>
      </div>

      <div class="row">
        <div id="fts_count" class="hint"></div>
        <ul id="fts_results"></ul>
      </div>
    </div>
  </div>

  <div class="sticky-bar" id="stickyBar">
    <div class="sticky-inner">
      <div id="stickyStatus" class="hint">Pret.</div>
      <button class="btn" onclick="startSearch()">Analyser</button>
      <button class="btn secondary" onclick="stopPolling()">Stop</button>
    </div>
  </div>

<script>
let pollTimer = null;
let currentJobId = null;

function showTab(name) {{
  document.getElementById("tab-rag").classList.remove("active");
  document.getElementById("tab-fts").classList.remove("active");
  document.getElementById("tab-" + name).classList.add("active");

  document.getElementById("btn-rag").classList.toggle("active", name === "rag");
  document.getElementById("btn-fts").classList.toggle("active", name === "fts");

  // Sticky bar: useful mainly on RAG tab
  document.getElementById("stickyBar").style.display = (name === "rag") ? "block" : "none";
}}

function setText(id, txt) {{
  document.getElementById(id).textContent = txt || "";
}}

function clearUI() {{
  document.getElementById("bar").value = 0;
  setText("status", "");
  setText("current", "");
  setText("answer", "");
  setText("used_fts", "");
  setText("stickyStatus", "Pret.");
  document.getElementById("sources").innerHTML = "";
}}

function scrollToSources() {{
  const el = document.getElementById("sources_block");
  if (el) el.scrollIntoView({{behavior: "smooth", block: "start"}});
}}

function copyAnswer() {{
  const t = document.getElementById("answer").textContent || "";
  if (!t) {{
    alert("Rien a copier.");
    return;
  }}
  navigator.clipboard.writeText(t).then(() => {{
    setText("stickyStatus", "Reponse copiee.");
    setTimeout(() => setText("stickyStatus", "Pret."), 1500);
  }});
}}

function stopPolling() {{
  if (pollTimer) clearInterval(pollTimer);
  pollTimer = null;
  setText("stickyStatus", "Polling arrete.");
}}

async function startSearch() {{
  clearUI();
  const question = (document.getElementById("question").value || "").trim();
  const fts_query = (document.getElementById("fts_query").value || "").trim();

  // Proposition B: fine-grained selection/exclusion settings
  // NOTE: HOME_HTML is a Python f-string; use double braces to emit literal '{' / '}' in JS.
  const selection = {{
    min_score: parseInt((document.getElementById("sel_min_score")?.value || "2"), 10),
    fallback_top_n: parseInt((document.getElementById("sel_fallback_top_n")?.value || "3"), 10),
    max_selected: parseInt((document.getElementById("sel_max_selected")?.value || "20"), 10),
    max_pdfs_analyzed: parseInt((document.getElementById("sel_max_pdfs_analyzed")?.value || "20"), 10)
  }};

  if (!question) {{
    alert("Veuillez saisir une question.");
    return;
  }}

  setText("stickyStatus", "Demarrage...");
  const r = await fetch("/start", {{
    method: "POST",
    headers: {{"Content-Type": "application/json"}},
    body: JSON.stringify({{question, fts_query, selection}})
  }});
  const j = await r.json();
  if (!j.job_id) {{
    alert(j.error || "Cannot start job.");
    setText("stickyStatus", "Erreur au demarrage.");
    return;
  }}

  currentJobId = j.job_id;
  pollJob(j.job_id);
}}

function pollJob(jobId) {{
  const bar = document.getElementById("bar");
  if (pollTimer) clearInterval(pollTimer);

  pollTimer = setInterval(async () => {{
    const r = await fetch(`/status/${{jobId}}`);
    const j = await r.json();

    if (j.error && !j.state) {{
      setText("status", j.error);
      setText("stickyStatus", "Erreur.");
      clearInterval(pollTimer);
      pollTimer = null;
      return;
    }}

    bar.value = j.percent || 0;
    const msg = `${{j.state || ""}} - ${{j.message || ""}}`;
    setText("status", msg);
    setText("stickyStatus", `${{j.percent || 0}}% - ${{j.message || ""}}`);
    setText("current", j.current_pdf ? `PDF en cours: ${{j.current_pdf}}` : "");

    if (j.done) {{
      clearInterval(pollTimer);
      pollTimer = null;

      const rr = await fetch(`/result/${{jobId}}`);
      const res = await rr.json();

      if (res.error) {{
        setText("status", res.error);
        setText("stickyStatus", "Erreur.");
        return;
      }}

      setText("answer", res.answer || "");
      if (res.fts_query) {{
        setText("used_fts", "FTS shortlist query: " + res.fts_query);
      }}

      const ul = document.getElementById("sources");
      (res.pdfs || []).forEach(item => {{
        const pdf = item.pdf || "";
        const score = item.score;
        const evidence = item.evidence || "";

        const li = document.createElement("li");
        li.className = "source-card";

        const a = document.createElement("a");
        a.href = "/pdf/" + encodeURIComponent(pdf);
        a.target = "_blank";
        a.rel = "noopener";
        a.textContent = pdf;

        const meta = document.createElement("div");
        meta.className = "meta";
        meta.innerHTML = `<span class="chip">Score: ${{score}}</span> ${{evidence || ""}}`;

        li.appendChild(a);
        li.appendChild(meta);
        ul.appendChild(li);
      }});

      setText("stickyStatus", "Termine.");
    }}
  }}, {POLL_INTERVAL_MS});
}}

async function ftsRun() {{
  const q = (document.getElementById("fts_q").value || "").trim();
  const limit = parseInt(document.getElementById("fts_limit").value || "50", 10);

  if (!q) {{
    alert("Veuillez saisir une requete FTS.");
    return;
  }}

  const c = await fetch(`/fts_count?q=${{encodeURIComponent(q)}}`);
  const cj = await c.json();
  if (cj.error) {{
    setText("fts_count", cj.error);
    return;
  }}
  setText("fts_count", `Count: ${{cj.count}}`);

  const s = await fetch(`/fts_search?q=${{encodeURIComponent(q)}}&limit=${{limit}}`);
  const sj = await s.json();
  if (sj.error) {{
    setText("fts_count", sj.error);
    return;
  }}

  const ul = document.getElementById("fts_results");
  ul.innerHTML = "";
  (sj.results || []).forEach(r => {{
    const li = document.createElement("li");
    li.className = "source-card";

    const a = document.createElement("a");
    a.href = "/pdf/" + encodeURIComponent(r.source);
    a.target = "_blank";
    a.rel = "noopener";
    a.textContent = r.source;

    const sn = document.createElement("div");
    sn.className = "mono";
    sn.textContent = r.snippet || "";

    li.appendChild(a);
    li.appendChild(sn);
    ul.appendChild(li);
  }});
}}

// Default: sticky bar only on RAG
document.getElementById("stickyBar").style.display = "block";
</script>

</body>
</html>
"""

# ======================
# ROUTES
# ======================

@app.route("/", methods=["GET"])
def home():
    return render_template_string(HOME_HTML)

@app.route("/start", methods=["POST"])
def start_job():
    data = request.get_json(force=True) or {}
    question = (data.get("question") or "").strip()
    fts_query = (data.get("fts_query") or "").strip() or None
    selection = data.get("selection") or None

    if not question:
        return jsonify({"error": "Question manquante"}), 400

    job_id = new_job()
    t = threading.Thread(target=run_rag_job, args=(job_id, question, fts_query, selection), daemon=True)
    t.start()

    return jsonify({"job_id": job_id})

@app.route("/status/<job_id>", methods=["GET"])
def status(job_id):
    job = get_job(job_id)
    if not job:
        return jsonify({"error": "job not found"}), 404
    return jsonify(job)

@app.route("/result/<job_id>", methods=["GET"])
def result(job_id):
    job = get_job(job_id)
    if not job:
        return jsonify({"error": "job not found"}), 404
    if not job["done"]:
        return jsonify({"error": "not ready"}), 202
    if job["state"] == "error":
        return jsonify({"error": job.get("error") or "unknown error"}), 500
    return jsonify(job["result"])

# --- FTS endpoints ---

@app.route("/fts_count", methods=["GET"])
def route_fts_count():
    q_raw = (request.args.get("q") or "").strip()
    if not q_raw:
        return jsonify({"error": "missing q"}), 400
    q = build_fts_query_fuzzy(q_raw) if is_simple_fts_query(q_raw) else q_raw
    try:
        n = fts_count(q)
        return jsonify({"query_raw": q_raw, "query": q, "count": n})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/fts_search", methods=["GET"])
def route_fts_search():
    q_raw = (request.args.get("q") or "").strip()
    limit = int(request.args.get("limit") or FTS_DEFAULT_LIMIT_UI)
    offset = int(request.args.get("offset") or 0)
    if not q_raw:
        return jsonify({"error": "missing q"}), 400
    q = build_fts_query_fuzzy(q_raw) if is_simple_fts_query(q_raw) else q_raw
    try:
        results = fts_search(q, raw_query=q_raw, limit=limit, offset=offset)
        return jsonify({"query_raw": q_raw, "query": q, "limit": limit, "offset": offset, "results": results})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# --- PDF serving ---

@app.route("/pdf/<path:filename>")
def serve_pdf(filename):
    filename = unquote(filename)

    safe_path = os.path.abspath(os.path.join(PDF_BASE_DIR, filename))
    if not safe_path.startswith(PDF_BASE_DIR):
        abort(403)
    if not os.path.isfile(safe_path):
        abort(404)

    rel_path = os.path.relpath(safe_path, PDF_BASE_DIR)
    resp = make_response(
        send_from_directory(
            PDF_BASE_DIR,
            rel_path,
            mimetype="application/pdf",
            as_attachment=False
        )
    )
    resp.headers["Content-Disposition"] = "inline"
    return resp

# ======================
# MAIN
# ======================

if __name__ == "__main__":
    # Pour reverse-proxy Apache: host 0.0.0.0, port interne (8000)
    app.run(host="0.0.0.0", port=8000)
