"""
SQLite index for SnapFind (schema v4).

Tables
  folders          the folders you added (and whether each one is watched)
  documents        one row per indexed page (an image = 1 page, a PDF = N pages)
  documents_fts    FTS5 full-text index (Porter stemming, BM25 ranking)
  documents_raw    un-stemmed copy of the text + vocabulary view, for typo-tolerant search
  entities         dates / amounts / emails / phone numbers found in the text
  embeddings       CLIP picture vectors for visual search
  search_history   past searches

The index is a cache: deleting the .db file only means images get re-read.
"""

from __future__ import annotations

import csv
import io
import json
import re
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

SCHEMA_VERSION = 4

SCHEMA = """
CREATE TABLE IF NOT EXISTS folders (
    id INTEGER PRIMARY KEY,
    path TEXT UNIQUE NOT NULL,
    added_at TEXT NOT NULL,
    watch INTEGER NOT NULL DEFAULT 1,
    last_indexed TEXT
);
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY,
    filepath TEXT NOT NULL,
    page INTEGER NOT NULL DEFAULT 0,
    filename TEXT NOT NULL,
    folder TEXT,
    kind TEXT NOT NULL DEFAULT 'image',
    added_at TEXT NOT NULL,
    mtime REAL NOT NULL,
    file_size INTEGER NOT NULL,
    char_count INTEGER NOT NULL,
    ocr_engine TEXT NOT NULL,
    thumbnail_path TEXT,
    label TEXT,
    label_conf REAL,
    doc_amount REAL,
    doc_date TEXT,
    ocr_conf REAL,
    ocr_regions INTEGER,
    ocr_low INTEGER,
    UNIQUE(filepath, page)
);
CREATE INDEX IF NOT EXISTS idx_documents_folder ON documents(folder);
CREATE INDEX IF NOT EXISTS idx_documents_label ON documents(label);
CREATE VIRTUAL TABLE IF NOT EXISTS documents_fts USING fts5(extracted_text, tokenize='porter unicode61');
CREATE VIRTUAL TABLE IF NOT EXISTS documents_raw USING fts5(extracted_text, tokenize='unicode61');
CREATE VIRTUAL TABLE IF NOT EXISTS documents_rawvocab USING fts5vocab(documents_raw, 'row');
CREATE TABLE IF NOT EXISTS entities (
    id INTEGER PRIMARY KEY,
    doc_id INTEGER NOT NULL,
    kind TEXT NOT NULL,          -- email | phone | amount | total | date | date_alt
    value TEXT NOT NULL,
    num REAL
);
CREATE INDEX IF NOT EXISTS idx_entities_doc ON entities(doc_id);
CREATE INDEX IF NOT EXISTS idx_entities_kind ON entities(kind, value);
CREATE TABLE IF NOT EXISTS embeddings (
    doc_id INTEGER PRIMARY KEY,
    model TEXT NOT NULL,
    vec BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS search_history (
    id INTEGER PRIMARY KEY,
    query TEXT NOT NULL,
    ts TEXT NOT NULL,
    n_results INTEGER
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS word_boxes (
    doc_id INTEGER PRIMARY KEY,
    data TEXT NOT NULL          -- JSON [[word, x0, y0, x1, y1], ...], coordinates as 0..1 fractions
);
"""

_OLD_TABLES = ["documents_rawvocab", "documents_raw", "documents_fts", "documents", "entities", "embeddings", "folders", "search_history", "meta"]


@dataclass
class SearchResult:
    doc_id: int
    filepath: str
    filename: str
    added_at: str
    thumbnail_path: Optional[str]
    snippet: str
    char_count: int
    rank: float = 0.0
    match: str = "exact"     # exact | fuzzy | substring | label | visual | filter
    page: int = 0
    label: Optional[str] = None
    folder: Optional[str] = None
    kind: str = "image"
    score: float = 0.0
    visual_score: Optional[float] = None
    doc_amount: Optional[float] = None
    doc_date: Optional[str] = None
    matched_by: list = field(default_factory=list)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


_schema_lock = threading.Lock()


def _ensure_schema(conn: sqlite3.Connection) -> None:
    """Create the tables (idempotent). An index from SnapFind v1-v3 (no `page` column)
    is only a cache, so it is dropped and rebuilt; nothing else is ever dropped, which
    keeps two threads opening a brand-new index at the same moment safe."""
    with _schema_lock:
        cols = [r[1] for r in conn.execute("PRAGMA table_info(documents)")]
        if cols and "page" not in cols:
            for t in _OLD_TABLES:
                conn.execute(f"DROP TABLE IF EXISTS {t}")
            conn.commit()
        conn.executescript(SCHEMA)
        if conn.execute("PRAGMA user_version").fetchone()[0] != SCHEMA_VERSION:
            conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
        conn.commit()


def connect(db_path: str, check_same_thread: bool = True) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, timeout=30, check_same_thread=check_same_thread)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL")
    except sqlite3.OperationalError:
        pass
    conn.execute("PRAGMA busy_timeout=30000")
    _ensure_schema(conn)
    return conn


# --------------------------------------------------------------------------
# Folders
# --------------------------------------------------------------------------

def add_folder(conn, path: str, watch: bool = True) -> None:
    conn.execute("INSERT OR IGNORE INTO folders(path, added_at, watch) VALUES (?,?,?)", (path, now_iso(), int(watch)))
    conn.commit()


def set_watch(conn, path: str, watch: bool) -> None:
    conn.execute("UPDATE folders SET watch=? WHERE path=?", (int(watch), path))
    conn.commit()


def list_folders(conn) -> list[sqlite3.Row]:
    return conn.execute("SELECT * FROM folders ORDER BY path").fetchall()


def touch_folder(conn, path: str) -> None:
    conn.execute("UPDATE folders SET last_indexed=? WHERE path=?", (now_iso(), path))
    conn.commit()


def remove_folder(conn, path: str) -> int:
    ids = [r[0] for r in conn.execute("SELECT id FROM documents WHERE folder=?", (path,))]
    _delete_ids(conn, ids)
    conn.execute("DELETE FROM folders WHERE path=?", (path,))
    conn.commit()
    return len(ids)


# --------------------------------------------------------------------------
# Documents
# --------------------------------------------------------------------------

def _bump(conn) -> None:
    conn.execute("INSERT INTO meta(key, value) VALUES('version', '1') "
                 "ON CONFLICT(key) DO UPDATE SET value = CAST(value AS INTEGER) + 1")


def _delete_ids(conn, ids: Iterable[int]) -> None:
    for i in ids:
        conn.execute("DELETE FROM documents WHERE id=?", (i,))
        conn.execute("DELETE FROM documents_fts WHERE rowid=?", (i,))
        conn.execute("DELETE FROM documents_raw WHERE rowid=?", (i,))
        conn.execute("DELETE FROM entities WHERE doc_id=?", (i,))
        conn.execute("DELETE FROM embeddings WHERE doc_id=?", (i,))
        conn.execute("DELETE FROM word_boxes WHERE doc_id=?", (i,))
    _bump(conn)


def delete_file(conn, filepath: str) -> int:
    ids = [r[0] for r in conn.execute("SELECT id FROM documents WHERE filepath=?", (filepath,))]
    _delete_ids(conn, ids)
    conn.commit()
    return len(ids)


def upsert_page(conn, *, filepath: str, page: int, filename: str, folder: Optional[str], kind: str, mtime: float,
                file_size: int, text: str, ocr_engine: str, thumbnail_path: Optional[str] = None,
                label: Optional[str] = None, label_conf: Optional[float] = None, entities=None,
                embedding: Optional[np.ndarray] = None, embedding_model: str = "", ocr_conf: Optional[float] = None, ocr_regions: Optional[int] = None, ocr_low: Optional[int] = None,
                added_at: Optional[str] = None, boxes: Optional[list] = None, commit: bool = True) -> int:
    """Insert or replace one page and everything derived from it."""
    from .visual import to_blob
    row = conn.execute("SELECT id, added_at FROM documents WHERE filepath=? AND page=?", (filepath, page)).fetchone()
    doc_amount = entities.doc_amount() if entities is not None else None
    doc_date = max(entities.dates) if entities is not None and entities.dates else None
    vals = (filename, folder, kind, mtime, file_size, len(text), ocr_engine, thumbnail_path, label, label_conf,
            doc_amount, doc_date, ocr_conf, ocr_regions, ocr_low)
    if row:
        doc_id = row["id"]
        conn.execute("""UPDATE documents SET filename=?, folder=?, kind=?, mtime=?, file_size=?, char_count=?,
                        ocr_engine=?, thumbnail_path=?, label=?, label_conf=?, doc_amount=?, doc_date=?, ocr_conf=?,
                        ocr_regions=?, ocr_low=? WHERE id=?""", vals + (doc_id,))
        for t in ("documents_fts", "documents_raw"):
            conn.execute(f"DELETE FROM {t} WHERE rowid=?", (doc_id,))
        conn.execute("DELETE FROM entities WHERE doc_id=?", (doc_id,))
        conn.execute("DELETE FROM embeddings WHERE doc_id=?", (doc_id,))
        conn.execute("DELETE FROM word_boxes WHERE doc_id=?", (doc_id,))
    else:
        cur = conn.execute("""INSERT INTO documents(filepath, page, added_at, filename, folder, kind, mtime, file_size,
                              char_count, ocr_engine, thumbnail_path, label, label_conf, doc_amount, doc_date, ocr_conf, ocr_regions, ocr_low)
                              VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", (filepath, page, added_at or now_iso()) + vals)
        doc_id = cur.lastrowid
    conn.execute("INSERT INTO documents_fts(rowid, extracted_text) VALUES (?,?)", (doc_id, text))
    conn.execute("INSERT INTO documents_raw(rowid, extracted_text) VALUES (?,?)", (doc_id, text))
    if entities is not None:
        rows = [(doc_id, "email", e, None) for e in entities.emails]
        rows += [(doc_id, "phone", p, None) for p in entities.phones]
        rows += [(doc_id, "amount", f"{a:.2f}", a) for a in entities.amounts]
        if entities.total is not None:
            rows.append((doc_id, "total", f"{entities.total:.2f}", entities.total))
        rows += [(doc_id, "date", d, None) for d in entities.dates]
        rows += [(doc_id, "date_alt", d, None) for d in entities.ambiguous_dates]
        conn.executemany("INSERT INTO entities(doc_id, kind, value, num) VALUES (?,?,?,?)", rows)
    if boxes is not None:
        set_boxes(conn, doc_id, boxes, commit=False)
    if embedding is not None:
        conn.execute("INSERT INTO embeddings(doc_id, model, vec) VALUES (?,?,?)", (doc_id, embedding_model, to_blob(embedding)))
    _bump(conn)
    if commit:
        conn.commit()
    return doc_id


def remove_stale_pages(conn, filepath: str, keep_pages: set[int]) -> None:
    ids = [r["id"] for r in conn.execute("SELECT id, page FROM documents WHERE filepath=?", (filepath,)) if r["page"] not in keep_pages]
    if ids:
        _delete_ids(conn, ids)
        conn.commit()


def needs_indexing(conn, filepath: str, mtime: float, ocr_tag: Optional[str] = None) -> bool:
    rows = conn.execute("SELECT mtime, ocr_engine FROM documents WHERE filepath=?", (filepath,)).fetchall()
    if not rows:
        return True
    return any(r["mtime"] != mtime or (ocr_tag is not None and r["ocr_engine"] != ocr_tag) for r in rows)


def remove_missing(conn, existing_filepaths: set[str], folder: Optional[str] = None) -> int:
    """Drop documents whose file no longer exists. Scoped to one folder when given."""
    if folder is not None:
        rows = conn.execute("SELECT id, filepath FROM documents WHERE folder=?", (folder,)).fetchall()
    else:
        rows = conn.execute("SELECT id, filepath FROM documents").fetchall()
    gone = [r["id"] for r in rows if r["filepath"] not in existing_filepaths]
    if gone:
        _delete_ids(conn, gone)
        conn.commit()
    return len({r["filepath"] for r in rows if r["id"] in set(gone)})


def get_document(conn, doc_id: int) -> Optional[dict]:
    r = conn.execute("SELECT * FROM documents WHERE id=?", (doc_id,)).fetchone()
    if not r:
        return None
    d = dict(r)
    t = conn.execute("SELECT extracted_text FROM documents_raw WHERE rowid=?", (doc_id,)).fetchone()
    d["text"] = t[0] if t else ""
    ents: dict[str, list] = {}
    for e in conn.execute("SELECT kind, value FROM entities WHERE doc_id=? ORDER BY id", (doc_id,)):
        ents.setdefault(e["kind"], []).append(e["value"])
    d["entities"] = ents
    return d


def set_boxes(conn, doc_id: int, boxes: list, commit: bool = True) -> None:
    conn.execute("INSERT OR REPLACE INTO word_boxes(doc_id, data) VALUES (?,?)",
                 (doc_id, json.dumps([[b[0]] + [round(float(v), 4) for v in b[1:5]] for b in boxes])))
    if commit:
        conn.commit()


def get_boxes(conn, doc_id: int) -> Optional[list]:
    """Word positions for one page, or None if they were never computed (indexed by an older version)."""
    r = conn.execute("SELECT data FROM word_boxes WHERE doc_id=?", (doc_id,)).fetchone()
    return [tuple(b) for b in json.loads(r[0])] if r else None


def get_boxes_many(conn, ids: list[int]) -> dict[int, list]:
    out: dict[int, list] = {}
    for k in range(0, len(ids), 900):
        chunk = ids[k:k + 900]
        for r in conn.execute(f"SELECT doc_id, data FROM word_boxes WHERE doc_id IN ({','.join('?' * len(chunk))})", chunk):
            out[r[0]] = [tuple(b) for b in json.loads(r[1])]
    return out


def ids_without_boxes(conn) -> list[int]:
    return [r[0] for r in conn.execute("SELECT id FROM documents WHERE id NOT IN (SELECT doc_id FROM word_boxes) ORDER BY added_at DESC, id DESC")]


def all_documents(conn, limit: int = 200) -> list[sqlite3.Row]:
    return conn.execute("SELECT * FROM documents ORDER BY added_at DESC, id DESC LIMIT ?", (limit,)).fetchall()


def stats(conn) -> dict:
    row = conn.execute("SELECT COUNT(*) AS n, COUNT(DISTINCT filepath) AS f, COALESCE(SUM(char_count),0) AS chars FROM documents").fetchone()
    emb = conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
    labels = {r[0] or "unlabelled": r[1] for r in conn.execute("SELECT label, COUNT(*) FROM documents GROUP BY label")}
    return {"indexed_images": row["f"], "indexed_pages": row["n"], "total_characters": row["chars"], "with_visual": emb, "labels": labels}


# --------------------------------------------------------------------------
# Search history
# --------------------------------------------------------------------------

def add_history(conn, query: str, n_results: int) -> None:
    last = conn.execute("SELECT query FROM search_history ORDER BY id DESC LIMIT 1").fetchone()
    if last and last[0] == query:
        conn.execute("UPDATE search_history SET ts=?, n_results=? WHERE id=(SELECT MAX(id) FROM search_history)", (now_iso(), n_results))
    else:
        conn.execute("INSERT INTO search_history(query, ts, n_results) VALUES (?,?,?)", (query, now_iso(), n_results))
    conn.commit()


def recent_history(conn, limit: int = 12) -> list[sqlite3.Row]:
    return conn.execute("""SELECT query, MAX(ts) AS ts, n_results FROM search_history
                           GROUP BY query ORDER BY MAX(id) DESC LIMIT ?""", (limit,)).fetchall()


def clear_history(conn) -> None:
    conn.execute("DELETE FROM search_history")
    conn.commit()


# --------------------------------------------------------------------------
# Text search (three tiers)
# --------------------------------------------------------------------------

_TERM_RE = re.compile(r"[A-Za-z0-9]+")
MIN_PREFIX_LEN = 4


def _terms(user_query: str) -> list[str]:
    return _TERM_RE.findall(user_query)


def build_match_query(user_query: str) -> str:
    """Terms of 4+ chars use prefix matching ("bill" -> "bill"*); shorter terms must match whole words."""
    parts = []
    for t in _terms(user_query):
        parts.append(f'"{t}"*' if len(t) >= MIN_PREFIX_LEN else f'"{t}"')
    return " ".join(parts)


def _edit_distance(a: str, b: str, limit: int) -> int:
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        if min(cur) > limit:
            return limit + 1
        prev = cur
    return prev[-1]


_CONFUSABLE = str.maketrans({"1": "l", "i": "l", "|": "l", "!": "l", "0": "o", "5": "s", "8": "b", "6": "b", "2": "z"})


def _canon(w: str) -> str:
    """Fold characters OCR often swaps (I/l/1, O/0, rn/m...) so 'Iuna' == 'luna', 'mushr00m' == 'mushroom'."""
    return w.lower().replace("rn", "m").replace("vv", "w").translate(_CONFUSABLE)


def similar_terms(conn, term: str) -> list[str]:
    """
    Indexed words that are probably OCR misreadings of `term`:
      * same word after folding look-alike characters (any length >= 4), or
      * within 1 edit (2 edits for 9+ letters) for words of 5+ letters.
    4-letter words don't get the edit-distance rule: one edit turns too many
    real words into each other (cake/make, fest/best).
    """
    term = term.lower()
    if len(term) < 4:
        return []
    ct = _canon(term)
    limit = 1 if len(term) <= 8 else 2
    out = []
    for row in conn.execute("SELECT term FROM documents_rawvocab WHERE length(term) BETWEEN ? AND ?", (len(term) - limit, len(term) + limit)):
        cand = row["term"]
        if cand == term:
            continue
        if _canon(cand) == ct or (len(term) >= 5 and _edit_distance(term, cand, limit) <= limit):
            out.append(cand)
    return out


_DOC_COLS = """d.id AS id, d.filepath AS filepath, d.filename AS filename, d.added_at AS added_at,
               d.thumbnail_path AS thumbnail_path, d.char_count AS char_count, d.page AS page, d.label AS label,
               d.folder AS folder, d.kind AS kind, d.doc_amount AS doc_amount, d.doc_date AS doc_date"""


def _row_to_result(r, snippet: str, rank: float, match: str) -> SearchResult:
    return SearchResult(doc_id=r["id"], filepath=r["filepath"], filename=r["filename"], added_at=r["added_at"],
                        thumbnail_path=r["thumbnail_path"], snippet=snippet or "", char_count=r["char_count"], rank=rank,
                        match=match, page=r["page"], label=r["label"], folder=r["folder"], kind=r["kind"],
                        doc_amount=r["doc_amount"], doc_date=r["doc_date"])


def _run_match(conn, match_query: str, limit: int, table: str = "documents_fts", kind: str = "exact") -> list[SearchResult]:
    try:
        rows = conn.execute(
            f"""SELECT {_DOC_COLS}, snippet({table}, 0, '⟪', '⟫', ' … ', 12) AS snippet, bm25({table}) AS rank
                FROM {table} JOIN documents d ON d.id = {table}.rowid
                WHERE {table} MATCH ? ORDER BY rank LIMIT ?""", (match_query, limit)).fetchall()
    except sqlite3.OperationalError:
        return []
    return [_row_to_result(r, r["snippet"], r["rank"], kind) for r in rows]


def search_fuzzy(conn, user_query: str, limit: int = 50) -> list[SearchResult]:
    clauses = []
    for t in _terms(user_query):
        alts = [t] + similar_terms(conn, t)
        if len(alts) == 1:
            clauses.append(f'"{t}"*' if len(t) >= MIN_PREFIX_LEN else f'"{t}"')
        else:
            clauses.append("(" + " OR ".join(f'"{a}"' for a in alts) + ")")
    if not clauses:
        return []
    return _run_match(conn, " AND ".join(clauses), limit, table="documents_raw", kind="fuzzy")


def _substring_search(conn, user_query: str, skip: set, limit: int) -> list[SearchResult]:
    """Words the OCR glued together ("COFFEEFIRST"): 5+ letter terms may appear inside a token."""
    terms = [t.lower() for t in _terms(user_query)]
    long_terms = [t for t in terms if len(t) >= 5]
    if not long_terms:
        return []
    anchor = max(long_terms, key=len)
    rows = conn.execute(f"""SELECT {_DOC_COLS}, r.extracted_text AS text FROM documents_raw r
                            JOIN documents d ON d.id = r.rowid WHERE lower(r.extracted_text) LIKE ?""", (f"%{anchor}%",)).fetchall()
    out = []
    for row in rows:
        if row["id"] in skip:
            continue
        low = row["text"].lower()
        ok = all((t in low) if len(t) >= 5 else re.search(rf"\b{re.escape(t)}\b", low) for t in terms)
        if not ok:
            continue
        i = low.find(anchor)
        lo, hi = max(0, i - 30), min(len(row["text"]), i + len(anchor) + 30)
        snippet = (" … " if lo else "") + row["text"][lo:i] + "⟪" + row["text"][i:i + len(anchor)] + "⟫" + row["text"][i + len(anchor):hi] + (" … " if hi < len(row["text"]) else "")
        out.append(_row_to_result(row, snippet, 0.0, "substring"))
        if len(out) >= limit:
            break
    return out


def _ids(conn, table: str, match: str) -> set[int]:
    try:
        return {r[0] for r in conn.execute(f"SELECT rowid FROM {table} WHERE {table} MATCH ?", (match,))}
    except sqlite3.OperationalError:
        return set()


def exact_search(conn, text: str, limit: int = 200) -> list[SearchResult]:
    """
    Every query word must be in the image, as either
      * the same word up to grammatical ending (stemmed index: "receipts" = "receipt"), or
      * the start of a word, unstemmed ("bill" -> "billing"; 4+ letters only).
    Prefix matching on the unstemmed text avoids stem collisions such as
    "apps" -> "apple" or "tony" -> "tonight".
    """
    terms = _terms(text)
    if not terms:
        return []
    cand: Optional[set[int]] = None
    for t in terms:
        hit = _ids(conn, "documents_fts", f'"{t}"') | _ids(conn, "documents_raw", f'"{t}"*' if len(t) >= MIN_PREFIX_LEN else f'"{t}"')
        cand = hit if cand is None else cand & hit
        if not cand:
            return []
    raw_q = " OR ".join(f'"{t}"*' if len(t) >= MIN_PREFIX_LEN else f'"{t}"' for t in terms)
    out, seen = [], set()
    for table, q in (("documents_raw", raw_q), ("documents_fts", " OR ".join(f'"{t}"' for t in terms))):
        for r in _run_match(conn, q, 100000, table=table, kind="exact"):
            if r.doc_id in cand and r.doc_id not in seen:
                seen.add(r.doc_id)
                out.append(r)
    out.sort(key=lambda r: r.rank)
    return out[:limit]


def text_search(conn, text: str, limit: int = 200) -> list[SearchResult]:
    """Exact (stemmed or prefix), then similar spelling, then glued-word matches."""
    if not _terms(text):
        return []
    results = exact_search(conn, text, limit)
    seen = {r.doc_id for r in results}
    for r in search_fuzzy(conn, text, limit):
        if r.doc_id not in seen:
            seen.add(r.doc_id)
            results.append(r)
    results.extend(_substring_search(conn, text, seen, max(0, limit - len(results))))
    return results[:limit]


# --------------------------------------------------------------------------
# Visual search
# --------------------------------------------------------------------------

_emb_cache = {"key": None, "ids": None, "mat": None, "bias": None}
_emb_lock = threading.Lock()


def _embeddings(conn):
    key = (conn.execute("SELECT value FROM meta WHERE key='version'").fetchone() or [None])[0]
    with _emb_lock:
        if _emb_cache["key"] != key or _emb_cache["mat"] is None:
            from .visual import from_blob
            rows = conn.execute("SELECT doc_id, vec FROM embeddings").fetchall()
            ids = np.array([r[0] for r in rows], dtype=np.int64)
            mat = np.stack([from_blob(r[1]) for r in rows]) if rows else np.zeros((0, 512), np.float32)
            from . import visual
            # Hubness correction (visual.generic_bias) was tried and did not help on the tuning half, so it is off.
            bias = np.zeros(len(rows), np.float32)
            _emb_cache.update(key=key, ids=ids, mat=mat, bias=bias)
        return _emb_cache["ids"], _emb_cache["mat"], _emb_cache["bias"]


# Calibrated on the dev half of the test set (see tools/evaluate_v4.py).
VISUAL_MIN_SIM = 0.215      # cosine similarity a picture needs to count as a visual match
VISUAL_REL_GAP = 0.09       # ...and it must be within this of the best visual match
VISUAL_TOP_K = 40


def visual_search(conn, query: str, limit: int = VISUAL_TOP_K, min_sim: Optional[float] = None,
                  rel_gap: Optional[float] = None, qvec: Optional[np.ndarray] = None) -> list[tuple[int, float]]:
    from . import visual
    ids, mat, bias = _embeddings(conn)
    if len(ids) == 0:
        return []
    if qvec is None:
        if not visual.available():
            return []
        qvec = visual.embed_text(query)
    sims = mat @ qvec - bias
    order = np.argsort(-sims)[:limit]
    best = float(sims[order[0]]) if len(order) else 0.0
    ms = VISUAL_MIN_SIM if min_sim is None else min_sim
    rg = VISUAL_REL_GAP if rel_gap is None else rel_gap
    return [(int(ids[i]), float(sims[i])) for i in order if sims[i] >= ms and sims[i] >= best - rg]


def _fetch_docs(conn, ids: list[int]) -> dict[int, sqlite3.Row]:
    out = {}
    for i in range(0, len(ids), 500):
        chunk = ids[i:i + 500]
        q = ",".join("?" * len(chunk))
        for r in conn.execute(f"SELECT {_DOC_COLS} FROM documents d WHERE d.id IN ({q})", chunk):
            out[r["id"]] = r
    return out


# --------------------------------------------------------------------------
# Filters + the full search used by the app
# --------------------------------------------------------------------------

@dataclass
class Filters:
    folders: Optional[list[str]] = None
    labels: Optional[list[str]] = None
    added_from: Optional[date] = None
    added_to: Optional[date] = None
    amount_min: Optional[float] = None
    amount_max: Optional[float] = None
    date_from: Optional[date] = None        # dates found in the text (receipt date, etc.)
    date_to: Optional[date] = None
    has: Optional[list[str]] = None         # email / phone / amount / date

    def active(self) -> bool:
        return any(v not in (None, [], ()) for v in self.__dict__.values())


def _allowed_ids(conn, f: Filters) -> Optional[set[int]]:
    """Doc ids that pass the filters, or None for 'no restriction'."""
    if not f.active():
        return None
    where, args = [], []
    if f.folders:
        where.append(f"d.folder IN ({','.join('?' * len(f.folders))})")
        args += f.folders
    if f.labels:
        where.append(f"COALESCE(d.label,'other') IN ({','.join('?' * len(f.labels))})")
        args += f.labels
    if f.added_from:
        where.append("substr(d.added_at,1,10) >= ?")
        args.append(f.added_from.isoformat())
    if f.added_to:
        where.append("substr(d.added_at,1,10) <= ?")
        args.append(f.added_to.isoformat())
    if f.amount_min is not None:
        where.append("d.doc_amount >= ?")
        args.append(f.amount_min)
    if f.amount_max is not None:
        where.append("d.doc_amount <= ?")
        args.append(f.amount_max)
    if f.date_from or f.date_to:
        lo = (f.date_from or date(1900, 1, 1)).isoformat()
        hi = (f.date_to or date(2999, 12, 31)).isoformat()
        # a date written in the image; if the image has none, fall back to the file's modified time
        where.append("""(EXISTS (SELECT 1 FROM entities e WHERE e.doc_id=d.id AND e.kind IN ('date','date_alt') AND e.value BETWEEN ? AND ?)
                        OR (NOT EXISTS (SELECT 1 FROM entities e WHERE e.doc_id=d.id AND e.kind='date')
                            AND date(d.mtime,'unixepoch') BETWEEN ? AND ?))""")
        args += [lo, hi, lo, hi]
    for h in f.has or []:
        kinds = {"email": ("email",), "phone": ("phone",), "amount": ("amount", "total"), "date": ("date",)}[h]
        where.append(f"EXISTS (SELECT 1 FROM entities e WHERE e.doc_id=d.id AND e.kind IN ({','.join('?' * len(kinds))}))")
        args += list(kinds)
    sql = "SELECT d.id FROM documents d" + (" WHERE " + " AND ".join(where) if where else "")
    return {r[0] for r in conn.execute(sql, args)}


@dataclass
class SearchInfo:
    parsed: object = None
    mode: str = "hybrid"
    n_text: int = 0
    n_visual: int = 0
    visual_used: bool = False
    message: str = ""


# Filler words dropped from longer, sentence-like queries ("a whiteboard with diagrams")
# so the words that carry meaning decide the text match. Short queries are left
# alone: "my son" must still mean exactly "my son".
_FILLER = {"a", "an", "the", "of", "with", "and", "or", "in", "on", "at", "to", "for", "from", "is", "are", "was",
           "be", "this", "that", "some", "showing", "picture", "photo", "image", "screenshot", "screenshots"}


def _content_words(text: str) -> str:
    terms = _terms(text)
    if len(terms) < 3:
        return text
    kept = [t for t in terms if t.lower() not in _FILLER]
    return " ".join(kept) if len(kept) >= 2 else text


# Weights for combining ranked lists (reciprocal rank fusion).
RRF_K = 60
W_TEXT = {"exact": 1.0, "label": 0.9, "fuzzy": 0.55, "substring": 0.5, "filter": 0.8}
W_VISUAL = 0.75


def search(conn, query: str, filters: Optional[Filters] = None, mode: str = "hybrid", limit: int = 60,
           today: Optional[date] = None, use_parser: bool = True, qvec: Optional[np.ndarray] = None):
    """
    The full search: parse filter phrases, run text + visual search, fuse.
    mode: hybrid | text | visual. Returns (results, SearchInfo).
    """
    from . import query as qmod
    from . import visual

    filters = filters or Filters()
    parsed = qmod.parse(query, today=today) if use_parser else qmod.Parsed(text=query)
    info = SearchInfo(parsed=parsed, mode=mode)
    f = Filters(**filters.__dict__)
    if parsed.amount_min is not None:
        f.amount_min = parsed.amount_min
    if parsed.amount_max is not None:
        f.amount_max = parsed.amount_max
    if parsed.date_from:
        f.date_from, f.date_to = parsed.date_from, parsed.date_to
    if parsed.has:
        f.has = list(set((f.has or []) + parsed.has))
    if parsed.label and parsed.label_explicit:
        f.labels = [parsed.label]
    allowed = _allowed_ids(conn, f)

    text = parsed.text
    scores: dict[int, float] = {}
    best: dict[int, SearchResult] = {}

    def keep(doc_id):
        return allowed is None or doc_id in allowed

    # --- text
    text_hits: list[SearchResult] = []
    if mode in ("hybrid", "text") and text:
        text_hits = [r for r in text_search(conn, _content_words(text), limit=400) if keep(r.doc_id)]
    # --- soft label words ("receipts"): auto-labelled images, or images whose text has the word
    label_ids: Optional[set[int]] = None
    word_ids: set[int] = set()
    typed_ids: set[int] = set()
    if parsed.label and not parsed.label_explicit:
        label_ids = {r[0] for r in conn.execute("SELECT id FROM documents WHERE label=?", (parsed.label,))}
        for w in qmod.LABEL_WORDS[parsed.label]:
            word_ids |= {r.doc_id for r in _run_match(conn, f'"{w}"', 2000)}
        typed_ids = {r.doc_id for r in _run_match(conn, f'"{parsed.label_word}"', 2000)} if parsed.label_word else set()
        label_ids |= word_ids
        if text:
            text_hits = [r for r in text_hits if r.doc_id in label_ids]
    for rank, r in enumerate(text_hits):
        scores[r.doc_id] = scores.get(r.doc_id, 0) + W_TEXT[r.match] / (RRF_K + rank + 1)
        best[r.doc_id] = r
        r.matched_by.append(r.match)
    info.n_text = len(text_hits)

    # --- no free text left: list everything that passes the filters / label
    if not text and (label_ids is not None or allowed is not None):
        ids = label_ids if label_ids is not None else allowed
        if allowed is not None:
            ids = ids & allowed
        rows = _fetch_docs(conn, sorted(ids))
        # images that literally say the word first, then by the date written on them / date added
        ordered = sorted(rows.values(), key=lambda r: (r["id"] in typed_ids, r["id"] in word_ids, r["doc_date"] or "", r["added_at"]), reverse=True)
        for rank, r in enumerate(ordered):
            res = _row_to_result(r, "", 0.0, "label" if label_ids is not None else "filter")
            res.matched_by.append(res.match)
            best[r["id"]] = res
            scores[r["id"]] = W_TEXT[res.match] / (RRF_K + rank + 1)

    # --- visual
    vis_query = (parsed.visual_text if use_parser else text) if text else ""
    if mode in ("hybrid", "visual") and vis_query and (visual.available() or qvec is not None):
        hits = visual_search(conn, vis_query, qvec=qvec)
        hits = [(i, s) for i, s in hits if keep(i)]
        info.visual_used = True
        info.n_visual = len(hits)
        rows = _fetch_docs(conn, [i for i, _ in hits if i not in best])
        for rank, (i, s) in enumerate(hits):
            if i not in best:
                r = rows.get(i)
                if r is None:
                    continue
                best[i] = _row_to_result(r, "", 0.0, "visual")
            best[i].visual_score = s
            best[i].matched_by.append("visual")
            scores[i] = scores.get(i, 0) + W_VISUAL / (RRF_K + rank + 1)

    results = sorted(best.values(), key=lambda r: -scores[r.doc_id])[:limit]
    for r in results:
        r.score = scores[r.doc_id]
    return results, info


def search_ex(conn, user_query: str, limit: int = 50):
    """Text-only search kept for older callers: (results, mode)."""
    results = text_search(conn, user_query, limit)
    if not results:
        return [], "none"
    kinds = {r.match for r in results}
    if kinds == {"exact"}:
        return results, "exact"
    return results, ("mixed" if "exact" in kinds else "fuzzy")


def results_to_csv(conn, results: list[SearchResult]) -> str:
    """All results as CSV (texts and entities fetched in bulk, so thousands of rows stay fast)."""
    ids = [r.doc_id for r in results]
    texts: dict[int, str] = {}
    ents: dict[int, dict[str, list]] = {}
    for k in range(0, len(ids), 900):
        chunk = ids[k:k + 900]
        qm = ",".join("?" * len(chunk))
        for row in conn.execute(f"SELECT rowid, extracted_text FROM documents_raw WHERE rowid IN ({qm})", chunk):
            texts[row[0]] = row[1]
        for row in conn.execute(f"SELECT doc_id, kind, value FROM entities WHERE doc_id IN ({qm}) ORDER BY id", chunk):
            ents.setdefault(row[0], {}).setdefault(row[1], []).append(row[2])
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["filename", "page", "folder", "filepath", "label", "matched_by", "score", "amount", "date_in_image",
                "emails", "phones", "snippet", "extracted_text"])
    for r in results:
        e = ents.get(r.doc_id, {})
        w.writerow([r.filename, r.page or "", r.folder or "", r.filepath, r.label or "", "+".join(dict.fromkeys(r.matched_by)),
                    f"{r.score:.4f}", "" if r.doc_amount is None else f"{r.doc_amount:.2f}", r.doc_date or "",
                    " ".join(e.get("email", [])), " ".join(e.get("phone", [])),
                    (r.snippet or "").replace("⟪", "").replace("⟫", ""), texts.get(r.doc_id, "")])
    return buf.getvalue()
