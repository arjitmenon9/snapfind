"""
Auto-labels: receipt, chat, code, notes, document (or nothing).

Two layers:
  1. Keyword rules (always available, no model needed).
  2. A small trained classifier (multinomial logistic regression) over
     text features + the CLIP picture embedding, when its weights file
     snapfind/models/labeler.json exists. Picture features matter: a chat
     bubble layout or handwriting is obvious to the eye but not to OCR text.

The weights are produced by tools/train_labeler.py from a labelled image set.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from .extract import FEATURE_NAMES

LABELS = ["receipt", "chat", "code", "notes", "document", "other"]
WEIGHTS = Path(__file__).resolve().parent / "models" / "labeler.json"


@lru_cache(maxsize=1)
def _weights() -> Optional[dict]:
    if WEIGHTS.exists():
        try:
            return json.loads(WEIGHTS.read_text())
        except Exception:
            return None
    return None


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def _apply(model: dict, x: np.ndarray) -> np.ndarray:
    x = (x - np.asarray(model["mean"])) / np.asarray(model["std"])
    return _softmax(np.asarray(model["W"]) @ x + np.asarray(model["b"]))


def rule_label(features: Sequence[float]) -> tuple[str, float]:
    f = dict(zip(FEATURE_NAMES, features))
    if f["no_text"]:
        return "other", 0.5
    score = {
        "receipt": 3 * f["kw_receipt"] + 0.6 * f["n_amounts"] + 1.0 * f["has_total"],
        "chat": 2.5 * f["kw_chat"] + 0.4 * f["n_times"],
        "code": 3 * f["kw_code"] + 4 * f["ident_ratio"],
        "notes": 2 * f["kw_notes"] + 1.5 * f["low_conf_ratio"] + (0.8 if f["ocr_conf"] and f["ocr_conf"] < 0.55 else 0),
        "document": 1.2 * f["kw_document"] + (0.5 if f["log_words"] > math.log1p(60) else 0),
    }
    best = max(score, key=score.get)
    if score[best] < 0.45:
        return "other", 0.4
    return best, min(0.9, 0.4 + score[best] / 4)


def predict(features: Sequence[float], clip_vec: Optional[np.ndarray] = None) -> tuple[str, float, dict]:
    """Return (label, confidence, probabilities). label is one of LABELS."""
    w = _weights()
    if w:
        x = np.asarray(features, dtype=np.float64)
        if clip_vec is not None and "with_clip" in w:
            model = w["with_clip"]
            x = np.concatenate([x, np.asarray(clip_vec, dtype=np.float64)])
        else:
            model = w.get("text_only")
        if model:
            p = _apply(model, x)
            k = int(p.argmax())
            return w["labels"][k], float(p[k]), {lab: float(v) for lab, v in zip(w["labels"], p)}
    lab, conf = rule_label(features)
    return lab, conf, {lab: conf}


def mode() -> str:
    w = _weights()
    return "trained classifier" if w else "keyword rules"


def features_for_doc(conn, doc_id: int):
    """Recompute the labeler inputs for an indexed page: (text features, clip vector or None)."""
    from . import extract
    from .visual import from_blob
    d = conn.execute("SELECT ocr_conf, ocr_regions, ocr_low FROM documents WHERE id=?", (doc_id,)).fetchone()
    t = conn.execute("SELECT extracted_text FROM documents_raw WHERE rowid=?", (doc_id,)).fetchone()
    text = t[0] if t else ""
    feats = extract.text_features(text, d["ocr_conf"] or 0.0, d["ocr_regions"] or 0, d["ocr_low"] or 0)
    e = conn.execute("SELECT vec FROM embeddings WHERE doc_id=?", (doc_id,)).fetchone()
    return feats, (from_blob(e[0]) if e else None)


def relabel_all(conn) -> int:
    """Re-run the labeler on every indexed page (after the weights file changed). No OCR needed."""
    _weights.cache_clear()
    n = 0
    for (doc_id,) in conn.execute("SELECT id FROM documents").fetchall():
        feats, vec = features_for_doc(conn, doc_id)
        lab, conf, _ = predict(feats, vec)
        conn.execute("UPDATE documents SET label=?, label_conf=? WHERE id=?", (None if lab == "other" else lab, conf, doc_id))
        n += 1
    conn.commit()
    return n
