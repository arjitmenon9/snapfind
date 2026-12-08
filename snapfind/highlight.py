"""
Highlight the searched words inside the picture.

At index time the OCR keeps where every word sits (snapfind.ocr.OCRResult.boxes,
stored in the word_boxes table). Here we pick the boxes whose word matches the
query by the same rules the text search uses (same word or ending, start of a
word for 4+ letters, look-alike characters, similar spelling, inside a glued
word) and paint them like a highlighter pen.
"""

from __future__ import annotations

import re
from typing import Iterable

from PIL import Image, ImageDraw

from .db import _FILLER, _canon, _edit_distance, _terms

_SPLIT = re.compile(r"[^0-9a-z]+")
_SUFFIXES = ("ing", "es", "ed", "s")


def _stem(w: str) -> str:
    for suf in _SUFFIXES:
        if len(w) > len(suf) + 2 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def query_terms(text: str) -> list[str]:
    terms = [t.lower() for t in _terms(text or "")]
    if len(terms) >= 3:
        kept = [t for t in terms if t not in _FILLER]
        if len(kept) >= 2:
            terms = kept
    return list(dict.fromkeys(terms))


def _part_matches(part: str, t: str) -> bool:
    if not part:
        return False
    if part == t or _stem(part) == _stem(t):
        return True
    if len(t) < 4:
        return False
    if part.startswith(t) or _canon(part) == _canon(t) or _canon(part).startswith(_canon(t)):
        return True
    if len(t) >= 5:
        if t in part:  # glued words: "COFFEEFIRST"
            return True
        limit = 1 if len(t) <= 8 else 2
        if abs(len(part) - len(t)) <= limit and _edit_distance(part, t, limit) <= limit:
            return True
    return False


def word_matches(word: str, terms: Iterable[str]) -> bool:
    low = word.lower()
    parts = [low] + [p for p in _SPLIT.split(low) if p and p != low]
    return any(_part_matches(p, t) for t in terms for p in parts)


def matching_boxes(boxes, query_text: str) -> list[tuple]:
    """
    Boxes to highlight. A query word with no box under the normal rules (the
    picture was read slightly differently, e.g. "quna" for "Luna") falls back to
    the closest-spelled word in the picture, if it is close enough.
    """
    terms = query_terms(query_text)
    if not terms or not boxes:
        return []
    picked: list[tuple] = []
    for t in terms:
        hits = [b for b in boxes if word_matches(b[0], [t])]
        if not hits and len(t) >= 4:
            limit = max(1, len(t) // 3)
            scored = []
            for b in boxes:
                w = _SPLIT.sub("", b[0].lower())
                if abs(len(w) - len(t)) <= limit:
                    d = _edit_distance(w, t, limit)
                    if d <= limit:
                        scored.append((d, b))
            if scored:
                best = min(d for d, _ in scored)
                hits = [b for d, b in scored if d == best]
        for b in hits:
            if b not in picked:
                picked.append(b)
    return picked


def draw(img: Image.Image, boxes, color=(255, 214, 0), alpha: int = 105) -> Image.Image:
    """Return a copy of img with translucent highlighter boxes (coordinates are 0..1 fractions)."""
    if not boxes:
        return img
    base = img.convert("RGBA")
    W, H = base.size
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    line = max(2, round(min(W, H) / 220))
    for _w, x0, y0, x1, y1 in boxes:
        bh = (y1 - y0) * H
        pad_x, pad_y = max(2.0, bh * 0.12), max(2.0, bh * 0.12)
        box = [x0 * W - pad_x, y0 * H - pad_y, x1 * W + pad_x, y1 * H + pad_y]
        d.rounded_rectangle(box, radius=max(2, int(bh * 0.2)), fill=color + (alpha,), outline=(255, 140, 0, 235), width=line)
    return Image.alpha_composite(base, layer).convert("RGB")
