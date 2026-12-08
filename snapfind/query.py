"""
Understands simple structured searches typed in plain English, e.g.

    receipts over $50 this month
    chats with a phone number
    notes from last week
    invoices between $100 and $500 in 2025
    type:code fetchUsers

Filter phrases are removed from the query; whatever words are left are a
normal text search. Amount and date filters are strict. A label word
("receipts") is soft: it matches images auto-labelled as receipts OR images
whose text contains the word, so a typed document titled "Field Notes" still
shows up for "notes".
"""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Optional

LABEL_WORDS = {
    "receipt": ["receipts", "receipt", "bills", "bill", "invoices", "invoice"],
    "chat": ["chats", "chat", "messages", "conversations", "conversation", "texts"],
    "code": ["code", "snippets", "snippet", "programming"],
    "notes": ["notes", "note", "handwritten", "handwriting", "whiteboards", "whiteboard"],
    "document": ["documents", "document", "docs", "letters", "letter", "pdfs", "pdf"],
}
_WORD2LABEL = {w: lab for lab, ws in LABEL_WORDS.items() for w in ws}

_MONTH_NAMES = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}
_MONTH_NAMES.update({m.lower(): i for i, m in enumerate(calendar.month_abbr) if m})

_CUR = r"(?:\$|usd|rs\.?|₹|€|£|rm|inr)?\s*"
_N = r"(\d+(?:[.,]\d+)?)"


@dataclass
class Parsed:
    text: str = ""
    label: Optional[str] = None
    label_explicit: bool = False
    amount_min: Optional[float] = None       # inclusive
    amount_max: Optional[float] = None       # inclusive
    date_from: Optional[date] = None
    date_to: Optional[date] = None
    has: list[str] = field(default_factory=list)   # email / phone / amount / date
    notes: list[str] = field(default_factory=list)
    visual_text: str = ""     # what picture search looks for (filters removed, label words kept)
    label_word: str = ""      # the word that implied the label ("bill")

    def has_filters(self) -> bool:
        return any(v is not None for v in (self.amount_min, self.amount_max, self.date_from, self.date_to)) or bool(self.has)


def _num(s: str) -> float:
    return float(s.replace(",", ""))


def _month_range(y: int, m: int) -> tuple[date, date]:
    return date(y, m, 1), date(y, m, calendar.monthrange(y, m)[1])


def parse(q: str, today: Optional[date] = None) -> Parsed:
    today = today or date.today()
    p = Parsed()
    s = " " + q.strip() + " "

    def cut(pattern, fn):
        nonlocal s
        m = re.search(pattern, s, re.I)
        if m:
            fn(m)
            s = s[:m.start()] + " " + s[m.end():]
            return True
        return False

    # explicit type:xxx
    cut(r"\btype:(\w+)", lambda m: (setattr(p, "label", _WORD2LABEL.get(m.group(1).lower(), m.group(1).lower())), setattr(p, "label_explicit", True)))

    # amounts
    def between(m):
        p.amount_min, p.amount_max = sorted((_num(m.group(1)), _num(m.group(2))))
        p.notes.append(f"amount ${p.amount_min:g}–${p.amount_max:g}")
    cut(rf"\b(?:costing\s+|for\s+)?between\s+{_CUR}{_N}\s*(?:and|to|-)\s*{_CUR}{_N}", between)

    def over(m):
        v = _num(m.group(2))
        strict = m.group(1).lower() not in ("at least", ">=", "min", "minimum")
        p.amount_min = v + 0.005 if strict else v
        p.notes.append(f"amount over ${v:g}" if strict else f"amount ≥ ${v:g}")
    cut(rf"(?:\bcosting\s+|\bfor\s+)?(over|above|more than|greater than|at least|>=|>|min(?:imum)?)\s*{_CUR}{_N}", over)

    def under(m):
        v = _num(m.group(2))
        strict = m.group(1).lower() not in ("at most", "<=", "max", "maximum")
        p.amount_max = v - 0.005 if strict else v
        p.notes.append(f"amount under ${v:g}" if strict else f"amount ≤ ${v:g}")
    cut(rf"(?:\bcosting\s+|\bfor\s+)?(under|below|less than|cheaper than|at most|<=|<|max(?:imum)?)\s*{_CUR}{_N}", under)

    # relative dates. A bare "today" or "this month" is only a filter next to
    # another filter or a type word ("receipts this month"); on its own it is
    # just a word to search for (a quote card that says "Make today count").
    before_dates = s
    notes_before = len(p.notes)
    date_flags = {"set": False, "prep": False}

    def rel(m):
        date_flags["set"] = True
        date_flags["prep"] = date_flags["prep"] or bool(re.match(r"\s*(from|dated|in)\b", m.group(0), re.I))
        w = m.group(1).lower().replace("  ", " ")
        if w == "today":
            p.date_from = p.date_to = today
        elif w == "yesterday":
            p.date_from = p.date_to = today - timedelta(days=1)
        elif w == "this week":
            p.date_from, p.date_to = today - timedelta(days=today.weekday()), today
        elif w == "last week":
            start = today - timedelta(days=today.weekday() + 7)
            p.date_from, p.date_to = start, start + timedelta(days=6)
        elif w == "this month":
            p.date_from, p.date_to = date(today.year, today.month, 1), today
        elif w == "last month":
            y, mth = (today.year, today.month - 1) if today.month > 1 else (today.year - 1, 12)
            p.date_from, p.date_to = _month_range(y, mth)
        elif w == "this year":
            p.date_from, p.date_to = date(today.year, 1, 1), today
        elif w == "last year":
            p.date_from, p.date_to = date(today.year - 1, 1, 1), date(today.year - 1, 12, 31)
        p.notes.append(w)
    cut(r"\b(?:from\s+|dated\s+|in\s+)?(today|yesterday|this week|last week|this month|last month|this year|last year)\b", rel)

    def lastn(m):
        date_flags["set"] = True
        date_flags["prep"] = date_flags["prep"] or bool(re.match(r"\s*(in|from)\b", m.group(0), re.I))
        n = int(m.group(1))
        p.date_from, p.date_to = today - timedelta(days=n), today
        p.notes.append(f"last {n} days")
    cut(r"\b(?:in\s+|from\s+)?(?:the\s+)?(?:last|past)\s+(\d{1,3})\s+days?\b", lastn)

    mon_pat = "|".join(sorted(_MONTH_NAMES, key=len, reverse=True))

    def month(m):
        mth = _MONTH_NAMES[m.group(1).lower()]
        y = int(m.group(2)) if m.group(2) else (today.year if mth <= today.month else today.year - 1)
        p.date_from, p.date_to = _month_range(y, mth)
        p.notes.append(f"{calendar.month_name[mth]} {y}")
    cut(rf"\b(?:in|from|during|dated)\s+({mon_pat})\.?(?:\s+(\d{{4}}))?\b", month)

    def year(m):
        y = int(m.group(1))
        p.date_from, p.date_to = date(y, 1, 1), date(y, 12, 31)
        p.notes.append(str(y))
    cut(r"\b(?:in|from|during)\s+((?:19|20)\d{2})\b", year)

    # has: email / phone / amount / date
    def has(m):
        w = m.group(1).lower()
        k = {"email": "email", "emails": "email", "email address": "email", "phone": "phone", "phone number": "phone",
             "phone numbers": "phone", "number": "phone", "amount": "amount", "price": "amount", "prices": "amount",
             "date": "date", "dates": "date"}[w]
        p.has.append(k)
        p.notes.append(f"has {k}")
    while cut(r"\b(?:with|containing|that have|having|has)\s+(?:an?\s+|some\s+)?(email address|emails?|phone numbers?|phone|number|amount|prices?|price|dates?)\b", has):
        pass

    if date_flags["set"] and not date_flags["prep"]:
        has_label_word = p.label is not None or any(_WORD2LABEL.get(t.lower()) for t in re.findall(r"[A-Za-z]+", s))
        other = p.amount_min is not None or p.amount_max is not None or bool(p.has)
        if not (has_label_word or other):
            # undo: treat the date words as ordinary search words
            removed = [n for n in p.notes[notes_before:] if not n.startswith(("amount", "has "))]
            p.notes = [n for n in p.notes if n not in removed]
            p.date_from = p.date_to = None
            s = before_dates if not p.has else s
    p.visual_text = " ".join(re.sub(r"^\s*(?:show me|find|search for|all)\s+", " ", s, flags=re.I).split())

    # label words (soft)
    if p.label is None:
        toks = re.findall(r"[A-Za-z]+", s)
        for t in toks:
            lab = _WORD2LABEL.get(t.lower())
            if lab:
                p.label = lab
                p.label_word = t.lower()
                s = re.sub(rf"\b{re.escape(t)}\b", " ", s, count=1)
                break
    if p.label:
        p.notes.insert(0, f"type: {p.label}")

    leftover = re.sub(r"\b(?:from|in|with|of|all|show|me|find|the|a|an|that|which|are|were|dated|on)\b", " ", s, flags=re.I) if (p.label or p.has_filters()) else s
    leftover = re.sub(r"^\s*(?:please\s+)?(?:show me|find me|find|search for|look for)\s+", " ", leftover, flags=re.I)
    p.text = " ".join(leftover.split())
    return p
