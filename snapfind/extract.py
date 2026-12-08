"""
Structured information pulled out of the OCR text:

  * entities : emails, phone numbers, money amounts (and which one is the total), dates
  * features : numbers that describe the text (used by the labeler)

All regex-based, so it works offline and is easy to inspect.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import date
from typing import Optional

# --------------------------------------------------------------------------
# Entities
# --------------------------------------------------------------------------

_EMAIL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._%+-]*@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")

_PHONE_PATTERNS = [
    # North America: (617) 555-0134, 617-555-0134, +1 617 555 0134, 617.555.0134
    re.compile(r"(?<![\d$.,])(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]\d{4}(?![\d])"),
    # International with a leading +: +44 20 7946 0958, +91 98765 43210, +60 3-1234 5678
    re.compile(r"(?<![\d])\+\d{1,3}[\s.-]?\d{1,5}(?:[\s.-]?\d{2,5}){1,3}(?![\d])"),
    # Area-code style with trunk 0: 03-12345678, 012-345 6789, 07-861 3131
    re.compile(r"(?<![\d.,/])0\d{1,2}[\s-]\d{3,4}[\s-]?\d{3,5}(?![\d.,/])"),
]

_CUR = r"(?:US\$|\$|USD|€|EUR|£|GBP|₹|INR|Rs\.?|RM|MYR)"
_NUM = r"\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?"
_AMOUNT_CUR = re.compile(rf"{_CUR}\s?({_NUM})(?![\d%])", re.I)
_AMOUNT_CUR_SPLIT = re.compile(rf"{_CUR}\s?(\d{{1,6}}) (\d{{2}})(?![\d.,])", re.I)   # "$27 10" = $27.10
_AMPM = re.compile(r"^\s?(?:am|pm|a\.m|p\.m)\b", re.I)
_MONEY_WORDS = re.compile(r"\b(total|subtotal|tax|price|amount|paid|payment|cash|balance|due|invoice|receipt|cost|fee|rm|usd|inr)\b", re.I)
_AMOUNT_CUR_AFTER = re.compile(rf"(?<![\w.,])({_NUM})\s?(?:USD|EUR|INR|dollars)\b", re.I)
_AMOUNT_DEC = re.compile(r"(?<![\w.,:/-])(\d{1,3}(?:,\d{3})+\.\d{2}|\d+\.\d{2})(?![\d%/.:-]|[A-Za-z])")

_MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
_MON = r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
_DATE_ISO = re.compile(r"(?<!\d)(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?!\d)")
_DATE_NUM = re.compile(r"(?<![\d.])(\d{1,2}) ?[-/.] ?(\d{1,2}) ?[-/.] ?(\d{4}|\d{2})(?![\d.])")
_DATE_DMY_TXT = re.compile(rf"(?<!\d)(\d{{1,2}})(?:st|nd|rd|th)?[\s-]+{_MON}\.?[\s,-]+(\d{{4}}|\d{{2}})(?!\d)", re.I)
_DATE_MDY_TXT = re.compile(rf"\b{_MON}\.?\s*(\d{{1,2}})(?:st|nd|rd|th)?\s*,?\s*(\d{{4}})(?!\d)", re.I)

_TOTAL_SKIP_NEXT = {"qty", "quantity", "items", "item", "tax", "gst", "sst", "discount", "savings", "saved", "excl", "excluding", "pcs", "units", "count"}


@dataclass
class Entities:
    emails: list[str] = field(default_factory=list)
    phones: list[str] = field(default_factory=list)          # digits only
    amounts: list[float] = field(default_factory=list)
    total: Optional[float] = None
    dates: list[str] = field(default_factory=list)           # ISO yyyy-mm-dd
    ambiguous_dates: list[str] = field(default_factory=list) # extra readings of dd/mm vs mm/dd

    def all_dates(self) -> list[str]:
        return sorted(set(self.dates) | set(self.ambiguous_dates))

    def doc_amount(self) -> Optional[float]:
        """The amount that 'receipts over $50' compares against."""
        if self.total is not None:
            return self.total
        return max(self.amounts) if self.amounts else None


def _year(y: str) -> int:
    y = int(y)
    return 2000 + y if y < 100 else y


def _valid(y, m, d) -> Optional[str]:
    try:
        if not 1990 <= y <= 2100:
            return None
        return date(y, m, d).isoformat()
    except ValueError:
        return None


def find_dates(text: str) -> tuple[list[str], list[str]]:
    """Returns (dates, ambiguous_alternatives)."""
    out, amb = [], []
    spans = []
    for m in _DATE_ISO.finditer(text):
        iso = _valid(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if iso:
            out.append(iso)
            spans.append(m.span())
    for m in _DATE_NUM.finditer(text):
        if any(a <= m.start() < b for a, b in spans):
            continue
        a, b, y = int(m.group(1)), int(m.group(2)), _year(m.group(3))
        if len(m.group(3)) == 2 and m.group(0).count(".") == 2:
            continue  # 12.30.45 style - probably not a date
        mdy, dmy = _valid(y, a, b), _valid(y, b, a)
        if mdy and dmy and mdy != dmy:
            out.append(mdy)       # US reading first,
            amb.append(dmy)       # day-first reading kept as an alternative
        elif mdy or dmy:
            out.append(mdy or dmy)
    for m in _DATE_DMY_TXT.finditer(text):
        iso = _valid(_year(m.group(3)), _MONTHS[m.group(2)[:3].lower()], int(m.group(1)))
        if iso:
            out.append(iso)
    for m in _DATE_MDY_TXT.finditer(text):
        iso = _valid(int(m.group(3)), _MONTHS[m.group(1)[:3].lower()], int(m.group(2)))
        if iso:
            out.append(iso)
    return list(dict.fromkeys(out)), [a for a in dict.fromkeys(amb) if a not in out]


def find_phones(text: str) -> list[str]:
    found = []
    for pat in _PHONE_PATTERNS:
        for m in pat.finditer(text):
            s = m.group(0)
            digits = re.sub(r"\D", "", s)
            if not 9 <= len(digits) <= 13:
                continue
            if _DATE_ISO.fullmatch(s.strip()) or _DATE_NUM.fullmatch(s.strip()):
                continue
            found.append(digits[-10:] if len(digits) > 10 else digits)
    return list(dict.fromkeys(found))


def find_emails(text: str) -> list[str]:
    t = re.sub(r"\s*@\s*", "@", text)
    t = re.sub(r"(@[A-Za-z0-9-]+)\s*\.\s*(com|org|net|edu|io|ai|co|gov|uk|in)\b", r"\1.\2", t)
    return list(dict.fromkeys(e.lower().rstrip(".") for e in _EMAIL.findall(t)))


def _to_float(s: str) -> Optional[float]:
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return None


_DATE_ANY = re.compile(r"(?:\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4})\s*$")


def find_amounts(text: str) -> tuple[list[float], Optional[float]]:
    phone_digits = set(find_phones(text))
    vals = []
    pos_vals = []  # (char position, value)
    money_context = bool(re.search(r"[$€£₹]", text) or _MONEY_WORDS.search(text))
    split_spans = []
    for m in _AMOUNT_CUR_SPLIT.finditer(text):
        v = round(float(f"{m.group(1)}.{m.group(2)}"), 2)
        vals.append(v)
        pos_vals.append((m.start(1), v))
        split_spans.append(m.span())
    for pat in (_AMOUNT_CUR, _AMOUNT_CUR_AFTER, _AMOUNT_DEC):
        for m in pat.finditer(text):
            v = _to_float(m.group(1))
            if v is None or v <= 0 or v > 10_000_000:
                continue
            if any(a <= m.start() < b for a, b in split_spans):
                continue
            if pat is _AMOUNT_DEC:
                whole, frac = m.group(1).replace(",", "").split(".")
                looks_like_time = int(whole) <= 23 and int(frac) <= 59
                if looks_like_time and (_AMPM.match(text[m.end():m.end() + 6]) or not money_context):
                    continue  # "9:30 AM" read as 9.30
            if re.sub(r"\D", "", m.group(1)) in phone_digits:
                continue
            if pat is _AMOUNT_DEC and _DATE_ANY.search(text[max(0, m.start(1) - 14):m.start(1)]) and v < 24:
                continue  # "10/10/2025 13.24" is a time read with a dot, not money
            vals.append(round(v, 2))
            pos_vals.append((m.start(1), round(v, 2)))
    pos_vals.sort()
    # "$" is often read as 8 (or 4, 9, 5, 6): "$27.10" -> "827.10". If both readings
    # were found, keep the one without the stray leading digit.
    if "$" in text:
        vs = set(vals)
        bad = {v for v in vs if f"{v:.2f}"[0] in "845963" and len(f"{v:.2f}") > 4 and round(float(f"{v:.2f}"[1:]), 2) in vs}
        vals = [v for v in vals if v not in bad]
        pos_vals = [(p, v) for p, v in pos_vals if v not in bad]
    # Total: the first amount right after a "total" word (not subtotal / total qty / total tax).
    cands = []
    for m in re.finditer(r"(?<![a-z])(grand\s+total|total\s+due|amount\s+due|balance\s+due|total(?:\s+amount)?|amount\s+paid|net\s+total|nett\s+total|total\s+payable|net)\b", text, re.I):
        before = text[max(0, m.start() - 4):m.start()].lower()
        if "sub" in before:
            continue
        after = text[m.end():m.end() + 40].lower().split()
        if after and after[0].strip(":()#") in _TOTAL_SKIP_NEXT:
            continue
        nxt = [v for p, v in pos_vals if m.end() <= p <= m.end() + 28]
        if nxt:
            cands.append(nxt[0])
    total = None
    if cands:
        # a receipt repeats its total (TOTAL / ROUNDED / CARD): prefer the value seen most often
        freq = {v: sum(1 for _, x in pos_vals if x == v) for v in cands}
        total = max(cands, key=lambda v: (freq[v], v))
    elif vals:
        # no readable "total": the largest amount that isn't cash handed over or change
        skip = set()
        for m in re.finditer(r"\b(cash|change|tender(?:ed)?|paid|rounding|deposit)\b", text, re.I):
            skip |= {v for p, v in pos_vals if m.end() <= p <= m.end() + 20}
        rest = [v for v in vals if v not in skip] or vals
        total = max(rest)
    return list(dict.fromkeys(vals)), total


def extract_entities(text: str) -> Entities:
    dates, amb = find_dates(text)
    amounts, total = find_amounts(text)
    return Entities(emails=find_emails(text), phones=find_phones(text), amounts=amounts, total=total,
                    dates=dates, ambiguous_dates=amb)


# --------------------------------------------------------------------------
# Text features for the labeler
# --------------------------------------------------------------------------

KEYWORDS = {
    "receipt": "total subtotal sub tax gst sst vat cash change receipt invoice qty amount visa mastercard amex paid payment "
               "rounding discount item items price tender balance due card debit credit thank cashier tel bill order",
    "chat": "message messages online typing delivered read reply sent you lol ok okay thanks haha yes yeah sure tonight "
            "tomorrow see what when are can will i'll i'm u im k chat",
    "code": "def return import from class function const let var public private void int include select where print console "
            "async await self this if else for while true false null none new try catch except lambda npm pip git sudo "
            "docker echo install build commit main html div script src http https api json",
    "notes": "todo list notes remember call buy ideas plan meeting lecture chapter study goals pick need ask",
    "document": "the of and to in is that for with as be by this are on report policy section page shall please "
                "dear sincerely regards guidelines abstract introduction",
}
_KW_SETS = {k: set(v.split()) for k, v in KEYWORDS.items()}
_IDENT = re.compile(r"^[a-z]+[A-Z][A-Za-z]*$|^[a-z]+_[a-z_]+$|.*[(){}\[\];=<>]+.*")
_TIME = re.compile(r"\b\d{1,2}:\d{2}\b")

FEATURE_NAMES = (["log_words", "mean_word_len", "digit_ratio", "upper_ratio", "n_amounts", "has_total", "n_dates", "n_emails",
                  "n_phones", "n_times", "ident_ratio", "ocr_conf", "low_conf_ratio", "no_text"]
                 + [f"kw_{k}" for k in KEYWORDS])


def text_features(text: str, ocr_conf: float = 0.0, n_regions: int = 0, n_low: int = 0, ents: Optional[Entities] = None) -> list[float]:
    words = text.split()
    n = len(words)
    low = [w.lower().strip(".,:;!?") for w in words]
    ents = ents or extract_entities(text)
    chars = "".join(words)
    f = [
        math.log1p(n),
        (sum(len(w) for w in words) / n) if n else 0.0,
        (sum(c.isdigit() for c in chars) / len(chars)) if chars else 0.0,
        (sum(c.isupper() for c in chars) / max(1, sum(c.isalpha() for c in chars))) if chars else 0.0,
        math.log1p(len(ents.amounts)),
        1.0 if ents.total is not None else 0.0,
        math.log1p(len(ents.dates)),
        math.log1p(len(ents.emails)),
        math.log1p(len(ents.phones)),
        math.log1p(len(_TIME.findall(text))),
        (sum(1 for w in words if _IDENT.match(w)) / n) if n else 0.0,
        ocr_conf,
        (n_low / (n_low + n_regions)) if (n_low + n_regions) else 0.0,
        1.0 if n == 0 else 0.0,
    ]
    for k in KEYWORDS:
        hits = sum(1 for w in low if w in _KW_SETS[k])
        f.append(hits / n if n else 0.0)
    return f
