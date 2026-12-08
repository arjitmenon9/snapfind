"""
OCR for SnapFind.

Engines
  * EasyOCR    main engine (deep learning; good on photos, memes, screenshots)
  * RapidOCR   second engine = PaddleOCR's PP-OCR models packaged for ONNX.
               It reads handwriting and script fonts differently from EasyOCR,
               is fast (~0.5 s per image on a laptop CPU), and its words are
               pooled with EasyOCR's.
  * Tesseract  fallback when EasyOCR is not installed

SNAPFIND_OCR=auto|easyocr|tesseract picks the main engine (default auto).
SNAPFIND_SECOND_OCR=always|weak|off controls RapidOCR (see config.py).

Why several passes: a single read misses or garbles words in stylised text.
The same image read at another scale, with a more sensitive detector, or by a
different model often gets those words right, and pooling words is safe for
search: an extra misread token rarely matches a real query, while a missed
word is a search that fails.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Union

from PIL import Image, ImageOps

from . import config

_TESS_MIN_CONF = 55        # Tesseract reports 0-100
_EASY_MIN_CONF = 0.30      # EasyOCR reports 0-1
_RAPID_MIN_CONF = float(os.environ.get("SNAPFIND_RAPID_MIN_CONF", "0.55"))

# The extra "sensitive detector" EasyOCR pass is a full second read (slow).
# Measured on the tuning half of the test set it added 1 found keyword in 648
# once RapidOCR runs too, so by default it only runs when almost nothing was read.
#   weak (default): only if fewer than 3 words were found;  1: whenever a read looks shaky;  0: never
_SENSITIVE = os.environ.get("SNAPFIND_OCR_SENSITIVE", "weak").lower()

# Bump when the extraction pipeline changes so already-indexed images get
# re-OCR'd instead of being skipped as "unchanged".
PIPELINE_VERSION = "v4"


@dataclass
class OCRResult:
    text: str
    words: list[str] = field(default_factory=list)
    mean_conf: float = 0.0     # mean confidence of the regions that were kept
    n_regions: int = 0         # regions kept
    n_low: int = 0             # regions dropped for low confidence
    engines: list[str] = field(default_factory=list)
    # Where each word sits in the picture: (word, x0, y0, x1, y1) as fractions of
    # the picture's width/height (0..1), so they fit the thumbnail and full view alike.
    boxes: list[tuple] = field(default_factory=list)


# --------------------------------------------------------------------------
# Engine availability
# --------------------------------------------------------------------------

_easy_reader = None
_easy_available: Optional[bool] = None
_easy_error = ""
_rapid = None
_rapid_available: Optional[bool] = None
_rapid_error = ""


def _easyocr_installed() -> bool:
    global _easy_available, _easy_error
    if _easy_available is None:
        try:
            import easyocr  # noqa: F401
            _easy_available = True
        except Exception as e:  # ImportError, or torch failing to load, etc.
            _easy_available = False
            _easy_error = f"{type(e).__name__}: {e}"
    return _easy_available


def easyocr_error() -> str:
    _easyocr_installed()
    return _easy_error


def rapidocr_available() -> bool:
    global _rapid_available, _rapid_error
    if _rapid_available is None:
        try:
            from rapidocr_onnxruntime import RapidOCR  # noqa: F401
            _rapid_available = True
        except Exception as e:
            _rapid_available = False
            _rapid_error = f"{type(e).__name__}: {e}"
    return _rapid_available


def rapidocr_error() -> str:
    rapidocr_available()
    return _rapid_error


def active_engine() -> str:
    choice = os.environ.get("SNAPFIND_OCR", "auto").lower()
    if choice in ("tesseract", "easyocr"):
        return choice
    return "easyocr" if _easyocr_installed() else "tesseract"


def second_engine() -> str:
    if config.SECOND_OCR == "off" or not rapidocr_available():
        return ""
    return "ppocrv5" if _ppv5_present() else "rapidocr"


def engine_tag() -> str:
    s = second_engine()
    return f"{active_engine()}{'+' + s if s else ''}-{PIPELINE_VERSION}"


def _get_easy_reader():
    global _easy_reader
    if _easy_reader is None:
        import easyocr
        _easy_reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    return _easy_reader


_PPV5 = Path(__file__).resolve().parent / "models" / "ppocrv5"


def _join_parts() -> None:
    """rec.onnx is stored in the repository as two parts (GitHub's web upload limit); join them once."""
    rec = _PPV5 / "rec.onnx"
    parts = sorted(_PPV5.glob("rec.onnx.part*"))
    if not rec.exists() and parts:
        with open(rec, "wb") as out:
            for part in parts:
                out.write(part.read_bytes())


def _ppv5_present() -> bool:
    try:
        _join_parts()
    except OSError:
        pass
    return all((_PPV5 / f).exists() for f in ("det.onnx", "rec.onnx", "ppocrv5_dict.txt"))


def _get_rapid():
    """RapidOCR running PaddleOCR's PP-OCRv5 models (bundled in snapfind/models/ppocrv5;
    much better on handwriting than the PP-OCRv4 models RapidOCR ships with)."""
    global _rapid
    if _rapid is None:
        from rapidocr_onnxruntime import RapidOCR
        if _ppv5_present():
            _rapid = RapidOCR(det_model_path=str(_PPV5 / "det.onnx"), rec_model_path=str(_PPV5 / "rec.onnx"),
                              rec_keys_path=str(_PPV5 / "ppocrv5_dict.txt"))
        else:
            _rapid = RapidOCR()
    return _rapid


def warmup() -> None:
    """Load the OCR models now (EasyOCR downloads ~100 MB on first use)."""
    if active_engine() == "easyocr":
        _get_easy_reader()
    if second_engine():
        _get_rapid()


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

_WORD_CLEAN = re.compile(r"^[^\w$€£₹@#]+|[^\w%]+$")
_NON_LATIN = re.compile(r"[Ѐ-ӿ֐-ۿ฀-๿぀-ヿ㐀-鿿가-힯]")


def _clean_word(raw: str) -> str:
    """Strip surrounding punctuation; reject tokens that don't look like words."""
    w = raw.strip()
    w = _WORD_CLEAN.sub("", w)
    if not w:
        return ""
    alnum = sum(ch.isalnum() for ch in w)
    if alnum == 0:
        return ""
    if alnum / len(w) < 0.6:
        return ""
    if len(w) == 1 and w.lower() not in {"i", "a"} and not w.isdigit():
        return ""
    return w


def _prep(img: Image.Image, max_edge: int = 2200, min_edge: int = 900) -> Image.Image:
    img = img.convert("RGB")
    long_edge = max(img.size)
    if long_edge > max_edge:
        s = max_edge / long_edge
        img = img.resize((max(1, int(img.width * s)), max(1, int(img.height * s))), Image.LANCZOS)
    elif long_edge < min_edge:
        s = min_edge / long_edge
        img = img.resize((max(1, int(img.width * s)), max(1, int(img.height * s))), Image.LANCZOS)
    return img


def _dedupe_keep_order(words: list[str]) -> list[str]:
    seen, out = set(), []
    for w in words:
        k = w.lower()
        if k not in seen:
            seen.add(k)
            out.append(w)
    return out


def _reading_order(regions):
    """Sort (text, conf, x, y, h) regions into lines (top to bottom), each line left to right."""
    if not regions:
        return regions
    hs = sorted(r[4] for r in regions)
    tol = max(hs[len(hs) // 2] * 0.55, 1.0)
    rs = sorted(regions, key=lambda r: r[3] + r[4] / 2)
    lines, cur, cur_y = [], [], None
    for r in rs:
        yc = r[3] + r[4] / 2
        if cur and abs(yc - cur_y) > tol:
            lines.append(cur)
            cur = []
        cur.append(r)
        cur_y = sum(x[3] + x[4] / 2 for x in cur) / len(cur)
    if cur:
        lines.append(cur)
    return [r for line in lines for r in sorted(line, key=lambda r: r[2])]


def _region_word_boxes(text: str, x: float, y: float, w: float, h: float, W: float, H: float):
    """Split one detected line/region into per-word boxes (by character count) as 0..1 fractions."""
    toks = text.split()
    if not toks or w <= 0 or h <= 0:
        return []
    n = len(text)
    out, pos = [], 0
    for tok in toks:
        start = text.find(tok, pos)
        pos = start + len(tok)
        word = _clean_word(tok)
        if not word:
            continue
        x0 = x + w * start / n
        x1 = x + w * pos / n
        out.append((word, max(0.0, x0 / W), max(0.0, y / H), min(1.0, x1 / W), min(1.0, (y + h) / H)))
    return out


def _iou(a, b) -> float:
    ix = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    iy = max(0.0, min(a[4], b[4]) - max(a[2], b[2]))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    ua = (a[3] - a[1]) * (a[4] - a[2]) + (b[3] - b[1]) * (b[4] - b[2]) - inter
    return inter / ua if ua > 0 else 0.0


def merge_boxes(boxes):
    """The same word read by several passes: keep one box per spot."""
    out = []
    for b in boxes:
        k = b[0].lower()
        if any(o[0].lower() == k and _iou(o, b) > 0.3 for o in out):
            continue
        out.append(tuple(round(v, 4) if isinstance(v, float) else v for v in b))
    return out


# Optional on-disk cache of raw engine output, used by the evaluation tools so
# the slow OCR passes run once while the rest of the pipeline is tuned.
_RAW_CACHE = os.environ.get("SNAPFIND_RAW_CACHE", "")


def _cached(name: str, arr, fn: Callable[[], list]):
    if not _RAW_CACHE:
        return fn()
    key = hashlib.sha1(arr.tobytes() + str(arr.shape).encode() + name.encode()).hexdigest()
    p = Path(_RAW_CACHE) / key[:2] / f"{key}.json"
    if p.exists():
        return [tuple(r) for r in json.loads(p.read_text())]
    res = fn()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res))
    return res


# --------------------------------------------------------------------------
# EasyOCR + RapidOCR
# --------------------------------------------------------------------------

def _easy_pass(arr, **kw):
    reader = _get_easy_reader()
    out = []
    for bbox, text, conf in reader.readtext(arr, detail=1, paragraph=False, **kw):
        xs = [p[0] for p in bbox]
        ys = [p[1] for p in bbox]
        out.append((text, float(conf), float(min(xs)), float(min(ys)), float(max(ys) - min(ys)), float(max(xs) - min(xs))))
    return out


def _easy_line(arr):
    reader = _get_easy_reader()
    h, w = arr.shape[:2]
    return [(t, float(c), 0.0, 0.0, float(h), float(w)) for _b, t, c in reader.recognize(arr, horizontal_list=[[0, w, 0, h]], free_list=[])]


def _rapid_pass(arr):
    eng = _get_rapid()
    res, _ = eng(arr[:, :, ::-1].copy())  # RapidOCR expects BGR like OpenCV
    out = []
    for box, text, conf in res or []:
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        out.append((text, float(conf), float(min(xs)), float(min(ys)), float(max(ys) - min(ys)), float(max(xs) - min(xs))))
    return out


def _passes_for(img: Image.Image, orig_size):
    """Run (or fetch from cache) each pass lazily; returns a getter."""
    import numpy as np

    prep = _prep(img)
    arr = np.array(prep)
    memo = {}
    all_passes = os.environ.get("SNAPFIND_OCR_ALLPASSES") == "1"

    def get(name):
        if name in memo:
            return memo[name]
        if name == "easy":
            r = _cached("easy", arr, lambda: _easy_pass(arr))
        elif name == "easy_half":
            half = np.array(prep.resize((max(prep.width // 2, 64), max(prep.height // 2, 64)), Image.LANCZOS))
            r = _cached("easy_half", half, lambda: _easy_pass(half))
            r = [(t, c, *(v * 2 for v in rest)) for t, c, *rest in r]
        elif name == "easy_sensitive":
            r = _cached("easy_sensitive", arr, lambda: _easy_pass(arr, text_threshold=0.5, low_text=0.3, link_threshold=0.3))
        elif name == "easy_inverted":
            inv = 255 - arr
            r = _cached("easy_inverted", inv, lambda: _easy_pass(inv))
        elif name == "easy_line":
            r = _cached("easy_line", arr, lambda: _easy_line(arr))
        elif name == "rapid":
            r = _cached("rapid5" if _ppv5_present() else "rapid", arr, lambda: _rapid_pass(arr))
        else:
            raise KeyError(name)
        memo[name] = r
        return r

    get.size = prep.size
    if all_passes:  # cache-filling mode for the evaluation tools
        for n in ("easy", "easy_half", "easy_sensitive", "easy_inverted"):
            get(n)
        if rapidocr_available():
            get("rapid")
    return get


def _easyocr_extract(img: Image.Image) -> OCRResult:
    orig_w, orig_h = img.size
    get = _passes_for(img, (orig_w, orig_h))
    words: list[str] = []
    boxes: list[tuple] = []
    kept_conf: list[float] = []
    st = {"low": 0, "min": 1.0}
    engines = ["easyocr"]
    W, H = get.size

    def use(regions, min_conf, latin_only=False, order=False):
        if order:
            regions = _reading_order(regions)
        for text, conf, *geo in regions:
            st["min"] = min(st["min"], conf)
            if conf < min_conf:
                st["low"] += 1
                continue
            if latin_only and _NON_LATIN.search(text):
                continue
            kept_conf.append(conf)
            for tok in text.split():
                w = _clean_word(tok)
                if w:
                    words.append(w)
            if len(geo) >= 4:
                boxes.extend(_region_word_boxes(text, geo[0], geo[1], geo[3], geo[2], W, H))

    use(get("easy"), _EASY_MIN_CONF, order=True)          # pass 1: normal scale
    use(get("easy_half"), _EASY_MIN_CONF)                  # pass 2: half scale
    shaky = len(words) < 3 or st["low"] > 0 or st["min"] < 0.6
    if (_SENSITIVE == "1" and shaky) or (_SENSITIVE == "weak" and len(words) < 3):
        use(get("easy_sensitive"), _EASY_MIN_CONF)         # pass 3: more sensitive detector
    if len(words) < 3:
        use(get("easy_inverted"), _EASY_MIN_CONF)          # pass 4: light-on-dark text
    lineish = max(orig_w, orig_h) < 700 or orig_w >= 3 * orig_h
    if not words and lineish:
        use(get("easy_line"), _EASY_MIN_CONF)              # pass 5: the picture IS one word/line
    sec = second_engine()
    if sec:
        weak = len(words) < 4 or (kept_conf and sum(kept_conf) / len(kept_conf) < 0.6) or st["low"] >= 2
        if config.SECOND_OCR == "always" or weak:
            use(get("rapid"), _RAPID_MIN_CONF, latin_only=True)
            engines.append(sec)
    words = _dedupe_keep_order(words)
    mean = sum(kept_conf) / len(kept_conf) if kept_conf else 0.0
    return OCRResult(" ".join(words), words, mean, len(kept_conf), st["low"], engines, merge_boxes(boxes))


# --------------------------------------------------------------------------
# Tesseract (multi-pass, confidence-filtered) fallback
# --------------------------------------------------------------------------

def _otsu_threshold(gray: Image.Image) -> int:
    hist = gray.histogram()
    total = sum(hist)
    sum_all = sum(i * h for i, h in enumerate(hist))
    sum_b = w_b = 0
    best, thresh = 0.0, 127
    for t in range(256):
        w_b += hist[t]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += t * hist[t]
        m_b = sum_b / w_b
        m_f = (sum_all - sum_b) / w_f
        between = w_b * w_f * (m_b - m_f) ** 2
        if between > best:
            best, thresh = between, t
    return thresh


def _tesseract_extract(img: Image.Image) -> OCRResult:
    import pytesseract
    from pytesseract import Output

    base = _prep(img, max_edge=2000, min_edge=1200)
    gray = ImageOps.autocontrast(base.convert("L"), cutoff=1)
    t = _otsu_threshold(gray)
    variants = [gray, ImageOps.invert(gray), gray.point(lambda p: 255 if p > t else 0)]
    words, confs, low, boxes = [], [], 0, []
    W, H = base.size
    for variant in variants:
        for psm in (11, 6):
            data = pytesseract.image_to_data(variant, config=f"--oem 3 --psm {psm}", output_type=Output.DICT)
            for raw, conf, bl, bt, bw, bh in zip(data["text"], data["conf"], data["left"], data["top"], data["width"], data["height"]):
                try:
                    conf = float(conf)
                except (TypeError, ValueError):
                    continue
                if conf < 0 or not raw.strip():
                    continue
                if conf < _TESS_MIN_CONF:
                    low += 1
                    continue
                w = _clean_word(raw)
                if w:
                    words.append(w)
                    confs.append(conf / 100)
                    boxes.append((w, bl / W, bt / H, (bl + bw) / W, (bt + bh) / H))
    words = _dedupe_keep_order(words)
    return OCRResult(" ".join(words), words, sum(confs) / len(confs) if confs else 0.0, len(confs), low, ["tesseract"], merge_boxes(boxes))


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------

def extract(img: Image.Image) -> OCRResult:
    """OCR one RGB picture."""
    if active_engine() == "easyocr":
        return _easyocr_extract(img)
    return _tesseract_extract(img)


def extract_text(image: Union[str, Path, Image.Image]) -> str:
    """OCR an image file (or a PIL image) and return the extracted words."""
    if not isinstance(image, Image.Image):
        from .loaders import open_image
        image = open_image(image)
    return extract(image).text


def is_supported_image(path: Path) -> bool:  # kept for older callers
    from .loaders import is_supported
    return is_supported(path)
