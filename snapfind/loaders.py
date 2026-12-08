"""
Turn any supported file into "pages" that the rest of SnapFind can index.

  * images  (png, jpg, webp, bmp, tiff, gif, HEIC/HEIF)  -> one page
  * PDFs                                                    -> one page per PDF page
      - pages that already contain real text (exported from Word, etc.) use that text directly
      - scanned pages (pictures of paper) are rendered to an image and OCR'd

Also makes small JPEG thumbnails so the gallery loads fast (and so HEIC and
PDF pages can be shown in a browser at all).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from PIL import Image, ImageOps

from . import config

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".gif", ".heic", ".heif"}
PDF_EXTS = {".pdf"}
SUPPORTED = IMAGE_EXTS | PDF_EXTS

_heif_ok: Optional[bool] = None


def heif_available() -> bool:
    """Register the HEIC/HEIF decoder with Pillow (pillow-heif)."""
    global _heif_ok
    if _heif_ok is None:
        try:
            import pillow_heif
            pillow_heif.register_heif_opener()
            _heif_ok = True
        except Exception:
            _heif_ok = False
    return _heif_ok


def pdf_available() -> bool:
    try:
        import pymupdf  # noqa: F401
        return True
    except Exception:
        try:
            import fitz  # noqa: F401
            return True
        except Exception:
            return False


def is_supported(path: Path) -> bool:
    ext = Path(path).suffix.lower()
    if ext in (".heic", ".heif"):
        return heif_available()
    if ext in PDF_EXTS:
        return pdf_available()
    return ext in IMAGE_EXTS


def is_hidden_or_temp(path: Path) -> bool:
    name = Path(path).name
    return name.startswith(".") or name.startswith("~$") or name.endswith((".tmp", ".part", ".crdownload", ".download"))


@dataclass
class Page:
    number: int                 # 0 for a plain image, 1..N for PDF pages
    image: Image.Image          # RGB picture of the page (for OCR, visual search, thumbnails)
    text_layer: str = ""        # real text embedded in a PDF page ("" for images / scans)
    boxes: Optional[list] = None  # word positions of the text layer, (word, x0, y0, x1, y1) as 0..1 fractions


def open_image(path: str | Path) -> Image.Image:
    if Path(path).suffix.lower() in (".heic", ".heif"):
        heif_available()
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if getattr(im, "n_frames", 1) > 1:
            im.seek(0)
        if im.mode in ("P", "LA", "RGBA", "PA"):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, (255, 255, 255))
            bg.paste(im, mask=im.split()[-1])
            return bg
        return im.convert("RGB")


def _pymupdf():
    try:
        import pymupdf
        return pymupdf
    except Exception:
        import fitz
        return fitz


def load_pages(path: str | Path, dpi: int = 200) -> list[Page]:
    path = Path(path)
    if path.suffix.lower() not in PDF_EXTS:
        return [Page(0, open_image(path))]
    mu = _pymupdf()
    pages = []
    with mu.open(str(path)) as doc:
        for i, pg in enumerate(doc):
            if i >= config.PDF_MAX_PAGES:
                break
            text = pg.get_text("text") or ""
            has_text = len(text.strip()) >= 25
            # A text page only needs a small picture (thumbnail + visual search);
            # a scanned page needs a sharp one for OCR.
            pix = pg.get_pixmap(dpi=96 if has_text else dpi)
            img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            boxes = None
            if has_text:
                W, H = pg.rect.width or 1, pg.rect.height or 1
                boxes = [(w[4], max(0.0, w[0] / W), max(0.0, w[1] / H), min(1.0, w[2] / W), min(1.0, w[3] / H))
                         for w in pg.get_text("words") if w[4].strip()]
            pages.append(Page(i + 1, img, " ".join(text.split()) if has_text else "", boxes))
    return pages


def thumbnail_for(src_path: str | Path, page: int, mtime: float, img: Image.Image, max_edge: int = 640) -> str:
    """Write (once) and return a JPEG thumbnail path for one page."""
    config.ensure_dirs()
    key = hashlib.sha1(f"{src_path}|{page}|{mtime}".encode()).hexdigest()[:20]
    out = config.THUMBS_DIR / f"{key}.jpg"
    if not out.exists():
        t = img.copy()
        t.thumbnail((max_edge, max_edge), Image.LANCZOS)
        t.convert("RGB").save(out, "JPEG", quality=82)
    return str(out)


def page_image(src_path: str | Path, page: int) -> Image.Image:
    """Full-size picture of one indexed page (for the detail view)."""
    if page and Path(src_path).suffix.lower() in PDF_EXTS:
        mu = _pymupdf()
        with mu.open(str(src_path)) as doc:
            pix = doc[page - 1].get_pixmap(dpi=130)
            return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    return open_image(src_path)
