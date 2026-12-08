"""Paths and switches shared by every SnapFind module (all overridable with environment variables)."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

# Where SnapFind keeps downloaded models and thumbnails (not your images).
HOME = Path(os.environ.get("SNAPFIND_HOME", str(Path.home() / ".snapfind")))
MODELS_DIR = HOME / "models"
THUMBS_DIR = HOME / "thumbs"

# The search index. Delete this file to start over.
DB_PATH = os.environ.get("SNAPFIND_DB", str(PROJECT_DIR / "snapfind_index.db"))

# Visual search (CLIP). The weights are a public GitHub release of the
# open_clip project: ViT-B/32 trained on LAION-400M (about 600 MB, downloaded once).
CLIP_ARCH = "ViT-B-32-quickgelu"
CLIP_FILE = "vit_b_32-quickgelu-laion400m_e32-46683a32.pt"
CLIP_URL = ("https://github.com/mlfoundations/open_clip/releases/download/"
            "v0.2-weights/vit_b_32-quickgelu-laion400m_e32-46683a32.pt")
VISUAL_ENABLED = os.environ.get("SNAPFIND_VISUAL", "1") != "0"

# Second OCR engine for handwriting / stylised text (PaddleOCR models via RapidOCR).
#   always : run it on every image and pool the words (default; it is fast)
#   weak   : only when EasyOCR's result looks weak
#   off    : never
SECOND_OCR = os.environ.get("SNAPFIND_SECOND_OCR", "always").lower()

# PDFs: pages beyond this are skipped (a guard against 500-page manuals).
PDF_MAX_PAGES = int(os.environ.get("SNAPFIND_PDF_MAX_PAGES", "40"))


def ensure_dirs() -> None:
    for d in (HOME, MODELS_DIR, THUMBS_DIR):
        d.mkdir(parents=True, exist_ok=True)
