"""
Indexing: file -> pages -> OCR / PDF text -> entities + label + picture vector -> SQLite.

index_file()   one file (used by the folder watcher)
index_folder() a whole folder; skips files that haven't changed; removes
               index entries for files deleted from THAT folder only
"""

from __future__ import annotations

import os
import sqlite3
import threading
from pathlib import Path
from typing import Callable, Optional

from . import config
from . import db as dbmod
from . import extract, labeler, loaders, ocr, visual


def iter_files(folder: Path):
    for root, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for name in sorted(files):
            p = Path(root) / name
            if not loaders.is_hidden_or_temp(p) and loaders.is_supported(p):
                yield p


def pipeline_tag() -> str:
    tag = ocr.engine_tag()
    if visual.available():
        tag += "+clip"
    return tag


def index_file(conn: sqlite3.Connection, path: Path, folder: Optional[str] = None, force: bool = False) -> str:
    """Index one file. Returns 'indexed', 'skipped' or 'failed: <reason>'."""
    path = Path(path)
    try:
        st = path.stat()
    except FileNotFoundError:
        dbmod.delete_file(conn, str(path))
        return "removed"
    tag = pipeline_tag()
    if not force and not dbmod.needs_indexing(conn, str(path), st.st_mtime, tag):
        return "skipped"
    try:
        pages = loaders.load_pages(path)
    except Exception as e:
        return f"failed: {type(e).__name__}: {e}"
    use_visual = visual.available()
    kind = "pdf" if path.suffix.lower() == ".pdf" else "image"
    kept = set()
    for pg in pages:
        if pg.text_layer:
            text, conf, n_reg, n_low, boxes = pg.text_layer, 1.0, 1, 0, pg.boxes or []
        else:
            r = ocr.extract(pg.image)
            text, conf, n_reg, n_low, boxes = r.text, r.mean_conf, r.n_regions, r.n_low, r.boxes
        ents = extract.extract_entities(text)
        emb = None
        if use_visual:
            try:
                emb = visual.embed_image(pg.image)
            except Exception:
                emb = None
        feats = extract.text_features(text, conf, n_reg, n_low, ents)
        label, lconf, _ = labeler.predict(feats, emb)
        thumb = loaders.thumbnail_for(path, pg.number, st.st_mtime, pg.image)
        name = f"{path.name} (page {pg.number})" if kind == "pdf" and len(pages) > 1 else path.name
        dbmod.upsert_page(conn, filepath=str(path), page=pg.number, filename=name, folder=folder, kind=kind,
                          mtime=st.st_mtime, file_size=st.st_size, text=text, ocr_engine=tag, thumbnail_path=thumb,
                          label=None if label == "other" else label, label_conf=lconf, entities=ents, embedding=emb,
                          embedding_model=visual.MODEL_TAG if emb is not None else "", ocr_conf=conf,
                          ocr_regions=n_reg, ocr_low=n_low, boxes=boxes, commit=False)
        kept.add(pg.number)
    conn.commit()
    dbmod.remove_stale_pages(conn, str(path), kept)
    return "indexed"


def compute_boxes(filepath: str, page: int) -> list:
    """Word positions for a page indexed before SnapFind stored them (same reading as indexing)."""
    path = Path(filepath)
    if page and path.suffix.lower() in loaders.PDF_EXTS:
        for pg in loaders.load_pages(path):
            if pg.number == page:
                return pg.boxes if pg.text_layer else ocr.extract(pg.image).boxes
        return []
    return ocr.extract(loaders.open_image(path)).boxes


def index_folder(folder: str, db_path: str, progress_cb: Optional[Callable[[int, int, str], None]] = None,
                 stop: Optional[threading.Event] = None, force: bool = False) -> dict:
    folder_path = Path(folder).expanduser().resolve()
    if not folder_path.is_dir():
        raise NotADirectoryError(f"Not a folder: {folder}")
    conn = dbmod.connect(db_path)
    dbmod.add_folder(conn, str(folder_path))
    files = list(iter_files(folder_path))
    total = len(files)
    counts = {"indexed": 0, "skipped_unchanged": 0, "failed": 0, "errors": []}
    for i, p in enumerate(files, 1):
        if stop is not None and stop.is_set():
            break
        status = index_file(conn, p, folder=str(folder_path), force=force)
        if status == "indexed":
            counts["indexed"] += 1
        elif status == "skipped":
            counts["skipped_unchanged"] += 1
        elif status.startswith("failed"):
            counts["failed"] += 1
            counts["errors"].append(f"{p.name}: {status}")
        if progress_cb:
            progress_cb(i, total, p.name)
    counts["removed_missing"] = dbmod.remove_missing(conn, {str(p) for p in files}, folder=str(folder_path))
    dbmod.touch_folder(conn, str(folder_path))
    counts["total"] = total
    conn.close()
    return counts
