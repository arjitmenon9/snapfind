"""
Visual search with CLIP (open_clip ViT-B/32, LAION-400M weights).

CLIP maps pictures and sentences into the same 512-number space, so
"a whiteboard with diagrams" lands near photos of whiteboards even when no
word in the picture says so. We store one vector per indexed page in SQLite
and compare a query against all of them with a single matrix product
(brute force is a few milliseconds for tens of thousands of images, so a
separate vector database such as sqlite-vec would only pay off far beyond
the size of a personal gallery).
"""

from __future__ import annotations

import os
import threading
import urllib.request
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from . import config

_lock = threading.Lock()
_model = None
_preprocess = None
_tokenizer = None
_error = ""
_text_cache: dict[str, np.ndarray] = {}

MODEL_TAG = "clip-vitb32-laion400m"
DIM = 512

# Averaging a few phrasings makes text embeddings more robust.
_TEMPLATES = ["{}", "a photo of {}", "an image showing {}"]


def weights_path() -> Path:
    return config.MODELS_DIR / config.CLIP_FILE


def weights_present() -> bool:
    p = weights_path()
    return p.exists() and p.stat().st_size > 500_000_000


def library_available() -> bool:
    try:
        import open_clip  # noqa: F401
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def available() -> bool:
    return config.VISUAL_ENABLED and library_available() and weights_present()


def status() -> str:
    if not config.VISUAL_ENABLED:
        return "off (SNAPFIND_VISUAL=0)"
    if not library_available():
        return "off (open_clip_torch not installed)"
    if not weights_present():
        return "off (model not downloaded yet: about 600 MB)"
    if _error:
        return f"error: {_error}"
    return "on"


def download_weights(progress: Optional[Callable[[int, int], None]] = None) -> Path:
    """Download the CLIP weights once (about 600 MB) from GitHub releases."""
    config.ensure_dirs()
    dst = weights_path()
    if weights_present():
        return dst
    tmp = dst.with_suffix(".part")
    with urllib.request.urlopen(config.CLIP_URL) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if progress:
                progress(done, total)
    tmp.replace(dst)
    return dst


def load():
    """Load CLIP once per process (about 4 s)."""
    global _model, _preprocess, _tokenizer, _error
    with _lock:
        if _model is None:
            import open_clip
            import torch
            torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
            try:
                m, _, pre = open_clip.create_model_and_transforms(config.CLIP_ARCH, pretrained=str(weights_path()))
            except Exception as e:
                _error = f"{type(e).__name__}: {e}"
                raise
            m.eval()
            _model, _preprocess, _tokenizer = m, pre, open_clip.get_tokenizer(config.CLIP_ARCH)
    return _model, _preprocess, _tokenizer


_EMB_CACHE = os.environ.get("SNAPFIND_EMB_CACHE", "")


def embed_images(images) -> np.ndarray:
    if _EMB_CACHE:  # evaluation tools only: reuse vectors across runs
        import hashlib
        vecs = []
        for im in images:
            key = hashlib.sha1(im.convert("RGB").tobytes() + str(im.size).encode()).hexdigest()
            p = Path(_EMB_CACHE) / f"{key}.npy"
            if p.exists():
                vecs.append(np.load(p))
            else:
                v = _embed_images([im])[0]
                p.parent.mkdir(parents=True, exist_ok=True)
                np.save(p, v)
                vecs.append(v)
        return np.stack(vecs) if vecs else np.zeros((0, DIM), np.float32)
    return _embed_images(images)


def _embed_images(images) -> np.ndarray:
    import torch
    model, pre, _ = load()
    out = []
    with torch.no_grad():
        for i in range(0, len(images), 16):
            batch = torch.stack([pre(im.convert("RGB")) for im in images[i:i + 16]])
            f = model.encode_image(batch).float()
            f = f / f.norm(dim=-1, keepdim=True)
            out.append(f.numpy())
    return np.concatenate(out).astype(np.float32) if out else np.zeros((0, DIM), np.float32)


def embed_image(image) -> np.ndarray:
    return embed_images([image])[0]


def embed_text(query: str) -> np.ndarray:
    import torch
    q = query.strip()
    if q in _text_cache:
        return _text_cache[q]
    model, _, tok = load()
    with torch.no_grad():
        f = model.encode_text(tok([t.format(q) for t in _TEMPLATES])).float()
        f = f / f.norm(dim=-1, keepdim=True)
        v = f.mean(dim=0)
        v = (v / v.norm()).numpy().astype(np.float32)
    if len(_text_cache) > 256:
        _text_cache.clear()
    _text_cache[q] = v
    return v


def to_blob(vec: np.ndarray) -> bytes:
    return np.asarray(vec, dtype=np.float16).tobytes()


def from_blob(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float16).astype(np.float32)


# Some pictures (plain dark screenshots, near-empty pages) sit close to almost
# every text in CLIP space and would show up as a "picture match" for anything.
# Subtracting each picture's similarity to a few content-free prompts removes
# that query-independent bias (a standard "hubness" correction).
_GENERIC = ["a photo", "an image", "a picture", "something", "an object", "a thing", "a scene", "a close-up", "a view", "an item"]


def generic_bias(mat: np.ndarray) -> np.ndarray:
    G = np.stack([embed_text(g) for g in _GENERIC])
    return (mat @ G.T).mean(axis=1).astype(np.float32)
