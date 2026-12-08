#!/usr/bin/env bash
# SnapFind launcher: one command that sets everything up and starts the app.
#
#     bash run.sh
#
# It always uses its OWN virtual environment (./venv), so it can't be thrown off
# by Anaconda / system Python, and it can be run from any Terminal tab.
# First run: creates the venv, installs packages, downloads the EasyOCR models
# and the picture-search model (with visible progress bars). Later runs: start in seconds.
# Skip picture search with:  SNAPFIND_VISUAL=0 bash run.sh
set -euo pipefail
cd "$(dirname "$0")"

say() { printf "\n\033[1;36m[SnapFind]\033[0m %s\n" "$*"; }
die() { printf "\n\033[1;31m[SnapFind] %s\033[0m\n" "$*" >&2; exit 1; }

# --- 1. pick a Python that PyTorch supports (3.10 - 3.12 are the safe ones) ---
pick_python() {
  for cand in "${SNAPFIND_PYTHON:-}" /opt/homebrew/bin/python3.12 /opt/homebrew/bin/python3.11 \
              /usr/local/bin/python3.12 /usr/local/bin/python3.11 \
              python3.12 python3.11 python3.10 python3; do
    [ -n "$cand" ] || continue
    command -v "$cand" >/dev/null 2>&1 || continue
    echo "$cand"; return 0
  done
  return 1
}

if [ ! -x venv/bin/python ]; then
  PY="$(pick_python)" || die "No Python 3 found. Install one with:  brew install python@3.12"
  say "Creating virtual environment with $($PY --version) ($PY)"
  "$PY" -m venv venv
fi

VPY="$PWD/venv/bin/python"
say "Using $($VPY --version) from $VPY"

# --- 2. install packages if anything is missing -------------------------------
if ! "$VPY" -c "import streamlit, PIL, easyocr, rapidocr_onnxruntime, open_clip, watchdog, pymupdf, pillow_heif" >/dev/null 2>&1; then
  say "Installing packages (first run only; PyTorch is large, this can take several minutes)..."
  "$VPY" -m pip install --upgrade pip >/dev/null
  "$VPY" -m pip install -r requirements.txt
fi

if ! "$VPY" -c "import easyocr" 2>/tmp/snapfind_easyocr_err.txt; then
  cat /tmp/snapfind_easyocr_err.txt >&2
  die "EasyOCR still won't import (error above). If your Python is 3.13+, run:
      rm -rf venv && SNAPFIND_PYTHON=/opt/homebrew/bin/python3.12 bash run.sh"
fi

# --- 3. download the OCR models once, with a progress bar ---------------------
if [ ! -s "$HOME/.EasyOCR/model/english_g2.pth" ] || [ ! -s "$HOME/.EasyOCR/model/craft_mlt_25k.pth" ]; then
  say "Downloading EasyOCR models (about 100 MB, first run only)..."
  "$VPY" -c "import easyocr; easyocr.Reader(['en'], gpu=False, verbose=True)"
fi

# --- 4. picture-search model (CLIP, ~600 MB, once) ----------------------------
CLIP_DIR="${SNAPFIND_HOME:-$HOME/.snapfind}/models"
CLIP_FILE="$CLIP_DIR/vit_b_32-quickgelu-laion400m_e32-46683a32.pt"
CLIP_URL="https://github.com/mlfoundations/open_clip/releases/download/v0.2-weights/vit_b_32-quickgelu-laion400m_e32-46683a32.pt"
if [ "${SNAPFIND_VISUAL:-1}" != "0" ]; then
  size=$( [ -f "$CLIP_FILE" ] && wc -c < "$CLIP_FILE" | tr -d ' ' || echo 0 )
  if [ "$size" -lt 500000000 ]; then
    say "Downloading the picture-search model (about 600 MB, first run only)..."
    mkdir -p "$CLIP_DIR"
    if curl -L --fail --progress-bar -o "$CLIP_FILE.part" "$CLIP_URL"; then
      mv "$CLIP_FILE.part" "$CLIP_FILE"
    else
      say "Couldn't download it now; SnapFind will work without picture search (you can download it later from the app)."
    fi
  fi
fi

# --- 5. start the app ---------------------------------------------------------
say "Starting SnapFind -> http://localhost:8501   (Ctrl+C to stop)"
export SNAPFIND_OCR="${SNAPFIND_OCR:-auto}"
exec "$VPY" -m streamlit run app.py "$@"
