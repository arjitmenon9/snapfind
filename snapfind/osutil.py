"""Open a file's location in Finder / Explorer / the Linux file manager."""

from __future__ import annotations

import os
import platform
import subprocess
from pathlib import Path


def reveal(path: str) -> str:
    """Show the file selected in the system file manager. Returns '' or an error message."""
    p = Path(path)
    if not p.exists():
        return f"File not found: {path}"
    system = platform.system()
    try:
        if system == "Darwin":
            subprocess.Popen(["open", "-R", str(p)])
        elif system == "Windows":
            subprocess.Popen(["explorer", "/select,", str(p)])
        else:
            subprocess.Popen(["xdg-open", str(p.parent)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return ""
    except Exception as e:  # no file manager available (e.g. a headless server)
        return f"Could not open the file manager: {e}"


def open_file(path: str) -> str:
    system = platform.system()
    try:
        if system == "Darwin":
            subprocess.Popen(["open", path])
        elif system == "Windows":
            os.startfile(path)  # type: ignore[attr-defined]
        else:
            subprocess.Popen(["xdg-open", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return ""
    except Exception as e:
        return f"Could not open the file: {e}"
