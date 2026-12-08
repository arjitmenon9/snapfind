"""
End-to-end smoke test: OCR extraction -> FTS5 indexing -> search, run from
the command line (no browser needed). Proves the pipeline actually works,
including the prefix-matching behavior called out in the deck
("bill" -> also matches "billing"/"bills") and re-indexing skipping
unchanged files.
"""

import sys
import time
from pathlib import Path

from snapfind import db as dbmod
from snapfind import indexer, ocr

ROOT = Path(__file__).parent
SAMPLES = ROOT / "sample_images"
DB_PATH = str(ROOT / "test_index.db")


def line(msg=""):
    print(msg)


def main():
    if Path(DB_PATH).exists():
        Path(DB_PATH).unlink()

    line("=" * 70)
    line("1) Raw OCR extraction on each sample image")
    line("=" * 70)
    for img in sorted(SAMPLES.glob("*.png")):
        text = ocr.extract_text(str(img))
        preview = " ".join(text.split())[:90]
        line(f"  {img.name:22s} -> {len(text):4d} chars | {preview!r}")

    line()
    line("=" * 70)
    line("2) Indexing the whole folder (first pass)")
    line("=" * 70)
    t0 = time.time()
    result = indexer.index_folder(str(SAMPLES), DB_PATH)
    line(f"  {result}  ({time.time()-t0:.2f}s)")
    assert result["indexed"] == len(list(SAMPLES.glob("*.png"))), "expected every sample image indexed"

    line()
    line("=" * 70)
    line("3) Re-indexing the same folder (should skip everything, unchanged)")
    line("=" * 70)
    t0 = time.time()
    result2 = indexer.index_folder(str(SAMPLES), DB_PATH)
    line(f"  {result2}  ({time.time()-t0:.2f}s)")
    assert result2["indexed"] == 0, "unchanged files should be skipped on re-index"
    assert result2["skipped_unchanged"] == result["indexed"]

    line()
    line("=" * 70)
    line("4) Search queries")
    line("=" * 70)
    conn = dbmod.connect(DB_PATH)

    checks = [
        ("wifi", "wifi_password.png"),
        ("password", "wifi_password.png"),
        ("bill", "electric_bill.png"),          # prefix match: bill -> billing/bill
        ("photosynthesis", "bio_class_notes.png"),
        ("resume", "arjit_resume.png"),
        ("target", "target_receipt.png"),
        ("dentist", "faint_note.png"),           # exercises low-contrast preprocessing
    ]

    all_ok = True
    for query, expected_file in checks:
        results, _ = dbmod.search(conn, query)
        found = [r.filename for r in results]
        ok = expected_file in found
        all_ok &= ok
        status = "PASS" if ok else "FAIL"
        line(f"  [{status}] query={query!r:16s} expected={expected_file:22s} got={found}")
        if results:
            line(f"           snippet: {results[0].snippet!r}")

    line()
    stats = dbmod.stats(conn)
    line(f"Index stats: {stats}")
    conn.close()

    line()
    if all_ok:
        line("ALL CHECKS PASSED ✅")
        return 0
    else:
        line("SOME CHECKS FAILED ❌")
        return 1


if __name__ == "__main__":
    sys.exit(main())
