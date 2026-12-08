"""
Feature tests for SnapFind v4 (no test-set download needed).

    python test_features.py            # fast: Tesseract OCR, no picture search
    python test_features.py --full     # with EasyOCR (+ RapidOCR) and CLIP if installed

Covers: several folders, removing a folder, deleted files, PDF (text + scanned),
HEIC, the background worker, the folder watcher (new / deleted / renamed
files), plain-English filters, entity extraction, CSV export, search history.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import time
from datetime import date
from pathlib import Path

FULL = "--full" in sys.argv
if not FULL:
    os.environ.setdefault("SNAPFIND_OCR", "tesseract")
    os.environ.setdefault("SNAPFIND_SECOND_OCR", "off")
    os.environ.setdefault("SNAPFIND_VISUAL", "0")
TMP = Path(tempfile.mkdtemp(prefix="snapfind_test_"))
os.environ["SNAPFIND_HOME"] = str(TMP / "home")

from PIL import Image, ImageDraw, ImageFont  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from snapfind import db as dbmod, extract, indexer, loaders, query  # noqa: E402
from snapfind.worker import IndexWorker  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    print(("  [PASS] " if cond else "  [FAIL] ") + name + (f"  ({detail})" if detail and not cond else ""))
    if not cond:
        FAILS.append(name)


def font(size):
    for p in ("/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "C:/Windows/Fonts/arial.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def text_image(lines, size=(1200, 700)):
    img = Image.new("RGB", size, "white")
    d = ImageDraw.Draw(img)
    y = 60
    for ln in lines:
        d.text((60, y), ln, font=font(54), fill="black")
        y += 90
    return img


def files_in(results):
    return {Path(r.filepath).name for r in results}


def main():
    print("Temp folder:", TMP)
    dbp = str(TMP / "index.db")

    print("\n1. Plain-English filters")
    p = query.parse("receipts over $50 this month", today=date(2026, 11, 20))
    check("label + amount + date", p.label == "receipt" and p.amount_min > 50 and p.date_from == date(2026, 11, 1) and p.text == "")
    p = query.parse("chats with a phone number")
    check("has phone", p.label == "chat" and p.has == ["phone"])
    p = query.parse("my son")
    check("short words untouched", p.text == "my son" and p.label is None)
    p = query.parse("invoices between $100 and $500 in 2025")
    check("between + year", p.amount_min == 100 and p.amount_max == 500 and p.date_from == date(2025, 1, 1))

    print("\n2. Entities")
    e = extract.extract_entities("Tel (617) 555-0134 Date: 2026-10-14 Subtotal 11.70 Tax 0.58 TOTAL $12.28 email me: a.b@uni.edu")
    check("phone", e.phones == ["6175550134"], e.phones)
    check("date", e.dates == ["2026-10-14"], e.dates)
    check("total", e.total == 12.28, e.total)
    check("email", e.emails == ["a.b@uni.edu"], e.emails)
    e = extract.extract_entities("Date 03/04/2026")
    check("ambiguous date keeps both readings", set(e.all_dates()) == {"2026-03-04", "2026-04-03"}, e.all_dates())

    print("\n3. Several folders, removing one, deleted files")
    A, B = TMP / "A", TMP / "B"
    A.mkdir(); B.mkdir()
    text_image(["GREEN LEAF CAFE", "Latte 4.50", "TOTAL $58.20", "Date 2026-11-03"]).save(A / "receipt.png")
    text_image(["Packing list", "passport charger", "sunscreen"]).save(A / "packing.jpg")
    text_image(["Quarterly sales report", "revenue grew eleven percent"]).save(B / "report.png")
    text_image(["Volunteer handbook", "coordinator assigns shifts"]).save(B / "handbook.png")
    for f in (A, B):
        r = indexer.index_folder(str(f), dbp)
        check(f"index folder {f.name}", r["indexed"] == 2 and r["failed"] == 0, r)
    conn = dbmod.connect(dbp)
    check("two folders registered", len(dbmod.list_folders(conn)) == 2)
    res, _ = dbmod.search(conn, "passport")
    check("search finds folder A image", "packing.jpg" in files_in(res), files_in(res))
    res, _ = dbmod.search(conn, "revenue")
    check("search finds folder B image", "report.png" in files_in(res), files_in(res))
    res, _ = dbmod.search(conn, "receipts over $50 this month", today=date(2026, 11, 20))
    check("'receipts over $50 this month'", files_in(res) == {"receipt.png"}, files_in(res))
    res, _ = dbmod.search(conn, "receipts under $20", today=date(2026, 11, 20))
    check("'receipts under $20' excludes it", "receipt.png" not in files_in(res), files_in(res))
    (B / "handbook.png").unlink()
    r = indexer.index_folder(str(B), dbp)
    check("deleted file removed on re-index", r["removed_missing"] == 1, r)
    res, _ = dbmod.search(conn, "passport")
    check("other folder untouched by that", "packing.jpg" in files_in(res))
    dbmod.remove_folder(conn, str(A.resolve()))
    res, _ = dbmod.search(conn, "passport")
    check("removing folder A drops its images", "packing.jpg" not in files_in(res))
    res, _ = dbmod.search(conn, "revenue")
    check("folder B still searchable", "report.png" in files_in(res))

    print("\n4. PDF and HEIC")
    C = TMP / "C"
    C.mkdir()
    if loaders.pdf_available():
        try:
            import pymupdf as mu
        except Exception:
            import fitz as mu
        doc = mu.open()
        pg = doc.new_page(); pg.insert_text((72, 100), "Lab safety guidelines: always wear goggles", fontsize=14)
        pg = doc.new_page(); pg.insert_text((72, 100), "Appendix: museum visitor guide and guided tours", fontsize=14)
        doc.save(str(C / "two_pages.pdf"))
        scan = mu.open()
        sp = scan.new_page()
        import io
        bio = io.BytesIO(); text_image(["Scanned warranty claim", "refrigerator repair"]).save(bio, "PNG")
        sp.insert_image(sp.rect, stream=bio.getvalue())
        scan.save(str(C / "scanned.pdf"))
    else:
        print("  (PyMuPDF not installed: PDF tests skipped)")
    if loaders.heif_available():
        text_image(["Birthday cake order", "pick up Saturday"]).save(C / "photo.heic", format="HEIF")
    else:
        print("  (pillow-heif not installed: HEIC test skipped)")
    r = indexer.index_folder(str(C), dbp)
    check("index PDF/HEIC folder", r["failed"] == 0, r)
    if loaders.pdf_available():
        res, _ = dbmod.search(conn, "museum visitor")
        hit = [x for x in res if x.filename.startswith("two_pages.pdf")]
        check("text PDF: match on page 2", bool(hit) and hit[0].page == 2, [(x.filename, x.page) for x in res])
        res, _ = dbmod.search(conn, "refrigerator")
        check("scanned PDF is OCR'd", "scanned.pdf" in files_in(res), files_in(res))
    if loaders.heif_available():
        res, _ = dbmod.search(conn, "birthday cake")
        check("HEIC image searchable", "photo.heic" in files_in(res), files_in(res))

    print("\n5. Background worker + folder watcher")
    W = TMP / "W"
    W.mkdir()
    worker = IndexWorker(dbp)
    worker.submit_folder(str(W))
    ok = worker.watcher.watch(str(W))
    check("watcher started", ok, worker.watcher.error())
    worker.wait_idle(120)
    text_image(["Wifi password", "bluejay2026"]).save(TMP / "tmp_new.png")
    shutil.move(str(TMP / "tmp_new.png"), str(W / "wifi.png"))
    t0 = time.time()
    found = False
    while time.time() - t0 < 120:
        res, _ = dbmod.search(conn, "bluejay2026")
        if "wifi.png" in files_in(res):
            found = True
            break
        time.sleep(0.5)
    check(f"new file searchable without re-indexing ({time.time() - t0:.1f}s)", found)
    os.rename(W / "wifi.png", W / "network.png")
    t0 = time.time()
    renamed = False
    while time.time() - t0 < 120:
        res, _ = dbmod.search(conn, "bluejay2026")
        if files_in(res) == {"network.png"}:
            renamed = True
            break
        time.sleep(0.5)
    check("renamed file follows its new name", renamed, files_in(res))
    (W / "network.png").unlink()
    t0 = time.time()
    gone = False
    while time.time() - t0 < 60:
        res, _ = dbmod.search(conn, "bluejay2026")
        if not res:
            gone = True
            break
        time.sleep(0.5)
    check("deleted file disappears from results", gone)
    s = worker.status()
    check("worker reports status", "busy" in s and s["finished_jobs"] >= 2, s)
    worker.shutdown()

    print("\n6. History and CSV export")
    dbmod.add_history(conn, "revenue", 1)
    dbmod.add_history(conn, "passport", 0)
    check("history", [h["query"] for h in dbmod.recent_history(conn)][:2] == ["passport", "revenue"])
    res, _ = dbmod.search(conn, "revenue")
    csv_text = dbmod.results_to_csv(conn, res)
    check("CSV export has a row per result", csv_text.count("\n") == len(res) + 1 and "report.png" in csv_text)

    print("\n7. Highlighting the searched words inside the image")
    from snapfind import highlight
    res, _ = dbmod.search(conn, "revenue")
    rep = [x for x in res if x.filename == "report.png"][0]
    boxes = dbmod.get_boxes(conn, rep.doc_id)
    hits = highlight.matching_boxes(boxes, "revenue")
    check("word positions stored at index time", bool(boxes), boxes)
    check("searched word located in the image", len(hits) == 1 and hits[0][0].lower().startswith("revenue"), hits)
    if hits:
        _w, x0, y0, x1, y1 = hits[0]
        check("box is on the second text line", 0 <= x0 < x1 <= 1 and 0.1 < y0 < y1 < 0.5, hits[0])
    check("similar spelling / ending still highlighted",
          highlight.word_matches("Receipts", ["receipt"]) and highlight.word_matches("Iuna", ["luna"])
          and highlight.word_matches("COFFEEFIRST", ["coffee"]) and highlight.word_matches("password:", ["password"]))
    check("short words only match whole words", not highlight.word_matches("sonata", ["son"]) and highlight.word_matches("son", ["son"]))
    drawn = highlight.draw(loaders.open_image(B / "report.png"), hits)
    check("highlight drawn", drawn.size == loaders.open_image(B / "report.png").size)
    if loaders.pdf_available():
        res, _ = dbmod.search(conn, "museum visitor")
        hit = [x for x in res if x.filename.startswith("two_pages.pdf")]
        pb = highlight.matching_boxes(dbmod.get_boxes(conn, hit[0].doc_id), "museum visitor") if hit else []
        check("text PDF words located", {b[0].lower() for b in pb} >= {"museum", "visitor"}, pb)
    conn.execute("DELETE FROM word_boxes WHERE doc_id=?", (rep.doc_id,))
    conn.commit()
    check("older index without positions is detected", rep.doc_id in dbmod.ids_without_boxes(conn))
    from snapfind.indexer import compute_boxes
    dbmod.set_boxes(conn, rep.doc_id, compute_boxes(rep.filepath, rep.page))
    check("positions computed on demand", bool(highlight.matching_boxes(dbmod.get_boxes(conn, rep.doc_id), "revenue")))

    print()
    if FAILS:
        print(f"{len(FAILS)} FAILED: {FAILS}")
        return 1
    print("ALL FEATURE TESTS PASSED")
    shutil.rmtree(TMP, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
