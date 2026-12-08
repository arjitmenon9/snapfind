# SnapFind

**Instant text and picture search inside your screenshots, photos and PDFs, running privately on your own laptop.**

Team **Gravity.Js**: Arjit Menon, Shreyansh Avasthi · Sector: AI and productivity

- **Live demo (runs in your browser):** deployed from the `demo/` folder on Vercel
- **Presentation:** see the submission link

Type `wifi password`, `receipts over $50 this month` or `a whiteboard with diagrams` and SnapFind finds the
image, with the matched words highlighted inside it. Nothing is uploaded anywhere.

## The problem

People save information as screenshots: passwords, bills, tickets, lecture slides, chats, code. File search only
looks at file names, so after a few months that information is effectively lost. Cloud photo apps need an upload of
private images, and OCR tools convert one file at a time.

## What SnapFind does

1. **Reads** every image and PDF page with two OCR engines (EasyOCR + PaddleOCR PP-OCRv5) and remembers where every word is.
2. **Understands** each image: auto-label (receipt, chat, code, notes, document), amounts, totals, dates, emails, phones, and a CLIP picture vector.
3. **Finds** it by keyword (typo-tolerant), by what the picture shows, or by plain-English filters, and highlights the words in the image.

## Live demo vs. the full app

The `demo/` folder is a static web version of SnapFind's search (deployed on Vercel). It searches 73 sample pages that
were read with PP-OCRv5 ahead of time; search, typo matching, filters and highlighting run in the browser.
The full desktop app below adds the second OCR engine, CLIP picture search, folder watching, PDF/HEIC indexing of your
own files, CSV export and a command line. It needs Python and about 700 MB of models, so it runs locally.

## Run it (Mac / Linux)

```bash
cd snapfind
bash run.sh
```

The first run creates its own Python environment, installs everything, downloads the OCR models (~100 MB) and
the picture-search model (~600 MB), then opens http://localhost:8501. Later runs start in seconds.
Keep the Terminal tab open while you use it; `Ctrl+C` stops it.

- No picture search (smaller download): `SNAPFIND_VISUAL=0 bash run.sh`
- Start over (clear the index): stop the app and delete `snapfind_index.db` (plus the `-wal`/`-shm` files next to it).
- If your Python is 3.13+ and installs fail: `rm -rf venv && SNAPFIND_PYTHON=/opt/homebrew/bin/python3.12 bash run.sh`

## What's new in v4

| Feature | How to use it |
|---|---|
| Several folders | Sidebar → **Add a folder**. Each folder has its own Watch toggle, 🔄 re-index and ✕ remove. Removing a folder only removes it from SnapFind; your files are never touched. |
| Folder watching | With **Watch** on, new, changed, renamed or deleted files are picked up automatically (a new screenshot is searchable a few seconds after it lands). |
| Background indexing | Indexing runs on its own thread with a live progress bar; you can keep searching, and **Stop indexing** cancels. |
| PDF support | Text PDFs are read directly (exact text, very fast); scanned PDFs are OCR'd page by page. Results show the page. |
| HEIC / HEIF | iPhone photos are opened, thumbnailed and searched like any other image. |
| Detail view | 🔍 on a result opens it large next to its full extracted text (with a copy button), its type, amounts, dates, emails and phone numbers. |
| Highlighted matches | The words you searched for are marked with a yellow highlighter **inside the picture**, on the result thumbnail and in the 🔍 detail view (toggle it off there). Works with similar spellings, word endings and PDFs too. Images indexed by an older version get their word positions filled in automatically in the background (sidebar shows how many are left). |
| Copy text | 📋 on a result shows the extracted text with a copy button. |
| Show in folder | 📂 reveals the file in Finder / Explorer. **Open file** is in the detail view. |
| Filters | Sidebar: folder, type, amount range, date written on the image, date added, "contains email / phone / amount / date". |
| Plain-English filters | Type them in the search box: `receipts over $50 this month`, `receipts under 20 in October`, `invoices between $100 and $500 in 2025`, `chats with a phone number`, `documents with email`, `notes from last week`, `type:code fetchUsers`. The line under the box shows how the query was understood. |
| Dates, amounts, emails, phones | Pulled out of every image's text (receipt totals too) and used by the filters above. |
| Auto-labels | Every image is labelled **Receipt, Chat, Code, Notes, Document** (or nothing) by a small classifier trained on our labelled test set (see below). |
| Picture search | Finds images by what they show, even with no matching words: `a cat`, `a rocket launch`, `a whiteboard with diagrams`, `handwritten notes`. Uses CLIP (ViT-B/32). |
| Text + picture ranking | Text matches and picture matches are ranked together (reciprocal rank fusion). Choose **Text + picture**, **Text only** or **Picture only** in the sidebar. |
| Handwriting / script fonts | A second OCR engine (PaddleOCR's PP-OCR models via RapidOCR) reads every image too and its words are pooled with EasyOCR's. |
| Search history | Sidebar → **Recent searches** (click to run again, or clear). |
| CSV export | **Export CSV** above the results exports *every* match (not just the ones on screen; results load 60 at a time with **Show more**). With an empty search box, **Export all as CSV** exports every indexed image. Columns: file, page, folder, type, amount, date, emails, phones, snippet and full text. |
| Command line | `venv/bin/python -m snapfind index FOLDER`, `... watch FOLDER`, `... search "receipts over $50"`, `... stats` |

## How it works

```
file ──► pages ──► text ──────────────► entities (dates, amounts, total, emails, phones)
 png/jpg/heic       PDF text layer, or       │
 pdf (per page)     EasyOCR (2 scales)       ├─► label classifier (text features + CLIP picture vector)
                    + RapidOCR (PP-OCR)      │
                    pooled, confidence-      └─► SQLite: FTS5 text index (stemmed + raw), entities,
                    filtered                     CLIP vectors, folders, history
query ──► plain-English filter parser ──► text search (exact → similar spelling → glued words)
                                      └─► picture search (CLIP)  ──► fused ranking ──► results
```

- **OCR.** EasyOCR reads each image at normal and half scale; RapidOCR (PP-OCR) reads it once more; words are
  pooled and low-confidence tokens dropped. An extra sensitive EasyOCR pass and an inverted pass run only when
  almost nothing was read; a picture that is itself one word (a cropped sign) is read as a single line.
- **Text search.** Every query word must appear in the image, either as the same word up to its ending
  ("receipts" = "receipt") or as the start of a word ("bill" → "billing", 4+ letters). Short words like "son" or
  "my" only match whole words. Then *similar spelling* (OCR misreads: one edit for 5–8 letters, two for 9+, and
  look-alike characters such as I/l/1 and O/0 for any 4+ letter word), then *inside a word* for words OCR glued
  together ("COFFEEFIRST"). Approximate matches are labelled as such.
- **Picture search.** One 512-number CLIP vector per page, stored in SQLite; a query is compared with all of them
  in one matrix product (milliseconds for tens of thousands of images, so no separate vector database is
  needed). A picture only counts as a match above a similarity threshold calibrated on the tuning half of the
  test set.
- **Labels.** Multinomial logistic regression over 19 text features (keyword rates, amounts, dates, code-like
  tokens, OCR confidence...) plus the CLIP vector. Trained with `tools/train_labeler.py`; without the picture
  model a text-only version of the same classifier is used.

## Accuracy

Measured on a 488-image test set (217 real images: 88 store receipts from the ICDAR-2019 SROIE dataset,
20 real handwriting samples, 80 ImageNet photos, 29 scans/signs; plus 271 generated chats, code, notes,
whiteboards, receipts, letters, flyers, business cards, memes, PDFs and HEIC photos). Everything was tuned on
one half (290 images) and scored **once** on the other half (198 images) that tuning never touched. These
are the held-out numbers:

| What | Result on held-out images |
|---|---|
| A keyword finds its image (text search) | **94.1%** (523 of 556) — **98.1%** excluding real handwriting |
| ...same, text + picture search | 95.0% |
| Real handwriting (IAM / CVL / Bentham samples) | **36%** (13 of 36): still the weak spot |
| Real store receipts (SROIE) | 97.3% (73 of 75) |
| Exact text matches that are correct | 96.7% |
| Auto-label accuracy | **98.0%** (receipt, chat, code, notes, document, other) |
| Amounts found | precision 94.8%, recall 96.8% |
| Receipt **total** picked correctly | 62.3% (33 of 53; real receipts with many numbers are hard) |
| Dates found | precision 84.7%, recall 88.4% (dd/mm vs mm/dd: both readings are kept) |
| Emails / phone numbers | recall 100% / 100% (email precision 78.9%) |
| "receipts over $50" / "under $20" | precision 91.7% / 100%, recall 95.7% / 80% |
| "receipts this month / last month / in 2025" | 100% / 100% / 100% |
| "documents with email", "chats with a phone number" | 100% |
| Picture search ("a cat", "a whiteboard with diagrams", ...) | mean precision 74%, P@5 77%, recall 58% |
| Objects that are in no image ("mattress", "a giraffe") | 9 of 20 still returned a weak picture match |

What this means in practice: typed, printed and screenshot text is found almost every time; phone
screenshots, PDFs and HEIC photos all work. Real cursive handwriting is still read poorly by every free model
available here (TrOCR, the strongest option, could not be downloaded in the build environment).
Picture search is good at "show me the cat / the whiteboard / the code screenshots", but for things that are
not in your gallery it may show a loosely related picture (marked **picture match**), so check those.
No OCR system is 100% accurate; the full list of misses is in the test set's `results_test.json`.

## Tests

```bash
venv/bin/python test_features.py      # every v4 feature (fast mode, ~1 min); add --full for EasyOCR + CLIP
venv/bin/python test_pipeline.py      # original end-to-end check on sample_images/
```

The 488-image test set (separate zip) has its own `evaluate_v4.py`.

## Project layout

```
app.py                  Streamlit interface
run.sh                  one-command launcher
snapfind/
  config.py             paths and switches (all overridable with SNAPFIND_* environment variables)
  loaders.py            images, HEIC, PDFs -> pages; thumbnails
  ocr.py                EasyOCR + RapidOCR (+ Tesseract fallback), multi-pass, confidence filtering
  extract.py            dates, amounts, totals, emails, phones; text features
  labeler.py            auto-labels (trained classifier, keyword fallback)
  visual.py             CLIP picture search
  query.py              plain-English filter parser
  db.py                 SQLite schema, text/picture search, filters, fusion, history, CSV
  indexer.py            folder/file indexing (skips unchanged files)
  worker.py             background indexing thread + folder watcher
  osutil.py             "show in folder" / open file
  highlight.py          finds the searched words' positions and paints the highlight
  cli.py                command line
  models/labeler.json   trained label classifier
tools/train_labeler.py  retrain the label classifier
test_features.py, test_pipeline.py, test_real_images.py
```

## Settings (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `SNAPFIND_DB` | `snapfind_index.db` in the project | where the index lives |
| `SNAPFIND_HOME` | `~/.snapfind` | models and thumbnails |
| `SNAPFIND_VISUAL` | `1` | `0` turns picture search off |
| `SNAPFIND_OCR` | `auto` | `easyocr` / `tesseract` to force an engine |
| `SNAPFIND_SECOND_OCR` | `always` | RapidOCR: `always` / `weak` (only when EasyOCR struggles) / `off` |
| `SNAPFIND_OCR_SENSITIVE` | `weak` | extra EasyOCR pass: `weak` / `1` (whenever shaky; slower) / `0` |
| `SNAPFIND_PDF_MAX_PAGES` | `40` | pages read per PDF |

## Credits

EasyOCR (Apache-2.0), RapidOCR + PaddleOCR PP-OCRv5 mobile models (Apache-2.0; bundled in snapfind/models/ppocrv5, via the OnnxOCR project), OpenCLIP (MIT) with LAION-400M ViT-B/32
weights, SQLite FTS5, Streamlit, PyMuPDF (AGPL-3.0), pillow-heif, watchdog.
