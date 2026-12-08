"""
SnapFind — Streamlit app.

    bash run.sh          (recommended: sets everything up)
    streamlit run app.py

Features: several folders, live folder watching, background indexing, text +
visual (CLIP) search ranked together, auto-labels, amount/date filters typed in
plain English ("receipts over $50 this month"), PDF + HEIC support, a detail
view with copyable text, search history, CSV export, "show in Finder".
"""

from __future__ import annotations

import html
import sys
from datetime import date
from pathlib import Path

import streamlit as st

from snapfind import config, highlight, labeler, loaders, ocr, osutil, visual
from snapfind import db as dbmod
from snapfind.indexer import compute_boxes
from snapfind.worker import FolderWatcher, IndexWorker

DB_PATH = config.DB_PATH
LABEL_NAMES = {"receipt": "Receipt", "chat": "Chat", "code": "Code", "notes": "Notes", "document": "Document", "other": "No label"}
LABEL_COLORS = {"receipt": "#2e7d32", "chat": "#1565c0", "code": "#6a1b9a", "notes": "#ef6c00", "document": "#455a64"}

st.set_page_config(page_title="SnapFind", page_icon="🔎", layout="wide")
st.markdown(
    """
    <style>
    .snap-snippet { font-size: 0.85rem; background: rgba(255,196,0,0.12); border-radius: 6px; padding: 6px 8px; margin: 4px 0 6px; }
    .snap-meta { font-size: 0.75rem; opacity: 0.7; }
    .chip { display:inline-block; font-size:0.72rem; padding:1px 8px; border-radius:10px; color:white; margin-right:4px; }
    .chip-match { background:#9e9e9e; }
    .snap-title { font-weight:600; font-size:0.9rem; word-break: break-all; }
    </style>
    """,
    unsafe_allow_html=True,
)


def show_image(img, **kw):
    try:
        st.image(img, width="stretch", **kw)
    except TypeError:
        st.image(img, use_container_width=True, **kw)


def code_block(text: str):
    try:
        st.code(text or "(no text found)", language=None, wrap_lines=True)
    except TypeError:
        st.code(text or "(no text found)", language=None)


def fmt_snippet(s: str) -> str:
    s = html.escape(s or "")
    return s.replace("⟪", "<b style='background:#ffd449;color:#000'>").replace("⟫", "</b>")


@st.cache_resource
def get_worker(db_path: str) -> IndexWorker:
    w = IndexWorker(db_path)
    conn = dbmod.connect(db_path)
    for f in dbmod.list_folders(conn):
        if f["watch"] and Path(f["path"]).is_dir():
            w.watcher.watch(f["path"])
    # images indexed before word positions were stored get them in the background
    w.submit_boxes(dbmod.ids_without_boxes(conn))
    conn.close()
    return w


worker = get_worker(DB_PATH)
conn = dbmod.connect(DB_PATH)
ss = st.session_state
ss.setdefault("q", "")
ss.setdefault("seen_jobs", 0)
ss.setdefault("last_logged", "")


def set_query(q: str):
    ss.q = q


# ==========================================================================
# Sidebar
# ==========================================================================
with st.sidebar:
    st.header("Folders")
    new_folder = st.text_input("Add a folder", placeholder="/Users/you/Pictures/Screenshots", key="new_folder")
    watch_new = st.checkbox("Watch it for new files", value=True)
    if st.button("Add & index", type="primary"):
        p = Path(new_folder).expanduser()
        if not new_folder.strip() or not p.is_dir():
            st.error(f"Not a folder: {new_folder}")
        else:
            p = p.resolve()
            dbmod.add_folder(conn, str(p), watch=watch_new)
            worker.submit_folder(str(p))
            if watch_new:
                worker.watcher.watch(str(p))
            st.rerun()

    folders = dbmod.list_folders(conn)
    counts = {r[0]: r[1] for r in conn.execute("SELECT folder, COUNT(DISTINCT filepath) FROM documents GROUP BY folder")}
    for f in folders:
        with st.container(border=True):
            st.markdown(f"**{Path(f['path']).name}**  \n<span class='snap-meta'>{html.escape(f['path'])}</span>", unsafe_allow_html=True)
            st.caption(f"{counts.get(f['path'], 0)} files · last indexed {(f['last_indexed'] or 'never')[:16].replace('T', ' ')}")
            c1, c2, c3 = st.columns([2, 1, 1])
            watching = f["path"] in worker.watcher.watched()
            new_watch = c1.toggle("Watch", value=bool(f["watch"]) and watching, key=f"watch_{f['id']}")
            if new_watch != (bool(f["watch"]) and watching):
                dbmod.set_watch(conn, f["path"], new_watch)
                (worker.watcher.watch if new_watch else worker.watcher.unwatch)(f["path"])
                st.rerun()
            if c2.button("🔄", key=f"re_{f['id']}", help="Re-index this folder"):
                worker.submit_folder(f["path"])
                st.rerun()
            if c3.button("✕", key=f"rm_{f['id']}", help="Remove this folder from SnapFind (your files are not touched)"):
                worker.submit_remove_folder(f["path"])
                st.rerun()
    if not folders:
        st.info("Add a folder of screenshots, photos or PDFs to get started.")

    # ---- live indexing status (refreshes itself every second) --------------
    @st.fragment(run_every=1.0)
    def status_panel():
        s = worker.status()
        if s["busy"]:
            if s["total"]:
                st.progress(min(1.0, s["done"] / max(1, s["total"])), text=f"Indexing {s['done']}/{s['total']}: {s['current']}")
            else:
                st.info(s["current"] or "Working…")
            if st.button("Stop indexing"):
                worker.cancel_current()
        elif s["queued"]:
            st.info(f"{s['queued']} job(s) queued")
        if s.get("boxes_left"):
            st.caption(f"🖍 Finding word positions in older images (for highlighting): {s['boxes_left']} left")
        if s["last_message"]:
            st.caption(f"Last: {s['last_message']}")
        if s["errors"]:
            with st.expander(f"{len(s['errors'])} error(s)"):
                for e in s["errors"][-10:]:
                    st.caption(e)
        if s["finished_jobs"] != ss.seen_jobs:
            ss.seen_jobs = s["finished_jobs"]
            st.rerun()

    status_panel()

    stats = dbmod.stats(conn)
    c1, c2 = st.columns(2)
    c1.metric("Images", stats["indexed_images"])
    c2.metric("Pages", stats["indexed_pages"])

    # ---- filters -----------------------------------------------------------
    st.header("Filters")
    mode_label = st.radio("Search by", ["Text + picture", "Text only", "Picture only"], horizontal=True,
                          help="Picture search finds images by what they show (\"a whiteboard with diagrams\").")
    mode = {"Text + picture": "hybrid", "Text only": "text", "Picture only": "visual"}[mode_label]
    folder_opts = [f["path"] for f in folders]
    f_folders = st.multiselect("Folders", folder_opts, format_func=lambda p: Path(p).name)
    f_labels = st.multiselect("Type", list(LABEL_NAMES), format_func=LABEL_NAMES.get)
    with st.expander("Amount, dates and contents"):
        a1, a2 = st.columns(2)
        f_amin = a1.number_input("Amount from", min_value=0.0, value=None, step=1.0, placeholder="any")
        f_amax = a2.number_input("Amount to", min_value=0.0, value=None, step=1.0, placeholder="any")
        f_docdates = st.date_input("Date written on the image", value=(), help="Receipt date, letter date… (falls back to the file date)")
        f_added = st.date_input("Date added to SnapFind", value=())
        f_has = st.multiselect("Contains", ["email", "phone", "amount", "date"])
    st.caption('Tip: type filters in the search box too: "receipts over $50 this month", "notes from last week", "chats with a phone number".')

    # ---- history -------------------------------------------------------------
    hist = dbmod.recent_history(conn, 10)
    if hist:
        st.header("Recent searches")
        for h in hist:
            st.button(f"{h['query']}  ({h['n_results']})", key=f"h_{h['query']}", on_click=set_query, args=(h["query"],))
        if st.button("Clear history"):
            dbmod.clear_history(conn)
            st.rerun()

    # ---- engines -------------------------------------------------------------
    st.divider()
    vstat = visual.status()
    st.caption(f"**Text reading:** {ocr.active_engine()}{' + ' + ocr.second_engine() if ocr.second_engine() else ''}  \n"
               f"**Picture search:** {vstat}  \n**Labels:** {labeler.mode()}  \n"
               f"**Watching:** {'on' if FolderWatcher.available() else 'off (pip install watchdog)'} · "
               f"**PDF:** {'on' if loaders.pdf_available() else 'off'} · **HEIC:** {'on' if loaders.heif_available() else 'off'}")
    if visual.library_available() and not visual.weights_present() and config.VISUAL_ENABLED:
        if st.button("Download picture-search model (~600 MB)"):
            bar = st.progress(0.0, text="Downloading…")
            visual.download_weights(lambda d, t: bar.progress(min(1.0, d / t) if t else 0.0, text=f"{d / 1e6:.0f} / {t / 1e6:.0f} MB"))
            st.success("Done. Re-index your folders so pictures get searchable.")
    if ocr.active_engine() == "tesseract":
        st.warning("EasyOCR is not available, so SnapFind is using Tesseract (worse on photos/memes).")
        st.caption(f"Reason: `{ocr.easyocr_error() or 'SNAPFIND_OCR=tesseract is set'}` · Python: `{sys.executable}`")


# ==========================================================================
# Detail view
# ==========================================================================
@st.cache_data(max_entries=300, show_spinner=False)
def highlighted_thumb(thumb_path: str, boxes: tuple):
    from PIL import Image
    with Image.open(thumb_path) as im:
        return highlight.draw(im.convert("RGB"), list(boxes))


@st.dialog("Image details", width="large")
def show_details(doc_id: int, hl_query: str = ""):
    dconn = dbmod.connect(DB_PATH)  # own connection: buttons in a dialog rerun only the dialog
    d = dbmod.get_document(dconn, doc_id)
    boxes = dbmod.get_boxes(dconn, doc_id) if d else None
    if d and hl_query and boxes is None and Path(d["filepath"]).exists():
        with st.spinner("Finding where the words are in this image…"):
            try:
                boxes = compute_boxes(d["filepath"], d["page"])
                dbmod.set_boxes(dconn, doc_id, boxes)
            except Exception:
                boxes = []
    dconn.close()
    if not d:
        st.error("This image is no longer in the index.")
        return
    left, right = st.columns([3, 2])
    with left:
        hits = highlight.matching_boxes(boxes, hl_query) if hl_query else []
        on = False
        if hits:
            words = ", ".join(dict.fromkeys(b[0] for b in hits))
            on = st.toggle(f"🖍 Highlight matches ({len(hits)} found: {words[:80]})", value=True, key=f"hl_{doc_id}")
        elif hl_query:
            st.caption("The searched words weren't located in the picture (found by picture search, or only approximately).")
        try:
            img = loaders.page_image(d["filepath"], d["page"])
            show_image(highlight.draw(img, hits) if on else img)
        except Exception as e:
            st.warning(f"Can't display this file: {e}")
    with right:
        st.markdown(f"**{html.escape(d['filename'])}**")
        st.caption(d["filepath"])
        if d["label"]:
            st.markdown(f"Type: **{LABEL_NAMES.get(d['label'], d['label'])}** ({(d['label_conf'] or 0):.0%} sure)")
        ents = d["entities"]
        rows = []
        if ents.get("total"):
            rows.append(f"Total: **{ents['total'][0]}**")
        if ents.get("amount"):
            rows.append("Amounts: " + ", ".join(ents["amount"][:8]))
        if ents.get("date"):
            rows.append("Dates: " + ", ".join(ents["date"][:6]))
        if ents.get("email"):
            rows.append("Emails: " + ", ".join(ents["email"]))
        if ents.get("phone"):
            rows.append("Phones: " + ", ".join(ents["phone"]))
        if rows:
            st.markdown("  \n".join(rows))
        b1, b2 = st.columns(2)
        if b1.button("Show in folder", key=f"dlg_rev_{doc_id}"):
            err = osutil.reveal(d["filepath"])
            st.toast(err or "Opened in your file manager")
        if b2.button("Open file", key=f"dlg_open_{doc_id}"):
            err = osutil.open_file(d["filepath"])
            st.toast(err or "Opened")
        st.markdown("**Extracted text** (copy button in the corner)")
        code_block(d["text"])


# ==========================================================================
# Main area
# ==========================================================================
st.title("🔎 SnapFind")
st.text_input("Search your images", key="q",
              placeholder='Try "wifi password", "receipts over $50 this month", "a whiteboard with diagrams"…')
query = ss.q.strip()

filters = dbmod.Filters(
    folders=f_folders or None, labels=f_labels or None,
    amount_min=f_amin, amount_max=f_amax,
    date_from=f_docdates[0] if len(f_docdates) >= 1 else None, date_to=f_docdates[-1] if len(f_docdates) >= 1 else None,
    added_from=f_added[0] if len(f_added) >= 1 else None, added_to=f_added[-1] if len(f_added) >= 1 else None,
    has=f_has or None,
)


PAGE_SIZE = 60


def show_more():
    ss.n_show = ss.get("n_show", PAGE_SIZE) + PAGE_SIZE


def show_more_recent():
    ss.n_recent = ss.get("n_recent", PAGE_SIZE) + PAGE_SIZE


def render_cards(results, show_snippets=True, query=""):
    box_map = dbmod.get_boxes_many(conn, [r.doc_id for r in results]) if query else {}
    if query:
        missing = [r.doc_id for r in results if r.doc_id not in box_map and "visual" != r.match]
        if missing:
            worker.submit_boxes(missing, front=True)  # results on screen get word positions first
    cols = st.columns(4)
    for i, r in enumerate(results):
        with cols[i % 4]:
            with st.container(border=True):
                if r.thumbnail_path and Path(r.thumbnail_path).exists():
                    hits = highlight.matching_boxes(box_map.get(r.doc_id), query) if query else []
                    show_image(highlighted_thumb(r.thumbnail_path, tuple(hits)) if hits else r.thumbnail_path)
                chips = ""
                if r.label:
                    chips += f"<span class='chip' style='background:{LABEL_COLORS.get(r.label, '#777')}'>{LABEL_NAMES.get(r.label, r.label)}</span>"
                for m in dict.fromkeys(r.matched_by):
                    if m in ("exact", "filter", "label"):
                        continue
                    name = {"fuzzy": "similar spelling", "substring": "inside a word", "visual": "picture match"}.get(m, m)
                    chips += f"<span class='chip chip-match'>{name}</span>"
                st.markdown(f"<div class='snap-title'>{html.escape(r.filename)}</div>{chips}", unsafe_allow_html=True)
                if show_snippets and r.snippet:
                    st.markdown(f"<div class='snap-snippet'>{fmt_snippet(r.snippet)}</div>", unsafe_allow_html=True)
                meta = []
                if r.doc_amount is not None:
                    meta.append(f"${r.doc_amount:,.2f}")
                if r.doc_date:
                    meta.append(r.doc_date)
                meta.append(Path(r.folder).name if r.folder else "")
                st.markdown(f"<div class='snap-meta'>{' · '.join(m for m in meta if m)}</div>", unsafe_allow_html=True)
                b1, b2, b3 = st.columns(3)
                if b1.button("🔍", key=f"v_{r.doc_id}", help="View large, with full text and details"):
                    show_details(r.doc_id, query)
                with b2.popover("📋", help="Extracted text (with a copy button)"):
                    d = dbmod.get_document(conn, r.doc_id)
                    code_block(d["text"] if d else "")
                if b3.button("📂", key=f"o_{r.doc_id}", help="Show in folder"):
                    err = osutil.reveal(r.filepath)
                    st.toast(err or "Opened in your file manager")


if query or filters.active():
    if mode == "visual" and not visual.available():
        st.warning(f"Picture search is {visual.status()}. Showing text results instead.")
        mode = "text"
    # No cap here: every match is kept so the CSV has all of them; the page shows them PAGE_SIZE at a time.
    results, info = dbmod.search(conn, query, filters=filters, mode=mode, limit=1_000_000)
    page_key = (query, mode, repr(filters))
    if ss.get("page_key") != page_key:
        ss.page_key, ss.n_show = page_key, PAGE_SIZE
    if query and ss.last_logged != query:
        dbmod.add_history(conn, query, len(results))
        ss.last_logged = query
    p = info.parsed
    if p.notes:
        st.caption("Understood as: " + " · ".join(p.notes) + (f" · words: “{p.text}”" if p.text else ""))
    n_vis = sum(1 for r in results if r.matched_by == ["visual"])
    msg = f"**{len(results)}** result(s)"
    if n_vis:
        msg += f" · {n_vis} found by picture only"
    c1, c2 = st.columns([4, 1])
    c1.markdown(msg)
    if results:
        c2.download_button(f"Export CSV ({len(results)})", dbmod.results_to_csv(conn, results),
                           file_name="snapfind_results.csv", mime="text/csv")
    if not results:
        st.info("Nothing found. Try fewer words, check the filters, or try picture search.")
    render_cards(results[:ss.n_show], query=info.parsed.text if mode != "visual" else "")
    if len(results) > ss.n_show:
        st.button(f"Show more ({len(results) - ss.n_show} left)", on_click=show_more)
else:
    total = dbmod.stats(conn)["indexed_pages"]
    docs = dbmod.all_documents(conn, limit=ss.get("n_recent", PAGE_SIZE))
    if docs:
        c1, c2 = st.columns([4, 1])
        c1.write(f"Showing the {len(docs)} most recently indexed of {total} image(s). Type above to search.")
        all_rows = [dbmod._row_to_result(r, "", 0.0, "exact") for r in dbmod.all_documents(conn, limit=1_000_000)]
        c2.download_button(f"Export all ({total}) as CSV", dbmod.results_to_csv(conn, all_rows),
                           file_name="snapfind_all_images.csv", mime="text/csv")
        render_cards([dbmod._row_to_result(r, "", 0.0, "exact") for r in docs], show_snippets=False)
        if total > len(docs):
            st.button(f"Show more ({total - len(docs)} left)", on_click=show_more_recent)
    else:
        st.info("No images indexed yet. Add a folder in the sidebar.")

conn.close()
