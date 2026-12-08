"""
Background indexing + folder watching.

IndexWorker runs indexing jobs on its own thread, one at a time, so the
interface never freezes. It reports progress through status().

FolderWatcher (watchdog) listens for files being created, changed, moved
or deleted in your folders and queues just those files, so a new screenshot
is searchable a few seconds after it lands. Files are only indexed once their
size has stopped changing (a copy or download in progress is not read half-way).
"""

from __future__ import annotations

import queue
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from . import db as dbmod
from . import indexer, loaders, ocr


@dataclass
class Job:
    kind: str                 # folder | file | remove | remove_folder
    path: str
    folder: Optional[str] = None
    force: bool = False


class IndexWorker:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self.q: "queue.Queue[Job]" = queue.Queue()
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.cancel_event = threading.Event()
        self._state = dict(busy=False, job="", current="", done=0, total=0, last_message="", errors=[],
                           finished_jobs=0, models_ready=False, watched=[], boxes_left=0, boxes_filled=0)
        # Pages indexed before word positions were stored: filled in the background
        # whenever no indexing job is waiting (results on screen go first).
        self._boxes: list[int] = []
        self.watcher = FolderWatcher(self)
        self.thread = threading.Thread(target=self._run, name="snapfind-indexer", daemon=True)
        self.thread.start()

    # ---- public API -------------------------------------------------------
    def submit_folder(self, folder: str, force: bool = False) -> None:
        self.q.put(Job("folder", str(Path(folder).expanduser().resolve()), force=force))

    def submit_file(self, path: str, folder: Optional[str]) -> None:
        self.q.put(Job("file", path, folder=folder))

    def submit_remove(self, path: str) -> None:
        self.q.put(Job("remove", path))

    def submit_remove_folder(self, folder: str) -> None:
        self.watcher.unwatch(folder)
        self.q.put(Job("remove_folder", folder))

    def submit_boxes(self, doc_ids, front: bool = False) -> None:
        with self.lock:
            ids = [i for i in doc_ids if i not in self._boxes]
            if front:
                front_ids = list(doc_ids)
                self._boxes = front_ids + [i for i in self._boxes if i not in set(front_ids)]
            else:
                self._boxes.extend(ids)
            self._state["boxes_left"] = len(self._boxes)

    def cancel_current(self) -> None:
        self.cancel_event.set()

    def status(self) -> dict:
        with self.lock:
            s = dict(self._state)
            s["queued"] = self.q.qsize()
            s["watched"] = self.watcher.watched()
            return s

    def idle(self) -> bool:
        s = self.status()
        return not s["busy"] and s["queued"] == 0

    def wait_idle(self, timeout: float = 600) -> bool:
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.idle():
                return True
            time.sleep(0.2)
        return False

    def shutdown(self) -> None:
        self.watcher.stop()
        self.stop_event.set()
        self.q.put(Job("stop", ""))

    # ---- internals --------------------------------------------------------
    def _ensure_models(self) -> None:
        if not self._state["models_ready"]:
            self._set(current="loading OCR models (first run downloads ~100 MB)")
            ocr.warmup()
            from . import visual
            if visual.available():
                self._set(current="loading visual search model")
                visual.load()
            self._set(models_ready=True, current="")

    def _fill_one_box(self, conn) -> None:
        with self.lock:
            if not self._boxes:
                return
            doc_id = self._boxes.pop(0)
            self._state["boxes_left"] = len(self._boxes)
        try:
            if dbmod.get_boxes(conn, doc_id) is not None:
                return
            row = conn.execute("SELECT filepath, page FROM documents WHERE id=?", (doc_id,)).fetchone()
            if row is None or not Path(row["filepath"]).exists():
                return
            self._ensure_models()
            boxes = indexer.compute_boxes(row["filepath"], row["page"])
            dbmod.set_boxes(conn, doc_id, boxes)
            with self.lock:
                self._state["boxes_filled"] += 1
                if not self._boxes:
                    self._state["finished_jobs"] += 1  # one refresh of the page once everything has positions
        except Exception as e:
            with self.lock:
                self._state["errors"] = (self._state["errors"] + [f"word positions {doc_id}: {type(e).__name__}: {e}"])[-20:]

    def _set(self, **kw) -> None:
        with self.lock:
            self._state.update(kw)

    def _run(self) -> None:
        conn = dbmod.connect(self.db_path, check_same_thread=False)
        while not self.stop_event.is_set():
            try:
                job = self.q.get(timeout=0.3)
            except queue.Empty:
                self._fill_one_box(conn)  # no-op when nothing is waiting
                continue
            if job.kind == "stop":
                break
            self.cancel_event.clear()
            self._set(busy=True, job=f"{job.kind}: {job.path}", current="", done=0, total=0)
            try:
                self._ensure_models()
                if job.kind == "folder":
                    def prog(done, total, name):
                        self._set(done=done, total=total, current=name)
                    res = indexer.index_folder(job.path, self.db_path, progress_cb=prog, stop=self.cancel_event, force=job.force)
                    msg = (f"{Path(job.path).name}: {res['indexed']} indexed, {res['skipped_unchanged']} unchanged, "
                           f"{res['failed']} failed, {res['removed_missing']} removed")
                    self._set(last_message=msg)
                    with self.lock:
                        self._state["errors"] = (self._state["errors"] + res["errors"])[-20:]
                elif job.kind == "file":
                    self._set(total=1, current=Path(job.path).name)
                    st = indexer.index_file(conn, Path(job.path), folder=job.folder)
                    self._set(done=1, last_message=f"{Path(job.path).name}: {st}")
                elif job.kind == "remove":
                    n = dbmod.delete_file(conn, job.path)
                    self._set(last_message=f"{Path(job.path).name}: removed ({n} page(s))")
                elif job.kind == "remove_folder":
                    n = dbmod.remove_folder(conn, job.path)
                    self._set(last_message=f"Removed folder {job.path} ({n} page(s))")
            except Exception as e:
                with self.lock:
                    self._state["errors"] = (self._state["errors"] + [f"{job.path}: {type(e).__name__}: {e}"])[-20:]
                    self._state["last_message"] = f"Error: {e}"
                traceback.print_exc()
            finally:
                with self.lock:
                    self._state["finished_jobs"] += 1
                self._set(busy=False, current="")
        conn.close()


class FolderWatcher:
    """watchdog observer; events go through a short debounce before indexing."""

    SETTLE_SECONDS = 1.5

    def __init__(self, worker: IndexWorker):
        self.worker = worker
        self._observer = None
        self._watches: dict[str, object] = {}
        self._pending: dict[str, tuple[float, int, Optional[str]]] = {}
        self._lock = threading.Lock()
        self._error = ""
        self._ticker = threading.Thread(target=self._tick, name="snapfind-debounce", daemon=True)
        self._ticker.start()

    @staticmethod
    def available() -> bool:
        try:
            import watchdog  # noqa: F401
            return True
        except Exception:
            return False

    def watched(self) -> list[str]:
        with self._lock:
            return sorted(self._watches)

    def error(self) -> str:
        return self._error

    def watch(self, folder: str) -> bool:
        folder = str(Path(folder).expanduser().resolve())
        if not self.available():
            self._error = "watchdog is not installed"
            return False
        from watchdog.events import FileSystemEventHandler
        from watchdog.observers import Observer

        with self._lock:
            if folder in self._watches:
                return True
            if self._observer is None:
                self._observer = Observer()
                self._observer.daemon = True
                self._observer.start()
            outer = self

            class Handler(FileSystemEventHandler):
                def on_created(self, e):
                    if not e.is_directory:
                        outer._touch(e.src_path, folder)

                def on_modified(self, e):
                    if not e.is_directory:
                        outer._touch(e.src_path, folder)

                def on_moved(self, e):
                    if not e.is_directory:
                        outer._gone(e.src_path)
                        outer._touch(e.dest_path, folder)

                def on_deleted(self, e):
                    if not e.is_directory:
                        outer._gone(e.src_path)

            try:
                self._watches[folder] = self._observer.schedule(Handler(), folder, recursive=True)
            except Exception as e:
                self._error = f"{type(e).__name__}: {e}"
                return False
        return True

    def unwatch(self, folder: str) -> None:
        folder = str(Path(folder).expanduser().resolve())
        with self._lock:
            w = self._watches.pop(folder, None)
            if w is not None and self._observer is not None:
                try:
                    self._observer.unschedule(w)
                except Exception:
                    pass

    def stop(self) -> None:
        if self._observer is not None:
            self._observer.stop()

    # ---- debounce ---------------------------------------------------------
    def _touch(self, path: str, folder: str) -> None:
        p = Path(path)
        if loaders.is_hidden_or_temp(p) or not loaders.is_supported(p):
            return
        try:
            size = p.stat().st_size
        except FileNotFoundError:
            return
        with self._lock:
            self._pending[str(p)] = (time.time(), size, folder)

    def _gone(self, path: str) -> None:
        with self._lock:
            self._pending.pop(path, None)
        if loaders.is_supported(Path(path)):
            self.worker.submit_remove(path)

    def _tick(self) -> None:
        while True:
            time.sleep(0.5)
            now = time.time()
            ready = []
            with self._lock:
                for path, (t, size, folder) in list(self._pending.items()):
                    if now - t < self.SETTLE_SECONDS:
                        continue
                    try:
                        cur = Path(path).stat().st_size
                    except FileNotFoundError:
                        self._pending.pop(path, None)
                        continue
                    if cur != size or cur == 0:  # still being written
                        self._pending[path] = (now, cur, folder)
                        continue
                    ready.append((path, folder))
                    self._pending.pop(path, None)
            for path, folder in ready:
                self.worker.submit_file(path, folder)
