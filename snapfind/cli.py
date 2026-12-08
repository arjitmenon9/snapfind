"""
Command line:
    python -m snapfind index  FOLDER [FOLDER ...]   index folders (skips unchanged files)
    python -m snapfind watch  FOLDER [FOLDER ...]   index, then keep watching for new files (Ctrl+C to stop)
    python -m snapfind search "receipts over $50"   search from the terminal
    python -m snapfind stats
"""

from __future__ import annotations

import argparse
import sys
import time

from . import config
from . import db as dbmod
from . import indexer


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="snapfind")
    ap.add_argument("--db", default=config.DB_PATH)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("index"); p.add_argument("folders", nargs="+"); p.add_argument("--force", action="store_true")
    p = sub.add_parser("watch"); p.add_argument("folders", nargs="+")
    p = sub.add_parser("search"); p.add_argument("query"); p.add_argument("--mode", default="hybrid"); p.add_argument("-n", type=int, default=20)
    sub.add_parser("stats")
    a = ap.parse_args(argv)

    if a.cmd == "index":
        for f in a.folders:
            def prog(done, total, name):
                print(f"\r[{done}/{total}] {name[:60]:60s}", end="", flush=True)
            r = indexer.index_folder(f, a.db, progress_cb=prog, force=a.force)
            print(f"\n{f}: {r['indexed']} indexed, {r['skipped_unchanged']} unchanged, {r['failed']} failed, {r['removed_missing']} removed")
            for e in r["errors"]:
                print("  ", e)
    elif a.cmd == "watch":
        from .worker import IndexWorker
        w = IndexWorker(a.db)
        for f in a.folders:
            w.submit_folder(f)
            w.watcher.watch(f)
        print("Watching", ", ".join(a.folders), "- press Ctrl+C to stop")
        last = ""
        try:
            while True:
                s = w.status()
                msg = s["last_message"]
                if msg and msg != last:
                    print(msg)
                    last = msg
                time.sleep(0.5)
        except KeyboardInterrupt:
            w.shutdown()
    elif a.cmd == "search":
        conn = dbmod.connect(a.db)
        res, info = dbmod.search(conn, a.query, mode=a.mode, limit=a.n)
        if info.parsed.notes:
            print("Filters:", ", ".join(info.parsed.notes), "| text:", repr(info.parsed.text))
        for r in res:
            extra = f" [{r.label}]" if r.label else ""
            print(f"{r.score:.4f} {'+'.join(dict.fromkeys(r.matched_by)):18s} {r.filename}{extra}  {r.snippet[:70]}")
    elif a.cmd == "stats":
        conn = dbmod.connect(a.db)
        print(dbmod.stats(conn))
    return 0


if __name__ == "__main__":
    sys.exit(main())
