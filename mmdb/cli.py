"""Interactive shell for mmdb.

    python -m mmdb.cli                      # db> prompt
    python -m mmdb.cli -c "GET 513"         # run one query
    python -m mmdb.cli -f demo.mmql         # run a script (one query per line, -- comments)

Shell commands
    \\help            this help              \\plan on|off     show the plan after each query (default on)
    \\stats           dataset summary        \\cold            empty all buffer pools (cold-cache timing)
    \\indexes         list indexes           \\open <id>       print the media file path of an object
    \\run <file>      run a script           \\q               quit
"""
from __future__ import annotations

import argparse
import os
import shlex
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mmdb.db import Database  # noqa: E402
from mmdb.query.engine import QueryEngine  # noqa: E402
from mmdb.query.parser import QuerySyntaxError  # noqa: E402

COLS = ["object_id", "media_type", "score", "scene", "category", "camera", "capture_time",
        "source_video", "offset_sec", "duration", "best_segment_start", "tags", "location"]
MAX_ROWS = 25


def fmt_value(v, width=34):
    if isinstance(v, list):
        v = ",".join(map(str, v))
    s = "" if v is None else str(v)
    return s if len(s) <= width else s[: width - 1] + "…"


def print_table(rows: list[dict], out=sys.stdout) -> None:
    if not rows:
        print("(no rows)", file=out)
        return
    cols = [c for c in COLS if any(c in r for r in rows)]
    shown = rows[:MAX_ROWS]
    cells = [[fmt_value(r.get(c)) for c in cols] for r in shown]
    w = [max(len(c), *(len(row[i]) for row in cells)) for i, c in enumerate(cols)]
    print(" | ".join(c.ljust(w[i]) for i, c in enumerate(cols)), file=out)
    print("-+-".join("-" * x for x in w), file=out)
    for row in cells:
        print(" | ".join(v.ljust(w[i]) for i, v in enumerate(row)), file=out)
    if len(rows) > MAX_ROWS:
        print(f"... {len(rows) - MAX_ROWS} more rows", file=out)


def summary(m: dict) -> str:
    parts = [f"{m['rows']} row{'s' if m['rows'] != 1 else ''}", m["strategy"], f"{m['latency_ms']:.2f} ms"]
    if m.get("embed_ms"):
        parts.append(f"(incl. {m['embed_ms']:.1f} ms embedding the query file)")
    parts.append(f"pages read: catalog {m.get('catalog_pages_read', m['catalog_pages']):,} of {m.get('catalog_pages_total', 0):,} "
                 f"/ index {m.get('index_pages_read', m['index_pages']):,} / from disk {m['disk_reads']:,}"
                 f" ({m['catalog_pages'] + m['index_pages']:,} page requests incl. repeats)")
    if "vectors_compared" in m:
        parts.append(f"vectors compared {m['vectors_compared']:,}")
    parts.append(f"records examined {m.get('records_examined', 0):,}")
    if "iterations" in m:
        parts.append(f"vector-first rounds {m['iterations']} (k'={m['final_kprime']:,})")
    return " | ".join(parts)


class Shell:
    def __init__(self, config=None):
        t = time.perf_counter()
        self.db = Database.open(config)
        self.qe = QueryEngine(self.db)
        self.show_plan = True
        self.load_s = time.perf_counter() - t

    def run_line(self, line: str) -> bool:
        """Execute one line. Returns False when the user quits."""
        line = line.strip()
        if not line or line.startswith("--"):
            return True
        if line.startswith("\\"):
            return self.command(line)
        try:
            res = self.qe.execute(line)
        except QuerySyntaxError as e:
            print(f"syntax error: {e}")
            return True
        except (KeyError, ValueError, FileNotFoundError) as e:
            print(f"error: {e}")
            return True
        if res.metrics.get("explain_only"):
            print(res.plan.text())
            return True
        print_table(res.rows)
        if self.show_plan:
            print(res.plan.text())
        print(summary(res.metrics))
        return True

    def command(self, line: str) -> bool:
        # split off the command word first: shlex treats "\" as an escape and would turn "\stats" into "stats"
        cmd, _, rest = line.strip().partition(" ")
        cmd, args = cmd.lower(), shlex.split(rest)
        if cmd in ("\\q", "\\quit", "\\exit"):
            return False
        if cmd in ("\\h", "\\help", "\\?"):
            print(__doc__.split("Shell commands")[1])
            print("Query syntax: see mmdb/query/parser.py, e.g.\n"
                  "  FIND IMAGE WHERE camera = 'drone' AND capture_time >= '2026-01-01' LIMIT 20\n"
                  "  FIND IMAGE WHERE scene = 'BEACH' SIMILAR TO 513 LIMIT 10\n"
                  "  FIND AUDIO SIMILAR TO 'audio/1-100032-A-0.wav' BY SEGMENT LIMIT 5\n"
                  "  EXPLAIN FIND IMAGE WHERE camera = 'drone' SIMILAR TO 513 USING FILTER_FIRST LIMIT 10\n"
                  "  GET 513")
        elif cmd == "\\plan":
            self.show_plan = (args[0].lower() != "off") if args else not self.show_plan
            print(f"plan display {'on' if self.show_plan else 'off'}")
        elif cmd == "\\cold":
            self.db.cold()
            print("buffer pools emptied")
        elif cmd == "\\stats":
            st = self.qe.stats.d["n"]
            print(f"objects: {st.get('ALL', 0):,} ({', '.join(f'{k} {v:,}' for k, v in st.items() if k != 'ALL')})")
            for name in self.db.vectors.names():
                c = self.db.vectors.get(name)
                print(f"vectors: {name} {len(c):,} x {c.dim} ({c.meta.get('embedder')})")
            print(f"catalog: {self.db.catalog.n_pages():,} pages of 8 KB")
        elif cmd == "\\indexes":
            for name, s in self.db.indexes.specs.items():
                idx = self.db.indexes.indexes.get(name)
                print(f"{name:18} {s['kind']:6} on {s['attr']:14} {idx.n_pages() if idx else '?':>5} pages")
            for (coll, kind), a in sorted(self.qe.vec.ann.items()):
                print(f"{coll + '.' + kind:18} {kind:6} {a.meta['n']:>7,} vectors  build {a.meta['build']}  "
                      f"search {a.params()}")
        elif cmd == "\\open":
            if not args or not args[0].isdigit():
                print("usage: \\open <object_id>")
            else:
                _, rec = self.db.get(int(args[0]))
                if rec is None:
                    print("no such object")
                else:
                    path = self.db.media.resolve(rec["location"])
                    print(path or "payload is stored inline in the catalog record (104 MFCC values)")
        elif cmd == "\\run":
            if not args:
                print("usage: \\run <file>")
            else:
                return self.run_file(args[0])
        else:
            print(f"unknown command {cmd}; try \\help")
        return True

    def run_file(self, path: str, echo: bool = True) -> bool:
        with open(path) as f:
            for line in f:
                if line.strip() and not line.strip().startswith("--"):
                    if echo:
                        print(f"\ndb> {line.strip()}")
                    if not self.run_line(line):
                        return False
                elif echo and line.strip().startswith("--"):
                    print(line.rstrip())
        return True

    def repl(self) -> None:
        try:
            import readline  # noqa: F401  (history and line editing where available)
        except ImportError:
            pass
        print(f"mmdb — multimodal database (loaded in {self.load_s:.1f} s). Type \\help for help, \\q to quit.")
        while True:
            try:
                line = input("db> ")
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not self.run_line(line):
                break
        self.db.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="mmdb query shell")
    ap.add_argument("-c", "--command", help="run one query and exit")
    ap.add_argument("-f", "--file", help="run a script of queries and exit")
    ap.add_argument("--config", help="path to config.toml")
    ap.add_argument("--no-plan", action="store_true", help="don't print plans")
    a = ap.parse_args()
    sh = Shell(a.config)
    sh.show_plan = not a.no_plan
    if a.command:
        sh.run_line(a.command)
    elif a.file:
        sh.run_file(a.file)
    else:
        sh.repl()


if __name__ == "__main__":
    main()
