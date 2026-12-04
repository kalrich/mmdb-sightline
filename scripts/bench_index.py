"""Traditional index vs full catalog scan (spec §5 and §12).

For each workload, runs every query with both access paths and records
latency (p50/p95, cold and warm buffer pool), catalog + index page accesses,
and result count. Both paths re-check the predicate on every fetched record,
so they must return identical answers (asserted).

    python scripts/bench_index.py            # writes results/index_bench.{json,csv}

"Cold" means our buffer pools are emptied before each query. The operating
system's file cache is still warm, so cold latency understates real disk cost.
Page accesses are the hardware-independent measure.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from datetime import datetime, timedelta

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mmdb.db import Database  # noqa: E402

REPS = 5


def run_scan(db, pred):
    return [r["object_id"] for _, r in db.catalog.scan() if pred(r)]


def run_index(db, rids_fn, pred):
    return [r["object_id"] for _, r in db.catalog.fetch_rids(rids_fn()) if pred(r)]


def measure(db, fn, cold: bool):
    lat, pages = [], None
    for _ in range(REPS):
        if cold:
            db.cold()
        db.reset_stats()
        t = time.perf_counter()
        res = fn()
        lat.append((time.perf_counter() - t) * 1000)
        pages = db.io()
    return res, lat, pages


def main() -> None:
    db = Database.open()
    total_pages = db.catalog.n_pages()
    n_objects = db.catalog.meta["live"]
    rng = np.random.default_rng(0)
    times = sorted(r["capture_time"] for _, r in db.catalog.scan())
    t_mid = datetime.fromisoformat(times[len(times) // 2])

    W = []   # (workload, label, rids_fn, pred)
    for oid in rng.integers(1, n_objects + 1, 20).tolist():
        W.append(("point lookup", f"object_id={oid}",
                  lambda o=oid: db.indexes.eq("object_id", o), lambda r, o=oid: r["object_id"] == o))
    for cam in ["drone", "tripod", "handheld"]:
        W.append(("equality", f"camera='{cam}'",
                  lambda c=cam: db.indexes.eq("camera", c), lambda r, c=cam: r.get("camera") == c))
    for sc in ["RESTAURANT", "CLASSROOM"]:
        W.append(("equality", f"scene='{sc}'",
                  lambda s=sc: db.indexes.eq("scene", s), lambda r, s=sc: r.get("scene") == s))
    W.append(("equality", "source_video='river3'",
              lambda: db.indexes.eq("source_video", "river3"), lambda r: r.get("source_video") == "river3"))
    for tag in ["animal", "vehicle", "outdoor"]:
        W.append(("tag", f"tags CONTAINS '{tag}'",
                  lambda t=tag: db.indexes.eq("tags", t), lambda r, t=tag: t in r.get("tags", [])))
    for label, width in [("1 hour", timedelta(hours=1)), ("1 day", timedelta(days=1)),
                         ("1 week", timedelta(weeks=1)), ("30 days", timedelta(days=30)),
                         ("6 months", timedelta(days=182)), ("1 year", timedelta(days=365)),
                         ("all", timedelta(days=4000))]:
        lo = (t_mid - width / 2).isoformat(timespec="seconds")
        hi = (t_mid + width / 2).isoformat(timespec="seconds")
        W.append(("range", f"capture_time {label}",
                  lambda a=lo, b=hi: db.indexes.range("capture_time", a, b),
                  lambda r, a=lo, b=hi: a <= r["capture_time"] <= b))

    rows = []
    for wl, label, rids_fn, pred in W:
        row = {"workload": wl, "query": label}
        res_s = res_i = None
        for path in ("scan", "index"):
            fn = (lambda: run_scan(db, pred)) if path == "scan" else (lambda: run_index(db, rids_fn, pred))
            for cold in (True, False):
                res, lat, io = measure(db, fn, cold)
                tag = f"{path}_{'cold' if cold else 'warm'}"
                row[f"{tag}_p50_ms"] = round(float(np.percentile(lat, 50)), 3)
                row[f"{tag}_p95_ms"] = round(float(np.percentile(lat, 95)), 3)
                if cold:
                    row[f"{path}_catalog_pages"] = io["catalog_pages"]
                    row[f"{path}_index_pages"] = io["index_pages"]
                    row[f"{path}_disk_reads"] = io["disk_reads"]
            if path == "scan":
                res_s = sorted(res)
            else:
                res_i = sorted(res)
        assert res_s == res_i, f"index and scan disagree on {label}"
        row["results"] = len(res_s)
        row["selectivity"] = round(len(res_s) / n_objects, 5)
        rows.append(row)

    os.makedirs("results", exist_ok=True)
    with open("results/index_bench.json", "w") as f:
        json.dump({"catalog_pages": total_pages, "objects": n_objects, "reps": REPS, "rows": rows}, f, indent=2)
    with open("results/index_bench.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # console summary (point lookups averaged)
    print(f"catalog: {n_objects:,} objects in {total_pages:,} pages; cold = empty buffer pool; {REPS} reps\n")
    hdr = f"{'query':30} {'rows':>6} {'sel':>7} | {'scan pages':>10} {'scan p50':>9} | {'idx pages':>10} {'idx p50':>8} | {'speedup':>7}"
    print(hdr); print("-" * len(hdr))
    pts = [r for r in rows if r["workload"] == "point lookup"]
    show = [{**pts[0], "query": f"object_id=<20 random ids> (avg)",
             **{k: round(float(np.mean([p[k] for p in pts])), 3) for k in pts[0]
                if isinstance(pts[0][k], (int, float)) and k not in ("results",)}}] + \
           [r for r in rows if r["workload"] != "point lookup"]
    for r in show:
        sp, ip = r["scan_catalog_pages"], r["index_catalog_pages"] + r["index_index_pages"]
        print(f"{r['query']:30} {r['results']:>6} {r['selectivity']:>7.2%} | {sp:>10,.0f} "
              f"{r['scan_cold_p50_ms']:>8.1f}m | {ip:>10,.0f} {r['index_cold_p50_ms']:>7.1f}m | "
              f"{r['scan_cold_p50_ms'] / max(r['index_cold_p50_ms'], 1e-3):>6.1f}x")


if __name__ == "__main__":
    main()
