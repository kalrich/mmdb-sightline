"""Buffer-pool size vs disk reads (found while auditing the viewer; DESIGN_NOTES §27).

The object_id hash index has 84 bucket pages. Vector-first fetches hundreds of
candidates by id in random order, so with the default 64-page index pool it
evicts pages it needs again. This sweeps the index pool size and measures:
  * vector-first  FIND IMAGE WHERE camera = 'drone' SIMILAR TO <id> USING VECTOR_FIRST LIMIT 10
  * point lookups GET <id> for 1,000 random ids, run back to back
Per pool size: index pages read (distinct), index disk reads cold and warm, p50 latency warm.
"Warm" = the same workload already ran once with this pool, as in steady use.

    python scripts/bench_buffer.py      # -> results/buffer_bench.{json,csv}
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import csv  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mmdb import config as cfgmod  # noqa: E402
from mmdb.db import Database  # noqa: E402
from mmdb.query.engine import QueryEngine  # noqa: E402

SIZES = [16, 32, 64, 96, 128, 256]
N_Q, N_GET = 40, 1000


def run(qe, db, queries, cold_each: bool):
    lat, idx_read, idx_disk, cat_disk = [], [], [], []
    for q in queries:
        if cold_each:
            db.cold()
        t = time.perf_counter()
        m = qe.execute(q).metrics
        lat.append((time.perf_counter() - t) * 1000)
        ix = db.indexes.io()
        idx_read.append(ix["distinct_pages"])
        idx_disk.append(ix["disk_reads"])
        cat_disk.append(db.catalog.stats.disk_reads)
    return lat, idx_read, idx_disk, cat_disk


def main() -> None:
    base = cfgmod.load()
    db0 = Database(base)
    images = [r["object_id"] for _, r in db0.catalog.scan() if r["media_type"] == "IMAGE"]
    n_all = db0.catalog.meta.get("live")
    db0.close()
    rng = np.random.default_rng(7)
    qids = rng.choice(images, N_Q, replace=False).tolist()
    gets = rng.integers(1, n_all + 1, N_GET).tolist()
    workloads = {
        "vector-first (drone, LIMIT 10)": [f"FIND IMAGE WHERE camera = 'drone' SIMILAR TO {q} USING VECTOR_FIRST LIMIT 10"
                                           for q in qids],
        "1,000 random GETs": [f"GET {g}" for g in gets],
    }
    rows = []
    for size in SIZES:
        cfg = {**base, "db": {**base["db"], "index_buffer_pages": size}}
        db = Database(cfg)
        qe = QueryEngine(db)
        for name, qs in workloads.items():
            _, rd, cold, _ = run(qe, db, qs, cold_each=True)          # every query starts with empty pools
            db.cold()
            run(qe, db, qs, cold_each=False)                          # warm-up pass
            lat, _, warm, _ = run(qe, db, qs, cold_each=False)        # measured warm pass
            row = {"index_pool_pages": size, "pool_MB": round(size * 8 / 1024, 2), "workload": name,
                   "index_pages_read": round(float(np.mean(rd)), 1),
                   "index_disk_reads_cold": round(float(np.mean(cold)), 1),
                   "index_disk_reads_warm": round(float(np.mean(warm)), 2),
                   "p50_warm_ms": round(float(np.median(lat)), 3)}
            if name.startswith("1,000"):
                total_warm = float(np.sum(warm))
                row["warm_hit_ratio"] = round(1 - total_warm / max(1, len(qs)), 3)
            rows.append(row)
            print(row, flush=True)
        db.close()
    os.makedirs("results", exist_ok=True)
    with open("results/buffer_bench.json", "w") as f:
        json.dump({"sizes": SIZES, "queries": N_Q, "gets": N_GET, "rows": rows}, f, indent=2)
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[-1]).index(k) if k in rows[-1] else 99)
    with open("results/buffer_bench.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
