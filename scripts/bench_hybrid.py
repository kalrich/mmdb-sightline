"""Hybrid queries: filter-first vs vector-first vs the planner's choice (spec §8, §11 workload 5).

For filters of increasing selectivity on IMAGE, runs
    FIND IMAGE WHERE <filter> SIMILAR TO <object id> LIMIT 10
for N_Q random query images with three strategies:
    USING FILTER_FIRST     metadata access path (planner picks index or scan) -> exact scan of candidates
    USING VECTOR_FIRST     HNSW top-k' -> fetch records -> filter, growing k' until 10 pass
    (no hint)              the planner's cost-based choice
Recall@10 is measured against the exact answer (brute force over every object
that passes the filter). Every query is run once to warm caches, then timed.

    python scripts/bench_hybrid.py     # -> results/hybrid_bench.{json,csv}
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import csv  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import faiss  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mmdb.db import Database  # noqa: E402
from mmdb.query.engine import QueryEngine, matches, normalize  # noqa: E402
from mmdb.query.parser import parse  # noqa: E402

faiss.omp_set_num_threads(1)
N_Q = 40
K = 10
FILTERS = [
    "source_video = 'river3'",
    "tags CONTAINS 'animal'",
    "source_video = 'beach4'",
    "capture_time BETWEEN '2025-01-01' AND '2025-03-31'",
    "camera = 'drone'",
    "scene = 'CLASSROOM'",
    "environment = 'indoor'",          # no index on environment -> filter-first must scan
    "tags CONTAINS 'outdoor'",
]
STRATS = {"filter-first": " USING FILTER_FIRST", "vector-first": " USING VECTOR_FIRST", "planner": ""}


def main() -> None:
    db = Database.open()
    qe = QueryEngine(db)
    col = db.vectors.get("image")
    V = np.asarray(col.vectors)
    images = [r for _, r in db.catalog.scan() if r["media_type"] == "IMAGE"]
    n_img = len(images)
    rng = np.random.default_rng(7)
    qids = rng.choice([r["object_id"] for r in images], N_Q, replace=False).tolist()
    row_of = {r["object_id"]: r["emb"][1] for r in images}
    rows = []
    for flt in FILTERS:
        preds = normalize(parse(f"FIND IMAGE WHERE {flt}").where)
        passing = np.array([row_of[r["object_id"]] for r in images if matches(r, "IMAGE", preds)])
        oids_passing = col.oid[passing]
        sel = len(passing) / n_img
        plan = qe.explain(f"FIND IMAGE WHERE {flt} SIMILAR TO {qids[0]} LIMIT {K}")
        res = {s: {"lat": [], "rec": [], "vec": [], "recs": [], "rounds": [], "chosen": []} for s in STRATS}
        for qid in qids:
            q = V[row_of[qid]]
            mask = oids_passing != qid
            s = V[passing[mask]] @ q
            truth = set(oids_passing[mask][np.argsort(-s)[:K]].tolist())
            for name, hint in STRATS.items():
                text = f"FIND IMAGE WHERE {flt} SIMILAR TO {qid}{hint} LIMIT {K}"
                qe.execute(text)                                    # warm
                t = time.perf_counter()
                r = qe.execute(text)
                lat = (time.perf_counter() - t) * 1000
                got = {x["object_id"] for x in r.rows}
                d = res[name]
                d["lat"].append(lat)
                d["rec"].append(len(got & truth) / max(1, min(K, len(truth))))
                d["vec"].append(r.metrics.get("vectors_compared", 0))
                d["recs"].append(r.metrics.get("records_examined", 0))
                d["rounds"].append(r.metrics.get("iterations", 1))
                d["chosen"].append(r.plan.strategy)
        p50 = {s: float(np.median(res[s]["lat"])) for s in STRATS}
        for name in STRATS:
            d = res[name]
            chosen = max(set(d["chosen"]), key=d["chosen"].count)
            rows.append({
                "filter": flt, "selectivity": round(sel, 5), "matching_images": int(len(passing)),
                "strategy": name, "plan": chosen,
                "p50_ms": round(p50[name], 3), "p95_ms": round(float(np.percentile(d["lat"], 95)), 3),
                "recall@10": round(float(np.mean(d["rec"])), 4), "min_recall": round(float(np.min(d["rec"])), 2),
                "vectors_compared": int(np.mean(d["vec"])), "records_examined": int(np.mean(d["recs"])),
                "vf_rounds": round(float(np.mean(d["rounds"])), 2),
                "est_selectivity": round(plan.info.get("k", K) and qe._sel("IMAGE", preds), 5),
                "planner_picked_faster": (None if name != "planner" else
                                          ("filter" in chosen.lower()) == (p50["filter-first"] <= p50["vector-first"])),
            })
        best = min(("filter-first", "vector-first"), key=lambda s: p50[s])
        print(f"{flt:52} sel {sel:7.2%}  FF {p50['filter-first']:7.2f} ms  VF {p50['vector-first']:7.2f} ms "
              f"(recall {np.mean(res['vector-first']['rec']):.3f}, rounds {np.mean(res['vector-first']['rounds']):.1f})"
              f"  planner -> {rows[-1]['plan']} {'OK' if rows[-1]['planner_picked_faster'] else 'MISS'} (faster: {best})",
              flush=True)
    os.makedirs("results", exist_ok=True)
    with open("results/hybrid_bench.json", "w") as f:
        json.dump({"queries_per_filter": N_Q, "k": K, "rows": rows}, f, indent=2)
    with open("results/hybrid_bench.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
