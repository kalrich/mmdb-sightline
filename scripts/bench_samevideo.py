"""Near-duplicate frames: similarity results with and without the query's own video (DESIGN_NOTES, known issue).

Consecutive frames of one video are near-duplicates, so an image's nearest
neighbours mostly come from its own video. That makes Recall@10 against exact
search look easy and says little about finding *other* similar scenes. For 200
random query images (image collection, k = 10):
  * same-video share  fraction of the exact top-10 that comes from the query's own video
  * P@10 scene        fraction of the top-10 with the query's scene label
  * Recall@10         HNSW (efSearch 64) vs exact, both computed the same way
  * vectors compared  HNSW distance computations
measured twice: all images, and excluding every frame of the query's video
(the HNSW search is asked for k + |excluded| neighbours, then filtered).

    python scripts/bench_samevideo.py   # -> results/samevideo_bench.{json,csv}
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import csv  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import faiss  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mmdb.db import Database  # noqa: E402
from mmdb.query.engine import QueryEngine  # noqa: E402
from mmdb.vector.exact import exact_search  # noqa: E402

faiss.omp_set_num_threads(1)
N_Q, K = 200, 10


def main() -> None:
    db = Database.open()
    qe = QueryEngine(db)
    col = db.vectors.get("image")
    ann = qe.vec.ann[("image", "hnsw")]
    ann.set_params(efSearch=64)
    V = np.asarray(col.vectors)
    video = np.empty(len(col.oid), dtype=object)
    scene = np.empty(len(col.oid), dtype=object)
    for _, r in db.catalog.scan():
        if r["media_type"] == "IMAGE":
            video[r["emb"][1]] = r["source_video"]
            scene[r["emb"][1]] = r["scene"]
    rows_of_video = {}
    for i, v in enumerate(video):
        rows_of_video.setdefault(v, []).append(i)
    rng = np.random.default_rng(11)
    qrows = rng.choice(len(col.oid), N_Q, replace=False)
    out = []
    for mode in ("all images", "excluding the query's video"):
        same, p_scene, rec, comp, lat = [], [], [], [], []
        for qr in qrows:
            q = V[qr]
            excl = rows_of_video[video[qr]] if mode.startswith("excl") else [int(qr)]
            ex = exact_search(col, q, K, exclude_rows=excl)
            t = time.perf_counter()
            hn = ann.search(col, q, K, exclude_rows=excl)
            lat.append((time.perf_counter() - t) * 1000)
            truth = set(ex.rows.tolist())
            same.append(np.mean([video[r] == video[qr] for r in ex.rows]))
            p_scene.append(np.mean([scene[r] == scene[qr] for r in ex.rows]))
            rec.append(len(truth & set(hn.rows.tolist())) / K)
            comp.append(hn.candidates)
        row = {"mode": mode, "queries": N_Q,
               "same_video_share_top10": round(float(np.mean(same)), 3),
               "P@10_same_scene_exact": round(float(np.mean(p_scene)), 3),
               "hnsw_recall@10": round(float(np.mean(rec)), 4), "hnsw_min_recall": round(float(np.min(rec)), 2),
               "hnsw_vectors_compared": int(np.mean(comp)), "hnsw_p50_ms": round(float(np.median(lat)), 3),
               "excluded_rows_avg": int(np.mean([len(rows_of_video[video[r]]) for r in qrows])) if mode.startswith("excl") else 1}
        out.append(row)
        print(row, flush=True)
    os.makedirs("results", exist_ok=True)
    with open("results/samevideo_bench.json", "w") as f:
        json.dump({"k": K, "queries": N_Q, "efSearch": 64, "rows": out}, f, indent=2)
    with open("results/samevideo_bench.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)


if __name__ == "__main__":
    main()
