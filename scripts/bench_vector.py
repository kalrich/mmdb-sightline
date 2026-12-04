"""Exact vs approximate vector search (spec §6, §9, §12).

Three experiments, results in results/vector_*.{json,csv}:

  A. configs   -- on the real image and audio collections: exact scan vs HNSW
                  (several efSearch) vs IVF-Flat (several nprobe). p50/p95
                  latency, Recall@10 against exact, candidates examined,
                  index size, build time.
  B. scaling   -- exact vs HNSW vs IVF as N grows (real image vectors plus
                  synthetic jittered copies, allowed by spec §10).
  C. granularity -- ESC-50 as 2,000 whole-clip vectors vs ~9,000 one-second
                  segment vectors: size, latency, and category precision@10.

All searches run single-threaded, one query at a time, so latencies compare
algorithms rather than parallelism. Queries are database objects; the query
object itself is excluded from both the ground truth and the ANN results.

    python scripts/bench_vector.py            # all experiments (~10 min)
    python scripts/bench_vector.py A          # just one
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import csv  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402

import faiss  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mmdb.db import Database  # noqa: E402
from mmdb.storage.vectors import VectorStore, l2_normalize  # noqa: E402
from mmdb.vector.ann import AnnIndex  # noqa: E402
from mmdb.vector.exact import exact_search  # noqa: E402

faiss.omp_set_num_threads(1)
K = 10
N_QUERIES = 200
HNSW_EF = [10, 16, 32, 64, 128, 256]
IVF_NPROBE = [1, 2, 4, 8, 16, 32]
OUT = "results"


def pct(xs, p):
    return round(float(np.percentile(xs, p)), 4)


def run_config(coll, queries, truth, fn):
    lat, rec, cand = [], [], []
    for qi, row in enumerate(queries):
        q = np.asarray(coll.vectors[row])
        t = time.perf_counter()
        res = fn(q, row)
        lat.append((time.perf_counter() - t) * 1000)
        rec.append(len(set(res.rows.tolist()) & truth[qi]) / K)
        cand.append(res.candidates)
    return {"p50_ms": pct(lat, 50), "p95_ms": pct(lat, 95), "recall@10": round(float(np.mean(rec)), 4),
            "min_recall": round(float(np.min(rec)), 2), "candidates": int(np.mean(cand))}


def sweep(coll, idx_dir, rng, label, n_queries=N_QUERIES, hnsw_ef=HNSW_EF, ivf_np=IVF_NPROBE, extra=None):
    queries = rng.choice(np.flatnonzero(coll.live), n_queries, replace=False)
    truth = [set(exact_search(coll, coll.vectors[r], K, exclude_rows=[r]).rows.tolist()) for r in queries]
    rows = []
    exact_bytes = len(coll) * coll.dim * 4
    r = run_config(coll, queries, truth, lambda q, row: exact_search(coll, q, K, exclude_rows=[row]))
    rows.append({"collection": label, "method": "exact scan", "params": "-", **r,
                 "index_MB": round(exact_bytes / 1e6, 2), "build_s": 0.0, **(extra or {})})
    for kind, grid, pname in (("hnsw", hnsw_ef, "efSearch"), ("ivf", ivf_np, "nprobe")):
        path = os.path.join(idx_dir, f"{label}.{kind}.faiss")
        idx = AnnIndex.build(coll, path, kind, **({"M": 16, "efConstruction": 200} if kind == "hnsw" else {}))
        bp = idx.meta["build"]
        for v in grid:
            idx.set_params(**{pname: v})
            r = run_config(coll, queries, truth, lambda q, row: idx.search(coll, q, K, exclude_rows=[row]))
            rows.append({"collection": label, "method": kind.upper() if kind == "hnsw" else "IVF-Flat",
                         "params": f"{', '.join(f'{a}={b}' for a, b in bp.items())}; {pname}={v}", **r,
                         "index_MB": round(idx.size_bytes() / 1e6, 2), "build_s": idx.meta["build_s"],
                         **(extra or {})})
    return rows


def save(name, rows, meta=None):
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/{name}.json", "w") as f:
        json.dump({"meta": meta or {}, "rows": rows}, f, indent=2)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(f"{OUT}/{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def show(rows, cols):
    print(" | ".join(f"{c:>12}" if i else f"{c:<44}" for i, c in enumerate(cols)))
    for r in rows:
        first = f"{r.get('collection', '')} {r['method']} {r.get('params', '')}"[:44]
        print(" | ".join([f"{first:<44}"] + [f"{r[c]:>12}" for c in cols[1:]]))
    print()


# ---------------------------------------------------------------------------- A
def exp_configs(db, tmp):
    rng = np.random.default_rng(0)
    rows = []
    for name in ("image", "audio"):
        rows += sweep(db.vectors.get(name), tmp, rng, name)
    save("vector_configs", rows, {"k": K, "queries": N_QUERIES, "threads": 1})
    print("== A. exact vs ANN on real collections")
    show(rows, ["config", "p50_ms", "p95_ms", "recall@10", "candidates", "index_MB", "build_s"])


# ---------------------------------------------------------------------------- B
def exp_scaling(db, tmp, sizes=(17252, 50_000, 100_000, 200_000, 400_000), noise=0.15):
    base = np.asarray(db.vectors.get("image").vectors)
    rng = np.random.default_rng(1)
    rows = []
    for n in sizes:
        extra = n - len(base)
        if extra > 0:   # jittered copies of real vectors keep the real cluster structure
            src = base[rng.integers(0, len(base), extra)]
            syn = l2_normalize(src + noise * rng.standard_normal(src.shape).astype(np.float32) / np.sqrt(base.shape[1]))
            X = np.concatenate([base, syn])
        else:
            X = base[:n]
        d = os.path.join(tmp, f"scale_{n}")
        os.makedirs(d, exist_ok=True)
        vs = VectorStore(d)
        vs.write_collection("v", X, np.arange(len(X)))
        coll = vs.get("v")
        t0 = time.perf_counter()
        r = sweep(coll, d, rng, f"N={n}", n_queries=100, hnsw_ef=[64], ivf_np=[8, 32],
                  extra={"N": n, "synthetic": max(0, extra)})
        rows += r
        print(f"  N={n:,} done in {time.perf_counter() - t0:.0f}s", flush=True)
        shutil.rmtree(d)
    save("vector_scaling", rows, {"noise": noise, "k": K, "queries": 100, "threads": 1})
    print("== B. scaling (image vectors + synthetic jittered copies)")
    show(rows, ["config", "p50_ms", "p95_ms", "recall@10", "candidates", "index_MB", "build_s"])


# ---------------------------------------------------------------------------- C
def exp_granularity(db):
    """Whole-clip vs segment vectors for ESC-50 (spec §9)."""
    audio, seg = db.vectors.get("audio"), db.vectors.get("audio_seg")
    esc_oids = np.unique(seg.oid)
    esc_rows = np.flatnonzero(np.isin(audio.oid, esc_oids))
    cat = {}
    for _, rec in db.catalog.scan():
        if rec.get("dataset") == "esc50":
            cat[rec["object_id"]] = (rec["category"], rec["major_category"])
    rng = np.random.default_rng(2)
    qrows = rng.choice(esc_rows, 300, replace=False)
    out = {}
    # query = whole clip (its global vector) or one random 1-second segment of it
    modes = [("clip query", "whole-clip vectors"), ("clip query", "segment vectors"),
             ("1-s query", "whole-clip vectors"), ("1-s query", "segment vectors")]
    for qmode, imode in modes:
        mode = f"{qmode} -> {imode}"
        lat, p_cat, p_maj, cands = [], [], [], []
        qrng = np.random.default_rng(3)
        for r in qrows:
            qoid = int(audio.oid[r])
            if qmode == "clip query":
                q = np.asarray(audio.vectors[r])
            else:
                q = np.asarray(seg.vectors[qrng.choice(np.flatnonzero(seg.oid == qoid))])
            t = time.perf_counter()
            if imode.startswith("whole"):
                res = exact_search(audio, q, K, rows=esc_rows, exclude_rows=[r])
                oids = audio.oid[res.rows].tolist()
            else:
                res = exact_search(seg, q, K * 5, exclude_rows=np.flatnonzero(seg.oid == qoid))
                oids = list(dict.fromkeys(seg.oid[res.rows].tolist()))[:K]
            lat.append((time.perf_counter() - t) * 1000)
            cands.append(res.candidates)
            p_cat.append(np.mean([cat[o][0] == cat[qoid][0] for o in oids]))
            p_maj.append(np.mean([cat[o][1] == cat[qoid][1] for o in oids]))
        n_vec = len(esc_rows) if imode.startswith("whole") else len(seg)
        out[mode] = {"method": mode, "vectors": n_vec, "vector_MB": round(n_vec * audio.dim * 4 / 1e6, 2),
                     "p50_ms": pct(lat, 50), "p95_ms": pct(lat, 95), "candidates": int(np.mean(cands)),
                     "P@10 category": round(float(np.mean(p_cat)), 3),
                     "P@10 major": round(float(np.mean(p_maj)), 3)}
    rows = list(out.values())
    save("vector_granularity", rows, {"queries": 300, "k": K, "chance_category": 0.02, "chance_major": 0.2})
    print("== C. ESC-50 granularity")
    show(rows, ["config", "vectors", "vector_MB", "p50_ms", "candidates", "P@10 category", "P@10 major"])


def main() -> None:
    which = sys.argv[1] if len(sys.argv) > 1 else "ABC"
    db = Database.open()
    tmp = tempfile.mkdtemp(prefix="mmdb_bench_")
    try:
        if "A" in which:
            exp_configs(db, tmp)
        if "C" in which:
            exp_granularity(db)
        if "B" in which:
            exp_scaling(db, tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
