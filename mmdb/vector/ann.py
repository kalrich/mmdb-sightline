"""Approximate nearest-neighbour (ANN) indexes, integrated from FAISS.

We use the FAISS library for the ANN data structures themselves (allowed by
spec §6) and own everything around them: which rows go in, how FAISS ids map
back to collection rows and object ids, persistence next to the vector files,
how deletes are honoured, which search parameters are used, and measurement.

Two structures, both with inner product (= cosine on normalised vectors):

* HNSW (IndexHNSWFlat): a layered proximity graph. Build parameter M = links
  per node, efConstruction = build-time beam width. Search parameter efSearch
  = beam width: higher -> more nodes visited -> higher recall, more latency.
  Memory: the raw vectors + about M*2*4 bytes of links per vector.

* IVF-Flat (IndexIVFFlat): k-means splits the space into `nlist` cells; each
  vector is stored in the list of its nearest centroid. Search parameter
  nprobe = number of cells scanned: candidates ~ nprobe/nlist * N. Needs a
  training pass (k-means). Memory: raw vectors + nlist centroids.

Row mapping: FAISS id i  <->  collection row `self.rows[i]` (only rows that
were live at build time are added). Rows deleted after the build are filtered
out of results; the index asks FAISS for extra neighbours (oversampling) to
make up for them, and a rebuild compacts them away.
"""
from __future__ import annotations

import json
import os
import time

import faiss
import numpy as np

from .exact import VecResult


def _stats_reset(kind: str) -> None:
    (faiss.cvar.hnsw_stats if kind == "hnsw" else faiss.cvar.indexIVF_stats).reset()


def _stats_ndis(kind: str) -> int:
    return int((faiss.cvar.hnsw_stats if kind == "hnsw" else faiss.cvar.indexIVF_stats).ndis)


class AnnIndex:
    def __init__(self, path: str):
        self.path = path
        with open(path + ".json") as f:
            self.meta = json.load(f)
        self.kind = self.meta["kind"]
        self.index = faiss.read_index(path)
        self.rows = np.load(path + ".rows.npy")
        self.set_params(**self.meta.get("default_search", {}))

    # ------------------------------------------------------------ build
    @staticmethod
    def build(coll, path: str, kind: str, **params) -> "AnnIndex":
        rows = np.flatnonzero(coll.live)
        X = np.ascontiguousarray(coll.vectors[rows], dtype=np.float32)
        n, d = X.shape
        t0 = time.perf_counter()
        if kind == "hnsw":
            M, efc = int(params.get("M", 16)), int(params.get("efConstruction", 200))
            index = faiss.IndexHNSWFlat(d, M, faiss.METRIC_INNER_PRODUCT)
            index.hnsw.efConstruction = efc
            index.add(X)
            build_params = {"M": M, "efConstruction": efc}
            default = {"efSearch": int(params.get("efSearch", 64))}
        elif kind == "ivf":
            # sqrt(N) cells keeps >= ~40 training points per centroid (FAISS's minimum)
            nlist = int(params.get("nlist") or max(1, int(np.sqrt(n))))
            nlist = min(nlist, n)
            quant = faiss.IndexFlatIP(d)
            index = faiss.IndexIVFFlat(quant, d, nlist, faiss.METRIC_INNER_PRODUCT)
            index.train(X)
            index.add(X)
            build_params = {"nlist": nlist}
            default = {"nprobe": int(params.get("nprobe", 8))}
        else:
            raise ValueError(f"unknown ANN kind {kind!r}")
        build_s = time.perf_counter() - t0
        faiss.write_index(index, path)
        np.save(path + ".rows.npy", rows)
        meta = {"kind": kind, "collection": coll.name, "n": int(n), "dim": int(d),
                "build": build_params, "default_search": default,
                "build_s": round(build_s, 3), "size_bytes": os.path.getsize(path)}
        with open(path + ".json", "w") as f:
            json.dump(meta, f, indent=2)
        return AnnIndex(path)

    # ------------------------------------------------------------ search
    def set_params(self, efSearch: int | None = None, nprobe: int | None = None) -> None:
        if efSearch is not None and self.kind == "hnsw":
            self.index.hnsw.efSearch = int(efSearch)
        if nprobe is not None and self.kind == "ivf":
            self.index.nprobe = int(nprobe)

    def params(self) -> dict:
        return ({"efSearch": self.index.hnsw.efSearch} if self.kind == "hnsw"
                else {"nprobe": self.index.nprobe})

    def search(self, coll, q: np.ndarray, k: int, exclude_rows=None) -> VecResult:
        """Top-k live rows. Deleted / excluded rows are dropped after the search,
        so we ask FAISS for k + (#dead + #excluded) neighbours."""
        n_dead = int((~coll.live[self.rows]).sum())
        excl = set() if exclude_rows is None else set(int(r) for r in exclude_rows)
        kk = min(len(self.rows), k + n_dead + len(excl))
        if self.kind == "hnsw" and kk > self.index.hnsw.efSearch:
            # FAISS returns at most efSearch neighbours per query
            self.index.hnsw.efSearch, restore = kk, self.index.hnsw.efSearch
        else:
            restore = None
        _stats_reset(self.kind)
        D, I = self.index.search(np.asarray(q, np.float32).reshape(1, -1), kk)
        ndis = _stats_ndis(self.kind)
        if restore is not None:
            self.index.hnsw.efSearch = restore
        ids = I[0][I[0] >= 0]
        rows = self.rows[ids]
        scores = D[0][: len(ids)]
        keep = coll.live[rows] & np.array([r not in excl for r in rows.tolist()], dtype=bool)
        rows, scores = rows[keep][:k], scores[keep][:k]
        return VecResult(rows, scores, ndis, self.kind, self.params())

    def size_bytes(self) -> int:
        return os.path.getsize(self.path)
