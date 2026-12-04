"""Vector access method: one entry point for exact and ANN search.

    eng = VectorEngine(db)
    q = eng.query_vector("image", 513)                 # object id -> its stored embedding
    q = eng.query_vector("image", "query.jpg")         # file -> embedded with the collection's embedder
    q = eng.query_vector("audio", "data/ESC-50/audio/1-100032-A-0.wav")
    res = eng.search("image", q, k=10, method="hnsw", params={"efSearch": 64})
    res = eng.search("image", q, k=10, method="exact", rows=candidate_rows)   # filter-first

Segment collections (audio_seg) return *objects*: segment hits are mapped to
their parent object and aggregated by max score, so one 5-second clip with
three matching seconds appears once (with the best second recorded).
"""
from __future__ import annotations

import os

import numpy as np

from ..embed import audio as aud
from ..storage.vectors import l2_normalize
from .ann import AnnIndex
from .exact import VecResult, exact_search

SEG_OVERSAMPLE = 5   # segment hits fetched per requested object


class VectorEngine:
    def __init__(self, db):
        self.db = db
        self.vs = db.vectors
        self.root = os.path.join(db.cfg["db"]["path"], "ann")
        self.ann: dict[tuple[str, str], AnnIndex] = {}
        if os.path.isdir(self.root):
            for f in sorted(os.listdir(self.root)):
                if f.endswith(".faiss"):
                    coll, kind, _ = f.split(".")
                    self.ann[(coll, kind)] = AnnIndex(os.path.join(self.root, f))

    def ann_path(self, coll: str, kind: str) -> str:
        return os.path.join(self.root, f"{coll}.{kind}.faiss")

    def build_ann(self, coll: str, kind: str, **params) -> AnnIndex:
        os.makedirs(self.root, exist_ok=True)
        idx = AnnIndex.build(self.vs.get(coll), self.ann_path(coll, kind), kind, **params)
        self.ann[(coll, kind)] = idx
        return idx

    # ------------------------------------------------------------ query vectors
    def query_vector(self, coll: str, spec) -> np.ndarray:
        """spec: object id (int), media file path (str), or a raw vector (list/array)."""
        c = self.vs.get(coll)
        if isinstance(spec, (list, tuple, np.ndarray)) and not isinstance(spec, str):
            v = np.asarray(spec, np.float32)
            if v.shape != (c.dim,):
                raise ValueError(f"vector has dim {v.shape}, collection {coll} needs {c.dim}")
            return l2_normalize(v)
        if isinstance(spec, (int, np.integer)) or (isinstance(spec, str) and spec.isdigit()):
            _, rec = self.db.get(int(spec))
            if rec is None:
                raise KeyError(f"object {spec} not found")
            ecoll, row = rec["emb"]
            return np.asarray(self.vs.get(ecoll).vectors[row])
        path = os.path.expanduser(str(spec))
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        ext = os.path.splitext(path)[1].lower()
        if ext in (".png", ".jpg", ".jpeg", ".bmp", ".webp"):
            from ..embed.image import get_image_embedder
            emb = get_image_embedder(self.vs.get("image").meta["embedder"])
            return l2_normalize(emb.embed_paths([path])[0])
        if ext in (".wav", ".flac", ".ogg", ".mp3"):
            z = self.vs.get("audio").meta["zscore"]["esc50"]
            feats, _, _, _ = aud.wav_segments(path, float(self.db.cfg["embedding"]["audio_segment_sec"]))
            segs = l2_normalize(aud.standardize(feats, np.array(z["mean"]), np.array(z["std"]))[0])
            return l2_normalize(segs.mean(0))
        raise ValueError(f"cannot embed {path}")

    # ------------------------------------------------------------ search
    def search(self, coll: str, q: np.ndarray, k: int = 10, method: str = "exact",
               rows: np.ndarray | None = None, exclude_rows=None, params: dict | None = None) -> VecResult:
        c = self.vs.get(coll)
        if method == "exact":
            return exact_search(c, q, k, rows=rows, exclude_rows=exclude_rows)
        if rows is not None:
            raise ValueError("ANN search does not take a candidate subset; filter its output instead")
        idx = self.ann.get((coll, method))
        if idx is None:
            raise KeyError(f"no {method} index on {coll}; run scripts/build_ann.py")
        if params:
            old = idx.params()
            idx.set_params(**params)
            try:
                return idx.search(c, q, k, exclude_rows)
            finally:
                idx.set_params(**old)
        return idx.search(c, q, k, exclude_rows)

    def search_objects(self, coll: str, q: np.ndarray, k: int = 10, method: str = "exact",
                       rows=None, exclude_oids=None, params=None):
        """Like search() but returns [(object_id, score, info)], collapsing segments to objects."""
        c = self.vs.get(coll)
        excl_rows = None
        if exclude_oids:
            excl_rows = np.flatnonzero(np.isin(c.oid, list(exclude_oids)))
        is_seg = c.start is not None
        res = self.search(coll, q, k * SEG_OVERSAMPLE if is_seg else k, method, rows, excl_rows, params)
        out, seen = [], set()
        for r, s in zip(res.rows.tolist(), res.scores.tolist()):
            oid = int(c.oid[r])
            if oid in seen:
                continue
            seen.add(oid)
            info = {"row": r}
            if is_seg:
                info["best_segment_start"] = float(c.start[r])
            out.append((oid, float(s), info))
            if len(out) == k:
                break
        return out, res
