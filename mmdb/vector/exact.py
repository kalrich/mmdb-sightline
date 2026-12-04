"""Exhaustive (exact) vector search -- the baseline and the ground truth.

Rows are L2-normalised, so cosine similarity = dot product. A search is one
matrix-vector product over the collection (or over a candidate subset of rows
for filter-first hybrid plans), then a partial sort for the top k.

Cost is linear in the number of candidates: every candidate is compared.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class VecResult:
    rows: np.ndarray            # collection row ids, best first
    scores: np.ndarray          # cosine similarity
    candidates: int             # vectors compared (distance computations)
    method: str
    extra: dict = field(default_factory=dict)


def topk(scores: np.ndarray, k: int) -> np.ndarray:
    k = min(k, len(scores))
    if k <= 0:
        return np.zeros(0, dtype=np.int64)
    part = np.argpartition(-scores, k - 1)[:k]
    return part[np.argsort(-scores[part], kind="stable")]


def exact_search(coll, q: np.ndarray, k: int, rows: np.ndarray | None = None,
                 exclude_rows=None) -> VecResult:
    """Top-k rows of `coll` by cosine to q.

    rows: optional candidate subset (e.g. rows that passed a metadata filter).
    exclude_rows: rows to drop (e.g. the query object itself).
    Deleted rows (live == False) are never returned.
    """
    q = np.asarray(q, dtype=np.float32)
    V = coll.vectors
    if rows is None:
        scores = V @ q
        cand = len(scores)
        scores = np.where(coll.live, scores, -np.inf)
        idx_rows = None
    else:
        idx_rows = np.asarray(rows, dtype=np.int64)
        idx_rows = idx_rows[coll.live[idx_rows]]
        scores = V[idx_rows] @ q if len(idx_rows) else np.zeros(0, np.float32)
        cand = len(idx_rows)
    if exclude_rows is not None and len(scores):
        ex = np.asarray(list(exclude_rows), dtype=np.int64)
        if idx_rows is None:
            scores[ex] = -np.inf
        else:
            scores[np.isin(idx_rows, ex)] = -np.inf
    top = topk(scores, k)
    top = top[np.isfinite(scores[top])]
    out_rows = top if idx_rows is None else idx_rows[top]
    return VecResult(out_rows, scores[top], cand, "exact")
