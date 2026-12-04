"""Exact and ANN vector search tests (synthetic data, no datasets needed)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mmdb.storage.vectors import VectorStore  # noqa: E402
from mmdb.vector.ann import AnnIndex  # noqa: E402
from mmdb.vector.exact import exact_search  # noqa: E402


@pytest.fixture
def coll(tmp_path):
    rng = np.random.default_rng(0)
    centers = rng.standard_normal((20, 32))
    X = centers[rng.integers(0, 20, 3000)] + 0.3 * rng.standard_normal((3000, 32))
    vs = VectorStore(str(tmp_path))
    vs.write_collection("v", X, np.arange(1000, 4000))
    return vs.get("v")


def brute(coll, q, k, rows=None, exclude=()):
    V = np.asarray(coll.vectors)
    cand = np.arange(len(V)) if rows is None else np.asarray(rows)
    cand = [r for r in cand if coll.live[r] and r not in set(exclude)]
    s = V[cand] @ q
    return [cand[i] for i in np.argsort(-s, kind="stable")[:k]]


def test_exact_matches_bruteforce(coll):
    rng = np.random.default_rng(1)
    coll.mark_deleted(1005)
    for _ in range(20):
        q = np.asarray(coll.vectors[rng.integers(0, len(coll))])
        sub = rng.choice(len(coll), 400, replace=False)
        for rows in (None, sub):
            res = exact_search(coll, q, 10, rows=rows, exclude_rows=[7])
            exp = brute(coll, q, 10, rows, exclude=[7])
            V = np.asarray(coll.vectors)
            # same top-k up to float ties: compare the similarity scores, not row order
            assert np.allclose(V[res.rows] @ q, V[exp] @ q, atol=1e-5)
            assert np.allclose(res.scores, V[res.rows] @ q, atol=1e-5)
            assert 5 not in res.rows.tolist()                     # deleted row (oid 1005)
            assert np.all(np.diff(res.scores) <= 1e-6)
    assert exact_search(coll, q, 10).candidates == len(coll)
    assert exact_search(coll, q, 10, rows=sub).candidates == len(sub) - int(5 in sub)


@pytest.mark.parametrize("kind,params,search", [("hnsw", {"M": 16}, {"efSearch": 64}),
                                                ("ivf", {"nlist": 40}, {"nprobe": 10})])
def test_ann_recall_live_and_persistence(coll, tmp_path, kind, params, search):
    path = str(tmp_path / f"v.{kind}.faiss")
    idx = AnnIndex.build(coll, path, kind, **params)
    idx.set_params(**search)
    rng = np.random.default_rng(2)
    qs = rng.integers(0, len(coll), 50)
    rec = []
    for r in qs:
        q = np.asarray(coll.vectors[r])
        got = idx.search(coll, q, 10, exclude_rows=[r])
        assert r not in got.rows.tolist() and len(got.rows) == 10
        assert 0 < got.candidates
        rec.append(len(set(got.rows.tolist()) & set(brute(coll, q, 10, exclude=[r]))) / 10)
    assert np.mean(rec) > 0.9
    # deletes after build are filtered out
    victim = int(idx.search(coll, np.asarray(coll.vectors[qs[0]]), 1).rows[0])
    coll.mark_deleted(int(coll.oid[victim]))
    assert victim not in idx.search(coll, np.asarray(coll.vectors[qs[0]]), 10).rows.tolist()
    # reopen from disk
    idx2 = AnnIndex(path)
    assert idx2.meta["n"] == len(coll) and idx2.meta["kind"] == kind
