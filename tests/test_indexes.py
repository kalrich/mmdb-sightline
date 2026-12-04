"""Randomised tests: B+ tree and hash index must agree with brute force."""
import os
import random
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mmdb.index.btree import BPlusTree  # noqa: E402
from mmdb.index.hashindex import HashIndex, key_hash  # noqa: E402
from mmdb.index.manager import encode_key  # noqa: E402


@pytest.mark.parametrize("leaf_cap,int_cap,n,fill", [(4, 3, 400, 0.9), (5, 4, 1500, 1.0),
                                                       (584, 454, 30000, 0.9), (3, 3, 0, 0.9)])
def test_btree_matches_bruteforce(tmp_path, leaf_cap, int_cap, n, fill):
    rng, rnd = np.random.default_rng(1), random.Random(1)
    path = str(tmp_path / "t.bt")
    t = BPlusTree(path, buffer_pages=8, leaf_cap=leaf_cap, int_cap=int_cap)
    keys = rng.integers(0, 200, n)
    rids = np.stack([np.arange(n) // 7, np.arange(n) % 7], 1)
    t.bulk_load(keys, rids, fill)
    t.check()
    ref = [(int(k), int(r[0]), int(r[1])) for k, r in zip(keys, rids)]
    for i in range(2000):                                  # mixed inserts / deletes
        if rnd.random() < 0.6 or not ref:
            e = (int(rng.integers(-50, 250)), 100000 + i, i % 60000)
            t.insert(e[0], e[1:]); ref.append(e)
        else:
            e = ref.pop(rnd.randrange(len(ref)))
            assert t.delete(e[0], e[1:])
    t.check()
    assert not t.delete(10**9, (1, 1))
    for _ in range(150):
        a, b = sorted(rng.integers(-60, 260, 2).tolist())
        li, hi = rnd.choice([True, False]), rnd.choice([True, False])
        exp = sorted((p, s) for k, p, s in ref
                     if (k >= a if li else k > a) and (k <= b if hi else k < b))
        assert sorted(t.range(a, b, li, hi)) == exp
    assert sorted(t.range()) == sorted((p, s) for _, p, s in ref)
    t.close()
    t2 = BPlusTree(path)                                    # survives reopen
    t2.check()
    assert sorted(t2.range(10, 20)) == sorted((p, s) for k, p, s in ref if 10 <= k <= 20)


def test_btree_point_lookup_reads_height_pages(tmp_path):
    t = BPlusTree(str(tmp_path / "t.bt"))
    n = 50000
    t.bulk_load(np.arange(n), np.stack([np.arange(n), np.zeros(n, int)], 1))
    t.pool.clear(); t.stats.reset()
    assert t.search(1234) == [(1234, 0)]
    assert t.stats.page_accesses == t.meta["height"]


@pytest.mark.parametrize("cap", [3, 584])
def test_hash_matches_bruteforce(tmp_path, cap):
    rng, rnd = np.random.default_rng(2), random.Random(2)
    vals = [rnd.choice(["drone", "tripod", "phone"]) if i % 2 else int(rng.integers(0, 300))
            for i in range(3000)]
    rids = np.stack([np.arange(3000) // 9, np.arange(3000) % 9], 1)
    path = str(tmp_path / "h.hx")
    h = HashIndex(path, buffer_pages=4, cap=cap)
    h.bulk_load(np.array([key_hash(v) for v in vals], np.uint64), rids,
                n_distinct=len(set(map(str, vals))))
    ref = {(int(p), int(s)): v for v, (p, s) in zip(vals, rids)}
    for i in range(500):
        if rnd.random() < 0.5:
            rid, v = (10_000 + i, 0), rnd.choice(["drone", "new", 7])
            h.insert(v, rid); ref[rid] = v
        else:
            rid = rnd.choice(list(ref))
            assert h.delete(ref.pop(rid), rid)
    h.close()
    h = HashIndex(path)
    for v in ["drone", "tripod", "phone", "new", 7, 7.0, 299, "missing"]:
        exp = sorted(r for r, x in ref.items() if key_hash(x) == key_hash(v))
        assert sorted(h.lookup(v)) == exp
    assert h.meta["n_entries"] == len(ref)


def test_encode_key_orders_time_and_float():
    assert encode_key("2025-01-01T00:00:00", "time") < encode_key("2025-01-01T00:00:01", "time")
    assert encode_key(0.5, "float") < encode_key(1.0, "float") < encode_key(30, "float")
    assert key_hash(5) == key_hash(5.0) != key_hash("5")


def test_database_keeps_indexes_consistent(tmp_path):
    from mmdb.db import Database
    from mmdb.storage.catalog import Catalog
    from mmdb.storage.vectors import VectorStore
    root = str(tmp_path / "db")
    specs = [{"name": "pk", "attr": "object_id", "kind": "hash", "key": "int"},
             {"name": "bt", "attr": "capture_time", "kind": "btree", "key": "time"},
             {"name": "tg", "attr": "tags", "kind": "hash", "key": "str", "multi": True}]
    cat = Catalog(root)
    for i in range(1, 201):
        cat.insert({"object_id": i, "media_type": "IMAGE", "location": "inline", "size": 1,
                    "capture_time": f"2025-01-01T00:{i // 60:02d}:{i % 60:02d}",
                    "tags": ["a"] + (["b"] if i % 3 == 0 else []), "emb": ["image", i - 1]})
    cat.close()
    VectorStore(root + "/vectors").write_collection("image", np.random.rand(200, 4), np.arange(1, 201))
    from mmdb.index.manager import IndexManager
    IndexManager(root + "/indexes", specs).build_all(Catalog(root))
    db = Database({"db": {"path": root, "buffer_pages": 8}, "media_roots": {}, "indexes": specs})
    assert db.get(150)[1]["object_id"] == 150
    assert db.delete(150) and db.get(150) == (None, None)
    rid, rec = db.insert({"media_type": "IMAGE", "location": "inline", "size": 1,
                          "capture_time": "2030-01-01T00:00:00", "tags": ["b"], "emb": ["image", 0]})
    assert rec["object_id"] == 201 and db.get(201)[0] == rid
    assert db.indexes.range("capture_time", "2030-01-01T00:00:00") == [rid]
    assert len(db.indexes.eq("tags", "b")) == 66 - 1 + 1       # 150 removed, 201 added
    assert not db.vectors.get("image").live[149]
