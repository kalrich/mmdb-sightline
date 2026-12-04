"""Unit tests for the storage layer (no datasets needed).  Run: python -m pytest -q"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mmdb.storage.catalog import Catalog, decode_inline, encode_inline  # noqa: E402
from mmdb.storage.pages import PAGE_SIZE, HeapFile, Page  # noqa: E402
from mmdb.storage.vectors import VectorStore  # noqa: E402


def test_page_insert_read_delete():
    p = Page(0)
    a, b = p.insert(b"hello"), p.insert(b"world!")
    assert p.read(a) == b"hello" and p.read(b) == b"world!"
    p.delete(a)
    assert p.read(a) is None
    assert [s for s, _ in p.records()] == [b]


def test_page_full():
    p = Page(0)
    with pytest.raises(ValueError):
        p.insert(b"x" * PAGE_SIZE)


def test_heap_spans_pages_and_persists(tmp_path):
    path = str(tmp_path / "h.heap")
    h = HeapFile(path, buffer_pages=2)            # tiny pool forces evictions
    rids = [h.insert(f"rec{i:05d}".encode() * 50) for i in range(500)]
    assert h.n_pages() > 2
    h.delete(rids[10])
    h.close()
    h2 = HeapFile(path, buffer_pages=4)
    got = dict(h2.scan())
    assert len(got) == 499 and rids[10] not in got
    assert h2.read(rids[123]) == b"rec00123" * 50
    h2.stats.reset(); h2.pool.clear()
    h2.read(rids[0])
    assert h2.stats.page_accesses == 1 and h2.stats.disk_reads == 1


def test_scan_counts_every_page(tmp_path):
    h = HeapFile(str(tmp_path / "h.heap"))
    for i in range(1000):
        h.insert(b"x" * 300)
    h.pool.clear(); h.stats.reset()
    list(h.scan())
    assert h.stats.page_accesses == h.n_pages()


def test_catalog_roundtrip(tmp_path):
    c = Catalog(str(tmp_path))
    vec = np.arange(104, dtype=np.float32)
    rid = c.insert({"media_type": "AUDIO", "location": "inline", "size": 416,
                    "capture_time": "2026-01-01T00:00:00", "emb": ["audio", 0],
                    "inline_payload": encode_inline(vec)})
    c.close()
    c2 = Catalog(str(tmp_path))
    r = c2.get_rid(rid)
    assert r["object_id"] == 1 and np.array_equal(decode_inline(r["inline_payload"]), vec)
    with pytest.raises(ValueError):
        c2.insert({"media_type": "IMAGE"})


def test_vector_store(tmp_path):
    vs = VectorStore(str(tmp_path))
    vs.write_collection("v", np.random.rand(50, 8), np.arange(100, 150))
    col = vs.get("v")
    assert np.allclose(np.linalg.norm(col.vectors, axis=1), 1, atol=1e-5)
    col.mark_deleted(105)
    assert not col.live[5] and col.live.sum() == 49


def test_distinct_pages_vs_requests(tmp_path):
    """Reading 3 records from one page is 3 page requests but 1 distinct page."""
    from mmdb.storage.pages import HeapFile
    h = HeapFile(str(tmp_path / "t.heap"), buffer_pages=4)
    rids = [h.insert(b"x" * 100) for _ in range(3)]
    assert len({r[0] for r in rids}) == 1
    h.stats.reset()
    for r in rids:
        h.read(r)
    assert h.stats.page_accesses == 3 and h.stats.distinct_pages == 1
    assert "touched" not in h.stats.snapshot() and h.stats.snapshot()["distinct_pages"] == 1
    h.stats.reset()
    assert h.stats.distinct_pages == 0


def test_buffer_pool_too_small_rereads(tmp_path):
    """With a 2-page pool, cycling over 3 pages evicts and re-reads: disk reads > distinct pages."""
    from mmdb.storage.pages import HeapFile
    h = HeapFile(str(tmp_path / "t.heap"), buffer_pages=2)
    rids = [h.insert(b"y" * 5000) for _ in range(3)]          # one record per page
    h.flush()
    h.pool.clear()
    h.stats.reset()
    for _ in range(2):
        for r in rids:
            h.read(r)
    assert h.stats.distinct_pages == 3 and h.stats.disk_reads > 3
