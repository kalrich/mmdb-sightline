"""Disk-based static hash index with overflow chains.

Used for equality predicates (object_id = 513, camera = 'drone',
scene = 'BEACH') and, with multi-valued attributes, as an inverted/tag index
(tags CONTAINS 'vehicle': one entry per tag).

Page layout (8 KB)
------------------
    header  <HHI   n, unused, next_overflow_page     (8 bytes)
    entries n x (h u64, page u32, slot u16)          14 B/entry -> 584 per page

Pages 0..B-1 are the primary buckets; overflow pages are appended at the end
of the file and chained from their bucket.

h is a 64-bit BLAKE2b hash of the normalised key, so the index stores
fixed-size entries regardless of key type. Lookup returns RIDs whose hash
matches. With 64-bit hashes a false match is astronomically unlikely, and the
executor re-checks every predicate on the fetched record anyway.

Choosing B (number of buckets)
------------------------------
B = min(distinct keys, ceil(entries / (584 * 0.75))), at least 1.
* High-cardinality keys (object_id): spread entries so a bucket is ~75% full,
  so a point lookup reads 1 page.
* Low-cardinality keys (camera: 6 values): one bucket per value; the bucket's
  chain *is* that value's posting list, so camera='drone' reads only drone's
  pages instead of the whole catalog.

Alternative considered: extendible or linear hashing, which grow without a
rebuild. Our data is loaded in bulk and rarely changes, so a static table
sized at build time is simpler; heavy inserts would lengthen overflow chains
until a rebuild (`IndexManager.rebuild`).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import struct

import numpy as np

from ..storage.pages import PAGE_SIZE, BufferPool, IOStats

HDR = struct.Struct("<HHI")
ENTRY = np.dtype([("h", "<u8"), ("p", "<u4"), ("s", "<u2")])
CAP = (PAGE_SIZE - HDR.size) // ENTRY.itemsize   # 584
NO_PAGE = 0xFFFFFFFF
TARGET_FILL = 0.75


def key_hash(v) -> int:
    """Stable 64-bit hash; ints/floats/bools/strings normalised so 5 == 5.0."""
    if isinstance(v, bool):
        s = f"b:{int(v)}"
    elif isinstance(v, (int, float, np.integer, np.floating)):
        f = float(v)
        s = f"n:{int(f)}" if f.is_integer() else f"n:{f!r}"
    else:
        s = f"s:{v}"
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little")


class HashIndex:
    def __init__(self, path: str, buffer_pages: int = 64, cap: int | None = None):
        self.path, self.meta_path = path, path + ".json"
        self.stats = IOStats()
        exists = os.path.exists(path) and os.path.exists(self.meta_path)
        self.pool = BufferPool(path, buffer_pages, self.stats)
        if exists:
            with open(self.meta_path) as f:
                self.meta = json.load(f)
        else:
            self.meta = {"buckets": 0, "n_entries": 0, "n_overflow": 0,
                         "cap": min(cap or CAP, CAP)}
        self.cap = self.meta["cap"]

    # ------------------------------------------------------------ page I/O
    def _read(self, pid: int, count: bool = True):
        buf = self.pool.fetch(pid, count).buf
        n, _, nxt = HDR.unpack_from(buf, 0)
        return np.frombuffer(buf, ENTRY, n, HDR.size).copy(), nxt

    def _write(self, pid: int, entries: np.ndarray, nxt: int) -> None:
        page = self.pool.fetch(pid, count=False)
        HDR.pack_into(page.buf, 0, len(entries), 0, nxt)
        b = np.ascontiguousarray(entries, ENTRY).tobytes()
        page.buf[HDR.size:HDR.size + len(b)] = b
        page.dirty = True

    def _new_page(self) -> int:
        page = self.pool.new_page()
        HDR.pack_into(page.buf, 0, 0, 0, NO_PAGE)
        return page.pid

    # ------------------------------------------------------------ build
    def bulk_load(self, hashes: np.ndarray, rids: np.ndarray, n_distinct: int) -> None:
        if self.meta["buckets"]:
            raise RuntimeError("bulk_load needs an empty index")
        n = len(hashes)
        B = max(1, min(n_distinct, math.ceil(n / (self.cap * TARGET_FILL))))
        for _ in range(B):
            self._new_page()
        e = np.zeros(n, ENTRY)
        e["h"], e["p"], e["s"] = hashes, rids[:, 0], rids[:, 1]
        bucket = (e["h"] % np.uint64(B)).astype(np.int64)
        order = np.argsort(bucket, kind="stable")
        e, bucket = e[order], bucket[order]
        bounds = np.searchsorted(bucket, np.arange(B + 1))
        n_over = 0
        for b in range(B):
            chunk = e[bounds[b]:bounds[b + 1]]
            pages = [b] + [self._new_page() for _ in range(max(0, math.ceil(len(chunk) / self.cap) - 1))]
            n_over += len(pages) - 1
            for i, pid in enumerate(pages):
                nxt = pages[i + 1] if i + 1 < len(pages) else NO_PAGE
                self._write(pid, chunk[i * self.cap:(i + 1) * self.cap], nxt)
        self.meta.update(buckets=B, n_entries=n, n_overflow=n_over)
        self.flush()

    # ------------------------------------------------------------ operations
    def _bucket(self, h: int) -> int:
        return h % self.meta["buckets"]

    def lookup(self, value) -> list[tuple[int, int]]:
        h = key_hash(value)
        out, pid = [], self._bucket(h)
        while pid != NO_PAGE:
            ents, pid = self._read(pid)
            m = ents[ents["h"] == np.uint64(h)]
            out.extend(zip(m["p"].tolist(), m["s"].tolist()))
        return out

    def insert(self, value, rid) -> None:
        h = key_hash(value)
        e = np.array([(h, rid[0], rid[1])], ENTRY)
        pid = self._bucket(h)
        while True:
            ents, nxt = self._read(pid, count=False)
            if len(ents) < self.cap:
                self._write(pid, np.concatenate([ents, e]), nxt)
                break
            if nxt == NO_PAGE:
                new = self._new_page()
                self._write(pid, ents, new)
                self._write(new, e, NO_PAGE)
                self.meta["n_overflow"] += 1
                break
            pid = nxt
        self.meta["n_entries"] += 1

    def delete(self, value, rid) -> bool:
        h = key_hash(value)
        pid = self._bucket(h)
        while pid != NO_PAGE:
            ents, nxt = self._read(pid, count=False)
            hit = np.flatnonzero((ents["h"] == np.uint64(h)) & (ents["p"] == rid[0]) & (ents["s"] == rid[1]))
            if len(hit):
                self._write(pid, np.delete(ents, hit[0]), nxt)
                self.meta["n_entries"] -= 1
                return True
            pid = nxt
        return False

    # ------------------------------------------------------------ housekeeping
    def chain_lengths(self) -> list[int]:
        out = []
        for b in range(self.meta["buckets"]):
            n, pid = 0, b
            while pid != NO_PAGE:
                _, pid = self._read(pid, count=False)
                n += 1
            out.append(n)
        return out

    def n_pages(self) -> int:
        return self.pool.n_pages()

    def size_bytes(self) -> int:
        return self.n_pages() * PAGE_SIZE

    def flush(self) -> None:
        self.pool.flush()
        with open(self.meta_path, "w") as f:
            json.dump(self.meta, f, indent=2)

    def close(self) -> None:
        self.flush()
        self.pool.close()
