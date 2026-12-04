"""Metadata catalog: one record per media object, stored in a HeapFile.

Record format: compact JSON. Every record has the required fields

    object_id, media_type, location, size, capture_time, emb

plus modality-specific attributes (scene, camera, tags, duration, ...).
`emb` is a reference [collection, row] into the VectorStore -- embeddings are
NOT stored in the record, so a metadata scan never has to read vector bytes.

Small payloads (the 104 MFCC values of a scene audio clip, ~0.5 KB) may be
stored inline under `inline_payload` (base64 float32) and have
location == "inline". Large payloads (PNG / WAV) live in the media store and
`location` is a path relative to its root.

The catalog itself knows nothing about indexes. Lookup by object_id here is
a full scan; the traditional indexes (built separately) map keys -> RIDs and
call `get_rid` instead.
"""
from __future__ import annotations

import base64
import json
import os

import numpy as np

from .pages import HeapFile

REQUIRED = ("object_id", "media_type", "location", "size", "capture_time", "emb")


def encode_inline(vec: np.ndarray) -> str:
    return base64.b64encode(np.asarray(vec, dtype="<f4").tobytes()).decode("ascii")


def decode_inline(s: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(s), dtype="<f4")


class Catalog:
    def __init__(self, root: str, buffer_pages: int = 256):
        os.makedirs(root, exist_ok=True)
        self.root = root
        self.heap = HeapFile(os.path.join(root, "catalog.heap"), buffer_pages)
        self.meta_path = os.path.join(root, "catalog_meta.json")
        if os.path.exists(self.meta_path):
            with open(self.meta_path) as f:
                self.meta = json.load(f)
        else:
            self.meta = {"next_object_id": 1, "live": 0, "deleted": 0}

    @property
    def stats(self):
        return self.heap.stats

    # ---- writes -------------------------------------------------------
    def insert(self, rec: dict) -> tuple[int, int]:
        rec = dict(rec)
        if "object_id" not in rec:
            rec["object_id"] = self.meta["next_object_id"]
        self.meta["next_object_id"] = max(self.meta["next_object_id"], rec["object_id"] + 1)
        missing = [k for k in REQUIRED if k not in rec]
        if missing:
            raise ValueError(f"record missing required fields {missing}")
        data = json.dumps(rec, separators=(",", ":")).encode()
        rid = self.heap.insert(data)
        self.meta["live"] += 1
        return rid

    def delete(self, rid: tuple[int, int]) -> None:
        """Tombstone the record. Embedding row and media file are left in place
        and reclaimed by a later compaction; the vector store is told separately
        (so vector scans skip the row)."""
        self.heap.delete(rid)
        self.meta["live"] -= 1
        self.meta["deleted"] += 1

    # ---- reads --------------------------------------------------------
    def get_rid(self, rid: tuple[int, int]) -> dict | None:
        data = self.heap.read(rid)
        return None if data is None else json.loads(data)

    def fetch_rids(self, rids):
        """Yield (rid, record) for many RIDs. RIDs are sorted by page first so each
        catalog page is read at most once (an index-driven 'bitmap heap scan').
        A generator, so a caller that stops early (LIMIT) stops fetching."""
        for rid in sorted(set(map(tuple, rids))):
            data = self.heap.read(rid)
            if data is not None:
                yield rid, json.loads(data)

    def scan(self):
        """Full catalog scan: yields (rid, record)."""
        for rid, data in self.heap.scan():
            yield rid, json.loads(data)

    def get_by_scan(self, object_id: int):
        for rid, rec in self.scan():
            if rec["object_id"] == object_id:
                return rid, rec
        return None, None

    # ---- housekeeping -------------------------------------------------
    def n_pages(self) -> int:
        return self.heap.n_pages()

    def size_bytes(self) -> int:
        self.heap.flush()
        return os.path.getsize(self.heap.pool.path)

    def flush(self) -> None:
        self.heap.flush()
        with open(self.meta_path, "w") as f:
            json.dump(self.meta, f, indent=2)

    def close(self) -> None:
        self.flush()
        self.heap.close()
