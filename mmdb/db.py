"""Database facade: ties the catalog, media store, vector store and indexes
together so inserts and deletes keep every structure consistent.

    from mmdb.db import Database
    db = Database.open()            # uses config.toml
    rid, rec = db.get(513)          # point lookup through the object_id hash index
"""
from __future__ import annotations

import os

from . import config as cfgmod
from .index.manager import IndexManager
from .storage.catalog import Catalog
from .storage.media import MediaStore
from .storage.vectors import VectorStore


class Database:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        root = cfg["db"]["path"]
        self.catalog = Catalog(root, cfg["db"]["buffer_pages"])
        self.media = MediaStore(cfg["media_roots"])
        self.vectors = VectorStore(os.path.join(root, "vectors"))
        self.indexes = IndexManager(os.path.join(root, "indexes"), cfg.get("indexes"),
                                    cfg["db"].get("index_buffer_pages", 64))

    @classmethod
    def open(cls, config_path: str | None = None) -> "Database":
        return cls(cfgmod.load(config_path))

    # ---- reads
    def get(self, object_id: int):
        """Point lookup: hash index on object_id if present, else a full scan."""
        rids = self.indexes.eq("object_id", int(object_id))
        if rids is None:
            return self.catalog.get_by_scan(int(object_id))
        for rid in rids:
            rec = self.catalog.get_rid(rid)
            if rec is not None and rec["object_id"] == int(object_id):
                return rid, rec
        return None, None

    # ---- writes
    def insert(self, rec: dict):
        rid = self.catalog.insert(rec)
        rec = self.catalog.get_rid(rid)            # picks up an assigned object_id
        self.indexes.on_insert(rec, rid)
        return rid, rec

    def delete(self, object_id: int) -> bool:
        rid, rec = self.get(object_id)
        if rec is None:
            return False
        self.indexes.on_delete(rec, rid)
        self.catalog.delete(rid)
        coll = rec["emb"][0]
        self.vectors.get(coll).mark_deleted(rec["object_id"])
        seg = rec.get("segments")
        if seg:
            self.vectors.get(seg["collection"]).mark_deleted(rec["object_id"])
        return True

    # ---- io accounting (catalog + indexes)
    def reset_stats(self) -> None:
        self.catalog.stats.reset()
        self.indexes.reset_stats()

    def io(self) -> dict:
        c = self.catalog.stats
        i = self.indexes.io()
        # *_pages      = page accesses (logical; a page fetched twice counts twice)
        # *_pages_read = distinct pages touched; with a cold cache this equals the disk reads
        return {"catalog_pages": c.page_accesses, "index_pages": i["page_accesses"],
                "catalog_pages_read": c.distinct_pages, "index_pages_read": i["distinct_pages"],
                "disk_reads": c.disk_reads + i["disk_reads"]}

    def cold(self) -> None:
        """Drop every buffered page (cold-cache measurement)."""
        self.catalog.heap.pool.clear()
        self.indexes.clear_cache()

    def close(self) -> None:
        self.catalog.close()
        self.indexes.close()
