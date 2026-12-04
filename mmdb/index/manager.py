"""Builds, opens and maintains every traditional index on the catalog.

Index definitions come from config.toml ([[indexes]] tables):

    {name, attr, kind = "btree" | "hash", key = "time"|"int"|"float"|"str", multi = bool}

* btree keys must be ordered numbers, so values are encoded to int64:
  time -> Unix seconds, int -> itself, float -> round(x * 1000).
* hash keys are hashed as-is (see hashindex.key_hash).
* multi = true indexes every element of a list attribute (tags).

Objects that lack the attribute (an ESC-50 clip has no `camera`) simply
get no entry.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from datetime import datetime, timezone

import numpy as np

from .btree import BPlusTree
from .hashindex import HashIndex, key_hash


def encode_key(value, key_type: str) -> int:
    if key_type == "time":
        if isinstance(value, (int, float)):
            return int(value)
        dt = datetime.fromisoformat(str(value))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp())
    if key_type == "int":
        return int(value)
    if key_type == "float":
        return int(round(float(value) * 1000))
    raise ValueError(f"btree cannot order key type {key_type!r}")


def _values(rec: dict, spec: dict) -> list:
    v = rec.get(spec["attr"])
    if v is None:
        return []
    return list(v) if spec.get("multi") else [v]


class IndexManager:
    def __init__(self, root: str, specs: list[dict] | None = None, buffer_pages: int = 64):
        self.root = root
        self.buffer_pages = buffer_pages
        self.manifest_path = os.path.join(root, "manifest.json")
        self.indexes: dict[str, object] = {}
        self.specs: dict[str, dict] = {}
        if os.path.exists(self.manifest_path):
            with open(self.manifest_path) as f:
                self.specs = {s["name"]: s for s in json.load(f)}
            for s in self.specs.values():
                self.indexes[s["name"]] = self._open(s)
        elif specs:
            self.specs = {s["name"]: dict(s) for s in specs}

    def _file(self, spec) -> str:
        return os.path.join(self.root, f"{spec['name']}.{'bt' if spec['kind'] == 'btree' else 'hx'}")

    def _open(self, spec):
        cls = BPlusTree if spec["kind"] == "btree" else HashIndex
        return cls(self._file(spec), buffer_pages=self.buffer_pages)

    # ---------------------------------------------------------------- build
    def build_all(self, catalog) -> dict:
        """One catalog scan feeds every index, then each is bulk-loaded."""
        if os.path.exists(self.root):
            shutil.rmtree(self.root)
        os.makedirs(self.root)
        t0 = time.perf_counter()
        cols = {n: ([], []) for n in self.specs}      # name -> (keys, rids)
        for rid, rec in catalog.scan():
            for name, spec in self.specs.items():
                for v in _values(rec, spec):
                    cols[name][0].append(v)
                    cols[name][1].append(rid)
        scan_s = time.perf_counter() - t0
        report = {}
        for name, spec in self.specs.items():
            t = time.perf_counter()
            vals, rids = cols[name]
            rids = np.array(rids, dtype=np.int64).reshape(-1, 2)
            idx = self._open(spec)
            if spec["kind"] == "btree":
                idx.bulk_load(np.array([encode_key(v, spec["key"]) for v in vals], np.int64), rids,
                              fill=spec.get("fill", 0.9))
            else:
                hashes = np.array([key_hash(v) for v in vals], np.uint64)
                idx.bulk_load(hashes, rids, n_distinct=len(set(hashes.tolist())))
            idx.flush()
            self.indexes[name] = idx
            report[name] = {"kind": spec["kind"], "attr": spec["attr"], "entries": len(vals),
                            "distinct": len(set(map(str, vals))), "pages": idx.n_pages(),
                            "size_bytes": idx.size_bytes(),
                            "build_s": round(time.perf_counter() - t, 4),
                            **({"height": idx.meta["height"]} if spec["kind"] == "btree" else
                               {"buckets": idx.meta["buckets"], "overflow_pages": idx.meta["n_overflow"]})}
        with open(self.manifest_path, "w") as f:
            json.dump(list(self.specs.values()), f, indent=2)
        report["_catalog_scan_s"] = round(scan_s, 4)
        with open(os.path.join(self.root, "build_report.json"), "w") as f:
            json.dump(report, f, indent=2)
        return report

    # ---------------------------------------------------------------- lookup
    def find(self, attr: str, kind: str | None = None):
        """Return (name, spec, index) of an index on attr (optionally of a given kind)."""
        for name, s in self.specs.items():
            if s["attr"] == attr and (kind is None or s["kind"] == kind) and name in self.indexes:
                return name, s, self.indexes[name]
        return None

    def eq(self, attr: str, value):
        """RIDs with attr == value (or None if no usable index)."""
        hit = self.find(attr, "hash")
        if hit:
            return hit[2].lookup(value)
        hit = self.find(attr, "btree")
        if hit:
            k = encode_key(value, hit[1]["key"])
            return hit[2].range(k, k)
        return None

    def range(self, attr: str, lo=None, hi=None, lo_incl=True, hi_incl=True):
        hit = self.find(attr, "btree")
        if not hit:
            return None
        enc = lambda v: None if v is None else encode_key(v, hit[1]["key"])
        return hit[2].range(enc(lo), enc(hi), lo_incl, hi_incl)

    # ---------------------------------------------------------------- maintenance
    def on_insert(self, rec: dict, rid) -> None:
        for name, spec in self.specs.items():
            for v in _values(rec, spec):
                idx = self.indexes[name]
                if spec["kind"] == "btree":
                    idx.insert(encode_key(v, spec["key"]), rid)
                else:
                    idx.insert(v, rid)

    def on_delete(self, rec: dict, rid) -> None:
        for name, spec in self.specs.items():
            for v in _values(rec, spec):
                idx = self.indexes[name]
                if spec["kind"] == "btree":
                    idx.delete(encode_key(v, spec["key"]), rid)
                else:
                    idx.delete(v, rid)

    # ---------------------------------------------------------------- stats / housekeeping
    def reset_stats(self) -> None:
        for idx in self.indexes.values():
            idx.stats.reset()

    def io(self) -> dict:
        tot = {"page_accesses": 0, "buffer_hits": 0, "disk_reads": 0, "distinct_pages": 0}
        for idx in self.indexes.values():        # each index is its own file, so distinct pages add up
            for k in tot:
                tot[k] += getattr(idx.stats, k)
        return tot

    def clear_cache(self) -> None:
        for idx in self.indexes.values():
            idx.pool.clear()

    def flush(self) -> None:
        for idx in self.indexes.values():
            idx.flush()

    def close(self) -> None:
        for idx in self.indexes.values():
            idx.close()
