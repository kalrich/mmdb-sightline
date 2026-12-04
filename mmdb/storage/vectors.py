"""Vector store: embeddings kept apart from the catalog.

Each *collection* (e.g. "image", "audio", "audio_seg") is a dense float32
matrix on disk (`<name>.f32`, row-major, L2-normalised rows) plus

    <name>.oid.npy    int64   row -> owning object_id
    <name>.live.npy   bool    row is live (False after the object is deleted)
    <name>.start.npy  float32 segment start time in seconds (segment collections only)

Why separate from the catalog: an exhaustive vector scan is a tight
matrix-vector product over contiguous memory; interleaving vectors with JSON
metadata would force every vector scan to read metadata pages too (and every
metadata scan to read vector bytes). The catalog record only stores
[collection, row].
"""
from __future__ import annotations

import json
import os

import numpy as np


def l2_normalize(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    n = np.linalg.norm(m, axis=-1, keepdims=True)
    n[n == 0] = 1.0
    return m / n


class Collection:
    def __init__(self, root: str, name: str):
        self.root, self.name = root, name
        p = lambda ext: os.path.join(root, f"{name}.{ext}")
        self.meta_path = p("json")
        with open(self.meta_path) as f:
            self.meta = json.load(f)
        n, d = self.meta["n"], self.meta["dim"]
        self.vectors = np.memmap(p("f32"), dtype=np.float32, mode="r", shape=(n, d))
        self.oid = np.load(p("oid.npy"))
        self.live = np.load(p("live.npy"))
        self.start = np.load(p("start.npy")) if os.path.exists(p("start.npy")) else None

    @property
    def dim(self) -> int:
        return self.meta["dim"]

    def __len__(self) -> int:
        return self.meta["n"]

    def size_bytes(self) -> int:
        return sum(os.path.getsize(os.path.join(self.root, f))
                   for f in os.listdir(self.root) if f.startswith(self.name + "."))

    def mark_deleted(self, object_id: int) -> None:
        self.live[self.oid == object_id] = False
        np.save(os.path.join(self.root, f"{self.name}.live.npy"), self.live)


class VectorStore:
    def __init__(self, root: str):
        os.makedirs(root, exist_ok=True)
        self.root = root
        self._cache: dict[str, Collection] = {}

    def write_collection(self, name: str, vectors: np.ndarray, oids: np.ndarray,
                         start: np.ndarray | None = None, info: dict | None = None) -> None:
        vectors = l2_normalize(vectors)
        n, d = vectors.shape
        p = lambda ext: os.path.join(self.root, f"{name}.{ext}")
        mm = np.memmap(p("f32"), dtype=np.float32, mode="w+", shape=(n, d))
        mm[:] = vectors
        mm.flush()
        del mm
        np.save(p("oid.npy"), np.asarray(oids, dtype=np.int64))
        np.save(p("live.npy"), np.ones(n, dtype=bool))
        if start is not None:
            np.save(p("start.npy"), np.asarray(start, dtype=np.float32))
        meta = {"n": int(n), "dim": int(d), "metric": "cosine", **(info or {})}
        with open(p("json"), "w") as f:
            json.dump(meta, f, indent=2)
        self._cache.pop(name, None)

    def get(self, name: str) -> Collection:
        if name not in self._cache:
            self._cache[name] = Collection(self.root, name)
        return self._cache[name]

    def names(self) -> list[str]:
        return sorted(f[:-5] for f in os.listdir(self.root) if f.endswith(".json"))
