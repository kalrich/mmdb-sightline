"""Print the dataset numbers the report must state (spec section 10):
number of objects, number of embeddings, amount of metadata, modalities,
total storage size -- plus catalog page counts.

    python scripts/stats.py
"""
from __future__ import annotations

import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mmdb import config as cfgmod  # noqa: E402
from mmdb.storage.catalog import Catalog  # noqa: E402
from mmdb.storage.media import MediaStore  # noqa: E402
from mmdb.storage.vectors import VectorStore  # noqa: E402


def mb(b: int) -> str:
    return f"{b / 1e6:,.1f} MB"


def main() -> None:
    cfg = cfgmod.load(sys.argv[1] if len(sys.argv) > 1 else None)
    dbp = cfg["db"]["path"]
    cat = Catalog(dbp, cfg["db"]["buffer_pages"])
    media = MediaStore(cfg["media_roots"])
    vs = VectorStore(os.path.join(dbp, "vectors"))

    by_type = collections.Counter()
    by_ds = collections.Counter()
    payload = collections.Counter()
    attrs = set()
    n_fields = 0
    for _, rec in cat.scan():
        key = (rec["media_type"], rec.get("dataset"))
        by_type[rec["media_type"]] += 1
        by_ds[key] += 1
        payload[key] += rec["size"]
        attrs.update(rec)
        n_fields += len(rec)

    total = sum(by_type.values())
    print("== Objects")
    for (mt, ds), c in sorted(by_ds.items()):
        where = "inline" if (mt, ds) == ("AUDIO", "scene") else "external files"
        print(f"  {mt:6} {ds:6} {c:>7,}   payload {mb(payload[(mt, ds)]):>11} ({where})")
    print(f"  total  {total:>14,}   modalities: {', '.join(sorted(by_type))}")

    print("== Embeddings")
    vec_bytes = 0
    for name in vs.names():
        c = vs.get(name)
        vec_bytes += c.size_bytes()
        print(f"  {name:10} {len(c):>7,} x {c.dim:<4} ({c.meta.get('embedder')})  {mb(c.size_bytes())}")

    print("== Metadata")
    print(f"  catalog: {cat.n_pages():,} pages x 8 KB = {mb(cat.size_bytes())}")
    print(f"  {n_fields:,} attribute values, {len(attrs)} distinct attribute names, "
          f"{n_fields / max(total, 1):.1f} per object")
    print(f"  attributes: {', '.join(sorted(attrs))}")

    print("== Storage")
    ext = sum(v for k, v in payload.items() if k != ("AUDIO", "scene"))
    print(f"  external media {mb(ext)} | catalog {mb(cat.size_bytes())} | vectors {mb(vec_bytes)}")
    print(f"  total          {mb(ext + cat.size_bytes() + vec_bytes)}")


if __name__ == "__main__":
    main()
