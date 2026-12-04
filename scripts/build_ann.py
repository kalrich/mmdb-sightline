"""Build the HNSW and IVF-Flat indexes for every vector collection in config.toml.

    python scripts/build_ann.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mmdb.db import Database  # noqa: E402
from mmdb.vector.engine import VectorEngine  # noqa: E402


def main() -> None:
    db = Database.open(sys.argv[1] if len(sys.argv) > 1 else None)
    acfg = db.cfg["ann"]
    eng = VectorEngine(db)
    print(f"{'collection':10} {'kind':5} {'n':>7} {'dim':>4} {'build s':>8} {'size MB':>8}  params")
    for coll in acfg["collections"]:
        for kind in ("hnsw", "ivf"):
            idx = eng.build_ann(coll, kind, **acfg.get(kind, {}))
            m = idx.meta
            print(f"{coll:10} {kind:5} {m['n']:>7,} {m['dim']:>4} {m['build_s']:>8.2f} "
                  f"{m['size_bytes'] / 1e6:>8.1f}  {m['build']} default {m['default_search']}")


if __name__ == "__main__":
    main()
