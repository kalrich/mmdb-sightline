"""(Re)build every index defined in config.toml from the catalog.

    python scripts/build_indexes.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mmdb import config as cfgmod  # noqa: E402
from mmdb.index.manager import IndexManager  # noqa: E402
from mmdb.storage.catalog import Catalog  # noqa: E402


def main() -> None:
    cfg = cfgmod.load(sys.argv[1] if len(sys.argv) > 1 else None)
    root = cfg["db"]["path"]
    cat = Catalog(root, cfg["db"]["buffer_pages"])
    mgr = IndexManager(os.path.join(root, "indexes"), cfg["indexes"])
    report = mgr.build_all(cat)
    mgr.close()
    from mmdb.query.stats import build_stats
    st = build_stats(cat, os.path.join(root, "stats.json"))
    print(f"statistics: {sum(len(a) for a in st['attrs'].values())} (media type, attribute) pairs -> stats.json")
    print(f"catalog scan to collect keys: {report.pop('_catalog_scan_s')} s")
    print(f"{'index':18} {'kind':6} {'entries':>8} {'distinct':>8} {'pages':>6} {'size KB':>8} "
          f"{'build s':>8}  shape")
    for name, r in report.items():
        shape = (f"height {r['height']}" if r["kind"] == "btree"
                 else f"{r['buckets']} buckets, {r['overflow_pages']} overflow pages")
        print(f"{name:18} {r['kind']:6} {r['entries']:>8,} {r['distinct']:>8,} {r['pages']:>6} "
              f"{r['size_bytes'] / 1024:>8,.0f} {r['build_s']:>8.3f}  {shape}")


if __name__ == "__main__":
    main()
