"""Load config.toml (stdlib tomllib, Python 3.11+)."""
from __future__ import annotations

import os
try:
    import tomllib                      # Python 3.11+
except ModuleNotFoundError:            # Python 3.10: pip install tomli
    import tomli as tomllib

DEFAULT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config.toml")


def load(path: str | None = None) -> dict:
    path = path or os.environ.get("MMDB_CONFIG", DEFAULT)
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    base = os.path.dirname(os.path.abspath(path))
    resolve = lambda p: p if os.path.isabs(os.path.expanduser(p)) else os.path.join(base, p)
    cfg["db"]["path"] = resolve(cfg["db"]["path"])
    cfg["media_roots"] = {k: resolve(v) for k, v in cfg["media_roots"].items()}
    return cfg
