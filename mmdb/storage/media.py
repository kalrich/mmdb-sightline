"""Media store: large payloads (PNG images, WAV audio) on the filesystem.

The database never puts these bytes in the catalog. A catalog record holds a
`location` relative to one of the configured media roots, written as
"<root_name>:<relative/path>" (e.g. "scene:images/beach/beach12.png").
Keeping the root name separate means the whole dataset can be moved by
editing config.toml rather than rewriting every record.

Inline payloads have location "inline" and are read from the record itself.
"""
from __future__ import annotations

import os


class MediaStore:
    def __init__(self, roots: dict[str, str]):
        self.roots = {k: os.path.abspath(os.path.expanduser(v)) for k, v in roots.items()}

    def ref(self, root_name: str, rel_path: str) -> str:
        return f"{root_name}:{rel_path}"

    def resolve(self, location: str) -> str | None:
        if location == "inline":
            return None
        root_name, rel = location.split(":", 1)
        return os.path.join(self.roots[root_name], rel)

    def size(self, location: str) -> int:
        return os.path.getsize(self.resolve(location))

    def exists(self, location: str) -> bool:
        p = self.resolve(location)
        return p is not None and os.path.exists(p)

    def read_bytes(self, location: str) -> bytes:
        with open(self.resolve(location), "rb") as f:
            return f.read()
