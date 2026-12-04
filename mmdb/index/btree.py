"""Disk-based B+ tree: one node = one 8 KB page.

Used for range predicates (<, <=, >, >=, BETWEEN) on ordered attributes such
as capture_time and duration.

Entries
-------
Every entry is a composite key (k, page, slot): k is the int64-encoded
attribute value and (page, slot) is the catalog RID. Including the RID makes
every entry unique, so duplicate attribute values (an image and its paired
audio clip share a capture_time) need no special overflow handling, and a
delete can find its exact entry.

Page layout
-----------
    header  <BBHI   is_leaf, unused, n, next_leaf   (8 bytes)
    leaf:      n x (k i64, page u32, slot u16)           14 B/entry -> 584 per page
    internal:  keys  at offset 8,       up to 454 x 14 B
               children at 8 + 454*14,  up to 455 x u32

Internal node i has n separator keys and n+1 children; separator j is the
smallest entry in child j+1. Leaves are chained left->right for range scans.

Maintenance
-----------
* bulk_load: sort, pack leaves left to right at `fill` (default 0.9), then
  build each internal level bottom-up. Leaves end up in consecutive pages.
* insert: descend, insert into the leaf, split on overflow and push the
  separator up; a root split grows the tree by one level.
* delete: remove the entry from its leaf; no merge/redistribution (lazy
  deletion). Underfull leaves are tolerated, a common choice in practice
  because deletes are rare in this workload and merges add complexity.

Every node read goes through the BufferPool, so `stats.page_accesses` is the
number of nodes visited by a query.
"""
from __future__ import annotations

import bisect
import json
import os
import struct

import numpy as np

from ..storage.pages import PAGE_SIZE, BufferPool, IOStats

ENTRY = np.dtype([("k", "<i8"), ("p", "<u4"), ("s", "<u2")])  # 14 bytes, packed
HDR = struct.Struct("<BBHI")
NO_PAGE = 0xFFFFFFFF
MAX_LEAF = (PAGE_SIZE - HDR.size) // ENTRY.itemsize                  # 584
MAX_INT = (PAGE_SIZE - HDR.size - 4) // (ENTRY.itemsize + 4)         # 454
CHILD_OFF = HDR.size + MAX_INT * ENTRY.itemsize


class Node:
    __slots__ = ("pid", "leaf", "keys", "children", "next")

    def __init__(self, pid, leaf, keys, children=None, nxt=NO_PAGE):
        self.pid, self.leaf, self.keys, self.children, self.next = pid, leaf, keys, children, nxt


def _arr(tuples) -> np.ndarray:
    return np.array(tuples, dtype=ENTRY) if tuples else np.zeros(0, dtype=ENTRY)


class BPlusTree:
    def __init__(self, path: str, buffer_pages: int = 64, leaf_cap: int | None = None,
                 int_cap: int | None = None):
        self.path = path
        self.meta_path = path + ".json"
        self.stats = IOStats()
        exists = os.path.exists(path)
        self.pool = BufferPool(path, buffer_pages, self.stats)
        if exists and os.path.exists(self.meta_path):
            with open(self.meta_path) as f:
                self.meta = json.load(f)
        else:
            self.meta = {"root": None, "height": 1, "n_entries": 0,
                         "leaf_cap": min(leaf_cap or MAX_LEAF, MAX_LEAF),
                         "int_cap": min(int_cap or MAX_INT, MAX_INT)}
            root = self._new_node(leaf=True)
            self.meta["root"] = root.pid
            self._write(root)
        self.leaf_cap, self.int_cap = self.meta["leaf_cap"], self.meta["int_cap"]

    # ------------------------------------------------------------ node I/O
    def _read(self, pid: int) -> Node:
        buf = self.pool.fetch(pid).buf
        is_leaf, _, n, nxt = HDR.unpack_from(buf, 0)
        keys = np.frombuffer(buf, ENTRY, n, HDR.size).copy()
        if is_leaf:
            return Node(pid, True, keys, None, nxt)
        children = np.frombuffer(buf, "<u4", n + 1, CHILD_OFF).copy()
        return Node(pid, False, keys, children)

    def _write(self, node: Node) -> None:
        page = self.pool.fetch(node.pid, count=False)
        buf = page.buf
        n = len(node.keys)
        HDR.pack_into(buf, 0, int(node.leaf), 0, n, node.next if node.leaf else NO_PAGE)
        kb = np.ascontiguousarray(node.keys, dtype=ENTRY).tobytes()
        buf[HDR.size:HDR.size + len(kb)] = kb
        if not node.leaf:
            cb = np.asarray(node.children, dtype="<u4").tobytes()
            buf[CHILD_OFF:CHILD_OFF + len(cb)] = cb
        page.dirty = True

    def _new_node(self, leaf: bool) -> Node:
        page = self.pool.new_page()
        return Node(page.pid, leaf, np.zeros(0, ENTRY), None if leaf else np.zeros(1, "<u4"))

    # ------------------------------------------------------------ bulk load
    def bulk_load(self, keys: np.ndarray, rids: np.ndarray, fill: float = 0.9) -> None:
        """Build from scratch. keys: int64[n]; rids: (n, 2) array of (page, slot)."""
        if self.meta["n_entries"]:
            raise RuntimeError("bulk_load needs an empty tree")
        e = np.zeros(len(keys), ENTRY)
        e["k"], e["p"], e["s"] = keys, rids[:, 0], rids[:, 1]
        e.sort(order=["k", "p", "s"])
        per_leaf = max(1, int(self.leaf_cap * fill))
        # children per internal node; capped at int_cap so merging a stray
        # last child into its neighbour can never overflow the node
        per_int = max(2, min(int(self.int_cap * fill) + 1, self.int_cap))

        # leaves: reuse the existing empty root page as the first leaf
        level = []                                       # (first entry, pid)
        chunks = [e[i:i + per_leaf] for i in range(0, len(e), per_leaf)] or [e]
        nodes = [Node(self.meta["root"], True, chunks[0])]
        nodes += [self._new_node(True) for _ in chunks[1:]]
        for i, nd in enumerate(nodes):
            nd.keys = chunks[i]
            nd.next = nodes[i + 1].pid if i + 1 < len(nodes) else NO_PAGE
            self._write(nd)
            level.append((chunks[i][0] if len(chunks[i]) else None, nd.pid))

        height = 1
        while len(level) > 1:
            nxt = []
            for i in range(0, len(level), per_int):
                grp = level[i:i + per_int]
                if len(grp) == 1 and nxt:               # avoid a 1-child node: merge into previous
                    prev = self._read(nxt[-1][1])
                    prev.keys = np.concatenate([prev.keys, _arr([tuple(grp[0][0])])])
                    prev.children = np.append(prev.children, grp[0][1]).astype("<u4")
                    self._write(prev)
                    continue
                nd = self._new_node(False)
                nd.keys = _arr([tuple(g[0]) for g in grp[1:]])
                nd.children = np.array([g[1] for g in grp], "<u4")
                self._write(nd)
                nxt.append((grp[0][0], nd.pid))
            level = nxt
            height += 1
        self.meta.update(root=level[0][1], height=height, n_entries=int(len(e)))
        self.flush()

    # ------------------------------------------------------------ search
    def _leftmost_leaf_for(self, k) -> Node:
        node = self._read(self.meta["root"])
        while not node.leaf:
            if k is None:
                idx = 0
            else:  # number of separators with key < k
                idx = int(np.searchsorted(node.keys["k"], k, "left"))
            node = self._read(int(node.children[idx]))
        return node

    def range(self, lo=None, hi=None, lo_incl: bool = True, hi_incl: bool = True):
        """RIDs with lo <(=) key <(=) hi. None means unbounded. Returns list of (page, slot)."""
        out = []
        node = self._leftmost_leaf_for(lo)
        while True:
            ks = node.keys["k"]
            start = 0 if lo is None else int(np.searchsorted(ks, lo, "left" if lo_incl else "right"))
            stop = len(ks) if hi is None else int(np.searchsorted(ks, hi, "right" if hi_incl else "left"))
            if stop > start:
                sel = node.keys[start:stop]
                out.extend(zip(sel["p"].tolist(), sel["s"].tolist()))
            if stop < len(ks) or node.next == NO_PAGE:
                return out
            node = self._read(node.next)

    def search(self, k):
        return self.range(k, k)

    # ------------------------------------------------------------ insert / delete
    def _descend(self, entry: tuple):
        path, node = [], self._read(self.meta["root"])
        while not node.leaf:
            idx = bisect.bisect_right(node.keys.tolist(), entry)
            path.append((node, idx))
            node = self._read(int(node.children[idx]))
        return path, node

    def insert(self, k: int, rid: tuple[int, int]) -> None:
        entry = (int(k), int(rid[0]), int(rid[1]))
        path, leaf = self._descend(entry)
        lst = leaf.keys.tolist()
        bisect.insort(lst, entry)
        self.meta["n_entries"] += 1
        if len(lst) <= self.leaf_cap:
            leaf.keys = _arr(lst)
            self._write(leaf)
            return
        # split leaf
        mid = len(lst) // 2
        right = self._new_node(True)
        right.keys, right.next = _arr(lst[mid:]), leaf.next
        leaf.keys, leaf.next = _arr(lst[:mid]), right.pid
        self._write(leaf); self._write(right)
        sep, new_pid = lst[mid], right.pid
        # propagate
        while path:
            parent, idx = path.pop()
            keys = parent.keys.tolist()
            children = parent.children.tolist()
            keys.insert(idx, sep)
            children.insert(idx + 1, new_pid)
            if len(keys) <= self.int_cap:
                parent.keys, parent.children = _arr(keys), np.array(children, "<u4")
                self._write(parent)
                return
            mid = len(keys) // 2
            up = keys[mid]
            right = self._new_node(False)
            right.keys, right.children = _arr(keys[mid + 1:]), np.array(children[mid + 1:], "<u4")
            parent.keys, parent.children = _arr(keys[:mid]), np.array(children[:mid + 1], "<u4")
            self._write(parent); self._write(right)
            sep, new_pid = up, right.pid
        # root split
        root = self._new_node(False)
        root.keys = _arr([sep])
        root.children = np.array([self.meta["root"], new_pid], "<u4")
        self._write(root)
        self.meta["root"] = root.pid
        self.meta["height"] += 1

    def delete(self, k: int, rid: tuple[int, int]) -> bool:
        entry = (int(k), int(rid[0]), int(rid[1]))
        _, leaf = self._descend(entry)
        lst = leaf.keys.tolist()
        i = bisect.bisect_left(lst, entry)
        if i < len(lst) and lst[i] == entry:
            del lst[i]
            leaf.keys = _arr(lst)
            self._write(leaf)
            self.meta["n_entries"] -= 1
            return True
        return False

    # ------------------------------------------------------------ housekeeping
    def check(self) -> None:
        """Verify ordering, separator and leaf-chain invariants (used by tests)."""
        def walk(pid, lo, hi, depth):
            nd = self._read(pid)
            ks = nd.keys.tolist()
            assert ks == sorted(ks), "unsorted node"
            if ks:
                assert lo is None or ks[0] >= lo, "key below separator"
                assert hi is None or ks[-1] < hi, "key above separator"
            if nd.leaf:
                return [depth]
            assert len(nd.children) == len(ks) + 1
            bounds = [lo] + ks + [hi]
            return sum((walk(int(c), bounds[i], bounds[i + 1], depth + 1)
                        for i, c in enumerate(nd.children)), [])
        depths = walk(self.meta["root"], None, None, 1)
        assert len(set(depths)) == 1 and depths[0] == self.meta["height"], "unbalanced"
        # leaf chain covers every entry in order
        node, prev, count = self._leftmost_leaf_for(None), None, 0
        while True:
            for t in node.keys.tolist():
                assert prev is None or t > prev
                prev, count = t, count + 1
            if node.next == NO_PAGE:
                break
            node = self._read(node.next)
        assert count == self.meta["n_entries"], (count, self.meta["n_entries"])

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
