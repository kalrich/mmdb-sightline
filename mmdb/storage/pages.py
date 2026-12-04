"""Page-based heap file with a small LRU buffer pool.

Layout of one page (PAGE_SIZE bytes):

    [ header: n_slots (u16) | free_end (u16) ]
    [ slot directory: n_slots x (offset u16, length u16) ]  -> grows forward
    ...free space...
    [ records ]                                              <- grow backward from end

A record id (RID) is (page_id, slot). A slot whose length is 0 is a tombstone
(deleted record); its space is not reclaimed until the file is compacted.

Every page fetch goes through the BufferPool so we can count logical page
accesses, buffer hits and physical reads -- the numbers the evaluation reports
when comparing a full catalog scan against an index lookup.
"""
from __future__ import annotations

import os
import struct
from collections import OrderedDict
from dataclasses import dataclass, field

PAGE_SIZE = 8192
_HDR = struct.Struct("<HH")      # n_slots, free_end
_SLOT = struct.Struct("<HH")     # offset, length
TOMBSTONE = 0


@dataclass
class IOStats:
    page_accesses: int = 0   # logical: every fetch_page call, repeats included
    buffer_hits: int = 0
    disk_reads: int = 0      # physical page reads from the file
    disk_writes: int = 0
    touched: set = field(default_factory=set)   # distinct page ids fetched since reset

    def reset(self) -> None:
        self.page_accesses = self.buffer_hits = self.disk_reads = self.disk_writes = 0
        self.touched = set()

    @property
    def distinct_pages(self) -> int:
        """Pages read at least once. An index path that fetches 4,160 records
        stored on 949 pages makes 4,160 page accesses but reads 949 pages."""
        return len(self.touched)

    def snapshot(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "touched"}
        d["distinct_pages"] = self.distinct_pages
        return d


class Page:
    """In-memory view of one slotted page."""

    __slots__ = ("pid", "buf", "dirty")

    def __init__(self, pid: int, buf: bytearray | None = None):
        self.pid = pid
        if buf is None:
            buf = bytearray(PAGE_SIZE)
            _HDR.pack_into(buf, 0, 0, PAGE_SIZE)
        self.buf = buf
        self.dirty = False

    # header helpers
    @property
    def n_slots(self) -> int:
        return _HDR.unpack_from(self.buf, 0)[0]

    @property
    def free_end(self) -> int:
        return _HDR.unpack_from(self.buf, 0)[1]

    def free_space(self) -> int:
        dir_end = _HDR.size + self.n_slots * _SLOT.size
        return self.free_end - dir_end

    def can_fit(self, n: int) -> bool:
        return self.free_space() >= n + _SLOT.size

    def insert(self, data: bytes) -> int:
        n = len(data)
        if not self.can_fit(n):
            raise ValueError("page full")
        slots, free_end = _HDR.unpack_from(self.buf, 0)
        off = free_end - n
        self.buf[off:off + n] = data
        _SLOT.pack_into(self.buf, _HDR.size + slots * _SLOT.size, off, n)
        _HDR.pack_into(self.buf, 0, slots + 1, off)
        self.dirty = True
        return slots

    def read(self, slot: int) -> bytes | None:
        if slot >= self.n_slots:
            raise IndexError(slot)
        off, n = _SLOT.unpack_from(self.buf, _HDR.size + slot * _SLOT.size)
        if n == TOMBSTONE:
            return None
        return bytes(self.buf[off:off + n])

    def delete(self, slot: int) -> None:
        off, _ = _SLOT.unpack_from(self.buf, _HDR.size + slot * _SLOT.size)
        _SLOT.pack_into(self.buf, _HDR.size + slot * _SLOT.size, off, TOMBSTONE)
        self.dirty = True

    def records(self):
        for s in range(self.n_slots):
            r = self.read(s)
            if r is not None:
                yield s, r


class BufferPool:
    """Fixed-capacity LRU cache of pages sitting in front of a HeapFile."""

    def __init__(self, path: str, capacity: int, stats: IOStats):
        self.path = path
        self.capacity = max(1, capacity)
        self.stats = stats
        self.frames: OrderedDict[int, Page] = OrderedDict()
        mode = "r+b" if os.path.exists(path) else "w+b"
        self.f = open(path, mode)

    def n_pages(self) -> int:
        self.f.seek(0, os.SEEK_END)
        on_disk = self.f.tell() // PAGE_SIZE
        in_mem = max(self.frames) + 1 if self.frames else 0
        return max(on_disk, in_mem)

    def fetch(self, pid: int, count: bool = True) -> Page:
        """Return page `pid`. `count=False` is used when re-fetching a page
        we are about to overwrite, so writes don't inflate read statistics."""
        if count:
            self.stats.page_accesses += 1
            self.stats.touched.add(pid)
        page = self.frames.get(pid)
        if page is not None:
            if count:
                self.stats.buffer_hits += 1
            self.frames.move_to_end(pid)
            return page
        self.f.seek(pid * PAGE_SIZE)
        buf = bytearray(self.f.read(PAGE_SIZE))
        if len(buf) != PAGE_SIZE:
            raise IndexError(f"page {pid} beyond end of file")
        self.stats.disk_reads += 1
        page = Page(pid, buf)
        self._admit(page)
        return page

    def new_page(self) -> Page:
        page = Page(self.n_pages())
        page.dirty = True
        self._admit(page)
        return page

    def _admit(self, page: Page) -> None:
        self.frames[page.pid] = page
        self.frames.move_to_end(page.pid)
        while len(self.frames) > self.capacity:
            _, victim = self.frames.popitem(last=False)
            self._write(victim)

    def _write(self, page: Page) -> None:
        if page.dirty:
            self.f.seek(page.pid * PAGE_SIZE)
            self.f.write(page.buf)
            page.dirty = False
            self.stats.disk_writes += 1

    def flush(self) -> None:
        for p in self.frames.values():
            self._write(p)
        self.f.flush()

    def clear(self) -> None:
        """Flush and drop all cached pages (cold-cache experiments)."""
        self.flush()
        self.frames.clear()

    def close(self) -> None:
        self.flush()
        self.f.close()


class HeapFile:
    """Unordered collection of variable-length records in slotted pages."""

    def __init__(self, path: str, buffer_pages: int = 256):
        self.stats = IOStats()
        self.pool = BufferPool(path, buffer_pages, self.stats)
        self._last_pid = self.pool.n_pages() - 1  # page we append to

    def insert(self, data: bytes) -> tuple[int, int]:
        if len(data) + _SLOT.size > PAGE_SIZE - _HDR.size:
            raise ValueError(f"record of {len(data)} bytes does not fit in a page")
        if self._last_pid >= 0:
            page = self.pool.fetch(self._last_pid)
            if page.can_fit(len(data)):
                return page.pid, page.insert(data)
        page = self.pool.new_page()
        self._last_pid = page.pid
        return page.pid, page.insert(data)

    def read(self, rid: tuple[int, int]) -> bytes | None:
        pid, slot = rid
        return self.pool.fetch(pid).read(slot)

    def delete(self, rid: tuple[int, int]) -> None:
        pid, slot = rid
        self.pool.fetch(pid).delete(slot)

    def scan(self):
        """Yield (rid, bytes) for every live record, page by page."""
        for pid in range(self.pool.n_pages()):
            page = self.pool.fetch(pid)
            for slot, data in page.records():
                yield (pid, slot), data

    def n_pages(self) -> int:
        return self.pool.n_pages()

    def flush(self) -> None:
        self.pool.flush()

    def close(self) -> None:
        self.pool.close()
