"""Catalog statistics for selectivity estimation (an ANALYZE step).

Built with one catalog scan (scripts/build_indexes.py runs it) and stored in
db/stats.json. Statistics are kept *per media type* (IMAGE, AUDIO, and ALL),
because many attributes exist for only one modality (camera is image-only) and
per-type counts avoid the error of assuming independence from media_type.

For each (media type, attribute):
    n, non_null, distinct
    mcv:   value -> count for up to MCV_MAX most common values. Every value is
           tracked when an attribute has <= MCV_MAX distinct values, which is
           true for camera, scene, source_video, category, tags...
    hist:  equi-depth histogram (HIST_BUCKETS bucket boundaries) of the
           int64-encoded value, for numeric and time attributes.

Selectivity rules (standard textbook estimates):
    =        mcv count / n, else (non_null - sum(mcv)) / (distinct - |mcv|) / n
    !=       non_null/n - sel(=)
    <,<=,>,>=,BETWEEN   fraction of histogram buckets covered (linear interpolation)
    CONTAINS like "=" over the element counts of a list attribute
    AND      product of the individual selectivities (independence assumption)
"""
from __future__ import annotations

import collections
import json
import os

import numpy as np

from ..index.manager import encode_key

MCV_MAX = 200
HIST_BUCKETS = 64
SKIP = {"inline_payload", "emb", "segments", "location"}
TIME_ATTRS = {"capture_time"}


def _kind(values) -> str:
    for v in values:
        if isinstance(v, list):
            return "list"
        if isinstance(v, bool):
            return "bool"
        if isinstance(v, (int, float)):
            return "num"
        if isinstance(v, str):
            return "str"
    return "str"


def build_stats(catalog, path: str) -> dict:
    groups = collections.defaultdict(lambda: collections.defaultdict(list))
    counts = collections.Counter()
    for _, rec in catalog.scan():
        mt = rec["media_type"]
        counts[mt] += 1
        counts["ALL"] += 1
        for k, v in rec.items():
            if k in SKIP:
                continue
            groups[mt][k].append(v)
            groups["ALL"][k].append(v)
    out = {"n": dict(counts), "attrs": {}}
    for mt, attrs in groups.items():
        out["attrs"][mt] = {}
        for attr, vals in attrs.items():
            kind = "time" if attr in TIME_ATTRS else _kind(vals)
            flat = [x for v in vals for x in v] if kind == "list" else vals
            c = collections.Counter(map(_norm, flat))
            st = {"kind": kind, "non_null": len(vals), "distinct": len(c)}
            st["mcv"] = dict(c.most_common(MCV_MAX)) if (len(c) <= MCV_MAX or kind in ("str", "list")) else {}
            if kind in ("num", "time"):
                enc = np.sort(np.array([encode_key(v, "time" if kind == "time" else "float") for v in vals], np.int64))
                qs = np.linspace(0, len(enc) - 1, HIST_BUCKETS + 1).round().astype(int)
                st["hist"] = enc[qs].tolist()
                st["mcv"] = st["mcv"] if len(c) <= MCV_MAX else {}
            out["attrs"][mt][attr] = st
    with open(path, "w") as f:
        json.dump(out, f)
    return out


def _norm(v):
    """Key used for MCV counting; numbers normalised so 5 and 5.0 match."""
    if isinstance(v, bool):
        return f"b:{int(v)}"
    if isinstance(v, (int, float)):
        return f"n:{float(v)!r}"
    return f"s:{v}"


class Stats:
    def __init__(self, path: str):
        self.ok = os.path.exists(path)
        self.d = json.load(open(path)) if self.ok else {"n": {}, "attrs": {}}

    def n(self, media: str) -> int:
        return self.d["n"].get(media, 0)

    def _attr(self, media, attr):
        return self.d["attrs"].get(media, {}).get(attr)

    def selectivity(self, media: str, pred) -> float:
        """Estimated fraction of `media` objects satisfying pred (0..1)."""
        n = self.n(media)
        st = self._attr(media, pred.attr)
        if not n or st is None:
            return 0.0 if self.ok and n else 0.33        # attribute absent -> no matches
        op = pred.op
        if op in ("=", "CONTAINS", "!="):
            if st["kind"] in ("num", "time") and op != "CONTAINS" and "hist" in st and not st["mcv"]:
                k = self._enc(st, pred.value)
                eq = self._range_frac(st, k, k) if k is not None else 0.0
                eq = max(eq, 1.0 / max(st["distinct"], 1)) * st["non_null"] / n
            else:
                key = _norm(pred.value)
                if key in st["mcv"]:
                    eq = st["mcv"][key] / n
                else:
                    rest_d = st["distinct"] - len(st["mcv"])
                    rest_c = (st["non_null"] if st["kind"] != "list" else sum(st["mcv"].values())) - sum(st["mcv"].values())
                    eq = (rest_c / rest_d / n) if rest_d > 0 else 0.0
            return max(0.0, st["non_null"] / n - eq) if op == "!=" else min(1.0, eq)
        # range predicates
        if "hist" not in st:
            return 0.33
        lo = hi = None
        if op in (">", ">="):
            lo = self._enc(st, pred.value)
        elif op in ("<", "<="):
            hi = self._enc(st, pred.value)
        elif op == "BETWEEN":
            lo, hi = self._enc(st, pred.value), self._enc(st, pred.value2)
        return self._range_frac(st, lo, hi) * st["non_null"] / n

    @staticmethod
    def _enc(st, v):
        try:
            return encode_key(v, "time" if st["kind"] == "time" else "float")
        except (ValueError, TypeError):
            return None

    @staticmethod
    def _range_frac(st, lo, hi) -> float:
        h = np.array(st["hist"], dtype=np.float64)
        def cdf(x):
            if x is None:
                return None
            if x < h[0]:
                return 0.0
            if x >= h[-1]:
                return 1.0
            i = int(np.searchsorted(h, x, "right")) - 1
            width = h[i + 1] - h[i]
            frac = (x - h[i]) / width if width > 0 else 1.0
            return (i + frac) / (len(h) - 1)
        a = cdf(lo) if lo is not None else 0.0
        b = cdf(hi) if hi is not None else 1.0
        return max(0.0, b - a)
