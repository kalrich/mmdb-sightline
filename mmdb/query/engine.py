"""Query planner and executor.

    from mmdb.query.engine import QueryEngine
    qe = QueryEngine(Database.open())
    res = qe.execute("FIND IMAGE WHERE camera = 'drone' SIMILAR TO 513 LIMIT 10")
    print(res.plan.text()); res.rows; res.metrics

Physical strategies (spec §8)
-----------------------------
  metadata only:   FULL SCAN of the catalog | INDEX LOOKUP (one index, or the
                   intersection of several RID lists) + residual filter
  vector only:     EXACT vector scan | ANN search (HNSW or IVF)
  hybrid:          FILTER-FIRST  metadata access -> candidate rows -> exact scan over them
                   VECTOR-FIRST  ANN top-k' -> fetch records -> filter; grow k' until k pass

Choosing among them
-------------------
Each alternative gets an estimated cost in milliseconds from
  * estimated rows = catalog statistics (stats.py) x selectivity, and
  * per-operation constants in config.toml [planner], calibrated from our own
    benchmarks (results/index_bench.csv, results/vector_configs.csv).
The cheapest plan wins unless a USING hint forces one. EXPLAIN prints the chosen
plan, its estimates and the rejected alternatives.

Semantics
---------
* Predicates on attributes an object doesn't have are false (SQL NULL style).
* `tags = 'x'` on a list attribute means membership, same as CONTAINS.
* Time literals are normalised: '2026-01-01' means 2026-01-01T00:00:00.
* When SIMILAR TO names a stored object, that object is excluded from its own
  results. If it is of the other media type, its paired object is used
  (FIND AUDIO SIMILAR TO <image id> = "sounds like this frame's audio").
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

from ..vector.engine import VectorEngine
from .parser import FindQuery, GetQuery, Predicate, parse
from .stats import Stats

ALIASES = {"timestamp": "capture_time", "time": "capture_time", "id": "object_id", "type": "media_type"}
TIME_ATTRS = {"capture_time"}
# Labels are stored in one case per attribute, so 'river' and 'Dog' still match.
CASE_FOLD = {"scene": str.upper, "environment": str.lower, "source_video": str.lower, "camera": str.lower,
             "category": str.lower, "major_category": str.lower, "tags": str.lower, "dataset": str.lower}
DEFAULT_COSTS = {
    "c_scan_rec_ms": 0.0073,   # decode + test one record during a full scan
    "c_fetch_rec_ms": 0.0080,  # fetch + decode one record by RID
    "c_rid_ms": 0.0005,        # produce one RID from an index
    "c_get_ms": 0.04,          # point lookup of one object through the pk hash index
    "c_dot_ms": 0.00005,       # one 256-d similarity in an exact scan (scaled by dim)
    "c_ann_base_ms": 0.10,     # fixed cost of one ANN search
    "c_ann_per_k_ms": 0.002,   # extra ANN cost per requested neighbour
    "ann_min_rows": 5000,      # below this an exact scan is used even if an ANN index exists
    "vf_oversample": 1.5,      # vector-first asks for k / selectivity * this many neighbours
    "default_limit": 10,
}


# ------------------------------------------------------------------ plan objects
@dataclass
class Step:
    op: str
    detail: str = ""
    est_rows: float | None = None


@dataclass
class Plan:
    strategy: str
    steps: list[Step]
    est_cost: float
    est_rows: float
    alternatives: dict[str, float] = field(default_factory=dict)
    info: dict = field(default_factory=dict)        # executor parameters

    def text(self) -> str:
        lines = [f"Plan: {self.strategy}   (est. cost {self.est_cost:.2f} ms, est. rows {self.est_rows:,.0f})"]
        for i, s in enumerate(self.steps, 1):
            est = f"   ~{s.est_rows:,.0f} rows" if s.est_rows is not None else ""
            lines.append(f"  {i}. {s.op}{(' ' + s.detail) if s.detail else ''}{est}")
        others = {k: v for k, v in self.alternatives.items() if k != self.strategy}
        if others:
            lines.append("  rejected: " + ", ".join(f"{k} ~{v:.2f} ms" for k, v in sorted(others.items(), key=lambda x: x[1])))
        return "\n".join(lines)


@dataclass
class Result:
    rows: list[dict]
    plan: Plan
    metrics: dict


# ------------------------------------------------------------------ helpers
def _canon_time(v):
    if isinstance(v, (int, float)):
        return datetime.utcfromtimestamp(v).isoformat(timespec="seconds")
    return datetime.fromisoformat(str(v)).replace(tzinfo=None).isoformat(timespec="seconds")


def normalize(preds: list[Predicate]) -> list[Predicate]:
    out = []
    for p in preds:
        attr = ALIASES.get(p.attr.lower(), p.attr)
        v, v2 = p.value, p.value2
        if attr in TIME_ATTRS:
            v = _canon_time(v)
            v2 = _canon_time(v2) if v2 is not None else None
        if attr == "media_type" and isinstance(v, str):
            v = v.upper()
        if attr in CASE_FOLD and isinstance(v, str):
            v = CASE_FOLD[attr](v)
        out.append(Predicate(attr, p.op, v, v2))
    return out


def _cmp(a, op, b) -> bool:
    try:
        if op == "=":
            return a == b
        if op == "!=":
            return a != b
        if op == "<":
            return a < b
        if op == "<=":
            return a <= b
        if op == ">":
            return a > b
        if op == ">=":
            return a >= b
    except TypeError:
        return False
    return False


def matches(rec: dict, media: str, preds: list[Predicate]) -> bool:
    if media != "OBJECT" and rec["media_type"] != media:
        return False
    for p in preds:
        v = rec.get(p.attr)
        if v is None:
            return False
        if isinstance(v, list):
            if p.op in ("CONTAINS", "="):
                if p.value not in v:
                    return False
                continue
            if p.op == "!=":
                if p.value in v:
                    return False
                continue
            return False
        if p.op == "CONTAINS":
            if not (isinstance(v, str) and str(p.value) in v):
                return False
        elif p.op == "BETWEEN":
            if not (_cmp(v, ">=", p.value) and _cmp(v, "<=", p.value2)):
                return False
        elif not _cmp(v, p.op, p.value):
            return False
    return True


# ------------------------------------------------------------------ engine
class QueryEngine:
    def __init__(self, db):
        self.db = db
        self.vec = VectorEngine(db)
        self.stats = Stats(os.path.join(db.cfg["db"]["path"], "stats.json"))
        self.c = {**DEFAULT_COSTS, **db.cfg.get("planner", {})}

    # ============================================================== public API
    def execute(self, query) -> Result:
        q = parse(query) if isinstance(query, str) else query
        plan = self.plan(q)
        if getattr(q, "explain", False):
            return Result([], plan, {"explain_only": True})
        self.db.reset_stats()
        t0 = time.perf_counter()
        rows, m = self._run(q, plan)
        m["latency_ms"] = round((time.perf_counter() - t0) * 1000, 3)
        io = self.db.io()
        m.update(catalog_pages=io["catalog_pages"], index_pages=io["index_pages"],
                 catalog_pages_read=io["catalog_pages_read"], index_pages_read=io["index_pages_read"],
                 catalog_pages_total=self.db.catalog.n_pages(),
                 disk_reads=io["disk_reads"], rows=len(rows), strategy=plan.strategy)
        return Result(rows, plan, m)

    def explain(self, query) -> Plan:
        q = parse(query) if isinstance(query, str) else query
        return self.plan(q)

    # ============================================================== planning
    def plan(self, q) -> Plan:
        if isinstance(q, GetQuery):
            return Plan("POINT LOOKUP", [Step("HashIndexLookup", f"pk_object_id [object_id = {q.object_id}]", 1),
                                         Step("FetchRecord", "1 catalog page")],
                        self.c["c_get_ms"], 1, info={"kind": "get"})
        q.where = normalize(q.where)
        if q.similar is None:
            return self._plan_metadata(q)
        return self._plan_vector(q)

    def _sel(self, media: str, preds) -> float:
        s = 1.0
        for p in preds:
            s *= self.stats.selectivity("ALL" if media == "OBJECT" else media, p)
        return s

    def _index_for(self, p: Predicate):
        if p.op in ("=", "CONTAINS"):
            return self.db.indexes.find(p.attr, "hash") or self.db.indexes.find(p.attr, "btree")
        if p.op in ("<", "<=", ">", ">=", "BETWEEN"):
            return self.db.indexes.find(p.attr, "btree")
        return None

    def _access_options(self, media: str, preds, limit=None):
        """Cost every way to produce the objects matching `preds`.
        Returns dict name -> (cost_ms, steps, info)."""
        c = self.c
        n_all = max(self.stats.n("ALL"), 1)
        n_media = n_all if media == "OBJECT" else self.stats.n(media)
        est_rows = n_media * self._sel(media, preds)
        frac = min(1.0, limit / est_rows) if (limit and est_rows > 0) else 1.0   # early stop with LIMIT
        resid = " AND ".join([f"media_type = {media}"] * (media != "OBJECT") + [str(p) for p in preds]) or "-"
        opts = {}
        opts["FULL SCAN"] = (n_all * c["c_scan_rec_ms"] * frac,
                             [Step("SeqScan", f"catalog ({self.db.catalog.n_pages():,} pages)", n_all),
                              Step("Filter", resid, est_rows)], {"access": "scan"})
        idx_preds = []
        for p in preds:
            hit = self._index_for(p)
            if hit:
                rows_p = n_all * self.stats.selectivity("ALL", p)
                idx_preds.append((rows_p, p, hit[0]))
        idx_preds.sort(key=lambda t: t[0])
        if idx_preds:
            rows_p, p, name = idx_preds[0]
            cost = rows_p * c["c_rid_ms"] + rows_p * frac * c["c_fetch_rec_ms"]
            opts["INDEX LOOKUP"] = (cost, [Step("IndexScan", f"{name} [{p}]", rows_p),
                                           Step("FetchRecords", "by RID, page order", rows_p * frac),
                                           Step("Filter", resid, est_rows)],
                                    {"access": "index", "preds": [p]})
            sel = [t for t in idx_preds if t[0] < 0.25 * n_all]
            if len(sel) >= 2:
                both = n_all * math.prod(self.stats.selectivity("ALL", t[1]) for t in sel)
                cost = sum(t[0] for t in sel) * c["c_rid_ms"] + both * frac * c["c_fetch_rec_ms"]
                opts["INDEX INTERSECTION"] = (cost, [Step("IndexScan", f"{t[2]} [{t[1]}]", t[0]) for t in sel] +
                                              [Step("IntersectRIDs", "", both),
                                               Step("FetchRecords", "by RID, page order", both * frac),
                                               Step("Filter", resid, est_rows)],
                                              {"access": "intersect", "preds": [t[1] for t in sel]})
        return opts, est_rows

    def _pick(self, opts: dict, forced: str | None):
        if forced:
            cands = {k: v for k, v in opts.items() if forced in k}
            if not cands:
                raise ValueError(f"USING {forced.split()[0]} is not possible for this query "
                                 f"(no usable index on its predicates)")
            opts_use = cands
        else:
            opts_use = opts
        name = min(opts_use, key=lambda k: opts_use[k][0])
        return name, opts_use[name]

    def _plan_metadata(self, q: FindQuery) -> Plan:
        opts, est_rows = self._access_options(q.media, q.where, q.limit)
        forced = "SCAN" if "SCAN" in q.hints else ("INDEX" if "INDEX" in q.hints else None)
        name, (cost, steps, info) = self._pick(opts, forced)
        if q.limit:
            steps = steps + [Step("Limit", str(q.limit))]
        return Plan(name, steps, cost, min(est_rows, q.limit or est_rows),
                    {k: v[0] for k, v in opts.items()}, {"kind": "meta", **info})

    def _collection(self, q: FindQuery) -> str:
        if q.media == "IMAGE":
            return "image"
        return "audio_seg" if q.similar.granularity == "SEGMENT" else "audio"

    def _vector_method(self, q: FindQuery, coll: str) -> str:
        for h, m in (("EXACT", "exact"), ("HNSW", "hnsw"), ("IVF", "ivf")):
            if h in q.hints:
                return m
        n = len(self.vec.vs.get(coll))
        if n >= self.c["ann_min_rows"] and (coll, "hnsw") in self.vec.ann:
            return "hnsw"
        return "exact"

    def _ann_cost(self, method, coll, k):
        c = self.c
        col = self.vec.vs.get(coll)
        if method == "exact":
            return len(col) * c["c_dot_ms"] * col.dim / 256
        return c["c_ann_base_ms"] + c["c_ann_per_k_ms"] * k

    def _plan_vector(self, q: FindQuery) -> Plan:
        c = self.c
        k = q.limit or int(c["default_limit"])
        coll = self._collection(q)
        col = self.vec.vs.get(coll)
        method = self._vector_method(q, coll)
        seg = coll == "audio_seg"
        mlabel = {"exact": "ExactVectorScan", "hnsw": "HNSWSearch", "ivf": "IVFSearch"}[method]
        if not q.where:
            name = "EXACT VECTOR SCAN" if method == "exact" else f"ANN SEARCH ({method.upper()})"
            cost = self._ann_cost(method, coll, k)
            steps = [Step(mlabel, f"{coll} ({len(col):,} vectors, dim {col.dim}) {q.similar}", k)]
            if seg:
                steps.append(Step("CollapseSegments", "segment hits -> parent clips (max score)", k))
            steps.append(Step("FetchRecords", "pk_object_id lookups", k))
            alts = {name: cost}
            other = "exact" if method != "exact" else ("hnsw" if (coll, "hnsw") in self.vec.ann else None)
            if other:
                alts["EXACT VECTOR SCAN" if other == "exact" else "ANN SEARCH (HNSW)"] = self._ann_cost(other, coll, k)
            return Plan(name, steps, cost + k * c["c_get_ms"], k, alts,
                        {"kind": "vector", "coll": coll, "method": method, "k": k})

        # ---------------- hybrid
        n_media = self.stats.n(q.media)
        sel = self._sel(q.media, q.where)
        est_rows = n_media * sel
        opts, _ = self._access_options(q.media, q.where)
        fname, (fcost, fsteps, finfo) = self._pick(opts, "SCAN" if "SCAN" in q.hints else
                                                   ("INDEX" if "INDEX" in q.hints else None))
        per_obj = len(col) / max(len(np.unique(col.oid)), 1) if seg else 1.0
        ff_cost = fcost + est_rows * per_obj * c["c_dot_ms"] * col.dim / 256
        ff_steps = fsteps + [Step("ExactVectorScan", f"{coll} restricted to candidates {q.similar}", k)]
        # vector-first: expected neighbours needed so that k survive the filter
        kprime = int(min(len(col), max(2 * k, math.ceil(k / max(sel, 1e-4) * c["vf_oversample"]))))
        vmethod = method if method != "exact" or "EXACT" in q.hints else method
        vf_cost = self._ann_cost(vmethod, coll, kprime) + kprime * c["c_get_ms"]
        vf_steps = [Step({"exact": "ExactVectorScan", "hnsw": "HNSWSearch", "ivf": "IVFSearch"}[vmethod],
                         f"{coll} top k'={kprime:,} {q.similar}", kprime),
                    Step("FetchRecords", "pk_object_id lookups", kprime),
                    Step("Filter", " AND ".join(map(str, q.where)), kprime * sel),
                    Step("Repeat", "k' x4 while fewer than LIMIT rows pass", None)]
        alts = {f"HYBRID FILTER-FIRST ({fname.lower()})": ff_cost, f"HYBRID VECTOR-FIRST ({vmethod})": vf_cost}
        if "FILTER_FIRST" in q.hints:
            choose_ff = True
        elif "VECTOR_FIRST" in q.hints:
            choose_ff = False
        else:
            choose_ff = ff_cost <= vf_cost
        if choose_ff:
            return Plan(f"HYBRID FILTER-FIRST ({fname.lower()})", ff_steps, ff_cost, min(k, est_rows), alts,
                        {"kind": "ff", "coll": coll, "k": k, **finfo})
        return Plan(f"HYBRID VECTOR-FIRST ({vmethod})", vf_steps, vf_cost, min(k, est_rows), alts,
                    {"kind": "vf", "coll": coll, "k": k, "kprime": kprime, "method": vmethod})

    # ============================================================== cost curves (for the viewer)
    def cost_curve(self, q, sels) -> dict | None:
        """The planner's own cost estimates for this query's competing strategies,
        re-evaluated as if its filter matched a fraction `s` of the objects.

        Hybrid query  -> filter-first vs vector-first; x = fraction of the media type.
        Metadata only -> index lookup vs full scan;     x = fraction of the catalog the
                         index returns (the definition used in results/index_bench).
        Uses exactly the formulas of _access_options / _plan_vector, without LIMIT
        early-stop for metadata queries, so the curves read as "the whole result"."""
        if not isinstance(q, FindQuery) or not q.where:
            return None
        c = self.c
        q.where = normalize(q.where)
        n_all = max(self.stats.n("ALL"), 1)
        idx_preds = sorted(((n_all * self.stats.selectivity("ALL", p), p) for p in q.where if self._index_for(p)),
                           key=lambda t: t[0])
        if q.similar is None:
            if not idx_preds:
                return None
            rows_p = idx_preds[0][0]
            pts = [{"x": s, "index": n_all * s * (c["c_rid_ms"] + c["c_fetch_rec_ms"]),
                    "scan": n_all * c["c_scan_rec_ms"]} for s in sels]
            return {"kind": "meta", "x_now": rows_p / n_all, "index_pred": str(idx_preds[0][1]),
                    "lines": ["index", "scan"], "points": pts}
        k = q.limit or int(c["default_limit"])
        coll = self._collection(q)
        col = self.vec.vs.get(coll)
        method = self._vector_method(q, coll)
        seg = coll == "audio_seg"
        per_obj = len(col) / max(len(np.unique(col.oid)), 1) if seg else 1.0
        n_media = self.stats.n(q.media)
        sel_now = self._sel(q.media, q.where)
        # index entries fetched per matching object (a scene index also holds the audio rows)
        ratio = (idx_preds[0][0] / max(n_media * sel_now, 1e-9)) if idx_preds else None
        pts = []
        for s in sels:
            rows = n_media * s
            access = n_all * c["c_scan_rec_ms"]
            if ratio is not None:
                access = min(access, rows * ratio * (c["c_rid_ms"] + c["c_fetch_rec_ms"]))
            ff = access + rows * per_obj * c["c_dot_ms"] * col.dim / 256
            kp = int(min(len(col), max(2 * k, math.ceil(k / max(s, 1e-4) * c["vf_oversample"]))))
            vf = self._ann_cost(method, coll, kp) + kp * c["c_get_ms"]
            pts.append({"x": s, "filter_first": ff, "vector_first": vf})
        return {"kind": "hybrid", "x_now": sel_now, "media": q.media, "k": k, "method": method,
                "lines": ["filter_first", "vector_first"], "points": pts}

    # ============================================================== execution
    def _run(self, q, plan: Plan):
        kind = plan.info["kind"]
        if kind == "get":
            _, rec = self.db.get(q.object_id)
            return ([self._row(rec)] if rec else []), {"records_examined": 1 if rec else 0}
        if kind == "meta":
            got, examined = self._filter(q.media, q.where, plan.info, q.limit)
            return [self._row(r) for _, r in got], {"records_examined": examined}
        t = time.perf_counter()
        qvec, self_oid = self._query_vector(q, plan.info["coll"])
        embed_ms = round((time.perf_counter() - t) * 1000, 3)     # reported separately: decoding a
        excl = {self_oid} if self_oid else None                    # query file is not database work
        if kind == "vector":
            hits, res = self.vec.search_objects(plan.info["coll"], qvec, plan.info["k"], plan.info["method"],
                                                exclude_oids=excl)
            rows = [self._row(self.db.get(o)[1], s, info) for o, s, info in hits]
            m = {"vectors_compared": res.candidates, "records_examined": len(hits)}
        elif kind == "ff":
            rows, m = self._run_ff(q, plan, qvec, excl)
        else:
            rows, m = self._run_vf(q, plan, qvec, excl)
        if q.similar.kind == "file":
            m["embed_ms"] = embed_ms
        return rows, m

    def _filter(self, media, preds, info, limit=None):
        """Execute the metadata access path; returns ([(rid, rec)], records_examined)."""
        out, examined = [], 0
        if info["access"] == "scan":
            for rid, rec in self.db.catalog.scan():
                examined += 1
                if matches(rec, media, preds):
                    out.append((rid, rec))
                    if limit and len(out) >= limit:
                        break
            return out, examined
        rid_sets = [set(self._index_rids(p)) for p in info["preds"]]
        rids = sorted(set.intersection(*rid_sets)) if len(rid_sets) > 1 else sorted(rid_sets[0])
        for rid, rec in self.db.catalog.fetch_rids(rids):
            examined += 1
            if matches(rec, media, preds):
                out.append((rid, rec))
                if limit and len(out) >= limit:
                    break
        return out, examined

    def _index_rids(self, p: Predicate):
        ix = self.db.indexes
        if p.op in ("=", "CONTAINS"):
            return ix.eq(p.attr, p.value)
        if p.op == "BETWEEN":
            return ix.range(p.attr, p.value, p.value2, True, True)
        lo_hi = {">": (p.value, None, False, True), ">=": (p.value, None, True, True),
                 "<": (None, p.value, True, False), "<=": (None, p.value, True, True)}[p.op]
        return ix.range(p.attr, *lo_hi)

    def _run_ff(self, q, plan, qvec, excl):
        coll = plan.info["coll"]
        col = self.vec.vs.get(coll)
        cand, examined = self._filter(q.media, q.where, plan.info)
        recs = {r["object_id"]: r for _, r in cand}
        if coll == "audio_seg":
            rows = np.flatnonzero(np.isin(col.oid, list(recs)))
        else:
            rows = np.array([r["emb"][1] for r in recs.values() if r["emb"][0] == coll], dtype=np.int64)
        hits, res = self.vec.search_objects(coll, qvec, plan.info["k"], "exact", rows=rows, exclude_oids=excl)
        out = [self._row(recs[o], s, info) for o, s, info in hits]
        return out, {"records_examined": examined, "candidates": int(len(rows)), "vectors_compared": res.candidates}

    def _run_vf(self, q, plan, qvec, excl):
        coll, k, kp, method = plan.info["coll"], plan.info["k"], plan.info["kprime"], plan.info["method"]
        n = len(self.vec.vs.get(coll))
        compared, fetched, it = 0, 0, 0
        checked: dict[int, tuple] = {}
        while True:
            it += 1
            hits, res = self.vec.search_objects(coll, qvec, kp, method, exclude_oids=excl)
            compared += res.candidates
            for o, s, info in hits:
                if o in checked:
                    continue
                _, rec = self.db.get(o)
                fetched += 1
                checked[o] = (rec, s, info) if rec is not None and matches(rec, q.media, q.where) else None
            passed = [(o, v) for o, v in checked.items() if v is not None]
            if len(passed) >= k or kp >= n:
                break
            kp = min(n, kp * 4)
        passed.sort(key=lambda t: -t[1][1])
        rows = [self._row(rec, s, info) for _, (rec, s, info) in passed[:k]]
        return rows, {"records_examined": fetched, "vectors_compared": compared, "iterations": it, "final_kprime": kp}

    def _query_vector(self, q: FindQuery, coll: str):
        """Resolve SIMILAR TO into a vector; returns (vector, object id to exclude or None)."""
        s = q.similar
        base = "audio" if coll == "audio_seg" else coll
        if s.kind == "vector":
            return self.vec.query_vector(base, s.value), None
        if s.kind == "file":
            path = s.value
            if not os.path.exists(os.path.expanduser(path)):
                for root in self.db.media.roots.values():       # allow paths relative to a media root
                    cand = os.path.join(root, path)
                    if os.path.exists(cand):
                        path = cand
                        break
            return self.vec.query_vector(base, path), None
        _, rec = self.db.get(s.value)
        if rec is None:
            raise KeyError(f"SIMILAR TO {s.value}: no such object")
        if rec["media_type"] != q.media:
            pair = rec.get("pair_id")
            if not pair:
                raise ValueError(f"object {s.value} is {rec['media_type']} and has no paired {q.media}")
            return self.vec.query_vector(base, int(pair)), None
        return self.vec.query_vector(base, int(s.value)), int(s.value)

    @staticmethod
    def _row(rec: dict, score=None, info=None) -> dict:
        row = {k: v for k, v in rec.items() if k not in ("inline_payload", "emb", "segments")}
        if score is not None:
            row["score"] = round(float(score), 4)
        if info and "best_segment_start" in info:
            row["best_segment_start"] = info["best_segment_start"]
        return row
