"""Check that every number the project shows agrees with the database and the results files.

    python scripts/check_numbers.py            # prints a report, writes results/number_check.md

Four groups of checks:
  A. Catalog totals: objects, pages, embeddings, per media type.
  B. Filter values: for every value in Sightline's "What's in the dataset" panel, the count
     shown == the planner's statistics (db/stats.json) == the rows a real query returns.
  C. I/O counters: distinct pages <= page requests, a full scan reads every page, and with
     a cold cache the catalog's disk reads equal its distinct pages.
  D. Documents: headline numbers in the README, overview, report and design notes match
     what the results files and the database say.
Exit code 1 if anything fails.
"""
from __future__ import annotations

import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from mmdb.db import Database  # noqa: E402
from mmdb.query.engine import QueryEngine  # noqa: E402

RES = os.path.join(ROOT, "results")
rows_out: list[tuple[str, str, str, str, bool]] = []


def check(group, what, shown, actual, ok=None):
    ok = (str(shown) == str(actual)) if ok is None else ok
    rows_out.append((group, what, str(shown), str(actual), bool(ok)))
    return ok


def load(name):
    with open(os.path.join(RES, name)) as f:
        return json.load(f)


def main() -> int:
    db = Database.open()
    qe = QueryEngine(db)
    stats = json.load(open(os.path.join(db.cfg["db"]["path"], "stats.json")))

    # ---------------------------------------------------------------- A. totals
    by_media = {"IMAGE": 0, "AUDIO": 0}
    for _, rec in db.catalog.scan():
        by_media[rec["media_type"]] += 1
    n_all = sum(by_media.values())
    check("A", "objects (catalog scan) vs stats.json", n_all, stats["n"]["ALL"])
    check("A", "images", by_media["IMAGE"], stats["n"]["IMAGE"])
    check("A", "audio clips", by_media["AUDIO"], stats["n"]["AUDIO"])
    check("A", "objects vs catalog_meta live", n_all, db.catalog.meta.get("live", n_all))
    n_pages = db.catalog.n_pages()
    vec = {c: len(db.vectors.get(c)) for c in ("image", "audio", "audio_seg")}
    check("A", "embeddings = image + audio + audio_seg", sum(vec.values()), 45671)

    # ---------------------------------------------------------------- B. filter values
    from mmdb.web import build_vocab
    vocab = build_vocab(db)
    bad = 0
    total = 0
    for facet in vocab:
        a = facet["attr"]
        for v in facet["values"]:
            for media in ("IMAGE", "AUDIO"):
                shown = v["n"][media]
                mcv = stats["attrs"].get(media, {}).get(a, {}).get("mcv", {})
                st = mcv.get(f"s:{v['v']}", 0)
                if shown == 0 and st == 0:
                    continue
                total += 1
                op = "CONTAINS" if a == "tags" else "="
                got = len(qe.execute(f"FIND {media} WHERE {a} {op} '{v['v']}'").rows)
                if not (shown == st == got):
                    bad += 1
                    check("B", f"{media} {a} = {v['v']}", f"panel {shown} / stats {st}", f"query {got}", False)
    check("B", "filter values checked (panel = stats = query rows)", f"{total - bad} of {total} agree", f"{total} of {total}",
          bad == 0)

    # ---------------------------------------------------------------- C. I/O counters
    work = ["GET 513", "FIND IMAGE WHERE camera = 'drone'", "FIND IMAGE WHERE source_video = 'river3' USING SCAN",
            "FIND IMAGE WHERE scene = 'BEACH' AND tags CONTAINS 'water'",
            "FIND IMAGE WHERE camera = 'drone' SIMILAR TO 513 LIMIT 12",
            "FIND AUDIO WHERE category = 'dog' SIMILAR TO 34505 BY SEGMENT LIMIT 5"]
    for q in work:
        db.cold()
        m = qe.execute(q).metrics
        ok = (m["catalog_pages_read"] <= m["catalog_pages"] and m["catalog_pages_read"] <= n_pages
              and db.catalog.stats.disk_reads == m["catalog_pages_read"])
        check("C", f"{q}", f"read {m['catalog_pages_read']} distinct / {m['catalog_pages']} requests",
              f"catalog disk reads (cold) {db.catalog.stats.disk_reads}", ok)
    db.cold()
    m = qe.execute("FIND IMAGE WHERE source_video = 'river3' USING SCAN").metrics
    check("C", "full scan without LIMIT reads every catalog page", m["catalog_pages_read"], n_pages)

    # ---------------------------------------------------------------- D. documents
    ib = load("index_bench.json")["rows"]
    pl = [r for r in ib if r["workload"] == "point lookup"]
    vc = load("vector_configs.json")["rows"]
    hnsw64 = next(r for r in vc if r["collection"] == "image" and r["method"] == "HNSW" and "efSearch=64" in r["params"])
    exact = next(r for r in vc if r["collection"] == "image" and r["method"] == "exact scan")
    sc = load("vector_scaling.json")["rows"]
    e400 = next(r for r in sc if r["N"] == 400000 and r["method"] == "exact scan")
    h400 = next(r for r in sc if r["N"] == 400000 and r["method"] == "HNSW")
    i400 = next(r for r in sc if r["N"] == 400000 and r["method"] == "IVF-Flat")
    gr = load("vector_granularity.json")["rows"]
    hb = load("hybrid_bench.json")["rows"]
    picked = [r for r in hb if r["strategy"] == "planner"]
    one_day = next(r for r in ib if r["query"] == "capture_time 1 day")
    drone = stats["attrs"]["IMAGE"]["camera"]["mcv"]["s:drone"]
    bb = {(r["index_pool_pages"], r["workload"][:6]): r for r in load("buffer_bench.json")["rows"]}
    sv = load("samevideo_bench.json")["rows"]
    claims = [
        ("objects", f"{n_all:,}", ["README.md", "docs/OVERVIEW.md", "report/report.md"]),
        ("catalog pages", f"{n_pages:,}", ["README.md", "docs/OVERVIEW.md", "report/report.md"]),
        ("embeddings", f"{sum(vec.values()):,}", ["docs/OVERVIEW.md", "report/report.md"]),
        ("ESC-50 segments", f"{vec['audio_seg']:,}", ["README.md", "report/report.md"]),
        ("point lookup page reads", f"{round(sum(r['index_disk_reads'] for r in pl) / len(pl))} page reads",
         ["README.md", "report/report.md"]),
        ("point lookup ms", f"{sum(r['index_cold_p50_ms'] for r in pl) / len(pl):.2f} ms", ["README.md", "docs/OVERVIEW.md"]),
        ("HNSW p50 (efSearch 64)", f"{hnsw64['p50_ms']:.2f} ms", ["README.md", "docs/OVERVIEW.md"]),
        ("HNSW Recall@10", f"{hnsw64['recall@10']}", ["README.md", "docs/OVERVIEW.md", "report/report.md"]),
        ("HNSW vectors compared", f"{hnsw64['candidates']}", ["README.md", "docs/OVERVIEW.md", "report/report.md"]),
        ("exact scan p50", f"{exact['p50_ms']:.1f} ms", ["docs/OVERVIEW.md"]),
        ("exact at 400k", f"{e400['p50_ms']:.0f} ms", ["README.md", "docs/OVERVIEW.md", "report/report.md"]),
        ("HNSW speed-up at 400k", f"{e400['p50_ms'] / h400['p50_ms']:.0f}×", ["README.md", "docs/OVERVIEW.md", "report/report.md"]),
        ("HNSW vs IVF build at 400k", f"{h400['build_s'] / i400['build_s']:.0f}×", ["README.md", "report/report.md"]),
        ("HNSW build at 400k", f"{h400['build_s']:.0f} s", ["docs/OVERVIEW.md", "report/report.md"]),
        ("segment storage ratio", f"{gr[1]['vector_MB'] / gr[0]['vector_MB']:.1f}×", ["docs/OVERVIEW.md", "report/report.md"]),
        ("planner picked faster", f"{sum(bool(r['planner_picked_faster']) for r in picked)} of {len(picked)}",
         ["README.md", "report/report.md"]),
        ("drone images", f"{drone:,}", ["docs/OVERVIEW.md"]),
        ("drone selectivity", f"{100 * drone / stats['n']['IMAGE']:.1f}%", ["docs/OVERVIEW.md", "report/report.md"]),
        ("1-day window pages", f"{one_day['index_disk_reads']} pages", ["report/report.md"]),
        ("VF index disk reads, 64-page pool, cold", f"{int(bb[(64, 'vector')]['index_disk_reads_cold'] + 0.5):,}", ["report/report.md"]),
        ("VF index disk reads, 16-page pool, cold", f"{int(bb[(16, 'vector')]['index_disk_reads_cold'] + 0.5):,}", ["report/report.md"]),
        ("GET hit ratio, 64-page pool", f"{100 * bb[(64, '1,000 ')]['warm_hit_ratio']:.0f}%", ["report/report.md"]),
        ("same-video share of top-10", f"{100 * sv[0]['same_video_share_top10']:.0f}%", ["report/report.md"]),
        ("same-scene P@10 excluding own video", f"{sv[1]['P@10_same_scene_exact']:.2f}", ["report/report.md"]),
        ("HNSW vectors compared excluding own video", f"{sv[1]['hnsw_vectors_compared']:,}", ["report/report.md"]),
    ]
    for label, val, files in claims:
        for f in files:
            text = open(os.path.join(ROOT, f), encoding="utf-8").read()
            check("D", f"{label} in {f}", val, "found" if val in text else "NOT FOUND", val in text)
    # the summary table's page count for the drone query = cold catalog + index pages read now
    d = next(r for r in ib if r["query"] == "camera='drone'")
    db.cold()
    m = qe.execute("FIND IMAGE WHERE camera = 'drone'").metrics
    check("D", "summary.md drone row: pages read (cold) = catalog + index pages read now",
          d["index_disk_reads"], m["catalog_pages_read"] + m["index_pages_read"])
    text = open(os.path.join(RES, "summary.md"), encoding="utf-8").read()
    check("D", "summary.md shows that page count", f"{d['index_disk_reads']} pages",
          "found" if f"{d['index_disk_reads']} pages" in text else "NOT FOUND", f"{d['index_disk_reads']} pages" in text)

    # ---------------------------------------------------------------- report
    fails = [r for r in rows_out if not r[4]]
    lines = ["# Number check (generated by scripts/check_numbers.py)", "",
             f"{len(rows_out) - len(fails)} of {len(rows_out)} checks pass.", "",
             "| Group | Check | Shown | Actual | OK |", "|---|---|---|---|---|"]
    lines += [f"| {g} | {w} | {s} | {a} | {'yes' if ok else '**NO**'} |" for g, w, s, a, ok in rows_out]
    with open(os.path.join(RES, "number_check.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    for g, w, s, a, ok in rows_out:
        print(f"[{'ok' if ok else 'FAIL'}] {g} {w}: {s} | {a}")
    print(f"\n{len(rows_out) - len(fails)} of {len(rows_out)} checks pass -> results/number_check.md")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
