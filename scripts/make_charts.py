"""Figures and the summary results table for the report.

Reads results/*.json written by the bench_* scripts and writes
    results/figures/fig1_index_vs_scan.png
    results/figures/fig2_recall_latency.png
    results/figures/fig3_scaling.png
    results/figures/fig4_hybrid.png
    results/summary.md        (spec §12 results table + workload table)

Palette: three validated categorical slots (blue / orange / aqua), always in
that order; every series also has its own marker shape and a direct label,
so identity never depends on colour alone (aqua is below 3:1 contrast).
"""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
R = "results"
FIG = os.path.join(R, "figures")

plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
    "axes.titlesize": 10, "axes.titleweight": "bold", "legend.frameon": False, "lines.linewidth": 2,
    "lines.markersize": 6,
})
ms_fmt = FuncFormatter(lambda v, _: f"{v:g}")


def load(name):
    with open(os.path.join(R, name)) as f:
        return json.load(f)


def label_end(ax, x, y, text, color, dx=4, dy=0):
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", color=INK, fontsize=8,
                va="center", ha="left")


def fig1():
    d = load("index_bench.json")
    rows = [r for r in d["rows"] if r["workload"] != "point lookup"]
    pts = [r for r in d["rows"] if r["workload"] == "point lookup"]
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    xs = [r["selectivity"] for r in rows]
    ax.scatter(xs, [r["scan_cold_p50_ms"] for r in rows], color=BLUE, marker="s", s=36, label="Full catalog scan",
               edgecolor=SURF, linewidth=1.5, zorder=3)
    ax.scatter(xs, [r["index_cold_p50_ms"] for r in rows], color=AQUA, marker="o", s=40, label="Index lookup + fetch",
               edgecolor=SURF, linewidth=1.5, zorder=3)
    px = sum(p["selectivity"] for p in pts) / len(pts)
    ax.scatter([px], [sum(p["index_cold_p50_ms"] for p in pts) / len(pts)], color=AQUA, marker="o", s=40,
               edgecolor=SURF, linewidth=1.5, zorder=3)
    ax.scatter([px], [sum(p["scan_cold_p50_ms"] for p in pts) / len(pts)], color=BLUE, marker="s", s=36,
               edgecolor=SURF, linewidth=1.5, zorder=3)
    ax.annotate("point lookup\n(object_id)", (px, sum(p["index_cold_p50_ms"] for p in pts) / len(pts)),
                xytext=(8, 0), textcoords="offset points", fontsize=8, color=INK2, va="center")
    for r in rows:
        if r["query"] in ("capture_time all", "tags CONTAINS 'outdoor'", "source_video='river3'", "camera='drone'"):
            ax.annotate(r["query"].replace("capture_time all", "capture_time: all rows"),
                        (r["selectivity"], r["index_cold_p50_ms"]), xytext=(-6, 9), textcoords="offset points",
                        fontsize=7, color=INK2, ha="right")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.yaxis.set_major_formatter(ms_fmt)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2%}".rstrip("0").rstrip(".") if v < 0.01 else f"{v:.0%}"))
    ax.set_ylim(top=ax.get_ylim()[1] * 4)
    ax.set_xlabel("Selectivity (fraction of catalog returned, log)")
    ax.set_ylabel("p50 latency, cold buffer pool (ms, log)")
    ax.set_title("Index lookup vs full scan: the index wins until most rows qualify", loc="left")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig1_index_vs_scan.png"), dpi=200)
    plt.close(fig)


def fig2():
    d = load("vector_configs.json")["rows"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True)
    for ax, coll in zip(axes, ("image", "audio")):
        rows = [r for r in d if r["collection"] == coll]
        ex = [r for r in rows if r["method"] == "exact scan"][0]
        for meth, color, mk, dy in (("HNSW", ORANGE, "o", 9), ("IVF-Flat", AQUA, "^", -12)):
            rr = [r for r in rows if r["method"] == meth]
            x = [r["p50_ms"] for r in rr]
            y = [r["recall@10"] for r in rr]
            ax.plot(x, y, color=color, marker=mk, markeredgecolor=SURF, markeredgewidth=1.2, label=meth)
            r0 = rr[0]   # label the lowest setting only, offset per series so labels never collide
            ax.annotate(f"{meth}, {r0['params'].split('; ')[1]}", (r0["p50_ms"], r0["recall@10"]),
                        xytext=(6, dy), textcoords="offset points", fontsize=7, color=INK2)
        ax.scatter([ex["p50_ms"]], [1.0], color=BLUE, marker="s", s=40, zorder=4, edgecolor=SURF, linewidth=1.5,
                   label="Exact scan")
        ax.annotate("exact", (ex["p50_ms"], 1.0), xytext=(0, 8), textcoords="offset points", fontsize=8, ha="center")
        ax.set_xscale("log")
        ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1.0])
        ax.xaxis.set_major_formatter(ms_fmt)
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlim(0.045, 1.3)
        ax.set_title(f"{coll} ({ex['candidates']:,} vectors)", loc="left")
        ax.set_xlabel("p50 latency per query (ms, log)")
    axes[0].set_ylabel("Recall@10 vs exact search")
    axes[0].set_ylim(0.48, 1.04)
    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle("ANN trades a little recall for latency; audio is harder for IVF", x=0.02, ha="left",
                 fontweight="bold", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig2_recall_latency.png"), dpi=200)
    plt.close(fig)


def fig3():
    d = load("vector_scaling.json")["rows"]
    series = [("exact scan", None, BLUE, "s", "Exact scan"),
              ("HNSW", "efSearch=64", ORANGE, "o", "HNSW ef=64"),
              ("IVF-Flat", "nprobe=8", AQUA, "^", "IVF nprobe=8")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3))
    for meth, p, color, mk, lab in series:
        rr = sorted([r for r in d if r["method"] == meth and (p is None or r["params"].endswith(p))],
                    key=lambda r: r["N"])
        x = [r["N"] for r in rr]
        axes[0].plot(x, [r["p50_ms"] for r in rr], color=color, marker=mk, markeredgecolor=SURF,
                     markeredgewidth=1.2, label=lab)
        label_end(axes[0], x[-1], rr[-1]["p50_ms"], lab, color)
        if meth != "exact scan":
            axes[1].plot(x, [r["build_s"] for r in rr], color=color, marker=mk, markeredgecolor=SURF,
                         markeredgewidth=1.2, label=lab)
            label_end(axes[1], x[-1], rr[-1]["build_s"], lab.split()[0], color)
    for ax in axes:
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g}k"))
        ax.yaxis.set_major_formatter(ms_fmt)
        ax.set_xlabel("Vectors in collection (log)")
        ax.set_xlim(right=ax.get_xlim()[1] * 2.2)
    axes[0].set_ylabel("p50 query latency (ms, log)")
    axes[0].set_title("Query latency", loc="left")
    axes[1].set_ylabel("Index build time (s, log)")
    axes[1].set_title("Build time", loc="left")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Exact search grows linearly; HNSW stays flat but costs more to build", x=0.02, ha="left",
                 fontweight="bold", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig3_scaling.png"), dpi=200)
    plt.close(fig)


def fig4():
    d = load("hybrid_bench.json")["rows"]
    filters = sorted({r["filter"] for r in d}, key=lambda f: [r for r in d if r["filter"] == f][0]["selectivity"])
    get = lambda f, s, k: [r for r in d if r["filter"] == f and r["strategy"] == s][0][k]
    sel = [get(f, "filter-first", "selectivity") for f in filters]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.8), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    for s, color, mk, lab in (("filter-first", BLUE, "s", "Filter-first"), ("vector-first", ORANGE, "o", "Vector-first")):
        y = [get(f, s, "p50_ms") for f in filters]
        ax.plot(sel, y, color=color, marker=mk, markeredgecolor=SURF, markeredgewidth=1.2, label=lab)
        label_end(ax, sel[-1], y[-1], lab, color)
    py = [get(f, "planner", "p50_ms") for f in filters]
    ax.scatter(sel, py, s=110, facecolor="none", edgecolor=INK, linewidth=1.2, zorder=4, label="Planner's choice")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.yaxis.set_major_formatter(ms_fmt)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1%}" if v < 0.1 else f"{v:.0%}"))
    ax.set_xlim(right=ax.get_xlim()[1] * 2.5)
    ax.set_xlabel("Filter selectivity among images (log)")
    ax.set_ylabel("p50 latency (ms, log)")
    ax.set_title("Latency", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, fontsize=8)
    ax2 = axes[1]
    y = [get(f, "vector-first", "recall@10") for f in filters]
    rounds = [get(f, "vector-first", "vf_rounds") for f in filters]
    ax2.bar(range(len(filters)), rounds, color=ORANGE, width=0.6)
    ax2.set_xticks(range(len(filters)))
    ax2.set_xticklabels([f"{s:.1%}" if s < 0.1 else f"{s:.0%}" for s in sel], rotation=45, fontsize=7)
    ax2.set_xlabel("Filter selectivity\n(bar labels: vector-first Recall@10)")
    ax2.set_ylabel("Vector-first rounds (mean)")
    ax2.set_title("Vector-first retries", loc="left")
    ax2.grid(axis="x", visible=False)
    ax2.set_ylim(0, max(rounds) * 1.15)
    for i, (rd, rc) in enumerate(zip(rounds, y)):
        ax2.annotate(f"{rc:.2f}", (i, rd), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=6.5,
                     color=INK2)
    fig.suptitle("Hybrid queries: filter-first wins for selective filters, vector-first for broad ones",
                 x=0.02, ha="left", fontweight="bold", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig4_hybrid.png"), dpi=200)
    plt.close(fig)


def summary():
    vc = load("vector_configs.json")["rows"]
    hy = load("hybrid_bench.json")["rows"]
    ib = load("index_bench.json")
    ann_meta = {}
    for kind in ("hnsw", "ivf"):
        p = os.path.join("db", "ann", f"image.{kind}.faiss.json")
        if os.path.exists(p):
            ann_meta[kind] = json.load(open(p))
    idx_rep = json.load(open(os.path.join("db", "indexes", "build_report.json")))
    img = [r for r in vc if r["collection"] == "image"]
    pick = lambda m, p: [r for r in img if r["method"] == m and (p is None or r["params"].endswith(p))][0]
    out = ["# Results summary (generated by scripts/make_charts.py)", "",
           "## Spec §12 results table: IMAGE collection (17,252 × 256), k = 10", "",
           "| Method | p50 (ms) | p95 (ms) | Recall@10 | Index size | Build time |", "|---|---|---|---|---|---|"]
    for lab, m, p in (("Exact scan", "exact scan", None), ("ANN config 1: HNSW M=16, efSearch=64", "HNSW", "efSearch=64"),
                      ("ANN config 2: IVF-Flat nlist=131, nprobe=8", "IVF-Flat", "nprobe=8")):
        r = pick(m, p)
        out.append(f"| {lab} | {r['p50_ms']:.3f} | {r['p95_ms']:.3f} | {r['recall@10']:.4f} | {r['index_MB']} MB | "
                   f"{r['build_s']} s |")
    for flt in ("camera = 'drone'", "source_video = 'river3'"):
        for s in ("filter-first", "vector-first"):
            r = [x for x in hy if x["filter"] == flt and x["strategy"] == s][0]
            idx = (f"{idx_rep['hx_camera' if 'camera' in flt else 'hx_source_video']['size_bytes'] / 1e6:.2f} MB hash"
                   if s == "filter-first" else f"{ann_meta.get('hnsw', {}).get('size_bytes', 0) / 1e6:.1f} MB HNSW")
            bt = (f"{idx_rep['hx_camera' if 'camera' in flt else 'hx_source_video']['build_s']} s"
                  if s == "filter-first" else f"{ann_meta.get('hnsw', {}).get('build_s', '?')} s")
            out.append(f"| {s.capitalize()}, WHERE {flt} ({r['selectivity']:.1%}) | {r['p50_ms']:.3f} | {r['p95_ms']:.3f} | "
                       f"{r['recall@10']:.4f} | {idx} | {bt} |")
    out += ["", "Latencies: single thread, warm caches, 200 queries (vector rows) or 40 queries (hybrid rows). "
            "Index size/build time for hybrid rows = the index that strategy relies on.", ""]
    pts = [r for r in ib["rows"] if r["workload"] == "point lookup"]
    avg = lambda k: sum(p[k] for p in pts) / len(pts)
    get = lambda q: [r for r in ib["rows"] if r["query"] == q][0]
    w2 = get("camera='drone'")
    out += ["## Spec §11 workloads", "",
            "| # | Workload | Strategy | p50 (ms) | Pages read / vectors compared | Notes |", "|---|---|---|---|---|---|",
            f"| 1 | Point lookup `GET <id>` (20 ids) | hash index | {avg('index_cold_p50_ms'):.3f} | {avg('index_disk_reads'):.0f} pages | full scan: {avg('scan_cold_p50_ms'):.0f} ms, {ib['catalog_pages']:,} pages |",
            f"| 2 | `WHERE camera = 'drone'` | hash index | {w2['index_cold_p50_ms']:.1f} | {w2['index_disk_reads']} pages | full scan: {w2['scan_cold_p50_ms']:.0f} ms |",
            f"| 3 | `SIMILAR TO <image> LIMIT 10` | exact scan | {pick('exact scan', None)['p50_ms']:.3f} | {pick('exact scan', None)['candidates']:,} vectors | recall 1.0 by definition |",
            f"| 4 | same, approximate | HNSW ef=64 | {pick('HNSW', 'efSearch=64')['p50_ms']:.3f} | {pick('HNSW', 'efSearch=64')['candidates']:,} vectors | Recall@10 {pick('HNSW', 'efSearch=64')['recall@10']:.4f} |",
            ]
    for flt in ("camera = 'drone'",):
        r = [x for x in hy if x["filter"] == flt and x["strategy"] == "planner"][0]
        out.append(f"| 5 | `WHERE {flt} SIMILAR TO <image> LIMIT 10` | planner → {r['plan']} | {r['p50_ms']:.2f} | "
                   f"{r['vectors_compared']:,} vectors | Recall@10 {r['recall@10']:.3f} |")
    out += ["", "## Hybrid strategies across selectivity", "",
            "| Filter | Selectivity | Filter-first p50 | Vector-first p50 | VF recall | VF rounds | Planner chose | Faster? |",
            "|---|---|---|---|---|---|---|---|"]
    for flt in sorted({r["filter"] for r in hy}, key=lambda f: [r for r in hy if r["filter"] == f][0]["selectivity"]):
        g = {r["strategy"]: r for r in hy if r["filter"] == flt}
        out.append(f"| `{flt}` | {g['filter-first']['selectivity']:.2%} | {g['filter-first']['p50_ms']:.2f} ms | "
                   f"{g['vector-first']['p50_ms']:.2f} ms | {g['vector-first']['recall@10']:.3f} | "
                   f"{g['vector-first']['vf_rounds']:.1f} | {g['planner']['plan']} | "
                   f"{'yes' if g['planner']['planner_picked_faster'] else 'NO'} |")
    with open(os.path.join(R, "summary.md"), "w") as f:
        f.write("\n".join(out) + "\n")


def main():
    os.makedirs(FIG, exist_ok=True)
    fig1(); fig2(); fig3(); fig4(); summary()
    print("wrote", ", ".join(sorted(os.listdir(FIG))), "and results/summary.md")


if __name__ == "__main__":
    main()
