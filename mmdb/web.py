"""Sightline: a local web viewer for mmdb. Run queries and see what they select and how.

    python -m mmdb.web            # opens http://localhost:8513
    python -m mmdb.web --port 9000 --no-browser

What it shows
  * a filter sidebar on the right: Images/Audio, the active filters, every value in the
    dataset (scenes, sound categories, cameras, videos, tags) with counts, and examples
  * the query object or file you searched with (image, or a player + spectrogram for a WAV)
  * results: image thumbnails; ESC-50 clips as a spectrogram (matched second outlined) + player;
    1-s scene clips as their stored 8 x 13 MFCC grid with the paired video frame
  * how the query ran: each plan step with its row count, pages read, vectors compared,
    actual vs estimated time, and the plans the planner rejected

Every query goes through the same QueryEngine as the db> shell. Standard library
only, plus matplotlib/librosa (already installed) for the audio pictures.
"""
from __future__ import annotations

import argparse
import io
import json
import mimetypes
import os
import sys
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mmdb.db import Database  # noqa: E402
from mmdb.query.engine import QueryEngine  # noqa: E402
from mmdb.query.parser import FindQuery, QuerySyntaxError, parse  # noqa: E402

LOCK = threading.Lock()          # engine + buffer pools are not thread-safe
PLOT_LOCK = threading.Lock()     # neither is matplotlib
STATE: dict = {}
PIC_CACHE: dict = {}

# same meaning as the report's figures: blue = metadata work, orange = vector work
BLUE, ORANGE = "#2a78d6", "#eb6834"
RAMP = ["#f5f8fc", "#d5e4f6", "#a6c8ee", "#6ea6e2", "#3a84d9", "#1f62b0", "#14427a", "#0b2647"]

EXAMPLES = [
    ("Lookups", [
        ("Point lookup", "GET 513"),
        ("One video (hash index)", "FIND IMAGE WHERE source_video = 'river3' LIMIT 24"),
        ("Same, forced full scan", "FIND IMAGE WHERE source_video = 'river3' USING SCAN LIMIT 24"),
        ("One day (B+ tree)", "FIND IMAGE WHERE capture_time BETWEEN '2025-06-03' AND '2025-06-04' LIMIT 24"),
        ("Tags", "FIND IMAGE WHERE tags CONTAINS 'vehicle' AND scene = 'CITY' LIMIT 24"),
    ]),
    ("Similarity", [
        ("Similar image, HNSW", "FIND IMAGE SIMILAR TO 'images/beach/beach73.png' LIMIT 12"),
        ("Same, exact scan", "FIND IMAGE SIMILAR TO 'images/beach/beach73.png' USING EXACT LIMIT 12"),
        ("Audio of image 513", "FIND AUDIO SIMILAR TO 513 LIMIT 8"),
    ]),
    ("Hybrid", [
        ("Selective filter", "FIND IMAGE WHERE source_video = 'river3' SIMILAR TO 513 LIMIT 12"),
        ("Broad filter", "FIND IMAGE WHERE camera = 'drone' SIMILAR TO 8243 LIMIT 12"),
        ("Broad, forced filter-first", "FIND IMAGE WHERE camera = 'drone' SIMILAR TO 8243 USING FILTER_FIRST LIMIT 12"),
        ("Broad, forced vector-first", "FIND IMAGE WHERE camera = 'drone' SIMILAR TO 8243 USING VECTOR_FIRST LIMIT 12"),
        ("Planner's blind spot", "FIND IMAGE WHERE camera = 'drone' SIMILAR TO 513 USING VECTOR_FIRST LIMIT 12"),
    ]),
    ("Audio", [
        ("Sounds like a dog", "FIND AUDIO SIMILAR TO 'audio/1-100032-A-0.wav' LIMIT 8"),
        ("Dog, by segment", "FIND AUDIO WHERE category = 'dog' SIMILAR TO 'audio/1-100032-A-0.wav' BY SEGMENT LIMIT 8"),
        ("Rain clips", "FIND AUDIO WHERE category = 'rain' LIMIT 8"),
    ]),
]


# Attributes listed in the "What's in the dataset" panel: (attr, heading, where it comes from).
FACETS = [
    ("scene", "Scene", "scene videos: frames and their audio"),
    ("category", "Sound", "ESC-50 clips, by group"),
    ("camera", "Camera", "images only, synthetic"),
    ("environment", "Indoor or outdoor", "scene videos"),
    ("source_video", "Video", "scene videos, by scene"),
    ("major_category", "Sound group", "ESC-50 clips"),
    ("tags", "Tags", "matched with CONTAINS"),
    ("dataset", "Dataset", "where the object came from"),
]
GROUP_BY = {"category": "major_category", "source_video": "scene"}
LABELS = {"esc50": "ESC-50", "scene": "Scene videos"}


def _pretty(v: str) -> str:
    v = str(v).replace("_", " ").replace("-", " ")
    return v[:1].upper() + v[1:].lower() if v.isupper() else v[:1].upper() + v[1:]


def build_vocab(db) -> list[dict]:
    """Every value of each facet attribute, with how many images and audio objects have it."""
    import collections
    counts = {a: collections.defaultdict(lambda: {"IMAGE": 0, "AUDIO": 0}) for a, _, _ in FACETS}
    group = {a: {} for a in GROUP_BY}
    for _, rec in db.catalog.scan():
        mt = rec.get("media_type")
        for a, _, _ in FACETS:
            v = rec.get(a)
            for x in (v if isinstance(v, list) else [v]):
                if x is not None and mt in ("IMAGE", "AUDIO"):
                    counts[a][x][mt] += 1
        for a, g in GROUP_BY.items():
            if rec.get(a) is not None:
                group[a][rec[a]] = rec.get(g)
    db.reset_stats()
    natural = lambda v: (str(v).rstrip("0123456789"), int("0" + str(v)[len(str(v).rstrip("0123456789")):]))  # noqa: E731
    out = []
    for a, label, note in FACETS:
        vals = [{"v": v, "label": LABELS[v] if a == "dataset" else v if a == "source_video" else _pretty(v), "n": n,
                 "g": _pretty(group[a].get(v, "")) if a in group else None} for v, n in counts[a].items()]
        if a in GROUP_BY:
            vals.sort(key=lambda x: (x["g"] or "", natural(x["v"])))
        else:
            vals.sort(key=lambda x: -(x["n"]["IMAGE"] + x["n"]["AUDIO"]))
        out.append({"attr": a, "label": label, "note": note, "values": vals})
    return out


# ------------------------------------------------------------------ audio pictures
def _fig():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    fig, ax = plt.subplots(figsize=(3.6, 2.0), dpi=120)
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    return plt, fig, ax, LinearSegmentedColormap.from_list("mmdb", RAMP)


def _png(plt, fig, ax) -> bytes:
    ax.tick_params(labelsize=6.5, length=2, colors="#5b6573")
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout(pad=0.3)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", transparent=True)
    plt.close(fig)
    return buf.getvalue()


def wav_picture(path: str, seg: float | None) -> bytes:
    import librosa
    import numpy as np
    plt, fig, ax, cmap = _fig()
    y, sr = librosa.load(path, sr=22050, mono=True)
    S = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=sr, n_mels=64), ref=np.max)
    dur = len(y) / sr
    ax.imshow(S, aspect="auto", origin="lower", cmap=cmap, extent=[0, dur, 0, 64])
    ax.set_xlabel("seconds", fontsize=7, color="#5b6573")
    ax.set_yticks([])
    if seg is not None:
        from matplotlib.patches import Rectangle
        ax.add_patch(Rectangle((seg, 1), 1.0, 62, fill=False, edgecolor=ORANGE, linewidth=2.2))
    return _png(plt, fig, ax)


def mfcc_picture(rec: dict) -> bytes:
    from mmdb.storage.catalog import decode_inline
    plt, fig, ax, cmap = _fig()
    fig.set_size_inches(3.6, 1.25)
    m = decode_inline(rec["inline_payload"]).reshape(8, 13).T      # 13 coefficients x 8 windows
    ax.imshow(m, aspect="auto", origin="lower", cmap=cmap, extent=[0, 1, 0.5, 13.5])
    ax.set_xlabel("1 second, 8 windows", fontsize=6.5, color="#5b6573")
    ax.set_yticks([])
    return _png(plt, fig, ax)


def picture_for(key: str, make) -> bytes:
    if key not in PIC_CACHE:
        with PLOT_LOCK:
            PIC_CACHE[key] = make()
    return PIC_CACHE[key]


# ------------------------------------------------------------------ result shaping
def media_info(row: dict) -> dict:
    """How the page should draw one result row."""
    oid, loc = row["object_id"], row.get("location", "")
    if loc == "inline":
        return {"kind": "features", "pic": f"/pic/{oid}", "sound": f"/sound/{oid}?ctx=2",
                "frame": f"/media/{row['pair_id']}" if row.get("pair_id") else None}
    ext = os.path.splitext(loc)[1].lower()
    if ext in (".png", ".jpg", ".jpeg"):
        return {"kind": "image", "url": f"/media/{oid}"}
    if ext in (".wav", ".mp3", ".ogg", ".flac"):
        seg = row.get("best_segment_start")
        return {"kind": "audio", "url": f"/media/{oid}",
                "pic": f"/pic/{oid}" + (f"?seg={seg}" if seg is not None else "")}
    return {"kind": "file"}


def resolve_query_file(path: str):
    """Return 'root:relative' if the file sits under a configured media root."""
    db = STATE["db"]
    cands = [os.path.abspath(os.path.expanduser(path))]
    cands += [os.path.join(r, path) for r in db.media.roots.values()]
    for c in cands:
        if os.path.exists(c):
            for name, root in db.media.roots.items():
                if os.path.abspath(c).startswith(root + os.sep):
                    return f"{name}:{os.path.relpath(c, root)}"
    return None


def describe_query(text: str):
    """What the person searched with, for the 'searched with' card."""
    try:
        q = parse(text)
    except QuerySyntaxError:
        return None
    if not isinstance(q, FindQuery) or q.similar is None:
        return None
    s = q.similar
    if s.kind == "vector":
        return {"kind": "vector", "label": f"a {len(s.value)}-number vector"}
    if s.kind == "object":
        with LOCK:
            _, rec = STATE["db"].get(int(s.value))
        if rec is None:
            return None
        row = STATE["qe"]._row(rec)
        out = {"kind": "object", "row": row, "media": media_info(row)}
        if rec["media_type"] != q.media and rec.get("pair_id"):
            out["note"] = f"its paired {q.media.lower()} #{rec['pair_id']} is what gets compared"
        return out
    loc = resolve_query_file(s.value)
    ext = os.path.splitext(s.value)[1].lower()
    kind = "image" if ext in (".png", ".jpg", ".jpeg") else "audio"
    if loc is None:
        return {"kind": "file", "file_kind": kind, "label": s.value}
    return {"kind": "file", "file_kind": kind, "label": os.path.basename(s.value), "loc": loc,
            "url": f"/loc?l={loc}", "pic": f"/locpic?l={loc}" if kind == "audio" else None}


SOUND_CACHE: dict = {}
CURVE_X = [10 ** (-4 + 4 * i / 80) for i in range(81)]       # 0.01% .. 100%, log-spaced


def scene_sound(oid: int, ctx: int) -> bytes | None:
    """WAV rebuilt from the stored features of this second and up to `ctx` seconds
    either side from the same video (ids are consecutive seconds of one video)."""
    from mmdb.embed import sonify
    from mmdb.storage.catalog import decode_inline
    key = (oid, ctx)
    if key not in SOUND_CACHE:
        with LOCK:
            _, rec = STATE["db"].get(oid)
            if rec is None or rec.get("location") != "inline":
                return None
            feats = []
            for o in range(oid - ctx, oid + ctx + 1):
                _, r = STATE["db"].get(o)
                if r and r.get("location") == "inline" and r.get("source_video") == rec.get("source_video"):
                    feats.append(decode_inline(r["inline_payload"]))
        SOUND_CACHE[key] = sonify.wav_bytes(sonify.reconstruct(feats, seed=oid))
    return SOUND_CACHE[key]


def page_runs(pids) -> list[list[int]]:
    """Sorted page ids -> [[start, length], ...] so a full scan is one pair, not 2,989 numbers."""
    runs: list[list[int]] = []
    for p in sorted(pids):
        if runs and p == runs[-1][0] + runs[-1][1]:
            runs[-1][1] += 1
        else:
            runs.append([p, 1])
    return runs


def catalog_regions(db) -> list[dict]:
    """Where each kind of object sits in the catalog file (records were loaded in id order)."""
    out = []
    # ingest wrote each scene frame followed by its audio second, so those two kinds share pages
    for oid, label in ((1, "Scene frames + their audio, video by video"), (34505, "ESC-50 clips")):
        rid, rec = db.get(oid)
        if rid is not None:
            out.append({"label": label, "start": int(rid[0])})
    return out


def measured_points() -> dict:
    """Benchmark results to plot next to the planner's curves (results/*.json)."""
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
    out = {"meta": [], "hybrid": []}
    try:
        with open(os.path.join(root, "index_bench.json")) as f:
            for r in json.load(f)["rows"]:
                if r["workload"] != "point lookup":
                    out["meta"].append({"x": r["selectivity"], "label": r["query"],
                                        "index": r["index_cold_p50_ms"], "scan": r["scan_cold_p50_ms"]})
    except (OSError, KeyError, ValueError):
        pass
    try:
        with open(os.path.join(root, "hybrid_bench.json")) as f:
            rows = json.load(f)["rows"]
        by = {}
        for r in rows:
            d = by.setdefault(r["filter"], {"x": r["selectivity"], "label": r["filter"]})
            if r["strategy"] == "filter-first":
                d["filter_first"] = r["p50_ms"]
            elif r["strategy"] == "vector-first":
                d["vector_first"] = r["p50_ms"]
        out["hybrid"] = list(by.values())
    except (OSError, KeyError, ValueError):
        pass
    return out


def run_query(text: str) -> dict:
    db, qe = STATE["db"], STATE["qe"]
    with LOCK:
        res = qe.execute(text)
        touched = page_runs(db.catalog.stats.touched)
        try:
            curve = qe.cost_curve(parse(text), CURVE_X)
        except Exception:  # noqa: BLE001  (a curve is a nice-to-have, never a reason to fail the query)
            curve = None
    plan = res.plan
    coll = plan.info.get("coll")
    qdesc = describe_query(text)
    qloc = qdesc.get("loc") if qdesc else None
    qid = qdesc["row"]["object_id"] if qdesc and qdesc.get("kind") == "object" else None
    rows = [{**r, "media": media_info(r),
             "is_query": bool((qid is not None and (r["object_id"] == qid or r.get("pair_id") == qid))   # or its paired frame/audio
                              or (qloc and r.get("location") == qloc))}
            for r in res.rows]
    num = lambda v: float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v  # noqa: E731
    return {
        "rows": rows,
        "query": qdesc,
        "plan": {"strategy": plan.strategy, "est_cost": float(plan.est_cost), "est_rows": float(plan.est_rows),
                 "steps": [{"op": s.op, "detail": s.detail, "est_rows": num(s.est_rows)} for s in plan.steps],
                 "alternatives": {k: float(v) for k, v in plan.alternatives.items()}},
        "metrics": {k: num(v) for k, v in res.metrics.items()},
        "totals": {"catalog_pages": db.catalog.n_pages(), "objects": qe.stats.n("ALL"),
                   "collection": coll, "collection_size": len(db.vectors.get(coll)) if coll else None},
        "pages": touched,
        "regions": STATE["regions"],
        "curve": curve,
        "measured": (STATE["measured"]["hybrid"] if curve and curve["kind"] == "hybrid" and curve["media"] == "IMAGE"
                     else STATE["measured"]["meta"] if curve and curve["kind"] == "meta" else []),
    }


# ------------------------------------------------------------------ HTTP
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body: bytes, ctype: str, cache=True):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "max-age=3600" if cache else "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path):
        if not path or not os.path.exists(path):
            return self._send(404, b"no media file", "text/plain")
        with open(path, "rb") as f:
            self._send(200, f.read(), mimetypes.guess_type(path)[0] or "application/octet-stream")

    def _record(self, oid_text):
        try:
            oid = int(oid_text)
        except ValueError:
            return None
        with LOCK:
            return STATE["db"].get(oid)[1]

    def _loc_path(self, qs):
        loc = parse_qs(qs).get("l", [""])[0]
        if ":" not in loc:
            return None
        root, rel = loc.split(":", 1)
        base = STATE["db"].media.roots.get(root)
        if not base:
            return None
        path = os.path.abspath(os.path.join(base, rel))
        return path if path.startswith(base + os.sep) else None      # never leave the media root

    def do_GET(self):
        u = urlparse(self.path)
        try:
            if u.path == "/":
                return self._send(200, PAGE.replace("__EXAMPLES__", json.dumps(EXAMPLES)).replace("__VOCAB__", json.dumps(STATE["vocab"])).encode(),
                                  "text/html; charset=utf-8", cache=False)
            if u.path == "/api/query":
                q = parse_qs(u.query).get("q", [""])[0]
                try:
                    out = run_query(q)
                except QuerySyntaxError as e:
                    out = {"error": str(e)}
                except Exception as e:  # noqa: BLE001
                    out = {"error": f"{type(e).__name__}: {e}"}
                return self._send(200, json.dumps(out, default=str).encode(), "application/json", cache=False)
            if u.path.startswith("/media/"):
                rec = self._record(u.path.split("/")[2])
                return self._file(STATE["db"].media.resolve(rec["location"]) if rec else None)
            if u.path.startswith("/pic/"):
                rec = self._record(u.path.split("/")[2])
                if rec is None or rec["media_type"] != "AUDIO":
                    return self._send(404, b"no audio", "text/plain")
                seg = parse_qs(u.query).get("seg", [None])[0]
                seg = float(seg) if seg not in (None, "None") else None
                if rec["location"] == "inline":
                    png = picture_for(f"m{rec['object_id']}", lambda: mfcc_picture(rec))
                else:
                    path = STATE["db"].media.resolve(rec["location"])
                    png = picture_for(f"w{rec['object_id']}:{seg}", lambda: wav_picture(path, seg))
                return self._send(200, png, "image/png")
            if u.path == "/loc":
                return self._file(self._loc_path(u.query))
            if u.path.startswith("/sound/"):
                try:
                    oid = int(u.path.split("/")[2])
                    ctx = max(0, min(5, int(parse_qs(u.query).get("ctx", ["0"])[0])))
                except ValueError:
                    return self._send(404, b"bad id", "text/plain")
                wav = scene_sound(oid, ctx)
                return self._send(200, wav, "audio/wav") if wav else self._send(404, b"no features", "text/plain")
            if u.path == "/locpic":
                path = self._loc_path(u.query)
                if not path:
                    return self._send(404, b"not found", "text/plain")
                return self._send(200, picture_for("f" + path, lambda: wav_picture(path, None)), "image/png")
        except BrokenPipeError:
            return
        self._send(404, b"not found", "text/plain")


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Sightline · mmdb</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=DM+Sans:opsz,wght@9..40,400;9..40,500;9..40,600;9..40,700&family=DM+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
:root{
  --paper:#eef1f4; --surface:#ffffff; --ink:#1b2430; --ink-2:#5b6573; --ink-3:#8a93a0; --rule:#d9dee5;
  --meta:#2a78d6; --meta-soft:#e3eefb; --vec:#eb6834; --vec-soft:#fde9df; --bad:#b42318;
  --sans:"DM Sans",system-ui,-apple-system,"Segoe UI",sans-serif; --mono:"DM Mono",ui-monospace,Menlo,monospace;
}
*{box-sizing:border-box}
html{background:var(--paper)}
body{margin:0;color:var(--ink);font:14px/1.45 var(--sans);font-optical-sizing:auto}
button{font:inherit;color:inherit;cursor:pointer}
:focus-visible{outline:2px solid var(--meta);outline-offset:2px}
.wrap{max-width:1440px;margin:0 auto;padding:0 28px}

/* query bar */
.top{background:var(--surface);border-bottom:1px solid var(--rule)}
.bar{display:flex;align-items:center;gap:18px;padding:18px 0 14px}
.brand{font-weight:700;font-size:20px;letter-spacing:-.02em;white-space:nowrap}
.brand small{display:block;font-weight:500;font-size:12px;color:var(--ink-3);letter-spacing:0}
form{flex:1;display:flex;gap:10px}
#q{flex:1;min-width:0;font:15px var(--mono);padding:12px 14px;border:1.5px solid var(--rule);border-radius:10px;background:#fbfcfd;color:var(--ink)}
#q:focus{border-color:var(--meta);outline:none;background:#fff}
.run{background:var(--ink);color:#fff;border:0;border-radius:10px;padding:0 22px;font-weight:600}
.run:hover{background:#2c3846}
.layout{display:grid;grid-template-columns:minmax(0,1fr) 340px;gap:24px;align-items:start}

/* right-hand sidebar: filters, dataset values, examples */
.filters{position:sticky;top:0;max-height:100vh;overflow:auto;overscroll-behavior:contain;padding:22px 2px 28px;display:flex;flex-direction:column;gap:14px}
.fpanel h2{font-size:15px;font-weight:700;letter-spacing:-.01em;margin:0}
.fhead{display:flex;justify-content:space-between;align-items:baseline}
.link{border:0;background:none;padding:0;color:var(--meta);font-size:13px;font-weight:500}
.link:hover{text-decoration:underline}
.seg{display:grid;grid-template-columns:1fr 1fr;background:#edf0f3;border-radius:10px;padding:3px;margin:12px 0 10px}
.seg button{border:0;background:transparent;border-radius:8px;padding:6px;font-weight:600;font-size:13.5px;color:var(--ink-2)}
.seg button[aria-pressed=true]{background:#fff;color:var(--ink);box-shadow:0 1px 2px rgba(0,0,0,.14)}
.active{display:flex;flex-wrap:wrap;gap:6px}
.pill{display:inline-flex;align-items:center;gap:6px;background:var(--meta-soft);color:#174a8a;border-radius:999px;padding:3px 3px 3px 10px;font-size:13px;max-width:100%}
.pill span{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.pill.sim{background:var(--vec-soft);color:#8a3413}
.pill button{flex:none;border:0;background:rgba(255,255,255,.75);border-radius:999px;width:20px;height:20px;line-height:1;font-size:14px;padding:0}
.hint{font-size:12.5px;color:var(--ink-3);margin:0}
#vs{width:100%;font:14px var(--sans);padding:8px 11px;border:1.5px solid var(--rule);border-radius:9px;margin:12px 0 6px;background:#fbfcfd;color:var(--ink)}
#vs:focus{border-color:var(--meta);outline:none;background:#fff}
.facet{border-top:1px solid var(--rule);padding:9px 0}
.facet summary{display:flex;align-items:baseline;gap:8px;cursor:pointer;list-style:none;font-weight:600;font-size:13.5px}
.facet summary::-webkit-details-marker{display:none}
.facet summary::before{content:"";flex:none;width:6px;height:6px;border-right:1.5px solid var(--ink-3);border-bottom:1.5px solid var(--ink-3);transform:translateY(-2px) rotate(-45deg);transition:transform .15s}
.facet[open] summary::before{transform:translateY(-3px) rotate(45deg)}
.facet summary .meta{margin-left:auto;font-weight:400;font-size:12px;color:var(--ink-3);text-align:right}
.vals{display:flex;flex-wrap:wrap;gap:5px;margin-top:8px}
.grp{width:100%;font-size:11.5px;font-weight:600;color:var(--ink-3);margin:6px 0 0}
.grp:first-child{margin-top:0}
.val{display:inline-flex;gap:6px;align-items:baseline;border:1px solid var(--rule);background:#fff;border-radius:7px;padding:3px 8px;font-size:12.5px;color:var(--ink)}
.val small{color:var(--ink-3);font-variant-numeric:tabular-nums;font-size:11px}
.val:hover{border-color:var(--meta)}
.val.other{color:var(--ink-3);border-style:dashed}
.val[aria-pressed=true]{background:var(--meta);border-color:var(--meta);border-style:solid;color:#fff}
.val[aria-pressed=true] small{color:#d6e6fa}
.val mark{background:#fff1b8;color:inherit;border-radius:2px}
.fpanel summary.exh{list-style:none;cursor:pointer;display:flex;justify-content:space-between;align-items:baseline}
.fpanel summary.exh::-webkit-details-marker{display:none}
.exgroups{display:grid;gap:12px;margin-top:10px}
.group h3{font-size:12.5px;font-weight:600;color:var(--ink-3);margin:0 0 6px}
.group div{display:flex;flex-wrap:wrap;gap:6px}
.chip{border:1px solid var(--rule);background:#fff;border-radius:999px;padding:4px 11px;font-size:13px;color:var(--ink-2)}
.chip:hover{border-color:var(--ink-3);color:var(--ink)}
.chip[aria-pressed=true]{background:var(--ink);border-color:var(--ink);color:#fff}

/* how it ran: the flow strip */
.flow{padding:4px 0 8px}
.summary{display:flex;align-items:center;gap:14px;flex-wrap:wrap;padding:16px 0 4px}
.summary .sq{display:flex;align-items:center;gap:10px;background:var(--surface);border:1px solid var(--rule);border-radius:10px;padding:5px 10px 5px 5px;max-width:360px}
.summary .sq img{height:52px;width:auto;max-width:120px;border-radius:6px;display:block;object-fit:cover}
.summary .sq .thumbwrap .play{left:4px;bottom:4px;padding:3px 8px 3px 5px;font-size:11.5px}
.summary .sq .what{font-size:12.5px;line-height:1.3}
.summary .sq .what b{display:block;font-size:13.5px}
.summary .sq audio{display:none}
.sline{display:flex;flex-direction:column;gap:5px;min-width:0;flex:1}
.sline h2{font-size:19px;font-weight:700;letter-spacing:-.01em;margin:0}
.sline h2 small{font-size:13px;font-weight:500;color:var(--ink-2);margin-left:10px;letter-spacing:0}
.stats{display:flex;flex-wrap:wrap;gap:6px}
.stat{background:var(--surface);border:1px solid var(--rule);border-radius:7px;padding:2px 8px;font-size:12.5px;color:var(--ink-2);font-variant-numeric:tabular-nums}
.stat b{color:var(--ink);font-weight:600}
.stat.vec b{color:#b8471a}
.howlink{border:1px solid var(--rule);background:var(--surface);border-radius:8px;padding:6px 12px;font-size:13px;font-weight:600;white-space:nowrap}
.howlink:hover{border-color:var(--ink-3)}
.howran{border-top:1px solid var(--rule);padding:12px 0 50px}
.howran>summary{list-style:none;cursor:pointer;display:flex;align-items:baseline;gap:12px;padding:6px 0}
.howran>summary::-webkit-details-marker{display:none}
.howran>summary h2{font-size:17px;margin:0}
.howran>summary span{font-size:12.5px;color:var(--ink-3)}
.howran>summary::before{content:"";width:7px;height:7px;border-right:1.5px solid var(--ink-2);border-bottom:1.5px solid var(--ink-2);transform:translateY(-3px) rotate(-45deg);transition:transform .15s}
.howran[open]>summary::before{transform:translateY(-4px) rotate(45deg)}
.isq{background:var(--vec)!important}
.headline{display:flex;align-items:baseline;gap:16px;flex-wrap:wrap;margin-bottom:14px}
.strategy{font-size:26px;font-weight:700;letter-spacing:-.02em;margin:0}
.timing{color:var(--ink-2);font-size:14px}
.timing b{color:var(--ink);font-weight:600}
.steps{display:flex;gap:0;align-items:stretch;overflow-x:auto;padding-bottom:4px}
.step{flex:1 1 0;min-width:150px;position:relative;padding:12px 26px 12px 14px;background:var(--surface);
      border:1px solid var(--rule);border-right:0}
.step:first-child{border-radius:12px 0 0 12px}
.step:last-child{border-right:1px solid var(--rule);border-radius:0 12px 12px 0;padding-right:14px}
.step:not(:last-child)::after{content:"";position:absolute;right:-9px;top:50%;width:16px;height:16px;z-index:1;
      background:var(--surface);border-top:1px solid var(--rule);border-right:1px solid var(--rule);transform:translateY(-50%) rotate(45deg)}
.step .op{font-weight:600;font-size:14px}
.step .det{font:12px var(--mono);color:var(--ink-2);margin-top:2px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.step .n{font-size:22px;font-weight:700;letter-spacing:-.02em;margin-top:8px;font-variant-numeric:tabular-nums}
.step .n small{font-size:12px;font-weight:500;color:var(--ink-2);letter-spacing:0;margin-left:4px}
.step .track{height:6px;border-radius:3px;background:#edf0f3;margin-top:6px}
.step .fill{height:100%;border-radius:3px;background:var(--meta)}
.step.vec .fill{background:var(--vec)}
.step.final{background:var(--ink);color:#fff;border-color:var(--ink)}
.step.final .det,.step.final .n small{color:#c3cad3}
.step.final .track{background:#3a4553}.step.final .fill{background:#fff}
.side{display:grid;grid-template-columns:minmax(0,1.2fr) minmax(0,1fr);gap:18px;margin-top:14px}
.panel{background:var(--surface);border:1px solid var(--rule);border-radius:12px;padding:14px 16px}
.panel h4{font-size:13px;font-weight:600;color:var(--ink-2);margin:0 0 10px}
.meter{margin:8px 0}
.meter .lab{display:flex;justify-content:space-between;gap:10px;font-size:13.5px}
.meter .lab span:last-child{color:var(--ink-2);font-variant-numeric:tabular-nums}
.meter .track{height:8px;border-radius:4px;background:#edf0f3;margin-top:4px;overflow:hidden}
.meter .fill{height:100%;background:var(--meta);min-width:3px}
.meter.vec .fill{background:var(--vec)}
.alts .row{display:grid;grid-template-columns:minmax(0,1fr) 92px;gap:10px;align-items:center;padding:5px 0;font-size:13.5px}
.alts .row .name{display:flex;flex-direction:column}
.alts .row .bar2{height:6px;border-radius:3px;background:#cfd5dd;margin-top:4px}
.alts .row.chosen .bar2{background:var(--ink)}
.alts .row.chosen{font-weight:600}
.alts .row .cost{text-align:right;color:var(--ink-2);font-variant-numeric:tabular-nums}
.note{font-size:13px;color:var(--ink-2);margin-top:8px}
.side2{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.25fr);gap:18px;margin-top:18px}
.pmap canvas{display:block;width:100%;image-rendering:pixelated;border-radius:6px;background:#f3f5f8}
.pmap .regions{position:relative;height:16px;font-size:11px;color:var(--ink-3);margin-top:4px}
.pmap .regions span{position:absolute;top:0;white-space:nowrap;border-left:1px solid var(--ink-3);padding-left:4px}
.legend{display:flex;flex-wrap:wrap;gap:12px;font-size:12px;color:var(--ink-2);margin-top:6px}
.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}
.curve svg{display:block;width:100%;height:auto;overflow:visible}
.curve svg text{font:11px var(--sans);fill:var(--ink-2)}
.curve .axis{stroke:#cfd5dd}
.curve .grid{stroke:#edf0f3}
.curve input[type=range]{width:100%;margin:8px 0 2px;accent-color:var(--ink)}
.readout{font-size:13.5px;margin-top:2px}
.readout b{font-variant-numeric:tabular-nums}
.thumbwrap{position:relative}
.play{position:absolute;left:8px;bottom:8px;display:flex;align-items:center;gap:7px;border:0;border-radius:999px;
      background:rgba(27,36,48,.86);color:#fff;font-size:12.5px;font-weight:600;padding:5px 12px 5px 8px}
.play:hover{background:var(--ink)}
.play svg{width:16px;height:16px;fill:#fff}
.rebuilt{font-size:11.5px;color:var(--ink-2);padding:6px 10px 0}

/* results */
.results{padding:12px 0 22px}
.searched .panel{padding:12px;display:grid;grid-template-columns:auto minmax(0,1fr);gap:16px;align-items:center;margin-bottom:18px}
.searched .vis{width:130px;display:grid;gap:6px}
.searched .vis.wide{width:260px}
.searched img{width:100%;border-radius:8px;display:block}
.searched .what{font-size:15px;font-weight:600}
.searched .sub{font-size:13px;color:var(--ink-2)}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(168px,1fr));gap:12px}
.count{font-size:14px;color:var(--ink-2);margin:0 0 10px}
.count b{color:var(--ink)}
.card{background:var(--surface);border:1px solid var(--rule);border-radius:12px;overflow:hidden;display:flex;flex-direction:column}
.thumb{position:relative;display:block;width:100%;border:0;padding:0;background:#dfe4ea}
.thumb img{display:block;width:100%;aspect-ratio:1;object-fit:cover}
.rank{position:absolute;left:8px;top:8px;background:rgba(27,36,48,.86);color:#fff;font-size:12px;font-weight:600;
      border-radius:999px;padding:2px 9px}
.spec{background:#f6f8fb;padding:10px 8px 4px}
.spec img{display:block;width:100%;aspect-ratio:auto;object-fit:contain}
.badge{position:absolute;right:8px;bottom:8px;background:rgba(27,36,48,.86);color:#fff;font-size:11.5px;border-radius:6px;padding:2px 7px}
.strip{background:#f6f8fb;border-top:1px solid var(--rule);padding:6px 8px 2px}
.strip-label{font-size:11.5px;color:var(--ink-2);margin:0 0 2px 2px}
.strip img{display:block;width:100%}
.spec .frame{position:absolute;right:8px;top:8px;width:58px;height:58px;border-radius:6px;object-fit:cover;border:2px solid #fff;box-shadow:0 1px 4px rgba(0,0,0,.2)}
audio{width:100%;height:30px;display:block}
.body{padding:8px 10px 10px;display:flex;flex-direction:column;gap:5px;flex:1}
.title{display:flex;justify-content:space-between;align-items:baseline;gap:8px}
.title b{font-size:14px;line-height:1.25}
.title .id{font-size:11.5px;white-space:nowrap;color:var(--ink-3);font-variant-numeric:tabular-nums}
.score{display:flex;align-items:center;gap:8px;font-size:12.5px;color:var(--ink-2);font-variant-numeric:tabular-nums}
.score .track{flex:1;height:5px;border-radius:3px;background:#edf0f3}
.score .fill{height:100%;border-radius:3px;background:var(--vec)}
.facts{font-size:12px;color:var(--ink-2);display:grid;gap:1px}
.tags{display:flex;flex-wrap:wrap;gap:4px}
.tag{font-size:11.5px;background:#f0f2f5;border:0;border-radius:6px;padding:1px 7px;color:var(--ink-2)}
button.tag:hover{background:var(--meta-soft);color:#174a8a}
.more{align-self:flex-start;margin-top:auto;border:1px solid var(--rule);background:#fff;border-radius:7px;font-size:12px;padding:3px 9px}
.more:hover{border-color:var(--ink-3)}
.empty,.error{background:var(--surface);border:1px dashed var(--rule);border-radius:12px;padding:30px;color:var(--ink-2);text-align:center}
.error{color:var(--bad);text-align:left;white-space:pre-wrap;font:13px var(--mono);border-style:solid}
.only-explain{color:var(--ink-2)}

/* enlarge */
dialog{border:0;border-radius:14px;padding:0;max-width:min(92vw,980px);box-shadow:0 20px 60px rgba(0,0,0,.35)}
dialog::backdrop{background:rgba(15,20,28,.6)}
.dlg{display:grid;grid-template-columns:minmax(0,1.4fr) minmax(0,1fr)}
.dlg img{width:100%;display:block}
.dlg dl{margin:0;padding:18px 20px;display:grid;grid-template-columns:auto 1fr;gap:4px 14px;font-size:13.5px;align-content:start}
.dlg dt{color:var(--ink-3)}.dlg dd{margin:0;word-break:break-word}
dialog .x{position:absolute;right:12px;top:12px;box-shadow:0 1px 4px rgba(0,0,0,.25);border:0;background:rgba(255,255,255,.9);border-radius:999px;width:32px;height:32px;font-size:18px}

@media (max-width:1100px){.side,.side2{grid-template-columns:1fr}}
@media (max-width:900px){.layout{grid-template-columns:minmax(0,1fr)}.filters{position:static;max-height:none;overflow:visible;padding-bottom:0}}
@media (max-width:640px){.wrap{padding:0 16px}.bar{flex-direction:column;align-items:stretch}
  .dlg{grid-template-columns:1fr}.searched .vis,.searched .vis.wide{width:110px}}
@media (prefers-reduced-motion:no-preference){.fill{transition:width .5s ease}}
</style></head><body>
<div class="top"><div class="wrap">
  <div class="bar"><div class="brand">Sightline<small>Visual query explorer for the mmdb engine</small></div>
    <form id="f"><input id="q" spellcheck="false" autocomplete="off" aria-label="Query">
    <button class="run" type="submit">Run query</button></form></div>
</div></div>
<div class="wrap layout">
  <main>
    <section class="summary" id="summary" aria-live="polite"></section>
    <section class="results"><div id="out"></div></section>
    <details class="howran" id="howran" open><summary><h2>How this query ran</h2><span>plan steps, pages read, the plans compared, page map, selectivity chart</span></summary><section class="flow" id="flow"></section></details>
  </main>
  <aside class="filters" aria-label="Filters">
    <div class="panel fpanel">
      <div class="fhead"><h2>Filters</h2><button class="link" id="clear" type="button">Clear all</button></div>
      <div class="seg" role="group" aria-label="Search images or audio"><button type="button" data-m="IMAGE">Images</button><button type="button" data-m="AUDIO">Audio</button></div>
      <div class="active" id="active"></div>
    </div>
    <div class="panel fpanel">
      <h2>What's in the dataset</h2>
      <input id="vs" type="search" autocomplete="off" spellcheck="false" placeholder="Search values: dog, river, drone…" aria-label="Search dataset values">
      <p class="hint" id="vshint">Click a value to filter by it.</p>
      <div id="facets"></div>
    </div>
    <details class="panel fpanel" open><summary class="exh"><h2>Example queries</h2></summary><nav class="exgroups" id="ex" aria-label="Example queries"></nav></details>
  </aside>
</div>
<dialog id="dlg"><div class="dlg" id="dlgbody"></div><button class="x" onclick="dlg.close()" aria-label="Close">×</button></dialog>
<script>
const EX=__EXAMPLES__, VOCAB=__VOCAB__, $=s=>document.querySelector(s);
const esc=s=>String(s??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const n=(v,d=0)=>v==null?"–":Number(v).toLocaleString(undefined,{maximumFractionDigits:d});
const ms=v=>v==null?"–":(v<1?n(v,2):v<100?n(v,1):n(v,0))+" ms";
let ROWS=[];
const cap=s=>s.charAt(0).toUpperCase()+s.slice(1);
const label=x=>cap(String(x.scene||x.category||"").toLowerCase().replace(/[-_]/g," "));
function nice(s){                    // planner names -> sentence case: "HYBRID VECTOR-FIRST (hnsw)" -> "Hybrid, vector-first (HNSW)"
  let t=String(s).toLowerCase().replace("hybrid ","hybrid, ").replace(/\((hnsw|ivf)\)/,(_,a)=>"("+a.toUpperCase()+")").replace("ann search","ANN search");
  return cap(t)}
$("#ex").innerHTML=EX.map(([g,items])=>`<div class="group"><h3>${esc(g)}</h3><div>${items.map(([l,q])=>`<button class="chip" type="button" data-q="${esc(q)}" title="${esc(q)}">${esc(l)}</button>`).join("")}</div></div>`).join("");
document.querySelectorAll(".chip").forEach(b=>b.onclick=()=>run(b.dataset.q));
$("#f").onsubmit=e=>{e.preventDefault();run($("#q").value)};
const VEC=new Set(["ExactVectorScan","HNSWSearch","IVFSearch","CollapseSegments"]);

// ---------------------------------------------------------------- filter builder
// B mirrors the query box: which media, which attr = value filters, and what it is similar to.
const B={media:"IMAGE",filters:[],similar:null};
const FACET=Object.fromEntries(VOCAB.map(f=>[f.attr,f]));
const OPEN=new Set(["scene","category","camera"]);
const MNAME={IMAGE:"Images",AUDIO:"Audio"};
const findVal=(attr,v)=>FACET[attr]&&FACET[attr].values.find(x=>String(x.v).toLowerCase()===String(v).toLowerCase());
const has=(attr,v,m)=>{const x=findVal(attr,v);return !x||m==="OBJECT"||x.n[m]>0};
const count=x=>B.media==="OBJECT"?x.n.IMAGE+x.n.AUDIO:x.n[B.media];
const clause=f=>f.attr==="tags"?`tags CONTAINS '${f.v}'`:`${f.attr} = '${f.v}'`;
const fileKind=s=>/^'.*\.(png|jpe?g)'$/i.test(s)?"IMAGE":/^'.*\.(wav|mp3|ogg|flac)'$/i.test(s)?"AUDIO":null;

function compose(){
  let q=`FIND ${B.media}`;
  if(B.filters.length)q+=` WHERE ${B.filters.map(clause).join(" AND ")}`;
  if(B.similar)q+=` SIMILAR TO ${B.similar}`;
  return q+` LIMIT ${B.similar?12:24}`;
}
function syncFrom(q){                     // read the typed query back into the builder
  const m=/^\s*(?:EXPLAIN\s+)?FIND\s+(IMAGE|AUDIO|OBJECT)\b/i.exec(q);
  B.filters=[];B.similar=null;
  if(!m)return;
  B.media=m[1].toUpperCase();
  const where=q.split(/\bSIMILAR\s+TO\b/i)[0], re=/\b(\w+)\s*(=|CONTAINS)\s*'([^']*)'/gi;
  let x;while((x=re.exec(where))){const a=x[1].toLowerCase();if(FACET[a]){const v=findVal(a,x[3]);B.filters.push({attr:a,v:v?v.v:x[3]})}}
  const s=/\bSIMILAR\s+TO\s+('[^']*'|\d+|\[[^\]]*\])/i.exec(q);
  if(s)B.similar=s[1];
}
function setMedia(m){
  if(m===B.media)return;
  B.media=m;
  B.filters=B.filters.filter(f=>has(f.attr,f.v,m));            // drop filters the other media can't satisfy
  const k=B.similar&&fileKind(B.similar);if(k&&k!==m)B.similar=null;
}
const SRC={category:"esc50",major_category:"esc50",scene:"scene",environment:"scene",source_video:"scene",camera:"scene"};
const srcOf=f=>f.attr==="dataset"?f.v:SRC[f.attr];
function toggle(attr,v){
  const i=B.filters.findIndex(f=>f.attr===attr&&f.v===v);
  if(i>=0)B.filters.splice(i,1);
  else{
    if(!has(attr,v,B.media)){const x=findVal(attr,v);setMedia(x.n.IMAGE>0?"IMAGE":"AUDIO");B.similar=null}  // e.g. a sound category: switch to audio
    if(attr!=="tags")B.filters=B.filters.filter(f=>f.attr!==attr);   // one value per attribute; tags stack
    const src=srcOf({attr,v});                                       // a scene filter and an ESC-50 filter never both match
    if(src)B.filters=B.filters.filter(f=>!srcOf(f)||srcOf(f)===src);
    B.filters.push({attr,v});
  }
  run(compose(),true);
}
function labelOf(attr,v){const x=findVal(attr,v);return x?x.label:v}
function renderBuilder(){
  document.querySelectorAll(".seg button").forEach(b=>b.setAttribute("aria-pressed",b.dataset.m===B.media));
  const pills=B.filters.map((f,i)=>`<span class="pill" title="${esc(clause(f))}"><span>${esc(FACET[f.attr].label)}: <b>${esc(labelOf(f.attr,f.v))}</b></span><button type="button" data-rm="${i}" aria-label="Remove ${esc(clause(f))}">×</button></span>`);
  if(B.similar){const s=B.similar.replace(/^'|'$/g,"");pills.push(`<span class="pill sim" title="SIMILAR TO ${esc(B.similar)}"><span>Similar to <b>${/^\d+$/.test(s)?"#"+s:esc(s.split("/").pop())}</b></span><button type="button" data-rm="sim" aria-label="Stop searching by similarity">×</button></span>`)}
  $("#active").innerHTML=pills.length?pills.join(""):`<p class="hint">No filters yet. Pick values below, or type a query above.</p>`;
  renderFacets();
}
function hl(text,s){if(!s)return esc(text);const i=text.toLowerCase().indexOf(s);return i<0?esc(text):esc(text.slice(0,i))+"<mark>"+esc(text.slice(i,i+s.length))+"</mark>"+esc(text.slice(i+s.length))}
function renderFacets(){
  const s=$("#vs").value.trim().toLowerCase();let shown=0;
  const order=[...VOCAB].sort((a,b)=>(B.media!=="OBJECT"&&!a.values.some(x=>x.n[B.media]))-(B.media!=="OBJECT"&&!b.values.some(x=>x.n[B.media])));
  const html=order.map(f=>{
    let vals=f.values;
    if(s)vals=vals.filter(x=>x.label.toLowerCase().includes(s)||String(x.v).toLowerCase().includes(s)||(x.g||"").toLowerCase().includes(s));
    if(!vals.length)return "";
    shown+=vals.length;
    const inMedia=vals.filter(x=>count(x)>0).length;
    vals=[...vals].sort((a,b)=>f.values.indexOf(a)-f.values.indexOf(b));
    let g=null,body="";
    for(const x of vals){
      if(x.g!=null&&x.g!==g){g=x.g;body+=`<div class="grp">${esc(g)}</div>`}
      const on=B.filters.some(y=>y.attr===f.attr&&y.v===x.v), c=count(x), other=!c;
      const where=other?(x.n.IMAGE?"Images":"Audio"):"";
      body+=`<button type="button" class="val${other?" other":""}" aria-pressed="${on}" data-a="${esc(f.attr)}" data-v="${esc(x.v)}" title="${esc(clause({attr:f.attr,v:x.v}))}${other?` (only in ${where}; switches to ${where})`:""}">${hl(x.label,s)}<small>${other?esc(where.toLowerCase()):n(c)}</small></button>`;
    }
    const meta=s?`${vals.length} match${vals.length>1?"es":""}`:B.media!=="OBJECT"&&!inMedia?`not in ${MNAME[B.media].toLowerCase()}`:`${f.values.length} values`;
    return `<details class="facet" data-a="${esc(f.attr)}" ${s||(OPEN.has(f.attr)&&inMedia)?"open":""}><summary>${esc(f.label)}<span class="meta">${esc(meta)}</span></summary><p class="hint" style="margin-top:2px">${esc(f.note)}</p><div class="vals">${body}</div></details>`;
  }).join("");
  $("#facets").innerHTML=html||`<p class="hint">Nothing in the dataset matches “${esc(s)}”.</p>`;
  $("#vshint").textContent=s?(shown===1?"Press Enter to filter by it.":`${shown} values match. Enter picks the first.`):"Click a value to filter by it.";
}
$("#facets").addEventListener("click",e=>{const b=e.target.closest(".val");if(b)toggle(b.dataset.a,b.dataset.v)});
$("#facets").addEventListener("toggle",e=>{const d=e.target;if(!$("#vs").value.trim()){d.open?OPEN.add(d.dataset.a):OPEN.delete(d.dataset.a)}},true);
$("#active").addEventListener("click",e=>{const b=e.target.closest("[data-rm]");if(!b)return;
  if(b.dataset.rm==="sim")B.similar=null;else B.filters.splice(+b.dataset.rm,1);run(compose(),true)});
document.querySelectorAll(".seg button").forEach(b=>b.onclick=()=>{if(b.dataset.m!==B.media){setMedia(b.dataset.m);run(compose(),true)}});
$("#clear").onclick=()=>{B.filters=[];B.similar=null;$("#vs").value="";run(compose(),true)};
$("#vs").addEventListener("input",renderFacets);
$("#vs").addEventListener("keydown",e=>{if(e.key!=="Enter")return;e.preventDefault();
  const s=$("#vs").value.trim().toLowerCase(),v=[...document.querySelectorAll("#facets .val")];
  const exact=VOCAB.map(f=>[f.attr,f.values.find(x=>String(x.v).toLowerCase()===s||x.label.toLowerCase()===s)]).find(([,x])=>x);  // first facet wins: Sound before Tags
  const pick=(exact&&v.find(b=>b.dataset.a===exact[0]&&b.dataset.v===String(exact[1].v)))||v[0];
  if(pick){$("#vs").value="";pick.click()}});
function addTag(t){if(!B.filters.some(f=>f.attr==="tags"&&f.v===t))toggle("tags",t)}

async function run(q,built){
  if(!built)syncFrom(q);
  renderBuilder();
  $("#q").value=q;
  document.querySelectorAll(".chip").forEach(b=>b.setAttribute("aria-pressed",b.dataset.q===q));
  $("#out").innerHTML=`<div class="empty">Running…</div>`;
  let r; try{r=await fetch("/api/query?q="+encodeURIComponent(q)).then(r=>r.json())}catch(e){r={error:"The viewer stopped responding. Check the terminal where python -m mmdb.web is running."}}
  if(r.error){$("#flow").innerHTML="";$("#summary").innerHTML="";$("#out").innerHTML=`<div class="error">${esc(r.error)}</div>`;return}
  ROWS=r.rows; summary(r); results(r); flow(r);
}

function stepActual(s,m,i,last){            // the measured count for a step, where we have one
  if(s.op==="SeqScan")return [m.records_examined,"records"];
  if(s.op==="FetchRecords"||s.op==="FetchRecord")return [m.records_examined,"records"];
  if(VEC.has(s.op)&&s.op!=="CollapseSegments")return [m.vectors_compared,"vectors compared"];
  if(s.op==="Filter"&&m.candidates!=null)return [m.candidates,"candidates"];
  return [null,null];
}
function flow(r){
  const p=r.plan,m=r.metrics,t=r.totals,explain=!!m.explain_only;
  const steps=p.steps.filter(s=>s.op!=="Repeat");
  const vals=steps.map((s,i)=>{const [a,u]=explain?[null,null]:stepActual(s,m,i);return {s,a,u,v:a??s.est_rows}});
  if(!explain)vals.push({s:{op:"Results",detail:`LIMIT / top-k`},a:m.rows,u:"rows",v:m.rows,final:true});
  const max=Math.max(1,...vals.map(x=>x.v||0)), w=v=>v?Math.max(3,100*Math.log10(v+1)/Math.log10(max+1)):0;
  let h="";
  h+=`<div class="steps">${vals.map(x=>`<div class="step ${VEC.has(x.s.op)?"vec":""} ${x.final?"final":""}">
     <div class="op">${esc(x.s.op)}</div><div class="det" title="${esc(x.s.detail)}">${esc(x.s.detail||" ")}</div>
     <div class="n">${x.a!=null?n(x.a):x.s.est_rows==null?"–":"~"+n(x.s.est_rows)}<small>${x.a!=null?esc(x.u):x.s.est_rows==null?"":"rows est."}</small></div>
     <div class="track"><div class="fill" style="width:${w(x.v)}%"></div></div></div>`).join("")}</div>`;
  const rounds=p.steps.some(s=>s.op==="Repeat")&&m.iterations?`<div class="note">Vector-first needed <b>${n(m.iterations)}</b> round${m.iterations>1?"s":""} (final k′ = ${n(m.final_kprime)}) to find enough matches that pass the filter.</div>`:"";
  let side=`<div class="panel"><h4>What this query touched</h4>`;
  if(!explain){
    const cp=m.catalog_pages_read??m.catalog_pages??0,tp=t.catalog_pages;
    side+=`<div class="meter"><div class="lab"><span>Catalog pages read</span><span>${n(cp)} of ${n(tp)} (${n(100*cp/tp,cp/tp<.01?1:0)}%)</span></div><div class="track"><div class="fill" style="width:${Math.min(100,100*cp/tp)}%"></div></div></div>`;
    if(m.vectors_compared!=null&&t.collection_size)side+=`<div class="meter vec"><div class="lab"><span>Vectors compared (${esc(t.collection)})</span><span>${n(m.vectors_compared)} of ${n(t.collection_size)}</span></div><div class="track"><div class="fill" style="width:${Math.min(100,100*m.vectors_compared/t.collection_size)}%"></div></div></div>`;
    const req=(m.catalog_pages||0)+(m.index_pages||0),rd=cp+(m.index_pages_read??m.index_pages??0);
    const dk=m.disk_reads||0;
    const disk=dk>rd?`${n(dk)} disk reads for ${n(rd)} distinct pages: a buffer pool was too small to hold every page this query needed, so some were evicted and read again (the <code>object_id</code> index has 84 pages and a 64-page pool).`
      :dk===rd?`All ${n(rd)} came from disk (nothing was cached yet).`:`${n(dk)} came from disk; the other ${n(rd-dk)} were already in the buffer pool.`;
    side+=`<div class="note">Index pages read: ${n(m.index_pages_read??m.index_pages)}. Records examined: ${n(m.records_examined)}. ${disk}${req>rd?` In all the engine requested a page ${n(req)} times: a page holding several matching records is requested once per record.`:""}</div>${rounds}`;
  } else side+=`<div class="note">Run it without EXPLAIN to measure it.</div>`;
  side+=`</div>`;
  const alts=Object.entries(p.alternatives||{}).sort((a,b)=>a[1]-b[1]);
  let alt=`<div class="panel alts"><h4>Plans the planner compared</h4>`;
  if(alts.length<2)alt+=`<div class="note">Only one way to run this query.</div>`;
  else{const amax=Math.max(...alts.map(a=>a[1])),aw=v=>Math.max(2,100*Math.log10(v*100+1)/Math.log10(amax*100+1));
    alt+=alts.map(([k,v])=>`<div class="row ${k===p.strategy?"chosen":""}"><div class="name"><span>${k===p.strategy?(k!==alts[0][0]&&/\bUSING\b/i.test($("#q").value)?"Forced: ":"Chosen: "):""}${esc(nice(k))}</span><div class="bar2" style="width:${aw(v)}%"></div></div><div class="cost">~${ms(v)}</div></div>`).join("");
    const best=alts[0][0],forced=best!==p.strategy&&/\bUSING\b/i.test($("#q").value);
    alt+=`<div class="note">${forced?`Forced with <code>USING</code>. On its own the planner would pick <b>${esc(nice(best).toLowerCase())}</b>. `:""}Estimated costs from the calibrated cost model; bars on a log scale.</div>`}
  alt+=`</div>`;
  $("#flow").innerHTML=h+`<div class="side">${side}${alt}</div><div class="side2">${explain?"":pageMapPanel(r)}${curvePanel(r)}</div>`;
  if(!explain)drawPageMap(r);
  if(r.curve)drawCurve();
}

// ---------------------------------------------------------------- page-access map
function pageMapPanel(r){
  const reg=r.regions||[],tp=r.totals.catalog_pages;
  const lab=reg.map((g,i)=>{const end=i+1<reg.length?reg[i+1].start-1:tp-1;return `<span><i style="background:${i%2?"#d6dce4":"#e3e8ee"};border:1px solid var(--rule)"></i>${esc(g.label)}: pages ${n(g.start)}–${n(end)}</span>`}).join("");
  return `<div class="panel pmap"><h4>Catalog pages this query read</h4><canvas id="pmap" width="100" height="30" role="img" aria-label="map of catalog pages read"></canvas>
    <div class="legend"><span><i style="background:var(--meta)"></i>read by this query</span>${lab}</div>
    <div class="note">One square per 8 KB page, in file order, ${n(tp)} in all. A full scan fills the whole grid; an index lookup lights only the pages holding matches. Records were loaded video by video, so matches from one video sit on neighbouring pages.</div></div>`;
}
function drawPageMap(r){
  const cv=$("#pmap");if(!cv)return;
  const tp=r.totals.catalog_pages,cols=100,rows=Math.ceil(tp/cols),cell=6;
  cv.width=cols*cell;cv.height=rows*cell;
  const g=cv.getContext("2d"),on=new Uint8Array(tp);
  for(const [a,l] of r.pages||[])on.fill(1,a,Math.min(tp,a+l));
  const css=getComputedStyle(document.documentElement),blue=css.getPropertyValue("--meta").trim()||"#2a78d6";
  const bands=(r.regions||[]).map(x=>x.start);
  for(let p=0;p<tp;p++){
    const x=(p%cols)*cell,y=Math.floor(p/cols)*cell;
    const band=bands.filter(b=>p>=b).length%2;
    g.fillStyle=on[p]?blue:(band?"#d6dce4":"#e3e8ee");
    g.fillRect(x,y,cell-1,cell-1);
  }
}

// ---------------------------------------------------------------- planner crossover
let CURVE=null;
const pct=x=>x>=0.1?n(100*x,0)+"%":x>=0.01?n(100*x,1)+"%":n(100*x,2)+"%";
function curvePanel(r){
  CURVE=r.curve?{c:r.curve,meas:r.measured||[],plan:r.plan}:null;
  if(!CURVE)return `<div class="panel curve"><h4>How the choice changes with selectivity</h4><div class="note">Shown for queries with a filter: index vs full scan, or filter-first vs vector-first.</div></div>`;
  const c=r.curve,hy=c.kind==="hybrid";
  const what=hy?`fraction of ${c.media==="IMAGE"?"images":"audio clips"} that pass the filter`:"fraction of the catalog the index returns";
  return `<div class="panel curve"><h4>How the choice changes with selectivity</h4>
   <div id="cv"></div>
   <input id="cvs" type="range" min="0" max="${c.points.length-1}" step="1" value="${nearest(c.x_now)}" aria-label="Selectivity">
   <div class="readout" id="cvr"></div>
   <div class="note">x: ${what}, log scale. Lines are the planner's cost model for this query${hy?` (LIMIT ${c.k})`:", for the whole result"}; dots are measured medians from <code>results/${hy?"hybrid_bench":"index_bench"}.json</code>${hy&&c.media!=="IMAGE"?" (image search only, so none here)":""}${hy?" at LIMIT 10":" with a cold buffer pool"}. Drag the slider to see where the winner flips.</div></div>`;
}
function nearest(x){const p=CURVE.c.points;let b=0;p.forEach((q,i)=>{if(Math.abs(Math.log(q.x)-Math.log(x))<Math.abs(Math.log(p[b].x)-Math.log(x)))b=i});return b}
function drawCurve(){
  const {c,meas}=CURVE,[A,B]=c.lines,hy=c.kind==="hybrid";
  const name={filter_first:"Filter-first",vector_first:"Vector-first",index:"Index lookup",scan:"Full scan"};
  const col={filter_first:"var(--meta)",index:"var(--meta)",vector_first:"var(--vec)",scan:"var(--vec)"};
  const W=520,H=230,L=46,R=12,T=10,Bm=34;
  const xs=v=>L+(Math.log10(v)+4)/4*(W-L-R);
  const ys0=[...c.points.flatMap(p=>[p[A],p[B]]),...meas.flatMap(m=>[m[A],m[B]].filter(v=>v!=null))].filter(v=>v>0);
  const lo=Math.floor(Math.log10(Math.min(...ys0))),hi=Math.ceil(Math.log10(Math.max(...ys0)));
  const ys=v=>T+(hi-Math.log10(Math.max(v,10**lo)))/(hi-lo)*(H-T-Bm);
  let g="";
  for(let e=-4;e<=0;e++){const x=xs(10**e);g+=`<line class="grid" x1="${x}" x2="${x}" y1="${T}" y2="${H-Bm}"/><text x="${x}" y="${H-Bm+15}" text-anchor="middle">${pct(10**e)}</text>`}
  for(let e=lo;e<=hi;e++){const y=ys(10**e);g+=`<line class="grid" x1="${L}" x2="${W-R}" y1="${y}" y2="${y}"/><text x="${L-6}" y="${y+4}" text-anchor="end">${e<0?10**e:n(10**e)} ms</text>`}
  const path=k=>c.points.map((p,i)=>`${i?"L":"M"}${xs(p.x).toFixed(1)},${ys(p[k]).toFixed(1)}`).join("");
  g+=`<path d="${path(A)}" fill="none" stroke="${col[A]}" stroke-width="2.5"/><path d="${path(B)}" fill="none" stroke="${col[B]}" stroke-width="2.5"/>`;
  for(const m of meas)for(const k of [A,B])if(m[k]!=null)g+=`<circle cx="${xs(m.x)}" cy="${ys(m[k])}" r="4" fill="var(--surface)" stroke="${col[k]}" stroke-width="2"><title>${esc(m.label)}: ${name[k]} measured ${ms(m[k])} at ${pct(m.x)}</title></circle>`;
  const xn=xs(c.x_now);
  g+=`<line x1="${xn}" x2="${xn}" y1="${T}" y2="${H-Bm}" stroke="var(--ink)" stroke-dasharray="3 3"/><text x="${xn+4}" y="${T+10}" style="fill:var(--ink);font-weight:600">this query, ${pct(c.x_now)}</text>`;
  g+=`<line id="cvline" x1="0" x2="0" y1="${T}" y2="${H-Bm}" stroke="var(--ink-3)"/>`;
  g+=`<g transform="translate(${L+8},${H-6})"><rect width="12" height="3" y="-4" fill="${col[A]}"/><text x="17">${name[A]}</text><rect x="${hy?110:120}" width="12" height="3" y="-4" fill="${col[B]}"/><text x="${hy?127:137}">${name[B]}</text><circle cx="${hy?232:230}" cy="-3" r="4" fill="none" stroke="var(--ink-2)" stroke-width="1.5"/><text x="${hy?241:239}">measured</text></g>`;
  $("#cv").innerHTML=`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(name[A])} vs ${esc(name[B])} estimated cost by selectivity">${g}</svg>`;
  const upd=()=>{const p=c.points[+$("#cvs").value],x=xs(p.x),l=$("#cvline");l.setAttribute("x1",x);l.setAttribute("x2",x);
    const win=p[A]<=p[B]?A:B,ratio=Math.max(p[A],p[B])/Math.min(p[A],p[B]);
    $("#cvr").innerHTML=`At <b>${pct(p.x)}</b>: ${name[A]} ~<b>${ms(p[A])}</b>, ${name[B]} ~<b>${ms(p[B])}</b>. The planner would pick <b style="color:${col[win]}">${name[win].toLowerCase()}</b> (${n(ratio,ratio<10?1:0)}× cheaper).`};
  $("#cvs").oninput=upd;upd();
}

function mediaBlock(x,i,ranked){
  const m=x.media,rank=x.is_query?`<span class="rank isq" title="This is the object you searched with (or its paired frame/audio), so its score is 1">Your query</span>`:ranked?`<span class="rank">#${i+1}</span>`:"";
  if(m.kind==="image")return `<button class="thumb" type="button" onclick="enlarge(${i})" aria-label="Enlarge object ${x.object_id}">${rank}<img loading="lazy" src="${m.url}" alt="${esc(x.scene||"image")} frame ${x.object_id}"></button>`;
  if(m.kind==="audio")return `<div class="thumb spec">${rank}<img loading="lazy" src="${m.pic}" alt="spectrogram of ${esc(x.category||"clip")}"></div><audio controls preload="none" src="${m.url}"></audio>`;
  if(m.kind==="features")return `<div class="thumbwrap">${m.frame?`<button class="thumb" type="button" onclick="enlarge(${i})" aria-label="Enlarge the frame for audio ${x.object_id}">${rank}<img loading="lazy" src="${m.frame}" alt="video frame this sound belongs to"><span class="badge">frame #${x.pair_id}</span></button>`:`<div class="thumb">${rank}</div>`}${playBtn()}</div><div class="strip"><div class="strip-label">Audio features compared</div><img loading="lazy" src="${m.pic}" alt="the clip's 104 stored audio features"></div>${rebuilt(m)}`;
  return `<div class="thumb"></div>`;
}
const PLAY=`<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4 2.5v11l9-5.5z"/></svg>`,PAUSE=`<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3.5 2.5h3.2v11H3.5zM9.3 2.5h3.2v11H9.3z"/></svg>`;
const playBtn=()=>`<button class="play" type="button" onclick="playIn(this)" aria-label="Play the rebuilt sound">${PLAY}<span>Play</span></button>`;
const rebuilt=m=>`<audio title="Rebuilt from the 104 stored features: the scene dataset has no recordings" controls preload="none" src="${m.sound}" onplay="syncPlay(this,true)" onpause="syncPlay(this,false)" onended="syncPlay(this,false)"></audio>`;
function playIn(b){const a=b.closest(".card,.panel,.dlg,.sq").querySelector("audio");if(!a)return;
  document.querySelectorAll("audio").forEach(o=>{if(o!==a)o.pause()});a.paused?a.play():a.pause()}
function syncPlay(a,on){const b=a.closest(".card,.panel,.dlg")?.querySelector(".play");if(b)b.innerHTML=`${on?PAUSE:PLAY}<span>${on?"Pause":"Play"}</span>`}
document.addEventListener("play",e=>{document.querySelectorAll("audio").forEach(o=>{if(o!==e.target)o.pause()})},true);
function facts(x){
  const f=[];
  if(x.camera)f.push(`Camera: ${esc(x.camera)}`);
  if(x.source_video)f.push(`Video ${esc(x.source_video)}, ${n(x.offset_sec)} s in`);
  if(x.best_segment_start!=null)f.push(`<span style="color:var(--vec);font-weight:600">Best match at ${n(x.best_segment_start)}–${n(x.best_segment_start+1)} s</span>`);
  if(x.capture_time)f.push(esc(x.capture_time.replace("T"," ")));
  return f.map(s=>`<span>${s}</span>`).join("");
}
function results(r){
  const rows=r.rows,ranked=rows.some(x=>x.score!=null);
  if(r.metrics.explain_only){$("#out").innerHTML=`<div class="empty">Explain shows the plan without running it. Remove EXPLAIN to see results.</div>`;return}
  if(!rows.length){$("#out").innerHTML=`<div class="empty">No objects match. Try a broader filter or a different value.</div>`;return}
  const feat=rows.some(x=>x.media.kind==="features");
  $("#out").innerHTML=`<p class="count"><b>${rows.length}</b> ${rows.length===1?"object":"objects"}${ranked?", most similar first":""}</p>${feat?`<p class="note" style="margin:-4px 0 12px">Scene audio clips have no recording in the dataset, only 104 numbers per second (13 MFCCs × 8 windows). <b>Play</b> rebuilds an approximate sound from those numbers, plus up to 2 s either side from the same video: you hear the overall tone (hiss, hum, crowd noise), not voices or pitch. ESC-50 clips play their real recordings.</p>`:""}<div class="grid">${rows.map((x,i)=>`
   <article class="card">${mediaBlock(x,i,ranked)}<div class="body">
    <div class="title"><b>${esc(label(x))}</b><span class="id">${esc(x.media_type.toLowerCase())} #${x.object_id}</span></div>
    ${x.score!=null?`<div class="score"><div class="track"><div class="fill" style="width:${Math.max(0,Math.min(100,x.score*100))}%"></div></div><span>${n(x.score,3)}</span></div>`:""}
    <div class="facts">${facts(x)}</div>
    ${x.tags?`<div class="tags">${x.tags.map(t=>`<button type="button" class="tag" title="Filter by tag ${esc(t)}" onclick="addTag('${esc(t)}')">${esc(t)}</button>`).join("")}</div>`:""}
    <button class="more" type="button" onclick="run('FIND ${x.media_type} SIMILAR TO ${x.object_id} LIMIT 12')">Find similar</button>
   </div></article>`).join("")}</div>`;
}
function searchedMini(q){             // the compact "searched with" chip in the summary bar
  if(!q)return "";
  let vis="",what="",sub="";
  if(q.kind==="object"){const x=q.row,m=q.media;
    vis=m.kind==="image"?`<img src="${m.url}" alt="query image">`:m.kind==="audio"?`<div class="thumbwrap"><img src="${m.pic}" alt="query spectrogram">${playBtn()}</div><audio preload="none" src="${m.url}" onplay="syncPlay(this,true)" onpause="syncPlay(this,false)" onended="syncPlay(this,false)"></audio>`
      :m.kind==="features"?`<div class="thumbwrap">${m.frame?`<img src="${m.frame}" alt="video frame">`:""}${playBtn()}</div><audio preload="none" src="${m.sound}" onplay="syncPlay(this,true)" onpause="syncPlay(this,false)" onended="syncPlay(this,false)"></audio>`:"";
    what=`${esc(x.media_type.toLowerCase())} #${x.object_id}`;sub=esc(label(x))+(q.note?`. ${esc(cap(q.note))}`:"");}
  else if(q.kind==="file"){
    vis=q.file_kind==="image"&&q.url?`<img src="${q.url}" alt="query image">`:q.url?`<div class="thumbwrap"><img src="${q.pic}" alt="query spectrogram">${playBtn()}</div><audio preload="none" src="${q.url}" onplay="syncPlay(this,true)" onpause="syncPlay(this,false)" onended="syncPlay(this,false)"></audio>`:"";
    what=esc(q.label);sub="a file, embedded when the query ran";}
  else{what=esc(q.label);}
  return `<div class="sq panel">${vis}<div class="what">Searched with<b>${what}</b>${sub}</div></div>`;
}
function summary(r){
  const p=r.plan,m=r.metrics,t=r.totals,explain=!!m.explain_only;
  const st=[];
  if(!explain){
    st.push(`<span class="stat"><b>${n(m.rows)}</b> rows</span>`);
    st.push(`<span class="stat"><b>${n(m.catalog_pages_read??m.catalog_pages)}</b> of ${n(t.catalog_pages)} catalog pages read</span>`);
    if(m.vectors_compared!=null&&t.collection_size)st.push(`<span class="stat vec"><b>${n(m.vectors_compared)}</b> of ${n(t.collection_size)} vectors compared</span>`);
    if(m.iterations>1)st.push(`<span class="stat"><b>${n(m.iterations)}</b> vector-first rounds</span>`);
  }
  const timing=explain?"explain only, not run":`took ${ms(m.latency_ms)} · estimated ${ms(p.est_cost)}${m.embed_ms!=null?` · ${ms(m.embed_ms)} reading the query file`:""}`;
  $("#summary").innerHTML=`${searchedMini(r.query)}<div class="sline"><h2>${esc(nice(p.strategy))}<small>${timing}</small></h2><div class="stats">${st.join("")}</div></div>
    <button class="howlink" type="button" onclick="const d=$('#howran');d.open=true;d.scrollIntoView({behavior:'smooth'})">How it ran ↓</button>`;
}
function enlarge(i){const x=ROWS[i];const src=x&&(x.media.kind==="image"?x.media.url:x.media.frame);if(!src)return;
  const keys=Object.keys(x).filter(k=>!["media","emb","inline_payload"].includes(k));
  const snd=x.media.kind==="features"?`<div class="thumbwrap"><img src="${src}" alt="">${playBtn()}</div>`:`<img src="${src}" alt="">`;
  $("#dlgbody").innerHTML=`<div>${snd}${x.media.kind==="features"?rebuilt(x.media):""}</div><dl>${keys.map(k=>`<dt>${esc(k.replace(/_/g," "))}</dt><dd>${esc(Array.isArray(x[k])?x[k].join(", "):x[k])}</dd>`).join("")}</dl>`;
  $("#dlg").showModal()}
const dlg=$("#dlg");dlg.addEventListener("click",e=>{if(e.target===dlg)dlg.close()});
run(EX[1][1][0][1]);   // opens on "Similar image, HNSW" (beach)
</script></body></html>"""


def main() -> None:
    ap = argparse.ArgumentParser(description="mmdb web viewer")
    ap.add_argument("--port", type=int, default=8513)
    ap.add_argument("--config")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    db = Database.open(a.config)
    STATE.update(db=db, qe=QueryEngine(db), vocab=build_vocab(db), regions=catalog_regions(db),
                 measured=measured_points())
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    url = f"http://localhost:{a.port}"
    print(f"mmdb viewer running at {url}  (Ctrl+C to stop)")
    if not a.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        db.close()


if __name__ == "__main__":
    main()
