"""Load the Scene-Classification (images + MFCC audio) and ESC-50 (WAV audio)
datasets into an mmdb database.

    python scripts/ingest.py               # uses config.toml
    python scripts/ingest.py --limit 500   # quick smoke test on a subset
    python scripts/ingest.py --fresh       # delete the existing db first

Objects created
---------------
IMAGE  (scene frames)      payload: PNG on disk           embedding: image collection
AUDIO  (scene 1-s clips)   payload: 104 MFCC, INLINE      embedding: audio collection
AUDIO  (ESC-50 5-s clips)  payload: WAV on disk           embedding: audio collection (global = mean of segments)
                                                          + 1 row per 1-s segment in audio_seg

Real attributes: scene, environment (indoor/outdoor), source_video, offset_sec (scene);
category, major_category, fold (ESC-50). Synthetic, seeded attributes: camera,
capture_time, tags, speaker -- the spec explicitly allows synthetic metadata.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mmdb import config as cfgmod  # noqa: E402
from mmdb.embed import audio as aud  # noqa: E402
from mmdb.embed.image import get_image_embedder  # noqa: E402
from mmdb.storage.catalog import Catalog, encode_inline  # noqa: E402
from mmdb.storage.media import MediaStore  # noqa: E402
from mmdb.storage.vectors import VectorStore, l2_normalize  # noqa: E402

CAMERAS = ["handheld", "phone", "dashcam", "bodycam", "tripod", "drone"]
CAMERA_P = [0.30, 0.25, 0.15, 0.12, 0.10, 0.08]   # uneven on purpose: varied selectivity
SCENE_TAGS = {
    "BEACH": ["outdoor", "water", "sand"], "RIVER": ["outdoor", "water", "nature"],
    "FOREST": ["outdoor", "nature", "trees"], "JUNGLE": ["outdoor", "nature", "trees"],
    "CITY": ["outdoor", "urban", "street"], "FOOTBALL-MATCH": ["outdoor", "crowd", "sport"],
    "CLASSROOM": ["indoor", "people", "speech"], "RESTAURANT": ["indoor", "people", "food"],
    "GROCERY-STORE": ["indoor", "people", "shopping"],
}
OPTIONAL_TAGS = {  # tag -> probability per frame, by scene (vehicle is rare outside CITY)
    "vehicle": {"CITY": 0.35, "_": 0.01},
    "person": {"CITY": 0.6, "BEACH": 0.3, "FOOTBALL-MATCH": 0.9, "_": 0.05},
    "animal": {"JUNGLE": 0.15, "FOREST": 0.10, "_": 0.005},
}
ESC_MAJOR = ["animals", "natural_soundscapes", "human_non_speech", "interior_domestic", "exterior_urban"]
EPOCH = datetime(2024, 1, 1)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def iso(t: datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%S")


# ---------------------------------------------------------------- ESC-50 worker
def _esc_one(args):
    path, seg_sec = args
    return aud.wav_segments(path, seg_sec)     # feats, starts, duration, n_silent_dropped


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--limit", type=int, help="only ingest the first N scene rows and N/10 ESC clips")
    ap.add_argument("--fresh", action="store_true", help="delete the existing database first")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args()

    cfg = cfgmod.load(args.config)
    dbp = cfg["db"]["path"]
    if args.fresh and os.path.exists(dbp):
        for name in os.listdir(dbp):          # keep the (slow to recompute) embedding cache
            if name != "_embed_cache":
                p = os.path.join(dbp, name)
                shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
    if os.path.exists(os.path.join(dbp, "catalog.heap")):
        sys.exit(f"{dbp} already has a catalog; rerun with --fresh to rebuild it")
    os.makedirs(dbp, exist_ok=True)
    cache = os.path.join(dbp, "_embed_cache")
    os.makedirs(cache, exist_ok=True)

    rng = np.random.default_rng(cfg["synthetic"]["seed"])
    media = MediaStore(cfg["media_roots"])
    catalog = Catalog(dbp, cfg["db"]["buffer_pages"])
    vstore = VectorStore(os.path.join(dbp, "vectors"))
    t_start = time.time()

    # ================================================================ scene dataset
    scene_root = media.roots["scene"]
    df = pd.read_csv(os.path.join(scene_root, "dataset.csv"))
    if args.limit:
        df = df.sample(n=min(args.limit, len(df)), random_state=0).sort_index()
    mfcc_cols = [f"mfcc_{i}" for i in range(1, 105)]
    mfcc = df[mfcc_cols].to_numpy(np.float32)
    df = df[["IMAGE", "CLASS1", "CLASS2"]].reset_index(drop=True)
    df["source_video"] = df.IMAGE.str.split("/").str[1]
    df["offset_sec"] = df.IMAGE.str.extract(r"(\d+)\.png$")[0].astype(int)
    log(f"scene: {len(df)} frames from {df.source_video.nunique()} source videos")

    # per-video synthetic attributes
    videos = sorted(df.source_video.unique())
    vid_camera = dict(zip(videos, rng.choice(CAMERAS, size=len(videos), p=CAMERA_P)))
    span = (datetime(2026, 6, 30) - EPOCH).total_seconds()
    vid_start = {v: EPOCH + timedelta(seconds=int(rng.uniform(0, span))) for v in videos}

    # --- image embeddings (cached: the expensive part)
    emb_name = cfg["embedding"]["image"]
    cache_file = os.path.join(cache, f"image_{emb_name}_{len(df)}.npy")
    paths = [os.path.join(scene_root, p) for p in df.IMAGE]
    if os.path.exists(cache_file):
        img_vecs = np.load(cache_file)
        log(f"image embeddings: loaded from cache ({img_vecs.shape})")
    else:
        embedder = get_image_embedder(emb_name)
        t0 = time.time()
        if emb_name == "handcrafted" and args.workers > 1:
            from mmdb.embed.image import _handcrafted_one
            with ProcessPoolExecutor(args.workers) as ex:
                img_vecs = np.stack(list(ex.map(_handcrafted_one, paths, chunksize=64))).astype(np.float32)
        else:
            img_vecs = embedder.embed_paths(paths, progress=lambda i, n: log(f"  embedded {i}/{n}"))
        np.save(cache_file, img_vecs)
        log(f"image embeddings: {img_vecs.shape} with {emb_name} in {time.time() - t0:.1f}s")

    # --- scene audio: z-score with scene statistics, then normalise
    scene_aud, scene_mu, scene_sd = aud.standardize(mfcc)

    # --- catalog records: images, then their paired audio clips
    n = len(df)
    img_oids = np.arange(1, n + 1)
    aud_oids = np.arange(n + 1, 2 * n + 1)
    for i, r in enumerate(df.itertuples(index=False)):
        scene = r.CLASS2
        tags = list(SCENE_TAGS[scene])
        for tag, probs in OPTIONAL_TAGS.items():
            if rng.random() < probs.get(scene, probs["_"]):
                tags.append(tag)
        common = {
            "dataset": "scene", "scene": scene, "environment": r.CLASS1.lower().rstrip("s"),   # 'indoor' / 'outdoor', same words as the tags
            "source_video": r.source_video, "offset_sec": int(r.offset_sec),
            "capture_time": iso(vid_start[r.source_video] + timedelta(seconds=int(r.offset_sec))),
            "tags": tags,
        }
        loc = media.ref("scene", r.IMAGE)
        catalog.insert({
            "object_id": int(img_oids[i]), "media_type": "IMAGE", "location": loc,
            "size": os.path.getsize(paths[i]), "width": 256, "height": 256, "format": "png",
            "camera": vid_camera[r.source_video], "pair_id": int(aud_oids[i]),
            "emb": ["image", i], **common,
        })
        catalog.insert({
            "object_id": int(aud_oids[i]), "media_type": "AUDIO", "location": "inline",
            "size": 104 * 4, "duration": 1.0, "format": "mfcc104",
            "speaker": "unknown", "pair_id": int(img_oids[i]),
            "inline_payload": encode_inline(mfcc[i]),
            "emb": ["audio", i], **common,
        })
    log(f"catalog: inserted {2 * n} scene records")

    # ================================================================ ESC-50
    esc_root = media.roots["esc50"]
    meta = pd.read_csv(os.path.join(esc_root, "meta", "esc50.csv"))
    if args.limit:
        meta = meta.head(max(1, args.limit // 10))
    seg_sec = float(cfg["embedding"]["audio_segment_sec"])
    esc_cache = os.path.join(cache, f"esc50_v2_{seg_sec}_{len(meta)}.npz")
    wavs = [os.path.join(esc_root, "audio", f) for f in meta.filename]
    if os.path.exists(esc_cache):
        z = np.load(esc_cache)
        seg_feats, seg_start, seg_owner, durs, silent = z["feats"], z["start"], z["owner"], z["durs"], z["silent"]
        log(f"ESC-50 features: loaded from cache ({seg_feats.shape})")
    else:
        t0 = time.time()
        with ProcessPoolExecutor(args.workers) as ex:
            res = list(ex.map(_esc_one, [(w, seg_sec) for w in wavs], chunksize=8))
        seg_feats = np.concatenate([r[0] for r in res])
        seg_start = np.concatenate([r[1] for r in res])
        seg_owner = np.concatenate([np.full(len(r[0]), j) for j, r in enumerate(res)])
        durs = np.array([r[2] for r in res])
        silent = np.array([r[3] for r in res])
        np.savez(esc_cache, feats=seg_feats, start=seg_start, owner=seg_owner, durs=durs, silent=silent)
        log(f"ESC-50 features: {seg_feats.shape} segments from {len(wavs)} clips in {time.time() - t0:.1f}s")
    log(f"ESC-50: dropped {int(silent.sum())} silent segments")

    seg_z, esc_mu, esc_sd = aud.standardize(seg_feats)   # ESC-50's own statistics
    seg_z = l2_normalize(seg_z)
    esc_global = np.stack([seg_z[seg_owner == j].mean(0) for j in range(len(meta))])

    esc_oid0 = 2 * n + 1
    esc_oids = np.arange(esc_oid0, esc_oid0 + len(meta))
    for j, r in enumerate(meta.itertuples(index=False)):
        rows = np.flatnonzero(seg_owner == j)
        t = EPOCH + timedelta(seconds=int(rng.uniform(0, span)))
        major = ESC_MAJOR[int(r.target) // 10]
        catalog.insert({
            "object_id": int(esc_oids[j]), "media_type": "AUDIO",
            "location": media.ref("esc50", f"audio/{r.filename}"),
            "size": os.path.getsize(wavs[j]), "duration": float(durs[j]), "format": "wav",
            "sample_rate": 44100, "dataset": "esc50",
            "category": r.category, "major_category": major, "fold": int(r.fold),
            "speaker": "unknown", "capture_time": iso(t),
            "tags": [r.category, major] + (["esc10"] if r.esc10 else []),
            "emb": ["audio", n + j],
            "segments": {"collection": "audio_seg", "first_row": int(rows[0]), "count": int(len(rows)),
                         "seg_sec": seg_sec, "silent_dropped": int(silent[j])},
        })
    log(f"catalog: inserted {len(meta)} ESC-50 records")

    # ================================================================ vector collections
    vstore.write_collection("image", img_vecs, img_oids, info={"embedder": emb_name})
    # z-score statistics are saved so a new query WAV can be embedded the same way
    zstats = {"scene": {"mean": scene_mu.tolist(), "std": scene_sd.tolist()},
              "esc50": {"mean": esc_mu.tolist(), "std": esc_sd.tolist()}}
    vstore.write_collection("audio", np.concatenate([scene_aud, esc_global]),
                            np.concatenate([aud_oids, esc_oids]),
                            info={"embedder": "mfcc104-zscore", "sources": {"scene": int(n), "esc50": len(meta)},
                                  "zscore": zstats})
    vstore.write_collection("audio_seg", seg_z, esc_oids[seg_owner], start=seg_start,
                            info={"embedder": "mfcc104-zscore", "seg_sec": seg_sec, "parent_collection": "audio",
                                  "zscore": {"esc50": zstats["esc50"]}})
    catalog.close()
    log(f"done in {time.time() - t_start:.1f}s -> {dbp}")


if __name__ == "__main__":
    main()
