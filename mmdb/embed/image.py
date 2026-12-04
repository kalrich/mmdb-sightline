"""Image embedders.

Two interchangeable backends, chosen in config.toml ([embedding] image = ...):

* "handcrafted" (default, no downloads): 256-d vector =
    128-bin HSV colour histogram (8 hue x 4 sat x 4 val)
  + 128-bin gradient-orientation histogram (4x4 spatial grid x 8 orientations)
  Captures colour palette and coarse layout/texture -- good enough to
  separate beach / forest / classroom scenes, and fast on a laptop CPU.

* "clip": 512-d OpenAI-CLIP ViT-B/32 image embedding via `open_clip`
  (pip install open_clip_torch torch). Downloads weights on first use, so run
  it on a machine with internet access. Semantically much stronger.

Both return L2-normalised float32 rows; the database only cares about the
dimension and the metric (cosine).
"""
from __future__ import annotations

import numpy as np
from PIL import Image


def _handcrafted_one(path: str) -> np.ndarray:
    img = Image.open(path).convert("RGB").resize((128, 128))
    hsv = np.asarray(img.convert("HSV"), dtype=np.float32) / 256.0
    h = np.minimum((hsv[..., 0] * 8).astype(int), 7)
    s = np.minimum((hsv[..., 1] * 4).astype(int), 3)
    v = np.minimum((hsv[..., 2] * 4).astype(int), 3)
    color = np.bincount((h * 16 + s * 4 + v).ravel(), minlength=128).astype(np.float32)
    color /= color.sum()

    g = np.asarray(img.convert("L"), dtype=np.float32)
    gx = np.zeros_like(g); gy = np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
    gy[1:-1, :] = g[2:, :] - g[:-2, :]
    mag = np.hypot(gx, gy)
    ang = (np.arctan2(gy, gx) % np.pi) / np.pi            # 0..1, unsigned orientation
    obin = np.minimum((ang * 8).astype(int), 7)
    cell = 128 // 4
    hog = np.zeros((4, 4, 8), dtype=np.float32)
    for i in range(4):
        for j in range(4):
            sl = (slice(i * cell, (i + 1) * cell), slice(j * cell, (j + 1) * cell))
            hog[i, j] = np.bincount(obin[sl].ravel(), weights=mag[sl].ravel(), minlength=8)
    hog = hog.ravel()
    hog /= (hog.sum() + 1e-9)
    # sqrt ("Hellinger") so a few dominant bins don't swamp cosine similarity
    return np.sqrt(np.concatenate([color, hog]))


class HandcraftedImageEmbedder:
    name, dim = "handcrafted", 256

    def embed_paths(self, paths, batch_size=256, progress=None):
        out = np.zeros((len(paths), self.dim), dtype=np.float32)
        for i, p in enumerate(paths):
            out[i] = _handcrafted_one(p)
            if progress and i % 1000 == 0:
                progress(i, len(paths))
        return out


class ClipImageEmbedder:
    name, dim = "clip", 512

    def __init__(self, model="ViT-B-32", pretrained="laion2b_s34b_b79k"):
        import open_clip, torch  # noqa: E401  (optional dependency)
        self.torch = torch
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(model, pretrained=pretrained)
        self.model.eval()

    def embed_paths(self, paths, batch_size=64, progress=None):
        torch = self.torch
        chunks = []
        with torch.no_grad():
            for i in range(0, len(paths), batch_size):
                batch = torch.stack([self.preprocess(Image.open(p).convert("RGB")) for p in paths[i:i + batch_size]])
                chunks.append(self.model.encode_image(batch).float().numpy())
                if progress:
                    progress(i, len(paths))
        return np.concatenate(chunks).astype(np.float32)


def get_image_embedder(name: str):
    if name == "handcrafted":
        return HandcraftedImageEmbedder()
    if name == "clip":
        return ClipImageEmbedder()
    raise ValueError(f"unknown image embedder {name!r}")
