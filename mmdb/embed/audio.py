"""Audio embedder: the same 104-d MFCC layout the scene dataset ships with.

The scene dataset (Bird et al.) describes its features as: for each 1-second
clip, 8 overlapping 0.25 s windows (hop 0.125 s), 13 MFCCs per window,
concatenated -> 104 values. We compute exactly that layout for ESC-50 WAVs so
both audio sources live in one 104-d collection.

Caveat (worth stating in the report): our MFCC implementation (librosa) is not
guaranteed to match the original authors' numerically, so raw values from the
two sources sit on different scales. We z-score each source per dimension
before L2-normalising (see `standardize`), which makes cosine similarity
meaningful *within* a source and roughly comparable across sources.
"""
from __future__ import annotations

import numpy as np

N_WIN, N_MFCC, WIN_SEC, HOP_SEC = 8, 13, 0.25, 0.125


def mfcc104(clip: np.ndarray, sr: int) -> np.ndarray:
    """104-d feature for one 1-second clip."""
    import librosa
    win, hop = int(WIN_SEC * sr), int(HOP_SEC * sr)
    need = hop * (N_WIN - 1) + win
    if len(clip) < need:
        clip = np.pad(clip, (0, need - len(clip)))
    feats = []
    for w in range(N_WIN):
        seg = clip[w * hop: w * hop + win]
        m = librosa.feature.mfcc(y=seg, sr=sr, n_mfcc=N_MFCC, n_fft=win, hop_length=win + 1,
                                 center=False, n_mels=40)
        feats.append(m[:, 0])
    return np.concatenate(feats).astype(np.float32)


SILENCE_RMS = 1e-4   # ~9% of ESC-50 seconds are digital-silence padding (RMS exactly 0)


def wav_segments(path: str, seg_sec: float = 1.0, sr: int = 22050, drop_silent: bool = True):
    """Split a WAV into fixed-length segments.

    Returns (features [n,104], starts [n], duration_sec, n_silent_dropped).
    Silent segments (RMS < SILENCE_RMS) all produce the same MFCC vector, so
    they would match each other perfectly across unrelated clips; we drop
    them, keeping the loudest segment if a clip is entirely silent.
    """
    import librosa
    y, sr = librosa.load(path, sr=sr, mono=True)
    n = max(1, int(round(len(y) / (seg_sec * sr))))
    step = int(seg_sec * sr)
    chunks = [y[i * step:(i + 1) * step] for i in range(n)]
    rms = np.array([np.sqrt(np.mean(c ** 2)) if len(c) else 0.0 for c in chunks])
    keep = rms >= SILENCE_RMS if drop_silent else np.ones(n, bool)
    if not keep.any():
        keep[int(rms.argmax())] = True
    idx = np.flatnonzero(keep)
    feats = np.stack([mfcc104(chunks[i], sr) for i in idx])
    starts = idx.astype(np.float32) * seg_sec
    return feats, starts, len(y) / sr, int(n - len(idx))


def standardize(x: np.ndarray, mean=None, std=None):
    mean = x.mean(0) if mean is None else mean
    std = x.std(0) if std is None else std
    std = np.where(std < 1e-6, 1.0, std)
    return (x - mean) / std, mean, std
