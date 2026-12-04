"""The scene-audio reconstruction keeps the stored spectral shape and loudness order."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mmdb.embed import sonify  # noqa: E402


def test_round_trip_keeps_shape():
    rng = np.random.default_rng(0)
    y = rng.standard_normal(2 * sonify.SR).astype(np.float32)
    y = np.convolve(y, np.ones(8) / 8, mode="same")              # low-pass "rumble"
    feats = sonify.forward(y)[:8]                                # one second = 8 windows (the 8th runs past 1 s)
    back = sonify.forward(sonify.reconstruct([feats.ravel()]))   # 7 full windows fit in 1 s of output
    n = len(back)
    corr = np.corrcoef(feats[:n, 1:].ravel(), back[:, 1:].ravel())[0, 1]
    assert corr > 0.8


def test_silence_stays_silent_and_length_matches():
    silent = np.full(104, -36.0)
    silent[1::13] = 0
    y = sonify.reconstruct([silent, silent])
    assert len(y) == 2 * sonify.SR and float(np.abs(y).max()) == 0.0
    assert sonify.wav_bytes(y)[:4] == b"RIFF"
