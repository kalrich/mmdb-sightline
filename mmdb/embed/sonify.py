"""Rebuild an approximate sound from the scene dataset's 104 stored audio features.

The scene dataset (Bird et al.) ships no recordings, only 13 MFCCs for each of
8 overlapping 0.25 s windows per second of video. Its README describes 4,000-sample
windows at 0.25 s (16 kHz). The values follow python_speech_features: 26 mel
filters, cepstral lifter 22, and coefficient 0 replaced by the window's log energy.

This module inverts that pipeline:
  undo the lifter -> inverse DCT gives each window's log mel spectrum (shape)
  -> spread the mel energies back over linear frequency bins
  -> shape random-phase noise with that envelope and overlap-add the windows
  -> set each window's loudness from its stored log energy.

What survives is the spectral envelope and loudness over time: hiss vs hum vs
roar. Pitch, voices and phase were never stored and cannot be recovered. The
viewer labels it as a reconstruction, never as the original recording.
"""
from __future__ import annotations

import io

import numpy as np

SR = 16000
WIN, HOP, N_WIN, N_MFCC = 4000, 2000, 8, 13
NFILT, NFFT, LIFTER = 26, 4096, 22


def _hz2mel(f):
    return 2595 * np.log10(1 + f / 700.0)


def _mel2hz(m):
    return 700 * (10 ** (m / 2595.0) - 1)


def filterbank(nfilt=NFILT, nfft=NFFT, sr=SR) -> np.ndarray:
    """Triangular mel filters, laid out as in python_speech_features."""
    pts = _mel2hz(np.linspace(_hz2mel(0), _hz2mel(sr / 2), nfilt + 2))
    bins = np.floor((nfft + 1) * pts / sr).astype(int)
    fb = np.zeros((nfilt, nfft // 2 + 1))
    for j in range(nfilt):
        a, b, c = bins[j], bins[j + 1], bins[j + 2]
        fb[j, a:b] = (np.arange(a, b) - a) / max(b - a, 1)
        fb[j, b:c] = (c - np.arange(b, c)) / max(c - b, 1)
    return fb


_FB = filterbank()
_LIFT = 1 + (LIFTER / 2.0) * np.sin(np.pi * np.arange(N_MFCC) / LIFTER)


def _dct_ortho(x):            # DCT-II, orthonormal (what python_speech_features uses)
    from scipy.fft import dct
    return dct(x, type=2, norm="ortho")


def _idct_ortho(x):
    from scipy.fft import idct
    return idct(x, type=2, norm="ortho")


def window_envelopes(frames: np.ndarray) -> np.ndarray:
    """(n, 13) MFCC windows -> (n, nfft/2+1) linear power envelopes, unit mean."""
    cep = np.zeros((len(frames), NFILT))
    cep[:, 1:N_MFCC] = frames[:, 1:] / _LIFT[1:]                 # undo lifter; c0 is energy, handled separately
    logmel = np.apply_along_axis(_idct_ortho, 1, cep)
    mel = np.exp(logmel - logmel.max(axis=1, keepdims=True))
    weight = _FB.sum(axis=0)
    env = (mel @ _FB) / np.maximum(weight, 1e-9)                    # spread each filter's energy over its bins
    env[:, weight < 1e-6] = 0.0
    return env / np.maximum(env.mean(axis=1, keepdims=True), 1e-12)


def reconstruct(seconds: list[np.ndarray], seed: int = 513) -> np.ndarray:
    """seconds: list of 104-number feature vectors, consecutive seconds of one video."""
    rng = np.random.default_rng(seed)
    frames = np.concatenate([np.asarray(s, np.float64).reshape(N_WIN, N_MFCC) for s in seconds])
    env = window_envelopes(frames)
    loud = frames[:, 0]                                             # log energy per window
    n_sec = len(seconds)
    out = np.zeros(n_sec * SR + WIN)
    hann = np.hanning(WIN)
    if loud.max() < 0:                                              # stored as silence
        return np.zeros(n_sec * SR, np.float32)
    for i, (e, lg) in enumerate(zip(env, loud)):
        spec = np.sqrt(e) * np.exp(2j * np.pi * rng.random(len(e)))
        x = np.fft.irfft(spec, NFFT)[:WIN] * hann
        x /= max(np.sqrt(np.mean(x ** 2)), 1e-12)
        gain = np.exp((lg - loud.max()) / 2.0)                      # keep loudness differences between windows
        s = (i // N_WIN) * SR + (i % N_WIN) * HOP
        out[s:s + WIN] += gain * x
    out = out[:n_sec * SR]
    out *= 0.12 / max(np.sqrt(np.mean(out[out != 0] ** 2)) if np.any(out) else 1, 1e-9)
    fade = int(0.01 * SR)
    out[:fade] *= np.linspace(0, 1, fade)
    out[-fade:] *= np.linspace(1, 0, fade)
    return np.clip(out, -0.99, 0.99).astype(np.float32)


def forward(y: np.ndarray, sr: int = SR) -> np.ndarray:
    """The same feature pipeline run forwards, used to check the round trip."""
    rows = []
    for w in range(len(y) // SR * N_WIN):
        s = (w // N_WIN) * SR + (w % N_WIN) * HOP
        seg = y[s:s + WIN]
        if len(seg) < WIN:
            break
        pw = np.abs(np.fft.rfft(seg, NFFT)) ** 2 / NFFT
        fe = np.log(np.maximum(_FB @ pw, 1e-12))
        c = _dct_ortho(fe)[:N_MFCC] * _LIFT
        c[0] = np.log(max(pw.sum(), 1e-12))
        rows.append(c)
    return np.array(rows)


def wav_bytes(y: np.ndarray, sr: int = SR) -> bytes:
    import soundfile as sf
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()
