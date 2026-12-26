from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf


def _speech_like(
    duration: float,
    sr: int = 24000,
    noise_db: float = -50.0,
    seed: int = 0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(round(duration * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    f0 = 135.0 + 20.0 * np.sin(2.0 * np.pi * 0.7 * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / float(sr)
    sig = (
        0.5 * np.sin(phase)
        + 0.3 * np.sin(2.0 * phase)
        + 0.15 * np.sin(3.0 * phase)
    )
    # 4 Hz syllable envelope with short pauses
    env = np.clip(np.sin(2.0 * np.pi * 2.0 * t) ** 2 - 0.15, 0.0, 1.0)
    sig = sig * env * 0.45
    noise_amp = 10.0 ** (noise_db / 20.0)
    noise = rng.normal(0.0, noise_amp, size=n).astype(np.float32)
    return (sig + noise).astype(np.float32)


def make_clean(path: Path, duration: float = 8.0, sr: int = 24000) -> Path:
    wav = _speech_like(duration, sr=sr, noise_db=-55.0, seed=1)
    sf.write(str(path), wav, sr, subtype="PCM_16")
    return path


def make_clean_stereo_44k(path: Path, duration: float = 6.0, lead_silence: float = 1.0) -> Path:
    sr = 44100
    body = _speech_like(duration, sr=sr, noise_db=-55.0, seed=2)
    lead = np.zeros(int(round(lead_silence * sr)), dtype=np.float32)
    mono = np.concatenate([lead, body])
    stereo = np.stack([mono, mono], axis=1)
    sf.write(str(path), stereo, sr, subtype="PCM_16")
    return path


def make_noisy(path: Path, duration: float = 6.0, sr: int = 24000) -> Path:
    wav = _speech_like(duration, sr=sr, noise_db=-15.0, seed=3)
    wav = np.clip(wav, -0.98, 0.98)
    sf.write(str(path), wav, sr, subtype="PCM_16")
    return path


def make_short(path: Path, duration: float = 1.5, sr: int = 24000) -> Path:
    wav = _speech_like(duration, sr=sr, noise_db=-55.0, seed=4)
    sf.write(str(path), wav, sr, subtype="PCM_16")
    return path
