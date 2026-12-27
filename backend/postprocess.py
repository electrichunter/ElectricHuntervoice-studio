from __future__ import annotations

import gc
import importlib.util
import math
from typing import Any

import numpy as np
from scipy import signal


def _rbj_peaking_sos(freq_hz: float, sr: int, gain_db: float, q: float = 1.0) -> np.ndarray:
    """Compute a single RBJ peaking EQ biquad in SOS format."""
    if freq_hz <= 0.0 or freq_hz >= sr * 0.49 or abs(gain_db) < 1e-4:
        return np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq_hz / float(sr)
    alpha = math.sin(w0) / (2.0 * max(0.1, q))
    cos_w0 = math.cos(w0)

    b0 = 1.0 + alpha * a
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * a
    a0 = 1.0 + alpha / a
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / a
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _highpass_80hz(wav: np.ndarray, sr: int) -> np.ndarray:
    nyq = 0.5 * float(sr)
    cutoff = min(80.0 / nyq, 0.45)
    if cutoff <= 0.0:
        return wav
    sos = signal.butter(4, cutoff, btype="highpass", output="sos")
    if len(wav) > 32:
        try:
            return signal.sosfiltfilt(sos, wav).astype(np.float32)
        except Exception:
            pass
    return signal.sosfilt(sos, wav).astype(np.float32)


def _vocal_eq(wav: np.ndarray, sr: int) -> np.ndarray:
    sos_warm = _rbj_peaking_sos(200.0, sr, gain_db=0.8, q=1.2)
    sos_pres = _rbj_peaking_sos(3200.0, sr, gain_db=1.5, q=1.0)
    sos = np.vstack([sos_warm, sos_pres])
    return signal.sosfilt(sos, wav).astype(np.float32)


def _deesser(
    wav: np.ndarray,
    sr: int,
    low_hz: float = 5500.0,
    high_hz: float = 9500.0,
    thresh_db: float = -24.0,
    max_reduction_db: float = 6.0,
) -> np.ndarray:
    """Split-band dynamic de-esser attenuating harsh sibilants."""
    nyq = 0.5 * float(sr)
    if sr < 22050 or high_hz >= nyq * 0.96 or len(wav) < 128:
        return wav
    sos = signal.butter(3, [low_hz / nyq, high_hz / nyq], btype="bandpass", output="sos")
    sib = signal.sosfilt(sos, wav).astype(np.float32)

    # Fast envelope follower on sibilant band
    win = max(1, int(round(sr * 0.005)))
    kernel = np.ones(win, dtype=np.float32) / float(win)
    env = np.sqrt(np.convolve(sib * sib, kernel, mode="same") + 1e-12)
    env_db = 20.0 * np.log10(np.maximum(env, 1e-10))

    over_db = np.maximum(0.0, env_db - thresh_db)
    atten_db = np.minimum(max_reduction_db, over_db * 0.65)
    gain = np.power(10.0, -atten_db / 20.0).astype(np.float32)

    # Only reduce the sibilant band so overall clarity remains natural
    out = (wav - sib) + sib * gain
    return out.astype(np.float32)


def _compressor(
    wav: np.ndarray,
    sr: int,
    thresh_db: float = -18.0,
    ratio: float = 2.5,
    attack_ms: float = 10.0,
    release_ms: float = 120.0,
    ceiling: float = 0.891,
) -> np.ndarray:
    """Soft-knee RMS/peak hybrid compressor with gentle makeup and peak limit."""
    if len(wav) < 64:
        return wav
    arr = wav.astype(np.float32)
    abs_x = np.abs(arr)

    # Smooth block-based gain envelope for fast pure-NumPy execution
    block = max(1, int(round(sr * 0.005)))
    n_blocks = int(math.ceil(len(arr) / float(block)))
    padded = np.pad(abs_x, (0, n_blocks * block - len(arr)))
    blk_env = np.sqrt(np.mean(padded.reshape(n_blocks, block) ** 2, axis=1) + 1e-12)

    att_coeff = math.exp(-float(block) / max(1.0, sr * (attack_ms / 1000.0)))
    rel_coeff = math.exp(-float(block) / max(1.0, sr * (release_ms / 1000.0)))
    smooth = np.empty_like(blk_env)
    cur = 0.0
    for i, val in enumerate(blk_env):
        v = float(val)
        c = att_coeff if v > cur else rel_coeff
        cur = c * cur + (1.0 - c) * v
        smooth[i] = cur

    env_db = 20.0 * np.log10(np.maximum(smooth, 1e-10))
    knee = 4.0
    gain_db = np.zeros_like(env_db)
    for i, db in enumerate(env_db):
        over = float(db) - thresh_db
        if over <= -knee * 0.5:
            gain_db[i] = 0.0
        elif over >= knee * 0.5:
            gain_db[i] = -(over * (1.0 - 1.0 / ratio))
        else:
            x = over + knee * 0.5
            gain_db[i] = -((1.0 - 1.0 / ratio) * (x * x) / (2.0 * knee))

    blk_gain = np.power(10.0, gain_db / 20.0).astype(np.float32)
    centers = (np.arange(n_blocks) * block) + (block * 0.5)
    sample_gain = np.interp(np.arange(len(arr)), centers, blk_gain).astype(np.float32)
    out = arr * sample_gain

    # Gentle makeup limited safely below ceiling (-1 dBFS)
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > 1e-6:
        makeup = min(1.35, ceiling / peak)
        out = out * makeup
        final_peak = float(np.max(np.abs(out)))
        if final_peak > ceiling:
            out = out * (ceiling / final_peak)
    return out.astype(np.float32)


def apply_post_dsp(wav: np.ndarray, sr: int) -> tuple[np.ndarray, dict[str, Any]]:
    """Run 80 Hz HPF + gentle vocal EQ + split-band de-esser + soft-knee compressor."""
    arr = np.asarray(wav, dtype=np.float32).reshape(-1)
    if arr.size < 64:
        return arr, {"status": "skipped", "reason": "too_short", "steps": []}

    out = _highpass_80hz(arr, sr)
    out = _vocal_eq(out, sr)
    out = _deesser(out, sr)
    out = _compressor(out, sr)
    out = np.clip(out, -0.99, 0.99).astype(np.float32)
    return out, {
        "status": "active",
        "method": "scipy_dsp_chain",
        "steps": ["hpf_80hz", "eq", "deesser", "compressor"],
    }


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def apply_neural_enhance(
    wav: np.ndarray,
    sr: int,
    hw: dict[str, Any] | None = None,
    low_vram: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Optional VoiceFixer / AudioSR enhancer with strict VRAM checks and CPU fallback."""
    arr = np.asarray(wav, dtype=np.float32).reshape(-1)
    has_vf = _module_available("voicefixer")
    has_asr = _module_available("audiosr")

    if not has_vf and not has_asr:
        return arr, {
            "status": "skipped",
            "method": "none",
            "reason": "neural_enhancer_not_installed",
        }

    h = hw or {}
    free_vram = float(h.get("vram_free_gb") or 0.0)
    use_cuda = bool(h.get("cuda")) and (not low_vram) and free_vram >= 4.0
    device = "cuda" if use_cuda else "cpu"

    # Protect system RAM on tiny machines when falling back to CPU
    ram_avail = float(h.get("ram_available_gb") or 4.0)
    if device == "cpu" and ram_avail < 1.5:
        return arr, {
            "status": "skipped",
            "method": "none",
            "reason": "insufficient_memory",
        }

    model = None
    try:
        if has_vf:
            import soundfile as sf
            import tempfile
            from pathlib import Path
            from voicefixer import VoiceFixer

            model = VoiceFixer()
            with tempfile.TemporaryDirectory(prefix="ss_vf_") as td:
                in_p = Path(td) / "in.wav"
                out_p = Path(td) / "out.wav"
                sf.write(str(in_p), np.clip(arr, -1.0, 1.0), sr, subtype="PCM_16")
                model.restore(input=str(in_p), output=str(out_p), cuda=use_cuda, mode=0)
                if out_p.is_file():
                    enhanced, e_sr = sf.read(str(out_p), dtype="float32")
                    if enhanced.ndim > 1:
                        enhanced = np.mean(enhanced, axis=1, dtype=np.float32)
                    if int(e_sr) != int(sr):
                        g = math.gcd(int(e_sr), int(sr))
                        enhanced = signal.resample_poly(enhanced, int(sr) // g, int(e_sr) // g).astype(np.float32)
                    return enhanced.astype(np.float32), {
                        "status": "active",
                        "method": "voicefixer",
                        "device": device,
                    }
        elif has_asr:
            return arr, {
                "status": "skipped",
                "method": "audiosr",
                "reason": "audiosr_adapter_unavailable",
            }
    except Exception as exc:
        return arr, {
            "status": "skipped",
            "method": "voicefixer" if has_vf else "audiosr",
            "reason": f"fallback:{type(exc).__name__}",
        }
    finally:
        model = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    return arr, {
        "status": "skipped",
        "method": "none",
        "reason": "no_output",
    }


def process_speech_chunk(
    wav: np.ndarray,
    sr: int,
    flags: dict[str, bool],
    hw: dict[str, Any] | None = None,
    low_vram: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run Layer 4 post-generation pipeline strictly honoring feature flags."""
    out = np.asarray(wav, dtype=np.float32).reshape(-1)
    report: dict[str, Any] = {
        "post_dsp": {"status": "disabled"},
        "post_neural_enhance": {"status": "disabled"},
    }

    if flags.get("feature_post_dsp", True):
        out, dsp_info = apply_post_dsp(out, sr)
        report["post_dsp"] = dsp_info

    if flags.get("feature_post_neural_enhance", False):
        out, ne_info = apply_neural_enhance(out, sr, hw=hw, low_vram=low_vram)
        report["post_neural_enhance"] = ne_info

    return out.astype(np.float32), report
