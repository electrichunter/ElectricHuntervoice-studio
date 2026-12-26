from __future__ import annotations

import math
import re
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy import ndimage, signal

from backend.config import TEMP_DIR

TARGET_SR = 24000
CHUNK_SECONDS = 10.0
AUTO_SPLIT_THRESHOLD = 15.0

_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")


class AudioError(Exception):
    def __init__(self, code: str, message: str = "") -> None:
        super().__init__(message or code)
        self.code = code
        self.message = message or code


def find_ffmpeg() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        cand = imageio_ffmpeg.get_ffmpeg_exe()
        if cand and Path(cand).is_file():
            return cand
    except Exception:
        pass
    return None


def probe_duration(path: str | Path) -> float:
    p = Path(path)
    if not p.is_file():
        raise AudioError("audio_unreadable", "File does not exist")
    try:
        info = sf.info(str(p))
        if info.duration and info.duration > 0:
            return float(info.duration)
    except Exception:
        pass

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise AudioError("audio_unreadable", "Cannot probe duration without ffmpeg")
    try:
        res = subprocess.run(
            [ffmpeg, "-i", str(p)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
        m = _DURATION_RE.search(res.stderr or "")
        if m:
            hh, mm, ss = int(m.group(1)), int(m.group(2)), float(m.group(3))
            return hh * 3600.0 + mm * 60.0 + ss
    except Exception as exc:
        raise AudioError("audio_unreadable", str(exc)) from exc
    raise AudioError("audio_unreadable", "Duration unavailable")


def _decode_with_ffmpeg(
    path: Path,
    start_sec: float | None = None,
    duration_sec: float | None = None,
) -> tuple[np.ndarray, int]:
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise AudioError("audio_unreadable", "ffmpeg not available to decode audio")
    tmp_wav = TEMP_DIR / f"decode_{uuid.uuid4().hex}.wav"
    cmd = [ffmpeg, "-y"]
    if start_sec is not None and start_sec > 0:
        cmd.extend(["-ss", f"{start_sec:.3f}"])
    cmd.extend(["-i", str(path)])
    if duration_sec is not None and duration_sec > 0:
        cmd.extend(["-t", f"{duration_sec:.3f}"])
    cmd.extend(["-ac", "1", "-ar", str(TARGET_SR), "-f", "wav", str(tmp_wav)])
    try:
        res = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=300,
        )
        if res.returncode != 0 or not tmp_wav.is_file():
            raise AudioError("audio_unreadable", "ffmpeg decode failed")
        data, sr = sf.read(str(tmp_wav), dtype="float32", always_2d=True)
        return data, int(sr)
    except AudioError:
        raise
    except Exception as exc:
        raise AudioError("audio_unreadable", str(exc)) from exc
    finally:
        if tmp_wav.exists():
            try:
                tmp_wav.unlink()
            except OSError:
                pass


def load_any(path: str | Path) -> tuple[np.ndarray, int]:
    p = Path(path)
    if not p.is_file():
        raise AudioError("audio_unreadable", "File does not exist")
    try:
        data, sr = sf.read(str(p), dtype="float32", always_2d=True)
        if data.size == 0:
            raise AudioError("audio_unreadable", "Empty audio")
        return data, int(sr)
    except AudioError:
        raise
    except Exception:
        data, sr = _decode_with_ffmpeg(p)
        if data.size == 0:
            raise AudioError("audio_unreadable", "Empty audio")
        return data, sr


def to_mono(wav: np.ndarray) -> np.ndarray:
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim == 1:
        return arr
    if arr.shape[1] == 1:
        return arr[:, 0]
    return np.mean(arr, axis=1, dtype=np.float32)


def resample(wav: np.ndarray, sr: int, target_sr: int = TARGET_SR) -> np.ndarray:
    if sr == target_sr:
        return np.asarray(wav, dtype=np.float32)
    g = math.gcd(int(sr), int(target_sr))
    up = int(target_sr) // g
    down = int(sr) // g
    out = signal.resample_poly(wav, up, down)
    return np.asarray(out, dtype=np.float32)


def frame_db(
    wav: np.ndarray,
    sr: int = TARGET_SR,
    frame_sec: float = 0.025,
    hop_sec: float | None = None,
) -> tuple[np.ndarray, int, int]:
    arr = np.asarray(wav, dtype=np.float32)
    frame_len = max(1, int(round(sr * frame_sec)))
    hop_len = max(1, int(round(sr * (hop_sec if hop_sec is not None else frame_sec))))
    n = len(arr)
    if n < frame_len:
        rms = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2))) if n > 0 else 0.0
        db = 20.0 * math.log10(max(rms, 1e-10))
        return np.array([db], dtype=np.float32), frame_len, hop_len

    n_frames = 1 + (n - frame_len) // hop_len
    stride = arr.strides[0]
    windows = np.lib.stride_tricks.as_strided(
        arr,
        shape=(n_frames, frame_len),
        strides=(stride * hop_len, stride),
    )
    rms = np.sqrt(np.mean(windows.astype(np.float64) ** 2, axis=1))
    dbs = 20.0 * np.log10(np.maximum(rms, 1e-10))
    return dbs.astype(np.float32), frame_len, hop_len


def trim_silence(
    wav: np.ndarray,
    sr: int = TARGET_SR,
    thresh_db: float = -45.0,
    keep_ms: float = 20.0,
) -> np.ndarray:
    arr = np.asarray(wav, dtype=np.float32)
    if arr.size == 0:
        return arr
    dbs, frame_len, hop_len = frame_db(arr, sr=sr, frame_sec=0.025, hop_sec=0.01)
    peak_db = float(np.max(dbs))
    if peak_db <= thresh_db:
        return np.array([], dtype=np.float32)
    eff_thresh = max(thresh_db, peak_db - 40.0)
    active = np.where(dbs > eff_thresh)[0]
    if active.size == 0:
        return np.array([], dtype=np.float32)
    keep_samples = int(round(sr * keep_ms / 1000.0))
    start = max(0, int(active[0]) * hop_len - keep_samples)
    end = min(len(arr), int(active[-1]) * hop_len + frame_len + keep_samples)
    return arr[start:end].copy()


def estimate_snr(wav: np.ndarray, sr: int = TARGET_SR) -> float:
    dbs, _, _ = frame_db(wav, sr=sr, frame_sec=0.025, hop_sec=0.025)
    if dbs.size == 0:
        return 0.0
    speech_db = max(-100.0, float(np.percentile(dbs, 95)))
    noise_db = max(-100.0, float(np.percentile(dbs, 10)))
    return max(0.0, speech_db - noise_db)


def denoise(wav: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    arr = np.asarray(wav, dtype=np.float32)
    n_orig = len(arr)
    if n_orig < 1024:
        return arr
    _f, _t, zxx = signal.stft(arr, fs=sr, nperseg=1024, noverlap=768)
    mag = np.abs(zxx)
    power = np.mean(mag**2, axis=0)
    n_noise = max(1, int(round(power.size * 0.15)))
    quiet_idx = np.argsort(power)[:n_noise]
    noise_profile = np.mean(mag[:, quiet_idx], axis=1, keepdims=True)
    eps = 1e-10
    gain = np.clip((mag - 1.5 * noise_profile) / (mag + eps), 0.1, 1.0)
    gain = ndimage.uniform_filter(gain, size=(3, 5))
    _, out = signal.istft(zxx * gain, fs=sr, nperseg=1024, noverlap=768)
    out = out[:n_orig]
    if len(out) < n_orig:
        out = np.pad(out, (0, n_orig - len(out)))
    return out.astype(np.float32)


def measure_quality(wav: np.ndarray, sr: int, clip_ratio: float) -> dict[str, Any]:
    duration = float(len(wav)) / float(sr) if sr > 0 else 0.0
    rms = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2))) if len(wav) > 0 else 0.0
    rms_db = 20.0 * math.log10(max(rms, 1e-10))
    snr_db = estimate_snr(wav, sr=sr)

    if duration < 3.0 or snr_db < 12.0 or clip_ratio > 0.01 or rms_db < -45.0:
        label = "poor"
    elif duration >= 6.0 and snr_db >= 25.0 and clip_ratio < 0.001:
        label = "good"
    else:
        label = "fair"

    dur_score = min(duration, 15.0) / 15.0 * 50.0
    snr_score = max(0.0, min(snr_db, 40.0)) / 40.0 * 50.0
    clip_penalty = min(30.0, clip_ratio * 1000.0)
    score = max(0.0, min(100.0, dur_score + snr_score - clip_penalty))

    return {
        "label": label,
        "score": round(score, 1),
        "duration": round(duration, 2),
        "snr_db": round(snr_db, 1),
        "clip_ratio": round(float(clip_ratio), 6),
        "rms_db": round(rms_db, 1),
    }


def _preprocess_array(mono_orig: np.ndarray, sr: int) -> tuple[np.ndarray, dict[str, Any]]:
    arr = np.asarray(mono_orig, dtype=np.float32)
    if arr.size == 0:
        raise AudioError("audio_unreadable", "Empty audio")
    clip_ratio = float(np.mean(np.abs(arr) > 0.99))

    wav = resample(arr, sr, TARGET_SR)
    wav = trim_silence(wav, TARGET_SR, thresh_db=-45.0, keep_ms=20.0)

    if len(wav) < int(0.5 * TARGET_SR):
        raise AudioError("audio_too_short", "Audio shorter than 0.5 seconds after trim")

    quality = measure_quality(wav, TARGET_SR, clip_ratio)

    if quality["snr_db"] < 35.0:
        wav = denoise(wav, TARGET_SR)

    peak = float(np.max(np.abs(wav))) if len(wav) > 0 else 0.0
    if peak > 1e-6:
        wav = wav * (0.89 / peak)

    return wav.astype(np.float32), quality


def preprocess(path: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
    raw_2d, sr = load_any(path)
    mono_orig = to_mono(raw_2d)
    return _preprocess_array(mono_orig, sr)


def split_and_preprocess(
    path: str | Path,
    chunk_sec: float = CHUNK_SECONDS,
    split_threshold: float = AUTO_SPLIT_THRESHOLD,
) -> tuple[list[tuple[np.ndarray, dict[str, Any]]], dict[str, Any]]:
    p = Path(path)
    dur = probe_duration(p)
    if dur <= split_threshold:
        wav, q = preprocess(p)
        return [(wav, q)], {
            "auto_split": False,
            "original_duration": q["duration"],
            "chunks_created": 1,
            "chunks_skipped": 0,
            "chunk_seconds": int(chunk_sec),
        }

    results: list[tuple[np.ndarray, dict[str, Any]]] = []
    skipped = 0

    # Preferred zero-copy streaming path via soundfile (handles 10-120 min WAV/FLAC/OGG easily)
    sf_ok = False
    try:
        with sf.SoundFile(str(p), "r") as snd:
            sf_ok = True
            sr = int(snd.samplerate)
            block_frames = max(1, int(round(chunk_sec * sr)))
            while True:
                block = snd.read(frames=block_frames, dtype="float32", always_2d=True)
                if block.size == 0:
                    break
                mono = to_mono(block)
                try:
                    wav, q = _preprocess_array(mono, sr)
                    results.append((wav, q))
                except AudioError:
                    skipped += 1
    except Exception:
        if sf_ok and results:
            pass
        else:
            results = []
            skipped = 0
            sf_ok = False

    if not sf_ok:
        ffmpeg = find_ffmpeg()
        if not ffmpeg:
            raise AudioError("audio_unreadable", "ffmpeg required to split this format")
        seg_dir = TEMP_DIR / f"split_{uuid.uuid4().hex}"
        seg_dir.mkdir(parents=True, exist_ok=True)
        try:
            pattern = str(seg_dir / "seg_%05d.wav")
            res = subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-i",
                    str(p),
                    "-ac",
                    "1",
                    "-ar",
                    str(TARGET_SR),
                    "-f",
                    "segment",
                    "-segment_time",
                    f"{chunk_sec:.2f}",
                    "-reset_timestamps",
                    "1",
                    pattern,
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=600,
            )
            if res.returncode != 0:
                raise AudioError("audio_unreadable", "ffmpeg segment split failed")
            for seg_file in sorted(seg_dir.glob("seg_*.wav")):
                try:
                    data, s_sr = sf.read(str(seg_file), dtype="float32", always_2d=True)
                    wav, q = _preprocess_array(to_mono(data), int(s_sr))
                    results.append((wav, q))
                except AudioError:
                    skipped += 1
        finally:
            shutil.rmtree(seg_dir, ignore_errors=True)

    if not results:
        raise AudioError("audio_too_short", "No valid speech chunks found")

    return results, {
        "auto_split": True,
        "original_duration": round(dur, 2),
        "chunks_created": len(results),
        "chunks_skipped": skipped,
        "chunk_seconds": int(chunk_sec),
    }


def analyze_file(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    dur = probe_duration(p)
    if dur <= AUTO_SPLIT_THRESHOLD:
        _wav, q = preprocess(p)
        return {
            "quality": q,
            "auto_split": False,
            "original_duration": q["duration"],
            "estimated_chunks": 1,
            "chunk_seconds": int(CHUNK_SECONDS),
        }

    # Sample up to 5 evenly spaced 10-second windows without loading full audio into RAM
    n_samples = min(5, max(2, int(dur // CHUNK_SECONDS)))
    max_start = max(0.0, dur - CHUNK_SECONDS)
    starts = [max_start * (i / max(1, n_samples - 1)) for i in range(n_samples)]
    qualities: list[dict[str, Any]] = []

    try:
        with sf.SoundFile(str(p), "r") as snd:
            sr = int(snd.samplerate)
            frames = int(round(CHUNK_SECONDS * sr))
            for st in starts:
                snd.seek(min(max(0, snd.frames - 1), int(round(st * sr))))
                block = snd.read(frames=frames, dtype="float32", always_2d=True)
                if block.size == 0:
                    continue
                try:
                    _w, q = _preprocess_array(to_mono(block), sr)
                    qualities.append(q)
                except AudioError:
                    continue
    except Exception:
        for st in starts:
            try:
                data, s_sr = _decode_with_ffmpeg(p, start_sec=st, duration_sec=CHUNK_SECONDS)
                _w, q = _preprocess_array(to_mono(data), s_sr)
                qualities.append(q)
            except AudioError:
                continue

    if not qualities:
        raise AudioError("audio_too_short", "No valid speech detected in audio")

    best_q = max(qualities, key=lambda x: float(x.get("score") or 0.0))
    return {
        "quality": best_q,
        "auto_split": True,
        "original_duration": round(dur, 2),
        "estimated_chunks": int(math.ceil(dur / CHUNK_SECONDS)),
        "chunk_seconds": int(CHUNK_SECONDS),
    }


def save_wav(path: str | Path, wav: np.ndarray, sr: int = TARGET_SR) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(np.asarray(wav, dtype=np.float32), -1.0, 1.0)
    sf.write(str(p), arr, sr, subtype="PCM_16")


def encode_mp3(wav_path: str | Path, mp3_path: str | Path) -> bool:
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return False
    res = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-i",
            str(wav_path),
            "-codec:a",
            "libmp3lame",
            "-q:a",
            "2",
            str(mp3_path),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=120,
    )
    return res.returncode == 0 and Path(mp3_path).is_file()


def zero_run_lengths(wav: np.ndarray, eps: float = 0.0) -> list[int]:
    arr = np.asarray(wav)
    is_zero = np.abs(arr) <= eps
    runs: list[int] = []
    cur = 0
    for z in is_zero:
        if z:
            cur += 1
        elif cur > 0:
            runs.append(cur)
            cur = 0
    if cur > 0:
        runs.append(cur)
    return runs
