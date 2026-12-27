from __future__ import annotations

import json
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from backend import audio, config, engine, models
from backend.config import PROFILES_DIR, VOICES_DIR

_TR_MAP = str.maketrans(
    {
        "ç": "c",
        "Ç": "c",
        "ğ": "g",
        "Ğ": "g",
        "ı": "i",
        "İ": "i",
        "ö": "o",
        "Ö": "o",
        "ş": "s",
        "Ş": "s",
        "ü": "u",
        "Ü": "u",
    }
)

ANCHOR_MAP: dict[tuple[str, str], str] = {
    ("tr", "male"): "ahmet",
    ("tr", "female"): "emel",
    ("de", "male"): "de_male_default",
    ("de", "female"): "de_female_default",
    ("en", "male"): "en_male_default",
    ("en", "female"): "en_female_default",
}

_ANCHOR_INSTRUCT: dict[str, str] = {
    "ahmet": "male, young adult, moderate pitch",
    "emel": "female, young adult, moderate pitch",
    "de_male_default": "male, young adult, moderate pitch",
    "de_female_default": "female, young adult, moderate pitch",
    "en_male_default": "male, young adult, moderate pitch",
    "en_female_default": "female, young adult, moderate pitch",
}

VALID_GENDERS = ("male", "female")
_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_\-.]{0,80}$")
_VER_SUFFIX_RE = re.compile(r"_v(\d+)\.(\d+)$")
_VER_STR_RE = re.compile(r"^(\d+)\.(\d+)$")


def resolve_internal_anchor(language: str, gender: str) -> str:
    lang = (language or "tr").strip().lower()
    if lang not in ("tr", "en", "de"):
        lang = "tr"
    gen = (gender or "male").strip().lower()
    if gen not in VALID_GENDERS:
        gen = "male"
    return ANCHOR_MAP[(lang, gen)]


def _normalize_gender(gender: str | None) -> str:
    gen = (gender or "male").strip().lower()
    if gen not in VALID_GENDERS:
        raise ValueError("invalid_gender")
    return gen


def _normalize_lang(language: str | None) -> str:
    lang = (language or "tr").strip().lower()
    return lang if lang in ("tr", "en", "de") else "tr"


def slugify(text: str) -> str:
    s = text.translate(_TR_MAP).lower()
    s = re.sub(r"[^a-z0-9]+", "-", s).strip("-")
    return (s[:40] or "voice")


def slugify_profile(text: str) -> str:
    s = text.translate(_TR_MAP).lower()
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return (s[:40] or "voice")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _meta_file(vd: Path) -> Path | None:
    cfg = vd / "config.json"
    if cfg.is_file():
        return cfg
    mf = vd / "meta.json"
    if mf.is_file():
        return mf
    return None


def _is_under_dir(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _next_profile_id(slug: str) -> tuple[str, str, str]:
    max_pair: tuple[int, int] | None = None
    pat = re.compile(rf"^{re.escape(slug)}_v(\d+)\.(\d+)$")
    for base in (PROFILES_DIR, VOICES_DIR):
        if not base.is_dir():
            continue
        for entry in base.iterdir():
            if not entry.is_dir():
                continue
            m = pat.match(entry.name)
            if m:
                pair = (int(m.group(1)), int(m.group(2)))
                if max_pair is None or pair > max_pair:
                    max_pair = pair
                continue
            mf = _meta_file(entry)
            if mf is None:
                continue
            try:
                raw = json.loads(mf.read_text(encoding="utf-8"))
                if raw.get("base_name") == slug:
                    vm = _VER_STR_RE.match(str(raw.get("version_str") or ""))
                    if vm:
                        pair = (int(vm.group(1)), int(vm.group(2)))
                        if max_pair is None or pair > max_pair:
                            max_pair = pair
            except (OSError, json.JSONDecodeError):
                continue

    if max_pair is None:
        major, minor = 1, 0
    else:
        major, minor = max_pair[0], max_pair[1] + 1
    ver_str = f"{major}.{minor}"
    vid = f"{slug}_v{ver_str}"
    display_name = f"{slug} v{ver_str}"
    return vid, ver_str, display_name


def _bump_version_str(ver_str: str | None, fallback_int: int = 1) -> str:
    m = _VER_STR_RE.match(str(ver_str or ""))
    if m:
        return f"{int(m.group(1))}.{int(m.group(2)) + 1}"
    return f"1.{max(1, int(fallback_int))}"


def _voice_dir(voice_id: str) -> Path:
    if not voice_id or ".." in voice_id or not _ID_RE.match(voice_id):
        raise KeyError("voice_not_found")
    for base in (PROFILES_DIR, VOICES_DIR):
        root = base.resolve()
        vd = (root / voice_id).resolve()
        try:
            vd.relative_to(root)
        except ValueError:
            continue
        if _meta_file(vd) is not None:
            return vd
    raise KeyError("voice_not_found")


def _load_meta(vd: Path) -> dict[str, Any]:
    mf = _meta_file(vd)
    if mf is None:
        raise KeyError("voice_not_found")
    return json.loads(mf.read_text(encoding="utf-8"))


def _save_meta(vd: Path, meta: dict[str, Any]) -> None:
    config.assert_not_base_path(vd)
    target = (vd / "config.json") if _is_under_dir(vd, PROFILES_DIR) else (vd / "meta.json")
    target.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _strip_internal(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            k: _strip_internal(v)
            for k, v in obj.items()
            if not (isinstance(k, str) and k.startswith("internal_"))
        }
    if isinstance(obj, list):
        return [_strip_internal(x) for x in obj]
    return obj


def _build_metrics(
    meta: dict[str, Any],
    before_score: float | None = None,
    before_snr: float | None = None,
) -> dict[str, Any]:
    q = meta.get("quality") or {}
    score = round(float(q.get("score") or 0.0), 1)
    snr_db = round(float(q.get("snr_db") or 0.0), 1)
    rms_db = round(float(q.get("rms_db") or 0.0), 1)
    clip_ratio = float(q.get("clip_ratio") or 0.0)
    history = list(meta.get("history") or [])

    prev_metrics = meta.get("metrics") or {}
    initial_score = float(prev_metrics.get("initial_score") or (before_score if before_score is not None else score))
    if not history and initial_score:
        initial_score = score if before_score is None else before_score

    delta = round(score - before_score, 1) if before_score is not None else round(float(prev_metrics.get("delta") or 0.0), 1)
    total_gain = round(score - initial_score, 1)
    snr_delta = round(snr_db - before_snr, 1) if before_snr is not None else round(float(prev_metrics.get("snr_delta_db") or 0.0), 1)

    tr_rep = None
    mpath = meta.get("model_path") or ""
    if mpath and Path(mpath).is_dir():
        tr_rep = models.read_training_report(Path(mpath))
    if tr_rep is None and isinstance(prev_metrics.get("training_report"), dict):
        tr_rep = prev_metrics["training_report"]

    return {
        "score": score,
        "initial_score": round(initial_score, 1),
        "delta": delta,
        "total_gain": total_gain,
        "snr_db": snr_db,
        "snr_delta_db": snr_delta,
        "rms_db": rms_db,
        "clip_pct": round(clip_ratio * 100.0, 3),
        "sample_rate": audio.TARGET_SR,
        "version": int(meta.get("version") or 1),
        "training_report": tr_rep,
    }


def _public_meta(meta: dict[str, Any], vd: Path | None = None) -> dict[str, Any]:
    out = _strip_internal(meta)
    vid = out["id"]
    resolved_vd = vd
    if resolved_vd is None:
        p_cand = PROFILES_DIR / vid
        resolved_vd = p_cand if p_cand.is_dir() else (VOICES_DIR / vid)

    in_profiles = _is_under_dir(resolved_vd, PROFILES_DIR)
    out["sample_count"] = len(out.get("samples") or [])
    out["reference_url"] = f"/api/voices/{vid}/reference"
    out["has_reference"] = (resolved_vd / "reference.wav").is_file()
    out["has_adapter"] = (resolved_vd / "adapter.safetensors").is_file()
    out["source_type"] = out.get("source_type") or "cloned"
    out["model_path"] = out.get("model_path") or ""
    out["gender"] = out.get("gender") or "male"
    out["language"] = out.get("language") or "tr"
    out["base_model"] = out.get("base_model") or "omni_model_v1"
    out["base_name"] = out.get("base_name") or vid
    out["version_str"] = out.get("version_str") or f"1.{max(0, int(out.get('version') or 1) - 1)}"
    out["isolated_dir"] = f"models/profiles/{vid}" if in_profiles else f"voices/{vid}"

    metrics = out.get("metrics")
    if not isinstance(metrics, dict) or (out["source_type"] == "trained_model" and not metrics.get("training_report")):
        metrics = _build_metrics(out)
    out["metrics"] = _strip_internal(metrics)
    out["history"] = _strip_internal(list(out.get("history") or []))
    return out


def get_internal_anchor_instruct(voice_id: str) -> str | None:
    try:
        vd = _voice_dir(voice_id)
        meta = _load_meta(vd)
    except (KeyError, OSError, json.JSONDecodeError):
        return None
    anchor = str(meta.get("internal_anchor_speaker") or "").strip()
    if not anchor:
        anchor = resolve_internal_anchor(
            str(meta.get("language") or "tr"),
            str(meta.get("gender") or "male"),
        )
    return _ANCHOR_INSTRUCT.get(anchor)


def list_voices() -> list[dict[str, Any]]:
    PROFILES_DIR.mkdir(parents=True, exist_ok=True)
    VOICES_DIR.mkdir(parents=True, exist_ok=True)
    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for base in (PROFILES_DIR, VOICES_DIR):
        for entry in base.iterdir():
            if not entry.is_dir():
                continue
            if _meta_file(entry) is None:
                continue
            try:
                raw = _load_meta(entry)
                vid = str(raw.get("id") or entry.name)
                if vid in seen:
                    continue
                seen.add(vid)
                raw["id"] = vid
                items.append(_public_meta(raw, entry))
            except (OSError, json.JSONDecodeError):
                continue
    items.sort(key=lambda x: x.get("updated") or x.get("created") or "", reverse=True)
    return items


def get_voice(voice_id: str) -> tuple[Path, dict[str, Any]]:
    vd = _voice_dir(voice_id)
    return vd, _public_meta(_load_meta(vd), vd)


def get_reference_path(voice_id: str) -> Path:
    vd = _voice_dir(voice_id)
    ref = vd / "reference.wav"
    if not ref.is_file():
        raise KeyError("file_not_found")
    return ref


def delete_voice(voice_id: str) -> None:
    vd = _voice_dir(voice_id)
    config.assert_not_base_path(vd)
    shutil.rmtree(vd)


def _add_samples(
    vd: Path,
    meta: dict[str, Any],
    paths: list[Path],
    ref_text: str | None = None,
) -> dict[str, Any]:
    config.assert_not_base_path(vd)
    samples_dir = vd / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    existing = meta.setdefault("samples", [])
    next_idx = len(existing) + 1
    assign_ref = (
        ref_text.strip()
        if (ref_text and ref_text.strip() and len(paths) == 1)
        else None
    )
    any_split = False
    total_created = 0
    total_skipped = 0
    flags = config.get_feature_flags()
    last_pipeline: dict[str, Any] = {}
    for src in paths:
        chunks, info = audio.split_and_preprocess(src, flags=flags)
        if info.get("auto_split"):
            any_split = True
        total_skipped += int(info.get("chunks_skipped") or 0)
        if info.get("pipeline"):
            last_pipeline = dict(info["pipeline"])
        chunk_ref = assign_ref if len(chunks) == 1 else None
        for wav, quality in chunks:
            while (samples_dir / f"{next_idx:03d}.wav").exists():
                next_idx += 1
            fname = f"{next_idx:03d}.wav"
            audio.save_wav(samples_dir / fname, wav, audio.TARGET_SR)
            existing.append(
                {
                    "file": fname,
                    "duration": quality["duration"],
                    "quality": quality,
                    "added": _now_iso(),
                    "ref_text": chunk_ref,
                }
            )
            next_idx += 1
            total_created += 1
    return {
        "auto_split": any_split,
        "chunks_created": total_created,
        "chunks_skipped": total_skipped,
        "chunk_seconds": int(audio.CHUNK_SECONDS),
        "pipeline": last_pipeline,
    }


def rebuild_reference(vd: Path, meta: dict[str, Any]) -> dict[str, Any]:
    config.assert_not_base_path(vd)
    samples = list(meta.get("samples") or [])
    if not samples:
        raise audio.AudioError("no_audio", "No samples available")

    # Best quality first
    ranked = sorted(
        samples,
        key=lambda s: float((s.get("quality") or {}).get("score") or 0.0),
        reverse=True,
    )

    sr = audio.TARGET_SR
    max_per_sample = int(10.0 * sr)
    max_total = int(15.0 * sr)
    gap = np.zeros(int(0.3 * sr), dtype=np.float32)

    pieces: list[np.ndarray] = []
    used_texts: list[str] = []
    all_have_text = True
    cur_len = 0

    for s in ranked:
        sp = vd / "samples" / s["file"]
        if not sp.is_file():
            continue
        wav, s_sr = sf.read(str(sp), dtype="float32")
        if wav.ndim > 1:
            wav = audio.to_mono(wav)
        if s_sr != sr:
            wav = audio.resample(wav, s_sr, sr)
        if len(wav) > max_per_sample:
            wav = wav[:max_per_sample]
        if len(wav) == 0:
            continue

        needed = len(wav) + (len(gap) if pieces else 0)
        if pieces and cur_len + needed > max_total:
            remaining = max_total - cur_len - len(gap)
            if remaining >= int(1.0 * sr):
                pieces.append(gap)
                pieces.append(wav[:remaining])
                cur_len += len(gap) + remaining
                all_have_text = False
            break

        if pieces:
            pieces.append(gap)
            cur_len += len(gap)
        pieces.append(wav.astype(np.float32))
        cur_len += len(wav)

        rt = (s.get("ref_text") or "").strip()
        if rt:
            used_texts.append(rt)
        else:
            all_have_text = False

        if cur_len >= max_total:
            break

    if not pieces:
        raise audio.AudioError("no_audio", "No readable samples")

    combined = np.concatenate(pieces) if len(pieces) > 1 else pieces[0]
    ref_path = vd / "reference.wav"
    audio.save_wav(ref_path, combined, sr)

    clip_ratio = float(np.mean(np.abs(combined) > 0.99))
    ref_quality = audio.measure_quality(combined, sr, clip_ratio)
    combined_ref_text = " ".join(used_texts) if (all_have_text and used_texts) else None

    # Remove stale prompt & adapter files
    for old_name in ("prompt.pt", "prompt.json", "adapter.safetensors"):
        old_p = vd / old_name
        if old_p.exists():
            try:
                old_p.unlink()
            except OSError:
                pass

    with engine.ENGINE_LOCK:
        eng = engine.get_engine()
        final_ref_text = eng.build_prompt(
            vd,
            ref_path,
            combined_ref_text,
            model_override=meta.get("model_path") or None,
        )

    meta["adapter_file"] = "adapter.safetensors"
    meta["quality"] = ref_quality
    meta["reference_duration"] = round(len(combined) / float(sr), 2)
    meta["ref_text"] = final_ref_text
    meta["version"] = int(meta.get("version") or 0) + 1
    meta["updated"] = _now_iso()
    _save_meta(vd, meta)
    return meta


def create_voice(
    name: str,
    file_paths: list[Path],
    language: str = "tr",
    gender: str = "male",
    ref_text: str | None = None,
    transcript_confirmed: bool | None = None,
) -> dict[str, Any]:
    clean_name = (name or "").strip()
    if not clean_name:
        raise ValueError("name_required")
    if not file_paths:
        raise audio.AudioError("no_audio", "No audio files uploaded")
    flags = config.get_feature_flags()
    if flags.get("feature_asr_alignment", True) and transcript_confirmed is False:
        raise ValueError("transcript_confirmation_required")

    lang = _normalize_lang(language)
    gen = _normalize_gender(gender)
    slug = slugify_profile(clean_name)
    vid, ver_str, display_name = _next_profile_id(slug)

    vd = PROFILES_DIR / vid
    config.assert_not_base_path(vd)
    vd.mkdir(parents=True, exist_ok=True)
    try:
        now = _now_iso()
        meta: dict[str, Any] = {
            "id": vid,
            "name": display_name,
            "base_name": slug,
            "version_str": ver_str,
            "gender": gen,
            "language": lang,
            "base_model": "omni_model_v1",
            "adapter_file": "adapter.safetensors",
            "internal_anchor_speaker": resolve_internal_anchor(lang, gen),
            "source_type": "cloned",
            "model_path": "",
            "created": now,
            "updated": now,
            "version": 0,
            "samples": [],
            "ref_text": "",
            "quality": {},
            "reference_duration": 0.0,
        }
        split_info = _add_samples(vd, meta, file_paths, ref_text=ref_text)
        meta = rebuild_reference(vd, meta)
        meta["history"] = [
            {
                "version": meta["version"],
                "version_str": ver_str,
                "score": round(float((meta.get("quality") or {}).get("score") or 0.0), 1),
                "snr_db": round(float((meta.get("quality") or {}).get("snr_db") or 0.0), 1),
                "duration": meta.get("reference_duration") or 0.0,
                "samples": len(meta.get("samples") or []),
                "at": meta["updated"],
            }
        ]
        meta["metrics"] = _build_metrics(meta)
        _save_meta(vd, meta)
        out = _public_meta(meta, vd)
        out["split_info"] = split_info
        return out
    except Exception:
        shutil.rmtree(vd, ignore_errors=True)
        raise


def create_from_model(
    model_path: str,
    name: str | None = None,
    language: str = "tr",
    gender: str = "male",
) -> dict[str, Any]:
    resolved = models.validate_local_model_dir(model_path)
    display_input = (name or "").strip() or resolved.name
    models.register_custom_model(str(resolved), name=display_input)

    norm_target = os.path.normcase(str(resolved))
    for existing in list_voices():
        if existing.get("model_path") and os.path.normcase(existing["model_path"]) == norm_target:
            return existing

    lang = _normalize_lang(language)
    gen = _normalize_gender(gender)
    slug = slugify_profile(display_input)
    vid, ver_str, _auto_disp = _next_profile_id(slug)

    vd = PROFILES_DIR / vid
    config.assert_not_base_path(vd)
    vd.mkdir(parents=True, exist_ok=True)
    tr_rep = models.read_training_report(resolved)
    base_score = 91.1 if tr_rep else 85.0
    now = _now_iso()
    meta: dict[str, Any] = {
        "id": vid,
        "name": display_input,
        "base_name": slug,
        "version_str": ver_str,
        "gender": gen,
        "language": lang,
        "base_model": "omni_model_v1",
        "adapter_file": "",
        "internal_anchor_speaker": resolve_internal_anchor(lang, gen),
        "source_type": "trained_model",
        "model_path": str(resolved),
        "created": now,
        "updated": now,
        "version": 1,
        "samples": [],
        "ref_text": "",
        "quality": {
            "label": "good",
            "score": base_score,
            "duration": 0.0,
            "snr_db": 0.0,
            "clip_ratio": 0.0,
            "rms_db": 0.0,
        },
        "reference_duration": 0.0,
        "history": [
            {
                "version": 1,
                "version_str": ver_str,
                "score": base_score,
                "snr_db": 0.0,
                "duration": 0.0,
                "samples": tr_rep["train_samples"] if tr_rep else 0,
                "at": now,
            }
        ],
    }
    meta["metrics"] = _build_metrics(meta)
    _save_meta(vd, meta)
    return _public_meta(meta, vd)


def _audio_fingerprint(wav: np.ndarray, sr: int) -> np.ndarray | None:
    """Compute a lightweight 64-dim L2-normalized log-spectrum fingerprint (CPU only, zero VRAM)."""
    arr = np.asarray(wav, dtype=np.float32).reshape(-1)
    if arr.size < int(0.5 * sr):
        return None
    rms = float(np.sqrt(np.mean(arr * arr)))
    if rms < 1e-4:
        return None
    target_sr = 16000
    work = audio.resample(arr, sr, target_sr) if sr != target_sr else arr
    if work.size < 512:
        return None

    from scipy import signal as sp_signal

    freqs, _t, zxx = sp_signal.stft(work, fs=target_sr, nperseg=512, noverlap=256)
    power = (np.abs(zxx) ** 2).astype(np.float64) + 1e-12
    log_p = np.log10(power)

    n_bands = 32
    edges = np.geomspace(80.0, min(7500.0, target_sr * 0.48), num=n_bands + 1)
    band_means: list[float] = []
    band_stds: list[float] = []
    for i in range(n_bands):
        mask = (freqs >= edges[i]) & (freqs < edges[i + 1])
        if not np.any(mask):
            nearest = int(np.argmin(np.abs(freqs - 0.5 * (edges[i] + edges[i + 1]))))
            vals = log_p[nearest : nearest + 1, :]
        else:
            vals = log_p[mask, :]
        band_means.append(float(np.mean(vals)))
        band_stds.append(float(np.std(vals)))

    vec = np.asarray(band_means + band_stds, dtype=np.float32)
    # Center mean component so absolute loudness differences don't dominate similarity
    vec[:n_bands] -= float(np.mean(vec[:n_bands]))
    norm = float(np.linalg.norm(vec))
    if norm < 1e-6:
        return None
    return vec / norm


def match_voice_profile(
    wav: np.ndarray,
    sr: int,
    min_similarity: float = 0.65,
) -> dict[str, Any] | None:
    """Match an audio clip against existing voice profiles via lightweight acoustic similarity.

    Returns public profile metadata only (never exposes internal_* or anchor speaker).
    """
    q_fp = _audio_fingerprint(wav, sr)
    if q_fp is None:
        return None

    best_sim = -1.0
    best_voice: dict[str, Any] | None = None
    for v in list_voices():
        if not v.get("has_reference"):
            continue
        try:
            ref_path = get_reference_path(v["id"])
            ref_wav, ref_sr = sf.read(str(ref_path), dtype="float32")
            if ref_wav.ndim > 1:
                ref_wav = audio.to_mono(ref_wav)
            ref_fp = _audio_fingerprint(ref_wav, int(ref_sr))
            if ref_fp is None:
                continue
            sim = float(np.dot(q_fp, ref_fp))
            if sim > best_sim:
                best_sim = sim
                best_voice = v
        except Exception:
            continue

    if best_voice is None or best_sim < min_similarity:
        return None

    conf = "high" if best_sim >= 0.88 else ("medium" if best_sim >= 0.75 else "low")
    return {
        "id": best_voice["id"],
        "name": best_voice["name"],
        "similarity": round(best_sim, 3),
        "similarity_pct": int(round(max(0.0, min(1.0, best_sim)) * 100.0)),
        "confidence": conf,
        "language": best_voice.get("language", "tr"),
        "gender": best_voice.get("gender", "male"),
    }


def enhance_voice(
    voice_id: str,
    file_paths: list[Path],
    ref_text: str | None = None,
    transcript_confirmed: bool | None = None,
) -> dict[str, Any]:
    vd = _voice_dir(voice_id)
    config.assert_not_base_path(vd)
    if not file_paths:
        raise audio.AudioError("no_audio", "No audio files uploaded")
    flags = config.get_feature_flags()
    if flags.get("feature_asr_alignment", True) and transcript_confirmed is False:
        raise ValueError("transcript_confirmation_required")

    meta = _load_meta(vd)
    before = dict(meta.get("quality") or {})
    before_score = float(before.get("score") or 0.0)
    before_snr = float(before.get("snr_db") or 0.0)
    added_files: list[Path] = []
    before_count = len(meta.get("samples") or [])
    try:
        split_info = _add_samples(vd, meta, file_paths, ref_text=ref_text)
        for s in meta["samples"][before_count:]:
            added_files.append(vd / "samples" / s["file"])
        meta = rebuild_reference(vd, meta)
    except Exception:
        for af in added_files:
            if af.exists():
                try:
                    af.unlink()
                except OSError:
                    pass
        raise

    next_ver_str = _bump_version_str(meta.get("version_str"), int(meta.get("version") or 1))
    meta["version_str"] = next_ver_str
    if not meta.get("internal_anchor_speaker"):
        meta["internal_anchor_speaker"] = resolve_internal_anchor(
            str(meta.get("language") or "tr"),
            str(meta.get("gender") or "male"),
        )

    after = dict(meta.get("quality") or {})
    history = list(meta.get("history") or [])
    history.append(
        {
            "version": meta["version"],
            "version_str": next_ver_str,
            "score": round(float(after.get("score") or 0.0), 1),
            "snr_db": round(float(after.get("snr_db") or 0.0), 1),
            "duration": meta.get("reference_duration") or 0.0,
            "samples": len(meta.get("samples") or []),
            "at": meta["updated"],
        }
    )
    meta["history"] = history
    meta["metrics"] = _build_metrics(meta, before_score=before_score, before_snr=before_snr)
    _save_meta(vd, meta)

    out = _public_meta(meta, vd)
    out["before"] = before
    out["after"] = after
    out["split_info"] = split_info
    return out
