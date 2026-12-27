from __future__ import annotations

import gc
import importlib.util
import os
from pathlib import Path
from typing import Any

import numpy as np

from backend import audio, config, engine, hardware, models, voices


class AsrError(Exception):
    def __init__(self, code: str = "asr_error", message: str = "") -> None:
        super().__init__(message or code)
        self.code = code
        self.message = message or code


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def _cleanup_cuda() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _resolve_asr_target(
    model_id: str | None,
    settings: dict[str, Any],
) -> tuple[dict[str, Any] | None, str, str]:
    """Return (catalog_entry, model_id, repo_id)."""
    req_id = (model_id or "").strip()
    if req_id:
        entry = models.get_asr_entry(req_id) or models.get_asr_by_repo(req_id)
        if entry is not None:
            return entry, entry["id"], entry["repo_id"]
        return None, req_id, req_id

    cfg_id = str(settings.get("asr_model_id") or "").strip()
    cfg_repo = str(settings.get("asr_model") or "openai/whisper-large-v3-turbo").strip()
    if cfg_id:
        entry = models.get_asr_entry(cfg_id)
        if entry is not None:
            return entry, entry["id"], entry["repo_id"]
    entry = models.get_asr_by_repo(cfg_repo)
    if entry is not None:
        return entry, entry["id"], entry["repo_id"]
    return None, "", cfg_repo


def _evaluate_segments(
    wav: np.ndarray,
    sr: int,
    raw_segments: list[dict[str, Any]],
    alignment_enabled: bool,
) -> list[dict[str, Any]]:
    total_dur = float(len(wav)) / float(sr) if sr > 0 else 0.0
    evaluated: list[dict[str, Any]] = []

    for idx, seg in enumerate(raw_segments):
        txt = str(seg.get("text") or "").strip()
        start = max(0.0, float(seg.get("start") or 0.0))
        end_raw = seg.get("end")
        end = float(end_raw) if end_raw is not None else total_dur
        if end < start:
            end = start
        dur = max(0.01, end - start)
        conf = float(seg.get("confidence") if seg.get("confidence") is not None else 0.85)

        s_i = max(0, min(len(wav), int(round(start * sr))))
        e_i = max(s_i + 1, min(len(wav), int(round(end * sr))))
        seg_snr = round(audio.estimate_snr(wav[s_i:e_i], sr=sr), 1) if (e_i - s_i) >= int(0.05 * sr) else 0.0
        cps = round(len(txt) / dur, 1) if dur > 0 else 0.0

        flags: list[str] = []
        if alignment_enabled:
            if not txt:
                flags.append("empty_text")
            if conf < 0.65:
                flags.append("low_confidence")
            if seg_snr < 12.0:
                flags.append("low_snr")
            if txt and (cps < 2.0 or cps > 30.0):
                flags.append("pace_mismatch")

        evaluated.append(
            {
                "index": idx + 1,
                "start": round(start, 2),
                "end": round(end, 2),
                "duration": round(dur, 2),
                "text": txt,
                "confidence": round(conf, 2),
                "snr_db": seg_snr,
                "chars_per_sec": cps,
                "flagged": bool(flags),
                "flag_reasons": flags,
            }
        )
    return evaluated


def _run_faster_whisper(
    wav_path: str,
    repo_id: str,
    language: str | None,
    device: str,
) -> tuple[str, str | None, list[dict[str, Any]], str]:
    from faster_whisper import WhisperModel

    snap = models.resolve_cached_snapshot_path(repo_id) or repo_id
    model = None
    try:
        try:
            model = WhisperModel(snap, device=device, compute_type="int8")
        except Exception:
            if device == "cuda":
                _cleanup_cuda()
                device = "cpu"
                model = WhisperModel(snap, device="cpu", compute_type="int8")
            else:
                raise
        lang_arg = language if language in ("tr", "en", "de") else None
        segs_iter, info = model.transcribe(wav_path, language=lang_arg, vad_filter=False)
        raw_segs: list[dict[str, Any]] = []
        texts: list[str] = []
        for s in segs_iter:
            txt = (getattr(s, "text", "") or "").strip()
            avg_lp = getattr(s, "avg_logprob", -0.3)
            conf = max(0.0, min(1.0, float(np.exp(min(0.0, float(avg_lp))))))
            raw_segs.append(
                {
                    "start": float(getattr(s, "start", 0.0)),
                    "end": float(getattr(s, "end", 0.0)),
                    "text": txt,
                    "confidence": conf,
                }
            )
            if txt:
                texts.append(txt)
        return " ".join(texts).strip(), getattr(info, "language", lang_arg), raw_segs, f"faster_whisper_int8_{device}"
    finally:
        model = None
        _cleanup_cuda()


def _run_nemo_parakeet(
    wav_path: str,
    repo_id: str,
    language: str | None,
    device: str,
) -> tuple[str, str | None, list[dict[str, Any]], str]:
    import nemo.collections.asr as nemo_asr

    asr_model = None
    try:
        asr_model = nemo_asr.models.ASRModel.from_pretrained(model_name=repo_id)
        if device == "cpu":
            asr_model = asr_model.cpu()
        outs = asr_model.transcribe([wav_path], timestamps=True)
        item = outs[0] if outs else None
        text = str(getattr(item, "text", item) or "").strip()
        raw_segs: list[dict[str, Any]] = []
        ts_obj = getattr(item, "timestamp", None)
        if isinstance(ts_obj, dict) and ts_obj.get("segment"):
            for seg in ts_obj["segment"]:
                raw_segs.append(
                    {
                        "start": float(seg.get("start", 0.0)),
                        "end": float(seg.get("end", 0.0)),
                        "text": str(seg.get("segment", "")).strip(),
                        "confidence": 0.90,
                    }
                )
        else:
            raw_segs.append({"start": 0.0, "end": None, "text": text, "confidence": 0.88})
        return text, language, raw_segs, f"nemo_parakeet_{device}"
    finally:
        asr_model = None
        _cleanup_cuda()


def _pick_transformers_whisper_repo(preferred_repo: str) -> str:
    # Prefer locally cached Whisper transformers snapshot so we never block on downloads
    if "whisper" in preferred_repo.lower() and "faster" not in preferred_repo.lower():
        snap = models.resolve_cached_snapshot_path(preferred_repo)
        if snap:
            return snap
    for fallback_repo in ("openai/whisper-large-v3-turbo", "openai/whisper-small", "openai/whisper-base"):
        snap = models.resolve_cached_snapshot_path(fallback_repo)
        if snap:
            return snap
    return "openai/whisper-large-v3-turbo"


def _run_transformers_whisper(
    wav: np.ndarray,
    sr: int,
    preferred_repo: str,
    language: str | None,
    device: str,
) -> tuple[str, str | None, list[dict[str, Any]], str]:
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

    target = _pick_transformers_whisper_repo(preferred_repo)
    arr = audio.resample(wav, sr, 16000) if sr != 16000 else np.asarray(wav, dtype=np.float32)

    def _exec(dev: str) -> tuple[str, str | None, list[dict[str, Any]], str]:
        model = None
        proc = None
        pipe = None
        try:
            use_fp16 = dev == "cuda"
            dtype = torch.float16 if use_fp16 else torch.float32
            try:
                model = AutoModelForSpeechSeq2Seq.from_pretrained(target, dtype=dtype)
            except TypeError:
                model = AutoModelForSpeechSeq2Seq.from_pretrained(target, torch_dtype=dtype)
            model.to(dev)
            proc = AutoProcessor.from_pretrained(target)
            pipe = pipeline(
                "automatic-speech-recognition",
                model=model,
                tokenizer=proc.tokenizer,
                feature_extractor=proc.feature_extractor,
                device=0 if dev == "cuda" else -1,
                chunk_length_s=20,
                ignore_warning=True,
            )
            pipe_kwargs: dict[str, Any] = {"return_timestamps": True}
            if language in ("tr", "en", "de"):
                pipe_kwargs["generate_kwargs"] = {
                    "language": language,
                    "task": "transcribe",
                }
            res = pipe({"array": arr, "sampling_rate": 16000}, **pipe_kwargs)
            full_text = str(res.get("text") or "").strip()
            chunks = res.get("chunks") or []
            raw_segs: list[dict[str, Any]] = []
            dur = float(len(arr)) / 16000.0
            if chunks:
                for ch in chunks:
                    ts = ch.get("timestamp") or (0.0, dur)
                    st = float(ts[0] or 0.0)
                    en = float(ts[1] if ts[1] is not None else dur)
                    raw_segs.append(
                        {
                            "start": st,
                            "end": en,
                            "text": str(ch.get("text") or "").strip(),
                            "confidence": 0.86,
                        }
                    )
            else:
                raw_segs.append({"start": 0.0, "end": dur, "text": full_text, "confidence": 0.86})
            return full_text, language, raw_segs, f"transformers_whisper_fallback_{dev}"
        finally:
            pipe = None
            model = None
            proc = None
            _cleanup_cuda()

    try:
        return _exec(device)
    except Exception as exc:
        if device == "cuda" and ("out of memory" in str(exc).lower() or "cuda" in type(exc).__name__.lower()):
            _cleanup_cuda()
            return _exec("cpu")
        raise


def transcribe_file(
    path: str | Path,
    language: str | None = None,
    model_id: str | None = None,
    settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Transcribe audio with strict <= 6 GB VRAM mutual exclusion and alignment flagging.

    Never writes to any voice profile; returns a draft transcript for human confirmation.
    """
    s = settings if settings is not None else config.load_settings()
    flags = config.get_feature_flags(s)

    if not flags.get("feature_asr_enabled", True):
        raise AsrError("feature_disabled", "ASR module is disabled in settings")

    entry, resolved_id, repo_id = _resolve_asr_target(model_id, s)
    raw_lang = (language or "").strip().lower()
    if not raw_lang or raw_lang == "auto":
        lang: str | None = None
    elif raw_lang in ("tr", "en", "de"):
        lang = raw_lang
    else:
        lang = "tr"

    # Load preprocessed mono wav for duration/SNR alignment checks
    try:
        wav, q = audio.preprocess(path, flags=flags)
        sr = audio.TARGET_SR
    except audio.AudioError as exc:
        raise AsrError(exc.code, exc.message) from exc

    dur = round(len(wav) / float(sr), 2)
    try:
        matched_profile = voices.match_voice_profile(wav, sr)
    except Exception:
        matched_profile = None

    is_mock = os.environ.get("STUDIO_ENGINE", "").strip().lower() == "mock"
    if is_mock:
        sample_text = "Merhaba, bu bir örnek deşifre metnidir."
        raw_segs = [
            {
                "start": 0.0,
                "end": dur,
                "text": sample_text,
                "confidence": 0.92 if q.get("snr_db", 0.0) >= 12.0 else 0.55,
            }
        ]
        segments = _evaluate_segments(wav, sr, raw_segs, flags.get("feature_asr_alignment", True))
        return {
            "text": sample_text,
            "detected_language": lang or "tr",
            "duration": dur,
            "model_id": resolved_id or "mock",
            "model_name": entry["name"] if entry else repo_id,
            "backend": "mock_asr",
            "device": "cpu",
            "vram_released": True,
            "segments": segments,
            "flagged_count": sum(1 for sg in segments if sg["flagged"]),
            "requires_confirmation": bool(flags.get("feature_asr_alignment", True)),
            "saved_to_profile": False,
            "matched_profile": matched_profile,
            "quality": q,
            "pipeline": q.get("pipeline") or {},
        }

    hw = hardware.detect()
    try:
        active = hardware.resolve(s, hw)
    except ValueError:
        active = {"device": "cpu", "dtype": "float32", "low_vram": True}

    vram_released = False
    use_cuda = bool(active.get("device") == "cuda") and bool(hw.get("cuda"))
    asr_device = "cuda" if use_cuda else "cpu"

    # Write clean temp wav for file-based backends (faster-whisper / NeMo)
    import tempfile

    with engine.ENGINE_LOCK:
        # Strict VRAM rule: never keep TTS and ASR together on <= 6 GB VRAM GPUs
        if active.get("low_vram"):
            engine.get_engine().release_gpu_for_asr()
            vram_released = True
            hw = hardware.detect()

        if asr_device == "cuda" and float(hw.get("vram_free_gb") or 0.0) < 1.8:
            asr_device = "cpu"

        runtime = entry["runtime"] if entry else "transformers"
        with tempfile.TemporaryDirectory(prefix="ss_asr_") as td:
            wav_tmp = str(Path(td) / "asr_input.wav")
            audio.save_wav(wav_tmp, wav, sr)
            try:
                if runtime == "faster_whisper" and _module_available("faster_whisper"):
                    text, det_lang, raw_segs, backend = _run_faster_whisper(
                        wav_tmp, repo_id, lang, asr_device
                    )
                elif runtime == "nemo" and _module_available("nemo"):
                    text, det_lang, raw_segs, backend = _run_nemo_parakeet(
                        wav_tmp, repo_id, lang, asr_device
                    )
                else:
                    text, det_lang, raw_segs, backend = _run_transformers_whisper(
                        wav, sr, repo_id, lang, asr_device
                    )
            except Exception as exc:
                _cleanup_cuda()
                raise AsrError("asr_error", f"{type(exc).__name__}: {exc}") from exc
            finally:
                _cleanup_cuda()

    segments = _evaluate_segments(wav, sr, raw_segs, flags.get("feature_asr_alignment", True))
    return {
        "text": text,
        "detected_language": det_lang or lang or "tr",
        "duration": dur,
        "model_id": resolved_id,
        "model_name": entry["name"] if entry else repo_id,
        "backend": backend,
        "device": "cpu" if backend.endswith("_cpu") else asr_device,
        "vram_released": vram_released,
        "segments": segments,
        "flagged_count": sum(1 for sg in segments if sg["flagged"]),
        "requires_confirmation": bool(flags.get("feature_asr_alignment", True)),
        "saved_to_profile": False,
        "matched_profile": matched_profile,
        "quality": q,
        "pipeline": q.get("pipeline") or {},
    }
