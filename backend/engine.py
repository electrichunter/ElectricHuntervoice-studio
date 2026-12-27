from __future__ import annotations

import gc
import json
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np

from backend import audio, config, hardware, pauses, postprocess, textnorm
from backend.config import get_model_path, load_settings

ENGINE_LOCK = threading.Lock()


def is_silent_audio(wav: np.ndarray) -> bool:
    if wav is None or wav.size == 0:
        return True
    arr = np.asarray(wav, dtype=np.float32).reshape(-1)
    peak = float(np.max(np.abs(arr)))
    rms = float(np.sqrt(np.mean(arr * arr)))
    return peak < 0.015 or rms < 0.004


class EngineError(Exception):
    def __init__(self, code: str = "engine_error", message: str = "") -> None:
        super().__init__(message or code)
        self.code = code
        self.message = message or code


class BaseEngine:
    kind: str = "base"
    sampling_rate: int = audio.TARGET_SR

    def __init__(self) -> None:
        self.state: str = "idle"
        self.error: str | None = None
        self.model_name: str = get_model_path()

    def ensure_loaded(self, model_override: str | None = None) -> None:
        raise NotImplementedError

    def unload(self) -> None:
        self.state = "idle"
        self.error = None

    def release_gpu_for_asr(self) -> None:
        """Free GPU VRAM before running an ASR model on <= 6 GB VRAM hardware."""
        self.unload()

    def prompt_filename(self) -> str:
        raise NotImplementedError

    def build_prompt(
        self,
        voice_dir: Path,
        ref_wav_path: Path,
        ref_text: str | None = None,
        model_override: str | None = None,
    ) -> str:
        raise NotImplementedError

    def synthesize(
        self,
        text: str,
        voice_dir: Path | None = None,
        language: str | None = None,
        speed: float = 1.0,
        temperature: float = 0.0,
        model_override: str | None = None,
        instruct: str | None = None,
        seed: int | None = None,
    ) -> np.ndarray:
        raise NotImplementedError

    def ensure_preset_prompt(
        self,
        preset: dict[str, Any],
        model_override: str | None = None,
    ) -> Path:
        from backend import presets as presets_mod
        import soundfile as sf

        key = str(preset.get("style_key") or "auto").strip().lower()
        mkey = str(preset.get("model_id") or "mid2").strip().lower().replace(":", "_")
        pdir = config.PRESETS_CACHE_DIR / mkey / key
        config.assert_not_base_path(pdir)
        pdir.mkdir(parents=True, exist_ok=True)
        ref_path = pdir / "reference.wav"
        has_prompt = (pdir / "adapter.safetensors").is_file() or (pdir / self.prompt_filename()).is_file()
        if has_prompt and ref_path.is_file():
            try:
                existing_wav, _ = sf.read(str(ref_path), dtype="float32")
                if not is_silent_audio(existing_wav):
                    return pdir
            except Exception:
                pass

        anchor_text = presets_mod.PRESET_ANCHOR_TEXT
        wav = self.synthesize(
            text=anchor_text,
            voice_dir=None,
            language="tr",
            speed=1.0,
            temperature=0.0,
            model_override=model_override,
            instruct=str(preset.get("instruct") or "") or None,
            seed=int(preset.get("seed") or 1001),
        )
        audio.save_wav(ref_path, wav, int(self.sampling_rate))
        self.build_prompt(
            pdir,
            ref_path,
            ref_text=anchor_text,
            model_override=model_override,
        )
        return pdir

    def transcribe_with_lang(
        self,
        wav: np.ndarray,
        sr: int,
        model_override: str | None = None,
    ) -> tuple[str, str | None]:
        raise NotImplementedError


class MockEngine(BaseEngine):
    kind = "mock"
    sampling_rate = audio.TARGET_SR

    def __init__(self) -> None:
        super().__init__()
        self.model_name = "mock"
        self._rng = np.random.default_rng(42)
        self._last_text: str = ""
        self._last_lang: str = "tr"

    def ensure_loaded(self, model_override: str | None = None) -> None:
        self.state = "ready"
        self.error = None

    def prompt_filename(self) -> str:
        return "prompt.json"

    def build_prompt(
        self,
        voice_dir: Path,
        ref_wav_path: Path,
        ref_text: str | None = None,
        model_override: str | None = None,
    ) -> str:
        config.assert_not_base_path(voice_dir)
        self.ensure_loaded(model_override=model_override)
        used_text = ref_text.strip() if ref_text and ref_text.strip() else "mock"
        pf = voice_dir / self.prompt_filename()
        pf.write_text(
            json.dumps(
                {
                    "engine": "mock",
                    "ref_wav": ref_wav_path.name,
                    "ref_text": used_text,
                    "model_override": model_override or "",
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        import torch
        from safetensors.torch import save_file

        save_file(
            {"adapter_state": torch.zeros(1, dtype=torch.float32)},
            str(voice_dir / "adapter.safetensors"),
            metadata={
                "ref_text": used_text,
                "format": "omnivoice_adapter_v1",
                "engine": "mock",
            },
        )
        return used_text

    def synthesize(
        self,
        text: str,
        voice_dir: Path | None = None,
        language: str | None = None,
        speed: float = 1.0,
        temperature: float = 0.0,
        model_override: str | None = None,
        instruct: str | None = None,
        seed: int | None = None,
    ) -> np.ndarray:
        self.ensure_loaded(model_override=model_override)
        self._last_text = text
        self._last_lang = (language or "tr").strip().lower()
        if voice_dir is not None:
            af = voice_dir / "adapter.safetensors"
            pf = voice_dir / self.prompt_filename()
            if not af.is_file() and not pf.is_file():
                ref = voice_dir / "reference.wav"
                if ref.is_file():
                    self.build_prompt(voice_dir, ref, None, model_override=model_override)

        spd = max(0.5, min(2.0, float(speed or 1.0)))
        dur = max(0.3, len(text) * 0.05 / spd)
        n = int(round(dur * self.sampling_rate))
        t = np.arange(n, dtype=np.float32) / float(self.sampling_rate)
        env = 0.55 + 0.45 * np.sin(2.0 * np.pi * 3.0 * t)
        sig = 0.2 * np.sin(2.0 * np.pi * 180.0 * t) * env
        noise = self._rng.uniform(-0.002, 0.002, size=n).astype(np.float32)
        wav = sig + 1e-3 + noise
        # Guarantee no exact zero samples in mock speech output
        wav[wav == 0.0] = 1e-4
        return wav.astype(np.float32)

    def transcribe_with_lang(
        self,
        wav: np.ndarray,
        sr: int,
        model_override: str | None = None,
    ) -> tuple[str, str | None]:
        return self._last_text, self._last_lang


class OmniVoiceEngine(BaseEngine):
    kind = "omnivoice"
    sampling_rate = audio.TARGET_SR

    def __init__(self) -> None:
        super().__init__()
        self._model: Any = None
        self._low_vram: bool = False
        self._device: str = "cpu"
        self._dtype: str = "float32"
        self._loaded_target: str | None = None
        self._adapter_cache: dict[tuple[str, float], Any] = {}

    def prompt_filename(self) -> str:
        return "prompt.pt"

    def ensure_loaded(self, model_override: str | None = None) -> None:
        try:
            import torch
            from backend import models

            settings = load_settings()
            override = (model_override or "").strip() or None
            if override:
                load_target = str(Path(override).resolve()) if Path(override).is_dir() else override
                configured_model = load_target
                if not Path(configured_model).is_dir():
                    cached_snap = models.resolve_cached_snapshot_path(configured_model)
                    if cached_snap:
                        load_target = cached_snap
            else:
                rt_info = models.runtime_info_for_settings(settings)
                if rt_info["runtime"] != "omnivoice" or not rt_info["runtime_available"]:
                    msg = (
                        f"Runtime '{rt_info['runtime']}' is not installed "
                        f"({rt_info['pip_hint']})."
                    )
                    self.state = "error"
                    self.error = msg
                    raise EngineError("runtime_not_installed", msg)
                configured_model = get_model_path(settings)
                load_target = configured_model
                if not Path(configured_model).is_dir():
                    cached_snap = models.resolve_cached_snapshot_path(configured_model)
                    if cached_snap:
                        load_target = cached_snap

            if self._model is not None and self.state == "ready" and self._loaded_target == load_target:
                return

            if self._model is not None:
                self.unload()

            self.state = "loading"
            self.error = None

            config.configure_hub_kernels_env()
            from omnivoice.models.omnivoice import OmniVoice

            hw = hardware.detect()
            active = hardware.resolve(settings, hw)
            self._device = active["device"]
            self._dtype = active["dtype"]
            self._low_vram = bool(active["low_vram"])
            self.model_name = configured_model

            torch_dtype = (
                torch.float16 if self._dtype == "float16" else torch.float32
            )
            asr_device = "cpu" if self._low_vram else None

            asr_cfg = str(settings.get("asr_model") or "openai/whisper-large-v3-turbo").strip()
            asr_target = asr_cfg
            if not Path(asr_cfg).is_dir():
                asr_snap = models.resolve_cached_snapshot_path(asr_cfg)
                if asr_snap:
                    asr_target = asr_snap

            load_kwargs: dict[str, Any] = {
                "device_map": self._device,
                "load_asr": False,
                "asr_model_name": asr_target,
            }
            if asr_device is not None:
                load_kwargs["asr_device"] = asr_device

            try:
                model = OmniVoice.from_pretrained(
                    load_target,
                    dtype=torch_dtype,
                    **load_kwargs,
                )
            except TypeError:
                model = OmniVoice.from_pretrained(
                    load_target,
                    torch_dtype=torch_dtype,
                    **load_kwargs,
                )

            self._model = model
            self._loaded_target = load_target
            self.sampling_rate = int(getattr(model, "sampling_rate", audio.TARGET_SR))
            self.state = "ready"
            self.error = None
        except EngineError:
            raise
        except ValueError as exc:
            self.state = "error"
            self.error = str(exc)
            raise EngineError(str(exc), str(exc)) from exc
        except Exception as exc:
            self.state = "error"
            self.error = f"{type(exc).__name__}: {exc}"
            raise EngineError("engine_error", self.error) from exc

    def unload(self) -> None:
        self._model = None
        self._loaded_target = None
        self._adapter_cache.clear()
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        self.state = "idle"
        self.error = None

    def release_gpu_for_asr(self) -> None:
        self.unload()

    def _empty_cache_if_low_vram(self) -> None:
        if not self._low_vram:
            return
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def build_prompt(
        self,
        voice_dir: Path,
        ref_wav_path: Path,
        ref_text: str | None = None,
        model_override: str | None = None,
    ) -> str:
        config.assert_not_base_path(voice_dir)
        self.ensure_loaded(model_override=model_override)
        try:
            import torch
            from safetensors.torch import save_file

            clean_ref = ref_text.strip() if ref_text and ref_text.strip() else None
            flags = config.get_feature_flags()
            if clean_ref is None and not flags.get("feature_asr_enabled", True):
                clean_ref = ""
            prompt = self._model.create_voice_clone_prompt(
                ref_audio=str(ref_wav_path),
                ref_text=clean_ref,
                preprocess_prompt=True,
            )
            pf = voice_dir / self.prompt_filename()
            prompt.save(str(pf))

            final_text = str(getattr(prompt, "ref_text", "") or "")
            tensors: dict[str, torch.Tensor] = {}
            tokens = getattr(prompt, "ref_audio_tokens", None)
            if isinstance(tokens, torch.Tensor):
                tensors["ref_audio_tokens"] = tokens.detach().cpu().contiguous()
            rms = getattr(prompt, "ref_rms", None)
            if isinstance(rms, torch.Tensor):
                tensors["ref_rms"] = rms.detach().cpu().to(torch.float32).contiguous()
            elif isinstance(rms, (int, float)):
                tensors["ref_rms"] = torch.tensor(float(rms), dtype=torch.float32)
            if not tensors:
                tensors["adapter_state"] = torch.zeros(1, dtype=torch.float32)

            save_file(
                tensors,
                str(voice_dir / "adapter.safetensors"),
                metadata={
                    "ref_text": final_text,
                    "format": "omnivoice_adapter_v1",
                },
            )
            self._empty_cache_if_low_vram()
            return final_text
        except Exception as exc:
            raise EngineError("engine_error", f"{type(exc).__name__}: {exc}") from exc

    def _load_prompt_from_dir(self, voice_dir: Path, VoiceClonePrompt: Any) -> Any:
        af = voice_dir / "adapter.safetensors"
        if af.is_file():
            try:
                mtime = af.stat().st_mtime
                cache_key = (str(af.resolve()), mtime)
                cached_prompt = self._adapter_cache.get(cache_key)
                if cached_prompt is not None:
                    return cached_prompt
                from safetensors import safe_open
                from safetensors.torch import load_file

                tensors = load_file(str(af), device="cpu")
                with safe_open(str(af), framework="pt", device="cpu") as sf_handle:
                    meta = sf_handle.metadata() or {}
                if "ref_audio_tokens" in tensors:
                    ref_rms_val = tensors.get("ref_rms")
                    if ref_rms_val is not None and ref_rms_val.numel() == 1:
                        rms_arg: Any = float(ref_rms_val.item())
                    else:
                        rms_arg = ref_rms_val
                    prompt_obj = VoiceClonePrompt(
                        ref_audio_tokens=tensors["ref_audio_tokens"],
                        ref_text=str(meta.get("ref_text") or ""),
                        ref_rms=rms_arg,
                    )
                    # Keep cache bounded so only lightweight adapters stay warm in RAM
                    if len(self._adapter_cache) > 16:
                        self._adapter_cache.clear()
                    self._adapter_cache[cache_key] = prompt_obj
                    return prompt_obj
            except Exception:
                pass
        pf = voice_dir / self.prompt_filename()
        if pf.is_file():
            try:
                mtime = pf.stat().st_mtime
                cache_key = (str(pf.resolve()), mtime)
                cached_prompt = self._adapter_cache.get(cache_key)
                if cached_prompt is not None:
                    return cached_prompt
                prompt_obj = VoiceClonePrompt.load(str(pf), map_location="cpu")
                if len(self._adapter_cache) > 16:
                    self._adapter_cache.clear()
                self._adapter_cache[cache_key] = prompt_obj
                return prompt_obj
            except Exception:
                return VoiceClonePrompt.load(str(pf), map_location="cpu")
        return None

    def synthesize(
        self,
        text: str,
        voice_dir: Path | None = None,
        language: str | None = None,
        speed: float = 1.0,
        temperature: float = 0.0,
        model_override: str | None = None,
        instruct: str | None = None,
        seed: int | None = None,
    ) -> np.ndarray:
        self.ensure_loaded(model_override=model_override)
        import torch
        from omnivoice.models.omnivoice import (
            OmniVoiceGenerationConfig,
            VoiceClonePrompt,
        )

        if seed is not None:
            torch.manual_seed(int(seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(seed))

        prompt = None
        if voice_dir is not None:
            prompt = self._load_prompt_from_dir(voice_dir, VoiceClonePrompt)
            if prompt is None:
                ref = voice_dir / "reference.wav"
                if ref.is_file():
                    self.build_prompt(voice_dir, ref, None, model_override=model_override)
                    prompt = self._load_prompt_from_dir(voice_dir, VoiceClonePrompt)
                elif not model_override and not (instruct and instruct.strip()):
                    raise EngineError("voice_not_found", "Reference audio missing")

        try:
            base_temp = float(temperature or 0.0)
            best_wav: np.ndarray | None = None
            best_rms = -1.0
            attempts = [
                (seed, base_temp),
                ((int(seed) + 17) if seed is not None else 2027, max(base_temp, 0.25)),
                ((int(seed) + 53) if seed is not None else 4099, max(base_temp, 0.45)),
            ]

            for att_seed, att_temp in attempts:
                if att_seed is not None:
                    torch.manual_seed(int(att_seed))
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(int(att_seed))

                gen_config = OmniVoiceGenerationConfig(
                    num_step=32,
                    guidance_scale=2.0,
                    class_temperature=float(att_temp),
                    audio_chunk_duration=10.0 if self._low_vram else 15.0,
                )
                kw: dict[str, Any] = {
                    "text": text,
                    "generation_config": gen_config,
                }
                if prompt is not None:
                    kw["voice_clone_prompt"] = prompt
                elif instruct and instruct.strip():
                    kw["instruct"] = instruct.strip()
                if language and language.strip():
                    kw["language"] = language.strip().lower()
                spd = float(speed if speed is not None else 1.0)
                if abs(spd - 1.0) > 1e-3:
                    kw["speed"] = max(0.5, min(2.0, spd))

                audios = self._model.generate(**kw)
                self._empty_cache_if_low_vram()
                wav = np.asarray(audios[0], dtype=np.float32).reshape(-1)
                rms = float(np.sqrt(np.mean(wav * wav))) if wav.size > 0 else 0.0
                if rms > best_rms:
                    best_rms = rms
                    best_wav = wav
                if not is_silent_audio(wav):
                    return wav

            return best_wav if best_wav is not None else np.zeros(int(self.sampling_rate * 0.5), dtype=np.float32)
        except EngineError:
            raise
        except Exception as exc:
            self._empty_cache_if_low_vram()
            raise EngineError("engine_error", f"{type(exc).__name__}: {exc}") from exc

    def transcribe_with_lang(
        self,
        wav: np.ndarray,
        sr: int,
        model_override: str | None = None,
    ) -> tuple[str, str | None]:
        self.ensure_loaded(model_override=model_override)
        try:
            if getattr(self._model, "_asr_pipe", None) is None:
                self._model.load_asr_model()
            pipe = self._model._asr_pipe
            arr = np.asarray(wav, dtype=np.float32).reshape(-1)
            if sr != 16000:
                arr = audio.resample(arr, sr, 16000)

            import re
            import torch

            feats = pipe.feature_extractor(
                arr, sampling_rate=16000, return_tensors="pt"
            ).input_features
            feats = feats.to(device=pipe.model.device, dtype=pipe.model.dtype)
            with torch.inference_mode():
                gen_ids = pipe.model.generate(feats, max_new_tokens=128)
            raw_text = pipe.tokenizer.decode(gen_ids[0], skip_special_tokens=False)
            m_lang = re.search(r"<\|([a-z]{2,3})\|>", raw_text)
            detected_lang = m_lang.group(1) if m_lang else None
            clean_text = pipe.tokenizer.decode(gen_ids[0], skip_special_tokens=True).strip()
            self._empty_cache_if_low_vram()
            return clean_text, detected_lang
        except Exception:
            try:
                txt = self._model.transcribe((wav, sr))
                self._empty_cache_if_low_vram()
                return str(txt).strip(), None
            except Exception as exc:
                self._empty_cache_if_low_vram()
                raise EngineError("engine_error", f"{type(exc).__name__}: {exc}") from exc


_engine: BaseEngine | None = None
_engine_meta_lock = threading.Lock()


def _create_engine() -> BaseEngine:
    kind = os.environ.get("STUDIO_ENGINE", "").strip().lower()
    if kind == "mock":
        return MockEngine()
    return OmniVoiceEngine()


def get_engine() -> BaseEngine:
    global _engine
    with _engine_meta_lock:
        if _engine is None:
            _engine = _create_engine()
        return _engine


def reset_engine() -> BaseEngine:
    global _engine
    with ENGINE_LOCK:
        with _engine_meta_lock:
            if _engine is not None:
                _engine.unload()
            _engine = _create_engine()
            return _engine


def render(
    text: str,
    voice_dir: Path | None = None,
    language: str | None = None,
    speed: float = 1.0,
    temperature: float = 0.0,
    model_override: str | None = None,
    instruct: str | None = None,
    preset: dict[str, Any] | None = None,
    return_report: bool = False,
) -> Any:
    segments = pauses.parse(text)
    if not segments:
        raise EngineError("text_required", "Text is empty")

    settings = load_settings()
    flags = config.get_feature_flags(settings)
    hw = hardware.detect()
    try:
        active_hw = hardware.resolve(settings, hw)
    except ValueError:
        active_hw = {"low_vram": True}
    low_vram = bool(active_hw.get("low_vram", True))

    multi = len(segments) > 1
    chunks: list[np.ndarray] = []
    info: list[dict[str, Any]] = []
    pipeline_report: dict[str, Any] = {
        "text_norm": {
            "status": "active" if flags.get("feature_text_norm", True) else "disabled",
            "split_sentences": 0,
        },
        "post_dsp": {"status": "disabled"},
        "post_neural_enhance": {"status": "disabled"},
        "warm_base_kept": True,
    }

    with ENGINE_LOCK:
        eng = get_engine()
        sr = int(eng.sampling_rate)
        effective_voice_dir = voice_dir
        effective_instruct = instruct
        effective_seed: int | None = None
        if preset is not None and effective_voice_dir is None:
            effective_voice_dir = eng.ensure_preset_prompt(
                preset, model_override=model_override
            )
            effective_instruct = None
            if float(temperature or 0.0) <= 1e-6:
                effective_seed = int(preset.get("seed") or 1001)

        for seg in segments:
            if seg["type"] == "pause":
                sec = float(seg["seconds"])
                n_zero = int(round(sec * sr))
                if n_zero > 0:
                    chunks.append(np.zeros(n_zero, dtype=np.float32))
                info.append({"type": "pause", "seconds": round(sec, 3)})
            else:
                if flags.get("feature_text_norm", True):
                    s_text = textnorm.normalize(seg["text"], language=language)
                    sub_texts = textnorm.split_sentences(s_text, max_chars=220) if s_text else []
                else:
                    raw = (seg["text"] or "").strip()
                    s_text = raw
                    sub_texts = [raw] if raw else []
                if not sub_texts:
                    continue

                pipeline_report["text_norm"]["split_sentences"] += len(sub_texts)
                sub_wavs: list[np.ndarray] = []
                for sub_i, sub_txt in enumerate(sub_texts):
                    sw = eng.synthesize(
                        text=sub_txt,
                        voice_dir=effective_voice_dir,
                        language=language,
                        speed=speed,
                        temperature=temperature,
                        model_override=model_override,
                        instruct=effective_instruct,
                        seed=effective_seed,
                    )
                    sr = int(eng.sampling_rate)
                    sub_wavs.append(np.asarray(sw, dtype=np.float32).reshape(-1))
                    if sub_i < len(sub_texts) - 1:
                        sub_wavs.append(np.zeros(int(round(0.12 * sr)), dtype=np.float32))

                wav = np.concatenate(sub_wavs) if len(sub_wavs) > 1 else sub_wavs[0]

                # Layer 4 runs strictly per speech segment BEFORE concatenating exact pause zeros
                wav, post_rep = postprocess.process_speech_chunk(
                    wav, sr=sr, flags=flags, hw=hw, low_vram=low_vram
                )
                pipeline_report["post_dsp"] = post_rep["post_dsp"]
                pipeline_report["post_neural_enhance"] = post_rep["post_neural_enhance"]

                if multi:
                    trimmed = audio.trim_silence(wav, sr=sr, thresh_db=-45.0, keep_ms=20.0)
                    wav = trimmed if len(trimmed) > 0 else wav
                    # Apply tiny 2 ms fade-in/out to prevent clicks at pause boundaries
                    fade_n = min(int(round(0.002 * sr)), len(wav) // 4)
                    if fade_n > 1:
                        ramp = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
                        wav = wav.copy()
                        wav[:fade_n] *= ramp
                        wav[-fade_n:] *= ramp[::-1]
                    # Strip leading/trailing samples that quantize to exact 0 in PCM_16
                    # so adjacent pause silence matches the requested sample count.
                    nz = np.where(np.abs(wav) >= (1.0 / 32768.0))[0]
                    if nz.size > 0:
                        wav = wav[int(nz[0]) : int(nz[-1]) + 1]
                chunks.append(wav.astype(np.float32))
                info.append(
                    {
                        "type": "speech",
                        "chars": len(s_text),
                        "seconds": round(len(wav) / float(sr), 3),
                    }
                )

    if not chunks:
        raise EngineError("text_required", "No audio generated")

    out = np.concatenate(chunks) if len(chunks) > 1 else chunks[0]
    peak = float(np.max(np.abs(out))) if len(out) > 0 else 0.0
    if peak > 0.99:
        out = out * (0.99 / peak)

    if return_report:
        return out.astype(np.float32), sr, info, pipeline_report
    return out.astype(np.float32), sr, info
