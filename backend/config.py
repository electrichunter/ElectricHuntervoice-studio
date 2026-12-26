from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("STUDIO_DATA_DIR") or ROOT).resolve()

VOICES_DIR = DATA_DIR / "voices"
OUTPUTS_DIR = DATA_DIR / "outputs"
TEMP_DIR = DATA_DIR / "temp"
PRESETS_CACHE_DIR = DATA_DIR / "presets_cache"
MODELS_DIR = ROOT / "models"
BASE_MODELS_ROOT = DATA_DIR / "models" / "base"
BASE_MODEL_DIR = BASE_MODELS_ROOT / "omni_model_v1"
PROFILES_DIR = DATA_DIR / "models" / "profiles"
SETTINGS_PATH = DATA_DIR / "settings.json"
FRONTEND_DIR = ROOT / "frontend"

for _d in (VOICES_DIR, OUTPUTS_DIR, TEMP_DIR, PRESETS_CACHE_DIR, BASE_MODEL_DIR, PROFILES_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def assert_not_base_path(target: Path) -> None:
    resolved = target.resolve()
    for base_root in (BASE_MODELS_ROOT.resolve(), (ROOT / "models" / "base").resolve()):
        try:
            resolved.relative_to(base_root)
            raise PermissionError("base_model_readonly")
        except ValueError:
            continue

VALID_DEVICES = ("auto", "cuda", "mps", "cpu")
VALID_VRAM_MODES = ("auto", "normal", "low")
VALID_FORMATS = ("wav", "mp3")
VALID_LANGS = ("tr", "en", "de")

DEFAULT_SETTINGS: dict[str, Any] = {
    "device": "auto",
    "vram_mode": "auto",
    "output_format": "wav",
    "ui_lang": "tr",
    "model": "k2-fsa/OmniVoice",
    "model_id": "",
    "asr_model": "openai/whisper-large-v3-turbo",
    "setup_complete": False,
    "custom_models": [],
    "hf_token": "",
    "hf_hub_cache": "",
    "disable_symlinks_warning": False,
}


def validate_settings(data: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if "device" in data:
        v = str(data["device"]).strip().lower()
        if v not in VALID_DEVICES:
            raise ValueError(f"invalid_setting:device:{v}")
        out["device"] = v
    if "vram_mode" in data:
        v = str(data["vram_mode"]).strip().lower()
        if v not in VALID_VRAM_MODES:
            raise ValueError(f"invalid_setting:vram_mode:{v}")
        out["vram_mode"] = v
    if "output_format" in data:
        v = str(data["output_format"]).strip().lower()
        if v not in VALID_FORMATS:
            raise ValueError(f"invalid_setting:output_format:{v}")
        out["output_format"] = v
    if "ui_lang" in data:
        v = str(data["ui_lang"]).strip().lower()
        if v not in VALID_LANGS:
            raise ValueError(f"invalid_setting:ui_lang:{v}")
        out["ui_lang"] = v
    if "model" in data:
        v = str(data["model"]).strip()
        if not v:
            raise ValueError("invalid_setting:model")
        out["model"] = v
    if "model_id" in data:
        out["model_id"] = str(data["model_id"] if data["model_id"] is not None else "").strip()
    if "asr_model" in data:
        v = str(data["asr_model"] if data["asr_model"] is not None else "").strip()
        if v:
            out["asr_model"] = v
    if "setup_complete" in data:
        raw = data["setup_complete"]
        if isinstance(raw, bool):
            out["setup_complete"] = raw
        elif isinstance(raw, (int, float)):
            out["setup_complete"] = bool(raw)
        elif isinstance(raw, str):
            out["setup_complete"] = raw.strip().lower() in ("1", "true", "yes", "on")
        else:
            raise ValueError("invalid_setting:setup_complete")
    if "custom_models" in data:
        raw_list = data["custom_models"]
        if not isinstance(raw_list, list):
            raise ValueError("invalid_setting:custom_models")
        cleaned_list: list[dict[str, str]] = []
        seen_paths: set[str] = set()
        for item in raw_list:
            if not isinstance(item, dict):
                continue
            p_str = str(item.get("path") or "").strip()
            if not p_str:
                continue
            norm = os.path.normcase(p_str)
            if norm in seen_paths:
                continue
            seen_paths.add(norm)
            name = str(item.get("name") or Path(p_str).name or "model").strip()
            cleaned_list.append({"name": name, "path": p_str})
        out["custom_models"] = cleaned_list
    if "hf_token" in data:
        out["hf_token"] = str(data["hf_token"] if data["hf_token"] is not None else "").strip()
    if "hf_hub_cache" in data:
        out["hf_hub_cache"] = str(data["hf_hub_cache"] if data["hf_hub_cache"] is not None else "").strip().strip('"').strip("'")
    if "disable_symlinks_warning" in data:
        raw = data["disable_symlinks_warning"]
        if isinstance(raw, bool):
            out["disable_symlinks_warning"] = raw
        elif isinstance(raw, (int, float)):
            out["disable_symlinks_warning"] = bool(raw)
        elif isinstance(raw, str):
            out["disable_symlinks_warning"] = raw.strip().lower() in ("1", "true", "yes", "on")
        else:
            raise ValueError("invalid_setting:disable_symlinks_warning")
    return out


def mask_token(token: str) -> str:
    t = (token or "").strip()
    if not t:
        return ""
    if len(t) <= 8:
        return "••••"
    return f"{t[:4]}••••{t[-4:]}"


def public_settings(settings: dict[str, Any]) -> dict[str, Any]:
    out = dict(settings)
    raw_tok = str(out.pop("hf_token", "") or "").strip()
    env_tok = os.environ.get("HF_TOKEN", "").strip()
    effective_tok = raw_tok or env_tok
    out["hf_token_set"] = bool(effective_tok)
    out["hf_token_masked"] = mask_token(effective_tok)
    return out


def configure_hub_kernels_env() -> None:
    if os.environ.get("USE_HUB_KERNELS") is not None:
        return
    if importlib.util.find_spec("triton") is None:
        os.environ["USE_HUB_KERNELS"] = "0"


def apply_env_settings(settings: dict[str, Any] | None = None) -> None:
    s = settings if settings is not None else load_settings()
    configure_hub_kernels_env()
    tok = str(s.get("hf_token") or "").strip()
    if tok:
        os.environ["HF_TOKEN"] = tok
    cache_dir = str(s.get("hf_hub_cache") or "").strip()
    if cache_dir:
        try:
            Path(cache_dir).expanduser().mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        os.environ["HF_HUB_CACHE"] = str(Path(cache_dir).expanduser())
    if s.get("disable_symlinks_warning"):
        os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"


def load_settings() -> dict[str, Any]:
    merged = dict(DEFAULT_SETTINGS)
    if SETTINGS_PATH.is_file():
        try:
            raw = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                known = {k: raw[k] for k in DEFAULT_SETTINGS if k in raw}
                try:
                    merged.update(validate_settings(known))
                except ValueError:
                    for k, v in known.items():
                        try:
                            merged.update(validate_settings({k: v}))
                        except ValueError:
                            pass
        except (OSError, json.JSONDecodeError):
            pass
    return merged


def save_settings(updates: dict[str, Any]) -> dict[str, Any]:
    current = load_settings()
    known = {k: updates[k] for k in DEFAULT_SETTINGS if k in updates}
    cleaned = validate_settings(known)
    current.update(cleaned)
    SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS_PATH.write_text(
        json.dumps(current, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return current


def get_model_path(settings: dict[str, Any] | None = None) -> str:
    env_model = os.environ.get("STUDIO_MODEL", "").strip()
    if env_model:
        return env_model
    s = settings if settings is not None else load_settings()
    return str(s.get("model") or DEFAULT_SETTINGS["model"])


def get_model_id(settings: dict[str, Any] | None = None) -> str:
    s = settings if settings is not None else load_settings()
    return str(s.get("model_id") or "")
