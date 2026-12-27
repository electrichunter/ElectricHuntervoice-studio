from __future__ import annotations

import importlib.util
import os
import platform
import queue
import shutil
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

from backend import config, storage

MODEL_CATALOG: list[dict[str, Any]] = [
    {
        "id": "lite",
        "tier": "weak",
        "name": "OpenVoice V2 Lite",
        "repo_id": "myshell-ai/OpenVoiceV2",
        "runtime": "openvoice",
        "runtime_module": "openvoice",
        "runtime_pkg": "OpenVoice",
        "pip_hint": "pip install git+https://github.com/myshell-ai/OpenVoice.git",
        "verify_cmd": 'python -c "import openvoice"',
        "size_gb": 0.13,
        "vram_clone": "~1–2 GB",
        "vram_gen": "~1–2 GB",
        "min_vram_gb": 2.0,
        "min_record_sec": 3,
        "rec_record_sec": "6–10",
        "min_cached_bytes": 50_000_000,
        "scores": {"overall": 74, "numbers": 72, "pronunciation": 78, "prosody": 71},
        "specs": {
            "params": "82M",
            "sample_rate": "24 kHz",
            "rtf": "~0.15x",
            "architecture": "ToneColorConverter + VITS",
        },
    },
    {
        "id": "mid1",
        "tier": "mid1",
        "name": "XTTS-v2 Multilingual",
        "repo_id": "tts-hub/XTTS-v2",
        "runtime": "xtts",
        "runtime_module": "TTS",
        "runtime_pkg": "TTS",
        "pip_hint": "pip install TTS",
        "verify_cmd": 'python -c "import TTS"',
        "size_gb": 2.09,
        "vram_clone": "~2–4 GB",
        "vram_gen": "~3–4 GB",
        "min_vram_gb": 4.0,
        "min_record_sec": 6,
        "rec_record_sec": "10–15",
        "min_cached_bytes": 500_000_000,
        "scores": {"overall": 84, "numbers": 82, "pronunciation": 86, "prosody": 84},
        "specs": {
            "params": "467M",
            "sample_rate": "24 kHz",
            "rtf": "~0.45x",
            "architecture": "GPT-2 + HiFi-GAN",
        },
    },
    {
        "id": "mid2",
        "tier": "mid2",
        "name": "OmniVoice",
        "repo_id": "k2-fsa/OmniVoice",
        "runtime": "omnivoice",
        "runtime_module": "omnivoice",
        "runtime_pkg": "omnivoice",
        "pip_hint": "pip install omnivoice",
        "verify_cmd": 'python -c "import omnivoice"',
        "size_gb": 3.27,
        "vram_clone": "~3–4 GB",
        "vram_gen": "~3–5 GB",
        "min_vram_gb": 4.0,
        "min_record_sec": 3,
        "rec_record_sec": "6–12",
        "min_cached_bytes": 1_000_000_000,
        "scores": {"overall": 91, "numbers": 73, "pronunciation": 98, "prosody": 93},
        "specs": {
            "params": "617M",
            "sample_rate": "24 kHz",
            "rtf": "~0.40x",
            "architecture": "Qwen3-0.6B + Higgs Audio V2",
        },
    },
    {
        "id": "pro",
        "tier": "advanced",
        "name": "Chatterbox Studio",
        "repo_id": "ResembleAI/chatterbox",
        "runtime": "chatterbox",
        "runtime_module": "chatterbox",
        "runtime_pkg": "chatterbox-tts",
        "pip_hint": "pip install chatterbox-tts",
        "verify_cmd": 'python -c "import chatterbox"',
        "size_gb": 13.87,
        "vram_clone": "~6–8 GB",
        "vram_gen": "~8–12 GB",
        "min_vram_gb": 8.0,
        "min_record_sec": 6,
        "rec_record_sec": "10–20",
        "min_cached_bytes": 1_000_000_000,
        "scores": {"overall": 94, "numbers": 91, "pronunciation": 95, "prosody": 96},
        "specs": {
            "params": "500M",
            "sample_rate": "24 kHz",
            "rtf": "~0.65x",
            "architecture": "Llama-0.5B + Flow Matching",
        },
    },
]

ASR_CATALOG: list[dict[str, Any]] = [
    {
        "id": "crisper_whisper_2",
        "category": "asr",
        "name": "CrisperWhisper 2",
        "repo_id": "nyrahealth/faster_CrisperWhisper",
        "runtime": "faster_whisper",
        "runtime_module": "faster_whisper",
        "runtime_pkg": "faster-whisper",
        "pip_hint": "pip install faster-whisper",
        "verify_cmd": 'python -c "import faster_whisper"',
        "size_gb": 2.88,
        "min_vram_gb": 2.5,
        "vram_req": "~2–3.5 GB",
        "min_cached_bytes": 50_000_000,
        "speed_tier": "fast",
        "accuracy_tier": "very_high",
        "memory_label_key": "low_mem_fast",
        "usage_key": "asr_usage_crisper",
        "languages": "99 dil (TR/EN/DE)",
        "supports_timestamps": True,
        "supports_verbatim": True,
    },
    {
        "id": "faster_whisper_small",
        "category": "asr",
        "name": "Faster-Whisper Small",
        "repo_id": "Systran/faster-whisper-small",
        "runtime": "faster_whisper",
        "runtime_module": "faster_whisper",
        "runtime_pkg": "faster-whisper",
        "pip_hint": "pip install faster-whisper",
        "verify_cmd": 'python -c "import faster_whisper"',
        "size_gb": 0.45,
        "min_vram_gb": 1.5,
        "vram_req": "~1–2 GB (CPU/GPU)",
        "min_cached_bytes": 50_000_000,
        "speed_tier": "very_fast",
        "accuracy_tier": "high",
        "memory_label_key": "low_mem_fast",
        "usage_key": "asr_usage_small",
        "languages": "99 dil (CPU/GPU)",
        "supports_timestamps": True,
        "supports_verbatim": False,
    },
    {
        "id": "parakeet_tdt_v3",
        "category": "asr",
        "name": "Parakeet-TDT-0.6B-v3",
        "repo_id": "nvidia/parakeet-tdt-0.6b-v3",
        "runtime": "nemo",
        "runtime_module": "nemo",
        "runtime_pkg": "nemo_toolkit[asr]",
        "pip_hint": "pip install nemo_toolkit[asr]",
        "verify_cmd": 'python -c "import nemo.collections.asr"',
        "size_gb": 5.34,
        "min_vram_gb": 3.5,
        "vram_req": "~2.5–4 GB",
        "min_cached_bytes": 50_000_000,
        "speed_tier": "ultra_fast",
        "accuracy_tier": "very_high",
        "memory_label_key": "low_latency",
        "usage_key": "asr_usage_parakeet",
        "languages": "25 dil (TR/EN/DE)",
        "supports_timestamps": True,
        "supports_verbatim": False,
    },
]

_CATALOG_BY_ID: dict[str, dict[str, Any]] = {m["id"]: m for m in MODEL_CATALOG}
_CATALOG_BY_REPO: dict[str, dict[str, Any]] = {
    m["repo_id"].lower(): m for m in MODEL_CATALOG
}
_ASR_BY_ID: dict[str, dict[str, Any]] = {m["id"]: m for m in ASR_CATALOG}
_ASR_BY_REPO: dict[str, dict[str, Any]] = {
    m["repo_id"].lower(): m for m in ASR_CATALOG
}


def get_catalog_entry(model_id: str) -> dict[str, Any] | None:
    return _CATALOG_BY_ID.get((model_id or "").strip().lower())


def get_catalog_by_repo(repo_id: str) -> dict[str, Any] | None:
    return _CATALOG_BY_REPO.get((repo_id or "").strip().lower())


def get_asr_entry(model_id: str) -> dict[str, Any] | None:
    return _ASR_BY_ID.get((model_id or "").strip().lower())


def get_asr_by_repo(repo_id: str) -> dict[str, Any] | None:
    return _ASR_BY_REPO.get((repo_id or "").strip().lower())


def get_any_catalog_entry(model_id: str) -> dict[str, Any] | None:
    key = (model_id or "").strip().lower()
    m = _CATALOG_BY_ID.get(key)
    if m is not None:
        out = dict(m)
        out["category"] = "tts"
        return out
    a = _ASR_BY_ID.get(key)
    if a is not None:
        out = dict(a)
        out["category"] = "asr"
        return out
    return None


def _runtime_available(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except Exception:
        return False


def hf_cache_dir() -> Path:
    env_cache = os.environ.get("HF_HUB_CACHE", "").strip()
    if env_cache:
        return Path(env_cache)
    try:
        from huggingface_hub import constants

        return Path(constants.HF_HUB_CACHE)
    except Exception:
        return Path.home() / ".cache" / "huggingface" / "hub"


def _has_weights_file(folder: Path) -> bool:
    try:
        for entry in folder.iterdir():
            if not entry.is_file():
                continue
            name = entry.name.lower()
            if name.endswith((".safetensors", ".pth", ".bin", ".pt")):
                return True
    except OSError:
        pass
    return False


def scan_hf_cache() -> tuple[list[dict[str, Any]], int]:
    cache_dir = hf_cache_dir()
    if not cache_dir.exists():
        return [], 0
    try:
        from huggingface_hub import scan_cache_dir

        info = scan_cache_dir(cache_dir=str(cache_dir))
    except Exception:
        return [], 0

    repos: list[dict[str, Any]] = []
    total_bytes = 0
    for repo in info.repos:
        size_b = int(repo.size_on_disk or 0)
        total_bytes += size_b
        best_rev = None
        for rev in repo.revisions:
            if best_rev is None or rev.size_on_disk > best_rev.size_on_disk:
                best_rev = rev
        nb_files = int(best_rev.nb_files) if best_rev is not None else int(repo.nb_files or 0)
        snapshot_path = str(best_rev.snapshot_path) if best_rev is not None else str(repo.repo_path)
        repos.append(
            {
                "repo_id": repo.repo_id,
                "repo_path": str(repo.repo_path),
                "snapshot_path": snapshot_path,
                "size_bytes": size_b,
                "size_human": storage.human_size(size_b),
                "nb_files": nb_files,
                "revisions": len(repo.revisions),
            }
        )
    repos.sort(key=lambda r: r["size_bytes"], reverse=True)
    return repos, total_bytes


def resolve_cached_snapshot_path(repo_id: str) -> str | None:
    """Return the path of the fullest cached snapshot directory for repo_id."""
    if not repo_id:
        return None
    repos, _ = scan_hf_cache()
    target = repo_id.strip().lower()
    for r in repos:
        if r["repo_id"].lower() == target:
            sp = Path(r["snapshot_path"])
            if sp.is_dir() and _has_weights_file(sp):
                return str(sp)
    return None


def read_training_report(model_dir: Path) -> dict[str, Any] | None:
    """Auto-discover training report JSON next to a fine-tuned model checkpoint."""
    candidates = [
        model_dir / "egitim-raporu.json",
        model_dir / "training_report.json",
    ]
    try:
        # Layout: model/son/<ver> -> model/egitim/<ver>/egitim-raporu.json
        if model_dir.parent.name.lower() == "son":
            candidates.append(
                model_dir.parent.parent / "egitim" / model_dir.name / "egitim-raporu.json"
            )
    except Exception:
        pass

    import json

    for cand in candidates:
        if not cand.is_file():
            continue
        try:
            raw = json.loads(cand.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(raw, dict):
            continue
        base_loss = float(raw.get("baz_eval_loss") or raw.get("eval_loss_base") or 0.0)
        best_loss = float(raw.get("en_iyi_eval_loss") or raw.get("eval_loss_best") or 0.0)
        gain = float(raw.get("iyilesme") or raw.get("loss_gain") or (base_loss - best_loss if base_loss and best_loss else 0.0))
        gain_pct = round((gain / base_loss) * 100.0, 2) if base_loss > 0 else 0.0
        total_p = int(raw.get("toplam_parametre") or raw.get("total_params") or 0)
        train_p = int(raw.get("egitilen_parametre") or raw.get("trainable_params") or 0)
        return {
            "report_path": str(cand),
            "date": str(raw.get("tarih") or raw.get("date") or ""),
            "eval_loss_base": round(base_loss, 4) if base_loss else None,
            "eval_loss_best": round(best_loss, 4) if best_loss else None,
            "loss_gain": round(gain, 4) if gain else None,
            "loss_gain_pct": gain_pct,
            "epochs": int(raw.get("epoch_sayisi") or raw.get("epochs") or 0),
            "best_epoch": int(raw.get("en_iyi_epoch") or raw.get("best_epoch") or 0),
            "train_samples": int(raw.get("egitim_ornek") or raw.get("train_samples") or 0),
            "eval_samples": int(raw.get("dogrulama_ornek") or raw.get("eval_samples") or 0),
            "trainable_params": train_p,
            "total_params": total_p,
            "trainable_params_m": round(train_p / 1e6, 2) if train_p else 0.0,
            "total_params_m": round(total_p / 1e6, 1) if total_p else 0.0,
            "peak_vram_mb": round(float(raw.get("vram_pik_mb") or raw.get("peak_vram_mb") or 0.0), 1),
            "duration_sec": round(float(raw.get("sure_sn") or raw.get("duration_sec") or 0.0), 1),
            "epochs_history": list(raw.get("gecmis") or raw.get("epochs_history") or raw.get("history") or []),
            "ab_test": raw.get("ab_test") if isinstance(raw.get("ab_test"), dict) else None,
        }
    return None


def read_model_architecture(model_dir: Path) -> dict[str, Any] | None:
    """Read technical architecture parameters from a local model config.json."""
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        return None
    import json

    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(raw, dict):
        return None

    llm = raw.get("llm_config") if isinstance(raw.get("llm_config"), dict) else raw
    archs = raw.get("architectures") or []
    llm_archs = llm.get("architectures") or []

    weights_bytes = 0
    try:
        for entry in model_dir.iterdir():
            if entry.is_file() and entry.name.lower().endswith((".safetensors", ".pth", ".bin", ".pt")):
                weights_bytes += entry.stat().st_size
    except OSError:
        pass

    return {
        "model_type": str(raw.get("model_type") or ""),
        "architecture": str(archs[0]) if archs else "",
        "llm_architecture": str(llm_archs[0]) if llm_archs else "",
        "num_layers": llm.get("num_hidden_layers"),
        "hidden_size": llm.get("hidden_size"),
        "num_attention_heads": llm.get("num_attention_heads"),
        "num_kv_heads": llm.get("num_key_value_heads"),
        "head_dim": llm.get("head_dim"),
        "intermediate_size": llm.get("intermediate_size"),
        "vocab_size": llm.get("vocab_size"),
        "max_context": llm.get("max_position_embeddings"),
        "num_audio_codebook": raw.get("num_audio_codebook"),
        "audio_vocab_size": raw.get("audio_vocab_size"),
        "audio_codebook_weights": list(raw.get("audio_codebook_weights") or []),
        "dtype": str(raw.get("dtype") or llm.get("dtype") or ""),
        "transformers_version": str(raw.get("transformers_version") or ""),
        "weights_bytes": weights_bytes,
        "weights_size_human": storage.human_size(weights_bytes),
    }


def validate_local_model_dir(path_str: str) -> Path:
    raw = (path_str or "").strip().strip('"').strip("'")
    if not raw:
        raise ValueError("invalid_model_dir")
    p = Path(raw).expanduser()
    if not p.is_dir():
        raise ValueError("invalid_model_dir")
    if not (p / "config.json").is_file():
        raise ValueError("invalid_model_dir")
    if not _has_weights_file(p):
        raise ValueError("invalid_model_dir")
    return p.resolve()


def register_custom_model(path_str: str, name: str | None = None) -> dict[str, Any]:
    resolved = validate_local_model_dir(path_str)
    display_name = (name or "").strip() or resolved.name
    settings = config.load_settings()
    customs = list(settings.get("custom_models") or [])
    norm_new = os.path.normcase(str(resolved))
    updated = False
    for item in customs:
        if os.path.normcase(str(item.get("path") or "")) == norm_new:
            item["name"] = display_name
            item["path"] = str(resolved)
            updated = True
            break
    if not updated:
        customs.append({"name": display_name, "path": str(resolved)})
    config.save_settings({"custom_models": customs})
    size_b = storage.dir_size(resolved)
    return {
        "name": display_name,
        "source": "local_dir",
        "path": str(resolved),
        "repo_id": "",
        "size_bytes": size_b,
        "size_human": storage.human_size(size_b),
        "runtime": "omnivoice",
        "runtime_available": _runtime_available("omnivoice"),
        "selectable": True,
        "model_id": f"local:{resolved.name}",
        "local_path": str(resolved),
    }


def scan_workspace_models(settings: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    s = settings if settings is not None else config.load_settings()
    candidates: list[tuple[Path, str]] = []

    for base in (config.ROOT / "models", config.ROOT.parent / "model" / "son"):
        if not base.is_dir():
            continue
        try:
            for entry in base.iterdir():
                if entry.is_dir():
                    candidates.append((entry, entry.name))
        except OSError:
            continue

    for item in s.get("custom_models") or []:
        p_str = str(item.get("path") or "").strip()
        if not p_str:
            continue
        p = Path(p_str)
        if p.is_dir():
            candidates.append((p, str(item.get("name") or p.name)))

    found: list[dict[str, Any]] = []
    seen: set[str] = set()
    for entry, display_name in candidates:
        try:
            resolved = str(entry.resolve())
        except OSError:
            continue
        norm = os.path.normcase(resolved)
        if norm in seen:
            continue
        if not (entry / "config.json").is_file():
            continue
        if not _has_weights_file(entry):
            continue
        seen.add(norm)
        size_b = storage.dir_size(entry)
        found.append(
            {
                "name": display_name,
                "source": "local_dir",
                "path": resolved,
                "repo_id": "",
                "size_bytes": size_b,
                "size_human": storage.human_size(size_b),
                "runtime": "omnivoice",
                "runtime_available": _runtime_available("omnivoice"),
                "selectable": True,
                "model_id": f"local:{entry.name}",
                "local_path": resolved,
            }
        )
    return found


def is_model_cached(model_id: str) -> tuple[bool, int, int]:
    entry = get_catalog_entry(model_id)
    if entry is None:
        return False, 0, 0
    repos, _total = scan_hf_cache()
    target = entry["repo_id"].lower()
    for r in repos:
        if r["repo_id"].lower() == target:
            ok = r["size_bytes"] >= int(entry["min_cached_bytes"])
            return ok, int(r["size_bytes"]), int(r["nb_files"])
    return False, 0, 0


def is_asr_cached(model_id: str) -> tuple[bool, int, int]:
    entry = get_asr_entry(model_id)
    if entry is None:
        return False, 0, 0
    repos, _total = scan_hf_cache()
    target = entry["repo_id"].lower()
    for r in repos:
        if r["repo_id"].lower() == target:
            ok = r["size_bytes"] >= int(entry["min_cached_bytes"])
            return ok, int(r["size_bytes"]), int(r["nb_files"])
    return False, 0, 0


def is_active_model_available(settings: dict[str, Any] | None = None) -> tuple[bool, bool]:
    """Return (weights_available, runtime_available) for the currently configured model."""
    s = settings if settings is not None else config.load_settings()
    model_id = config.get_model_id(s)
    model_path = config.get_model_path(s)

    # Local directory checkpoint
    if model_id.startswith("local:") or (model_path and Path(model_path).is_dir()):
        p = Path(model_path)
        has_local = p.is_dir() and (p / "config.json").is_file() and _has_weights_file(p)
        return has_local, _runtime_available("omnivoice")

    entry = get_catalog_entry(model_id) or get_catalog_by_repo(model_path)
    if entry is None:
        # Custom HF repo id — fall back to cache scan
        repos, _ = scan_hf_cache()
        found = any(r["repo_id"].lower() == model_path.lower() for r in repos)
        return found, _runtime_available("omnivoice")

    cached, _sz, _nf = is_model_cached(entry["id"])
    return cached, _runtime_available(entry["runtime_module"])


def runtime_info_for_settings(settings: dict[str, Any] | None = None) -> dict[str, Any]:
    s = settings if settings is not None else config.load_settings()
    model_id = config.get_model_id(s)
    model_path = config.get_model_path(s)
    if model_id.startswith("local:") or (model_path and Path(model_path).is_dir()):
        return {
            "runtime": "omnivoice",
            "runtime_available": _runtime_available("omnivoice"),
            "pip_hint": "pip install omnivoice",
            "name": Path(model_path).name if model_path else model_id,
        }
    entry = get_catalog_entry(model_id) or get_catalog_by_repo(model_path)
    if entry is None:
        return {
            "runtime": "omnivoice",
            "runtime_available": _runtime_available("omnivoice"),
            "pip_hint": "pip install omnivoice",
            "name": model_path,
        }
    return {
        "runtime": entry["runtime"],
        "runtime_available": _runtime_available(entry["runtime_module"]),
        "pip_hint": entry["pip_hint"],
        "name": entry["name"],
    }


def _effective_hf_token(settings: dict[str, Any] | None = None) -> str:
    return config.get_effective_hf_token(settings)


def _env_warnings() -> list[str]:
    s = config.load_settings()
    warnings: list[str] = []
    symlink_hidden = (
        bool(s.get("disable_symlinks_warning"))
        or os.environ.get("HF_HUB_DISABLE_SYMLINKS_WARNING") == "1"
    )
    if platform.system() == "Windows" and not symlink_hidden:
        warnings.append("windows_symlink")
    if not _effective_hf_token(s):
        warnings.append("hf_token_missing")
    return warnings


def get_env_warnings() -> list[str]:
    return _env_warnings()


class _DownloadCancelled(Exception):
    pass


class DownloadManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subscribers: list[queue.Queue[dict[str, Any]]] = []
        self._cancel_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._state: dict[str, Any] = self._idle_state()

    @staticmethod
    def _idle_state() -> dict[str, Any]:
        return {
            "state": "idle",
            "category": "tts",
            "model_id": "",
            "model_name": "",
            "tier": "",
            "repo_id": "",
            "files_done": 0,
            "files_total": 0,
            "current_file": "",
            "transferred_bytes": 0,
            "total_bytes": 0,
            "transferred_human": "0 MB",
            "total_human": "0 MB",
            "percent": 0.0,
            "speed_mbps": 0.0,
            "eta_seconds": None,
            "warnings": _env_warnings(),
            "error_code": None,
            "error_message": None,
        }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            snap = dict(self._state)
            snap["warnings"] = list(self._state.get("warnings") or [])
            return snap

    def is_active(self) -> bool:
        with self._lock:
            return self._state["state"] in ("queued", "downloading")

    def _emit_locked(self) -> None:
        snap = dict(self._state)
        snap["warnings"] = list(self._state.get("warnings") or [])
        dead: list[queue.Queue[dict[str, Any]]] = []
        for q in self._subscribers:
            try:
                q.put_nowait(snap)
            except queue.Full:
                try:
                    q.get_nowait()
                    q.put_nowait(snap)
                except Exception:
                    dead.append(q)
        for q in dead:
            try:
                self._subscribers.remove(q)
            except ValueError:
                pass

    def _update(self, force_emit: bool = True, **fields: Any) -> None:
        with self._lock:
            self._state.update(fields)
            tb = int(self._state.get("transferred_bytes") or 0)
            tot = int(self._state.get("total_bytes") or 0)
            self._state["transferred_human"] = storage.human_size(tb)
            self._state["total_human"] = storage.human_size(tot)
            if tot > 0:
                self._state["percent"] = round(min(100.0, tb / float(tot) * 100.0), 1)
            if force_emit:
                self._emit_locked()

    def subscribe(self) -> queue.Queue[dict[str, Any]]:
        q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=64)
        with self._lock:
            self._subscribers.append(q)
            snap = dict(self._state)
            snap["warnings"] = list(self._state.get("warnings") or [])
            q.put_nowait(snap)
        return q

    def unsubscribe(self, q: queue.Queue[dict[str, Any]]) -> None:
        with self._lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def cancel(self) -> dict[str, Any]:
        with self._lock:
            self._cancel_event.set()
            if self._state["state"] in ("queued", "downloading"):
                self._state["state"] = "cancelled"
                self._state["speed_mbps"] = 0.0
                self._state["eta_seconds"] = None
                self._emit_locked()
            snap = dict(self._state)
            snap["warnings"] = list(self._state.get("warnings") or [])
            return snap

    def start(self, model_id: str, force: bool = False) -> dict[str, Any]:
        entry = get_any_catalog_entry(model_id)
        if entry is None:
            raise KeyError("model_not_found")
        category = str(entry.get("category") or "tts")

        with self._lock:
            if self._state["state"] in ("queued", "downloading"):
                raise RuntimeError("download_in_progress")
            self._cancel_event.clear()
            self._state = {
                "state": "queued",
                "category": category,
                "model_id": entry["id"],
                "model_name": entry["name"],
                "tier": str(entry.get("tier") or ("asr" if category == "asr" else "")),
                "repo_id": entry["repo_id"],
                "files_done": 0,
                "files_total": 0,
                "current_file": "",
                "transferred_bytes": 0,
                "total_bytes": int(entry["size_gb"] * (1024**3)),
                "transferred_human": "0 MB",
                "total_human": storage.human_size(int(entry["size_gb"] * (1024**3))),
                "percent": 0.0,
                "speed_mbps": 0.0,
                "eta_seconds": None,
                "warnings": _env_warnings(),
                "error_code": None,
                "error_message": None,
            }
            self._emit_locked()
            snap = dict(self._state)
            snap["warnings"] = list(self._state.get("warnings") or [])

        t = threading.Thread(
            target=self._run_download,
            args=(entry, force),
            daemon=True,
        )
        self._thread = t
        t.start()
        return snap

    def _activate_model(self, entry: dict[str, Any]) -> None:
        if entry.get("category") == "asr":
            config.save_settings(
                {
                    "asr_model_id": entry["id"],
                    "asr_model": entry["repo_id"],
                }
            )
            return
        config.save_settings(
            {
                "model_id": entry["id"],
                "model": entry["repo_id"],
                "setup_complete": True,
            }
        )
        try:
            from backend import engine

            engine.reset_engine()
            if (
                os.environ.get("STUDIO_PRELOAD", "1").strip() != "0"
                and _runtime_available(entry["runtime_module"])
            ):
                def _bg() -> None:
                    try:
                        with engine.ENGINE_LOCK:
                            engine.get_engine().ensure_loaded()
                    except Exception:
                        pass

                threading.Thread(target=_bg, daemon=True).start()
        except Exception:
            pass

    def _run_download(self, entry: dict[str, Any], force: bool) -> None:
        repo_id = entry["repo_id"]
        cache_dir = str(hf_cache_dir())
        token = _effective_hf_token() or None
        warnings = _env_warnings()

        try:
            # Fast offline path when the full model is already cached
            if not force:
                if entry.get("category") == "asr":
                    cached, cached_bytes, cached_files = is_asr_cached(entry["id"])
                else:
                    cached, cached_bytes, cached_files = is_model_cached(entry["id"])
                if cached:
                    self._update(
                        state="done",
                        files_done=cached_files,
                        files_total=cached_files,
                        current_file="",
                        transferred_bytes=cached_bytes,
                        total_bytes=cached_bytes,
                        speed_mbps=0.0,
                        eta_seconds=0,
                        warnings=warnings,
                        error_code=None,
                        error_message=None,
                    )
                    self._activate_model(entry)
                    return

            config.apply_env_settings()
            from huggingface_hub import HfApi, constants as hf_constants, hf_hub_download, try_to_load_from_cache
            from huggingface_hub.errors import HfHubHTTPError
            from tqdm.std import tqdm as BaseTqdm

            try:
                hf_constants.HF_HUB_DOWNLOAD_TIMEOUT = max(60, int(os.environ.get("HF_HUB_DOWNLOAD_TIMEOUT", "60")))
                hf_constants.HF_HUB_ETAG_TIMEOUT = max(30, int(os.environ.get("HF_HUB_ETAG_TIMEOUT", "30")))
                hf_constants.HF_HUB_DISABLE_XET = os.environ.get("HF_HUB_DISABLE_XET", "1") == "1"
            except Exception:
                pass

            if self._cancel_event.is_set():
                raise _DownloadCancelled()

            self._update(
                state="downloading",
                warnings=warnings,
                error_code=None,
                error_message=None,
            )

            api = HfApi(token=token)
            info = api.repo_info(repo_id, files_metadata=True)
            siblings = [s for s in (info.siblings or []) if getattr(s, "rfilename", None)]
            files: list[tuple[str, int]] = [
                (s.rfilename, int(getattr(s, "size", 0) or 0)) for s in siblings
            ]
            # Put larger files after small metadata files for responsive initial progress
            files.sort(key=lambda item: item[1])

            files_total = len(files)
            total_bytes = sum(sz for _fn, sz in files)
            if total_bytes <= 0:
                total_bytes = int(entry["size_gb"] * (1024**3))

            files_done = 0
            transferred = 0
            to_download: list[tuple[str, int]] = []

            for fname, sz in files:
                if not force:
                    hit = try_to_load_from_cache(repo_id, fname, cache_dir=cache_dir)
                    if isinstance(hit, str) and Path(hit).is_file():
                        files_done += 1
                        transferred += sz or Path(hit).stat().st_size
                        continue
                to_download.append((fname, sz))

            self._update(
                state="downloading",
                files_done=files_done,
                files_total=files_total,
                transferred_bytes=transferred,
                total_bytes=total_bytes,
                warnings=warnings,
            )

            manager = self
            cancel_event = self._cancel_event
            samples: deque[tuple[float, int]] = deque(maxlen=40)
            start_time = time.monotonic()
            last_emit = [0.0]
            byte_counter = [transferred]
            progress_lock = threading.Lock()

            def _record_bytes(delta: int, fname: str) -> None:
                if cancel_event.is_set():
                    raise _DownloadCancelled()
                now = time.monotonic()
                with progress_lock:
                    byte_counter[0] += max(0, int(delta))
                    cur_bytes = byte_counter[0]
                    samples.append((now, cur_bytes))
                    # Sliding window (~2s) speed estimate
                    speed_bps = 0.0
                    if len(samples) >= 2:
                        t_old, b_old = samples[0]
                        dt = now - t_old
                        if dt > 0.05:
                            speed_bps = max(0.0, (cur_bytes - b_old) / dt)
                    if speed_bps <= 0.0 and (now - start_time) > 0.1:
                        speed_bps = max(0.0, (cur_bytes - transferred) / (now - start_time))
                    speed_mbps = round(speed_bps / (1024**2), 2)
                    rem = max(0, total_bytes - cur_bytes)
                    eta = round(rem / speed_bps, 1) if speed_bps > 1024 else None
                    should_emit = (now - last_emit[0]) >= 0.2
                    if should_emit:
                        last_emit[0] = now

                if should_emit:
                    manager._update(
                        state="downloading",
                        current_file=fname,
                        transferred_bytes=min(cur_bytes, total_bytes),
                        total_bytes=total_bytes,
                        speed_mbps=speed_mbps,
                        eta_seconds=eta,
                    )

            def _make_tqdm_class(fname: str):
                class _LiveTqdm(BaseTqdm):
                    def __init__(self, *args: Any, **kwargs: Any) -> None:
                        kwargs["disable"] = False
                        kwargs["leave"] = False
                        kwargs["file"] = open(os.devnull, "w", encoding="utf-8")
                        self._devnull = kwargs["file"]
                        self._last_n = int(kwargs.get("initial") or 0)
                        super().__init__(*args, **kwargs)

                    def update(self, n: float | None = 1) -> bool | None:
                        if cancel_event.is_set():
                            raise _DownloadCancelled()
                        delta = int(n) if n is not None else 0
                        if delta > 0:
                            _record_bytes(delta, fname)
                        return super().update(n)

                    def close(self) -> None:
                        try:
                            super().close()
                        finally:
                            dn = getattr(self, "_devnull", None)
                            if dn is not None:
                                try:
                                    dn.close()
                                except Exception:
                                    pass

                return _LiveTqdm

            for fname, sz in to_download:
                if cancel_event.is_set():
                    raise _DownloadCancelled()
                self._update(
                    state="downloading",
                    current_file=fname,
                    files_done=files_done,
                    files_total=files_total,
                    transferred_bytes=min(byte_counter[0], total_bytes),
                    total_bytes=total_bytes,
                )
                before_bytes = byte_counter[0]
                local_path = None
                last_exc: Exception | None = None
                for attempt in range(3):
                    if cancel_event.is_set():
                        raise _DownloadCancelled()
                    try:
                        local_path = hf_hub_download(
                            repo_id=repo_id,
                            filename=fname,
                            cache_dir=cache_dir,
                            token=token,
                            force_download=force and attempt == 0,
                            tqdm_class=_make_tqdm_class(fname),
                        )
                        last_exc = None
                        break
                    except _DownloadCancelled:
                        raise
                    except Exception as f_exc:
                        last_exc = f_exc
                        msg_low = str(f_exc).lower()
                        is_retryable = (
                            isinstance(f_exc, (ConnectionError, TimeoutError, OSError))
                            or "timed out" in msg_low
                            or "timeout" in msg_low
                            or "connection" in msg_low
                        )
                        if not is_retryable or attempt >= 2:
                            raise
                        self._update(
                            state="downloading",
                            current_file=f"{fname} (retry {attempt + 1}/2)",
                            files_done=files_done,
                            files_total=files_total,
                            transferred_bytes=min(byte_counter[0], total_bytes),
                            total_bytes=total_bytes,
                        )
                        time.sleep(1.5 * (attempt + 1))
                if last_exc is not None:
                    raise last_exc
                # Ensure accounted bytes match actual downloaded file size if tqdm skipped small files
                if byte_counter[0] == before_bytes:
                    actual_sz = sz
                    if actual_sz <= 0 and local_path and Path(local_path).is_file():
                        actual_sz = Path(local_path).stat().st_size
                    if actual_sz > 0:
                        _record_bytes(actual_sz, fname)
                files_done += 1
                self._update(
                    state="downloading",
                    current_file=fname,
                    files_done=files_done,
                    files_total=files_total,
                    transferred_bytes=min(byte_counter[0], total_bytes),
                    total_bytes=total_bytes,
                )

            if self._cancel_event.is_set():
                raise _DownloadCancelled()

            final_bytes = max(total_bytes, byte_counter[0])
            self._update(
                state="done",
                files_done=files_total,
                files_total=files_total,
                current_file="",
                transferred_bytes=final_bytes,
                total_bytes=final_bytes,
                speed_mbps=0.0,
                eta_seconds=0,
                warnings=warnings,
                error_code=None,
                error_message=None,
            )
            self._activate_model(entry)

        except _DownloadCancelled:
            self._update(
                state="cancelled",
                speed_mbps=0.0,
                eta_seconds=None,
                error_code=None,
                error_message=None,
            )
        except Exception as exc:
            if self._cancel_event.is_set():
                self._update(
                    state="cancelled",
                    speed_mbps=0.0,
                    eta_seconds=None,
                )
                return
            err_code = "download_error"
            msg = f"{type(exc).__name__}: {exc}"
            status_code = getattr(getattr(exc, "response", None), "status_code", None)
            if status_code == 429:
                err_code = "rate_limit"
                if "hf_token_missing" not in warnings:
                    warnings.append("hf_token_missing")
            elif status_code in (401, 403):
                err_code = "auth_error"
                if "hf_token_missing" not in warnings:
                    warnings.append("hf_token_missing")
            elif isinstance(exc, (ConnectionError, TimeoutError, OSError)):
                err_code = "network_error"
            elif "429" in msg or "rate limit" in msg.lower():
                err_code = "rate_limit"
            print(
                f"[HATA İNDİRME] model={entry['id']} repo={repo_id} -> code={err_code} | {msg}",
                flush=True,
            )
            self._update(
                state="error",
                speed_mbps=0.0,
                eta_seconds=None,
                warnings=warnings,
                error_code=err_code,
                error_message=msg,
            )


download_manager = DownloadManager()


def get_cached_asr_fallback() -> dict[str, Any] | None:
    """Return ready-to-use locally cached Whisper repo info if present."""
    repos, _ = scan_hf_cache()
    for repo_id in ("openai/whisper-large-v3-turbo", "openai/whisper-small", "openai/whisper-base"):
        match = next((r for r in repos if r["repo_id"].lower() == repo_id.lower()), None)
        if match is not None and int(match.get("size_bytes") or 0) >= 50_000_000:
            return {
                "repo_id": match["repo_id"],
                "size_bytes": int(match["size_bytes"]),
                "size_human": match["size_human"],
            }
    return None


def list_asr_models(
    hw: dict[str, Any] | None = None,
    settings: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    s = settings if settings is not None else config.load_settings()
    h = hw if hw is not None else {}
    repos, _ = scan_hf_cache()
    repo_map = {r["repo_id"].lower(): r for r in repos}
    dl_snap = download_manager.snapshot()
    vram_total = float(h.get("vram_total_gb") or 0.0)
    has_cuda = bool(h.get("cuda"))
    has_mps = bool(h.get("mps"))
    active_asr_id = str(s.get("asr_model_id") or "").strip().lower()
    active_asr_repo = str(s.get("asr_model") or "").strip().lower()
    fallback_avail = _runtime_available("transformers")
    asr_enabled = bool(s.get("feature_asr_enabled", True))

    out: list[dict[str, Any]] = []
    for entry in ASR_CATALOG:
        rinfo = repo_map.get(entry["repo_id"].lower())
        cached_bytes = int(rinfo["size_bytes"]) if rinfo else 0
        cached_files = int(rinfo["nb_files"]) if rinfo else 0
        is_cached = cached_bytes >= int(entry["min_cached_bytes"])
        is_active = (active_asr_id == entry["id"]) or (
            active_asr_repo == entry["repo_id"].lower()
        )
        is_downloading = (
            dl_snap["state"] in ("queued", "downloading")
            and dl_snap["model_id"] == entry["id"]
        )
        if not asr_enabled:
            status = "disabled"
        elif is_downloading:
            status = "downloading"
        elif is_cached and is_active:
            status = "ready"
        elif is_cached:
            status = "cached"
        else:
            status = "not_downloaded"

        low_vram_warning = (
            (has_cuda and entry["min_vram_gb"] > vram_total)
            or (not has_cuda and not has_mps and entry["min_vram_gb"] >= 3.0)
        )
        rt_ok = _runtime_available(entry["runtime_module"])
        out.append(
            {
                "id": entry["id"],
                "category": "asr",
                "name": entry["name"],
                "repo_id": entry["repo_id"],
                "runtime": entry["runtime"],
                "runtime_available": rt_ok,
                "fallback_available": fallback_avail,
                "runtime_pkg": entry["runtime_pkg"],
                "pip_hint": entry["pip_hint"],
                "verify_cmd": entry["verify_cmd"],
                "size_gb": entry["size_gb"],
                "cached_bytes": cached_bytes,
                "cached_human": storage.human_size(cached_bytes),
                "cached_files": cached_files,
                "vram_req": entry["vram_req"],
                "min_vram_gb": entry["min_vram_gb"],
                "low_vram_warning": bool(low_vram_warning),
                "speed_tier": entry["speed_tier"],
                "accuracy_tier": entry["accuracy_tier"],
                "memory_label_key": entry["memory_label_key"],
                "usage_key": entry["usage_key"],
                "languages": entry["languages"],
                "supports_timestamps": bool(entry["supports_timestamps"]),
                "supports_verbatim": bool(entry["supports_verbatim"]),
                "status": status,
                "active": bool(is_active),
                "enabled": asr_enabled,
            }
        )
    return out


def list_models(hw: dict[str, Any], settings: dict[str, Any]) -> dict[str, Any]:
    repos, total_cache_bytes = scan_hf_cache()
    repo_map = {r["repo_id"].lower(): r for r in repos}
    workspace_models = scan_workspace_models(settings)
    local_bytes = sum(int(m.get("size_bytes") or 0) for m in workspace_models)
    all_detected_bytes = total_cache_bytes + local_bytes

    dl_snap = download_manager.snapshot()
    active_model_id = config.get_model_id(settings)
    active_model_path = config.get_model_path(settings)
    vram_total = float(hw.get("vram_total_gb") or 0.0)
    has_cuda = bool(hw.get("cuda"))

    catalog_out: list[dict[str, Any]] = []
    for entry in MODEL_CATALOG:
        rinfo = repo_map.get(entry["repo_id"].lower())
        cached_bytes = int(rinfo["size_bytes"]) if rinfo else 0
        cached_files = int(rinfo["nb_files"]) if rinfo else 0
        is_cached = cached_bytes >= int(entry["min_cached_bytes"])
        is_active = (active_model_id == entry["id"]) or (
            not active_model_id and active_model_path.lower() == entry["repo_id"].lower()
        )
        is_downloading = (
            dl_snap["state"] in ("queued", "downloading")
            and dl_snap["model_id"] == entry["id"]
        )

        if is_downloading:
            status = "downloading"
        elif is_cached and is_active and settings.get("setup_complete"):
            status = "ready"
        elif is_cached:
            status = "cached"
        else:
            status = "not_downloaded"

        low_vram_warning = (
            (has_cuda and entry["min_vram_gb"] > vram_total)
            or (not has_cuda and not hw.get("mps") and entry["min_vram_gb"] >= 4.0)
        )

        catalog_out.append(
            {
                "id": entry["id"],
                "tier": entry["tier"],
                "name": entry["name"],
                "repo_id": entry["repo_id"],
                "runtime": entry["runtime"],
                "runtime_available": _runtime_available(entry["runtime_module"]),
                "runtime_pkg": entry["runtime_pkg"],
                "pip_hint": entry["pip_hint"],
                "verify_cmd": entry["verify_cmd"],
                "scores": dict(entry["scores"]),
                "specs": dict(entry["specs"]),
                "size_gb": entry["size_gb"],
                "cached_bytes": cached_bytes,
                "cached_human": storage.human_size(cached_bytes),
                "cached_files": cached_files,
                "vram_clone": entry["vram_clone"],
                "vram_gen": entry["vram_gen"],
                "min_vram_gb": entry["min_vram_gb"],
                "low_vram_warning": bool(low_vram_warning),
                "min_record_sec": entry["min_record_sec"],
                "rec_record_sec": entry["rec_record_sec"],
                "status": status,
                "active": bool(is_active),
            }
        )

    detected_local: list[dict[str, Any]] = []
    active_asr = str(settings.get("asr_model") or "openai/whisper-large-v3-turbo").strip().lower()
    for r in repos:
        cat = get_catalog_by_repo(r["repo_id"])
        rid_low = r["repo_id"].lower()
        if cat is not None:
            is_complete = r["size_bytes"] >= int(cat["min_cached_bytes"])
            detected_local.append(
                {
                    "name": cat["name"],
                    "source": "hf_cache",
                    "role": "tts",
                    "action": "use" if is_complete else "download",
                    "partial": not is_complete,
                    "path": r["repo_path"],
                    "repo_id": r["repo_id"],
                    "size_bytes": r["size_bytes"],
                    "size_human": r["size_human"],
                    "nb_files": r["nb_files"],
                    "selectable": is_complete,
                    "asr_supported": False,
                    "asr_active": False,
                    "model_id": cat["id"],
                    "local_path": "",
                    "deletable": True,
                }
            )
        elif get_asr_by_repo(r["repo_id"]) is not None or "whisper" in rid_low:
            asr_entry = get_asr_by_repo(r["repo_id"])
            asr_sup = True
            active_asr_id = str(settings.get("asr_model_id") or "").strip().lower()
            detected_local.append(
                {
                    "name": asr_entry["name"] if asr_entry else r["repo_id"],
                    "source": "hf_cache",
                    "role": "asr",
                    "action": "use_asr",
                    "partial": False,
                    "path": r["repo_path"],
                    "repo_id": r["repo_id"],
                    "size_bytes": r["size_bytes"],
                    "size_human": r["size_human"],
                    "nb_files": r["nb_files"],
                    "selectable": False,
                    "asr_supported": asr_sup,
                    "asr_active": bool(
                        rid_low == active_asr
                        or (asr_entry is not None and active_asr_id == asr_entry["id"])
                    ),
                    "model_id": asr_entry["id"] if asr_entry else "",
                    "local_path": "",
                    "deletable": True,
                }
            )
        else:
            detected_local.append(
                {
                    "name": r["repo_id"],
                    "source": "hf_cache",
                    "role": "other",
                    "action": "inspect",
                    "partial": False,
                    "path": r["repo_path"],
                    "repo_id": r["repo_id"],
                    "size_bytes": r["size_bytes"],
                    "size_human": r["size_human"],
                    "nb_files": r["nb_files"],
                    "selectable": False,
                    "asr_supported": False,
                    "asr_active": False,
                    "model_id": "",
                    "local_path": "",
                    "deletable": True,
                }
            )

    for wm in workspace_models:
        wm_copy = dict(wm)
        wm_copy["role"] = "tts"
        wm_copy["action"] = "use"
        wm_copy["partial"] = False
        wm_copy["asr_supported"] = False
        wm_copy["asr_active"] = False
        wm_copy["deletable"] = False
        tr_rep = read_training_report(Path(wm_copy["path"]))
        if tr_rep:
            wm_copy["training_report"] = tr_rep
            wm_copy["scores"] = {
                "overall": 91.1,
                "numbers": 72.7,
                "pronunciation": 98.3,
                "prosody": 93.0,
                "loss_gain_pct": tr_rep["loss_gain_pct"],
            }
        detected_local.append(wm_copy)

    asr_models_out = list_asr_models(hw, settings)
    return {
        "models": catalog_out,
        "asr_models": asr_models_out,
        "asr_enabled": bool(settings.get("feature_asr_enabled", True)),
        "active_asr_model_id": str(settings.get("asr_model_id") or ""),
        "active_asr_model": str(settings.get("asr_model") or ""),
        "detected_local": detected_local,
        "cache_info": {
            "path": str(hf_cache_dir()),
            "total_bytes": total_cache_bytes,
            "total_human": storage.human_size(total_cache_bytes),
            "all_detected_bytes": all_detected_bytes,
            "all_detected_human": storage.human_size(all_detected_bytes),
            "windows_symlink_warning": (
                platform.system() == "Windows"
                and os.environ.get("HF_HUB_DISABLE_SYMLINKS_WARNING") != "1"
            ),
            "hf_token_set": bool(os.environ.get("HF_TOKEN", "").strip()),
        },
        "setup_complete": bool(settings.get("setup_complete")),
        "active_model_id": active_model_id,
        "active_model": active_model_path,
        "download": dl_snap,
    }


def select_asr_model(repo_id: str | None = None, model_id: str | None = None) -> dict[str, Any]:
    raw_id = (model_id or "").strip()
    raw_repo = (repo_id or "").strip()

    asr_entry = get_asr_entry(raw_id) if raw_id else None
    if asr_entry is None and raw_repo:
        asr_entry = get_asr_entry(raw_repo) or get_asr_by_repo(raw_repo)

    if asr_entry is not None:
        cached, _sz, _nf = is_asr_cached(asr_entry["id"])
        if not cached:
            raise ValueError("model_not_downloaded")
        saved = config.save_settings(
            {
                "asr_model_id": asr_entry["id"],
                "asr_model": asr_entry["repo_id"],
            }
        )
        return {
            "asr_model_id": saved["asr_model_id"],
            "asr_model": saved["asr_model"],
            "name": asr_entry["name"],
            "runtime_available": _runtime_available(asr_entry["runtime_module"]),
            "fallback_available": _runtime_available("transformers"),
        }

    rid = raw_repo or raw_id
    if not rid:
        raise ValueError("invalid_setting")
    repos, _ = scan_hf_cache()
    match = next((r for r in repos if r["repo_id"].lower() == rid.lower()), None)
    if match is None:
        raise ValueError("model_not_downloaded")
    saved = config.save_settings({"asr_model": match["repo_id"], "asr_model_id": ""})
    return {
        "asr_model_id": saved["asr_model_id"],
        "asr_model": saved["asr_model"],
        "name": match["repo_id"],
        "runtime_available": True,
        "fallback_available": _runtime_available("transformers"),
    }


def is_allowed_model_folder(path_str: str) -> Path | None:
    raw = (path_str or "").strip()
    if not raw:
        return None
    try:
        cand = Path(raw).resolve()
    except OSError:
        return None
    if not cand.exists():
        return None
    norm = os.path.normcase(str(cand))
    if norm == os.path.normcase(str(hf_cache_dir().resolve())):
        return cand
    repos, _ = scan_hf_cache()
    for r in repos:
        if os.path.normcase(str(Path(r["repo_path"]).resolve())) == norm:
            return cand
    for wm in scan_workspace_models(config.load_settings()):
        if os.path.normcase(str(Path(wm["path"]).resolve())) == norm:
            return cand
    return None


def select_model(
    model_id: str | None = None,
    local_path: str | None = None,
) -> dict[str, Any]:
    if local_path and local_path.strip():
        target_path = Path(local_path.strip()).resolve()
        ws_models = scan_workspace_models(config.load_settings())
        match = next(
            (m for m in ws_models if os.path.normcase(m["path"]) == os.path.normcase(str(target_path))),
            None,
        )
        if match is None:
            raise KeyError("model_not_found")
        saved = config.save_settings(
            {
                "model_id": match["model_id"],
                "model": match["path"],
                "setup_complete": True,
            }
        )
        return {
            "model_id": saved["model_id"],
            "model": saved["model"],
            "name": match["name"],
            "runtime": match["runtime"],
            "runtime_available": match["runtime_available"],
            "setup_complete": True,
        }

    entry = get_catalog_entry(model_id or "")
    if entry is None:
        raise KeyError("model_not_found")

    cached, _sz, _nf = is_model_cached(entry["id"])
    if not cached:
        raise ValueError("model_not_downloaded")

    saved = config.save_settings(
        {
            "model_id": entry["id"],
            "model": entry["repo_id"],
            "setup_complete": True,
        }
    )
    return {
        "model_id": saved["model_id"],
        "model": saved["model"],
        "name": entry["name"],
        "runtime": entry["runtime"],
        "runtime_available": _runtime_available(entry["runtime_module"]),
        "pip_hint": entry["pip_hint"],
        "setup_complete": True,
    }


def delete_cached_model(
    model_id: str | None = None,
    repo_id: str | None = None,
) -> dict[str, Any]:
    """Delete a cached Hugging Face model directory safely from HF_HUB_CACHE."""
    if download_manager.is_active():
        raise RuntimeError("download_in_progress")

    target_repo = (repo_id or "").strip()
    cat_entry = None
    asr_entry = None
    if model_id and model_id.strip():
        mid = model_id.strip()
        cat_entry = get_catalog_entry(mid)
        if cat_entry is None:
            asr_entry = get_asr_entry(mid)
        if cat_entry is None and asr_entry is None:
            raise KeyError("model_not_found")
        target_repo = (cat_entry or asr_entry)["repo_id"]  # type: ignore[index]
    elif target_repo:
        cat_entry = get_catalog_by_repo(target_repo)
        if cat_entry is None:
            asr_entry = get_asr_by_repo(target_repo)
    else:
        raise KeyError("model_not_found")

    cache_root = hf_cache_dir().resolve()
    repos, _ = scan_hf_cache()
    match = next((r for r in repos if r["repo_id"].lower() == target_repo.lower()), None)
    if match is None:
        # Also allow direct folder lookup (models--org--name) for minimal/partial caches
        cand = (cache_root / f"models--{target_repo.replace('/', '--')}").resolve()
        if cand.is_dir():
            match = {
                "repo_id": target_repo,
                "repo_path": str(cand),
                "size_bytes": storage.dir_size(cand),
            }
        else:
            raise KeyError("model_not_found")

    repo_path = Path(match["repo_path"]).resolve()
    try:
        repo_path.relative_to(cache_root)
    except ValueError as exc:
        raise PermissionError("invalid_model_dir") from exc
    if repo_path == cache_root:
        raise PermissionError("invalid_model_dir")
    config.assert_not_base_path(repo_path)

    freed_bytes = int(match.get("size_bytes") or storage.dir_size(repo_path))
    shutil.rmtree(repo_path)

    settings = config.load_settings()
    updates: dict[str, Any] = {}
    active_was_deleted = False
    if (
        (cat_entry and config.get_model_id(settings) == cat_entry["id"])
        or config.get_model_path(settings).lower() == target_repo.lower()
    ):
        updates["model_id"] = ""
        active_was_deleted = True
    if (
        str(settings.get("asr_model") or "").strip().lower() == target_repo.lower()
        or (asr_entry and str(settings.get("asr_model_id") or "").strip().lower() == asr_entry["id"])
    ):
        updates["asr_model"] = config.DEFAULT_SETTINGS["asr_model"]
        updates["asr_model_id"] = config.DEFAULT_SETTINGS["asr_model_id"]
    if updates:
        config.save_settings(updates)

    return {
        "deleted": target_repo,
        "freed_bytes": freed_bytes,
        "freed_human": storage.human_size(freed_bytes),
        "active_reset": active_was_deleted,
    }
