from __future__ import annotations

import asyncio
import json
import os
import platform
import queue
import shutil
import subprocess
import sys
import threading
import traceback
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend import asr, audio, benchmark, config, engine, hardware, models, presets, storage, voices

app = FastAPI(title="EHvoice (Beta)", version="3.0.0")


@app.exception_handler(HTTPException)
async def _http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    detail = exc.detail
    if isinstance(detail, dict):
        code = detail.get("code", "http_error")
        msg = detail.get("message", "")
    else:
        code = "http_error"
        msg = str(detail)
    print(
        f"[HATA {exc.status_code}] {request.method} {request.url.path} -> code={code} | {msg}",
        file=sys.stderr,
        flush=True,
    )
    if exc.status_code >= 500 and exc.__cause__ is not None:
        traceback.print_exception(
            type(exc.__cause__),
            exc.__cause__,
            exc.__cause__.__traceback__,
            file=sys.stderr,
        )
        sys.stderr.flush()
    return JSONResponse(status_code=exc.status_code, content={"detail": detail})


@app.exception_handler(RequestValidationError)
async def _validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    print(
        f"[HATA 422] {request.method} {request.url.path} -> code=validation_error | {exc.errors()}",
        file=sys.stderr,
        flush=True,
    )
    return JSONResponse(status_code=422, content={"detail": exc.errors()})


@app.exception_handler(Exception)
async def _unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    print(
        f"[HATA 500] {request.method} {request.url.path} -> code=internal_error | {type(exc).__name__}: {exc}",
        file=sys.stderr,
        flush=True,
    )
    traceback.print_exc(file=sys.stderr)
    sys.stderr.flush()
    return JSONResponse(
        status_code=500,
        content={"detail": {"code": "internal_error", "message": f"{type(exc).__name__}: {exc}"}},
    )

app.mount(
    "/static",
    StaticFiles(directory=str(config.FRONTEND_DIR)),
    name="static",
)


def _err(status: int, code: str, message: str = "") -> HTTPException:
    return HTTPException(
        status_code=status,
        detail={"code": code, "message": message or code},
    )


def _save_upload_to_temp(upload: UploadFile) -> Path:
    suffix = Path(upload.filename or "audio.wav").suffix.lower()
    if not suffix or len(suffix) > 10:
        suffix = ".bin"
    dest = config.TEMP_DIR / f"up_{uuid.uuid4().hex}{suffix}"
    with dest.open("wb") as f:
        shutil.copyfileobj(upload.file, f)
    return dest


def _cleanup_paths(paths: list[Path]) -> None:
    for p in paths:
        try:
            if p.exists():
                p.unlink()
        except OSError:
            pass


def _start_preload_thread() -> None:
    def _bg_load() -> None:
        try:
            with engine.ENGINE_LOCK:
                engine.get_engine().ensure_loaded()
        except Exception as exc:
            print(f"[Engine] Yükleme hatası: {exc}", flush=True)

    threading.Thread(target=_bg_load, daemon=True).start()


@app.on_event("startup")
def _startup() -> None:
    settings = config.load_settings()
    config.apply_env_settings(settings)
    hw = hardware.detect()
    try:
        active = hardware.resolve(settings, hw)
    except ValueError:
        active = {"device": "cpu", "dtype": "float32", "low_vram": False, "auto": True}
    print(hardware.format_banner(hw, active), flush=True)

    preload = os.environ.get("STUDIO_PRELOAD", "1").strip()
    if preload == "0":
        return

    is_mock = os.environ.get("STUDIO_ENGINE", "").strip().lower() == "mock"
    if is_mock:
        _start_preload_thread()
        return

    # Never auto-download or preload before the user completes first-run model selection.
    if not settings.get("setup_complete"):
        return
    weights_ok, runtime_ok = models.is_active_model_available(settings)
    if weights_ok and runtime_ok:
        _start_preload_thread()


@app.get("/")
def index() -> FileResponse:
    return FileResponse(str(config.FRONTEND_DIR / "index.html"))


@app.get("/api/status")
def api_status() -> dict[str, Any]:
    eng = engine.get_engine()
    settings = config.load_settings()
    rt = models.runtime_info_for_settings(settings)
    state = eng.state
    err = eng.error
    env_warnings = models.get_env_warnings()

    if eng.kind != "mock" and settings.get("setup_complete") and not rt.get("runtime_available"):
        state = "runtime_missing"
        if not err:
            err = f"{rt.get('name')}: {rt.get('pip_hint')}"

    return {
        "state": state,
        "error": err,
        "engine": eng.kind,
        "model": config.get_model_path(settings),
        "active_model_id": config.get_model_id(settings),
        "active_model_name": rt.get("name") or config.get_model_path(settings),
        "setup_complete": bool(settings.get("setup_complete")),
        "runtime_available": bool(rt.get("runtime_available")),
        "runtime_pkg": rt.get("runtime") or "",
        "pip_hint": rt.get("pip_hint") or "",
        "warnings": env_warnings,
    }


@app.get("/api/presets")
def api_presets() -> dict[str, Any]:
    settings = config.load_settings()
    active_id = config.get_model_id(settings)
    rt = models.runtime_info_for_settings(settings)
    return {
        "presets": presets.list_presets(active_id),
        "active_model_id": active_id or "mid2",
        "active_model_name": rt.get("name") or config.get_model_path(settings),
    }


@app.get("/api/specs")
def api_specs() -> dict[str, Any]:
    settings = config.load_settings()
    hw = hardware.detect()
    try:
        active = hardware.resolve(settings, hw)
    except ValueError:
        active = {"device": "cpu", "dtype": "float32", "low_vram": False, "auto": False}

    model_data = models.list_models(hw, settings)
    active_model_path = config.get_model_path(settings)
    base_arch = None
    if active_model_path and Path(active_model_path).is_dir():
        base_arch = models.read_model_architecture(Path(active_model_path))
    else:
        snap = models.resolve_cached_snapshot_path(active_model_path)
        if snap:
            base_arch = models.read_model_architecture(Path(snap))

    voice_list = voices.list_voices()
    for v in voice_list:
        mpath = v.get("model_path") or ""
        if mpath and Path(mpath).is_dir():
            v["architecture"] = models.read_model_architecture(Path(mpath))
        else:
            v["architecture"] = base_arch

    local_trained = []
    for item in model_data.get("detected_local") or []:
        if item.get("source") == "local_dir":
            copy = dict(item)
            copy["architecture"] = models.read_model_architecture(Path(copy["path"]))
            copy["training_report"] = models.read_training_report(Path(copy["path"]))
            local_trained.append(copy)

    return {
        "profiles": voice_list,
        "local_trained": local_trained,
        "catalog_models": model_data.get("models") or [],
        "presets": presets.list_presets(config.get_model_id(settings)),
        "hardware": hw,
        "active": active,
        "cache_info": model_data.get("cache_info") or {},
    }


@app.get("/api/benchmarks")
def api_get_benchmarks() -> dict[str, Any]:
    return {"items": benchmark.load_benchmarks()}


class BenchmarkRunRequest(BaseModel):
    target_type: str = "model"
    target_id: str
    language: str = "tr"


@app.post("/api/benchmarks/run")
def api_run_benchmark(req: BenchmarkRunRequest) -> dict[str, Any]:
    try:
        return benchmark.run_benchmark(
            target_type=req.target_type,
            target_id=req.target_id,
            language=req.language,
        )
    except KeyError as exc:
        code = str(exc).strip("'") or "model_not_found"
        raise _err(404, code, code) from exc
    except ValueError as exc:
        raise _err(400, str(exc), str(exc)) from exc
    except engine.EngineError as exc:
        raise _err(500, exc.code, exc.message) from exc


@app.get("/api/models")
def api_list_models() -> dict[str, Any]:
    data = models.list_models(hardware.detect(), config.load_settings())
    bmap = benchmark.load_benchmarks()
    for m in data["models"]:
        rec = bmap.get(benchmark.benchmark_key("model", m["id"]))
        m["benchmark"] = benchmark.summarize_benchmark(rec)
    for item in data["detected_local"]:
        if item.get("source") == "local_dir":
            rec = bmap.get(benchmark.benchmark_key("model", item.get("model_id") or ""))
            item["benchmark"] = benchmark.summarize_benchmark(rec)
        elif item.get("model_id"):
            rec = bmap.get(benchmark.benchmark_key("model", item["model_id"]))
            item["benchmark"] = benchmark.summarize_benchmark(rec)
    return data


class ModelDownloadRequest(BaseModel):
    model_id: str
    force: bool = False


@app.post("/api/models/download", status_code=202)
def api_download_model(req: ModelDownloadRequest) -> dict[str, Any]:
    try:
        return models.download_manager.start(req.model_id, force=req.force)
    except KeyError as exc:
        raise _err(404, "model_not_found", "Model not found") from exc
    except RuntimeError as exc:
        raise _err(409, "download_in_progress", "Another download is already running") from exc


@app.post("/api/models/download/cancel")
def api_cancel_download() -> dict[str, Any]:
    return models.download_manager.cancel()


@app.get("/api/models/download/stream")
async def api_download_stream(once: int = Query(default=0)) -> StreamingResponse:
    sub = models.download_manager.subscribe()

    async def _event_gen():
        try:
            last_keepalive = asyncio.get_running_loop().time()
            while True:
                try:
                    ev = sub.get_nowait()
                    payload = json.dumps(ev, ensure_ascii=False)
                    yield f"data: {payload}\n\n"
                    last_keepalive = asyncio.get_running_loop().time()
                    if once:
                        break
                    continue
                except queue.Empty:
                    pass
                now = asyncio.get_running_loop().time()
                if now - last_keepalive >= 15.0:
                    yield ": keepalive\n\n"
                    last_keepalive = now
                await asyncio.sleep(0.1)
        except asyncio.CancelledError:
            pass
        finally:
            models.download_manager.unsubscribe(sub)

    return StreamingResponse(
        _event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


class ModelSelectRequest(BaseModel):
    model_id: str | None = None
    local_path: str | None = None


@app.post("/api/models/select")
def api_select_model(req: ModelSelectRequest) -> dict[str, Any]:
    try:
        selected = models.select_model(model_id=req.model_id, local_path=req.local_path)
    except KeyError as exc:
        raise _err(404, "model_not_found", "Model not found") from exc
    except ValueError as exc:
        raise _err(400, str(exc), str(exc)) from exc

    engine.reset_engine()
    if os.environ.get("STUDIO_PRELOAD", "1").strip() != "0":
        is_mock = os.environ.get("STUDIO_ENGINE", "").strip().lower() == "mock"
        if is_mock or selected.get("runtime_available"):
            _start_preload_thread()

    return {
        "selected": selected,
        "models": models.list_models(hardware.detect(), config.load_settings()),
    }


class AsrSelectRequest(BaseModel):
    repo_id: str | None = None
    model_id: str | None = None


@app.post("/api/models/asr")
def api_select_asr_model(req: AsrSelectRequest) -> dict[str, Any]:
    try:
        res = models.select_asr_model(repo_id=req.repo_id, model_id=req.model_id)
    except ValueError as exc:
        raise _err(400, str(exc), str(exc)) from exc
    return {
        "asr_model": res["asr_model"],
        "asr_model_id": res.get("asr_model_id", ""),
        "selected": res,
        "models": models.list_models(hardware.detect(), config.load_settings()),
    }


@app.get("/api/asr/models")
def api_asr_models() -> dict[str, Any]:
    settings = config.load_settings()
    flags = config.get_feature_flags(settings)
    hw = hardware.detect()
    return {
        "enabled": bool(flags.get("feature_asr_enabled", True)),
        "alignment_enabled": bool(flags.get("feature_asr_alignment", True)),
        "active_asr_model_id": str(settings.get("asr_model_id") or ""),
        "active_asr_model": str(settings.get("asr_model") or ""),
        "models": models.list_asr_models(hw, settings),
        "cached_asr_fallback": models.get_cached_asr_fallback(),
        "download": models.download_manager.snapshot(),
    }


@app.post("/api/asr/select")
def api_asr_select(req: AsrSelectRequest) -> dict[str, Any]:
    try:
        res = models.select_asr_model(repo_id=req.repo_id, model_id=req.model_id)
    except ValueError as exc:
        raise _err(400, str(exc), str(exc)) from exc
    settings = config.load_settings()
    return {
        "selected": res,
        "asr_model": res["asr_model"],
        "asr_model_id": res.get("asr_model_id", ""),
        "models": models.list_asr_models(hardware.detect(), settings),
    }


@app.post("/api/asr/download", status_code=202)
def api_asr_download(req: ModelDownloadRequest) -> dict[str, Any]:
    if models.get_asr_entry(req.model_id) is None:
        raise _err(404, "model_not_found", "ASR model not found")
    try:
        return models.download_manager.start(req.model_id, force=req.force)
    except KeyError as exc:
        raise _err(404, "model_not_found", "ASR model not found") from exc
    except RuntimeError as exc:
        raise _err(409, "download_in_progress", "Another download is already running") from exc


@app.post("/api/asr/transcribe")
def api_asr_transcribe(
    file: UploadFile = File(...),
    language: str | None = Form(None),
    model_id: str | None = Form(None),
) -> dict[str, Any]:
    tmp = _save_upload_to_temp(file)
    try:
        return asr.transcribe_file(tmp, language=language, model_id=model_id)
    except asr.AsrError as exc:
        status = 403 if exc.code == "feature_disabled" else (400 if exc.code in ("audio_unreadable", "audio_too_short") else 500)
        raise _err(status, exc.code, exc.message) from exc
    finally:
        _cleanup_paths([tmp])


class OpenFolderRequest(BaseModel):
    path: str


@app.post("/api/models/open-folder")
def api_open_model_folder(req: OpenFolderRequest) -> dict[str, Any]:
    target = models.is_allowed_model_folder(req.path)
    if target is None:
        raise _err(400, "invalid_model_dir", "Model folder not allowed or missing")
    try:
        sys_name = platform.system()
        if sys_name == "Windows":
            os.startfile(str(target))  # type: ignore[attr-defined]
        elif sys_name == "Darwin":
            subprocess.Popen(["open", str(target)])
        else:
            subprocess.Popen(["xdg-open", str(target)])
        return {"opened": True, "path": str(target)}
    except Exception:
        return {"opened": False, "path": str(target)}


class ModelDeleteRequest(BaseModel):
    model_id: str | None = None
    repo_id: str | None = None


@app.post("/api/models/delete")
def api_delete_model(req: ModelDeleteRequest) -> dict[str, Any]:
    try:
        res = models.delete_cached_model(model_id=req.model_id, repo_id=req.repo_id)
    except KeyError as exc:
        raise _err(404, "model_not_found", "Model not found in cache") from exc
    except RuntimeError as exc:
        raise _err(409, "download_in_progress", "Cannot delete while downloading") from exc
    except PermissionError as exc:
        raise _err(403, str(exc), str(exc)) from exc
    except OSError as exc:
        raise _err(500, "engine_error", str(exc)) from exc

    if res.get("active_reset"):
        engine.reset_engine()

    return {
        "deleted": res["deleted"],
        "freed_bytes": res["freed_bytes"],
        "freed_human": res["freed_human"],
        "models": models.list_models(hardware.detect(), config.load_settings()),
    }


@app.get("/api/system")
def api_system() -> dict[str, Any]:
    settings = config.load_settings()
    hw = hardware.detect()
    try:
        active = hardware.resolve(settings, hw)
    except ValueError:
        active = {"device": "cpu", "dtype": "float32", "low_vram": False, "auto": False}
    _repos, hf_bytes = models.scan_hf_cache()
    rt = models.runtime_info_for_settings(settings)
    return {
        "hardware": hw,
        "active": active,
        "settings": config.public_settings(settings),
        "feature_flags": config.get_feature_flags(settings),
        "asr_models": models.list_asr_models(hw, settings),
        "active_model": {
            "id": config.get_model_id(settings),
            "name": rt.get("name") or config.get_model_path(settings),
            "path": config.get_model_path(settings),
            "runtime": rt.get("runtime"),
            "runtime_available": rt.get("runtime_available"),
        },
        "hf_cache": {
            "path": str(models.hf_cache_dir()),
            "size": storage.human_size(hf_bytes),
        },
        "catalog_scores": [
            {
                "id": m["id"],
                "tier": m["tier"],
                "name": m["name"],
                "scores": dict(m["scores"]),
                "specs": dict(m["specs"]),
            }
            for m in models.MODEL_CATALOG
        ],
        "sizes": {
            "temp": storage.human_size(storage.dir_size(config.TEMP_DIR)),
            "voices": storage.human_size(
                storage.dir_size(config.VOICES_DIR) + storage.dir_size(config.PROFILES_DIR)
            ),
            "outputs": storage.human_size(storage.dir_size(config.OUTPUTS_DIR)),
        },
    }


@app.get("/api/settings")
def api_get_settings() -> dict[str, Any]:
    return config.public_settings(config.load_settings())


def _save_settings_impl(payload: dict[str, Any]) -> dict[str, Any]:
    old = config.load_settings()
    try:
        cleaned = config.validate_settings(
            {k: payload[k] for k in config.DEFAULT_SETTINGS if k in payload}
        )
    except ValueError as exc:
        raise _err(400, "invalid_setting", str(exc)) from exc

    merged = dict(old)
    merged.update(cleaned)

    hw = hardware.detect()
    try:
        hardware.resolve(merged, hw)
    except ValueError as exc:
        raise _err(400, "device_unavailable", str(exc)) from exc

    saved = config.save_settings(cleaned)
    # Apply or clear runtime env vars immediately
    if "hf_token" in cleaned and not cleaned["hf_token"] and not (saved.get("hf_tokens") or []):
        os.environ.pop("HF_TOKEN", None)
    if "hf_hub_cache" in cleaned and not cleaned["hf_hub_cache"]:
        os.environ.pop("HF_HUB_CACHE", None)
    if "disable_symlinks_warning" in cleaned and not cleaned["disable_symlinks_warning"]:
        os.environ.pop("HF_HUB_DISABLE_SYMLINKS_WARNING", None)
    config.apply_env_settings(saved)

    if (
        saved.get("device") != old.get("device")
        or saved.get("vram_mode") != old.get("vram_mode")
        or saved.get("model") != old.get("model")
        or saved.get("model_id") != old.get("model_id")
    ):
        engine.reset_engine()
    return config.public_settings(saved)


@app.put("/api/settings")
def api_put_settings(payload: dict[str, Any]) -> dict[str, Any]:
    return _save_settings_impl(payload)


@app.post("/api/settings")
def api_post_settings(payload: dict[str, Any]) -> dict[str, Any]:
    return _save_settings_impl(payload)


class HfTokenCreateRequest(BaseModel):
    token: str
    label: str | None = None


@app.post("/api/settings/hf-tokens", status_code=201)
def api_add_hf_token(req: HfTokenCreateRequest) -> dict[str, Any]:
    tok = (req.token or "").strip()
    if not tok:
        raise _err(400, "invalid_setting", "Token is required")
    cur = config.load_settings()
    tokens = list(cur.get("hf_tokens") or [])
    # Migrate legacy single hf_token into the list first so it isn't lost
    legacy = str(cur.get("hf_token") or "").strip()
    if legacy and not any(str(t.get("token") or "").strip() == legacy for t in tokens):
        tokens.append(
            {
                "id": f"tok_{uuid.uuid4().hex[:8]}",
                "label": "Default",
                "token": legacy,
                "created": datetime.utcnow().isoformat() + "Z",
            }
        )
    lbl = (req.label or "").strip()[:60] or f"Token {len(tokens) + 1}"
    existing = next((t for t in tokens if str(t.get("token") or "").strip() == tok), None)
    if existing is not None:
        existing["label"] = lbl
        active_id = existing["id"]
    else:
        active_id = f"tok_{uuid.uuid4().hex[:8]}"
        tokens.append(
            {
                "id": active_id,
                "label": lbl,
                "token": tok,
                "created": datetime.utcnow().isoformat() + "Z",
            }
        )
    saved = config.save_settings(
        {
            "hf_tokens": tokens,
            "active_hf_token_id": active_id,
            "hf_token": tok,
        }
    )
    os.environ["HF_TOKEN"] = tok
    config.apply_env_settings(saved)
    return config.public_settings(saved)


@app.post("/api/settings/hf-tokens/{token_id}/activate")
def api_activate_hf_token(token_id: str) -> dict[str, Any]:
    cur = config.load_settings()
    tokens = list(cur.get("hf_tokens") or [])
    match = next((t for t in tokens if str(t.get("id") or "") == token_id), None)
    if match is None:
        raise _err(404, "file_not_found", "Token not found")
    tok = str(match.get("token") or "").strip()
    saved = config.save_settings(
        {
            "active_hf_token_id": token_id,
            "hf_token": tok,
        }
    )
    os.environ["HF_TOKEN"] = tok
    config.apply_env_settings(saved)
    return config.public_settings(saved)


@app.delete("/api/settings/hf-tokens/{token_id}")
def api_delete_hf_token(token_id: str) -> dict[str, Any]:
    cur = config.load_settings()
    tokens = list(cur.get("hf_tokens") or [])
    remaining = [t for t in tokens if str(t.get("id") or "") != token_id]
    if len(remaining) == len(tokens):
        raise _err(404, "file_not_found", "Token not found")
    active_id = str(cur.get("active_hf_token_id") or "")
    if active_id == token_id or not any(str(t.get("id") or "") == active_id for t in remaining):
        active_id = str(remaining[0]["id"]) if remaining else ""
    next_tok = ""
    if active_id:
        m = next((t for t in remaining if str(t.get("id") or "") == active_id), None)
        if m is not None:
            next_tok = str(m.get("token") or "").strip()
    saved = config.save_settings(
        {
            "hf_tokens": remaining,
            "active_hf_token_id": active_id,
            "hf_token": next_tok,
        }
    )
    if next_tok:
        os.environ["HF_TOKEN"] = next_tok
    else:
        os.environ.pop("HF_TOKEN", None)
    config.apply_env_settings(saved)
    return config.public_settings(saved)


@app.post("/api/cache/clear")
def api_cache_clear() -> dict[str, Any]:
    before = storage.dir_size(config.TEMP_DIR)
    for entry in config.TEMP_DIR.iterdir():
        if entry.name == ".gitkeep":
            continue
        try:
            if entry.is_dir():
                shutil.rmtree(entry, ignore_errors=True)
            else:
                entry.unlink()
        except OSError:
            pass
    after = storage.dir_size(config.TEMP_DIR)
    freed = max(0, before - after)
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    return {
        "freed_bytes": freed,
        "freed_human": storage.human_size(freed),
    }


class ModelImportRequest(BaseModel):
    path: str
    name: str | None = None
    add_as_profile: bool = True
    language: str = "tr"
    gender: str = "male"


@app.post("/api/models/import")
def api_import_model(req: ModelImportRequest) -> dict[str, Any]:
    try:
        model_info = models.register_custom_model(req.path, name=req.name)
    except ValueError as exc:
        raise _err(400, "invalid_model_dir", "Valid model folder with config.json and weights required") from exc

    profile = None
    if req.add_as_profile:
        try:
            profile = voices.create_from_model(
                model_path=model_info["path"],
                name=model_info["name"],
                language=req.language,
                gender=req.gender,
            )
        except ValueError as exc:
            raise _err(400, "invalid_model_dir", str(exc)) from exc

    return {
        "model": model_info,
        "profile": profile,
        "models": models.list_models(hardware.detect(), config.load_settings()),
    }


@app.post("/api/analyze")
def api_analyze(file: UploadFile = File(...)) -> dict[str, Any]:
    tmp = _save_upload_to_temp(file)
    try:
        return audio.analyze_file(tmp)
    except audio.AudioError as exc:
        raise _err(400, exc.code, exc.message) from exc
    finally:
        _cleanup_paths([tmp])


class VoiceFromModelRequest(BaseModel):
    model_path: str
    name: str | None = None
    language: str = "tr"
    gender: str = "male"


@app.post("/api/voices/from-model", status_code=201)
def api_create_voice_from_model(req: VoiceFromModelRequest) -> dict[str, Any]:
    try:
        return voices.create_from_model(
            model_path=req.model_path,
            name=req.name,
            language=req.language,
            gender=req.gender,
        )
    except ValueError as exc:
        raise _err(400, "invalid_model_dir", "Valid model folder with config.json and weights required") from exc


@app.get("/api/voices")
def api_list_voices() -> list[dict[str, Any]]:
    items = voices.list_voices()
    bmap = benchmark.load_benchmarks()
    for v in items:
        rec = bmap.get(benchmark.benchmark_key("voice", v["id"]))
        v["benchmark"] = benchmark.summarize_benchmark(rec)
    return items


@app.post("/api/voices", status_code=201)
def api_create_voice(
    name: str = Form(...),
    files: list[UploadFile] = File(...),
    language: str = Form("tr"),
    gender: str = Form("male"),
    ref_text: str | None = Form(None),
    transcript_confirmed: str | None = Form(None),
) -> dict[str, Any]:
    if not name or not name.strip():
        raise _err(400, "name_required", "Name is required")
    if not files:
        raise _err(400, "no_audio", "At least one audio file is required")
    confirmed_val: bool | None = None
    if transcript_confirmed is not None and transcript_confirmed != "":
        confirmed_val = transcript_confirmed.strip().lower() in ("1", "true", "yes", "on")
    tmps: list[Path] = []
    try:
        for f in files:
            tmps.append(_save_upload_to_temp(f))
        return voices.create_voice(
            name=name,
            file_paths=tmps,
            language=language,
            gender=gender,
            ref_text=ref_text,
            transcript_confirmed=confirmed_val,
        )
    except PermissionError as exc:
        raise _err(403, str(exc), str(exc)) from exc
    except ValueError as exc:
        raise _err(400, str(exc), str(exc)) from exc
    except audio.AudioError as exc:
        raise _err(400, exc.code, exc.message) from exc
    except engine.EngineError as exc:
        raise _err(500, exc.code, exc.message) from exc
    finally:
        _cleanup_paths(tmps)


@app.get("/api/voices/{voice_id}")
def api_get_voice(voice_id: str) -> dict[str, Any]:
    try:
        _vd, meta = voices.get_voice(voice_id)
        return meta
    except KeyError as exc:
        raise _err(404, "voice_not_found", "Voice profile not found") from exc


@app.get("/api/voices/{voice_id}/reference")
def api_get_voice_reference(voice_id: str) -> FileResponse:
    try:
        ref = voices.get_reference_path(voice_id)
    except KeyError as exc:
        raise _err(404, "voice_not_found", "Reference not found") from exc
    return FileResponse(str(ref), media_type="audio/wav")


@app.delete("/api/voices/{voice_id}")
def api_delete_voice(voice_id: str) -> dict[str, Any]:
    try:
        voices.delete_voice(voice_id)
    except KeyError as exc:
        raise _err(404, "voice_not_found", "Voice profile not found") from exc
    return {"deleted": voice_id}


@app.post("/api/voices/{voice_id}/enhance")
def api_enhance_voice(
    voice_id: str,
    files: list[UploadFile] = File(...),
    ref_text: str | None = Form(None),
    transcript_confirmed: str | None = Form(None),
) -> dict[str, Any]:
    if not files:
        raise _err(400, "no_audio", "At least one audio file is required")
    confirmed_val: bool | None = None
    if transcript_confirmed is not None and transcript_confirmed != "":
        confirmed_val = transcript_confirmed.strip().lower() in ("1", "true", "yes", "on")
    tmps: list[Path] = []
    try:
        for f in files:
            tmps.append(_save_upload_to_temp(f))
        return voices.enhance_voice(
            voice_id=voice_id,
            file_paths=tmps,
            ref_text=ref_text,
            transcript_confirmed=confirmed_val,
        )
    except KeyError as exc:
        raise _err(404, "voice_not_found", "Voice profile not found") from exc
    except ValueError as exc:
        raise _err(400, str(exc), str(exc)) from exc
    except audio.AudioError as exc:
        raise _err(400, exc.code, exc.message) from exc
    except engine.EngineError as exc:
        raise _err(500, exc.code, exc.message) from exc
    finally:
        _cleanup_paths(tmps)


class GenerateRequest(BaseModel):
    text: str
    voice_id: str
    language: str = "tr"
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    format: str | None = None


@app.post("/api/generate")
def api_generate(req: GenerateRequest) -> dict[str, Any]:
    if not req.text or not req.text.strip():
        raise _err(400, "text_required", "Text is required")

    voice_dir: Path | None = None
    instruct: str | None = None
    model_override: str | None = None
    preset_obj: dict[str, Any] | None = None
    display_name = req.voice_id
    settings = config.load_settings()

    if presets.is_preset_id(req.voice_id):
        active_mid = config.get_model_id(settings)
        preset = presets.get_preset(req.voice_id, model_id=active_mid)
        if preset is None:
            raise _err(404, "voice_not_found", "Preset voice not found")
        preset_obj = preset
        instruct = preset["instruct"]
        display_name = preset["name"]
        # Ensure OmniVoice named presets don't run on a fine-tuned local checkpoint,
        # while preset:auto respects the active local model if the user selected it.
        configured = config.get_model_path(settings)
        if Path(configured).is_dir() and req.voice_id != "preset:auto":
            model_override = config.DEFAULT_SETTINGS["model"]
    else:
        try:
            vd, meta = voices.get_voice(req.voice_id)
        except KeyError as exc:
            raise _err(404, "voice_not_found", "Voice profile not found") from exc
        voice_dir = vd
        model_override = meta.get("model_path") or None
        display_name = meta.get("name") or req.voice_id
        # Backend-only hidden anchor fallback (never exposed in API response).
        instruct = voices.get_internal_anchor_instruct(req.voice_id)

    lang = (req.language or "tr").strip().lower()
    if lang not in ("tr", "en", "de"):
        lang = "tr"

    out_fmt = (req.format or settings.get("output_format") or "wav").strip().lower()
    if out_fmt not in ("wav", "mp3"):
        out_fmt = "wav"

    try:
        wav, sr, segments, pipeline_report = engine.render(
            text=req.text,
            voice_dir=voice_dir,
            language=lang,
            speed=float(req.speed),
            temperature=float(req.temperature),
            model_override=model_override,
            instruct=instruct,
            preset=preset_obj,
            return_report=True,
        )
    except engine.EngineError as exc:
        status = 400 if exc.code == "text_required" else 500
        raise _err(status, exc.code, exc.message) from exc

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    vslug = voices.slugify(display_name)
    stem = f"{stamp}_{vslug}_{uuid.uuid4().hex[:4]}"
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    warning: str | None = None

    if out_fmt == "mp3":
        tmp_wav = config.TEMP_DIR / f"{stem}.wav"
        mp3_path = config.OUTPUTS_DIR / f"{stem}.mp3"
        try:
            audio.save_wav(tmp_wav, wav, sr)
            if audio.encode_mp3(tmp_wav, mp3_path):
                final_name = mp3_path.name
            else:
                wav_path = config.OUTPUTS_DIR / f"{stem}.wav"
                shutil.move(str(tmp_wav), str(wav_path))
                final_name = wav_path.name
                warning = "mp3_unavailable"
        finally:
            _cleanup_paths([tmp_wav])
    else:
        wav_path = config.OUTPUTS_DIR / f"{stem}.wav"
        audio.save_wav(wav_path, wav, sr)
        final_name = wav_path.name

    qname = quote(final_name)
    resp: dict[str, Any] = {
        "file": final_name,
        "url": f"/api/outputs/{qname}",
        "download_url": f"/api/outputs/{qname}?download=1",
        "duration": round(len(wav) / float(sr), 2),
        "sample_rate": sr,
        "segments": segments,
        "pipeline": pipeline_report,
        "storage": storage.stats(),
    }
    if warning:
        resp["warning"] = warning
    return resp


@app.get("/api/storage")
def api_storage() -> dict[str, Any]:
    return storage.stats()


@app.get("/api/outputs/{filename}")
def api_get_output(
    filename: str,
    download: int = Query(default=0),
) -> FileResponse:
    p, err = storage.safe_output_path(filename)
    if err == "invalid_filename":
        raise _err(400, "invalid_filename", "Invalid filename")
    if err or p is None:
        raise _err(404, "file_not_found", "File not found")
    media_type = "audio/mpeg" if p.suffix.lower() == ".mp3" else "audio/wav"
    headers = {}
    if download:
        headers["Content-Disposition"] = f'attachment; filename="{p.name}"'
    return FileResponse(str(p), media_type=media_type, headers=headers)


@app.delete("/api/outputs")
def api_delete_all_outputs() -> dict[str, Any]:
    return storage.delete_all()


@app.delete("/api/outputs/{filename}")
def api_delete_output(filename: str) -> dict[str, Any]:
    st, err = storage.delete_one(filename)
    if err == "invalid_filename":
        raise _err(400, "invalid_filename", "Invalid filename")
    if err or st is None:
        raise _err(404, "file_not_found", "File not found")
    return st


@app.post("/api/storage/open")
def api_storage_open() -> dict[str, Any]:
    target = str(config.OUTPUTS_DIR.resolve())
    try:
        sys_name = platform.system()
        if sys_name == "Windows":
            os.startfile(target)  # type: ignore[attr-defined]
        elif sys_name == "Darwin":
            subprocess.Popen(["open", target])
        else:
            subprocess.Popen(["xdg-open", target])
        return {"opened": True, "path": target}
    except Exception:
        return {"opened": False, "path": target}
