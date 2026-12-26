from __future__ import annotations

import platform
from typing import Any

import psutil


def detect() -> dict[str, Any]:
    cuda = False
    gpu_name = ""
    vram_total_gb = 0.0
    vram_free_gb = 0.0
    mps = False
    torch_version = ""

    try:
        import torch

        torch_version = str(torch.__version__)
        if torch.cuda.is_available():
            cuda = True
            gpu_name = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            vram_total_gb = round(props.total_memory / (1024**3), 2)
            try:
                free_b, _total_b = torch.cuda.mem_get_info(0)
                vram_free_gb = round(free_b / (1024**3), 2)
            except Exception:
                vram_free_gb = vram_total_gb
        try:
            mps = bool(
                hasattr(torch.backends, "mps")
                and torch.backends.mps.is_available()
            )
        except Exception:
            mps = False
    except Exception:
        pass

    vm = psutil.virtual_memory()
    cpu_name = platform.processor() or platform.machine() or "CPU"
    cpu_cores = psutil.cpu_count(logical=True) or 1

    return {
        "cuda": cuda,
        "gpu_name": gpu_name,
        "vram_total_gb": vram_total_gb,
        "vram_free_gb": vram_free_gb,
        "mps": mps,
        "cpu_name": cpu_name,
        "cpu_cores": int(cpu_cores),
        "ram_total_gb": round(vm.total / (1024**3), 2),
        "ram_available_gb": round(vm.available / (1024**3), 2),
        "torch_version": torch_version,
        "os": f"{platform.system()} {platform.release()}",
    }


def resolve(settings: dict[str, Any], hw: dict[str, Any]) -> dict[str, Any]:
    req_device = str(settings.get("device", "auto")).lower()
    vram_mode = str(settings.get("vram_mode", "auto")).lower()

    if req_device == "auto":
        if hw.get("cuda"):
            device = "cuda"
        elif hw.get("mps"):
            device = "mps"
        else:
            device = "cpu"
        auto_device = True
    else:
        auto_device = False
        if req_device == "cuda" and not hw.get("cuda"):
            raise ValueError("device_unavailable")
        if req_device == "mps" and not hw.get("mps"):
            raise ValueError("device_unavailable")
        if req_device not in ("cuda", "mps", "cpu"):
            raise ValueError("device_unavailable")
        device = req_device

    if device == "cuda":
        dtype = "float16"
        vram = float(hw.get("vram_total_gb") or 0.0)
        auto_vram = vram_mode == "auto"
        low_vram = (vram_mode == "low") or (auto_vram and vram <= 6.0)
    elif device == "mps":
        dtype = "float32"
        auto_vram = vram_mode == "auto"
        low_vram = vram_mode == "low"
    else:
        dtype = "float32"
        auto_vram = vram_mode == "auto"
        low_vram = False

    return {
        "device": device,
        "dtype": dtype,
        "low_vram": bool(low_vram),
        "auto": auto_device,
        "auto_vram": auto_vram,
    }


def format_banner(hw: dict[str, Any], active: dict[str, Any]) -> str:
    dev = active["device"].upper()
    parts = [dev]
    if active["device"] == "cuda" and hw.get("gpu_name"):
        parts.append(hw["gpu_name"])
        parts.append(f"{float(hw.get('vram_total_gb') or 0):.1f} GB")
    elif active["device"] == "mps":
        parts.append("Apple Metal")
    else:
        parts.append(hw.get("cpu_name") or "CPU")
    parts.append(active["dtype"])
    if active.get("low_vram"):
        parts.append("low_vram")
    return "[Donanım] " + " · ".join(parts)
