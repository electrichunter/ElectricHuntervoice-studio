from __future__ import annotations

import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

from backend.config import OUTPUTS_DIR

_SAFE_NAME_RE = re.compile(r"^[\w\-. ]+\.(wav|mp3)$", re.IGNORECASE)


def human_size(num_bytes: int) -> str:
    b = max(0, int(num_bytes))
    if b == 0:
        return "0 MB"
    gb = 1024**3
    mb = 1024**2
    if b >= gb:
        return f"{b / gb:.2f} GB"
    val = b / mb
    if val < 10:
        return f"{val:.2f} MB"
    if val < 100:
        return f"{val:.1f} MB"
    return f"{val:.0f} MB"


def dir_size(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            if name == ".gitkeep":
                continue
            fp = Path(root) / name
            try:
                total += fp.stat().st_size
            except OSError:
                pass
    return total


def stats() -> dict[str, Any]:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    total_bytes = dir_size(OUTPUTS_DIR)

    files: list[dict[str, Any]] = []
    for entry in OUTPUTS_DIR.iterdir():
        if not entry.is_file():
            continue
        if entry.name == ".gitkeep":
            continue
        if entry.suffix.lower() not in (".wav", ".mp3"):
            continue
        try:
            st = entry.stat()
        except OSError:
            continue
        qname = quote(entry.name)
        created = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat()
        files.append(
            {
                "name": entry.name,
                "size": st.st_size,
                "human": human_size(st.st_size),
                "created": created,
                "mtime": st.st_mtime,
                "url": f"/api/outputs/{qname}",
                "download_url": f"/api/outputs/{qname}?download=1",
            }
        )

    files.sort(key=lambda x: x["mtime"], reverse=True)
    for f in files:
        f.pop("mtime", None)

    return {
        "path": str(OUTPUTS_DIR.resolve()),
        "relative": "outputs/",
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024**2), 2),
        "total_gb": round(total_bytes / (1024**3), 4),
        "human": human_size(total_bytes),
        "count": len(files),
        "files": files,
    }


def safe_output_path(name: str) -> tuple[Path | None, str | None]:
    if not name or os.path.basename(name) != name or ".." in name:
        return None, "invalid_filename"
    if not _SAFE_NAME_RE.match(name):
        return None, "invalid_filename"
    root = OUTPUTS_DIR.resolve()
    cand = (root / name).resolve()
    try:
        cand.relative_to(root)
    except ValueError:
        return None, "invalid_filename"
    if not cand.is_file():
        return None, "file_not_found"
    return cand, None


def delete_one(name: str) -> tuple[dict[str, Any] | None, str | None]:
    p, err = safe_output_path(name)
    if err or p is None:
        return None, err or "invalid_filename"
    try:
        p.unlink()
    except OSError:
        return None, "file_not_found"
    return stats(), None


def delete_all() -> dict[str, Any]:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    for entry in OUTPUTS_DIR.iterdir():
        if entry.name == ".gitkeep":
            continue
        try:
            if entry.is_dir():
                shutil.rmtree(entry, ignore_errors=True)
            else:
                entry.unlink()
        except OSError:
            pass
    return stats()
