from __future__ import annotations

import os
import socket
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import config, hardware


def _find_free_port(start: int = 7860, end: int = 7899) -> int:
    env_port = os.environ.get("STUDIO_PORT", "").strip()
    if env_port:
        try:
            return int(env_port)
        except ValueError:
            pass
    for port in range(start, end + 1):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _open_when_ready(url: str) -> None:
    status_url = f"{url}/api/status"
    deadline = time.time() + 60.0
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(status_url, timeout=1.5) as resp:
                if resp.status == 200:
                    webbrowser.open(url)
                    return
        except Exception:
            time.sleep(0.3)


def main() -> None:
    settings = config.load_settings()
    config.apply_env_settings(settings)
    hw = hardware.detect()
    try:
        active = hardware.resolve(settings, hw)
    except ValueError:
        active = {"device": "cpu", "dtype": "float32", "low_vram": False, "auto": True}
    print(hardware.format_banner(hw, active), flush=True)

    port = _find_free_port()
    url = f"http://127.0.0.1:{port}"
    print(f"EHvoice (Beta): {url}", flush=True)

    if os.environ.get("STUDIO_NO_BROWSER", "").strip() != "1":
        threading.Thread(target=_open_when_ready, args=(url,), daemon=True).start()

    import uvicorn

    uvicorn.run(
        "backend.server:app",
        host="127.0.0.1",
        port=port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
