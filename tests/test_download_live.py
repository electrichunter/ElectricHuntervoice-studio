from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def stop_proc(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=8)
    except Exception:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        else:
            proc.kill()


def main() -> int:
    data_dir = Path(tempfile.mkdtemp(prefix="ss_dl_data_"))
    tmp_cache = Path(tempfile.mkdtemp(prefix="ss_dl_hf_cache_"))
    log_path = data_dir / "server.log"

    port = find_free_port()
    base = f"http://127.0.0.1:{port}"
    env = os.environ.copy()
    env["STUDIO_DATA_DIR"] = str(data_dir)
    env["HF_HUB_CACHE"] = str(tmp_cache)
    env["STUDIO_PORT"] = str(port)
    env["STUDIO_NO_BROWSER"] = "1"
    env["STUDIO_PRELOAD"] = "0"
    env["PYTHONUTF8"] = "1"

    log_file = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, str(ROOT / "run.py")],
        cwd=str(ROOT),
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )

    try:
        with httpx.Client(timeout=30.0) as client:
            for _ in range(40):
                try:
                    if client.get(f"{base}/api/status").status_code == 200:
                        break
                except httpx.ConnectError:
                    time.sleep(0.25)

            # Confirm fresh temp cache sees lite as not_downloaded
            m = client.get(f"{base}/api/models").json()
            lite = next(x for x in m["models"] if x["id"] == "lite")
            assert lite["status"] == "not_downloaded", lite["status"]

            # Start REAL Hugging Face download of lite (myshell-ai/OpenVoiceV2) into temp cache
            r = client.post(f"{base}/api/models/download", json={"model_id": "lite"})
            assert r.status_code == 202, r.text

            saw_progress = False
            saw_bytes = False
            last_ev = None
            deadline = time.time() + 45.0
            with client.stream("GET", f"{base}/api/models/download/stream") as sr_resp:
                assert sr_resp.status_code == 200
                assert "text/event-stream" in sr_resp.headers.get("content-type", "")
                for line in sr_resp.iter_lines():
                    if time.time() > deadline:
                        break
                    if not line.startswith("data: "):
                        continue
                    ev = json.loads(line[len("data: "):])
                    last_ev = ev
                    if ev["files_total"] > 0 and ev["total_bytes"] > 0:
                        saw_progress = True
                    if ev["transferred_bytes"] > 0 and ev["percent"] > 0:
                        saw_bytes = True
                        print(
                            f"[SSE] state={ev['state']} files={ev['files_done']}/{ev['files_total']} "
                            f"pct={ev['percent']}% {ev['transferred_human']}/{ev['total_human']} "
                            f"speed={ev['speed_mbps']} MB/s file={ev['current_file']}"
                        )
                        if ev["state"] == "done":
                            break
                        # Cancel right after confirming real live byte telemetry!
                        cr = client.post(f"{base}/api/models/download/cancel")
                        assert cr.status_code == 200
                        c_snap = cr.json()
                        print(f"[INFO] Cancelled state={c_snap['state']}")
                        break
                    if ev["state"] in ("error", "cancelled", "done"):
                        break

            assert saw_progress, f"Did not see repo metadata in SSE: {last_ev}"
            assert saw_bytes, f"Did not see real byte progress in SSE: {last_ev}"

            # Confirm final state is either cancelled or done (if tiny repo finished fast)
            time.sleep(0.5)
            final_snap = client.get(f"{base}/api/models").json()["download"]
            assert final_snap["state"] in ("cancelled", "done"), final_snap
            print(f"[PASS] test_download_live final_state={final_snap['state']}")
            return 0
    finally:
        stop_proc(proc)
        log_file.close()
        shutil.rmtree(data_dir, ignore_errors=True)
        shutil.rmtree(tmp_cache, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
