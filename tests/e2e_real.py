from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import audio

SOURCE_WAV = ROOT.parent / "Uzun 04 · Sana Daha Fazla Aldırmanın 4 Yolu (Fark Etmiyorsun).wav"
SCRATCH_DIR = Path(r"C:\Users\ouysa\.gemini\antigravity\brain\72ae62a6-c7cd-46d4-b0ff-e5c43d782f25\scratch")


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def cut_segment(src: Path, dest: Path, start_s: float, end_s: float) -> Path:
    info = sf.info(str(src))
    start_f = int(round(start_s * info.samplerate))
    frames = int(round((end_s - start_s) * info.samplerate))
    data, sr = sf.read(str(src), start=start_f, frames=frames, dtype="float32")
    sf.write(str(dest), data, sr, subtype="PCM_16")
    return dest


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
    assert SOURCE_WAV.is_file(), f"Missing source wav: {SOURCE_WAV}"
    data_dir = Path(tempfile.mkdtemp(prefix="ss_e2e_"))
    tmp_dir = Path(tempfile.mkdtemp(prefix="ss_e2e_src_"))
    log_path = tmp_dir / "server.log"
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)

    port = find_free_port()
    base = f"http://127.0.0.1:{port}"
    env = os.environ.copy()
    env["STUDIO_DATA_DIR"] = str(data_dir)
    env["STUDIO_PORT"] = str(port)
    env["STUDIO_NO_BROWSER"] = "1"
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
        t0 = time.time()
        ready = False
        with httpx.Client(timeout=180.0) as client:
            # Wait for server HTTP first (V3 does not auto-preload before setup_complete)
            for _ in range(60):
                if proc.poll() is not None:
                    raise RuntimeError(f"Server exited early; see {log_path}")
                try:
                    if client.get(f"{base}/api/status").status_code == 200:
                        break
                except httpx.ConnectError:
                    time.sleep(0.5)

            # Select cached OmniVoice (mid2) explicitly
            sel = client.post(f"{base}/api/models/select", json={"model_id": "mid2"})
            assert sel.status_code == 200, sel.text
            print(f"[INFO] Selected model: {sel.json()['selected']['name']}")

            deadline = time.time() + 300.0
            while time.time() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"Server exited early; see {log_path}")
                try:
                    r = client.get(f"{base}/api/status")
                    if r.status_code == 200:
                        st = r.json()
                        if st["state"] == "ready":
                            ready = True
                            break
                        if st["state"] == "error":
                            raise RuntimeError(f"Engine error: {st['error']}")
                except httpx.ConnectError:
                    pass
                time.sleep(1.0)
            assert ready, "Engine did not reach ready state in 300s"
            print(f"[INFO] Engine ready in {time.time() - t0:.1f}s")

            p1 = cut_segment(SOURCE_WAV, tmp_dir / "part1.wav", 30.0, 38.0)
            p2 = cut_segment(SOURCE_WAV, tmp_dir / "part2.wav", 60.0, 66.0)

            t1 = time.time()
            with p1.open("rb") as f1:
                r = client.post(
                    f"{base}/api/voices",
                    data={"name": "Ömer E2E", "language": "tr"},
                    files=[("files", ("part1.wav", f1, "audio/wav"))],
                )
            assert r.status_code == 201, r.text
            prof = r.json()
            vid = prof["id"]
            print(f"[INFO] Created voice {vid} in {time.time() - t1:.1f}s quality={prof['quality']}")

            t2 = time.time()
            with p2.open("rb") as f2:
                r = client.post(
                    f"{base}/api/voices/{vid}/enhance",
                    files=[("files", ("part2.wav", f2, "audio/wav"))],
                )
            assert r.status_code == 200, r.text
            enh = r.json()
            assert enh["sample_count"] == 2 and enh["version"] == prof["version"] + 1
            print(
                f"[INFO] Enhanced voice in {time.time() - t2:.1f}s "
                f"v{prof['version']}->v{enh['version']} "
                f"before={enh['before']['label']}({enh['before']['score']}) "
                f"after={enh['after']['label']}({enh['after']['score']})"
            )

            t3 = time.time()
            r = client.post(
                f"{base}/api/generate",
                json={
                    "text": "Merhaba, bu bir deneme. [bekle: 1.5s] Duraklama tam bir buçuk saniye.",
                    "voice_id": vid,
                    "language": "tr",
                    "speed": 1.0,
                    "temperature": 0.0,
                    "format": "wav",
                },
            )
            assert r.status_code == 200, r.text
            gen = r.json()
            out_wav = data_dir / "outputs" / gen["file"]
            assert out_wav.is_file()
            wav_data, sr = sf.read(str(out_wav), dtype="float32")
            dur = len(wav_data) / float(sr)
            runs = sorted(audio.zero_run_lengths(wav_data, eps=0.0), reverse=True)
            longest = runs[0] if runs else 0
            print(
                f"[INFO] Generated WAV in {time.time() - t3:.1f}s "
                f"dur={dur:.2f}s sr={sr} longest_zero_run={longest} samples ({longest / sr:.4f}s)"
            )
            assert dur > 3.0, dur
            assert 36000 <= longest <= 36240, f"expected [36000, 36240], got {longest}"

            # Copy evidence wav before cleanup
            shutil.copy2(out_wav, SCRATCH_DIR / "e2e_pause_test.wav")

            # Generate MP3
            t4 = time.time()
            r = client.post(
                f"{base}/api/generate",
                json={
                    "text": "Kısa MP3 denemesi.",
                    "voice_id": vid,
                    "language": "tr",
                    "format": "mp3",
                },
            )
            assert r.status_code == 200, r.text
            gen_mp3 = r.json()
            assert gen_mp3["file"].endswith(".mp3"), gen_mp3
            print(f"[INFO] Generated MP3 in {time.time() - t4:.1f}s file={gen_mp3['file']}")

            # Verify storage
            st = client.get(f"{base}/api/storage").json()
            actual = sum(
                f.stat().st_size for f in (data_dir / "outputs").iterdir() if f.is_file() and f.name != ".gitkeep"
            )
            assert st["total_bytes"] == actual and st["count"] == 2
            print(f"[INFO] Storage: {st['human']} ({st['total_bytes']} bytes) count={st['count']}")

            # Delete one
            st1 = client.delete(f"{base}/api/outputs/{gen['file']}").json()
            assert st1["count"] == 1

            # Delete all
            st0 = client.delete(f"{base}/api/outputs").json()
            assert st0["total_bytes"] == 0 and st0["count"] == 0 and st0["human"] == "0 MB"

            # Add pre-trained local model (omerklon-v1.0.0) as voice profile + 25s auto-split enhance
            omerklon_dir = ROOT.parent / "model" / "son" / "omerklon-v1.0.0"
            if omerklon_dir.is_dir():
                r = client.post(
                    f"{base}/api/voices/from-model",
                    json={"model_path": str(omerklon_dir), "name": "omerklon-v1.0.0", "language": "tr"},
                )
                assert r.status_code == 201, r.text
                tprof = r.json()
                tvid = tprof["id"]
                assert tprof["source_type"] == "trained_model"
                p25 = cut_segment(SOURCE_WAV, tmp_dir / "part25.wav", 30.0, 55.0)
                t5 = time.time()
                with p25.open("rb") as f25:
                    r = client.post(
                        f"{base}/api/voices/{tvid}/enhance",
                        files=[("files", ("part25.wav", f25, "audio/wav"))],
                    )
                assert r.status_code == 200, r.text
                tenh = r.json()
                assert tenh["split_info"]["auto_split"] is True, tenh["split_info"]
                assert tenh["split_info"]["chunks_created"] >= 2, tenh["split_info"]
                print(
                    f"[INFO] Trained model profile {tvid} enhanced with 25s audio in {time.time() - t5:.1f}s "
                    f"chunks={tenh['split_info']['chunks_created']}"
                )
                client.delete(f"{base}/api/voices/{tvid}")

        print("[PASS] e2e_real (OmniVoice GPU)")
        return 0
    except Exception:
        print(f"[FAIL] e2e_real. Tail of {log_path}:")
        try:
            log_file.flush()
            tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]
            print("\n".join(tail))
        except Exception:
            pass
        raise
    finally:
        stop_proc(proc)
        log_file.close()
        shutil.rmtree(data_dir, ignore_errors=True)
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
