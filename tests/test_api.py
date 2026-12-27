from __future__ import annotations

import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA_DIR = Path(tempfile.mkdtemp(prefix="ss_api_"))
os.environ["STUDIO_ENGINE"] = "mock"
os.environ["STUDIO_DATA_DIR"] = str(DATA_DIR)
os.environ["STUDIO_PRELOAD"] = "0"

import soundfile as sf
from fastapi.testclient import TestClient

from backend import audio, config, hardware
from backend.server import app
from tests import fixtures


def run_tests() -> None:
    tmp_src = Path(tempfile.mkdtemp(prefix="ss_api_src_"))
    try:
        clean1 = fixtures.make_clean(tmp_src / "clean1.wav", duration=8.0)
        stereo = fixtures.make_clean_stereo_44k(tmp_src / "stereo.wav", duration=6.0)
        clean2 = fixtures.make_clean(tmp_src / "clean2.wav", duration=7.0)

        with TestClient(app) as client:
            r = client.get("/")
            assert r.status_code == 200
            html = r.text
            home_sec = html.split('data-page="home"')[1].split('data-page="lab"')[0]
            lab_sec = html.split('data-page="lab"')[1].split('data-page="studio"')[0]
            guide_sec = html.split('data-page="guide"')[1].split('id="model-modal"')[0]
            assert "Ömer Faruk Uysal" in home_sec
            assert "ouysal155@gmail.com" in home_sec
            assert "home-models-list" not in html
            assert "bm-run-btn" not in html
            assert 'data-gtab="keys"' in guide_sec
            assert 'data-nav="transcribe"' in html
            assert 'data-page="transcribe"' in html
            assert "Ömer Faruk Uysal" not in lab_sec
            assert "ouysal155@gmail.com" not in lab_sec

            r = client.get("/api/status")
            assert r.status_code == 200 and r.json()["engine"] == "mock"
            assert r.json()["setup_complete"] is False

            # V3 Models API
            r = client.get("/api/models")
            assert r.status_code == 200
            mdata = r.json()
            assert len(mdata["models"]) == 4
            assert mdata["setup_complete"] is False
            assert mdata["download"]["state"] == "idle"
            assert "cache_info" in mdata and "detected_local" in mdata
            for dl_item in mdata["detected_local"]:
                assert "role" in dl_item and "action" in dl_item, dl_item
            whisper_item = next(
                (x for x in mdata["detected_local"] if x["repo_id"] == "openai/whisper-large-v3-turbo"),
                None,
            )
            if whisper_item is not None:
                assert whisper_item["action"] == "use_asr", whisper_item
                wr = client.post("/api/models/asr", json={"repo_id": whisper_item["repo_id"]})
                assert wr.status_code == 200, wr.text
                assert wr.json()["asr_model"] == whisper_item["repo_id"]

            # Uncached model cannot be selected directly
            lite = next(m for m in mdata["models"] if m["id"] == "lite")
            if lite["status"] == "not_downloaded":
                r = client.post("/api/models/select", json={"model_id": "lite"})
                assert r.status_code == 400
                assert r.json()["detail"]["code"] == "model_not_downloaded"

            # Cached mid2 (OmniVoice) can be selected
            r = client.post("/api/models/select", json={"model_id": "mid2"})
            assert r.status_code == 200, r.text
            sel = r.json()
            assert sel["selected"]["setup_complete"] is True
            assert sel["models"]["active_model_id"] == "mid2"

            # Download endpoint on already-cached model completes cleanly and emits SSE event
            r = client.post("/api/models/download", json={"model_id": "mid2"})
            assert r.status_code == 202, r.text
            deadline = time.time() + 10.0
            while time.time() < deadline:
                cur = client.get("/api/models").json()["download"]
                if cur["state"] == "done":
                    break
                time.sleep(0.05)
            assert cur["state"] == "done" and cur["percent"] == 100.0, cur

            with client.stream("GET", "/api/models/download/stream?once=1") as sr_resp:
                assert sr_resp.status_code == 200
                assert "text/event-stream" in sr_resp.headers.get("content-type", "")
                lines = [ln for ln in sr_resp.iter_lines() if ln.startswith("data: ")]
                assert lines, "expected at least one SSE event"
                ev = json.loads(lines[0][len("data: "):])
                assert ev["state"] == "done" and ev["percent"] == 100.0, ev

            r = client.post("/api/models/download/cancel")
            assert r.status_code == 200

            # Delete cached model using isolated temporary HF_HUB_CACHE (never touches real cache)
            fake_cache = Path(tempfile.mkdtemp(prefix="ss_hfcache_"))
            old_hf_cache = os.environ.get("HF_HUB_CACHE")
            try:
                fake_repo = fake_cache / "models--myshell-ai--OpenVoiceV2" / "snapshots" / "abc123"
                fake_repo.mkdir(parents=True, exist_ok=True)
                (fake_repo / "weights.bin").write_bytes(b"0" * 4096)
                os.environ["HF_HUB_CACHE"] = str(fake_cache)

                dr = client.post("/api/models/delete", json={"model_id": "lite"})
                assert dr.status_code == 200, dr.text
                ddata = dr.json()
                assert ddata["deleted"] == "myshell-ai/OpenVoiceV2", ddata
                assert ddata["freed_bytes"] >= 4096, ddata
                assert not (fake_cache / "models--myshell-ai--OpenVoiceV2").exists()

                dr_missing = client.post("/api/models/delete", json={"model_id": "lite"})
                assert dr_missing.status_code == 404
            finally:
                if old_hf_cache is None:
                    os.environ.pop("HF_HUB_CACHE", None)
                else:
                    os.environ["HF_HUB_CACHE"] = old_hf_cache
                shutil.rmtree(fake_cache, ignore_errors=True)

            # Import invalid model folder -> 400
            r = client.post("/api/models/import", json={"path": str(tmp_src)})
            assert r.status_code == 400
            assert r.json()["detail"]["code"] == "invalid_model_dir"

            # Import real trained model (omerklon-v1.0.0) as voice profile + enhance with 35s audio
            omerklon_dir = ROOT.parent / "model" / "son" / "omerklon-v1.0.0"
            if omerklon_dir.is_dir():
                r = client.post(
                    "/api/models/import",
                    json={"path": str(omerklon_dir), "name": "omerklon-v1.0.0", "add_as_profile": True},
                )
                assert r.status_code == 200, r.text
                imp = r.json()
                tvid = imp["profile"]["id"]
                assert imp["profile"]["source_type"] == "trained_model"
                tmt = imp["profile"]["metrics"]
                assert tmt["training_report"] is not None, tmt
                assert tmt["training_report"]["eval_loss_base"] == 3.9175
                assert tmt["training_report"]["eval_loss_best"] == 3.7121
                assert any(v["id"] == tvid for v in client.get("/api/voices").json())

                # Generate directly from trained model without reference audio
                r = client.post(
                    "/api/generate",
                    json={"text": "Eğitilmiş model denemesi.", "voice_id": tvid, "language": "tr", "format": "wav"},
                )
                assert r.status_code == 200, r.text

                # Enhance trained model profile with a 35s long recording -> auto-split into 10s chunks
                long35 = fixtures.make_clean(tmp_src / "long35.wav", duration=35.0)
                with long35.open("rb") as lf:
                    r = client.post(
                        f"/api/voices/{tvid}/enhance",
                        files=[("files", ("long35.wav", lf, "audio/wav"))],
                    )
                assert r.status_code == 200, r.text
                enh_long = r.json()
                assert enh_long["split_info"]["auto_split"] is True, enh_long["split_info"]
                assert enh_long["split_info"]["chunks_created"] >= 3, enh_long["split_info"]
                assert enh_long["sample_count"] >= 3

                client.delete(f"/api/voices/{tvid}")
                client.delete("/api/outputs")

            # Create profile (V4 isolated LoRA profile + hidden anchor mapping)
            with clean1.open("rb") as f1, stereo.open("rb") as f2:
                r = client.post(
                    "/api/voices",
                    data={"name": "omer", "gender": "male", "language": "tr"},
                    files=[
                        ("files", ("clean1.wav", f1, "audio/wav")),
                        ("files", ("stereo.wav", f2, "audio/wav")),
                    ],
                )
            assert r.status_code == 201, r.text
            prof_raw = r.text
            prof = r.json()
            vid = prof["id"]
            assert vid == "omer_v1.0", prof
            assert prof["name"] == "omer v1.0", prof
            assert prof["gender"] == "male", prof
            assert prof["language"] == "tr", prof
            assert prof["version_str"] == "1.0", prof
            assert prof["isolated_dir"] == "models/profiles/omer_v1.0", prof
            assert prof["has_adapter"] is True, prof
            assert prof["sample_count"] == 2
            assert prof["quality"]["label"] == "good", prof["quality"]

            # Strict privacy: hidden anchor must never leak in public HTTP responses
            assert "internal_anchor_speaker" not in prof_raw
            assert "ahmet" not in prof_raw.lower()

            # Verify isolated folder structure on disk & base model untouched
            prof_dir = config.PROFILES_DIR / vid
            cfg_file = prof_dir / "config.json"
            adapter_file = prof_dir / "adapter.safetensors"
            prompt_file = prof_dir / "prompt.json"
            assert cfg_file.is_file()
            assert adapter_file.is_file()
            assert prompt_file.is_file()
            disk_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            assert disk_cfg["internal_anchor_speaker"] == "ahmet", disk_cfg
            assert disk_cfg["base_model"] == "omni_model_v1", disk_cfg
            assert list(config.BASE_MODEL_DIR.iterdir()) == []

            from safetensors.torch import load_file as st_load
            st_tensors = st_load(str(adapter_file), device="cpu")
            assert st_tensors, "expected non-empty safetensors adapter"

            # Verify GET endpoints never leak internal_* or anchor speaker
            gv_r = client.get("/api/voices")
            assert gv_r.status_code == 200
            assert "internal_anchor_speaker" not in gv_r.text
            assert "ahmet" not in gv_r.text.lower()
            gv1_r = client.get(f"/api/voices/{vid}")
            assert gv1_r.status_code == 200
            assert "internal_anchor_speaker" not in gv1_r.text
            assert "ahmet" not in gv1_r.text.lower()

            # Second profile with same name auto-increments version -> omer_v1.1 (de/female)
            with clean2.open("rb") as f2b:
                r2 = client.post(
                    "/api/voices",
                    data={"name": "omer", "gender": "female", "language": "de"},
                    files=[("files", ("clean2.wav", f2b, "audio/wav"))],
                )
            assert r2.status_code == 201, r2.text
            prof2 = r2.json()
            assert prof2["id"] == "omer_v1.1", prof2
            assert prof2["name"] == "omer v1.1", prof2
            assert "internal_anchor_speaker" not in r2.text
            assert "de_female_default" not in r2.text
            disk_cfg2 = json.loads((config.PROFILES_DIR / "omer_v1.1" / "config.json").read_text(encoding="utf-8"))
            assert disk_cfg2["internal_anchor_speaker"] == "de_female_default", disk_cfg2
            client.delete("/api/voices/omer_v1.1")
            assert not (config.PROFILES_DIR / "omer_v1.1").exists()

            # Invalid gender rejected
            with clean2.open("rb") as fg:
                rg = client.post(
                    "/api/voices",
                    data={"name": "bad", "gender": "invalid", "language": "tr"},
                    files=[("files", ("clean2.wav", fg, "audio/wav"))],
                )
            assert rg.status_code == 400 and rg.json()["detail"]["code"] == "invalid_gender"

            old_mtime = adapter_file.stat().st_mtime
            old_ver = prof["version"]
            old_updated = prof["updated"]

            time.sleep(0.05)

            # Enhance profile
            with clean2.open("rb") as f3:
                r = client.post(
                    f"/api/voices/{vid}/enhance",
                    files=[("files", ("clean2.wav", f3, "audio/wav"))],
                )
            assert r.status_code == 200, r.text
            assert "internal_anchor_speaker" not in r.text
            assert "ahmet" not in r.text.lower()
            enh = r.json()
            assert enh["sample_count"] == 3
            assert enh["version"] == old_ver + 1
            assert enh["version_str"] == "1.1", enh
            assert enh["updated"] != old_updated
            assert adapter_file.stat().st_mtime >= old_mtime
            assert json.loads(cfg_file.read_text(encoding="utf-8"))["internal_anchor_speaker"] == "ahmet"
            assert list(config.BASE_MODEL_DIR.iterdir()) == []
            assert "before" in enh and "after" in enh
            assert "metrics" in enh and "total_gain" in enh["metrics"] and len(enh["history"]) == 2

            # Missing voice
            r = client.get("/api/voices/nonexistent-0000")
            assert r.status_code == 404
            assert r.json()["detail"]["code"] == "voice_not_found"

            # Generate with pauses (WAV)
            text = "Merhaba. [bekle: 1.5s] Nasılsın? [bekle: 0.5s] Görüşürüz."
            r = client.post(
                "/api/generate",
                json={"text": text, "voice_id": vid, "language": "tr", "speed": 1.0, "temperature": 0.0, "format": "wav"},
            )
            assert r.status_code == 200, r.text
            gen = r.json()
            out_wav = config.OUTPUTS_DIR / gen["file"]
            assert out_wav.is_file()
            pause_segs = [s["seconds"] for s in gen["segments"] if s["type"] == "pause"]
            assert pause_segs == [1.5, 0.5], gen["segments"]

            wav_data, sr = sf.read(str(out_wav), dtype="float32")
            assert sr == 24000
            runs = sorted(audio.zero_run_lengths(wav_data, eps=0.0), reverse=True)
            assert len(runs) >= 2, runs
            assert 36000 <= runs[0] <= 36000 + 240, f"longest zero run={runs[0]}"
            assert 12000 - 240 <= runs[1] <= 12000 + 240, f"second zero run={runs[1]}"

            # Generate MP3
            r = client.post(
                "/api/generate",
                json={"text": "Kısa test.", "voice_id": vid, "language": "tr", "format": "mp3"},
            )
            assert r.status_code == 200, r.text
            gen_mp3 = r.json()
            assert gen_mp3["file"].endswith(".mp3"), gen_mp3

            # Storage check
            r = client.get("/api/storage")
            assert r.status_code == 200
            st = r.json()
            assert Path(st["path"]).is_absolute() and Path(st["path"]).exists()
            actual_bytes = sum(
                f.stat().st_size for f in config.OUTPUTS_DIR.iterdir() if f.is_file() and f.name != ".gitkeep"
            )
            assert st["total_bytes"] == actual_bytes, (st["total_bytes"], actual_bytes)
            assert re.match(r"^\d+(\.\d+)? (MB|GB)$", st["human"]), st["human"]
            assert st["count"] == 2

            # Download attachment
            r = client.get(f"/api/outputs/{gen['file']}?download=1")
            assert r.status_code == 200
            assert "attachment" in r.headers.get("content-disposition", "").lower()

            # Delete one
            r = client.delete(f"/api/outputs/{gen['file']}")
            assert r.status_code == 200
            st1 = r.json()
            assert st1["count"] == 1
            assert st1["total_bytes"] < st["total_bytes"]

            # Path traversal rejected
            r = client.delete("/api/outputs/..%2Fsecret.wav")
            assert r.status_code in (400, 404), r.status_code
            r = client.delete("/api/outputs/a/b.wav")
            assert r.status_code in (400, 404), r.status_code

            # Delete all
            r = client.delete("/api/outputs")
            assert r.status_code == 200
            st0 = r.json()
            assert st0["total_bytes"] == 0 and st0["count"] == 0 and st0["human"] == "0 MB", st0

            # Settings persist (including HF_TOKEN masked, HF_HUB_CACHE, symlink warning)
            r = client.put("/api/settings", json={"output_format": "mp3"})
            assert r.status_code == 200 and r.json()["output_format"] == "mp3"
            r = client.get("/api/settings")
            assert r.json()["output_format"] == "mp3"

            old_tok = os.environ.get("HF_TOKEN")
            old_cache = os.environ.get("HF_HUB_CACHE")
            old_sym = os.environ.get("HF_HUB_DISABLE_SYMLINKS_WARNING")
            try:
                custom_cache = str(DATA_DIR / "custom_hf_cache")
                r = client.put(
                    "/api/settings",
                    json={
                        "hf_token": "hf_test_secret_1234",
                        "hf_hub_cache": custom_cache,
                        "disable_symlinks_warning": True,
                    },
                )
                assert r.status_code == 200, r.text
                sd = r.json()
                assert sd["hf_token_set"] is True
                assert "hf_test_secret_1234" not in r.text
                assert sd["hf_hub_cache"] == custom_cache
                assert sd["disable_symlinks_warning"] is True
                assert os.environ.get("HF_TOKEN") == "hf_test_secret_1234"
                assert os.environ.get("HF_HUB_DISABLE_SYMLINKS_WARNING") == "1"
                # Clear back
                r = client.put("/api/settings", json={"hf_token": "", "hf_hub_cache": "", "disable_symlinks_warning": False})
                assert r.status_code == 200

                # Multi-token CRUD (list, switch active, delete, zero secret leak)
                t1 = client.post("/api/settings/hf-tokens", json={"label": "Personal", "token": "hf_secret_alpha_1111"})
                assert t1.status_code == 201 and "hf_secret_alpha_1111" not in t1.text
                t2 = client.post("/api/settings/hf-tokens", json={"label": "Work", "token": "hf_secret_beta_2222"})
                assert t2.status_code == 201 and "hf_secret_beta_2222" not in t2.text
                s_toks = client.get("/api/settings").json()["hf_tokens"]
                assert len(s_toks) == 2 and s_toks[1]["active"] is True
                assert os.environ.get("HF_TOKEN") == "hf_secret_beta_2222"

                act1 = client.post(f"/api/settings/hf-tokens/{s_toks[0]['id']}/activate")
                assert act1.status_code == 200 and os.environ.get("HF_TOKEN") == "hf_secret_alpha_1111"

                d1 = client.delete(f"/api/settings/hf-tokens/{s_toks[0]['id']}")
                assert d1.status_code == 200 and len(d1.json()["hf_tokens"]) == 1
                assert os.environ.get("HF_TOKEN") == "hf_secret_beta_2222"
                d2 = client.delete(f"/api/settings/hf-tokens/{s_toks[1]['id']}")
                assert d2.status_code == 200 and len(d2.json()["hf_tokens"]) == 0
            finally:
                for k, v in (
                    ("HF_TOKEN", old_tok),
                    ("HF_HUB_CACHE", old_cache),
                    ("HF_HUB_DISABLE_SYMLINKS_WARNING", old_sym),
                ):
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v

            # Unavailable device rejected
            hw = hardware.detect()
            if not hw.get("mps"):
                r = client.put("/api/settings", json={"device": "mps"})
                assert r.status_code == 400 and r.json()["detail"]["code"] == "device_unavailable"

            # System endpoint
            r = client.get("/api/system")
            assert r.status_code == 200
            sys_data = r.json()
            for k in ("hardware", "active", "settings", "sizes", "active_model", "hf_cache", "catalog_scores"):
                assert k in sys_data, sys_data
            assert len(sys_data["catalog_scores"]) == 4

            # Cache clear
            (config.TEMP_DIR / "dummy.tmp").write_bytes(b"1234")
            r = client.post("/api/cache/clear")
            assert r.status_code == 200 and r.json()["freed_bytes"] >= 4

            # V3.3 Presets API + generate without cloned profile
            r = client.get("/api/presets")
            assert r.status_code == 200
            ps = r.json()["presets"]
            pids = {p["id"] for p in ps}
            assert {"preset:auto", "preset:ahmet", "preset:emel"}.issubset(pids), pids

            for pid in ("preset:ahmet", "preset:emel", "preset:kemal"):
                gr = client.post(
                    "/api/generate",
                    json={"text": "Merhaba. [bekle: 0.5s] Test.", "voice_id": pid, "language": "tr", "format": "wav"},
                )
                assert gr.status_code == 200, gr.text
                assert (config.OUTPUTS_DIR / gr.json()["file"]).is_file()

            # Preset voice anchor is locked in presets_cache/<model_id>/<style_key> and reused
            kemal_adapter = config.PRESETS_CACHE_DIR / "mid2" / "kemal" / "adapter.safetensors"
            assert kemal_adapter.is_file(), "expected locked preset anchor for kemal"
            kemal_mtime = kemal_adapter.stat().st_mtime
            time.sleep(0.05)
            gr2 = client.post(
                "/api/generate",
                json={"text": "İkinci kemal testi.", "voice_id": "preset:kemal", "language": "tr", "format": "wav"},
            )
            assert gr2.status_code == 200, gr2.text
            assert kemal_adapter.stat().st_mtime == kemal_mtime, "kemal anchor should be reused, not regenerated"
            client.delete("/api/outputs")

            # Presets switch automatically per active model
            from backend import presets as presets_mod
            assert any(p["id"] == "preset:xtts_claribel" for p in presets_mod.list_presets("mid1"))
            assert any(p["id"] == "preset:pro_narrator" for p in presets_mod.list_presets("pro"))
            assert len(presets_mod.list_presets("local:omerklon-v1.0.0")) == 1

            # V3.3 Benchmark API
            br = client.post(
                "/api/benchmarks/run",
                json={"target_type": "model", "target_id": "mid2", "language": "tr"},
            )
            assert br.status_code == 200, br.text
            rep = br.json()
            assert len(rep["probes"]) == 4
            assert 0.0 <= rep["overall_score"] <= 100.0
            assert "model:mid2" in client.get("/api/benchmarks").json()["items"]
            mid2_m = next(m for m in client.get("/api/models").json()["models"] if m["id"] == "mid2")
            assert mid2_m["benchmark"] is not None

            # V3.6 Specs API (developer technical inspector) — never leaks internal_* or anchor inside profiles
            sp_r = client.get("/api/specs")
            assert sp_r.status_code == 200, sp_r.text
            assert "internal_anchor_speaker" not in sp_r.text
            sp = sp_r.json()
            profiles_json = json.dumps(sp["profiles"], ensure_ascii=False).lower()
            assert "ahmet" not in profiles_json and "de_female_default" not in profiles_json
            assert len(sp["catalog_models"]) == 4
            assert len(sp["presets"]) == 8
            if omerklon_dir.is_dir():
                om = next((x for x in sp["local_trained"] if "omerklon" in x["name"].lower()), None)
                assert om is not None, sp["local_trained"]
                assert om["architecture"]["num_layers"] == 28, om["architecture"]
                assert len(om["training_report"]["epochs_history"]) == 6, om["training_report"]

            # Delete profile
            r = client.delete(f"/api/voices/{vid}")
            assert r.status_code == 200
            assert not (config.PROFILES_DIR / vid).exists()

            # 3 ASR Models & dedicated ASR endpoints
            mr = client.get("/api/models").json()
            assert len(mr["asr_models"]) == 3, mr["asr_models"]
            ar = client.get("/api/asr/models")
            assert ar.status_code == 200, ar.text
            am_data = ar.json()
            assert am_data["enabled"] is True
            assert {m["id"] for m in am_data["models"]} == {
                "crisper_whisper_2",
                "faster_whisper_small",
                "parakeet_tdt_v3",
            }

            # ASR download endpoint + SSE stream using isolated temporary HF_HUB_CACHE (offline-safe, never touches real cache)
            prev_tts = client.get("/api/models").json()["active_model_id"]
            fake_asr_cache = Path(tempfile.mkdtemp(prefix="ss_asrcache_"))
            old_asr_hf = os.environ.get("HF_HUB_CACHE")
            try:
                fw_snap = fake_asr_cache / "models--Systran--faster-whisper-small" / "snapshots" / "rev1"
                fw_snap.mkdir(parents=True, exist_ok=True)
                (fw_snap / "model.bin").write_bytes(b"0" * (55 * 1024 * 1024))
                refs_dir = fake_asr_cache / "models--Systran--faster-whisper-small" / "refs"
                refs_dir.mkdir(parents=True, exist_ok=True)
                (refs_dir / "main").write_text("rev1", encoding="utf-8")
                os.environ["HF_HUB_CACHE"] = str(fake_asr_cache)

                asr_dl = client.post("/api/asr/download", json={"model_id": "faster_whisper_small"})
                assert asr_dl.status_code == 202, asr_dl.text
                deadline = time.time() + 10.0
                cur_asr_dl = {}
                while time.time() < deadline:
                    cur_asr_dl = client.get("/api/asr/models").json()["download"]
                    if cur_asr_dl["state"] == "done":
                        break
                    time.sleep(0.05)
                assert cur_asr_dl["state"] == "done" and cur_asr_dl["category"] == "asr", cur_asr_dl
                assert client.get("/api/models").json()["active_model_id"] == prev_tts
                asr_sel = client.post("/api/asr/select", json={"model_id": "faster_whisper_small"})
                assert asr_sel.status_code == 200 and asr_sel.json()["asr_model_id"] == "faster_whisper_small"
            finally:
                if old_asr_hf is None:
                    os.environ.pop("HF_HUB_CACHE", None)
                else:
                    os.environ["HF_HUB_CACHE"] = old_asr_hf
                shutil.rmtree(fake_asr_cache, ignore_errors=True)

            # POST /api/settings toggles persist & disabled ASR returns 403 without running
            sr_off = client.post("/api/settings", json={"feature_asr_enabled": False, "feature_post_dsp": False, "feature_text_norm": False})
            assert sr_off.status_code == 200, sr_off.text
            assert sr_off.json()["feature_asr_enabled"] is False
            assert client.get("/api/settings").json()["feature_post_dsp"] is False
            with clean1.open("rb") as af:
                tr_off = client.post("/api/asr/transcribe", files=[("file", ("clean1.wav", af, "audio/wav"))])
            assert tr_off.status_code == 403 and tr_off.json()["detail"]["code"] == "feature_disabled", tr_off.text

            # Disabled text_norm & post_dsp reported in /api/generate
            gr_off = client.post("/api/generate", json={"text": "1500 TL test.", "voice_id": "preset:ahmet", "language": "tr"})
            assert gr_off.status_code == 200, gr_off.text
            assert gr_off.json()["pipeline"]["text_norm"]["status"] == "disabled"
            assert gr_off.json()["pipeline"]["post_dsp"]["status"] == "disabled"

            # Re-enable toggles and verify ASR transcribe returns draft (never auto-saves) + confirmation gate
            sr_on = client.post("/api/settings", json={"feature_asr_enabled": True, "feature_post_dsp": True, "feature_text_norm": True, "feature_asr_alignment": True})
            assert sr_on.status_code == 200
            before_voices = len(client.get("/api/voices").json())
            with clean1.open("rb") as af:
                tr_on = client.post("/api/asr/transcribe", data={"language": "tr"}, files=[("file", ("clean1.wav", af, "audio/wav"))])
            assert tr_on.status_code == 200, tr_on.text
            td = tr_on.json()
            assert td["saved_to_profile"] is False and td["requires_confirmation"] is True
            assert td["text"] and len(td["segments"]) >= 1
            assert len(client.get("/api/voices").json()) == before_voices

            # Explicit unconfirmed transcript rejected when alignment gate is enabled
            with clean1.open("rb") as vf:
                vr_reject = client.post(
                    "/api/voices",
                    data={"name": "unconfirmed", "language": "tr", "gender": "male", "transcript_confirmed": "false"},
                    files=[("files", ("clean1.wav", vf, "audio/wav"))],
                )
            assert vr_reject.status_code == 400 and vr_reject.json()["detail"]["code"] == "transcript_confirmation_required", vr_reject.text

            # Confirmed transcript succeeds and active pipeline reported on generate
            with clean1.open("rb") as vf:
                vr_ok = client.post(
                    "/api/voices",
                    data={"name": "confirmed_user", "language": "tr", "gender": "male", "ref_text": td["text"], "transcript_confirmed": "true"},
                    files=[("files", ("clean1.wav", vf, "audio/wav"))],
                )
            assert vr_ok.status_code == 201, vr_ok.text
            cvid = vr_ok.json()["id"]
            # Transcribe with language=auto should match the created profile without leaking internal_* fields
            with clean1.open("rb") as af:
                tr_match = client.post(
                    "/api/asr/transcribe",
                    data={"language": "auto"},
                    files=[("file", ("clean1.wav", af, "audio/wav"))],
                )
            assert tr_match.status_code == 200, tr_match.text
            tm = tr_match.json()
            assert tm["saved_to_profile"] is False and tm["duration"] > 0
            assert tm["matched_profile"] is not None and tm["matched_profile"]["id"] == cvid, tm
            assert "internal_anchor_speaker" not in tr_match.text
            assert "ahmet" not in json.dumps(tm["matched_profile"]).lower()
            gr_on = client.post("/api/generate", json={"text": "1500 TL 2026 vb. test. [bekle: 0.5s] Son.", "voice_id": cvid, "language": "tr"})
            assert gr_on.status_code == 200, gr_on.text
            gp = gr_on.json()["pipeline"]
            assert gp["text_norm"]["status"] == "active"
            assert gp["post_dsp"]["status"] == "active"
            assert gp["post_neural_enhance"]["status"] == "disabled"
            client.delete(f"/api/voices/{cvid}")
            client.delete("/api/outputs")

        print("[PASS] test_api (all assertions passed)")
    finally:
        shutil.rmtree(tmp_src, ignore_errors=True)
        shutil.rmtree(DATA_DIR, ignore_errors=True)


if __name__ == "__main__":
    run_tests()
