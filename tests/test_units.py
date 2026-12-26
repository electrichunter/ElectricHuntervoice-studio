from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import audio, benchmark, config, engine, hardware, models, pauses, presets, storage, textnorm, voices
from tests import fixtures


def test_pauses_parse() -> None:
    assert pauses.parse("") == []
    assert pauses.parse("   ") == []
    assert pauses.parse("Merhaba dünya.") == [{"type": "speech", "text": "Merhaba dünya."}]

    segs = pauses.parse("Merhaba [bekle: 1.5s] dünya [pause: 2] test [wait: 0,5sn] son [warte: 1sec] x [break: 0.2saniye] y")
    pause_secs = [s["seconds"] for s in segs if s["type"] == "pause"]
    assert pause_secs == [1.5, 2.0, 0.5, 1.0, 0.2], f"unexpected: {segs}"

    edge = pauses.parse("[bekle: 1s] baş [bekle: 2s]")
    assert edge == [
        {"type": "pause", "seconds": 1.0},
        {"type": "speech", "text": "baş"},
        {"type": "pause", "seconds": 2.0},
    ], f"edge: {edge}"

    merged = pauses.parse("A [bekle: 1s] [pause: 1.5s] B")
    assert merged == [
        {"type": "speech", "text": "A"},
        {"type": "pause", "seconds": 2.5},
        {"type": "speech", "text": "B"},
    ], f"merged: {merged}"

    clamped = pauses.parse("A [bekle: 99s] B")
    assert clamped[1]["seconds"] == 30.0, f"clamped: {clamped}"


def test_human_size() -> None:
    assert storage.human_size(0) == "0 MB"
    assert storage.human_size(256901120) == "245 MB", storage.human_size(256901120)
    assert storage.human_size(1524713390) == "1.42 GB", storage.human_size(1524713390)
    assert storage.human_size(5 * 1024 * 1024) == "5.00 MB", storage.human_size(5 * 1024 * 1024)
    assert storage.human_size(12 * 1024 * 1024) == "12.0 MB", storage.human_size(12 * 1024 * 1024)


def test_preprocess_and_quality() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="ss_unit_"))
    try:
        clean_p = fixtures.make_clean(tmp / "clean.wav", duration=8.0)
        stereo_p = fixtures.make_clean_stereo_44k(tmp / "stereo.wav", duration=6.0, lead_silence=1.0)
        noisy_p = fixtures.make_noisy(tmp / "noisy.wav", duration=6.0)
        short_p = fixtures.make_short(tmp / "short.wav", duration=1.5)

        wav_c, q_c = audio.preprocess(clean_p)
        assert wav_c.ndim == 1
        assert q_c["label"] == "good", f"clean quality: {q_c}"

        wav_s, q_s = audio.preprocess(stereo_p)
        assert wav_s.ndim == 1
        dur_s = len(wav_s) / float(audio.TARGET_SR)
        assert 5.0 <= dur_s <= 6.2, f"expected ~6s trimmed from 7s stereo 44k, got {dur_s}"

        _wav_n, q_n = audio.preprocess(noisy_p)
        assert q_n["label"] != "good", f"noisy should not be good: {q_n}"

        _wav_sh, q_sh = audio.preprocess(short_p)
        assert q_sh["label"] == "poor", f"short should be poor: {q_sh}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_hardware_resolve() -> None:
    r4 = hardware.resolve(
        {"device": "auto", "vram_mode": "auto"},
        {"cuda": True, "mps": False, "vram_total_gb": 4.29},
    )
    assert r4["device"] == "cuda" and r4["dtype"] == "float16" and r4["low_vram"] is True, r4

    r12 = hardware.resolve(
        {"device": "auto", "vram_mode": "auto"},
        {"cuda": True, "mps": False, "vram_total_gb": 12.0},
    )
    assert r12["device"] == "cuda" and r12["dtype"] == "float16" and r12["low_vram"] is False, r12

    rcpu = hardware.resolve(
        {"device": "cpu", "vram_mode": "low"},
        {"cuda": True, "mps": False, "vram_total_gb": 4.0},
    )
    assert rcpu["device"] == "cpu" and rcpu["dtype"] == "float32" and rcpu["low_vram"] is False, rcpu

    raised = False
    try:
        hardware.resolve({"device": "mps", "vram_mode": "auto"}, {"cuda": False, "mps": False})
    except ValueError as exc:
        raised = str(exc) == "device_unavailable"
    assert raised, "expected device_unavailable"


def test_models_catalog_and_cache() -> None:
    res = models.list_models(
        {"cuda": True, "mps": False, "vram_total_gb": 4.0},
        {"model_id": "", "model": "k2-fsa/OmniVoice", "setup_complete": False},
    )
    ms = res["models"]
    assert len(ms) == 4, len(ms)
    by_id = {m["id"]: m for m in ms}
    assert set(by_id.keys()) == {"lite", "mid1", "mid2", "pro"}

    for m in ms:
        for field in ("tier", "size_gb", "vram_clone", "vram_gen", "min_record_sec", "rec_record_sec", "status", "scores", "specs"):
            assert field in m and m[field] not in (None, ""), (m["id"], field)
        assert 0 <= m["scores"]["overall"] <= 100, m["scores"]
        assert m["specs"]["params"], m["specs"]

    omerklon_dir = ROOT.parent / "model" / "son" / "omerklon-v1.0.0"
    if omerklon_dir.is_dir():
        rep = models.read_training_report(omerklon_dir)
        assert rep is not None and rep["loss_gain_pct"] > 5.0, rep
        assert rep["eval_loss_base"] == 3.9175 and rep["eval_loss_best"] == 3.7121, rep
        local_names = [x["name"] for x in res["detected_local"]]
        assert any("omerklon" in n.lower() for n in local_names), local_names

    assert by_id["pro"]["low_vram_warning"] is True
    assert by_id["lite"]["low_vram_warning"] is False
    assert by_id["mid2"]["status"] == "cached", by_id["mid2"]["status"]
    assert by_id["mid2"]["name"] == "OmniVoice", by_id["mid2"]["name"]
    assert res["cache_info"]["all_detected_bytes"] >= res["cache_info"]["total_bytes"]
    assert res["cache_info"]["path"]


def test_auto_split_10s() -> None:
    import numpy as np
    import soundfile as sf

    tmp = Path(tempfile.mkdtemp(prefix="ss_split_"))
    try:
        sr = 24000
        # 10s silence + 25s speech-like = 35s total
        p_speech = fixtures.make_clean(tmp / "s25.wav", duration=25.0, sr=sr)
        speech, _ = sf.read(str(p_speech), dtype="float32")
        silence = np.zeros(10 * sr, dtype=np.float32)
        long_wav = np.concatenate([silence, speech])
        long_p = tmp / "long35.wav"
        sf.write(str(long_p), long_wav, sr, subtype="PCM_16")

        info = audio.analyze_file(long_p)
        assert info["auto_split"] is True, info
        assert info["estimated_chunks"] == 4, info
        assert info["chunk_seconds"] == 10, info

        chunks, meta = audio.split_and_preprocess(long_p)
        assert meta["auto_split"] is True, meta
        assert meta["chunks_skipped"] >= 1, meta
        assert len(chunks) >= 2, len(chunks)
        for wav, q in chunks:
            dur = len(wav) / float(audio.TARGET_SR)
            assert dur <= 10.1, dur
            assert q["label"] in ("good", "fair", "poor")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_presets_and_benchmark_scoring() -> None:
    import numpy as np

    ps = presets.list_presets()
    ids = {p["id"] for p in ps}
    assert {"preset:auto", "preset:ahmet", "preset:emel"}.issubset(ids), ids

    sr = 24000
    t = np.arange(2 * sr, dtype=np.float32) / float(sr)
    wav = (0.3 * np.sin(2.0 * np.pi * 200.0 * t)).astype(np.float32)
    probe = benchmark.PROBES["tr"][0]  # numbers: "1, 2, 3, 25 ve 100."

    good = benchmark.score_probe(probe, "tr", wav, sr, "bir iki üç yirmi beş ve yüz", "tr")
    assert good["score"] >= 85.0 and not good["wrong_language"], good
    assert good["penalties"] == [], good

    bad = benchmark.score_probe(probe, "tr", wav, sr, "one two three twenty five and one hundred", "en")
    assert bad["wrong_language"] is True, bad
    assert "wrong_language_numbers" in bad["penalties"], bad
    assert bad["score"] < 40.0, bad

    # Foreign number word detected even if ASR language tag is missing
    bad_no_tag = benchmark.score_probe(probe, "tr", wav, sr, "one two three 25 ve 100", None)
    assert bad_no_tag["wrong_language"] is True, bad_no_tag
    assert bad_no_tag["score"] < good["score"] - 30.0, bad_no_tag


def test_anchor_map_and_base_guard() -> None:
    expected = {
        ("tr", "male"): "ahmet",
        ("tr", "female"): "emel",
        ("de", "male"): "de_male_default",
        ("de", "female"): "de_female_default",
        ("en", "male"): "en_male_default",
        ("en", "female"): "en_female_default",
    }
    assert voices.ANCHOR_MAP == expected, voices.ANCHOR_MAP
    for (lang, gender), anchor in expected.items():
        assert voices.resolve_internal_anchor(lang, gender) == anchor

    blocked = False
    try:
        config.assert_not_base_path(config.BASE_MODEL_DIR / "adapter.safetensors")
    except PermissionError:
        blocked = True
    assert blocked, "expected PermissionError when writing inside base model dir"

    # Profile dir must be allowed
    config.assert_not_base_path(config.PROFILES_DIR / "omer_v1.0")


def test_textnorm_and_silence_guard() -> None:
    import numpy as np

    raw = "İşte bu, Uç Yapay Zekâ’nın (Edge AI) vaadi."
    norm = textnorm.normalize(raw, language="tr")
    assert "â" not in norm and "’" not in norm, norm
    assert "(" not in norm and ")" not in norm, norm
    assert "Ec Ey Ay" in norm, norm
    assert "Zeka'nın" in norm, norm

    assert engine.is_silent_audio(np.zeros(24000, dtype=np.float32)) is True
    assert engine.is_silent_audio(np.full(24000, 0.001, dtype=np.float32)) is True
    t = np.arange(24000, dtype=np.float32) / 24000.0
    loud = (0.25 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    assert engine.is_silent_audio(loud) is False


def test_hub_kernels_env_guard() -> None:
    import os
    from unittest.mock import patch

    old_val = os.environ.get("USE_HUB_KERNELS")
    try:
        os.environ.pop("USE_HUB_KERNELS", None)
        with patch("backend.config.importlib.util.find_spec", return_value=None):
            config.configure_hub_kernels_env()
        assert os.environ.get("USE_HUB_KERNELS") == "0", os.environ.get("USE_HUB_KERNELS")

        os.environ["USE_HUB_KERNELS"] = "1"
        with patch("backend.config.importlib.util.find_spec", return_value=None):
            config.configure_hub_kernels_env()
        assert os.environ.get("USE_HUB_KERNELS") == "1", os.environ.get("USE_HUB_KERNELS")

        os.environ.pop("USE_HUB_KERNELS", None)
        with patch("backend.config.importlib.util.find_spec", return_value=object()):
            config.configure_hub_kernels_env()
        assert "USE_HUB_KERNELS" not in os.environ, os.environ.get("USE_HUB_KERNELS")
    finally:
        if old_val is None:
            os.environ.pop("USE_HUB_KERNELS", None)
        else:
            os.environ["USE_HUB_KERNELS"] = old_val


def main() -> int:
    tests = [
        test_pauses_parse,
        test_human_size,
        test_preprocess_and_quality,
        test_hardware_resolve,
        test_models_catalog_and_cache,
        test_auto_split_10s,
        test_presets_and_benchmark_scoring,
        test_anchor_map_and_base_guard,
        test_textnorm_and_silence_guard,
        test_hub_kernels_env_guard,
    ]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"[PASS] {fn.__name__}")
        except Exception as exc:
            failed += 1
            print(f"[FAIL] {fn.__name__}: {exc}")
    print(f"Summary: {len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
