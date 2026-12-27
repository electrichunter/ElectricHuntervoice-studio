from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import audio, benchmark, config, engine, hardware, models, pauses, postprocess, presets, storage, textnorm, voices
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


def test_feature_flags_and_asr_catalog() -> None:
    defaults = config.get_feature_flags(config.DEFAULT_SETTINGS)
    assert len(defaults) == 8, defaults
    assert defaults["feature_asr_enabled"] is True
    assert defaults["feature_pre_denoise"] is True
    assert defaults["feature_pre_vad_chunk"] is True
    assert defaults["feature_pre_loudness_norm"] is True
    assert defaults["feature_asr_alignment"] is True
    assert defaults["feature_text_norm"] is True
    assert defaults["feature_post_dsp"] is True
    assert defaults["feature_post_neural_enhance"] is False

    res = models.list_models(
        {"cuda": True, "mps": False, "vram_total_gb": 4.0},
        dict(config.DEFAULT_SETTINGS),
    )
    asr_ms = res["asr_models"]
    assert len(asr_ms) == 3, asr_ms
    ids = {m["id"] for m in asr_ms}
    assert ids == {"crisper_whisper_2", "faster_whisper_small", "parakeet_tdt_v3"}, ids
    for m in asr_ms:
        for k in ("speed_tier", "accuracy_tier", "vram_req", "usage_key", "status", "memory_label_key"):
            assert m.get(k), (m["id"], k)


def test_textnorm_multilang_and_split() -> None:
    tr = textnorm.normalize("1500 TL tutarındaki 2026 siparişi, vb. tüm işlemler.", language="tr")
    assert "bin beş yüz Türk lirası" in tr, tr
    assert "iki bin yirmi altı" in tr, tr
    assert "ve benzeri" in tr, tr

    en = textnorm.normalize("$1500 in 2026, etc. ready.", language="en")
    assert "one thousand five hundred dollars" in en, en
    assert "two thousand twenty six" in en, en
    assert "et cetera" in en, en

    de = textnorm.normalize("1500 € im Jahr 2026, z.B. bereit.", language="de")
    assert "eintausendfünfhundert Euro" in de, de
    assert "zweitausendsechsundzwanzig" in de, de
    assert "zum Beispiel" in de, de

    long_txt = " ".join(["Bu uzun bir test cümlesidir ve nefes yerlerinden bölünmelidir."] * 10)
    parts = textnorm.split_sentences(long_txt, max_chars=200)
    assert len(parts) >= 2 and all(len(p) <= 200 for p in parts), parts


def test_pre_pipeline_toggles_and_post_dsp() -> None:
    import numpy as np

    tmp = Path(tempfile.mkdtemp(prefix="ss_pipe_"))
    try:
        clean_p = fixtures.make_clean(tmp / "clean.wav", duration=6.0)
        # All pre-processing active
        wav_on, q_on = audio.preprocess(clean_p, flags={
            "feature_pre_denoise": True,
            "feature_pre_vad_chunk": True,
            "feature_pre_loudness_norm": True,
        })
        assert q_on["pipeline"]["loudness_norm"]["status"] == "active", q_on["pipeline"]
        assert -25.0 <= q_on["pipeline"]["loudness_norm"]["lufs_after"] <= -15.0, q_on["pipeline"]

        # All pre-processing disabled
        _wav_off, q_off = audio.preprocess(clean_p, flags={
            "feature_pre_denoise": False,
            "feature_pre_vad_chunk": False,
            "feature_pre_loudness_norm": False,
        })
        assert q_off["pipeline"]["denoise"]["status"] == "disabled", q_off["pipeline"]
        assert q_off["pipeline"]["vad_chunk"]["status"] == "disabled", q_off["pipeline"]
        assert q_off["pipeline"]["loudness_norm"]["status"] == "disabled", q_off["pipeline"]

        # Post-DSP active vs disabled
        sr = 24000
        t = np.arange(sr, dtype=np.float32) / float(sr)
        sig = (0.25 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
        out_dsp, rep_on = postprocess.process_speech_chunk(sig, sr, {"feature_post_dsp": True, "feature_post_neural_enhance": False})
        assert rep_on["post_dsp"]["status"] == "active" and rep_on["post_neural_enhance"]["status"] == "disabled"
        assert out_dsp.shape == sig.shape and np.max(np.abs(out_dsp)) <= 0.99

        out_raw, rep_off = postprocess.process_speech_chunk(sig, sr, {"feature_post_dsp": False, "feature_post_neural_enhance": False})
        assert rep_off["post_dsp"]["status"] == "disabled"
        assert np.allclose(out_raw, sig)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_voice_profile_matching() -> None:
    import numpy as np
    import soundfile as sf

    old_profiles = config.PROFILES_DIR
    tmp = Path(tempfile.mkdtemp(prefix="ss_match_"))
    try:
        p1 = fixtures.make_clean(tmp / "speaker1.wav", duration=4.0)
        wav1, sr1 = sf.read(str(p1), dtype="float32")
        fp1 = voices._audio_fingerprint(wav1, sr1)
        assert fp1 is not None and fp1.shape == (64,)
        assert abs(float(np.linalg.norm(fp1)) - 1.0) < 1e-4

        # Silent audio produces no fingerprint
        assert voices._audio_fingerprint(np.zeros(24000, dtype=np.float32), 24000) is None

        # Match against a temporary voice profile with reference.wav
        fake_prof = tmp / "profiles" / "match_test_v1.0"
        fake_prof.mkdir(parents=True, exist_ok=True)
        sf.write(str(fake_prof / "reference.wav"), wav1, sr1, subtype="PCM_16")
        (fake_prof / "config.json").write_text(
            '{"id":"match_test_v1.0","name":"Match Test","gender":"male","language":"tr","internal_anchor_speaker":"ahmet"}',
            encoding="utf-8",
        )
        voices.PROFILES_DIR = tmp / "profiles"
        config.PROFILES_DIR = tmp / "profiles"
        m = voices.match_voice_profile(wav1, sr1, min_similarity=0.8)
        assert m is not None and m["id"] == "match_test_v1.0" and m["similarity_pct"] >= 95, m
        assert "internal_anchor_speaker" not in m and "ahmet" not in str(m).lower()
    finally:
        voices.PROFILES_DIR = old_profiles
        config.PROFILES_DIR = old_profiles
        shutil.rmtree(tmp, ignore_errors=True)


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
        test_feature_flags_and_asr_catalog,
        test_textnorm_multilang_and_split,
        test_pre_pipeline_toggles_and_post_dsp,
        test_voice_profile_matching,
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
