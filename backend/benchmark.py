from __future__ import annotations

import difflib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from backend import audio, config, engine, presets

BENCHMARKS_PATH = config.DATA_DIR / "benchmarks.json"


def _benchmarks_file() -> Path:
    return config.DATA_DIR / "benchmarks.json"


PROBES: dict[str, list[dict[str, Any]]] = {
    "tr": [
        {
            "id": "numbers",
            "weight": 0.30,
            "text": "1, 2, 3, 25 ve 100.",
            "expected": "bir iki üç yirmi beş ve yüz",
        },
        {
            "id": "pronunciation",
            "weight": 0.30,
            "text": "Bugün hava çok güzel, stüdyoda yeni bir kayıt alıyoruz.",
            "expected": "bugün hava çok güzel stüdyoda yeni bir kayıt alıyoruz",
        },
        {
            "id": "punctuation",
            "weight": 0.20,
            "text": "İstanbul'da güneşli, ışıl ışıl bir öğleden sonra! Hazır mısın?",
            "expected": "istanbulda güneşli ışıl ışıl bir öğleden sonra hazır mısın",
        },
        {
            "id": "pause",
            "weight": 0.20,
            "text": "Birinci bölüm. [bekle: 1.0s] İkinci bölüm.",
            "expected": "birinci bölüm ikinci bölüm",
            "expected_pause_sec": 1.0,
        },
    ],
    "en": [
        {
            "id": "numbers",
            "weight": 0.30,
            "text": "1, 2, 3, 25 and 100.",
            "expected": "one two three twenty five and one hundred",
        },
        {
            "id": "pronunciation",
            "weight": 0.30,
            "text": "Today the weather is clear and we are testing a new voice recording.",
            "expected": "today the weather is clear and we are testing a new voice recording",
        },
        {
            "id": "punctuation",
            "weight": 0.20,
            "text": "Wait a second! Are you really ready for the next chapter?",
            "expected": "wait a second are you really ready for the next chapter",
        },
        {
            "id": "pause",
            "weight": 0.20,
            "text": "First part. [pause: 1.0s] Second part.",
            "expected": "first part second part",
            "expected_pause_sec": 1.0,
        },
    ],
    "de": [
        {
            "id": "numbers",
            "weight": 0.30,
            "text": "1, 2, 3, 25 und 100.",
            "expected": "eins zwei drei fünfundzwanzig und hundert",
        },
        {
            "id": "pronunciation",
            "weight": 0.30,
            "text": "Heute ist das Wetter klar und wir testen eine neue Sprachaufnahme.",
            "expected": "heute ist das wetter klar und wir testen eine neue sprachaufnahme",
        },
        {
            "id": "punctuation",
            "weight": 0.20,
            "text": "Übung macht den Meister! Möchtest du sofort anfangen?",
            "expected": "übung macht den meister möchtest du sofort anfangen",
        },
        {
            "id": "pause",
            "weight": 0.20,
            "text": "Erster Teil. [pause: 1.0s] Zweiter Teil.",
            "expected": "erster teil zweiter teil",
            "expected_pause_sec": 1.0,
        },
    ],
}

_NUMBER_WORDS: dict[str, dict[str, str]] = {
    "tr": {
        "0": "sıfır",
        "1": "bir",
        "2": "iki",
        "3": "üç",
        "4": "dört",
        "5": "beş",
        "6": "altı",
        "7": "yedi",
        "8": "sekiz",
        "9": "dokuz",
        "10": "on",
        "25": "yirmi beş",
        "100": "yüz",
    },
    "en": {
        "0": "zero",
        "1": "one",
        "2": "two",
        "3": "three",
        "4": "four",
        "5": "five",
        "6": "six",
        "7": "seven",
        "8": "eight",
        "9": "nine",
        "10": "ten",
        "25": "twenty five",
        "100": "one hundred",
    },
    "de": {
        "0": "null",
        "1": "eins",
        "2": "zwei",
        "3": "drei",
        "4": "vier",
        "5": "fünf",
        "6": "sechs",
        "7": "sieben",
        "8": "acht",
        "9": "neun",
        "10": "zehn",
        "25": "fünfundzwanzig",
        "100": "hundert",
    },
}

_FOREIGN_NUMBER_WORDS: dict[str, set[str]] = {
    "tr": {
        "one", "two", "three", "four", "five", "twenty", "hundred",
        "eins", "ein", "zwei", "drei", "vier", "fünf", "zwanzig", "hundert",
        "uno", "dos", "tres", "un", "deux", "trois",
    },
    "en": {
        "bir", "iki", "üç", "dört", "beş", "yirmi", "yüz",
        "eins", "zwei", "drei", "vier", "fünf", "zwanzig", "hundert",
        "uno", "dos", "tres", "deux", "trois",
    },
    "de": {
        "bir", "iki", "üç", "dört", "beş", "yirmi", "yüz",
        "one", "two", "three", "four", "five", "twenty", "hundred",
        "uno", "dos", "tres", "deux", "trois",
    },
}


def normalize_text(text: str, lang: str) -> str:
    s = (text or "").lower()
    # Replace inline pause tags if echoed
    s = re.sub(r"\[[^\]]+\]", " ", s)
    num_map = _NUMBER_WORDS.get(lang, _NUMBER_WORDS["tr"])
    for digit, word in sorted(num_map.items(), key=lambda x: -len(x[0])):
        s = re.sub(rf"\b{re.escape(digit)}\b", word, s)
    s = re.sub(r"[^\w\sçğıöşüä]", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def detect_language_drift(
    expected_lang: str,
    transcribed: str,
    detected_lang: str | None,
) -> bool:
    exp = (expected_lang or "tr").strip().lower()
    if detected_lang:
        dl = detected_lang.strip().lower()[:2]
        if dl and dl != exp:
            return True

    tokens = set(re.findall(r"[a-zçğıöşüä]+", (transcribed or "").lower()))
    foreign = _FOREIGN_NUMBER_WORDS.get(exp, set())
    hits = tokens & foreign
    # For Turkish/English/German check: even a single foreign number word flags drift
    if len(hits) >= 1:
        return True
    return False


def score_probe(
    probe: dict[str, Any],
    expected_lang: str,
    wav: np.ndarray,
    sr: int,
    transcribed: str,
    detected_lang: str | None,
) -> dict[str, Any]:
    exp_norm = normalize_text(probe["expected"], expected_lang)
    got_norm = normalize_text(transcribed, expected_lang)

    if exp_norm:
        sim = difflib.SequenceMatcher(None, exp_norm, got_norm).ratio() * 100.0
    else:
        sim = 100.0

    penalties: list[str] = []
    score = sim

    wrong_lang = detect_language_drift(expected_lang, transcribed, detected_lang)
    if wrong_lang:
        if probe["id"] == "numbers":
            score -= 45.0
            penalties.append("wrong_language_numbers")
        else:
            score -= 35.0
            penalties.append("wrong_language")

    dur = float(len(wav)) / float(sr) if sr > 0 else 0.0
    rms = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2))) if len(wav) > 0 else 0.0
    rms_db = 20.0 * math.log10(max(rms, 1e-10))
    clip_ratio = float(np.mean(np.abs(wav) > 0.99)) if len(wav) > 0 else 0.0

    if dur < 0.5 or dur > 25.0 or rms_db < -45.0:
        score -= 40.0
        penalties.append("audio_anomaly")

    if clip_ratio > 0.01:
        score -= 15.0
        penalties.append("audio_clipping")

    pause_measured_ms: int | None = None
    if probe.get("expected_pause_sec"):
        target_samples = int(round(float(probe["expected_pause_sec"]) * sr))
        runs = audio.zero_run_lengths(wav, eps=0.0)
        longest = max(runs) if runs else 0
        pause_measured_ms = int(round(longest / float(sr) * 1000.0)) if sr > 0 else 0
        if abs(longest - target_samples) > int(round(0.15 * sr)):
            score -= 30.0
            penalties.append("pause_mismatch")

    final_score = round(max(0.0, min(100.0, score)), 1)
    return {
        "id": probe["id"],
        "text": probe["text"],
        "expected": probe["expected"],
        "transcribed": transcribed,
        "detected_lang": detected_lang or "",
        "wrong_language": wrong_lang,
        "similarity": round(sim, 1),
        "score": final_score,
        "duration": round(dur, 2),
        "pause_measured_ms": pause_measured_ms,
        "penalties": penalties,
    }


def _grade(score: float) -> str:
    if score >= 85.0:
        return "good"
    if score >= 65.0:
        return "fair"
    return "poor"


def benchmark_key(target_type: str, target_id: str) -> str:
    return f"{target_type}:{target_id}"


def load_benchmarks() -> dict[str, Any]:
    fp = _benchmarks_file()
    if not fp.is_file():
        return {}
    try:
        raw = json.loads(fp.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_benchmarks(data: dict[str, Any]) -> None:
    fp = _benchmarks_file()
    fp.parent.mkdir(parents=True, exist_ok=True)
    fp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def summarize_benchmark(record: dict[str, Any] | None) -> dict[str, Any] | None:
    if not record:
        return None
    probes = record.get("probes") or []
    num_p = next((p for p in probes if p.get("id") == "numbers"), None)
    return {
        "overall_score": record.get("overall_score"),
        "grade": record.get("grade"),
        "numbers_score": num_p.get("score") if num_p else None,
        "language": record.get("language"),
        "tested_at": record.get("tested_at"),
        "has_language_drift": bool(any(p.get("wrong_language") for p in probes)),
    }


def get_benchmark(key: str) -> dict[str, Any] | None:
    return load_benchmarks().get(key)


def run_benchmark(
    target_type: str,
    target_id: str,
    language: str = "tr",
) -> dict[str, Any]:
    lang = (language or "tr").strip().lower()
    if lang not in PROBES:
        lang = "tr"

    voice_dir: Path | None = None
    instruct: str | None = None
    model_override: str | None = None
    target_name = target_id

    if target_type == "voice":
        from backend import voices

        vd, meta = voices.get_voice(target_id)
        voice_dir = vd
        model_override = meta.get("model_path") or None
        target_name = meta.get("name") or target_id
    elif target_type == "preset":
        preset = presets.get_preset(target_id)
        if preset is None:
            raise KeyError("voice_not_found")
        instruct = preset["instruct"]
        target_name = preset["name"]
    elif target_type == "model":
        from backend import models

        if target_id.startswith("local:") or Path(target_id).is_dir():
            ws = models.scan_workspace_models(config.load_settings())
            match = next(
                (m for m in ws if m["model_id"] == target_id or m["path"] == target_id),
                None,
            )
            if match is None:
                raise KeyError("model_not_found")
            model_override = match["path"]
            target_name = match["name"]
        else:
            entry = models.get_catalog_entry(target_id)
            if entry is None:
                raise KeyError("model_not_found")
            cached, _sz, _nf = models.is_model_cached(entry["id"])
            if not cached:
                raise ValueError("model_not_downloaded")
            model_override = entry["repo_id"]
            target_name = entry["name"]
        instruct = ""
    else:
        raise ValueError("invalid_setting")

    probe_list = PROBES[lang]
    results: list[dict[str, Any]] = []
    weighted_sum = 0.0
    drift_count = 0

    for probe in probe_list:
        wav, sr, _segs = engine.render(
            text=probe["text"],
            voice_dir=voice_dir,
            language=lang,
            speed=1.0,
            temperature=0.0,
            model_override=model_override,
            instruct=instruct,
        )
        with engine.ENGINE_LOCK:
            eng = engine.get_engine()
            transcribed, detected_lang = eng.transcribe_with_lang(
                wav, sr, model_override=model_override
            )
        scored = score_probe(probe, lang, wav, sr, transcribed, detected_lang)
        results.append(scored)
        weighted_sum += scored["score"] * float(probe["weight"])
        if scored["wrong_language"]:
            drift_count += 1

    overall = round(max(0.0, min(100.0, weighted_sum - drift_count * 10.0)), 1)
    record: dict[str, Any] = {
        "key": benchmark_key(target_type, target_id),
        "target_type": target_type,
        "target_id": target_id,
        "target_name": target_name,
        "language": lang,
        "overall_score": overall,
        "grade": _grade(overall),
        "has_language_drift": drift_count > 0,
        "drift_count": drift_count,
        "probes": results,
        "tested_at": datetime.now(timezone.utc).isoformat(),
    }

    store = load_benchmarks()
    store[record["key"]] = record
    save_benchmarks(store)
    return record
