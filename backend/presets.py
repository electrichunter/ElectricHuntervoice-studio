from __future__ import annotations

from typing import Any

PRESET_ANCHOR_TEXT = "Merhaba, bugün hava çok güzel ve her şey yolunda gidiyor."

_OMNIVOICE_PRESETS: list[dict[str, Any]] = [
    {
        "id": "preset:auto",
        "name": "Varsayılan",
        "instruct": "",
        "gender": "auto",
        "style_key": "auto",
        "seed": 1001,
        "model_id": "mid2",
        "source_type": "preset",
    },
    {
        "id": "preset:ahmet",
        "name": "Ahmet",
        "instruct": "male, young adult, moderate pitch",
        "gender": "male",
        "style_key": "ahmet",
        "seed": 1002,
        "model_id": "mid2",
        "source_type": "preset",
    },
    {
        "id": "preset:emel",
        "name": "Emel",
        "instruct": "female, young adult, moderate pitch",
        "gender": "female",
        "style_key": "emel",
        "seed": 1003,
        "model_id": "mid2",
        "source_type": "preset",
    },
    {
        "id": "preset:kemal",
        "name": "Kemal",
        "instruct": "male, middle-aged, low pitch",
        "gender": "male",
        "style_key": "kemal",
        "seed": 1004,
        "model_id": "mid2",
        "source_type": "preset",
    },
    {
        "id": "preset:zeynep",
        "name": "Zeynep",
        "instruct": "female, middle-aged, low pitch",
        "gender": "female",
        "style_key": "zeynep",
        "seed": 1005,
        "model_id": "mid2",
        "source_type": "preset",
    },
    {
        "id": "preset:deniz",
        "name": "Deniz",
        "instruct": "female, young adult, high pitch",
        "gender": "female",
        "style_key": "deniz",
        "seed": 1006,
        "model_id": "mid2",
        "source_type": "preset",
    },
    {
        "id": "preset:can",
        "name": "Can",
        "instruct": "male, teenager, moderate pitch",
        "gender": "male",
        "style_key": "can",
        "seed": 1007,
        "model_id": "mid2",
        "source_type": "preset",
    },
    {
        "id": "preset:fisilti",
        "name": "Fısıltı",
        "instruct": "female, young adult, whisper",
        "gender": "female",
        "style_key": "fisilti",
        "seed": 1008,
        "model_id": "mid2",
        "source_type": "preset",
    },
]

_LITE_PRESETS: list[dict[str, Any]] = [
    {
        "id": "preset:auto",
        "name": "Varsayılan",
        "instruct": "",
        "gender": "auto",
        "style_key": "auto",
        "seed": 2001,
        "model_id": "lite",
        "source_type": "preset",
    },
    {
        "id": "preset:lite_neutral",
        "name": "OpenVoice Doğal",
        "instruct": "neutral, clear",
        "gender": "auto",
        "style_key": "lite_neutral",
        "seed": 2002,
        "model_id": "lite",
        "source_type": "preset",
    },
    {
        "id": "preset:lite_warm",
        "name": "OpenVoice Samimi",
        "instruct": "friendly, warm",
        "gender": "female",
        "style_key": "lite_warm",
        "seed": 2003,
        "model_id": "lite",
        "source_type": "preset",
    },
    {
        "id": "preset:lite_whisper",
        "name": "OpenVoice Fısıltı",
        "instruct": "whispering, soft",
        "gender": "female",
        "style_key": "lite_whisper",
        "seed": 2004,
        "model_id": "lite",
        "source_type": "preset",
    },
]

_XTTS_PRESETS: list[dict[str, Any]] = [
    {
        "id": "preset:auto",
        "name": "Varsayılan",
        "instruct": "",
        "gender": "auto",
        "style_key": "auto",
        "seed": 3001,
        "model_id": "mid1",
        "source_type": "preset",
    },
    {
        "id": "preset:xtts_claribel",
        "name": "Claribel",
        "instruct": "female, warm, multilingual",
        "gender": "female",
        "style_key": "xtts_claribel",
        "seed": 3002,
        "model_id": "mid1",
        "source_type": "preset",
    },
    {
        "id": "preset:xtts_damien",
        "name": "Damien",
        "instruct": "male, deep, multilingual",
        "gender": "male",
        "style_key": "xtts_damien",
        "seed": 3003,
        "model_id": "mid1",
        "source_type": "preset",
    },
    {
        "id": "preset:xtts_ana",
        "name": "Ana",
        "instruct": "female, bright, multilingual",
        "gender": "female",
        "style_key": "xtts_ana",
        "seed": 3004,
        "model_id": "mid1",
        "source_type": "preset",
    },
    {
        "id": "preset:xtts_craig",
        "name": "Craig",
        "instruct": "male, moderate, multilingual",
        "gender": "male",
        "style_key": "xtts_craig",
        "seed": 3005,
        "model_id": "mid1",
        "source_type": "preset",
    },
]

_CHATTERBOX_PRESETS: list[dict[str, Any]] = [
    {
        "id": "preset:auto",
        "name": "Varsayılan",
        "instruct": "",
        "gender": "auto",
        "style_key": "auto",
        "seed": 4001,
        "model_id": "pro",
        "source_type": "preset",
    },
    {
        "id": "preset:pro_narrator",
        "name": "Stüdyo Anlatıcı",
        "instruct": "male, studio narrator, rich tone",
        "gender": "male",
        "style_key": "pro_narrator",
        "seed": 4002,
        "model_id": "pro",
        "source_type": "preset",
    },
    {
        "id": "preset:pro_warm",
        "name": "Stüdyo Sıcak",
        "instruct": "female, studio warm, expressive",
        "gender": "female",
        "style_key": "pro_warm",
        "seed": 4003,
        "model_id": "pro",
        "source_type": "preset",
    },
    {
        "id": "preset:pro_expressive",
        "name": "Stüdyo İfadeli",
        "instruct": "expressive, dynamic prosody",
        "gender": "auto",
        "style_key": "pro_expressive",
        "seed": 4004,
        "model_id": "pro",
        "source_type": "preset",
    },
]

_LOCAL_MODEL_PRESETS: list[dict[str, Any]] = [
    {
        "id": "preset:auto",
        "name": "Varsayılan",
        "instruct": "",
        "gender": "auto",
        "style_key": "auto",
        "seed": 5001,
        "model_id": "local",
        "source_type": "preset",
    },
]

# Backward-compatible default export (OmniVoice built-in voices)
PRESET_VOICES: list[dict[str, Any]] = _OMNIVOICE_PRESETS

_MODEL_PRESETS: dict[str, list[dict[str, Any]]] = {
    "lite": _LITE_PRESETS,
    "mid1": _XTTS_PRESETS,
    "mid2": _OMNIVOICE_PRESETS,
    "pro": _CHATTERBOX_PRESETS,
}

_ALL_BY_ID: dict[str, dict[str, Any]] = {}
for _grp in (_OMNIVOICE_PRESETS, _LITE_PRESETS, _XTTS_PRESETS, _CHATTERBOX_PRESETS):
    for _p in _grp:
        _ALL_BY_ID.setdefault(_p["id"], _p)


def is_preset_id(voice_id: str | None) -> bool:
    return bool(voice_id and str(voice_id).startswith("preset:"))


def get_preset(preset_id: str, model_id: str | None = None) -> dict[str, Any] | None:
    pid = (preset_id or "").strip().lower()
    if model_id:
        for p in list_presets(model_id):
            if p["id"] == pid:
                return dict(p)
    p = _ALL_BY_ID.get(pid)
    return dict(p) if p is not None else None


def list_presets(model_id: str | None = None) -> list[dict[str, Any]]:
    mid = (model_id or "").strip().lower()
    if mid.startswith("local:"):
        return [dict(p) for p in _LOCAL_MODEL_PRESETS]
    grp = _MODEL_PRESETS.get(mid) or _OMNIVOICE_PRESETS
    return [dict(p) for p in grp]
