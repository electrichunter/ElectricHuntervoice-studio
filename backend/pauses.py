from __future__ import annotations

import re
from typing import Any

MAX_PAUSE_SECONDS = 30.0

_PAUSE_RE = re.compile(
    r"\[\s*(?:bekle|pause|wait|warte|break)\s*:\s*(\d+(?:[.,]\d+)?)\s*(?:s|sn|sec|saniye)?\s*\]",
    re.IGNORECASE,
)


def parse(text: str) -> list[dict[str, Any]]:
    """Parse text with inline pause tags like [bekle: 1.5s] into ordered segments."""
    if not text or not text.strip():
        return []

    segments: list[dict[str, Any]] = []
    pos = 0

    for m in _PAUSE_RE.finditer(text):
        before = text[pos : m.start()].strip()
        if before:
            segments.append({"type": "speech", "text": before})

        raw_val = m.group(1).replace(",", ".")
        try:
            sec = float(raw_val)
        except ValueError:
            sec = 0.0
        sec = max(0.0, min(MAX_PAUSE_SECONDS, sec))

        if sec > 0.0:
            if segments and segments[-1]["type"] == "pause":
                segments[-1]["seconds"] = min(
                    MAX_PAUSE_SECONDS,
                    round(segments[-1]["seconds"] + sec, 4),
                )
            else:
                segments.append({"type": "pause", "seconds": round(sec, 4)})

        pos = m.end()

    tail = text[pos:].strip()
    if tail:
        segments.append({"type": "speech", "text": tail})

    return segments
