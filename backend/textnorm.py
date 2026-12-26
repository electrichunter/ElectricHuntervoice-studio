from __future__ import annotations

import re

_TR_CIRCUMFLEX = str.maketrans(
    {
        "â": "a",
        "Â": "A",
        "î": "i",
        "Î": "I",
        "û": "u",
        "Û": "U",
    }
)

_TYPO_MAP = str.maketrans(
    {
        "\u2019": "'",
        "\u2018": "'",
        "\u02bc": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u00ab": '"',
        "\u00bb": '"',
        "\u00a0": " ",
        "\u200b": "",
        "\ufeff": "",
    }
)

# Multi-word & acronym phonetic expansions for Turkish TTS so mixed English
# terms inside Turkish sentences don't cause language drift or garbled output.
_TR_TECH_PHRASES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bEdge\s+AI\b", re.IGNORECASE), "Ec Ey Ay"),
    (re.compile(r"\bOpen\s+Source\b", re.IGNORECASE), "Opın Sors"),
    (re.compile(r"\bMachine\s+Learning\b", re.IGNORECASE), "Maşin Lörning"),
    (re.compile(r"\bDeep\s+Learning\b", re.IGNORECASE), "Dip Lörning"),
    (re.compile(r"\bVoice\s+Lab\b", re.IGNORECASE), "Voys Leb"),
]

_TR_TECH_WORDS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bAI\b"), "Ey Ay"),
    (re.compile(r"\bTTS\b"), "Ti Ti Es"),
    (re.compile(r"\bASR\b"), "Ey Es Ar"),
    (re.compile(r"\bLLM\b"), "El El Em"),
    (re.compile(r"\bAPI\b"), "Ey Pi Ay"),
    (re.compile(r"\bGPU\b"), "Ci Pi Yu"),
    (re.compile(r"\bCPU\b"), "Si Pi Yu"),
    (re.compile(r"\bVRAM\b"), "Vi Rem"),
    (re.compile(r"\bRAM\b"), "Rem"),
    (re.compile(r"\bLoRA\b", re.IGNORECASE), "Lora"),
    (re.compile(r"\bCUDA\b", re.IGNORECASE), "Kuda"),
    (re.compile(r"\bMP3\b", re.IGNORECASE), "Em Pi Üç"),
    (re.compile(r"\bWAV\b", re.IGNORECASE), "Vav"),
    (re.compile(r"\bPDF\b", re.IGNORECASE), "Pi Di Ef"),
    (re.compile(r"\bURL\b", re.IGNORECASE), "Yu Ar El"),
    (re.compile(r"\bUSB\b", re.IGNORECASE), "Yu Es Bi"),
    (re.compile(r"\bUI\b"), "Yu Ay"),
    (re.compile(r"\bUX\b"), "Yu Eks"),
    (re.compile(r"\bEdge\b", re.IGNORECASE), "Ec"),
    (re.compile(r"\bCloud\b", re.IGNORECASE), "Klaud"),
]

_PARENS_RE = re.compile(r"\(\s*([^()]+?)\s*\)")
_DASH_RE = re.compile(r"\s*[—–]\s*")
_ELLIPSIS_RE = re.compile(r"…|\.{3,}")
_MULTI_SPACE_RE = re.compile(r"\s+")
_PUNCT_SPACE_RE = re.compile(r"\s+([,.;:!?])")
_DUP_COMMA_RE = re.compile(r",\s*,+")
_COMMA_BEFORE_END_RE = re.compile(r",\s*([.!?;:])")


def normalize(text: str, language: str | None = None) -> str:
    """Normalize typographic punctuation, parentheses, and mixed-language tech
    terms so TTS models pronounce sentences cleanly without collapsing."""
    s = (text or "").translate(_TYPO_MAP).strip()
    if not s:
        return ""

    s = _ELLIPSIS_RE.sub(".", s)
    s = _DASH_RE.sub(", ", s)
    # Convert parentheticals into natural spoken clauses
    s = _PARENS_RE.sub(r", \1,", s)
    # Strip quotes that can trigger odd prosody
    s = s.replace('"', "")

    lang = (language or "tr").strip().lower()
    if lang == "tr":
        s = s.translate(_TR_CIRCUMFLEX)
        for pat, repl in _TR_TECH_PHRASES:
            s = pat.sub(repl, s)
        for pat, repl in _TR_TECH_WORDS:
            s = pat.sub(repl, s)

    s = _DUP_COMMA_RE.sub(",", s)
    s = _COMMA_BEFORE_END_RE.sub(r"\1", s)
    s = _PUNCT_SPACE_RE.sub(r"\1", s)
    s = _MULTI_SPACE_RE.sub(" ", s).strip()
    # Strip stray leading comma/period left from formatting
    s = re.sub(r"^[,;:\s]+", "", s).strip()
    return s
