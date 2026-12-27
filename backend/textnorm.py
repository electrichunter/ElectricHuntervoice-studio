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

# Abbreviations per language
_ABBR_RULES: dict[str, list[tuple[re.Pattern[str], str]]] = {
    "tr": [
        (re.compile(r"(?<!\w)vb\.(?=\s|$|[,.;:!?])", re.IGNORECASE), "ve benzeri"),
        (re.compile(r"(?<!\w)vs\.(?=\s|$|[,.;:!?])", re.IGNORECASE), "vesaire"),
        (re.compile(r"(?<!\w)örn\.(?=\s|$|[,.;:!?])", re.IGNORECASE), "örneğin"),
        (re.compile(r"(?<!\w)ör\.(?=\s|$|[,.;:!?])", re.IGNORECASE), "örneğin"),
        (re.compile(r"(?<!\w)bkz\.(?=\s|$|[,.;:!?])", re.IGNORECASE), "bakınız"),
        (re.compile(r"(?<!\w)Dr\.(?=\s|$)"), "Doktor"),
        (re.compile(r"(?<!\w)Prof\.(?=\s|$)"), "Profesör"),
        (re.compile(r"(?<!\w)sn\.(?=\s|$|[,.;:!?])", re.IGNORECASE), "saniye"),
        (re.compile(r"(?<!\w)dk\.(?=\s|$|[,.;:!?])", re.IGNORECASE), "dakika"),
        (re.compile(r"(?<!\w)sa\.(?=\s|$|[,.;:!?])", re.IGNORECASE), "saat"),
        (re.compile(r"(?<!\w)yy\.(?=\s|$|[,.;:!?])", re.IGNORECASE), "yüzyıl"),
    ],
    "en": [
        (re.compile(r"(?<!\w)etc\.(?=\s|$|[,.;:!?])", re.IGNORECASE), "et cetera"),
        (re.compile(r"(?<!\w)e\.g\.(?=\s|$|[,.;:!?])", re.IGNORECASE), "for example"),
        (re.compile(r"(?<!\w)i\.e\.(?=\s|$|[,.;:!?])", re.IGNORECASE), "that is"),
        (re.compile(r"(?<!\w)Dr\.(?=\s|$)"), "Doctor"),
        (re.compile(r"(?<!\w)Prof\.(?=\s|$)"), "Professor"),
        (re.compile(r"(?<!\w)vs\.(?=\s|$|[,.;:!?])", re.IGNORECASE), "versus"),
    ],
    "de": [
        (re.compile(r"(?<!\w)z\.\s*B\.(?=\s|$|[,.;:!?])", re.IGNORECASE), "zum Beispiel"),
        (re.compile(r"(?<!\w)usw\.(?=\s|$|[,.;:!?])", re.IGNORECASE), "und so weiter"),
        (re.compile(r"(?<!\w)bzw\.(?=\s|$|[,.;:!?])", re.IGNORECASE), "beziehungsweise"),
        (re.compile(r"(?<!\w)d\.\s*h\.(?=\s|$|[,.;:!?])", re.IGNORECASE), "das heißt"),
        (re.compile(r"(?<!\w)ca\.(?=\s|$|[,.;:!?])", re.IGNORECASE), "circa"),
        (re.compile(r"(?<!\w)Dr\.(?=\s|$)"), "Doktor"),
        (re.compile(r"(?<!\w)Prof\.(?=\s|$)"), "Professor"),
    ],
}

_PARENS_RE = re.compile(r"\(\s*([^()]+?)\s*\)")
_DASH_RE = re.compile(r"\s*[—–]\s*")
_ELLIPSIS_RE = re.compile(r"…|\.{3,}")
_MULTI_SPACE_RE = re.compile(r"\s+")
_PUNCT_SPACE_RE = re.compile(r"\s+([,.;:!?])")
_DUP_COMMA_RE = re.compile(r",\s*,+")
_COMMA_BEFORE_END_RE = re.compile(r",\s*([.!?;:])")
_THOUSANDS_RE = re.compile(r"\b(\d{1,3})(?:\.(\d{3}))+\b")
_EN_THOUSANDS_RE = re.compile(r"\b(\d{1,3})(?:,(\d{3}))+\b")


def _int_to_tr(n: int) -> str:
    if n < 0:
        return "eksi " + _int_to_tr(-n)
    if n == 0:
        return "sıfır"
    ones = ["", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz"]
    tens = ["", "on", "yirmi", "otuz", "kırk", "elli", "altmış", "yetmiş", "seksen", "doksan"]

    def _under_1000(x: int) -> str:
        parts: list[str] = []
        h = x // 100
        if h == 1:
            parts.append("yüz")
        elif h > 1:
            parts.append(ones[h] + " yüz")
        rem = x % 100
        if rem >= 10:
            parts.append(tens[rem // 10])
        if rem % 10 > 0:
            parts.append(ones[rem % 10])
        return " ".join(parts)

    scales = [(1_000_000_000, "milyar"), (1_000_000, "milyon"), (1_000, "bin")]
    parts: list[str] = []
    rem = n
    for val, label in scales:
        if rem >= val:
            q = rem // val
            rem %= val
            if val == 1_000 and q == 1:
                parts.append("bin")
            else:
                parts.append(_under_1000(q) + " " + label)
    if rem > 0:
        parts.append(_under_1000(rem))
    return " ".join(parts)


def _int_to_en(n: int) -> str:
    if n < 0:
        return "minus " + _int_to_en(-n)
    if n == 0:
        return "zero"
    ones = [
        "", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
        "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
        "seventeen", "eighteen", "nineteen",
    ]
    tens = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]

    def _under_1000(x: int) -> str:
        parts: list[str] = []
        h = x // 100
        if h > 0:
            parts.append(ones[h] + " hundred")
        rem = x % 100
        if 0 < rem < 20:
            parts.append(ones[rem])
        elif rem >= 20:
            t_word = tens[rem // 10]
            if rem % 10 > 0:
                parts.append(f"{t_word} {ones[rem % 10]}")
            else:
                parts.append(t_word)
        return " ".join(parts)

    scales = [(1_000_000_000, "billion"), (1_000_000, "million"), (1_000, "thousand")]
    parts: list[str] = []
    rem = n
    for val, label in scales:
        if rem >= val:
            q = rem // val
            rem %= val
            parts.append(_under_1000(q) + " " + label)
    if rem > 0:
        parts.append(_under_1000(rem))
    return " ".join(parts)


def _int_to_de(n: int) -> str:
    if n < 0:
        return "minus " + _int_to_de(-n)
    if n == 0:
        return "null"
    ones = [
        "", "ein", "zwei", "drei", "vier", "fünf", "sechs", "sieben", "acht", "neun",
        "zehn", "elf", "zwölf", "dreizehn", "vierzehn", "fünfzehn", "sechzehn",
        "siebzehn", "achtzehn", "neunzehn",
    ]
    tens = ["", "", "zwanzig", "dreißig", "vierzig", "fünfzig", "sechzig", "siebzig", "achtzig", "neunzig"]

    def _under_1000(x: int, standalone: bool = True) -> str:
        if x == 1 and standalone:
            return "eins"
        parts = ""
        h = x // 100
        if h > 0:
            parts += ones[h] + "hundert"
        rem = x % 100
        if rem == 1 and standalone:
            parts += "eins"
        elif 0 < rem < 20:
            parts += ones[rem]
        elif rem >= 20:
            u = rem % 10
            t_word = tens[rem // 10]
            if u > 0:
                parts += f"{ones[u]}und{t_word}"
            else:
                parts += t_word
        return parts

    out = ""
    rem = n
    if rem >= 1_000_000_000:
        q = rem // 1_000_000_000
        rem %= 1_000_000_000
        out += ("eine Milliarde " if q == 1 else f"{_under_1000(q, False)} Milliarden ")
    if rem >= 1_000_000:
        q = rem // 1_000_000
        rem %= 1_000_000
        out += ("eine Million " if q == 1 else f"{_under_1000(q, False)} Millionen ")
    if rem >= 1_000:
        q = rem // 1_000
        rem %= 1_000
        out += "eintausend" if q == 1 else f"{_under_1000(q, False)}tausend"
    if rem > 0:
        out += _under_1000(rem, True)
    return out.strip()


def _num_to_words(n: int, lang: str) -> str:
    if lang == "en":
        return _int_to_en(n)
    if lang == "de":
        return _int_to_de(n)
    return _int_to_tr(n)


def _strip_thousands(num_str: str, lang: str) -> str:
    if lang == "en":
        return num_str.replace(",", "")
    return num_str.replace(".", "")


def _parse_int_safe(num_str: str, lang: str) -> int | None:
    cleaned = _strip_thousands(num_str.strip(), lang)
    if not cleaned.isdigit() or len(cleaned) > 12:
        return None
    return int(cleaned)


def _expand_currencies_and_percents(s: str, lang: str) -> str:
    num_pat = r"\d{1,3}(?:[.,]\d{3})+|\d+"

    def _cur(num_raw: str, unit: str) -> str:
        n = _parse_int_safe(num_raw, lang)
        if n is None:
            return f"{num_raw} {unit}"
        return f"{_num_to_words(n, lang)} {unit}"

    if lang == "tr":
        s = re.sub(rf"₺\s*({num_pat})", lambda m: _cur(m.group(1), "Türk lirası"), s)
        s = re.sub(rf"(?<!\w)({num_pat})\s*(?:TL|TRY|₺)(?=\s|$|[,.;:!?])", lambda m: _cur(m.group(1), "Türk lirası"), s, flags=re.IGNORECASE)
        s = re.sub(rf"\$\s*({num_pat})", lambda m: _cur(m.group(1), "dolar"), s)
        s = re.sub(rf"\b({num_pat})\s*USD\b", lambda m: _cur(m.group(1), "dolar"), s, flags=re.IGNORECASE)
        s = re.sub(rf"€\s*({num_pat})", lambda m: _cur(m.group(1), "avro"), s)
        s = re.sub(rf"(?<!\w)({num_pat})\s*(?:EUR|€)(?=\s|$|[,.;:!?])", lambda m: _cur(m.group(1), "avro"), s, flags=re.IGNORECASE)
        s = re.sub(rf"%\s*({num_pat})", lambda m: f"yüzde {_num_to_words(_parse_int_safe(m.group(1), lang) or 0, lang)}", s)
    elif lang == "en":
        s = re.sub(rf"\$\s*({num_pat})", lambda m: _cur(m.group(1), "dollars" if (_parse_int_safe(m.group(1), lang) or 0) != 1 else "dollar"), s)
        s = re.sub(rf"\b({num_pat})\s*USD\b", lambda m: _cur(m.group(1), "dollars" if (_parse_int_safe(m.group(1), lang) or 0) != 1 else "dollar"), s, flags=re.IGNORECASE)
        s = re.sub(rf"(?<!\w)({num_pat})\s*(?:TL|TRY|₺)(?=\s|$|[,.;:!?])", lambda m: _cur(m.group(1), "Turkish lira"), s, flags=re.IGNORECASE)
        s = re.sub(rf"€\s*({num_pat})", lambda m: _cur(m.group(1), "euros" if (_parse_int_safe(m.group(1), lang) or 0) != 1 else "euro"), s)
        s = re.sub(rf"(?<!\w)({num_pat})\s*(?:EUR|€)(?=\s|$|[,.;:!?])", lambda m: _cur(m.group(1), "euros" if (_parse_int_safe(m.group(1), lang) or 0) != 1 else "euro"), s, flags=re.IGNORECASE)
        s = re.sub(rf"({num_pat})\s*%", lambda m: f"{_num_to_words(_parse_int_safe(m.group(1), lang) or 0, lang)} percent", s)
    elif lang == "de":
        s = re.sub(rf"€\s*({num_pat})", lambda m: _cur(m.group(1), "Euro"), s)
        s = re.sub(rf"(?<!\w)({num_pat})\s*(?:EUR|€)(?=\s|$|[,.;:!?])", lambda m: _cur(m.group(1), "Euro"), s, flags=re.IGNORECASE)
        s = re.sub(rf"(?<!\w)({num_pat})\s*(?:TL|TRY|₺)(?=\s|$|[,.;:!?])", lambda m: _cur(m.group(1), "türkische Lira"), s, flags=re.IGNORECASE)
        s = re.sub(rf"\$\s*({num_pat})", lambda m: _cur(m.group(1), "Dollar"), s)
        s = re.sub(rf"\b({num_pat})\s*USD\b", lambda m: _cur(m.group(1), "Dollar"), s, flags=re.IGNORECASE)
        s = re.sub(rf"({num_pat})\s*%", lambda m: f"{_num_to_words(_parse_int_safe(m.group(1), lang) or 0, lang)} Prozent", s)
    return s


def _expand_numbers(s: str, lang: str) -> str:
    # Normalize thousands separators first
    if lang == "en":
        s = _EN_THOUSANDS_RE.sub(lambda m: m.group(0).replace(",", ""), s)
        dec_pat = re.compile(r"\b(\d+)\.(\d+)\b")
        sep_word = "point"
    else:
        s = _THOUSANDS_RE.sub(lambda m: m.group(0).replace(".", ""), s)
        dec_pat = re.compile(r"\b(\d+),(\d+)\b")
        sep_word = "virgül" if lang == "tr" else "Komma"

    def _dec_repl(m: re.Match[str]) -> str:
        whole = int(m.group(1))
        frac = m.group(2)
        if len(m.group(1)) > 9 or len(frac) > 4:
            return m.group(0)
        frac_words = " ".join(_num_to_words(int(ch), lang) for ch in frac)
        return f"{_num_to_words(whole, lang)} {sep_word} {frac_words}"

    s = dec_pat.sub(_dec_repl, s)

    def _int_repl(m: re.Match[str]) -> str:
        tok = m.group(0)
        if len(tok) > 12:
            return tok
        return _num_to_words(int(tok), lang)

    s = re.sub(r"\b\d+\b", _int_repl, s)
    return s


def split_sentences(text: str, max_chars: int = 220) -> list[str]:
    """Split long text at sentence and breath boundaries for natural TTS phrasing."""
    s = (text or "").strip()
    if not s:
        return []
    if len(s) <= max_chars:
        return [s]

    raw_parts = re.split(r"(?<=[.!?])\s+", s)
    chunks: list[str] = []
    cur = ""

    def _push_long(part: str) -> list[str]:
        if len(part) <= max_chars:
            return [part]
        clauses = re.split(r"(?<=[,;:])\s+", part)
        out: list[str] = []
        buf = ""
        for cl in clauses:
            cl = cl.strip()
            if not cl:
                continue
            if not buf:
                buf = cl
            elif len(buf) + 1 + len(cl) <= max_chars:
                buf = f"{buf} {cl}"
            else:
                out.append(buf)
                buf = cl
        if buf:
            out.append(buf)
        # Hard split if a single clause has no punctuation at all
        final: list[str] = []
        for item in out:
            if len(item) <= max_chars:
                final.append(item)
                continue
            words = item.split()
            wbuf = ""
            for w in words:
                if not wbuf:
                    wbuf = w
                elif len(wbuf) + 1 + len(w) <= max_chars:
                    wbuf = f"{wbuf} {w}"
                else:
                    final.append(wbuf)
                    wbuf = w
            if wbuf:
                final.append(wbuf)
        return final

    for part in raw_parts:
        part = part.strip()
        if not part:
            continue
        for sub in _push_long(part):
            if not cur:
                cur = sub
            elif len(cur) + 1 + len(sub) <= max_chars:
                cur = f"{cur} {sub}"
            else:
                chunks.append(cur)
                cur = sub
    if cur:
        chunks.append(cur)
    return chunks


def normalize(text: str, language: str | None = None) -> str:
    """Normalize punctuation, abbreviations, currencies, numbers, and mixed-language
    tech terms so TTS models pronounce sentences cleanly without collapsing."""
    s = (text or "").translate(_TYPO_MAP).strip()
    if not s:
        return ""

    s = _ELLIPSIS_RE.sub(".", s)
    s = _DASH_RE.sub(", ", s)
    s = _PARENS_RE.sub(r", \1,", s)
    s = s.replace('"', "")

    lang = (language or "tr").strip().lower()
    if lang not in ("tr", "en", "de"):
        lang = "tr"

    if lang == "tr":
        s = s.translate(_TR_CIRCUMFLEX)
        for pat, repl in _TR_TECH_PHRASES:
            s = pat.sub(repl, s)
        for pat, repl in _TR_TECH_WORDS:
            s = pat.sub(repl, s)

    for pat, repl in _ABBR_RULES.get(lang, []):
        s = pat.sub(repl, s)

    s = _expand_currencies_and_percents(s, lang)
    s = _expand_numbers(s, lang)

    s = _DUP_COMMA_RE.sub(",", s)
    s = _COMMA_BEFORE_END_RE.sub(r"\1", s)
    s = _PUNCT_SPACE_RE.sub(r"\1", s)
    s = _MULTI_SPACE_RE.sub(" ", s).strip()
    s = re.sub(r"^[,;:\s]+", "", s).strip()
    return s
