from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FE = ROOT / "frontend"

ALLOWED_HEX = {"FAF9F6", "F2F0EC", "FFFFFF", "18181B", "F97316", "EA580C", "FFF1E6", "1E3A8A", "172554", "16A34A"}


def flatten(obj: dict, prefix: str = "") -> set[str]:
    keys: set[str] = set()
    for k, v in obj.items():
        full = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            keys |= flatten(v, full)
        else:
            keys.add(full)
    return keys


def check_i18n() -> list[str]:
    errors: list[str] = []
    langs = {}
    for code in ("tr", "en", "de"):
        p = FE / "i18n" / f"{code}.json"
        langs[code] = json.loads(p.read_text(encoding="utf-8"))

    sets = {c: flatten(d) for c, d in langs.items()}
    base = sets["tr"]
    for code in ("en", "de"):
        if sets[code] != base:
            missing = sorted(base - sets[code])
            extra = sorted(sets[code] - base)
            errors.append(f"i18n mismatch ({code}): missing={missing} extra={extra}")

    # Collect HTML data-i18n* keys
    html = (FE / "index.html").read_text(encoding="utf-8")
    used = set(re.findall(r'data-i18n(?:-[a-z]+)?="([^"]+)"', html))

    # Collect literal t('...') / t("...") / tRaw('...') keys from JS
    for jf in (FE / "js").glob("*.js"):
        src = jf.read_text(encoding="utf-8")
        for m in re.finditer(r'\bt(?:Raw)?\(\s*[\'"]([a-zA-Z0-9_.]+)[\'"]', src):
            used.add(m.group(1))

    for key in sorted(used):
        for code in ("tr", "en", "de"):
            if key not in sets[code]:
                errors.append(f"missing i18n key '{key}' in {code}.json")
    return errors


def check_css() -> tuple[list[str], list[str]]:
    errors: list[str] = []
    accent_uses: list[str] = []
    css_path = FE / "css" / "style.css"
    css = css_path.read_text(encoding="utf-8")

    # Hex colors
    for m in re.finditer(r"#([0-9a-fA-F]{3,8})\b", css):
        hx = m.group(1).upper()
        if hx not in ALLOWED_HEX:
            errors.append(f"disallowed hex #{hx}")

    # rgba colors must be based on 24,24,27
    for m in re.finditer(r"rgba\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,", css):
        rgb = (m.group(1), m.group(2), m.group(3))
        if rgb != ("24", "24", "27"):
            errors.append(f"disallowed rgba{rgb}")

    # Strict spacing grid on padding|margin|gap|row-gap|column-gap
    prop_re = re.compile(r"^\s*(padding|margin|gap|row-gap|column-gap)(?:-[a-z]+)?\s*:\s*([^;]+);", re.IGNORECASE)
    lines = css.splitlines()
    for idx, line in enumerate(lines, start=1):
        m = prop_re.match(line)
        if not m:
            continue
        val = m.group(2).strip()
        # Strip var(--space-sm|md|lg), calc(...), auto, 0
        cleaned = re.sub(r"var\(--space-(?:sm|md|lg)\)", "", val)
        cleaned = re.sub(r"calc\([^)]*\)", "", cleaned)
        cleaned = re.sub(r"\b(?:0|auto)\b", "", cleaned)
        cleaned = cleaned.strip()
        if cleaned:
            errors.append(f"style.css:{idx}: non-grid spacing '{line.strip()}'")

    # List selectors referencing --accent
    selector = ""
    for line in lines:
        s = line.strip()
        if "{" in s and not s.startswith("@"):
            selector = s.split("{")[0].strip()
        if "--accent" in s and not s.startswith("--accent"):
            accent_uses.append(f"{selector} -> {s}")

    return errors, accent_uses


def main() -> int:
    errs = check_i18n()
    css_errs, accent_uses = check_css()
    errs.extend(css_errs)

    print("Accent usages:")
    for u in accent_uses:
        print(f"  {u}")

    if errs:
        for e in errs:
            print(f"[FAIL] {e}")
        return 1
    print("[PASS] check_static (i18n, palette, 8px spacing grid)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
