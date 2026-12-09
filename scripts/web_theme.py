"""Write web/src/theme.css and web/src/lib/tokens.ts from fibsem/theme/tokens.py,
so the web app and the Qt app share one palette. A class names a colour as its
CSS variable; a canvas or a chart, which cannot read one, imports it from
tokens.ts. CI runs it and fails on a diff; run it after changing a token."""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fibsem.theme import tokens  # noqa: E402

OUT = ROOT / "web" / "src" / "theme.css"
TS_OUT = ROOT / "web" / "src" / "lib" / "tokens.ts"
_HEX = re.compile(r"^#[0-9a-fA-F]{6}$")


def colours() -> list:
    """Every colour token, by name, in name order."""
    return [
        (name, getattr(tokens, name).lower())
        for name in sorted(vars(tokens))
        if name.isupper()
        and isinstance(getattr(tokens, name), str)
        and _HEX.match(getattr(tokens, name))
    ]


def css() -> str:
    lines = [
        "/* Written by scripts/web_theme.py from fibsem/theme/tokens.py; do not edit. */",
        ":root {",
    ]
    for name, value in colours():
        lines.append(f"  --fibsem-{name.lower().replace('_', '-')}: {value};")
    lines.append("}")
    return "\n".join(lines) + "\n"


def ts() -> str:
    lines = [
        "// Written by scripts/web_theme.py from fibsem/theme/tokens.py; do not edit.",
        "// For a canvas or a chart; a class uses the CSS variable in theme.css.",
    ]
    for name, value in colours():
        lines.append(f'export const {name} = "{value}";')
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    OUT.write_text(css(), encoding="utf-8", newline="\n")
    TS_OUT.write_text(ts(), encoding="utf-8", newline="\n")
