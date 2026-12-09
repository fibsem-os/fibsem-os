"""The web pages' shared pieces, each in one place (CONTRIBUTING.md, "User
interface"):

- Text a person or the agent writes goes through ``Prose`` in
  ``web/src/lib/markdown.tsx``, which renders its Markdown. Keeping its line
  breaks with ``whitespace-pre-wrap`` or ``whitespace-pre-line`` shows the marks
  instead, so those classes are only for a ``<pre>`` that shows code, a log or
  a file as it is.
- A colour is a theme token: its CSS variable in a class, or its constant from
  the generated ``web/src/lib/tokens.ts`` on a canvas or a chart. Never hex.
- A call goes through ``web/src/lib/api.ts``, which carries the token, the
  page's base and the error handling. The evals pages call their own server,
  which has no token, through ``web/src/pages/evals/ui.tsx``.
"""

from __future__ import annotations

import re
from pathlib import Path

WEB = Path(__file__).resolve().parents[1] / "web" / "src"
KEPT = re.compile(r"whitespace-pre-(?:wrap|line)")
TAG = re.compile(r"<([A-Za-z][\w.]*)")
HEX = re.compile(r"#[0-9a-fA-F]{3,8}\b")
FETCH = re.compile(r"\bfetch\(")
GENERATED = {"lib/tokens.ts", "lib/schema.ts"}
CALLERS = {"lib/api.ts", "pages/evals/ui.tsx"}


def sources(suffixes=(".ts", ".tsx")):
    for path in sorted(WEB.rglob("*")):
        name = path.relative_to(WEB).as_posix()
        if path.suffix in suffixes and name not in GENERATED:
            yield name, path.read_text(encoding="utf-8")


def line_of(source: str, at: int) -> int:
    return source.count("\n", 0, at) + 1


def plain_text_boxes() -> list:
    found = []
    for name, source in sources((".tsx",)):
        for match in KEPT.finditer(source):
            tags = TAG.findall(source[: match.start()])
            if not tags or tags[-1] != "pre":
                found.append(f"{name}:{line_of(source, match.start())}")
    return found


def hex_colours() -> list:
    return [
        f"{name}:{line_of(source, match.start())}"
        for name, source in sources()
        for match in HEX.finditer(source)
    ]


def own_fetches() -> list:
    return [
        f"{name}:{line_of(source, match.start())}"
        for name, source in sources()
        if name not in CALLERS
        for match in FETCH.finditer(source)
    ]


def test_written_text_renders_markdown():
    assert plain_text_boxes() == [], (
        "Written text keeps its line breaks as plain text here: render it with "
        "Prose from @/lib/markdown, or use a <pre> for code, a log or a file."
    )


def test_colours_are_theme_tokens():
    assert hex_colours() == [], (
        "A hex colour: use its CSS variable (var(--fibsem-...)) in a class, or "
        "import it from @/lib/tokens; add a token to fibsem/theme/tokens.py and "
        "run scripts/web_theme.py for a new one."
    )


def test_calls_go_through_the_api_helpers():
    assert own_fetches() == [], (
        "A fetch of its own: use api, apiResponse or ownApi from @/lib/api."
    )


def test_the_checks_find_what_they_look_for(tmp_path, monkeypatch):
    (tmp_path / "Page.tsx").write_text(
        '<div className="whitespace-pre-wrap">{note}</div>\n'
        '<pre className="m-0 whitespace-pre-wrap">{log}</pre>\n'
        '<span className="text-[#c4b5fd]" />\n'
        'const r = await fetch("/health");\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(f"{__name__}.WEB", tmp_path)
    assert plain_text_boxes() == ["Page.tsx:1"]
    assert hex_colours() == ["Page.tsx:3"]
    assert own_fetches() == ["Page.tsx:4"]
