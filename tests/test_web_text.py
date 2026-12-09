"""Written text on the web pages goes through ``Prose``.

Text a person or the agent writes (a message, an answer, a brief, a note) is
Markdown, and ``Prose`` in ``web/src/lib/markdown.tsx`` renders it. Keeping
its line breaks with ``whitespace-pre-wrap`` or ``whitespace-pre-line`` shows
the Markdown marks instead, so those classes are only for a ``<pre>`` that
shows code, a log or a file as it is.
"""

from __future__ import annotations

import re
from pathlib import Path

WEB = Path(__file__).resolve().parents[1] / "web" / "src"
KEPT = re.compile(r"whitespace-pre-(?:wrap|line)")
TAG = re.compile(r"<([A-Za-z][\w.]*)")


def offenders() -> list[str]:
    found = []
    for path in sorted(WEB.rglob("*.tsx")):
        source = path.read_text(encoding="utf-8")
        for match in KEPT.finditer(source):
            tags = TAG.findall(source[: match.start()])
            if not tags or tags[-1] != "pre":
                line = source.count("\n", 0, match.start()) + 1
                found.append(f"{path.relative_to(WEB)}:{line}")
    return found


def test_written_text_renders_markdown():
    assert offenders() == [], (
        "Written text keeps its line breaks as plain text here: render it with "
        "Prose from @/lib/markdown, or use a <pre> for code, a log or a file."
    )


def test_the_check_finds_a_plain_text_box(tmp_path, monkeypatch):
    (tmp_path / "Page.tsx").write_text(
        '<div className="whitespace-pre-wrap">{note}</div>\n'
        '<pre className="m-0 whitespace-pre-wrap">{log}</pre>\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(f"{__name__}.WEB", tmp_path)
    assert offenders() == ["Page.tsx:1"]
