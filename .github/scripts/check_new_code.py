"""Check the library lines a pull request adds for three rules in CONTRIBUTING.md
that older code still breaks, so only new lines are held to them:

- a time from ``datetime.now()`` or ``datetime.fromtimestamp()`` with no zone
  ("Times": take it from ``fibsem.util.timestamps``);
- a class attribute whose default is ``now()``, which runs once at import
  ("Times": ``field(default_factory=now)``);
- a hex colour in interface code ("User interface": import the token from
  ``fibsem/theme/tokens.py``).

Usage: ``python .github/scripts/check_new_code.py [BASE]`` from the repository
root; BASE defaults to the merge base with ``origin/main``. Exits 1 with one line
per finding on stdout.
"""

from __future__ import annotations

import ast
import io
import json
import re
import subprocess
import sys
import tokenize
from typing import Dict, List, Set, Tuple

from check_comments import added_lines

ZONELESS = ["DTZ005", "DTZ006"]
NOW_CALLS = {"now", "now_iso"}
HEX = re.compile(r"#(?:[0-9a-fA-F]{8}|[0-9a-fA-F]{6})\b")


def is_library(path: str) -> bool:
    return path.startswith("fibsem/") and path.endswith(".py")


def is_interface(path: str) -> bool:
    return (
        is_library(path)
        and "/ui/" in f"/{path}"
        and not path.startswith("fibsem/theme/")
    )


def zoneless_times(paths: List[str]) -> Dict[str, Set[int]]:
    """The lines ruff finds taking a time with no zone, by path."""
    if not paths:
        return {}
    answer = subprocess.run(
        [
            "ruff",
            "check",
            "--isolated",
            "--select",
            ",".join(ZONELESS),
            "--output-format",
            "json",
            "--exit-zero",
            *paths,
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    found: Dict[str, Set[int]] = {}
    for item in json.loads(answer):
        path = item["filename"].replace("\\", "/")
        for candidate in paths:
            if path.endswith(candidate):
                found.setdefault(candidate, set()).add(item["location"]["row"])
    return found


def now_defaults(source: str) -> Set[int]:
    """The lines of *source* where a class body gives an attribute ``now()`` as
    its default."""
    found: Set[int] = set()
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.ClassDef):
            continue
        for statement in node.body:
            value = getattr(statement, "value", None)
            if not isinstance(statement, (ast.Assign, ast.AnnAssign)):
                continue
            if isinstance(value, ast.Call):
                name = getattr(value.func, "id", None) or getattr(
                    value.func, "attr", None
                )
                if name in NOW_CALLS:
                    found.add(statement.lineno)
    return found


def hex_colours(source: str) -> Set[int]:
    """The lines of *source* that write a colour as hex, outside comments."""
    comment_at: Dict[int, int] = {}
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.COMMENT:
            comment_at[token.start[0]] = token.start[1]
    return {
        number
        for number, line in enumerate(source.split("\n"), start=1)
        if HEX.search(line[: comment_at.get(number, len(line))])
    }


def problems(
    path: str, source: str, only: Set[int], zoneless: Set[int]
) -> List[Tuple[int, str]]:
    found: List[Tuple[int, str]] = []
    for number in sorted(zoneless & only):
        found.append(
            (
                number,
                "a time with no zone: use fibsem.util.timestamps (now, from_posix)",
            )
        )
    try:
        for number in sorted(now_defaults(source) & only):
            found.append(
                (
                    number,
                    "now() as a class default runs once at import: "
                    "use field(default_factory=now)",
                )
            )
    except SyntaxError:
        pass
    if is_interface(path):
        try:
            colours = hex_colours(source)
        except (SyntaxError, tokenize.TokenError):
            colours = set()
        for number in sorted(colours & only):
            found.append(
                (number, "a hex colour: import a token from fibsem/theme/tokens.py")
            )
    return sorted(found)


def main() -> int:
    base = sys.argv[1] if len(sys.argv) > 1 else None
    if base is None:
        base = subprocess.run(
            ["git", "merge-base", "origin/main", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    added = {p: lines for p, lines in added_lines(base).items() if is_library(p)}
    zoneless = zoneless_times(sorted(added))
    failed = 0
    for path in sorted(added):
        with open(path, encoding="utf-8") as handle:
            source = handle.read()
        for number, why in problems(
            path, source, added[path], zoneless.get(path, set())
        ):
            failed += 1
            print(f"{path}:{number}: {why}")
    # Said so that a run that read nothing (a wrong base) can be disbelieved.
    print(
        f"{sum(map(len, added.values()))} added library lines in {len(added)} files read"
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
