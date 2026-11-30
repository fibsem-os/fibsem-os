"""Check the comments and docstrings a pull request adds (CONTRIBUTING.md,
"Comments"): a comment gives the reason for the code and nothing that points outside
it. An issue tag, who decided something, or when, belongs in the commit message.

Usage: ``python .github/scripts/check_comments.py [BASE]`` from the repository root;
BASE defaults to the merge base with ``origin/main``. Only lines added since BASE
are read, so older text never fails a pull request that did not write it. Exits 1
with one line per finding on stdout.
"""

from __future__ import annotations

import ast
import io
import re
import subprocess
import sys
import tokenize
from typing import Dict, Iterator, List, Set, Tuple

_DATE = r"(?:20\d\d-\d\d-\d\d|\d{1,2} (?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\b)"
RULES: List[Tuple[re.Pattern, str]] = [
    (
        re.compile(r"\bFIB-\d+\b"),
        "an issue tag: the tracker is private, so say the reason instead",
    ),
    (
        re.compile(rf"\((?:[A-Z][a-z]+'?s?,? )+(?:yes on )?{_DATE}"),
        "who decided and when: keep the reason, drop the name and date",
    ),
    (
        re.compile(rf"\b(?:decided|agreed),? (?:on )?{_DATE}", re.IGNORECASE),
        "when something was decided: keep the reason, drop the date",
    ),
    (
        re.compile(
            rf"\bsim session\b|\bround \d+ [FRO]\d+\b|\(round \d+[,)]"
            rf"|{_DATE} (?:run|session|rehearsal)\b"
            rf"|\b(?:rehearsal|nightly)(?: of|,)? {_DATE}",
            re.IGNORECASE,
        ),
        "a session, review round or dated run: say what was seen, not where",
    ),
]


def added_lines(base: str) -> Dict[str, Set[int]]:
    """The line numbers each Python file gained since *base*, by path."""
    diff = subprocess.run(
        ["git", "diff", "--unified=0", "--diff-filter=d", base, "--", "*.py"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    added: Dict[str, Set[int]] = {}
    path = None
    for line in diff.splitlines():
        if line.startswith("+++ "):
            path = line[6:] if line.startswith("+++ b/") else None
        elif line.startswith("@@") and path:
            start, _, count = line.split("+")[1].split(" ")[0].partition(",")
            first = int(start)
            added.setdefault(path, set()).update(range(first, first + int(count or 1)))
    return added


def prose(source: str) -> Iterator[Tuple[int, str]]:
    """Each line of *source* that is a comment or part of a docstring: its number
    and that text. A string that is not a docstring is code, and is left out."""
    seen: Set[int] = set()
    lines = source.split("\n")
    for node in ast.walk(ast.parse(source)):
        if not isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            continue
        first = node.body[0] if node.body else None
        if (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
        ):
            for number in range(first.lineno, first.end_lineno + 1):
                seen.add(number)
                yield number, lines[number - 1]
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.COMMENT and token.start[0] not in seen:
            yield token.start[0], token.string


def problems(source: str, only: Set[int] | None = None) -> List[Tuple[int, str]]:
    """What is wrong with the comments of *source*, as (line, why); on the lines
    in *only* when given."""
    found: List[Tuple[int, str]] = []
    for number, text in prose(source):
        if only is not None and number not in only:
            continue
        for pattern, why in RULES:
            if pattern.search(text):
                found.append((number, why))
                break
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
    added = added_lines(base)
    failed = 0
    for path in sorted(added):
        try:
            with open(path, encoding="utf-8") as handle:
                found = problems(handle.read(), added[path])
        except (SyntaxError, tokenize.TokenError):
            continue
        for number, why in found:
            failed += 1
            print(f"{path}:{number}: {why}")
    # Said so that a run that read nothing (a wrong base) can be disbelieved.
    print(f"{sum(map(len, added.values()))} added lines in {len(added)} files read")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
