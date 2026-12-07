"""Check that no file or function is over its size limit (CONTRIBUTING.md, "Checks").

A Python file may be 2,000 lines (a test file 3,000) and a function 100. The ones
already over a limit are listed in ``size_baseline.json`` beside this script with the
size they had; each may shrink, may grow by ten lines and no more, and a new one may
not join them. The list only gets shorter: one that shrank, or is back inside its
limit, fails the check until ``--update`` lowers or drops it.

Usage, from the repository root:

    python .github/scripts/check_sizes.py            # check; exits 1 with the reasons
    python .github/scripts/check_sizes.py --update   # rewrite the baseline, smaller only
    python .github/scripts/check_sizes.py --flags A.py B.py   # also note, for these
        files, a file over 1,000 lines or a function over 50: said, never a failure
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

FILE_LIMIT = 2000
TEST_FILE_LIMIT = 3000
FILE_FLAG = 1000
FUNCTION_LIMIT = 100
FUNCTION_FLAG = 50
# A listed file or function may pass its listed size by this much: a wrapped line or
# an added log call is not the growth the list is there to stop.
SLACK = 10

ROOT = Path(__file__).resolve().parents[2]
BASELINE = Path(__file__).with_name("size_baseline.json")
# Vendored code is not ours to split.
SKIPPED = ("external/",)


def file_limit(path: str) -> int:
    return TEST_FILE_LIMIT if path.startswith("tests/") else FILE_LIMIT


def functions(source: str) -> Iterator[Tuple[str, int]]:
    """Each function of *source*: its dotted name inside the file and its lines."""

    def walk(node: ast.AST, prefix: str) -> Iterator[Tuple[str, int]]:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = prefix + child.name
                yield name, child.end_lineno - child.lineno + 1
                yield from walk(child, name + ".")
            elif isinstance(child, ast.ClassDef):
                yield from walk(child, prefix + child.name + ".")
            else:
                yield from walk(child, prefix)

    yield from walk(ast.parse(source), "")


def measure(paths: List[str]) -> Tuple[Dict[str, int], Dict[str, int]]:
    """The lines of each file, and of each function as ``path::name``. Two functions
    of one name in a file count as the longer."""
    files: Dict[str, int] = {}
    funcs: Dict[str, int] = {}
    for path in paths:
        try:
            source = (ROOT / path).read_text(encoding="utf-8")
            found = list(functions(source))
        except (OSError, SyntaxError, UnicodeDecodeError):
            continue
        files[path] = source.count("\n") + (not source.endswith("\n"))
        for name, lines in found:
            key = f"{path}::{name}"
            funcs[key] = max(lines, funcs.get(key, 0))
    return files, funcs


def problems(
    files: Dict[str, int],
    funcs: Dict[str, int],
    baseline: Dict[str, Dict[str, int]],
) -> List[str]:
    """Why the tree is over its limits; empty when it is not."""
    found: List[str] = []
    for path, lines in sorted(files.items()):
        listed = baseline["files"].get(path)
        allowed = max(file_limit(path), listed + SLACK if listed else 0)
        if lines > allowed:
            found.append(
                f"{path}: {lines} lines, over {allowed}: split it, or move code out"
            )
    for key, lines in sorted(funcs.items()):
        listed = baseline["functions"].get(key)
        allowed = max(FUNCTION_LIMIT, listed + SLACK if listed else 0)
        if lines > allowed:
            path, _, name = key.partition("::")
            found.append(
                f"{path}: {name} is {lines} lines, over {allowed}: break it up"
            )
    return found


def stale(
    files: Dict[str, int],
    funcs: Dict[str, int],
    baseline: Dict[str, Dict[str, int]],
) -> List[str]:
    """The listed entries that shrank or are back inside their limit: the list is
    lowered as they shrink, so a later change cannot grow them back for free."""
    new = shrunk(files, funcs, baseline)
    found: List[str] = []
    for kind in ("files", "functions"):
        for key, listed in sorted(baseline[kind].items()):
            now = new[kind].get(key)
            if now is None:
                found.append(f"{key}: back inside its limit, so off the list")
            elif now < listed:
                found.append(f"{key}: {now} lines, listed at {listed}")
    if found:
        found.append("run: python .github/scripts/check_sizes.py --update")
    return found


def flags(files: Dict[str, int], funcs: Dict[str, int], only: List[str]) -> List[str]:
    """What in the files of *only* is past a flag and still inside its limit."""
    said: List[str] = []
    for path in sorted(set(only) & set(files)):
        if files[path] > FILE_FLAG:
            said.append(f"{path}: {files[path]} lines (aim for {FILE_FLAG})")
        for key, lines in sorted(funcs.items()):
            if key.startswith(path + "::") and lines > FUNCTION_FLAG:
                name = key.partition("::")[2]
                said.append(
                    f"{path}: {name} is {lines} lines (aim for {FUNCTION_FLAG})"
                )
    return said


def shrunk(
    files: Dict[str, int],
    funcs: Dict[str, int],
    baseline: Dict[str, Dict[str, int]],
) -> Dict[str, Dict[str, int]]:
    """*baseline* with each entry at its size now when that is smaller, and without
    the ones back inside their limit. Nothing is added and nothing grows."""
    kept_files = {
        path: min(lines, files[path])
        for path, lines in baseline["files"].items()
        if files.get(path, 0) > file_limit(path)
    }
    kept_funcs = {
        key: min(lines, funcs[key])
        for key, lines in baseline["functions"].items()
        if funcs.get(key, 0) > FUNCTION_LIMIT
    }
    return {"files": kept_files, "functions": kept_funcs}


def tracked() -> List[str]:
    listed = subprocess.run(
        ["git", "ls-files", "*.py"],
        check=True,
        capture_output=True,
        text=True,
        cwd=ROOT,
    ).stdout.split("\n")
    return [path for path in listed if path and not path.startswith(SKIPPED)]


def main(argv: List[str]) -> int:
    files, funcs = measure(tracked())
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    if "--update" in argv:
        new = shrunk(files, funcs, baseline)
        BASELINE.write_text(
            json.dumps(new, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(f"baseline: {len(new['files'])} files, {len(new['functions'])} functions")
        return 0
    if "--flags" in argv:
        for line in flags(files, funcs, argv[argv.index("--flags") + 1 :]):
            # A GitHub annotation on the pull request, and a plain line elsewhere.
            print(f"::warning::{line}")
    found = problems(files, funcs, baseline) + stale(files, funcs, baseline)
    for line in found:
        print(line)
    # Said so that a run that read nothing can be disbelieved.
    print(f"{len(files)} files and {len(funcs)} functions measured")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
