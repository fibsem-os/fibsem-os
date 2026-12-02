"""Point imports of moved fibsem modules at their new names.

    python scripts/codemods/moved_modules.py [PATH ...]   # default: the repo

Each entry in `MOVES` is a module that moved, old name to new. Dotted names
(``fibsem.old.mod``, in imports, ``mock.patch`` strings and docs) and
``from fibsem.old import mod`` are rewritten; a ``from`` line naming several
modules is split so each comes from its own package. Repo paths in the size
baseline, the local-imports list and docs follow too; the changelog keeps
the names each release had, and the shims' own test keeps the old names.
Generated files (``web/src/lib/schema.ts``) are regenerated, not rewritten.
A file that still names a moved module afterwards is listed, and the run
exits 1. Run `ruff check --fix` and `ruff format` on the changed files after
it. It is idempotent, so a branch made before a move can run it after
merging main.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

MOVES = {
    "fibsem.workflows.attention": "fibsem.structures.attention",
    "fibsem.workflows.config_patch": "fibsem.structures.config_patch",
    "fibsem.workflows.evidence": "fibsem.imaging.evidence",
    "fibsem.workflows.saved_format": "fibsem.codec.saved_format",
    "fibsem.server.agent.files": "fibsem.ai.agent.files",
    "fibsem.server.agent.process": "fibsem.gateway.agent_process",
    "fibsem.server.discovery": "fibsem.api.discovery",
    "fibsem.server.images": "fibsem.api.images",
    "fibsem.server.operator_token": "fibsem.api.operator_token",
    "fibsem.ai.agent.catalog": "fibsem.api.catalog",
    "fibsem.server.parts": "fibsem.api.parts",
    "fibsem.server.responses": "fibsem.api.responses",
    "fibsem.ai.agent.levels": "fibsem.server.access.levels",
    "fibsem.ai.agent.calls": "fibsem.server.access.calls",
    "fibsem.ai.agent.blocklist": "fibsem.server.access.blocklist",
    "fibsem.ai.agent.report": "fibsem.api.report",
    "fibsem.workflows.session": "fibsem.applications.session",
    "fibsem.server.headless": "fibsem.applications.headless",
    "fibsem.server.microscope_server": "fibsem.applications.microscope_server",
    "fibsem.records": "fibsem.gateway.records",
    "fibsem.server.notifications": "fibsem.gateway.notifications",
}
SUFFIXES = {".py", ".md", ".json", ".txt", ".toml", ".yml", ".yaml"}
SKIP_DIRS = {".git", "external", "node_modules", "build", "dist", ".venv", "venv"}
KEEP = {"CHANGES.md", "tests/test_moved_modules.py"}
SHIMS = {"/".join(old.split(".")) + ".py" for old in MOVES} | {
    "/".join(old.split(".")) + "/__init__.py" for old in MOVES
}
FROM_LINE = re.compile(
    r"^(\s*)from ([\w.]+) import (?:\(([\w, \n]+?),?\s*\)|([\w, ]+))$", re.M
)


def _path(module: str) -> str:
    return "/".join(module.split(".")) + ".py"


def _split_from(match: re.Match) -> str:
    indent, package, wrapped, plain = match.groups()
    names = [name.strip() for name in (wrapped or plain).split(",") if name.strip()]
    by_package = {}
    for name in names:
        moved = MOVES.get(f"{package}.{name.split(' as ')[0].strip()}")
        target = moved.rpartition(".")[0] if moved else package
        by_package.setdefault(target, []).append(name)
    if list(by_package) == [package]:
        return match.group(0)
    return "\n".join(
        f"{indent}from {target} import {', '.join(group)}"
        for target, group in by_package.items()
    )


def rewrite(text: str, paths: bool = True) -> str:
    """*text* with the moved modules' new names, and their new paths unless
    *paths* is false."""
    text = FROM_LINE.sub(_split_from, text)
    for old, new in MOVES.items():
        text = re.sub(rf"\b{re.escape(old)}\b", new, text)
        if paths:
            text = text.replace(_path(old), _path(new))
            text = text.replace(_path(old)[:-3] + "/", _path(new)[:-3] + "/")
    return text


def _still_names(text: str) -> bool:
    """Whether *text* still names a moved module, by its dotted name or in a
    ``from`` import of its old package, wrapped or not."""
    for old in MOVES:
        package, _, name = old.rpartition(".")
        if re.search(rf"\b{re.escape(old)}\b", text) or re.search(
            rf"^\s*from {re.escape(package)} import "
            rf"(?:\([^)]*\b{name}\b|[^\n(]*\b{name}\b)",
            text,
            re.M,
        ):
            return True
    return False


def _tracked(root: Path):
    """The files git tracks under *root*, or None outside a checkout."""
    try:
        listed = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z"],
            capture_output=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return [root / name for name in listed.decode().split("\0") if name]


def _files(roots):
    """The files to rewrite: those git tracks, so generated and local files
    are left alone; every file under a folder outside a checkout."""
    for root in roots:
        if root.is_file():
            yield root
            continue
        found = _tracked(root)
        for path in found if found is not None else root.rglob("*"):
            if path.suffix in SUFFIXES and not SKIP_DIRS & set(path.parts):
                yield path


def main(argv) -> int:
    repo = Path(__file__).resolve().parents[2]
    roots = [Path(arg) for arg in argv] or [repo]
    this = Path(__file__).resolve()
    left = []
    for path in _files(roots):
        name = (
            path.resolve().relative_to(repo).as_posix()
            if path.resolve().is_relative_to(repo)
            else ""
        )
        # The changelog keeps each release's names; the shims and their test
        # name the old modules on purpose.
        if path.resolve() == this or name in SHIMS or name in KEEP:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        # The layering guard lists the old files by path: the shims left there.
        new = rewrite(text, paths=name != "tests/test_layering.py")
        if new != text:
            path.write_text(new, encoding="utf-8")
            print(path)
        if _still_names(new):
            left.append(path)
    for path in left:
        print(f"still names a moved module: {path}", file=sys.stderr)
    return 1 if left else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
