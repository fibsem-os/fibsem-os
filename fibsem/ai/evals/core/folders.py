"""The folders the eval server reads: runs, cases and lab runs.

The list lives in a small YAML file (``~/.fibsem/evals/folders.yaml``) that the
server reads again on every request, so a folder added with ``evals folders
add`` or from the page shows without a restart. Folders given to ``serve`` on
the command line are added for that session only.

    runs:
      - ~/fibsem-evals/runs
    cases:
      - ~/fibsem-evals/cases
    lab:
      - ~/fibsem-evals/lab
"""

import hashlib
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Union

import yaml

KINDS = ("runs", "cases", "lab")

# Where the list is kept; tests and other setups point elsewhere with the
# environment variable.
ENV = "FIBSEM_EVALS_FOLDERS"
DEFAULT = Path("~/.fibsem/evals/folders.yaml")

Roots = Union[None, Path, str, Iterable[Union[Path, str]]]


class FolderError(ValueError):
    """A folder that cannot be added or removed, said why."""


def list_file() -> Path:
    return Path(os.environ.get(ENV) or DEFAULT).expanduser()


def paths(roots: Roots) -> List[Path]:
    """*roots* (none, one folder or several) as resolved folders, each once,
    in order."""
    if roots is None:
        return []
    if isinstance(roots, (str, Path)):
        roots = [roots]
    out: List[Path] = []
    for root in roots:
        path = Path(root).expanduser().resolve()
        if path not in out:
            out.append(path)
    return out


def tag(folder: Path) -> str:
    """A short, stable name for *folder*, used to tell apart cases with the
    same id in two folders."""
    return hashlib.sha1(str(folder).encode("utf-8")).hexdigest()[:8]


def read(path: Optional[Path] = None) -> Dict[str, List[str]]:
    """The saved list, as written (paths not resolved); empty when there is
    no file or it cannot be read."""
    path = path or list_file()
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    return {
        kind: [str(p) for p in (data.get(kind) or []) if isinstance(p, str)]
        for kind in KINDS
    }


def _write(listed: Dict[str, List[str]], path: Optional[Path] = None) -> None:
    path = path or list_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump({k: listed[k] for k in KINDS if listed[k]}, sort_keys=False)
    temp = path.with_suffix(".tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def _kind(kind: str) -> str:
    if kind not in KINDS:
        raise FolderError(f"unknown kind {kind!r}: one of {', '.join(KINDS)}")
    return kind


def add(kind: str, folder: Union[Path, str], path: Optional[Path] = None) -> Path:
    """Add *folder* to the saved list of *kind*; refuses one that is not a
    folder. Returns it resolved."""
    _kind(kind)
    found = Path(folder).expanduser().resolve()
    if not found.is_dir():
        raise FolderError(f"no folder at {found}")
    listed = read(path)
    if found not in paths(listed[kind]):
        listed[kind].append(str(found))
        _write(listed, path)
    return found


def remove(kind: str, folder: Union[Path, str], path: Optional[Path] = None) -> None:
    """Take *folder* off the saved list of *kind*; nothing on disk changes."""
    _kind(kind)
    gone = Path(folder).expanduser().resolve()
    listed = read(path)
    kept = [p for p in listed[kind] if Path(p).expanduser().resolve() != gone]
    if len(kept) == len(listed[kind]):
        raise FolderError(f"{gone} is not in the {kind} list")
    listed[kind] = kept
    _write(listed, path)


class Folders:
    """The folders a server reads: the saved list, read again on each call,
    then those given for this session only."""

    def __init__(
        self,
        session: Optional[Dict[str, Roots]] = None,
        path: Optional[Path] = None,
    ):
        self.session = {kind: paths((session or {}).get(kind)) for kind in KINDS}
        self.path = path

    def of(self, kind: str) -> List[Path]:
        """Every *kind* folder, saved first, each once; ones that are gone
        are left out."""
        saved = paths(read(self.path)[_kind(kind)])
        both = saved + [p for p in self.session[kind] if p not in saved]
        return [p for p in both if p.is_dir()]

    def runs(self) -> List[Path]:
        return self.of("runs")

    def cases(self) -> List[Path]:
        return self.of("cases")

    def lab(self) -> List[Path]:
        return self.of("lab")

    def listing(self) -> Dict[str, object]:
        """Each kind's folders for the page: where each came from and
        whether it is there."""
        saved = read(self.path)
        out: Dict[str, object] = {"file": str(self.path or list_file())}
        for kind in KINDS:
            rows = [
                {"path": str(p), "saved": True, "found": p.is_dir()}
                for p in paths(saved[kind])
            ]
            known = {r["path"] for r in rows}
            rows += [
                {"path": str(p), "saved": False, "found": p.is_dir()}
                for p in self.session[kind]
                if str(p) not in known
            ]
            out[kind] = rows
        return out
