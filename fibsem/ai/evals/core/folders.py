"""The folders the eval server reads.

One list of folders, kept in a small YAML file (``~/.fibsem/evals/folders.yaml``)
that the server reads again on every request, so a folder added with ``evals
folders add`` or from the page shows without a restart. A folder is not told
what it holds: the server looks in every one for runs (``run.json`` /
``result.json``), cases (``case.yaml``) and lab runs, and shows what it found.
Folders given to ``serve`` on the command line are added for that session only.

    folders:
      - ~/fibsem-evals/runs
      - ~/fibsem-evals/cases
"""

import hashlib
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Union

import yaml

# Where the list is kept; tests and other setups point elsewhere with the
# environment variable.
ENV = "FIBSEM_EVALS_FOLDERS"
DEFAULT = Path("~/.fibsem/evals/folders.yaml")
KEY = "folders"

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


def read(path: Optional[Path] = None) -> List[str]:
    """The saved list, as written (paths not resolved); empty when there is
    no file or it cannot be read."""
    path = path or list_file()
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        data = {}
    listed = data.get(KEY) if isinstance(data, dict) else None
    return [str(p) for p in (listed or []) if isinstance(p, str)]


def _write(listed: List[str], path: Optional[Path] = None) -> None:
    path = path or list_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(yaml.safe_dump({KEY: listed}, sort_keys=False), encoding="utf-8")
    temp.replace(path)


def add(folder: Union[Path, str], path: Optional[Path] = None) -> Path:
    """Add *folder* to the saved list; refuses one that is not a folder.
    Returns it resolved."""
    found = Path(folder).expanduser().resolve()
    if not found.is_dir():
        raise FolderError(f"no folder at {found}")
    listed = read(path)
    if found not in paths(listed):
        _write(listed + [str(found)], path)
    return found


def remove(folder: Union[Path, str], path: Optional[Path] = None) -> None:
    """Take *folder* off the saved list; nothing on disk changes."""
    gone = Path(folder).expanduser().resolve()
    listed = read(path)
    kept = [p for p in listed if Path(p).expanduser().resolve() != gone]
    if len(kept) == len(listed):
        raise FolderError(f"{gone} is not in the list")
    _write(kept, path)


def named(name: str, listed: "Folders") -> Path:
    """The listed folder called *name*; with none, one made beside the first
    listed folder and added to the saved list, so a first save needs no setup."""
    found = listed.all()
    for root in found:
        if root.name == name:
            return root
    if not found:
        raise FolderError(f"no folders listed: add one under Folders for {name}")
    made = found[0].parent / name
    made.mkdir(exist_ok=True)
    return add(made, listed.path)


class Folders:
    """The folders a server reads: the saved list, read again on each call,
    then those given for this session only."""

    def __init__(self, session: Roots = None, path: Optional[Path] = None):
        self.session = paths(session)
        self.path = path

    def all(self) -> List[Path]:
        """Every folder, saved first, each once; ones that are gone are left
        out."""
        saved = paths(read(self.path))
        both = saved + [p for p in self.session if p not in saved]
        return [p for p in both if p.is_dir()]

    def rows(self) -> List[Dict[str, object]]:
        """Each folder for the page: its path, whether it is saved (or for
        this server only) and whether it is there."""
        saved = paths(read(self.path))
        rows: List[Dict[str, object]] = [
            {"path": str(p), "saved": True, "found": p.is_dir()} for p in saved
        ]
        rows += [
            {"path": str(p), "saved": False, "found": p.is_dir()}
            for p in self.session
            if p not in saved
        ]
        return rows
