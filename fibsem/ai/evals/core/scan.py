"""What the eval code finds in a folder, walked once and read once.

Every page of ``serve`` looks for the same few files under the listed
folders: cases (``case.yaml``), runs (``run.json``), repeats
(``result.json``) and old matrices (``matrix.json``). A repeat's folder holds
the agent's whole session (its home, playbook, work and transcript), so a
folder of runs is mostly files nothing here reads. One walk finds all four
and stops at a case's or a repeat's folder: neither is ever inside another,
and what is under them is that case's or that repeat's own.

Outside a server every call walks again. Inside a request of ``serve``
(`request`) a folder is walked once for the whole request, and a walk is
kept for the server's *fresh* seconds, so the requests of one page share it
and a run still writing shows its new repeats a moment later.

A file read through `read_json` or `read_yaml` is kept until it changes on
disk; one changed in the last `SETTLED` seconds is always read again, since
a quick second write of the same size can keep its time stamp.
"""

import contextvars
import json
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

from fibsem.util import fast_yaml

CASE = "case.yaml"
RUN = "run.json"
RESULT = "result.json"
MATRIX = "matrix.json"
# How long serve uses a walk before it walks the folder again.
FRESH = 2.0  # s
# A file changed this recently is read again on every call.
SETTLED = 1.0  # s
# The most bytes of drawn pictures kept (`picture`).
PICTURES = 256 * 2**20


@dataclass(frozen=True)
class Found:
    """The files of each kind under one folder, sorted by path."""

    cases: Tuple[Path, ...] = ()
    runs: Tuple[Path, ...] = ()
    results: Tuple[Path, ...] = ()
    matrices: Tuple[Path, ...] = ()


def walk(root: Path) -> Found:
    """Every case, run, repeat and matrix file under *root*, without
    looking inside a case's or a repeat's folder."""
    found: Dict[str, list] = {CASE: [], RUN: [], RESULT: [], MATRIX: []}
    for folder, subfolders, files in os.walk(root, onerror=lambda _: None):
        names = set(files)
        for name, paths in found.items():
            if name in names:
                paths.append(Path(folder) / name)
        if CASE in names or RESULT in names:
            subfolders[:] = []
        else:
            subfolders.sort()
    return Found(*(tuple(sorted(found[k])) for k in (CASE, RUN, RESULT, MATRIX)))


@dataclass
class _Request:
    fresh: float
    walks: Dict[Path, Found] = field(default_factory=dict)


_request: contextvars.ContextVar[Optional[_Request]] = contextvars.ContextVar(
    "evals_scan_request", default=None
)
_walks: Dict[Path, Tuple[float, Found]] = {}
_files: Dict[Path, Tuple[Tuple[int, int, int], Any]] = {}
_lock = threading.Lock()


def request(fresh: float = FRESH) -> contextvars.Token:
    """Start a server request: each folder walked once in it, and a walk
    kept *fresh* seconds across requests. `done` with the token ends it."""
    return _request.set(_Request(fresh))


def done(token: contextvars.Token) -> None:
    _request.reset(token)


def found(root: Path) -> Found:
    """`walk` of *root*; in a request, the request's or a recent one."""
    root = Path(root)
    now = _request.get()
    if now is None:
        return walk(root) if root.is_dir() else Found()
    if root in now.walks:
        return now.walks[root]
    with _lock:
        kept = _walks.get(root)
    if kept and time.monotonic() - kept[0] < now.fresh:
        fresh = kept[1]
    else:
        fresh = walk(root) if root.is_dir() else Found()
        with _lock:
            _walks[root] = (time.monotonic(), fresh)
    now.walks[root] = fresh
    return fresh


_derived: Dict[Tuple[Path, str], Tuple[Found, Any]] = {}


def derived(root: Path, name: str, make: Callable[[Found], Any]) -> Any:
    """*make* of *root*'s walk, made again only when the folder is walked
    again; *name* tells apart what is made from it."""
    walked = found(root)
    with _lock:
        kept = _derived.get((Path(root), name))
    if kept and kept[0] is walked:
        return kept[1]
    made = make(walked)
    with _lock:
        _derived[(Path(root), name)] = (walked, made)
    return made


def forget() -> None:
    """Walk every folder again on its next look: after this server added or
    removed a file that a page lists."""
    with _lock:
        _walks.clear()
    now = _request.get()
    if now is not None:
        now.walks.clear()


def _read(path: Path, parse: Callable[[str], Any]) -> Any:
    path = Path(path)
    stat = path.stat()
    stamp = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
    with _lock:
        kept = _files.get(path)
    if kept and kept[0] == stamp:
        return kept[1]
    data = parse(path.read_text(encoding="utf-8"))
    if time.time() - stat.st_mtime > SETTLED:
        with _lock:
            _files[path] = (stamp, data)
    return data


def read_json(path: Path) -> Any:
    """*path* parsed as JSON, read again only once it changed. The data is
    shared between callers: never change it in place."""
    return _read(path, json.loads)


def read_yaml(path: Path) -> Any:
    """*path* parsed as YAML, as `read_json`."""
    return _read(path, fast_yaml.safe_load)


_pictures: "OrderedDict[Any, Any]" = OrderedDict()


def _bytes(drawn: Any) -> int:
    if isinstance(drawn, (bytes, str)):
        return len(drawn)
    return sum(_bytes(one) for one in drawn or ())


def stamp(path: Path) -> Tuple[str, int, int]:
    """*path* and when it last changed, to name a picture drawn from it; a
    missing file is stamped as missing."""
    try:
        stat = Path(path).stat()
    except OSError:
        return (str(path), 0, -1)
    return (str(path), stat.st_mtime_ns, stat.st_size)


def picture(name: Any, draw: Callable[[], Any]) -> Any:
    """The picture (or pictures) *draw* makes, kept under *name* (which must change when
    anything it is drawn from does, such as `stamp` of its files); the
    least recently used go once they pass `PICTURES` bytes."""
    with _lock:
        if name in _pictures:
            _pictures.move_to_end(name)
            return _pictures[name]
    drawn = draw()
    with _lock:
        _pictures[name] = drawn
        total = sum(_bytes(b) for b in _pictures.values())
        while total > PICTURES and len(_pictures) > 1:
            total -= _bytes(_pictures.popitem(last=False)[1])
    return drawn
