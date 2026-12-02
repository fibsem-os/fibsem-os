"""Other programs on this PC connected to the same microscope. Never refuses one.

Each connection to a real microscope leaves a note in
``~/.fibsem/connections/<microscope>/``: its pid, when that process started, its
program and when it connected. A note whose process has ended is ignored, as the
discovery files are. A program that connects while another is connected logs a
warning, and every connection is told on its record (``microscope_shared``) when
another program connects beside it, so an agent reading the events learns it isn't
alone. Only notes this PC user can read are seen: a program run under another
account is not.
"""

from __future__ import annotations

import json
import logging
import os
import re
import secrets
import sys
import threading
import time
import weakref
from pathlib import Path
from typing import Any, Dict, List, Optional

from fibsem import paths
from fibsem.util.files import read_whole, write_atomic
from fibsem.util.process import process_started, same_process

logger = logging.getLogger(__name__)

__all__ = [
    "CONNECTIONS_DIR",
    "Note",
    "beside",
    "describe",
    "follow",
    "microscope_key",
    "others",
]

CONNECTIONS_DIR = paths.state_root() / "connections"
# How often a connection looks for programs that connected beside it.
EVERY_S = 15.0
# Each has its own microscope (the Demo's is in memory), or isn't one (another
# App Server's, reached over the network).
_NOT_SHARED = ("demo", "remote")
SHARED = "microscope_shared"
UNSHARED = "microscope_unshared"


def microscope_key(manufacturer: Any, address: Any, port: Any) -> Optional[str]:
    """The folder name for one microscope (``thermo_192.168.0.1_7520``), or None
    when it is no shared hardware: the Demo, a remote one, or no address."""
    name = str(manufacturer or "").strip().lower()
    if not name or name in _NOT_SHARED or not address:
        return None
    raw = "_".join(str(part) for part in (name, address, port) if part is not None)
    return re.sub(r"[^A-Za-z0-9.-]+", "_", raw)


def _program() -> Optional[str]:
    return Path(sys.argv[0]).name if sys.argv and sys.argv[0] else None


def _live(key: str, folder: Optional[Path] = None) -> List[Dict[str, Any]]:
    """The notes of connections to *key* whose process still runs."""
    found = []
    for path in sorted((Path(folder or CONNECTIONS_DIR) / key).glob("*.json")):
        try:
            note = json.loads(read_whole(path))
        except (OSError, ValueError):
            continue
        if isinstance(note, dict) and same_process(
            note.get("pid"), note.get("started")
        ):
            found.append(note)
    return found


def others(
    key: str, pid: Optional[int] = None, folder: Optional[Path] = None
) -> List[Dict[str, Any]]:
    """The live connections to *key* made by any process but *pid* (this one)."""
    pid = os.getpid() if pid is None else pid
    return [note for note in _live(key, folder) if note.get("pid") != pid]


def beside(pid: Any, folder: Optional[Path] = None) -> List[Dict[str, Any]]:
    """The live connections of other processes to any microscope process *pid*
    is connected to: what the gateway shows beside its app's connection."""
    root = Path(folder or CONNECTIONS_DIR)
    found: List[Dict[str, Any]] = []
    for key_dir in sorted(p for p in root.glob("*") if p.is_dir()):
        notes = _live(key_dir.name, root)
        if any(note.get("pid") == pid for note in notes):
            found += [note for note in notes if note.get("pid") != pid]
    return found


def describe(notes: List[Dict[str, Any]]) -> str:
    """``"fibsem-autolamella-server (pid 4812), python (pid 977)"``."""
    return ", ".join(
        f"{note.get('program') or 'a program'} (pid {note.get('pid')})"
        for note in notes
    )


class Note:
    """This connection's note, and the watch for programs that connect beside it."""

    def __init__(self, key: str, folder: Optional[Path] = None) -> None:
        self.key = key
        self._folder = Path(folder or CONNECTIONS_DIR)
        self.path = self._folder / key / f"{os.getpid()}-{secrets.token_hex(3)}.json"
        self._stop = threading.Event()
        self._known: set = set()

    def write(self) -> None:
        pid = os.getpid()
        note = {
            "pid": pid,
            "started": process_started(pid),
            "program": _program(),
            "connected_at": time.time(),
        }
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            write_atomic(self.path, json.dumps(note, indent=2))
        except OSError:
            logger.warning(
                "This microscope connection wasn't written down.", exc_info=True
            )

    def others(self) -> List[Dict[str, Any]]:
        return others(self.key, folder=self._folder)

    def check(self, record) -> None:
        """Tell *record* (``record_event``) when the programs beside this one
        change: a new one connected, or the last one left."""
        notes = self.others()
        now = {(note.get("pid"), note.get("started")) for note in notes}
        new = [
            note
            for note in notes
            if (note.get("pid"), note.get("started")) not in self._known
        ]
        if new:
            logger.warning(
                "Another program is also connected to this microscope: %s.",
                describe(new),
            )
            record(SHARED, {"microscope": self.key, "programs": notes})
        elif self._known and not now:
            record(UNSHARED, {"microscope": self.key})
        self._known = now

    def watch(self, microscope: Any, every_s: float = EVERY_S) -> None:
        """Check every *every_s* on a daemon thread until `withdraw`, reporting on
        *microscope*'s record; holds it weakly, so the watch never keeps it alive."""
        ref = weakref.ref(microscope)

        def loop() -> None:
            while not self._stop.wait(every_s):
                target = ref()
                if target is None:
                    return
                try:
                    self.check(target.record_event)
                except Exception:  # noqa: BLE001 - the watch never costs the connection
                    logger.debug("could not look for other connections", exc_info=True)

        threading.Thread(
            target=loop, name="fibsem-microscope-sharing", daemon=True
        ).start()

    def withdraw(self) -> None:
        self._stop.set()
        try:
            self.path.unlink()
        except OSError:
            pass


def follow(
    microscope: Any, manufacturer: Any, address: Any, port: Any
) -> Optional[Note]:
    """Write this connection's note, warn when another program is already
    connected, and watch for ones that connect later; the note goes when the
    microscope disconnects. None for a microscope that isn't shared hardware.
    Never raises: a note that can't be kept costs only the warning."""
    key = microscope_key(manufacturer, address, port)
    if key is None:
        return None
    try:
        note = Note(key)
        already = note.others()
        if already:
            logger.warning(
                "Connected to a microscope another program on this PC is also "
                "connected to: %s. Neither sees the other's moves, milling or "
                "Safety Halt.",
                describe(already),
            )
        note.write()
        note.watch(microscope)
        cleanups = getattr(microscope, "_disconnect_cleanups", None)
        if cleanups is not None:
            cleanups.append(note.withdraw)
        return note
    except Exception:  # noqa: BLE001 - never costs the connection
        logger.warning("Couldn't check for other connections.", exc_info=True)
        return None
