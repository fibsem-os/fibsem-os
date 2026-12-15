"""JSON Lines files: one record a line, added to the end, read from the end.

The small records that sit beside a run (the agent's review list, its
transcript, the tokens each model call used, the gateway's and the Hub's
history) are each a file of JSON lines, written a few lines at a time. They are
written here, one way: UTF-8 whatever the computer's own encoding, each batch
in one write so that a reader never sees half of it, and the folder made first.

What a failed write means is the caller's to say, so :func:`append` raises
``OSError`` and leaves the rest to it: refuse the request, log and carry on, or
warn once. The event record (`fibsem.workflows.events.recording`) is not
written here: its writer has its own thread and drops records rather than hold
up the thread that emits them.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable, Iterable, List, Mapping, Optional, Union

__all__ = ["append", "tail"]


def append(
    path: Union[str, Path],
    records: Iterable[Mapping[str, Any]],
    *,
    ensure_ascii: bool = True,
    default: Optional[Callable[[Any], Any]] = None,
) -> None:
    """Add *records* to the end of *path*, one JSON line each, making its
    folder. Raises ``OSError`` when the file can't be written, and ``TypeError``
    or ``ValueError`` for a record JSON can't hold (with no *default*), before
    anything is written."""
    text = "".join(
        json.dumps(record, ensure_ascii=ensure_ascii, default=default) + "\n"
        for record in records
    )
    if not text:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(text)


def tail(path: Union[str, Path], lines: int) -> List[str]:
    """The last *lines* lines of *path*, reading only the end of the file.
    Raises ``OSError`` when it can't be read."""
    with open(path, "rb") as f:
        size = f.seek(0, os.SEEK_END)
        want = 512 * lines
        while True:
            start = max(0, size - want)
            f.seek(start)
            found = f.read().decode("utf-8", errors="replace").splitlines()
            if start == 0 or len(found) > lines:
                # the first line read may be cut off part way
                return found[-lines:] if start == 0 else found[1:][-lines:]
            want *= 4
