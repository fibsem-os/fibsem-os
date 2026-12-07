"""The session's ``logfile.log`` over the App Server.

What an agent asks of the log is "what was logged while this run was going",
so the read is a time window: ``since``/``until``, or a run's own start and end
from the experiment's ``events.jsonl``. With neither, it is the tail.

Records are served raw. Each is one header line with the lines after it that
have no header of their own (a traceback, a multi-line message); only the time
and level are read out of the header, because they are what the window and the
level filter need. The messages themselves are often Python dict reprs, not
JSON, and are not parsed.

The log grows for the whole session, so the read never takes the whole file:
a window starts from a bisection on the header times (the log is written in
time order), and the tail starts a fixed number of bytes from the end. What it
returns is capped in records and in bytes, and says when it was cut.

Asked who or what caused a line -- the agent's call, the agent, who acted, the
item, the module, or text in it -- the read is of ``logfile.jsonl`` beside it,
the same lines with those fields on each (`fibsem.util.log_fields`). An
experiment from before that file, or with it switched off, has none.

Times are the instrument's wall clock, as the log and the event tables write
them: an offset on ``since``/``until`` is dropped, not converted.
"""

import json
import re
from collections import deque
from dataclasses import dataclass, fields
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, BinaryIO, Callable, Dict, List, Optional, Tuple

from fibsem.util.timestamps import wall_time_of
from fibsem.workflows.events.recording import (
    EVENTS_FILENAME,
    read_events,
)

__all__ = [
    "JSON_LOG_FILENAME",
    "LOG_FILENAME",
    "LEVELS",
    "MAX_RECORDS",
    "LogFilter",
    "read_json_log",
    "read_log",
    "run_window",
]

LOG_FILENAME = "logfile.log"
# The same lines as JSON, with who and what caused each (fibsem.util.log_fields).
JSON_LOG_FILENAME = "logfile.jsonl"
DEFAULT_RECORDS = 200
MAX_RECORDS = 2000
# What one answer may carry, and one record within it: the step stream logs
# whole settings dicts on a line.
MAX_TEXT_BYTES = 512 * 1024
MAX_RECORD_CHARS = 16 * 1024
# How far back from the end a read with no window looks.
TAIL_BYTES = 4 * 1024 * 1024
# How far either side of a run to read: the failure is often logged just
# after the run's recorded end.
RUN_MARGIN = timedelta(seconds=5)

LEVELS = {"DEBUG": 10, "INFO": 20, "WARNING": 30, "ERROR": 40, "CRITICAL": 50}

# `2026-09-13 20:02:40,521 — root — DEBUG — get:748 — {...}`
_HEADER = re.compile(
    r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),(\d{3}) — .*? — ([A-Z]+) — "
)
_RUN_ENDS = ("task_completed", "task_failed", "task_cancelled", "task_skipped")
# The actor filter's word for a line nobody marked (fibsem.acting).
UNMARKED = "none"
# Below this many bytes apart, the bisection stops and the scan reads forward.
_BISECT_FLOOR = 64 * 1024


def _decode(raw: bytes) -> str:
    # The field separator is an em dash: a line from an old Windows install
    # written in cp1252 parses only when read as cp1252.
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


def _header(line: str) -> Optional[Tuple[datetime, str]]:
    m = _HEADER.match(line)
    if m is None:
        return None
    try:
        time = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None
    return time.replace(microsecond=int(m.group(2)) * 1000), m.group(3)


def _text_time(line: str) -> Optional[datetime]:
    parsed = _header(line)
    return parsed[0] if parsed is not None else None


def _first_time_after(
    f: BinaryIO, offset: int, time_of: Callable[[str], Optional[datetime]]
) -> Optional[datetime]:
    """The time of the first record at or after the line following *offset*."""
    f.seek(offset)
    if offset:
        f.readline()  # the rest of the line the offset fell inside
    for raw in f:
        time = time_of(_decode(raw))
        if time is not None:
            return time
    return None


def _offset_before(
    f: BinaryIO,
    size: int,
    since: datetime,
    time_of: Callable[[str], Optional[datetime]] = _text_time,
) -> int:
    """An offset at or before the first record at *since*."""
    lo, hi = 0, size
    while hi - lo > _BISECT_FLOOR:
        mid = (lo + hi) // 2
        time = _first_time_after(f, mid, time_of)
        if time is None or time >= since:
            hi = mid
        else:
            lo = mid
    return lo


def read_log(
    path: Path,
    since: Optional[datetime] = None,
    until: Optional[datetime] = None,
    level: Optional[str] = None,
    lines: int = DEFAULT_RECORDS,
) -> Dict[str, Any]:
    """The records of the log at *path* in the window, at or above *level*.

    The latest *lines* records are kept when more match. ``truncated`` says
    records were dropped, by that cap or the byte cap; ``read_from`` is the
    time of the first record the read looked at, so a tail that found nothing
    says how far back it looked.
    """
    minimum = LEVELS[level] if level else 0
    kept: deque = deque(maxlen=max(1, lines))
    matched = 0
    read_from: Optional[datetime] = None
    current: Optional[Dict[str, Any]] = None

    def finish(record):
        nonlocal matched
        if record is None or LEVELS.get(record["level"], 0) < minimum:
            return
        if since is not None and record["time"] < since:
            return
        text = "\n".join(record["lines"])
        if len(text) > MAX_RECORD_CHARS:
            text = text[:MAX_RECORD_CHARS] + " …[cut]"
        matched += 1
        kept.append(
            {"time": record["time"].isoformat(), "level": record["level"], "text": text}
        )

    with open(path, "rb") as f:
        size = f.seek(0, 2)
        if since is not None:
            start = _offset_before(f, size, since)
        else:
            start = max(0, size - TAIL_BYTES)
        f.seek(start)
        if start:
            f.readline()
        for raw in f:
            line = _decode(raw).rstrip("\r\n")
            parsed = _header(line)
            if parsed is None:
                # a continuation; one before the first header belongs to a
                # record that started before the read did, and is dropped
                if current is not None:
                    current["lines"].append(line)
                continue
            time, record_level = parsed
            if until is not None and time > until:
                break
            if read_from is None:
                read_from = time
            finish(current)
            current = {"time": time, "level": record_level, "lines": [line]}
        finish(current)

    return _capped(list(kept), matched, read_from)


def _capped(
    records: List[Dict[str, Any]], matched: int, read_from: Optional[datetime]
) -> Dict[str, Any]:
    """*records* within the byte cap, the latest kept, and whether any of the
    *matched* were dropped."""
    truncated = matched > len(records)
    total = sum(len(r["text"]) for r in records)
    while records and total > MAX_TEXT_BYTES:
        total -= len(records.pop(0)["text"])
        truncated = True
    return {
        "records": records,
        "truncated": truncated,
        "read_from": read_from.isoformat() if read_from is not None else None,
    }


@dataclass(frozen=True)
class LogFilter:
    """What a line of the JSON log must say to be kept; None keeps any.

    ``actor`` is the kind that marked the line (``agent``, ``task``,
    ``workflow``), or ``none`` for a line nobody marked: in the app, the
    operator's or the app's own. ``agent`` is an agent's name or run id;
    ``item`` an item's id or name; ``logger`` a logger name or its prefix
    (``fibsem.milling`` keeps ``fibsem.milling.base``); ``match`` text in the
    message or its traceback, any case."""

    call_id: Optional[str] = None
    agent: Optional[str] = None
    actor: Optional[str] = None
    item: Optional[str] = None
    logger: Optional[str] = None
    match: Optional[str] = None

    @property
    def empty(self) -> bool:
        return all(getattr(self, f.name) is None for f in fields(self))

    def keeps(self, line: Dict[str, Any]) -> bool:
        if self.call_id is not None and line.get("call_id") != self.call_id:
            return False
        if self.actor is not None and line.get("actor") != (
            None if self.actor == UNMARKED else self.actor
        ):
            return False
        if self.agent is not None and self.agent not in _named(line.get("agent")):
            return False
        if self.item is not None and self.item not in _named(line.get("item")):
            return False
        if self.logger is not None:
            name = str(line.get("logger") or "")
            if name != self.logger and not name.startswith(self.logger + "."):
                return False
        if self.match is not None:
            text = f"{line.get('msg') or ''}\n{line.get('exc') or ''}"
            if self.match.lower() not in text.lower():
                return False
        return True


def _named(value: Any) -> Tuple[str, ...]:
    """The id and name of an ``{id, name}`` field, as text."""
    if not isinstance(value, dict):
        return ()
    return tuple(str(value[k]) for k in ("id", "name") if value.get(k) is not None)


def _json_line(line: str) -> Optional[Dict[str, Any]]:
    try:
        found = json.loads(line)
    except ValueError:
        return None  # a line cut short, or not one of ours
    return found if isinstance(found, dict) else None


def _json_time(line: str) -> Optional[datetime]:
    found = _json_line(line)
    return wall_time_of(found.get("ts")) if found is not None else None


def _json_record(line: Dict[str, Any], time: datetime) -> Dict[str, Any]:
    """One JSON log line as the text log's record shows it, with who and what
    caused it beside it."""
    text = (
        f"{line.get('logger')} — {line.get('func')}:{line.get('line')} — "
        f"{line.get('msg', '')}"
    )
    if line.get("exc"):
        text += "\n" + str(line["exc"])
    if len(text) > MAX_RECORD_CHARS:
        text = text[:MAX_RECORD_CHARS] + " …[cut]"
    record: Dict[str, Any] = {
        "time": time.isoformat(),
        "level": str(line.get("level") or ""),
        "text": text,
    }
    for name in ("call_id", "actor"):
        if line.get(name):
            record[name] = str(line[name])
    for name in ("agent", "item", "task"):
        named = line.get(name)
        if isinstance(named, dict) and named.get("name"):
            record[name] = str(named["name"])
    return record


def read_json_log(
    path: Path,
    since: Optional[datetime] = None,
    until: Optional[datetime] = None,
    level: Optional[str] = None,
    lines: int = DEFAULT_RECORDS,
    keep: Optional[LogFilter] = None,
) -> Dict[str, Any]:
    """The lines of the JSON log at *path* in the window that *keep* keeps, at
    or above *level*, answered as :func:`read_log` answers.

    With no window and a filter, the whole file is read: a call's lines may be
    anywhere in it, and it is rolled over at a bounded size. With neither, it
    is the tail.
    """
    keep = keep or LogFilter()
    minimum = LEVELS[level] if level else 0
    kept: deque = deque(maxlen=max(1, lines))
    matched = 0
    read_from: Optional[datetime] = None
    with open(path, "rb") as f:
        size = f.seek(0, 2)
        if since is not None:
            start = _offset_before(f, size, since, _json_time)
        elif keep.empty:
            start = max(0, size - TAIL_BYTES)
        else:
            start = 0
        f.seek(start)
        if start:
            f.readline()
        for raw in f:
            line = _json_line(_decode(raw))
            if line is None:
                continue
            time = wall_time_of(line.get("ts"))
            if time is None:
                continue
            if until is not None and time > until:
                break
            if read_from is None:
                read_from = time
            if since is not None and time < since:
                continue
            if LEVELS.get(str(line.get("level")), 0) < minimum:
                continue
            if not keep.keeps(line):
                continue
            matched += 1
            kept.append(_json_record(line, time))
    return _capped(list(kept), matched, read_from)


def run_window(
    experiment_path: Path, task_id: str
) -> Optional[Tuple[datetime, Optional[datetime]]]:
    """When the run *task_id* went, with a margin either side, from the
    experiment's event record. The end is None while the run is going.

    None when the record has no such run.
    """
    events = Path(experiment_path) / EVENTS_FILENAME
    if not events.is_file():
        return None
    start = end = None
    for record in read_events(events):
        if (record.get("task") or {}).get("id") != task_id:
            continue
        kind = record.get("kind")
        if kind == "task_started":
            start, end = wall_time_of(record.get("t")), None
        elif kind in _RUN_ENDS:
            end = wall_time_of(record.get("t"))
    if start is None and end is None:
        return None
    start = start if start is not None else end
    # One of the two is set, so the start is.
    return start - RUN_MARGIN, end + RUN_MARGIN if end is not None else None  # pyright: ignore[reportOptionalOperand]
