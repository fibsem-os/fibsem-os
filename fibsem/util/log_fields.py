"""Log lines as JSON, one object a line, in a ``.jsonl`` file.

The logs are written only as JSON: each line says what a program needs to
follow one call across processes and computers -- who acted, the call that
caused it, the computer, the process and the program -- and a person reads the
same lines as text with ``python -m fibsem.util.log_fields <file>``
(:func:`text_of`).

Every field is read when the line is written, on the thread that wrote it, so
it describes that thread and not whatever else is running. A field with no
value is left out.

This module knows only the generic fields. A layer above adds its own through a
field provider (:func:`provide`): a function asked for a few fields at each
line, which never costs the line if it fails. The App Server adds the agent that
made the call this way, and the workflow records the experiment, item and task;
nothing here knows about either.
"""

from __future__ import annotations

import json
import logging
import os
import socket
import sys
import threading
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Union

from fibsem.acting import current_actor, current_call_id
from fibsem.util import timestamps

# A JSON log past this when it is opened is kept as ``<name>.1.jsonl``.
MAX_BYTES = 20_000_000
SUFFIX = ".jsonl"

Provider = Callable[[], Optional[Mapping[str, Any]]]

_lock = threading.Lock()
_static: Dict[str, Any] = {}
_providers: Dict[str, Provider] = {}
_host: Optional[str] = None


def set_fields(**fields: Any) -> None:
    """Fields every line from this process carries from now on, such as the
    program's name; None removes one."""
    with _lock:
        for name, value in fields.items():
            if value is None:
                _static.pop(name, None)
            else:
                _static[name] = value


def provide(name: str, provider: Provider) -> None:
    """Ask *provider* for fields at every line from now on. A second provider
    under the same *name* replaces the first."""
    with _lock:
        _providers[name] = provider


def withdraw(name: str, provider: Optional[Provider] = None) -> None:
    """Stop asking the provider called *name*; when *provider* is given, only if
    it is still the one registered, so an old owner can't remove a newer one."""
    with _lock:
        if provider is None or _providers.get(name) is provider:
            _providers.pop(name, None)


def _host_name() -> str:
    global _host
    if _host is None:
        try:
            _host = socket.gethostname()
        except OSError:
            _host = ""
    return _host


def fields_of(record: logging.LogRecord) -> Dict[str, Any]:
    """The fields of *record*'s JSON line, in their order. Read on the thread
    that wrote the line."""
    fields: Dict[str, Any] = {
        "ts": timestamps.from_posix(record.created).isoformat(timespec="milliseconds"),
        "level": record.levelname,
        "logger": record.name,
        "func": record.funcName,
        "line": record.lineno,
        "msg": record.getMessage(),
        "host": _host_name(),
        "pid": record.process,
        "thread": record.threadName,
    }
    with _lock:
        static = dict(_static)
        providers = list(_providers.values())
    fields.update(static)
    actor = current_actor()
    if actor is not None:
        fields["actor"] = actor.value
    call_id = current_call_id()
    if call_id:
        fields["call_id"] = call_id
    for provider in providers:
        try:
            more = provider()
        except Exception:  # noqa: BLE001 - a provider must never cost the line
            continue
        if more:
            fields.update(more)
    return {name: value for name, value in fields.items() if value is not None}


class JsonFormatter(logging.Formatter):
    """A record as one line of JSON (`fields_of`), its traceback under ``exc``."""

    def format(self, record: logging.LogRecord) -> str:
        fields = fields_of(record)
        if record.exc_info:
            if not record.exc_text:
                record.exc_text = self.formatException(record.exc_info)
        if record.exc_text:
            fields["exc"] = record.exc_text
        if record.stack_info:
            fields["stack"] = self.formatStack(record.stack_info)
        return json.dumps(fields, ensure_ascii=False, default=str)


def json_path(path: Union[str, Path]) -> Path:
    """*path* with the JSON log's suffix: ``logfile`` or ``logfile.log`` is
    ``logfile.jsonl``."""
    return Path(path).with_suffix(SUFFIX)


def body_of(line: Mapping[str, Any]) -> str:
    """A JSON log line without its time and level, as text: where it was
    logged and what, with any traceback on the lines after."""
    text = f"{line.get('logger')} — {line.get('func')}:{line.get('line')} — {line.get('msg', '')}"
    for name in ("exc", "stack"):
        if line.get(name):
            text += "\n" + str(line[name])
    return text


def text_of(line: Mapping[str, Any]) -> str:
    """A JSON log line as one record of text, the way the text logs wrote it."""
    return f"{line.get('ts')} — {line.get('level')} — {body_of(line)}"


def text_lines(path: Union[str, Path]) -> Iterator[str]:
    """The JSON log at *path* as text, a record at a time. A line that isn't
    JSON (one cut short by a crash) is given as it is."""
    with open(path, encoding="utf-8", errors="replace") as f:
        for raw in f:
            raw = raw.rstrip("\r\n")
            if not raw:
                continue
            try:
                line = json.loads(raw)
            except ValueError:
                yield raw
                continue
            yield text_of(line) if isinstance(line, dict) else raw


def roll_over(path: Path, max_bytes: Optional[int] = None) -> None:
    """Keep one older file once *path* is past *max_bytes*. Done when the file
    is opened and not while writing: another process may hold it open, and
    Windows will not rename it then, in which case this one goes on in the same
    file."""
    try:
        if path.stat().st_size < (MAX_BYTES if max_bytes is None else max_bytes):
            return
        os.replace(path, path.with_name(f"{path.stem}.1{SUFFIX}"))
    except OSError:
        pass


class ClosedFileHandler(logging.FileHandler):
    """A log file that stays shut once closed.

    ``logging.FileHandler`` opens its file again at the next record after
    ``close``. Replacing the root logger's handlers closes the old ones while other
    threads may be part way through sending a record to them, and such a record
    then opens a file that nothing closes again: it stays open until the handler
    is garbage collected. Here a record that arrives after ``close`` is dropped.
    The check runs under the handler's lock, which ``close`` takes too."""

    def emit(self, record: logging.LogRecord) -> None:
        if self._closed:
            return
        super().emit(record)


def json_handler(
    path: Union[str, Path],
    level: int = logging.NOTSET,
    reopens: bool = False,
) -> Optional[logging.Handler]:
    """A handler writing the JSON log at *path* (its suffix made ``.jsonl``),
    or None when the file can't be opened. Once closed it stays closed
    (`ClosedFileHandler`), unless *reopens*: then, put back on a logger, it opens
    its file again at the next record."""
    path = json_path(path)
    kind = logging.FileHandler if reopens else ClosedFileHandler
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        roll_over(path)
        handler = kind(path, encoding="utf-8", delay=True)
    except OSError:
        logging.getLogger(__name__).warning(
            "Could not open the JSON log %s", path, exc_info=True
        )
        return None
    handler.setLevel(level)
    handler.setFormatter(JsonFormatter())
    return handler


def main(argv: Optional[List[str]] = None) -> int:
    """Print JSON logs as text: ``python -m fibsem.util.log_fields <file>...``."""
    paths = sys.argv[1:] if argv is None else argv
    if not paths:
        print("usage: python -m fibsem.util.log_fields <log.jsonl>...", file=sys.stderr)
        return 2
    try:
        for path in paths:
            for text in text_lines(path):
                print(text)
    except BrokenPipeError:  # piped into head or less and closed
        pass
    except OSError as e:
        print(e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
