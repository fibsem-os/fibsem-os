"""Log lines as JSON, one object a line, in a ``.jsonl`` file beside each text log.

The text logs stay as they are, for people and for everything that reads them.
The JSON file says the same lines with what a program needs to follow one call
across processes and PCs: who acted, the call that caused it, the PC, the
process and the program.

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
import threading
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Union

import fibsem.config as cfg
from fibsem.acting import current_actor, current_call_id
from fibsem.util import timestamps

# A JSON log past this when it is opened is kept as ``<name>.1.jsonl``. Its lines
# are about twice the text log's.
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


def json_path(text_path: Union[str, Path]) -> Path:
    """The JSON log beside the text log at *text_path*."""
    return Path(text_path).with_suffix(SUFFIX)


def enabled() -> bool:
    """Whether to write JSON logs on this PC: the preferences'
    ``install.json_logs``, on when they can't be read."""
    try:
        return bool(cfg.load_user_preferences().install.json_logs)
    except Exception:  # noqa: BLE001 - unreadable preferences are the default
        return True


def roll_over(path: Path, max_bytes: int = MAX_BYTES) -> None:
    """Keep one older file once *path* is past *max_bytes*. Done when the file
    is opened and not while writing: another process may hold it open, and
    Windows will not rename it then, in which case this one goes on in the same
    file."""
    try:
        if path.stat().st_size < max_bytes:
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
    text_path: Union[str, Path],
    level: int = logging.NOTSET,
    reopens: bool = False,
) -> Optional[logging.Handler]:
    """A handler writing the JSON log beside *text_path*, or None when JSON logs
    are off or the file can't be opened. Once closed it stays closed
    (`ClosedFileHandler`), unless *reopens*: then, put back on a logger, it opens
    its file again at the next record."""
    if not enabled():
        return None
    path = json_path(text_path)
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
