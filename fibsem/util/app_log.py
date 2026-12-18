"""The program's own log file, written from start-up on.

An experiment's ``logfile.jsonl`` starts when an experiment is opened, so what
happens before that -- connecting, the load dialog, a failure at start-up -- was
written nowhere. :func:`start` adds one file per program under the log folder,
and it stays for the life of the process, alongside the experiment's. It is
JSON, as every log is (`fibsem.util.log_fields`).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import fibsem.config as cfg
from fibsem.util import log_fields

FOLDER = "app"

_handler: Optional[logging.Handler] = None


def folder() -> Path:
    return Path(cfg.LOG_PATH) / FOLDER


def path_for(app: str) -> Path:
    name = "".join(c if c.isalnum() else "-" for c in app.lower())
    return folder() / f"{name}{log_fields.SUFFIX}"


def handler() -> Optional[logging.Handler]:
    """The program's log handler, once started. ``configure_logging`` keeps it
    when it replaces the root logger's handlers."""
    return _handler


def start(app: str) -> Optional[Path]:
    """Log this process to the file of the program called *app*. Safe to call
    again. Returns the file, or None when it could not be opened."""
    global _handler
    if _handler is not None:
        return Path(_handler.baseFilename)
    path = path_for(app)
    log_fields.set_fields(program=app)
    # Reopens: `restart` puts it back after `configure_logging` closed it. Past
    # its size at start-up it is kept as `<name>.1.jsonl` (log_fields.roll_over).
    new = log_fields.json_handler(path, logging.INFO, reopens=True)
    if new is None:
        return None
    root = logging.getLogger()
    if root.level == logging.NOTSET or root.level > logging.INFO:
        # Handlers already there keep hearing what they heard before.
        for other in root.handlers:
            if other.level == logging.NOTSET:
                other.setLevel(root.level)
        root.setLevel(logging.INFO)
    root.addHandler(new)
    _handler = new
    return path


def restart() -> None:
    """Put the program's log back on the root logger after something replaced
    its handlers. The file opens again at the next line written."""
    root = logging.getLogger()
    if _handler is not None and _handler not in root.handlers:
        root.addHandler(_handler)
