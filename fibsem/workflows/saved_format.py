"""Which application wrote an experiment.yaml, and in which format.

Every experiment writes a top-level ``app`` and ``format_version``. A file with
no ``app`` was written before the tag existed, when AutoLamella was the only
application. Imports nothing heavier than the standard library, so the recents
list and directory listings can read the tag without loading anything.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Mapping, Optional

from fibsem.util.files import read_whole, write_atomic

# The application every file written before the tag was.
DEFAULT_APP = "autolamella"
# The experiment.yaml format this build writes. 2: an item's proposals are one
# list, each saying who asked it, not keyed by the task that asked. 3: task
# configs are flat, and a protocol says id, task_config and workflow_config.
# 4: a task's attention and requires are on its plan entry, not its config.
FORMAT_VERSION = 4


class WrongApplication(ValueError):
    """An experiment.yaml written by another application than the one opening it."""

    def __init__(self, path: Any, app: str, expected: str) -> None:
        self.path = path
        self.app = app
        self.expected = expected
        super().__init__(
            f"{path} is a {app} experiment, not a {expected} one. Open it in {app}."
        )


def saved_app(ddict: Mapping[str, Any]) -> str:
    """The application that wrote ``ddict``, a loaded experiment.yaml."""
    return ddict.get("app") or DEFAULT_APP


def check_app(ddict: Mapping[str, Any], expected: str, path: Any = "") -> None:
    """Raise :class:`WrongApplication` unless ``expected`` wrote ``ddict``.

    Reading another application's file would drop every key it does not know,
    and the next save would overwrite the file without them.
    """
    app = saved_app(ddict)
    if app != expected:
        raise WrongApplication(path, app, expected)


# Beside experiment.yaml: what a listing shows of it, so the experiments list,
# the gateway and the knowledge base never parse the whole file, which grows
# with every task the run records.
SUMMARY_FILE = "experiment.summary.json"


def summary_of(ddict: Mapping[str, Any]) -> Dict[str, Any]:
    """What a listing reads of ``ddict``, an experiment.yaml's data, in the
    same keys: the summary reads as a (much shorter) experiment.yaml would."""
    session = ddict.get("session") or {}
    system = session.get("system") or {}
    user = session.get("user") or {}
    return {
        "name": ddict.get("name"),
        "_id": ddict.get("_id"),
        "app": ddict.get("app"),
        "created_at": ddict.get("created_at"),
        "num_items": len(ddict.get("positions") or []),
        "session": {
            "system": {
                key: system.get(key)
                for key in ("serial_number", "model", "fibsem_version")
            },
            "user": {"name": user.get("name")},
        },
    }


def write_summary(experiment_yaml: str, ddict: Mapping[str, Any]) -> None:
    """Write ``ddict``'s summary beside ``experiment_yaml``, once that is
    saved, with the file's size and time, so a summary of another version of
    the file is never read as this one's."""
    path = os.path.join(os.path.dirname(experiment_yaml), SUMMARY_FILE)
    summary = {**summary_of(ddict), "of": _stamp(experiment_yaml)}
    write_atomic(path, json.dumps(summary, indent=2, default=str))


def read_summary(experiment_yaml: str) -> Optional[Dict[str, Any]]:
    """The summary beside ``experiment_yaml``; None when there is none, it
    doesn't read, or it is of another version of the file, such as one a save
    that failed part way, or another program, left behind."""
    path = os.path.join(os.path.dirname(experiment_yaml), SUMMARY_FILE)
    try:
        data = json.loads(read_whole(path))
        stamp = _stamp(experiment_yaml)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("of") != stamp:
        return None
    return data


def _stamp(path: str) -> list:
    stat = os.stat(path)
    return [stat.st_mtime_ns, stat.st_size]
