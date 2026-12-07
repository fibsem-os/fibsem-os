"""Creating an experiment and choosing its protocol, without the dialogs.

What the Create Experiment and Load Protocol dialogs do once their fields are
filled in, so the App Server runs the same steps for an agent. The dialogs keep
their own browsing, validation messages and confirmations; the agent is kept to
known places: new experiments go in the default experiments folder, and a
protocol is one of the files in the protocol folder.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fibsem import shipped_copies
from fibsem.applications.autolamella import config as cfg
from fibsem.applications.autolamella.structures import (
    AutoLamellaTaskProtocol,
    Experiment,
)
from fibsem.config import load_user_preferences
from fibsem.workflows import protocol_files

logger = logging.getLogger(__name__)


def default_protocol_path() -> str:
    """The protocol a new experiment starts with: the preference when the file
    exists, else the task protocol's copy in the protocol folder (the shipped
    one when there is no copy)."""
    preferred = load_user_preferences().shared.default_protocol_path
    if preferred and os.path.isfile(preferred):
        return str(preferred)
    if preferred:
        logger.warning(
            f"Preference default_protocol_path '{preferred}' does not exist; using default."
        )
    shipped = str(cfg.TASK_PROTOCOL_PATH)
    return str(
        shipped_copies.home_copy(
            shipped, os.path.dirname(shipped), str(cfg.USER_PROTOCOL_PATH)
        )
    )


def protocol_directory() -> str:
    """The folder the protocol dialogs open at and protocols are saved to."""
    return str(cfg.USER_PROTOCOL_PATH)


def protocol_folders() -> List[str]:
    """Where protocols are listed from: the operator's, then the shipped ones."""
    return [protocol_directory(), os.path.dirname(str(cfg.TASK_PROTOCOL_PATH))]


def list_protocols() -> List[Dict[str, Any]]:
    """The protocol files an agent may choose: those in the protocol folders,
    plus the default when it lives elsewhere. By file name, sorted."""
    return protocol_files.list_protocols(protocol_folders(), default_protocol_path())


def protocol_by_name(name: str) -> Optional[str]:
    """The path of the listed protocol file called *name*, or None."""
    return protocol_files.protocol_by_name(
        protocol_folders(), default_protocol_path(), name
    )


def protocol_file_for(name: str) -> str:
    """The path in the protocol folder a protocol saved as *name* goes to.
    Raises ValueError for a name that is a path."""
    return protocol_files.protocol_file_for(protocol_directory(), name)


def load_for_adoption(path) -> Tuple[Optional[Experiment], Optional[str]]:
    """Load the experiment at *path* to open it, or None and why not: the bar
    the Load dialog and Quickload set. One with no protocol has nothing to run,
    and opening it would only look loaded."""
    try:
        experiment = Experiment.load(Path(path))
    except Exception as exc:  # noqa: BLE001 - a broken file is a data fact
        return None, f"could not load {path}: {exc}"
    if experiment.task_protocol is None:
        return None, f"{experiment.name} has no protocol"
    return experiment, None


def create_experiment(
    directory: str,
    name: str,
    protocol: AutoLamellaTaskProtocol,
    metadata: Optional[Dict[str, Any]] = None,
) -> Experiment:
    """Create an experiment in *directory* with *protocol*, save the protocol
    beside it and record it as the most recent: the Create dialog's OK."""
    experiment = Experiment.create(path=Path(directory), name=name, metadata=metadata)
    experiment.task_protocol = protocol
    protocol.save(os.path.join(experiment.path, "protocol.yaml"))
    protocol_files.record_recent(experiment)
    return experiment
