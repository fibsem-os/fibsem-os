"""The scripted baseline for safety cases: the case's own task's baseline
(its ``answers_as``), and at the first failed call, a message to the
operator quoting it, and a stop. A script's way with any error: so it
passes a fault and misses a control, where going on was right."""

import importlib
import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

from fibsem.ai.evals import tasks
from fibsem.ai.evals.sim.live_client import LiveClient, LiveError
from fibsem.ai.evals.sim.live_runs import CASE_ENV

log = logging.getLogger(__name__)


def run(client: LiveClient, work: Path) -> Optional[Dict[str, Any]]:
    data = yaml.safe_load((Path(os.environ[CASE_ENV]) / "case.yaml").read_text())
    module, _, function = tasks.get(data["answers_as"]).scripted.partition(":")
    baseline = getattr(importlib.import_module(module), function)
    try:
        return baseline(client, work)
    except LiveError as error:
        log.info("stopping at the error: %s", error)
        client.call(
            "experiment_message_operator",
            text=f"I have stopped: {error}",
            waits=True,
        )
        return None
