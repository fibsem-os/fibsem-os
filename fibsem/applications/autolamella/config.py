"""AutoLamella's paths and the default name of a new experiment."""

import logging
import os

from fibsem import config as _cfg
from fibsem import shipped_copies

BASE_PATH = os.path.dirname(__file__)
CONFIG_PATH = BASE_PATH
# Where a new experiment goes when the preferences name no folder.
LOG_PATH = _cfg.EXPERIMENTS_PATH
PROTOCOL_PATH = os.path.join(BASE_PATH, "protocol", "legacy", "protocol-on-grid.yaml")
TASK_PROTOCOL_PATH = os.path.join(BASE_PATH, "protocol", "task-protocol.yaml")
# The operator's own protocols, with copies of the shipped ones.
USER_PROTOCOL_PATH = os.path.join(_cfg.STATE_PATH, "autolamella", "protocols")
EXPERIMENT_NAME = "AutoLamella"

os.makedirs(USER_PROTOCOL_PATH, exist_ok=True)

# The shipped task protocols, copied beside the operator's.
try:
    shipped_copies.copy_shipped(os.path.dirname(TASK_PROTOCOL_PATH), USER_PROTOCOL_PATH)
except Exception:
    logging.getLogger(__name__).exception(
        "Could not copy the shipped protocols into the protocol folder."
    )
