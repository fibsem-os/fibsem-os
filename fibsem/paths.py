"""Where fibsemOS keeps what it writes, apart from what ships in the package.

Everything an install writes lives under one state root, ``~/.fibsem``: settings,
logs, discovery files, pairing tokens and the agent's sessions alike. The package
folder holds only shipped files and is never written.

``FIBSEM_HOME`` moves the whole root, for the test suite and eval runs, which
keep each run's files apart from the account's. It is not a setting for a
microscope PC: a process started without it looks in ``~/.fibsem``, so every
process that must find another needs the same value. Some modules read it at
import (`fibsem.api.discovery.DISCOVERY_DIR`, the Device Server's default
configuration), so set it before importing fibsem, as the test suite does.
"""

import os
from pathlib import Path

STATE_ROOT_ENV = "FIBSEM_HOME"

PACKAGE_DIR = Path(__file__).resolve().parent


def state_root() -> Path:
    """The folder everything this install writes goes under."""
    override = os.environ.get(STATE_ROOT_ENV)
    return Path(override).expanduser() if override else Path.home() / ".fibsem"
