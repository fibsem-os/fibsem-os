"""Moved to `fibsem.gateway.agent_process`; this name goes in 0.8."""

import sys
import warnings

from fibsem.gateway import agent_process as _moved

warnings.warn(
    "fibsem.server.agent.process moved to fibsem.gateway.agent_process; the old name goes in 0.8",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = _moved
