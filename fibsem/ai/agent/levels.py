"""Moved to `fibsem.server.access.levels`; this name goes in 0.8."""

import sys
import warnings

from fibsem.server.access import levels as _moved

warnings.warn(
    "fibsem.ai.agent.levels moved to fibsem.server.access.levels; the old name goes in 0.8",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = _moved
