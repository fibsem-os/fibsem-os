"""Moved to `fibsem.server.access.calls`; this name goes in 0.8."""

import sys
import warnings

from fibsem.server.access import calls as _moved

warnings.warn(
    "fibsem.ai.agent.calls moved to fibsem.server.access.calls; the old name goes in 0.8",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = _moved
