"""Moved to `fibsem.server.notes`; this name goes in 0.8."""

import sys
import warnings

from fibsem.server import notes as _moved

warnings.warn(
    "fibsem.server.agent.notes moved to fibsem.server.notes; the old name goes in 0.8",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = _moved
