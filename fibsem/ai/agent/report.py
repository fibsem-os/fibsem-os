"""Moved to `fibsem.api.report`; this name goes in 0.8."""

import sys
import warnings

from fibsem.api import report as _moved

warnings.warn(
    "fibsem.ai.agent.report moved to fibsem.api.report; the old name goes in 0.8",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = _moved
