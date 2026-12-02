"""Moved to `fibsem.ai.agent.files`; this name goes in 0.8."""

import sys
import warnings

from fibsem.ai.agent import files as _moved

warnings.warn(
    "fibsem.server.agent.files moved to fibsem.ai.agent.files; the old name goes in 0.8",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = _moved
