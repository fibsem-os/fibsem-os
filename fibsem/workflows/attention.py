"""Moved to `fibsem.structures.attention`; this name goes in 0.8."""

import sys
import warnings

from fibsem.structures import attention as _moved

warnings.warn(
    "fibsem.workflows.attention moved to fibsem.structures.attention; the old name goes in 0.8",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = _moved
