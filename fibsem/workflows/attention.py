"""Moved to `fibsem.structures.attention`; this name goes in the next minor release."""

import sys
import warnings

from fibsem.structures import attention as _moved

warnings.warn(
    "fibsem.workflows.attention moved to fibsem.structures.attention",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = _moved
