"""Moved to `fibsem.gateway.records`; this name goes in 0.8."""

import sys
import warnings

from fibsem.gateway import records as _moved

warnings.warn(
    "fibsem.records moved to fibsem.gateway.records; the old name goes in 0.8",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = _moved
