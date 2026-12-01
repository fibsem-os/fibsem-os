"""Moved to `fibsem.api.parts`; this name goes in 0.8."""

import sys
import warnings

from fibsem.api import parts as _moved

warnings.warn(
    "fibsem.server.parts moved to fibsem.api.parts; the old name goes in 0.8",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = _moved
