"""Moved to `fibsem.api.images`; this name goes in 0.8."""

import sys
import warnings

from fibsem.api import images as _moved

warnings.warn(
    "fibsem.server.images moved to fibsem.api.images; the old name goes in 0.8",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = _moved
