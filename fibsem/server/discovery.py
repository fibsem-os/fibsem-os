"""Moved to `fibsem.api.discovery`; this name goes in 0.8."""

import sys
import warnings

from fibsem.api import discovery as _moved

warnings.warn(
    "fibsem.server.discovery moved to fibsem.api.discovery; the old name goes in 0.8",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = _moved
