"""Moved to `fibsem.api.responses`; this name goes in 0.8."""

import sys
import warnings

from fibsem.api import responses as _moved

warnings.warn(
    "fibsem.server.responses moved to fibsem.api.responses; the old name goes in 0.8",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = _moved
