"""Moved to `fibsem.gateway.notifications`; this name goes in 0.8."""

import sys
import warnings

from fibsem.gateway import notifications as _moved

warnings.warn(
    "fibsem.server.notifications moved to fibsem.gateway.notifications; "
    "the old name goes in 0.8",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = _moved
