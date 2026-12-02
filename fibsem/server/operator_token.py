"""Moved to `fibsem.api.operator_token`; this name goes in 0.8."""

import sys
import warnings

from fibsem.api import operator_token as _moved

warnings.warn(
    "fibsem.server.operator_token moved to fibsem.api.operator_token; the old name goes in 0.8",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = _moved
