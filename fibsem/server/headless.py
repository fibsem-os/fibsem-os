"""Moved to `fibsem.applications.headless`; this name goes in 0.8."""

import sys
import warnings

from fibsem.applications import headless as _moved

warnings.warn(
    "fibsem.server.headless moved to fibsem.applications.headless; the old name goes in 0.8",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = _moved
