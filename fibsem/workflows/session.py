"""Moved to `fibsem.applications.session`; this name goes in 0.8."""

import sys
import warnings

from fibsem.applications import session as _moved

warnings.warn(
    "fibsem.workflows.session moved to fibsem.applications.session; the old name goes in 0.8",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = _moved
