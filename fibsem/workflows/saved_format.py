"""Moved to `fibsem.codec.saved_format`; this name goes in 0.8."""

import sys
import warnings

from fibsem.codec import saved_format as _moved

warnings.warn(
    "fibsem.workflows.saved_format moved to fibsem.codec.saved_format; the old name goes in 0.8",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = _moved
