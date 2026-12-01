"""Moved to `fibsem.imaging.evidence`; this name goes in 0.8."""

import sys
import warnings

from fibsem.imaging import evidence as _moved

warnings.warn(
    "fibsem.workflows.evidence moved to fibsem.imaging.evidence; the old name goes in 0.8",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = _moved
