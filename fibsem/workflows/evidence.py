"""Moved to `fibsem.imaging.evidence`; this name goes in the next minor release."""

import sys
import warnings

from fibsem.imaging import evidence as _moved

warnings.warn(
    "fibsem.workflows.evidence moved to fibsem.imaging.evidence",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = _moved
