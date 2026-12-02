"""Moved to `fibsem.structures.config_patch`; this name goes in 0.8."""

import sys
import warnings

from fibsem.structures import config_patch as _moved

warnings.warn(
    "fibsem.workflows.config_patch moved to fibsem.structures.config_patch; the old name goes in 0.8",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = _moved
