"""Moved to `fibsem.structures.config_patch`; this name goes in the next minor release."""

import sys
import warnings

from fibsem.structures import config_patch as _moved

warnings.warn(
    "fibsem.workflows.config_patch moved to fibsem.structures.config_patch",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = _moved
