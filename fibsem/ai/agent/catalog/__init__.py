"""Moved to `fibsem.api.catalog`; this name goes in 0.8. Its submodules
answer to their old names too."""

import importlib
import pkgutil
import sys
import warnings

from fibsem.api import catalog as _moved

warnings.warn(
    "fibsem.ai.agent.catalog moved to fibsem.api.catalog; the old name goes in 0.8",
    DeprecationWarning,
    stacklevel=2,
)
for _info in pkgutil.iter_modules(_moved.__path__):
    sys.modules[f"{__name__}.{_info.name}"] = importlib.import_module(
        f"{_moved.__name__}.{_info.name}"
    )
sys.modules[__name__] = _moved
