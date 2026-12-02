"""Moved to `fibsem.applications.microscope_server`; this name goes in 0.8."""

import sys
import warnings

from fibsem.applications import microscope_server as _moved

warnings.warn(
    "fibsem.server.microscope_server moved to fibsem.applications.microscope_server; the old name goes in 0.8",
    DeprecationWarning,
    stacklevel=2,
)
# `python -m fibsem.server.microscope_server` still starts the server.
if __name__ == "__main__":
    raise SystemExit(_moved.main())
sys.modules[__name__] = _moved
