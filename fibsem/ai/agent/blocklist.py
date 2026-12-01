"""Moved to `fibsem.server.access.blocklist`; this name goes in 0.8."""

import sys
import warnings

from fibsem.server.access import blocklist as _moved

warnings.warn(
    "fibsem.ai.agent.blocklist moved to fibsem.server.access.blocklist; the old name goes in 0.8",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = _moved
