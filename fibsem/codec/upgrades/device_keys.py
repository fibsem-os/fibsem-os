"""A device entry's older key names, read as today's: by the configuration upgrade
and by `SystemSettings.from_dict` for an entry that never went through it. Imports
nothing of fibsem's, so the structures can import it."""

from __future__ import annotations

import logging
from typing import Any, Dict

logger = logging.getLogger(__name__)


def older_device_keys(entry: Dict[str, Any], name: Any = None) -> None:
    """Read an entry's older key names as today's: ``origin`` as ``offset`` and
    ``pose`` as ``orientation``. The new name wins if both are stated."""
    for old, new in (("origin", "offset"), ("pose", "orientation")):
        if old in entry:
            logger.info(f"'{name or entry.get('name')}': `{old}` is read as `{new}`.")
            entry.setdefault(new, entry.pop(old))
