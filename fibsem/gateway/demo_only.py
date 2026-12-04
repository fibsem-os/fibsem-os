"""Whether a configuration stays on the Demo microscope when a gateway's own
flags say ``--manufacturer Demo``, as the Hub's simulator's do: the flag
replaces the file's microscope driver, but not a device on a Device Server
or one that names its own driver."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import yaml

from fibsem.codec.upgrades.configuration import upgrade
from fibsem.drivers.registry import normalize_name
from fibsem.instrument import DeviceInstrument, configured_kind
from fibsem.structures.system import read_device_entries

__all__ = ["beyond_demo", "on_demo"]

DEMO = "Demo"


def on_demo(flags: List[str]) -> bool:
    """Whether *flags* name the Demo microscope (``--manufacturer Demo``)."""
    named = None
    for at, flag in enumerate(flags):
        if flag == "--manufacturer" and at + 1 < len(flags):
            named = flags[at + 1]
        elif flag.startswith("--manufacturer="):
            named = flag.split("=", 1)[1]
    return named is not None and normalize_name(named) == normalize_name(DEMO)


def beyond_demo(path: str) -> Optional[str]:
    """Why the configuration at *path*, connected with ``--manufacturer
    Demo``, would still reach a device that isn't the Demo's: a remote entry,
    or an entry on another driver. None when everything it builds is Demo."""
    try:
        settings = upgrade(yaml.safe_load(Path(path).read_text()) or {})
        entries = read_device_entries(settings)
    except (OSError, ValueError, yaml.YAMLError):
        # Connecting reports a file it can't read, and reaches nothing.
        return None
    # A devices-only file is built by its own drivers; --manufacturer is not read.
    own = None
    if configured_kind(settings) == DeviceInstrument.kind:
        own = (settings.get("info") or {}).get("manufacturer")
    for entry in entries.values():
        if entry.enabled is False:
            continue
        if entry.is_remote:
            return f"'{entry.name}' is on a Device Server on another computer"
        driver = entry.driver or own
        if driver and normalize_name(driver) != normalize_name(DEMO):
            return f"'{entry.name}' uses the {driver} driver"
    return None
