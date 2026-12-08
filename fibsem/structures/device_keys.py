"""The keys a configured device entry states for where the stage takes it, read and
checked: ``orientations``, the keys no longer read, and what an offset FM must state."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from fibsem.structures.settings import FibsemStagePosition

# The named orientations the microscope derives poses for -- see
# `StageMovement.update_orientations`. The poses themselves are computed from physical
# parameters (pre-tilt, column tilt, milling angle); these are the only names a device's
# `orientations` may reference.
KNOWN_ORIENTATIONS = ("SEM", "FIB", "MILLING", "FM")

# What a configured device's range is when it states none: 1 mm on each axis its origin
# sets.
DEFAULT_DEVICE_RANGE_EXTENT: float = 1.0e-3

# Keys a device entry no longer reads, each with the one that took its place.
RETIRED_DEVICE_KEYS = {
    "origin": "offset",
    "pose": "orientations, as {name: FM, r, t}",
    "orientation": "orientations, as {name: FM, r, t}",
    "available_orientations": "orientations",
}

# What an offset FM must state: nothing about where it is defaults quietly.
OFFSET_FM_REQUIRED_KEYS = ("range", "orientations", "objective_blocked_axes")


def orientations_from_list(
    items: Any,
) -> Tuple[List[str], Optional[FibsemStagePosition]]:
    """An entry's ``orientations``: the names, first the default, and the FM's own
    r and t when an item gives them. Each item is a name, or ``{name, r, t}``.
    Only FM may give r and t: the others follow from the instrument's geometry."""
    if not items:
        raise ValueError(
            "orientations is empty: a device that can image from no orientation. "
            f"Name at least one of {list(KNOWN_ORIENTATIONS)}, or leave the key out "
            "for the device's default."
        )
    names: List[str] = []
    pose = None
    for item in items:
        if isinstance(item, dict):
            name = str(item.get("name") or "")
            if set(item) != {"name", "r", "t"}:
                raise ValueError(
                    f"orientations: {item!r} takes name, r and t (degrees)."
                )
            if name != "FM":
                raise ValueError(
                    f"orientations: {name or item!r} gets its r and t from the "
                    f"instrument; only FM states its own. Write {name or 'it'} as a "
                    "plain name."
                )
            pose = FibsemStagePosition(
                r=float(np.radians(float(item["r"]))),
                t=float(np.radians(float(item["t"]))),
            )
        else:
            name = str(item)
        if name in names:
            raise ValueError(f"orientations names {name} twice.")
        names.append(name)
    # Validated here, at the one place configuration enters, because a typo would
    # otherwise be perfectly quiet: the conjunction that reads this list would
    # simply never be true, and the instrument would be dead with no error.
    unknown = [o for o in names if o not in KNOWN_ORIENTATIONS]
    if unknown:
        raise ValueError(
            f"Unknown orientation(s) {unknown}. "
            f"Known orientations: {list(KNOWN_ORIENTATIONS)}"
        )
    return names, pose


def refuse_retired_keys(name: str, options: Mapping[str, Any]) -> None:
    """Refuse a key a device entry no longer reads, naming the one to write."""
    for old, new in RETIRED_DEVICE_KEYS.items():
        if old in options:
            raise ValueError(
                f"hardware.devices: '{name}' states {old}, which is no longer "
                f"read. Write {new}."
            )


def is_offset(offset: Any) -> bool:
    """Whether an FM's offset puts it elsewhere on the stage (an objective beside the
    beams), rather than a small correction to the beams' point (a compustage's)."""
    offset = offset or {}
    return any(
        abs(float(offset.get(axis) or 0.0)) > DEFAULT_DEVICE_RANGE_EXTENT
        for axis in ("x", "y")
    )


def refuse_stated_camera_tilt(
    name: str, position: Mapping[str, Any], options: Mapping[str, Any]
) -> None:
    """Refuse a camera_tilt beside an FM orientation with its own r and t: the
    camera sees the sample face on there, so its tilt follows from them."""
    own = any(isinstance(o, dict) for o in position.get("orientations") or [])
    if own and options.get("camera_tilt") is not None:
        raise ValueError(
            f"hardware.devices: '{name}' states both camera_tilt and an FM "
            "orientation with its own r and t. The camera's tilt follows from "
            "them; leave camera_tilt out."
        )


def check_offset_fm(
    name: str, position: Dict[str, Any], options: Mapping[str, Any]
) -> None:
    """An FM away from the beams states its range, orientations and blocked axes."""
    missing = [
        key
        for key in OFFSET_FM_REQUIRED_KEYS
        if key not in position and key not in options
    ]
    if missing:
        raise ValueError(
            f"hardware.devices: '{name}' is offset from the beams but states "
            f"no {', '.join(missing)}. An offset FM states its range (half-width, "
            "metres), its orientations (FIB, or {name: FM, r, t}) and "
            "objective_blocked_axes (a METEOR's is [t])."
        )
