"""The Fluorescence microscope tab of the gateway's Configurations window: the
``fm`` entry's keys and the stage's ``rotation_reference``, each with where its
value comes from. A value is written in the file, worked out by a rule the
page names (the camera's tilt), or missing; the FM Travel calibration and the
objective's focus are shown as measured, read-only. A save changes only the
lines whose value changes, and is refused when an offset FM would be left
without a key it must state.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import yaml

from fibsem.gateway.configuration_parameters import Where, _get, save_fields
from fibsem.gateway.device_servers import (
    _HOST,
    EntryRefused,
    _edited,
    _read,
    _settings,
    _write,
)
from fibsem.geometry.frames import StageModel, pose_camera_tilt
from fibsem.structures.device_keys import (
    OFFSET_FM_REQUIRED_KEYS,
    is_offset,
    orientations_from_list,
)
from fibsem.util.tunnels import valid_destination

__all__ = ["FIELDS", "read", "save"]

FM = "fm"
FIELDS: Dict[str, Where] = {
    "remote": ("device", FM, "remote"),
    "tunnel": ("device", FM, "tunnel"),
    "offset": ("device", FM, "offset"),
    "range": ("device", FM, "range"),
    "orientations": ("device", FM, "orientations"),
    "objective_blocked_axes": ("device", FM, "objective_blocked_axes"),
    "rotation_reference": ("device", "stage", "rotation_reference"),
}
# Keys a save may take out of the entry, sent as an empty string.
REMOVABLE = ("tunnel",)
# Where the ion column is when the file doesn't say, as the app reads it.
ION_COLUMN_TILT = 52.0
FILE, DERIVED, MISSING, NOT_SET = "file", "derived", "missing", "not set"


def _entry(settings: dict, name: str) -> Optional[dict]:
    for item in (settings.get("hardware") or {}).get("devices") or []:
        if isinstance(item, dict) and (item.get("name") or item.get("type")) == name:
            return item
    return None


def camera_tilt_rule(settings: dict) -> Dict[str, Any]:
    """The FM camera's tilt from the electron column, in degrees, when the entry
    states none, and the rule it comes from, as `fm_camera_tilt` works it out at
    connect. None where the entry's orientations can't be read."""
    entry = _entry(settings, FM) or {}
    try:
        names, pose = orientations_from_list(entry.get("orientations") or ["FIB"])
    except ValueError:
        return {"value": None, "rule": "The orientations can't be read."}
    if pose is not None:
        stage = _entry(settings, "stage") or {}
        pre_tilt = (settings.get("calibration") or {}).get("shuttle_pre_tilt") or 0.0
        model = StageModel(
            shuttle_pre_tilt=float(np.radians(float(pre_tilt))),
            rotation_reference=float(
                np.radians(float(stage.get("rotation_reference") or 0.0))
            ),
        )
        return {
            "value": round(pose_camera_tilt(model, pose.r or 0.0, pose.t or 0.0), 2),
            "rule": "Sees the sample face on in the FM orientation (its r and t, "
            "the shuttle pre-tilt and the stage's rotation_reference).",
        }
    if names[0] == "FM":
        return {
            "value": 180.0,
            "rule": "The stage turns the grid over to an objective below it.",
        }
    ion = _entry(settings, "ion") or {}
    tilt = ion.get("column_tilt")
    return {
        "value": float(ION_COLUMN_TILT if tilt is None else tilt),
        "rule": "Parallel to the ion column: the objective images in the FIB "
        "orientation.",
    }


def _calibration(settings: dict) -> Dict[str, Any]:
    """The FM Travel calibration and the objective's positions, as measured."""
    calibration = settings.get("calibration") or {}
    devices = calibration.get("devices") or {}
    objective = calibration.get("objective") or {}
    measured = isinstance(devices, dict) and bool(devices.get("fm"))
    return {
        "travel": {
            "measured": measured,
            "when": devices.get("when") if measured else None,
            "holder": devices.get("holder") if measured else None,
            "checked": devices.get("checked", True) if measured else None,
        },
        "focus_position": objective.get("focus_position"),
        "limit_position": objective.get("limit_position"),
    }


def read(path: Path) -> Optional[Dict[str, Any]]:
    """The fm entry's values and where each comes from; None when the file has
    no fm entry. ``missing`` lists the keys an offset FM must state and doesn't."""
    settings = yaml.safe_load(_read(path)) or {}
    entry = _entry(settings, FM)
    if entry is None:
        return None
    values = {key: _get(settings, where) for key, where in FIELDS.items()}
    offset_fm = is_offset(entry.get("offset"))
    missing = [
        key for key in OFFSET_FM_REQUIRED_KEYS if offset_fm and values[key] is None
    ]
    sources: Dict[str, Dict[str, Any]] = {}
    for key, value in values.items():
        if value is not None:
            sources[key] = {"source": FILE}
        else:
            sources[key] = {"source": MISSING if key in missing else NOT_SET}
    stated = entry.get("camera_tilt")
    if stated is None:
        sources["camera_tilt"] = {"source": DERIVED, **camera_tilt_rule(settings)}
    else:
        sources["camera_tilt"] = {"source": FILE, "value": stated}
    return {
        "values": values,
        "sources": sources,
        "offset_fm": offset_fm,
        "missing": missing,
        "remote_fm": entry.get("remote") is not None,
        "mount_transform": entry.get("mount_transform"),
        "calibration": _calibration(settings),
    }


def _number(key: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EntryRefused(f"{key} is a number, not {value!r}.")
    return float(value)


def _axes(key: str, value: Any, positive: bool) -> Dict[str, float]:
    if not isinstance(value, dict) or not {"x", "y"} <= set(value) <= {"x", "y", "z"}:
        raise EntryRefused(f"{key} is x and y, in metres.")
    axes = {axis: _number(f"{key} {axis}", v) for axis, v in value.items()}
    if positive and any(v <= 0 for v in axes.values()):
        raise EntryRefused(f"{key} is a half-width, more than 0 on each axis.")
    return axes


def _orientations(value: Any) -> List[Any]:
    if not isinstance(value, list):
        raise EntryRefused("orientations is a list: FIB, or {name: FM, r, t}.")
    try:
        orientations_from_list(value)
    except ValueError as error:
        raise EntryRefused(str(error)) from None
    return [
        {
            "name": item["name"],
            "r": _number("r", item["r"]),
            "t": _number("t", item["t"]),
        }
        if isinstance(item, dict)
        else str(item)
        for item in value
    ]


def _checked(key: str, value: Any) -> Any:
    """*value* for *key* as the file holds it, or refused."""
    if key == "remote":
        address, _, port = str(value).rpartition(":")
        if not _HOST.match(address) or not port.isdigit():
            raise EntryRefused(f"remote is <address>:<port>, not {value!r}.")
        return f"{address}:{int(port)}"
    if key == "tunnel":
        if not valid_destination(str(value)):
            raise EntryRefused(f"A tunnel is user@host, not {value!r}.")
        return str(value)
    if key in ("offset", "range"):
        return _axes(key, value, positive=key == "range")
    if key == "orientations":
        return _orientations(value)
    if key == "objective_blocked_axes":
        if not isinstance(value, list) or not set(value) <= set("xyzrt"):
            raise EntryRefused("objective_blocked_axes lists axes of x, y, z, r, t.")
        return [str(axis) for axis in value]
    return _number(key, value)


def save(path: Path, values: Dict[str, Any]) -> None:
    """Write the fields in *values* whose value differs from the file's; an
    empty string takes a removable key out. Refused, with nothing written,
    when a value is refused or an offset FM would lack a key it must state."""
    unknown = sorted(set(values) - set(FIELDS))
    if unknown:
        raise EntryRefused(f"{', '.join(unknown)}: no FM setting here.")
    text = _read(path)
    settings, _ = _settings(text, path.name)
    entry = _entry(settings, FM)
    if entry is None:
        raise EntryRefused(f"{path.name} has no fm entry.")
    removed = [key for key in REMOVABLE if values.get(key) == ""]
    kept = {
        key: _checked(key, value)
        for key, value in values.items()
        if value is not None and key not in removed
    }
    if "offset" in kept and "z" in (entry.get("offset") or {}):
        kept["offset"] = {"z": entry["offset"]["z"], **kept["offset"]}
    after = dict(entry)
    after.update({k: v for k, v in kept.items() if k != "rotation_reference"})
    for key in removed:
        after.pop(key, None)
    if is_offset(after.get("offset")):
        missing = [key for key in OFFSET_FM_REQUIRED_KEYS if after.get(key) is None]
        if missing:
            raise EntryRefused(
                f"The FM is offset from the beams, so it states "
                f"{', '.join(missing)}: fill {'it' if len(missing) == 1 else 'them'} in."
            )
    if removed:
        present = [key for key in removed if key in entry]
        if present:
            _write(path, _edited(text, path.name, FM, {key: None for key in present}))
    save_fields(path, kept, dict(FIELDS), lambda _key, value: value)
