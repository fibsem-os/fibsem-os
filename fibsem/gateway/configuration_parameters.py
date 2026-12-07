"""The Parameters tab of the gateway's Configurations window: the values a
session starts from (``defaults:``), the columns' and stage's facts
(``hardware.devices``, ``calibration:``), and the choices and limits each
may take, as the microscope itself describes them (`Device.describe`).

The choices come from the running app when it is connected with this
configuration; for a simulator with no app, from a simulator the gateway
starts for a moment in a process of its own; for a real microscope with no
app, from nowhere: its boxes hold the saved values and nothing is connected
to fill them. A save changes only the lines whose value changes.
"""

from __future__ import annotations

import copy
import json
import os
import re
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import yaml

from fibsem.gateway.device_servers import (
    EntryRefused,
    _edited,
    _read,
    _settings,
    _text,
    _value_replaced,
    _write,
)

__all__ = ["FIELDS", "choices", "read", "save"]

# Where each field lives: ("defaults", ...) and ("calibration", ...) are
# paths of keys in the file; ("device", name, key) is a key of a device's
# entry. Then the device and parameter whose choices it takes, if any.
Where = Tuple[str, ...]
FIELDS: Dict[str, Tuple[Where, Optional[Tuple[str, str]]]] = {
    "electron.voltage": (("defaults", "electron", "voltage"), ("electron", "voltage")),
    "electron.current": (("defaults", "electron", "current"), ("electron", "current")),
    "electron.detector_type": (
        ("defaults", "electron", "detector_type"),
        ("electron", "detector_type"),
    ),
    "electron.detector_mode": (
        ("defaults", "electron", "detector_mode"),
        ("electron", "detector_mode"),
    ),
    "ion.voltage": (("defaults", "ion", "voltage"), ("ion", "voltage")),
    "ion.current": (("defaults", "ion", "current"), ("ion", "current")),
    "ion.detector_type": (
        ("defaults", "ion", "detector_type"),
        ("ion", "detector_type"),
    ),
    "ion.column_tilt": (("device", "ion", "column_tilt"), None),
    "stage.shuttle_pre_tilt": (("calibration", "shuttle_pre_tilt"), None),
    "stage.rotation_reference": (("device", "stage", "rotation_reference"), None),
    "electron.eucentric_height": (("device", "electron", "eucentric_height"), None),
    "ion.eucentric_height": (("device", "ion", "eucentric_height"), None),
    "imaging.resolution": (
        ("defaults", "imaging", "resolution"),
        ("electron", "resolution"),
    ),
    "imaging.hfw": (("defaults", "imaging", "hfw"), ("electron", "hfw")),
    "imaging.dwell_time": (
        ("defaults", "imaging", "dwell_time"),
        ("electron", "dwell_time"),
    ),
    "imaging.beam_type": (("defaults", "imaging", "beam_type"), None),
    "imaging.autocontrast": (("defaults", "imaging", "autocontrast"), None),
    "imaging.save": (("defaults", "imaging", "save"), None),
    "apply_on_connect": (("defaults", "apply_on_connect"), None),
    "beams_on_at_connect": (("defaults", "beams_on_at_connect"), None),
}
SWITCHES = {
    "imaging.autocontrast",
    "imaging.save",
    "apply_on_connect",
    "beams_on_at_connect",
}
WORDS = {
    "imaging.beam_type",
    "electron.detector_type",
    "electron.detector_mode",
    "ion.detector_type",
}
BEAM_TYPES = ["ELECTRON", "ION"]
# How long a simulator may take to start and describe itself.
SIMULATOR_S = 90.0


def _device_entry(settings: dict, name: str) -> dict:
    for item in (settings.get("hardware") or {}).get("devices") or []:
        if isinstance(item, dict) and (item.get("name") or item.get("type")) == name:
            return item
    return {}


def _get(settings: dict, where: Where) -> Any:
    if where[0] == "device":
        return _device_entry(settings, where[1]).get(where[2])
    node: Any = settings
    for key in where:
        node = node.get(key) if isinstance(node, dict) else None
    return node


def read(path: Path) -> Dict[str, Any]:
    """Each field's saved value, None where the file doesn't say."""
    settings = yaml.safe_load(_read(path)) or {}
    return {key: _get(settings, where) for key, (where, _) in FIELDS.items()}


def _quiet(line: str) -> bool:
    return not line.strip() or line.lstrip().startswith("#")


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _block_end(lines: List[str], at: int, end: int) -> int:
    """The line after the key at *at* and everything nested under it."""
    indent = _indent(lines[at])
    after = at + 1
    for i in range(at + 1, end):
        if _quiet(lines[i]):
            continue
        if _indent(lines[i]) <= indent:
            break
        after = i + 1
    return after


def _set_nested(
    text: str, name: str, keys: Sequence[str], value: Any, sections: bool = False
) -> str:
    """*text* with the mapping key at *keys* set to *value*, keeping the
    line's comment; the last key is added to its section when missing, and
    a missing section is added when *sections*, else refused."""
    lines = text.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    start, end, parent = 0, len(lines), -1
    for depth, key in enumerate(keys):
        child = None
        found = None
        last = start
        for i in range(start, end):
            if _quiet(lines[i]):
                continue
            indent = _indent(lines[i])
            if indent <= parent:
                end = i
                break
            child = indent if child is None else child
            if indent == child:
                last = i
                if re.match(rf"^\s*{re.escape(key)}:(\s|$)", lines[i]):
                    found = i
                    break
        if found is None:
            if depth < len(keys) - 1 and not sections:
                raise EntryRefused(
                    f"{name} has no {'.'.join(keys[: depth + 1])} section: add it in the app."
                )
            at = parent + 4 if child is None else child
            added = [
                f"{' ' * (at + 4 * i)}{k}:\n" for i, k in enumerate(keys[depth:-1])
            ]
            added.append(
                f"{' ' * (at + 4 * (len(keys) - 1 - depth))}{keys[-1]}: {_text(value)}\n"
            )
            spot = start if child is None else _block_end(lines, last, end)
            lines[spot:spot] = added
            return "".join(lines)
        if depth == len(keys) - 1:
            lines[found] = _value_replaced(lines[found], key, value)
            return "".join(lines)
        parent = _indent(lines[found])
        start = found + 1
        for i in range(start, len(lines)):
            if not _quiet(lines[i]) and _indent(lines[i]) <= parent:
                end = i
                break
        else:
            end = len(lines)
    return "".join(lines)


def _checked(key: str, value: Any) -> Any:
    """*value* for *key* as the file holds it, or refused."""
    if key in SWITCHES:
        if not isinstance(value, bool):
            raise EntryRefused(f"{key} is on or off.")
        return value
    if key == "imaging.beam_type":
        if value not in BEAM_TYPES:
            raise EntryRefused("The imaging beam is ELECTRON or ION.")
        return value
    if key in WORDS:
        if not isinstance(value, str) or not re.match(
            r"^[A-Za-z][A-Za-z0-9 _-]{0,63}$", value
        ):
            raise EntryRefused(f"{key} is a name, not {value!r}.")
        return value
    if key == "imaging.resolution":
        if (
            not isinstance(value, list)
            or len(value) != 2
            or not all(isinstance(v, int) and 0 < v < 100000 for v in value)
        ):
            raise EntryRefused("A resolution is two whole numbers of pixels.")
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EntryRefused(f"{key} is a number, not {value!r}.")
    return value


def save(path: Path, values: Dict[str, Any]) -> None:
    """Write the fields in *values* whose value differs from the file's."""
    places = {key: where for key, (where, _) in FIELDS.items()}
    save_fields(path, values, places, _checked)


def save_fields(
    path: Path,
    values: Dict[str, Any],
    places: Dict[str, Where],
    checked: Callable[[str, Any], Any],
    sections: bool = False,
) -> None:
    """Write the fields in *values* whose value differs from the file's,
    each at its place in *places*, as *checked* lets it; a missing section
    is added when *sections*, else refused. None leaves a field as it is."""
    text = _read(path)
    _settings(text, path.name)
    before = yaml.safe_load(text) or {}
    expected = copy.deepcopy(before)
    for key, raw in values.items():
        if key not in places:
            raise EntryRefused(f"{key} is no parameter here.")
        if raw is None:
            continue
        where = places[key]
        value = checked(key, raw)
        if _get(before, where) == value:
            continue
        if where[0] == "device":
            text = _edited(text, path.name, where[1], {where[2]: value})
            entry = _device_entry(expected, where[1])
            if not entry:
                raise EntryRefused(f"{path.name} has no {where[1]} entry.")
            entry[where[2]] = value
        else:
            text = _set_nested(text, path.name, where, value, sections)
            node = expected
            for part in where[:-1]:
                if not isinstance(node.get(part), dict):
                    node[part] = {}
                node = node[part]
            node[where[-1]] = value
    if yaml.safe_load(text) != expected:
        raise EntryRefused(f"{path.name} couldn't be edited safely: change it by hand.")
    if text != _read(path):
        _write(path, text)


def _from_described(described: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Each field's ``{choices, limits}`` from devices' `describe` answers."""
    found: Dict[str, Any] = {}
    for key, (_, source) in FIELDS.items():
        if source is None:
            continue
        parameter = (described.get(source[0]) or {}).get(source[1]) or {}
        choices = parameter.get("choices")
        if choices is not None:
            choices = [list(c) if isinstance(c, (list, tuple)) else c for c in choices]
        if choices or parameter.get("limits"):
            found[key] = {"choices": choices, "limits": parameter.get("limits")}
    found["imaging.beam_type"] = {"choices": BEAM_TYPES, "limits": None}
    return found


_cache: Dict[Tuple[str, float], Dict[str, Any]] = {}
_cache_lock = threading.Lock()


def _simulated(path: Path, run: Callable[..., Any] = subprocess.run) -> Dict[str, Any]:
    """The electron and ion columns' `describe`, from a simulator started
    for a moment from *path* in a process of its own; kept until the file
    changes."""
    key = (str(path), os.path.getmtime(path))
    with _cache_lock:
        if key in _cache:
            return _cache[key]
    done = run(
        [sys.executable, "-m", "fibsem.gateway.configuration_parameters", str(path)],
        capture_output=True,
        text=True,
        timeout=SIMULATOR_S,
    )
    if done.returncode != 0:
        said = (done.stderr or "").strip().splitlines()
        raise EntryRefused(
            f"The simulator didn't start: {said[-1] if said else done.returncode}"
        )
    described = json.loads(done.stdout.strip().splitlines()[-1])
    with _cache_lock:
        _cache[key] = described
    return described


def choices(
    path: Path,
    simulator: bool,
    running: Callable[[], Optional[Dict[str, Dict[str, Any]]]],
    simulate: Callable[[Path], Dict[str, Any]] = _simulated,
) -> Dict[str, Any]:
    """``{source, fields}``: where the choices came from ("app",
    "simulator" or "saved", meaning none), and each field's choices and
    limits. *running* answers the app's devices when it is connected with
    this configuration, else None."""
    described = running()
    if described is not None:
        return {"source": "app", "fields": _from_described(described)}
    if simulator:
        return {"source": "simulator", "fields": _from_described(simulate(path))}
    return {
        "source": "saved",
        "fields": {"imaging.beam_type": {"choices": BEAM_TYPES, "limits": None}},
    }


def _describe_simulator(path: str) -> Dict[str, Any]:
    """Start the simulator *path* describes, with nothing applied or
    turned on, and answer its columns' `describe`."""
    import logging

    from fibsem import utils

    logging.disable(logging.WARNING)
    microscope, _ = utils.setup_session(
        config_path=Path(path),
        setup_logging=False,
        apply_defaults=False,
        beams_on=False,
    )
    devices = microscope.devices
    return {
        name: devices[name].describe()
        for name in ("electron", "ion")
        if name in devices
    }


def _main(argv: List[str]) -> int:
    print(json.dumps(_describe_simulator(argv[0]), default=str))
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
