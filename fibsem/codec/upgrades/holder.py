"""Sample holder files as older versions wrote them, in the current shape.

- Holder files from before slots carried a calibration record (September 2026) can
  hold a slot position with only some axes (``{x, y, z}``). It has no calibration
  record, so the holder discards it on load; it only has to read.
"""

from __future__ import annotations

from typing import Any, Dict

_POSITION_KEYS = ("x", "y", "z", "r", "t", "coordinate_system")


def _padded(position: Any) -> Any:
    if isinstance(position, dict):
        return {**dict.fromkeys(_POSITION_KEYS), **position}
    return position


def slot(data: Dict[str, Any]) -> Dict[str, Any]:
    """``GridSlot`` data from any version, in the current shape. A slot from before
    slots carried named positions has none, which is its default."""
    data = dict(data)
    data["position"] = _padded(data.get("position"))
    named = data.get("named_positions")
    if isinstance(named, dict):
        data["named_positions"] = {k: _padded(v) for k, v in named.items()}
    return data


def holder(data: Dict[str, Any]) -> Dict[str, Any]:
    """``SampleHolder`` data from any version, in the current shape."""
    slots = data.get("slots")
    if not isinstance(slots, dict):
        return data
    return {**data, "slots": {name: slot(s) for name, s in slots.items()}}
