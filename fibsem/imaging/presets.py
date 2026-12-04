"""Imaging presets: named imaging settings the operator saves and switches between
with one click ("survey", "fine", "low dose").

A preset holds how an image is scanned -- resolution, dwell time, the integrations,
drift correction and auto contrast -- and not where or whether it is saved, nor the
field of view, which is where you are looking rather than how. Presets live in the
instrument's session state under ``imaging.presets``, as recent FM channels do:
they are the operator's own, made at this instrument, and the microscope
configuration's ``defaults.imaging`` holds one setting, not a list of them.

Each function takes the `SessionState` to use: the application passes a writable
store, a script a read-only one.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List

from fibsem.session_state import SessionState
from fibsem.structures.settings import ImageSettings

logger = logging.getLogger(__name__)

PRESETS = "imaging.presets"
MAX_PRESETS = 20

# The ImageSettings fields a preset holds.
PRESET_FIELDS = (
    "resolution",
    "dwell_time",
    "line_integration",
    "scan_interlacing",
    "frame_integration",
    "drift_correction",
    "autocontrast",
)


@dataclass
class ImagingPreset:
    name: str
    settings: Dict[str, Any] = field(default_factory=dict)  # PRESET_FIELDS only

    @classmethod
    def from_settings(cls, name: str, settings: ImageSettings) -> "ImagingPreset":
        values = {key: getattr(settings, key) for key in PRESET_FIELDS}
        if values["resolution"] is not None:
            values["resolution"] = [int(v) for v in values["resolution"]]
        return cls(name, values)

    def apply_to(self, settings: ImageSettings) -> ImageSettings:
        """*settings* with this preset's values in place; the rest kept."""
        for key in PRESET_FIELDS:
            if key in self.settings:
                value = self.settings[key]
                if key == "resolution" and value is not None:
                    value = tuple(value)
                setattr(settings, key, value)
        return settings

    def summary(self) -> str:
        """One line on what it sets, for the menu: "1536×1024 · 1 µs · ×4 lines"."""
        s = self.settings
        parts = []
        if s.get("resolution"):
            parts.append("×".join(str(v) for v in s["resolution"]))
        if s.get("dwell_time"):
            parts.append(f"{s['dwell_time'] * 1e6:g} µs")
        for key, word in (
            ("line_integration", "lines"),
            ("frame_integration", "frames"),
            ("scan_interlacing", "interlaced"),
        ):
            if s.get(key) and s[key] > 1:
                parts.append(f"×{s[key]} {word}")
        return " · ".join(parts)

    def to_dict(self) -> dict:
        return {"name": self.name, "settings": dict(self.settings)}


def load_presets(state: SessionState) -> List[ImagingPreset]:
    """The saved presets, in the order they were first saved."""
    data = state.load_section(PRESETS)
    if not isinstance(data, list):
        return []
    presets = []
    for entry in data:
        try:
            name = entry["name"]
            settings = entry.get("settings") or {}
            if not isinstance(name, str) or not isinstance(settings, dict):
                raise ValueError("no name or settings")
            known = {k: v for k, v in settings.items() if k in PRESET_FIELDS}
            presets.append(ImagingPreset(name, known))
        except Exception as e:
            logger.warning(f"Skipping malformed imaging preset {entry}: {e}")
    return presets


def save_preset(preset: ImagingPreset, state: SessionState) -> bool:
    """Save *preset*; one of the same name is replaced where it stands. Returns
    whether it was written (False on a read-only store, or a full list)."""
    presets = load_presets(state)
    names = [p.name for p in presets]
    if preset.name in names:
        presets[names.index(preset.name)] = preset
    elif len(presets) >= MAX_PRESETS:
        return False
    else:
        presets.append(preset)
    return state.save_section(PRESETS, [p.to_dict() for p in presets])


def remove_preset(name: str, state: SessionState) -> bool:
    """Remove the preset called *name*. Returns whether anything was written."""
    presets = load_presets(state)
    remaining = [p for p in presets if p.name != name]
    if len(remaining) == len(presets):
        return False
    return state.save_section(PRESETS, [p.to_dict() for p in remaining])


def rename_preset(old: str, new: str, state: SessionState) -> bool:
    """Rename the preset *old* to *new*, where it stands; one already called *new*
    gives way. Returns whether anything was written."""
    presets = load_presets(state)
    if old == new or old not in [p.name for p in presets]:
        return False
    renamed = [
        ImagingPreset(new, p.settings) if p.name == old else p
        for p in presets
        if p.name != new
    ]
    return state.save_section(PRESETS, [p.to_dict() for p in renamed])
