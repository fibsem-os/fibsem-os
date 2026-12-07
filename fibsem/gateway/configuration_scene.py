"""The Scene tab of the gateway's Configurations window, for a simulator
only: the synthetic sample its beams image (``sim.sample``) and whether its
stage overshoots (``sim.stage_error``). A save changes only the lines whose
value changes, and adds a key or section the file doesn't have yet.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import yaml

from fibsem.gateway.configuration_parameters import Where, _get, save_fields
from fibsem.gateway.device_servers import EntryRefused, _read

__all__ = ["FIELDS", "choices", "read", "save"]

# What each field takes: "switch", "number", "whole", or its choices.
Kind = Union[str, Tuple[str, ...]]
SAMPLE = ("sim", "sample")
FIELDS: Dict[str, Tuple[Where, Kind]] = {
    "sample.enabled": (SAMPLE + ("enabled",), "switch"),
    "sample.preparation": (SAMPLE + ("preparation",), ("plunge", "waffle", "carrier")),
    "sample.cell_type": (
        SAMPLE + ("cell_type",),
        (
            "rpe",
            "mammalian",
            "yeast",
            "bacteria",
            "neuron",
            "mixed",
            "celegans",
            "drosophila",
            "none",
        ),
    ),
    "sample.seed": (SAMPLE + ("seed",), "whole"),
    "sample.grid_mesh": (SAMPLE + ("grid_mesh",), ("square", "hexagonal")),
    "sample.film": (SAMPLE + ("film",), ("holey", "continuous")),
    "sample.grid_pitch": (SAMPLE + ("grid_pitch",), "number"),
    "sample.grid_bar_width": (SAMPLE + ("grid_bar_width",), "number"),
    "sample.grid_radius": (SAMPLE + ("grid_radius",), "number"),
    "sample.grid_rotation": (SAMPLE + ("grid_rotation",), "number"),
    "sample.fiducial": (SAMPLE + ("fiducial",), "switch"),
    "sample.grids_from_holder": (SAMPLE + ("grids_from_holder",), "switch"),
    "sample.contamination_density": (SAMPLE + ("contamination_density",), "number"),
    "sample.ice_density": (SAMPLE + ("ice_density",), "number"),
    "sample.rip_fraction": (SAMPLE + ("rip_fraction",), "number"),
    "sample.noise_sigma": (SAMPLE + ("noise_sigma",), "number"),
    "sample.coincidence_offset": (SAMPLE + ("coincidence_offset",), "number"),
    "stage_error.enabled": (("sim", "stage_error", "enabled"), "switch"),
}


def read(path: Path) -> Dict[str, Any]:
    """Each field's saved value, None where the file doesn't say."""
    settings = yaml.safe_load(_read(path)) or {}
    return {key: _get(settings, where) for key, (where, _) in FIELDS.items()}


def choices() -> Dict[str, List[str]]:
    """The fields that take one of a few words, and their words."""
    return {
        key: list(kind) for key, (_, kind) in FIELDS.items() if isinstance(kind, tuple)
    }


def _checked(key: str, value: Any) -> Any:
    """*value* for *key* as the file holds it, or refused."""
    kind = FIELDS[key][1]
    if kind == "switch":
        if not isinstance(value, bool):
            raise EntryRefused(f"{key} is on or off.")
    elif isinstance(kind, tuple):
        if value not in kind:
            raise EntryRefused(f"{key} is one of {', '.join(kind)}.")
    elif kind == "whole":
        if isinstance(value, bool) or not isinstance(value, int):
            raise EntryRefused(f"{key} is a whole number, not {value!r}.")
    elif isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EntryRefused(f"{key} is a number, not {value!r}.")
    return value


def save(path: Path, values: Dict[str, Any]) -> None:
    """Write the fields in *values* whose value differs from the file's,
    adding the ``sim`` sections they need."""
    places = {key: where for key, (where, _) in FIELDS.items()}
    save_fields(path, values, places, _checked, sections=True)
