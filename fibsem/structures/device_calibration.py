"""The measured travel between the beams and an offset FM, per orientation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from fibsem.structures.settings import FibsemStagePosition

# The axes a device is allowed to constrain.
#
# Linear only, and that is the model rather than a shortcut: a device is a *place*,
# and the pose the sample is held in once the stage is there is the orientation, which
# is the other axis of this model entirely. A device that also fixed r or t would be
# the same conflation this is here to undo. It also sidesteps a units question --
# x/y/z are metres in the configuration, while `rotation_reference` and
# `shuttle_pre_tilt` are degrees, converted at use.
DEVICE_AXES = ("x", "y", "z")


def _stage_position_to_dict(position: FibsemStagePosition) -> Dict[str, float]:
    return {
        axis: float(getattr(position, axis))
        for axis in ("x", "y", "z", "r", "t")
        if getattr(position, axis) is not None
    }


@dataclass
class DeviceCalibration:
    """Where the stage travels between the beams and an offset FM, measured.

    Both origins are the centre of the holder's slot 1: ``fibsem`` with it at the
    beams' coincidence point, in the pose the FM images from, and ``fm`` with it
    under the objective, read at the FM. The stage travels by ``fm - fibsem``, in
    place of the FM entry's nominal ``offset``, which stays for the calibration's
    own first trip. ``holder`` is the holder it was measured on (None: any, as
    the simulator's file states); ``sites`` are each site's measurements, and
    ``checked`` is False when one site measured it, with none to agree.
    """

    fibsem: FibsemStagePosition
    fm: FibsemStagePosition
    holder: Optional[str] = None
    when: Optional[str] = None
    sites: List[Dict[str, Any]] = field(default_factory=list)
    checked: bool = True
    # The orientation it was measured in (None: the FM's first listed), and the
    # records measured in the FM's other orientations, by name.
    orientation: Optional[str] = None
    others: Dict[str, "DeviceCalibration"] = field(default_factory=dict)

    def in_orientation(
        self, orientation: Optional[str], default: Optional[str]
    ) -> Optional["DeviceCalibration"]:
        """The record measured in *orientation*: this one when that is its own
        (*default* where it states none, and for an ask of None), else the one
        among `others`, else None."""
        if orientation is None or orientation == (self.orientation or default):
            return self
        return self.others.get(orientation)

    def translation(self) -> FibsemStagePosition:
        """The stage move from the beams to the FM, on the device axes."""
        return FibsemStagePosition(
            **{
                axis: getattr(self.fm, axis) - getattr(self.fibsem, axis)
                for axis in DEVICE_AXES
                if getattr(self.fm, axis) is not None
                and getattr(self.fibsem, axis) is not None
            }
        )

    def holds_for(self, holder: str) -> bool:
        """Was it measured on *holder*, or on no holder in particular?"""
        return self.holder is None or self.holder == holder

    def to_dict(self) -> dict:
        ddict: Dict[str, Any] = {
            "fibsem": {"origin": _stage_position_to_dict(self.fibsem)},
            "fm": {"origin": _stage_position_to_dict(self.fm)},
            "holder": self.holder,
        }
        if self.when is not None:
            ddict["when"] = self.when
        if self.sites:
            ddict["sites"] = list(self.sites)
        if not self.checked:
            ddict["checked"] = False
        if self.orientation is not None:
            ddict["orientation"] = self.orientation
        if self.others:
            ddict["orientations"] = {
                name: {**other.to_dict(), "orientation": name}
                for name, other in self.others.items()
            }
        return ddict

    @staticmethod
    def from_dict(ddict: dict) -> "DeviceCalibration":
        def origin(name: str) -> FibsemStagePosition:
            values = (ddict.get(name) or {}).get("origin")
            if not values:
                raise ValueError(f"calibration.devices.{name} states no origin.")
            return FibsemStagePosition(**{k: float(v) for k, v in values.items()})

        return DeviceCalibration(
            fibsem=origin("fibsem"),
            fm=origin("fm"),
            holder=ddict.get("holder"),
            when=ddict.get("when"),
            sites=list(ddict.get("sites") or []),
            checked=bool(ddict.get("checked", True)),
            orientation=ddict.get("orientation"),
            others={
                name: DeviceCalibration.from_dict(other)
                for name, other in (ddict.get("orientations") or {}).items()
            },
        )
