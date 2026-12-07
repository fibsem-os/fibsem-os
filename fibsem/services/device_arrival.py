"""The stricter rules for arriving at a device: which orientations it takes, and
which of them the travel has been measured in.

Off unless asked for by name: ``arrival`` in ``FIBSEM_STAGE_MODEL`` (a comma-separated
list), or `arrival_rules`. Off, every function here answers as the stage always has.

On, two things change. A device takes only the orientations its entry lists, the
first being the one it is re-posed into when the stage arrives in none of them; an
ask for another is refused. The beams take every orientation, since every re-pose
happens there. And the stage travels to an offset FM only in an orientation the
Fluorescence Microscope Travel calibration was measured in, by that orientation's
measured travel: one record for each device and orientation pair.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import TYPE_CHECKING, Iterator, Optional

from fibsem.structures.settings import FibsemStagePosition
from fibsem.structures.system import BEAMS_STAGE_DEVICE

if TYPE_CHECKING:
    from fibsem.services.stage_movement import StageMovement

_ACTIVE: Optional[bool] = None


def arrival_rules_active() -> bool:
    """Whether the stricter arrival rules apply. Never turned on by
    ``FIBSEM_STAGE_MODEL=1``: only by naming ``arrival``."""
    if _ACTIVE is not None:
        return _ACTIVE
    return "arrival" in os.environ.get("FIBSEM_STAGE_MODEL", "").split(",")


@contextmanager
def arrival_rules(active: bool) -> Iterator[None]:
    """Run a block with the stricter arrival rules on or off."""
    global _ACTIVE
    before, _ACTIVE = _ACTIVE, active
    try:
        yield
    finally:
        _ACTIVE = before


def arrival_orientation(
    movement: "StageMovement",
    device: str,
    stage_position: FibsemStagePosition,
    orientation: Optional[str] = None,
) -> Optional[str]:
    """The orientation a position has to be re-posed into for *device*, or None to
    keep the one it is in.

    An explicit ask is honoured as asked. Otherwise the orientation is kept whenever
    the device images from it, so a traverse does not discard a tilt somebody
    dialled in, and the device's first listed orientation stands in when it does
    not. With the arrival rules on, an ask for an orientation the device does not
    list is refused, except at the beams.
    """
    allowed = movement._device(device).available_orientations
    if orientation is not None:
        strict = arrival_rules_active() and device != BEAMS_STAGE_DEVICE
        if strict and allowed and orientation not in allowed:
            raise ValueError(
                f"The {device} device images from the {' or '.join(allowed)} "
                f"orientation, not {orientation}: add {orientation} to its "
                "available_orientations, and calibrate the travel in it, first."
            )
        return orientation
    current = movement.stage_orientation(stage_position)
    if allowed and current not in allowed:
        # Back from an offset FM's own orientation, the beam orientation beside it:
        # a tilt at the same rotation, not a turn to the first the beams list.
        if current == "FM" and not movement.fm_is_a_pose() and "FIB" in allowed:
            return "FIB"
        return allowed[0]
    return None


def _pair_orientation(movement: "StageMovement", orientation: str) -> str:
    """The name a calibration knows *orientation* by: an offset FM whose orientation
    is the FIB one has it under both names."""
    listed = movement._device("FM").available_orientations
    if orientation not in listed and {orientation, listed[0]} == {"FM", "FIB"}:
        if movement._fm_pose_is_the_fib_pose():
            return listed[0]
    return orientation


def refuse_uncalibrated_fm_travel(
    movement: "StageMovement", orientation: Optional[str] = None
) -> None:
    """Refuse a travel to an offset FM whose travel is not measured for the fitted
    holder. With the arrival rules on, measured in *orientation*, the one the stage
    will hold on the way."""
    if getattr(movement._calibrating, "on", False) or not movement.travels_to_fm():
        return
    stage = movement.parent.system.stage
    pair = None
    if arrival_rules_active() and orientation is not None:
        pair = _pair_orientation(movement, orientation)
    if stage.fm_calibrated(pair):
        return
    calibration = stage.calibration_in(pair)
    if calibration is not None:
        raise ValueError(
            f"Recheck Fluorescence Microscope Travel first: it was calibrated on the holder "
            f"'{calibration.holder}', and '{stage.active_holder}' is fitted. "
            "Travel to the fluorescence microscope stays off until then."
        )
    if stage.device_calibration is not None:
        raise ValueError(
            f"Calibrate Fluorescence Microscope Travel in the {pair} orientation first: "
            "it is calibrated in "
            f"{stage.device_calibration.orientation or 'its first listed orientation'} "
            f"only, and travel to the fluorescence microscope in {pair} stays off "
            "until then."
        )
    raise ValueError(
        "Calibrate Fluorescence Microscope Travel first: travel to the fluorescence microscope stays "
        "off until the Fluorescence Microscope Travel calibration is run for this holder."
    )


@contextmanager
def travelling_in(
    movement: "StageMovement", start: Optional[FibsemStagePosition]
) -> Iterator[None]:
    """Work out a travel by the calibration measured in the orientation *start* is
    in, where the arrival rules are on and there is one of its own."""
    stage = movement.parent.system.stage
    main = stage.device_calibration
    record = None
    known = start is not None and start.r is not None and start.t is not None
    if arrival_rules_active() and main is not None and known:
        held = movement.stage_orientation(start)
        record = stage.calibration_in(_pair_orientation(movement, held))
    if record is None or record is main:
        yield
        return
    stage.device_calibration = record
    try:
        yield
    finally:
        stage.device_calibration = main
