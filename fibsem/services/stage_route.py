"""The steps of a stage move, listed before anything moves.

`RouteStep` is one step. `absolute_route` lists the steps
`StageMovement.safe_absolute_stage_movement` takes, from the same pieces it moves
by: `_route` for a travel between devices, `_rotation_steps` for the tilt and
rotation before a move, and the refusals each makes before anything moves. So a
confirmation can't list a route the stage doesn't take.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional, cast

import numpy as np

from fibsem.structures.settings import FibsemStagePosition
from fibsem.structures.system import BEAMS_STAGE_DEVICE, DEVICE_AXES

if TYPE_CHECKING:
    from fibsem.services.stage_movement import StageMovement


@dataclass
class RouteStep:
    """One step of a stage route, with where it ends.

    ``step`` is retract, turn, travel or insert (`StageMovement.move_to_device`), or
    tilt, rotate or move (`StageMovement.safe_absolute_stage_movement`). A retract or
    insert carries the objective's z there (None where the driver can't say); a turn
    its orientation, r and t; a travel the device it goes to and its translation; a
    tilt its t and a rotate its r. ``position`` is the stage position the step ends
    at, where it is known; for a tilt or rotate, the one axis it moves.
    """

    step: str
    objective_z: Optional[float] = None
    moves_objective: bool = True
    orientation: Optional[str] = None
    r: Optional[float] = None
    t: Optional[float] = None
    device: Optional[str] = None
    translation: Optional[FibsemStagePosition] = None
    position: Optional[FibsemStagePosition] = None

    @property
    def text(self) -> str:
        """The step as an operator reads it in a confirmation."""
        if self.step in ("retract", "insert"):
            verb = "Retract" if self.step == "retract" else "Insert"
            z = "" if self.objective_z is None else f" to z = {_mm(self.objective_z)}"
            return f"{verb} the objective{z}"
        if self.step == "turn":
            pose = ", ".join(
                f"{name} = {np.degrees(value):.1f}°"
                for name, value in (("r", self.r), ("t", self.t))
                if value is not None
            )
            return f"Turn to the {self.orientation} orientation at the beams ({pose})"
        if self.step == "tilt":
            return "Tilt flat (t = 0.0°) before the large rotation"
        if self.step == "rotate":
            return f"Rotate to r = {np.degrees(cast(float, self.r)):.1f}°"
        if self.step == "move":
            return f"Move to {cast(Any, self.position).pretty}"
        place = (
            "back to the beams"
            if self.device == BEAMS_STAGE_DEVICE
            else f"to the {self.device}"
        )
        legs = [
            getattr(self.translation, axis)
            for axis in DEVICE_AXES
            if getattr(self.translation, axis) is not None
        ]
        text = f"Travel {float(np.hypot.reduce(legs)) * 1e3:.1f} mm {place}"
        if self.position is not None:
            text += ", to " + ", ".join(
                f"{axis} = {_mm(getattr(self.position, axis))}"
                for axis in DEVICE_AXES
                if getattr(self.position, axis) is not None
            )
        return text

    def to_dict(self) -> Dict[str, Any]:
        values: Dict[str, Any] = {"step": self.step, "text": self.text}
        if self.step in ("retract", "insert"):
            values["objective_z"] = self.objective_z
        if self.step == "turn":
            values.update(orientation=self.orientation, r=self.r, t=self.t)
        if self.step in ("tilt", "rotate"):
            values.update(r=self.r, t=self.t)
        if self.step == "travel":
            translation = cast(Any, self.translation)  # a travel step has one
            values.update(device=self.device, translation=translation.to_dict())
        if self.position is not None:
            values["position"] = self.position.to_dict()
        return values


def _mm(metres: float) -> str:
    return f"{metres * 1e3:.3f} mm"


def route_lines(steps: List[Dict[str, Any]]) -> List[str]:
    """A plan's steps as numbered lines for an operator. A retract with the
    objective already out from an earlier one is left out: the move asks again,
    and nothing moves."""
    texts: List[str] = []
    out = False
    for step in steps:
        kind = step.get("step") if isinstance(step, dict) else None
        if kind == "retract" and out:
            continue
        out = (out or kind == "retract") and kind != "insert"
        text = step.get("text") if isinstance(step, dict) else None
        if text:
            texts.append(text)
    return [f"{i}. {text}" for i, text in enumerate(texts, 1)]


def absolute_route(
    movement: "StageMovement", target: FibsemStagePosition
) -> List[RouteStep]:
    """The steps `safe_absolute_stage_movement` takes to *target*, in order, from
    where the stage is now. Refuses what it refuses before anything moves."""
    start = movement._position()
    crossing = movement._device_crossing(target, start)
    if crossing is None:
        return _direct(movement, target, start)
    source, device = crossing
    beams = BEAMS_STAGE_DEVICE
    steps: List[RouteStep] = []
    here = start
    if source != beams:
        leg = movement._route(beams, None, start=here)
        steps += leg
        here = _ends(leg, here)
    if device == beams:
        return steps + _direct(movement, target, here)
    steps.append(movement._retract_step())
    at_the_beams = movement.target_position(target, target_device=beams)
    steps += _direct(movement, at_the_beams, here)
    leg = movement._route(device, None, start=at_the_beams)
    return steps + leg + _direct(movement, target, _ends(leg, at_the_beams))


def _direct(
    movement: "StageMovement",
    target: FibsemStagePosition,
    here: FibsemStagePosition,
) -> List[RouteStep]:
    """A move with no travel between devices: the refusal, the tilt and rotation
    before it, then the move."""
    movement._refuse_rotation_at_the_fm(target, here)
    move = RouteStep("move", moves_objective=False, position=target)
    return movement._rotation_steps(target, here) + [move]


def _ends(steps: List[RouteStep], start: FibsemStagePosition) -> FibsemStagePosition:
    """Where the last step that says so ends, else *start*."""
    ends: Optional[FibsemStagePosition] = next(
        (step.position for step in reversed(steps) if step.position is not None),
        None,
    )
    return start if ends is None else ends
