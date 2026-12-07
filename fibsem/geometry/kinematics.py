"""The stage as one kinematic tree, and the three things every caller asks of it.

Links are the rigid parts, in order from the chamber: tilt cradle, x/y/z carriage,
rotation stage, shuttle (with its fixed pre-tilt). Joints are the axes between them: t,
x, y, z, r. A device is a frame in the chamber: where it focuses and which way it
looks. From the chain come `move_to_view` (a site at a device, in an orientation), `project` (a
position in a view) and `move_along_sample` (a move along the surface). The chamber frame is that of
`fibsem.geometry.frames`, with its origin at the beams' coincidence point; metres and
radians throughout.

Callers that have moved over ask `stage_model_active` first and keep today's geometry
when it says no, which is the default: set ``FIBSEM_STAGE_MODEL=1``, or call
`use_stage_model`, to run them on the tree.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import Dict, Iterator, List, Mapping, Optional, Tuple

import numpy as np

from fibsem.geometry.frames import UP, image_y_axis, rotate_x, rotate_z
from fibsem.structures.settings import FibsemStagePosition
from fibsem.structures.system import BEAMS_STAGE_DEVICE as BEAMS

X_AXIS = np.array([1.0, 0.0, 0.0])

_ACTIVE: Optional[bool] = None


def rigid_pitch() -> bool:
    """Whether a step on the tree turns the surface the way sites turn. Off, the
    default, it turns it the way today's step does, so the two agree at every
    rotation; ``FIBSEM_STAGE_MODEL_PITCH=rigid`` turns it on."""
    return os.environ.get("FIBSEM_STAGE_MODEL_PITCH") == "rigid"


def stage_model_active() -> bool:
    """Whether callers take their geometry from the tree, not from today's rules."""
    if _ACTIVE is not None:
        return _ACTIVE
    return os.environ.get("FIBSEM_STAGE_MODEL") == "1"


def use_stage_model(active: Optional[bool]) -> None:
    """Turn the tree on or off for this process; None goes back to the environment."""
    global _ACTIVE
    _ACTIVE = active


@contextmanager
def stage_model(active: bool) -> Iterator[None]:
    """Run a block with the tree on or off, whatever the process is set to."""
    global _ACTIVE
    before, _ACTIVE = _ACTIVE, active
    try:
        yield
    finally:
        _ACTIVE = before


@dataclass(frozen=True)
class Joint:
    """An axis between two links: its kind and its direction in the parent link."""

    name: str
    kind: str  # "prismatic", "revolute" or "fixed"
    axis: Tuple[float, float, float]


@dataclass(frozen=True)
class Link:
    """A rigid part, hung from its parent by one joint. The chamber has neither."""

    name: str
    parent: Optional[str] = None
    joint: Optional[Joint] = None


@dataclass(frozen=True)
class DeviceFrame:
    """A device in the chamber: its focus point and its view.

    Args:
        name: the stage device's name.
        travel: the stage (x, y, z) move from the beams to the device, at ``tilt``.
        tilt: the stage tilt ``travel`` was stated at, in radians.
        view_tilt: tilt of the viewing axis from the electron column, in radians.
    """

    name: str
    travel: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    tilt: float = 0.0
    view_tilt: float = 0.0


@dataclass(frozen=True)
class StageTree:
    """The stage's joints and the devices around it.

    Args:
        shuttle_pre_tilt: the fixed pre-tilt joint, in radians.
        rotation_reference: the rotation at which the pre-tilt slopes towards the
            electron column's side, in radians.
        rotation_centre: the stage (x, y) that puts the rotation axis under the beams.
        has_rotation: False for a stage with no rotation joint.
        rotation_sense: +1 where the sample turns counter-clockwise in stage x-y as
            ``r`` grows, -1 where it turns clockwise.
        surface_sense: which way ``r`` turns the surface a step slides along. None
            is the sense sites turn by, which is what a rigid stage does; the other
            sign is what today's step uses.
        translation_sense: -1 where a growing stage coordinate carries the sample
            against the chamber's axis (the stage reports where the beams are on the
            sample), +1 where it carries it along.
        tilt_axis_height: the tilt axis's height above the coincidence point.
        chamber_x_sense: -1 where the frame the tree works in is the chamber's mirror
            image along x, +1 where it is the chamber itself. The tree's frame takes
            image x as its x and a stage coordinate as where the beams sit on the
            sample; on an instrument with an offset fluorescence microscope on the
            right of someone standing behind the ion column, that is the mirror image.
        devices: the device frames, by name. The beams are always present.
    """

    shuttle_pre_tilt: float = 0.0
    rotation_reference: float = 0.0
    rotation_centre: Tuple[float, float] = (0.0, 0.0)
    has_rotation: bool = True
    rotation_sense: float = -1.0
    surface_sense: Optional[float] = None
    translation_sense: float = -1.0
    tilt_axis_height: float = 0.0
    chamber_x_sense: float = -1.0
    devices: Mapping[str, DeviceFrame] = field(
        default_factory=lambda: {BEAMS: DeviceFrame(BEAMS)}
    )

    @classmethod
    def from_geometry(
        cls,
        geometry,
        devices: Optional[Mapping[str, DeviceFrame]] = None,
        has_rotation: bool = True,
    ) -> "StageTree":
        """The tree for a stamped `FibsemHardwareGeometry` (degrees there).

        The geometry holds no device focus points, so a device away from the beams
        comes in through ``devices``.
        """
        frames: Dict[str, DeviceFrame] = {BEAMS: DeviceFrame(BEAMS)}
        centre = geometry.rotation_centre or (0.0, 0.0)
        frames.update(devices or {})
        return cls(
            shuttle_pre_tilt=float(np.deg2rad(geometry.shuttle_pre_tilt)),
            rotation_reference=float(np.deg2rad(geometry.rotation_reference)),
            rotation_centre=(float(centre[0]), float(centre[1])),
            has_rotation=has_rotation,
            devices=frames,
        )

    @classmethod
    def from_microscope(cls, microscope) -> "StageTree":
        """The tree for a connected microscope, read from what it already states: its
        geometry, and where and at what tilt its fluorescence microscope is reached."""
        movement = microscope.stage_movement
        orientations = movement.orientations
        travel = movement._device_translation(BEAMS, "FM")
        at = orientations.get("FM") or orientations["FIB"]
        fm = DeviceFrame(
            "FM",
            travel=(travel.x or 0.0, travel.y or 0.0, travel.z or 0.0),
            tilt=at.t,
            view_tilt=float(np.deg2rad(movement.camera_tilt)),
        )
        return cls.from_geometry(
            microscope.hardware_geometry(),
            devices={"FM": fm},
            has_rotation=bool(microscope.system.stage.rotation),
        )

    # -- the tree ----------------------------------------------------------------------

    def links(self) -> List[Link]:
        """The links and joints, in order from the chamber."""
        chain = [
            Link("chamber"),
            Link("tilt_cradle", "chamber", Joint("t", "revolute", (1.0, 0.0, 0.0))),
            Link("carriage_x", "tilt_cradle", Joint("x", "prismatic", (1.0, 0.0, 0.0))),
            Link("carriage_y", "carriage_x", Joint("y", "prismatic", (0.0, 1.0, 0.0))),
            Link("carriage_z", "carriage_y", Joint("z", "prismatic", (0.0, 0.0, 1.0))),
        ]
        top = "carriage_z"
        if self.has_rotation:
            axis = (0.0, 0.0, float(self.rotation_sense))
            chain.append(Link("rotation_stage", top, Joint("r", "revolute", axis)))
            top = "rotation_stage"
        chain.append(Link("shuttle", top, Joint("pre_tilt", "fixed", (1.0, 0.0, 0.0))))
        return chain

    # -- the chain ---------------------------------------------------------------------

    def _turn(self, r: Optional[float]) -> np.ndarray:
        """The rotation joint: the shuttle's turn on the carriage."""
        if not self.has_rotation or r is None:
            return np.eye(3)
        return rotate_z(self.rotation_sense * (r - self.rotation_reference))

    def _centre(self) -> np.ndarray:
        return np.array([self.rotation_centre[0], self.rotation_centre[1], 0.0])

    def _axis(self) -> np.ndarray:
        return np.array([0.0, 0.0, self.tilt_axis_height])

    def looks_from_below(self, device: str) -> bool:
        """Whether a device views the sample from under it: its axis points more
        down than up."""
        return bool(np.cos(self.devices[device].view_tilt) < 0.0)

    def needs_travel(self, device: str) -> bool:
        """Whether the stage travels to reach a device, its focus being somewhere
        other than the beams'."""
        return bool(np.any(np.abs(self.devices[device].travel) > 0.0))

    def focus(self, device: str) -> np.ndarray:
        """A device's focus point in the chamber, from the coincidence point."""
        frame = self.devices[device]
        travel = np.array(frame.travel, dtype=float)
        return rotate_x(frame.tilt) @ (self.translation_sense * travel)

    def forward(self, position: FibsemStagePosition, point: np.ndarray) -> np.ndarray:
        """Where a shuttle point is in the chamber with the stage at ``position``."""
        stage = _xyz(position)
        travelled = self.translation_sense * (stage - self._centre())
        on_carriage = self._turn(position.r) @ point + travelled
        return rotate_x(position.t or 0.0) @ (on_carriage - self._axis()) + self._axis()

    def point_at(
        self, position: FibsemStagePosition, chamber: np.ndarray
    ) -> np.ndarray:
        """The shuttle point that sits at a chamber point with the stage at ``position``."""
        on_carriage = rotate_x(-(position.t or 0.0)) @ (chamber - self._axis())
        travelled = self.translation_sense * (_xyz(position) - self._centre())
        return self._turn(position.r).T @ (on_carriage + self._axis() - travelled)

    def solve(
        self, point: np.ndarray, chamber: np.ndarray, r: float, t: float
    ) -> Tuple[float, float, float]:
        """The stage (x, y, z) that puts a shuttle point at a chamber point, at (r, t).

        Linear, because the orientation fixes both rotary joints.
        """
        on_carriage = rotate_x(-t) @ (chamber - self._axis()) + self._axis()
        travelled = on_carriage - self._turn(r) @ point
        stage = self._centre() + self.translation_sense * travelled
        return float(stage[0]), float(stage[1]), float(stage[2])

    def in_chamber(self, point) -> np.ndarray:
        """A point or direction of the tree's frame, in the real chamber: x to the
        right of someone standing behind the ion column, y away from them, z up.
        Its own inverse."""
        return np.asarray(point, dtype=float) * np.array(
            [self.chamber_x_sense, 1.0, 1.0]
        )

    def surface_normal(self, r: float, t: float) -> np.ndarray:
        """The sample surface normal in the chamber."""
        return rotate_x(t) @ self._surface_normal_on_carriage(r)

    def _surface_normal_on_carriage(self, r: float) -> np.ndarray:
        turn = self._turn(r)
        if self.surface_sense not in (None, self.rotation_sense):
            turn = turn.T  # the same angle, the other way
        return turn @ rotate_x(-self.shuttle_pre_tilt) @ UP

    # -- the three operations ----------------------------------------------------------

    def move_to_view(
        self,
        position: FibsemStagePosition,
        orientation: Tuple[float, float],
        device: str = BEAMS,
        source: str = BEAMS,
    ) -> FibsemStagePosition:
        """The stage position that holds the site ``position`` has at ``source``'s
        focus at ``device``'s focus instead, in ``orientation`` (r, t). A new position.
        """
        r, t = orientation
        point = self.point_at(position, self.focus(source))
        placed = deepcopy(position)
        placed.x, placed.y, placed.z = self.solve(point, self.focus(device), r, t)
        placed.r, placed.t = r, t
        return placed

    def project(
        self,
        position: FibsemStagePosition,
        base: FibsemStagePosition,
        view_tilt: float,
        device: str = BEAMS,
    ) -> Tuple[float, float]:
        """Where the site at ``position`` appears in a view taken with the stage at
        ``base``: image (x, y) from the view's centre, y up, in metres.

        The site is the one ``position`` holds at ``device``'s focus, carried through
        its own r and t and then through the base's, so any difference in rotation or
        tilt between the two is handled the same way.
        """
        focus = self.focus(device)
        seen = self.forward(base, self.point_at(position, focus)) - focus
        return float(X_AXIS @ seen), float(image_y_axis(view_tilt) @ seen)

    def move_along_sample(
        self, dx: float, dy: float, view_tilt: float, r: float, t: float
    ) -> Tuple[float, float, float]:
        """The stage (x, y, z) move along the sample surface that shifts the image by
        (dx, dy), y up, at the orientation (r, t)."""
        tilt = rotate_x(t)
        # A site the stage steps to appears where `project` puts it: against the travel.
        seen = -self.translation_sense * tilt
        rows = np.array(
            [
                X_AXIS @ seen,
                image_y_axis(view_tilt) @ seen,
                self._surface_normal_on_carriage(r),
            ]
        )
        move = np.linalg.solve(rows, np.array([dx, dy, 0.0]))
        return float(move[0]), float(move[1]), float(move[2])


def looks_from_below(microscope, device: str = "FM") -> bool:
    """Whether a device of a connected microscope views the sample from under it.

    On the tree this is the device's own view direction. Off it, it is today's rule:
    only a fluorescence microscope the stage reaches by turning the grid over does."""
    if stage_model_active():
        return StageTree.from_microscope(microscope).looks_from_below(device)
    return bool(microscope._fm_is_a_pose())


def sample_move_tree(geometry) -> StageTree:
    """The tree a caller steps along the surface with: the one for ``geometry``, its
    surface turning the way `rigid_pitch` says."""
    tree = StageTree.from_geometry(geometry)
    if rigid_pitch():
        return tree
    return replace(tree, surface_sense=-tree.rotation_sense)


def _xyz(position: FibsemStagePosition) -> np.ndarray:
    return np.array([position.x or 0.0, position.y or 0.0, position.z or 0.0])
