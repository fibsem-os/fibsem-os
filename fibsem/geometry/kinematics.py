"""The stage as one kinematic tree, and the things every caller asks of it.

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

import logging
import os
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import Dict, Iterator, List, Mapping, Optional, Tuple

import numpy as np

from fibsem.geometry.angles import wrap_angle
from fibsem.geometry.frames import UP, image_y_axis, rotate_x, rotate_z, view_axis
from fibsem.structures.settings import FibsemStagePosition
from fibsem.structures.system import BEAMS_STAGE_DEVICE as BEAMS

logger = logging.getLogger(__name__)

X_AXIS = np.array([1.0, 0.0, 0.0])

_ACTIVE: Optional[bool] = None


def rigid_pitch() -> bool:
    """Whether a step on the tree turns the surface the way sites turn. Off, the
    default, it turns it the way today's step does, so the two agree at every
    rotation; ``FIBSEM_STAGE_MODEL_PITCH=rigid`` turns it on."""
    return os.environ.get("FIBSEM_STAGE_MODEL_PITCH") == "rigid"


def stage_model_active(part: str = "") -> bool:
    """Whether callers take their geometry from the tree, not from today's rules.

    ``FIBSEM_STAGE_MODEL=1`` turns every part on. A comma-separated list of part
    names turns on only those, so one part can be told from another when a result
    differs: ``drawing``, ``moves``, ``orientation``, ``views``, ``milling_angle``,
    ``orientations``, ``along_view``, ``shadow``.
    """
    if _ACTIVE is not None:
        return _ACTIVE
    setting = os.environ.get("FIBSEM_STAGE_MODEL", "")
    return setting == "1" or (bool(part) and part in setting.split(","))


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

    def milling_angle(
        self, r: float, t: float, column_tilt: float, turned_over: bool = False
    ) -> float:
        """The milling angle, in degrees, at the orientation (r, t): the angle between
        a beam at ``column_tilt`` (radians) and the sample surface, 90 where the beam
        is normal to it and past 90 where the surface tilts beyond that about the
        tilt axis. Turned over, the back face is the one milled."""
        normal = self.surface_normal(r, t)
        if turned_over:
            normal = -normal
        beam = view_axis(column_tilt)
        cross = np.cross(beam, normal)
        angle = np.degrees(np.arctan2(np.linalg.norm(cross), float(normal @ beam)))
        # Rounded to a nanodegree so one orientation reads the same on every platform.
        return round(float(90.0 + angle if cross[0] >= 0 else 90.0 - angle), 9) + 0.0

    def tilt_for_milling_angle(
        self, milling_angle: float, r: float, column_tilt: float
    ) -> float:
        """The stage tilt, in radians between -180 and 180 degrees, that gives
        ``milling_angle`` (degrees) at rotation ``r`` under a beam at ``column_tilt``
        (radians). The inverse of `milling_angle` for a sample not turned over.

        Away from the reference rotation and the half turn the surface normal leaves
        the tilt plane, and an angle too close to 0 or 180 cannot be reached; the
        answer is then the tilt that comes nearest.
        """
        normal = self._surface_normal_on_carriage(r)
        beam = view_axis(column_tilt)
        # About the tilt axis, the tilt turns the normal's y-z part; the milling
        # angle fixes the angle from the beam to it.
        reach = float(np.hypot(normal[1], normal[2]))
        cosine = np.clip(np.sin(np.radians(milling_angle)) / reach, -1.0, 1.0)
        from_beam = float(np.arccos(cosine))
        if milling_angle < 90.0:
            from_beam = -from_beam
        tilt = (
            from_beam + np.arctan2(beam[2], beam[1]) - np.arctan2(normal[2], normal[1])
        )
        return float(wrap_angle(tilt))

    def facing_tilt(self, r: float, view_tilt: float) -> float:
        """The stage tilt, in radians, at which the surface faces a view at
        ``view_tilt`` square on, at rotation ``r``."""
        return self.tilt_for_milling_angle(90.0, r, view_tilt)

    def device_at(
        self,
        position: FibsemStagePosition,
        beams_origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        tilt_tolerance: float = 0.1,
    ) -> str:
        """The device whose focus the stage has carried the sample nearest to.

        ``beams_origin`` is the stage (x, y, z) the beams' device entry states. Where
        two devices focus at one point the stage does not travel between them: a
        device under the sample is it while the stage holds that device's own tilt
        (within ``tilt_tolerance``), and otherwise the beams are.
        """
        tilt = position.t or 0.0
        carried = self.translation_sense * (_xyz(position) - np.array(beams_origin))
        distance = {
            name: float(np.linalg.norm(carried - rotate_x(-tilt) @ self.focus(name)))
            for name in self.devices
        }
        nearest = min(distance.values())
        near = [name for name in self.devices if distance[name] - nearest < 1e-6]
        if len(near) == 1:
            return near[0]
        for name in near:
            held = abs(wrap_angle(tilt - self.devices[name].tilt)) < tilt_tolerance
            if name != BEAMS and held and self.looks_from_below(name):
                return name
        return BEAMS if BEAMS in near else near[0]

    # -- the operations ----------------------------------------------------------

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

    def move_along_view(
        self,
        view_tilt: float,
        t: float,
        distance: Optional[float] = None,
        seen_tilt: Optional[float] = None,
        dy: float = 0.0,
    ) -> Tuple[float, float, float]:
        """The stage (x, y, z) move along a view's line of sight, at stage tilt ``t``.

        The view at ``view_tilt`` sees nothing of it: what it has centred stays
        centred. Give ``distance`` to bring the sample that far towards the view, or
        ``seen_tilt`` and ``dy`` for the move that shifts the image of a second view,
        at ``seen_tilt``, by ``dy`` (y up).

        Raises:
            ValueError: when the second view looks along the same line, so no move
                along it changes what the second view sees.
        """
        axis = view_axis(view_tilt)
        if distance is None:
            if seen_tilt is None:
                raise ValueError("Give a distance, or the view that sees the offset.")
            per_metre = float(image_y_axis(seen_tilt) @ axis)
            if abs(per_metre) < 1e-9:
                raise ValueError(
                    "The two views look along the same line: a move along one "
                    "changes nothing the other sees."
                )
            distance = dy / per_metre
        move = -self.translation_sense * rotate_x(-t) @ (distance * axis)
        return float(move[0]), float(move[1]), float(move[2])


def looks_from_below(microscope, device: str = "FM") -> bool:
    """Whether a device of a connected microscope views the sample from under it.

    On the tree this is the device's own view direction. Off it, it is today's rule:
    only a fluorescence microscope the stage reaches by turning the grid over does."""
    if stage_model_active("views"):
        return StageTree.from_microscope(microscope).looks_from_below(device)
    return bool(microscope._fm_is_a_pose())


_SHADOWED: set = set()


def shadow_device(movement, position: FibsemStagePosition, today: Optional[str]):
    """Today's answer to "which device is the stage at", unchanged.

    With the ``shadow`` part on, the tree is asked the same question beside it and
    a different answer is logged, once for each pair of answers. The tree's answer
    is never used: what refuses a move stays on today's rules.
    """
    if not stage_model_active("shadow"):
        return today
    try:
        origin = movement._resolved_origin(movement._device(BEAMS))
        tree = StageTree.from_microscope(movement.parent)
        model = tree.device_at(
            position, (origin.x or 0.0, origin.y or 0.0, origin.z or 0.0)
        )
    except Exception:
        logger.debug("The stage tree could not say which device", exc_info=True)
        return today
    if model != today and (today, model) not in _SHADOWED:
        _SHADOWED.add((today, model))
        logger.warning(
            f"Stage tree shadow: the stage is at {today} by today's rules and at "
            f"{model} by the tree, at {position}. Today's answer is used."
        )
    return today


def sample_tree(shuttle_pre_tilt: float, rotation_reference: float) -> StageTree:
    """The tree for a shuttle alone (radians), its surface turning the way
    `rigid_pitch` says: what a move along the sample and a milling angle are read
    from."""
    tree = StageTree(
        shuttle_pre_tilt=shuttle_pre_tilt, rotation_reference=rotation_reference
    )
    if rigid_pitch():
        return tree
    return replace(tree, surface_sense=-tree.rotation_sense)


def sample_move_tree(geometry) -> StageTree:
    """`sample_tree` for a stamped `FibsemHardwareGeometry` (degrees there)."""
    return sample_tree(
        float(np.deg2rad(geometry.shuttle_pre_tilt)),
        float(np.deg2rad(geometry.rotation_reference)),
    )


def stage_orientations(
    rotation_reference: float,
    shuttle_pre_tilt: float,
    fib_column_tilt: float,
    rotates: bool = True,
    flips: bool = False,
) -> Dict[str, FibsemStagePosition]:
    """The named orientations of a stage, worked out from the tree: degrees in,
    radians out.

    SEM is the reference rotation at the tilt where the surface faces the electron
    column. FIB is half a turn on, at the tilt where it faces the ion column. A stage
    that cannot turn stays at the reference rotation and takes the same tilt. A stage
    that flips images the grid from its back, half a turn of tilt further, and has an
    FM orientation with the grid turned fully over.
    """
    reference = float(np.deg2rad(rotation_reference))
    tree = StageTree(
        shuttle_pre_tilt=float(np.deg2rad(shuttle_pre_tilt)),
        rotation_reference=reference,
    )
    half_turn = float(np.deg2rad((rotation_reference + 180.0) % 360.0))
    fib_tilt = tree.facing_tilt(half_turn, float(np.deg2rad(fib_column_tilt)))
    table = {
        "SEM": FibsemStagePosition(r=reference, t=tree.facing_tilt(reference, 0.0)),
        "FIB": FibsemStagePosition(
            r=half_turn if rotates and not flips else reference,
            t=fib_tilt - np.pi if flips else fib_tilt,
        ),
    }
    if flips:
        table["FM"] = FibsemStagePosition(r=reference, t=-np.pi)
    return table


def _xyz(position: FibsemStagePosition) -> np.ndarray:
    return np.array([position.x or 0.0, position.y or 0.0, position.z or 0.0])
