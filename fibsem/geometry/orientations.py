"""Stage orientations, as pure functions: which pose a position is in, the milling
angle a tilt gives, and a position carried from one pose to another.

An orientation is a named stage pose, an ``r`` and a ``t``: SEM and FIB, FM on a
compustage, and MILLING, which is the SEM rotation at the tilt the milling angle needs.
The table of them comes from the stage device and the configured milling angle; these
functions take it as an argument, so the same answer serves a live position and a saved
one. Reading the table and the stage off an instrument is the caller's job, today
``FibsemMicroscope``.
"""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING, Callable, Mapping, Optional, Tuple

import numpy as np

from fibsem.geometry.angles import (
    angle_difference,
    rotation_angle_is_smaller,
    wrap_angle,
)
from fibsem.geometry.kinematics import StageTree, sample_tree, stage_model_active
from fibsem.structures.settings import FibsemStagePosition
from fibsem.transformations import convert_stage_tilt_to_milling_angle

if TYPE_CHECKING:
    from fibsem.geometry.frames import StageModel

#: How far from a pose a position may sit and still be in it.
ROTATION_TOLERANCE = np.deg2rad(5)
TILT_TOLERANCE = 0.1  # radians
#: MILLING is any tilt above this at the SEM rotation that is not a declared pose.
MILLING_MIN_TILT = np.radians(-45)


def classify_orientation(
    r: float, t: float, orientations: Mapping[str, FibsemStagePosition]
) -> str:
    """The orientation a stage at rotation ``r`` and tilt ``t`` (radians) is in.

    The nearest declared pose, of those within tolerance: 5 degrees in r and 0.1 rad in
    t. Each pose the stage declares (SEM, FIB, and FM on a compustage) is a candidate;
    MILLING is not, because it is a range. Nearest rather than first-listed, so a stage
    whose poses sit close together gets the one it is actually at. Failing those,
    MILLING is any tilt above -45 degrees at the SEM rotation, and anything else is
    "NONE".

    Raises:
        ValueError: if SEM, FIB or MILLING is missing from ``orientations``, or has no
            r or t.
    """
    for name in ("SEM", "FIB", "MILLING"):
        pose = orientations.get(name)
        if pose is None:
            raise ValueError(
                "SEM, FIB or MILLING orientation not defined in the system."
            )
        if pose.r is None or pose.t is None:
            raise ValueError(
                "SEM, FIB or MILLING orientation must have both rotation (r) and tilt "
                "(t) defined."
            )
    nearest, nearest_distance = None, np.inf
    for name, pose in orientations.items():
        if name == "MILLING":
            continue
        rotation_error = angle_difference(r, pose.r)
        if rotation_error >= ROTATION_TOLERANCE:
            continue
        if not np.isclose(t, pose.t, atol=TILT_TOLERANCE):
            continue
        distance = (rotation_error / ROTATION_TOLERANCE) ** 2 + (
            (t - pose.t) / TILT_TOLERANCE
        ) ** 2
        if distance < nearest_distance:
            nearest, nearest_distance = name, distance
    if nearest is not None:
        return nearest

    if (
        rotation_angle_is_smaller(r, orientations["SEM"].r, atol=5)
        and MILLING_MIN_TILT < t
    ):
        return "MILLING"
    return "NONE"


def milling_angle_from_tilt(
    stage_tilt: float, pretilt: float, column_tilt: float, turned_over: bool
) -> float:
    """The milling angle, in degrees, a stage tilt (radians) gives at the SEM rotation.

    ``pretilt`` and ``column_tilt`` are the shuttle pre-tilt and the ion column tilt, in
    degrees. Past vertical the sample faces the other way (``turned_over``, which the
    stage device says), so the half turn is unwound first.
    """
    if stage_model_active("milling_angle"):
        tree = sample_tree(float(np.radians(pretilt)), 0.0)
        return tree.milling_angle(
            0.0, stage_tilt, float(np.radians(column_tilt)), turned_over
        )
    if turned_over:
        stage_tilt += np.radians(180)
    milling_angle = convert_stage_tilt_to_milling_angle(
        stage_tilt=stage_tilt,
        pretilt=np.radians(pretilt),
        column_tilt=np.radians(column_tilt),
    )
    return float(np.degrees(milling_angle))


def milling_angle_at(
    r: float,
    t: float,
    model: "StageModel",
    column_tilt: float,
    turned_over: bool,
) -> float:
    """The milling angle, in degrees, at any stage rotation and tilt (radians).

    The angle between the ion beam and the sample surface: 90 when the beam is normal
    to it. The surface normal comes from the stage model (`StageModel.surface_normal`),
    so the shuttle's pre-tilt turns with ``r`` and either side of the stage is right;
    ``column_tilt`` is the ion column's, in degrees. Turned over (the stage device
    says), the beam sees the back of the sample, so the back face is the one milled.

    The sign follows `milling_angle_from_tilt`: past 90 when the surface tilts beyond
    normal to the beam, about the tilt axis. At the SEM rotation the two agree
    exactly; away from it the normal leaves the tilt plane and only this one holds.

    """
    from fibsem.geometry.frames import view_axis

    if stage_model_active("milling_angle"):
        tree = sample_tree(model.shuttle_pre_tilt, model.rotation_reference)
        return tree.milling_angle(r, t, float(np.radians(column_tilt)), turned_over)
    normal = model.surface_normal(r, t)
    if turned_over:
        normal = -normal
    beam = view_axis(np.radians(column_tilt))
    # arctan2 rather than arccos: arccos loses half its digits next to 0 and 180,
    # which is where the milling poses sit, and the last digits differ by platform.
    cross = np.cross(beam, normal)
    angle = np.degrees(np.arctan2(np.linalg.norm(cross), float(normal @ beam)))
    # Which way about the tilt axis (chamber x) the surface leans from the beam.
    side = cross[0]
    # Rounded to a nanodegree so the same pose reads the same on every platform.
    return round(float(90.0 + angle if side >= 0 else 90.0 - angle), 9) + 0.0


def tilt_for_milling_angle(
    milling_angle: float,
    rotation: float,
    sem_tilt: float,
    model: "StageModel",
    column_tilt: float,
    angle_at: Callable[[float], float],
) -> float:
    """The stage tilt, in radians, that gives ``milling_angle`` (degrees) at
    ``rotation`` (radians), away from the reference rotation.

    The pre-tilt slopes another way there, so the tilt-plane formula does not hold.
    On the tree the tilt is solved for. Off it, it is searched for with
    ``angle_at`` (the milling angle a tilt gives), between -90 and 90 degrees in
    steps of 0.05, nearest ``sem_tilt`` on a tie.
    """
    if stage_model_active("milling_angle"):
        tree = sample_tree(model.shuttle_pre_tilt, model.rotation_reference)
        return tree.tilt_for_milling_angle(
            milling_angle, rotation, float(np.radians(column_tilt))
        )
    tilts = np.radians(np.arange(-90.0, 90.0001, 0.05))
    errors = np.array([abs(angle_at(float(t)) - milling_angle) for t in tilts])
    best = np.flatnonzero(np.isclose(errors, errors.min(), atol=1e-6))
    return float(tilts[best[np.argmin(np.abs(tilts[best] - sem_tilt))]])


def compucentric_rotation(
    position: FibsemStagePosition, rotation_centre: Optional[Tuple[float, float]]
) -> FibsemStagePosition:
    """``position`` turned half way round about the rotation centre. A new position.

    Assumes a 180 degree rotation: x and y are reflected through the centre and r gains
    a half turn. A driver's ``rotation_centre`` c is the same centre its images are
    reprojected with; without one, the centre is the stage origin.
    """
    # The specimen-minus-raw offset is -c, so reflecting about c is -p + 2c.
    cx, cy = (0.0, 0.0) if rotation_centre is None else rotation_centre
    target = deepcopy(position)
    target.r += np.radians(180)
    target.x = 2 * cx - position.x
    target.y = 2 * cy - position.y
    return target


def rotate_about_centre(
    position: FibsemStagePosition,
    rotation_centre: Optional[Tuple[float, float]],
    angle: float,
) -> FibsemStagePosition:
    """``position`` with its x and y turned by ``angle`` (radians, counter-clockwise in
    the stage's x-y) about the rotation centre. z, r and t are left as they are. A new
    position. A half turn gives the x and y of :func:`compucentric_rotation`.
    """
    if position.x is None or position.y is None:
        raise ValueError("Turning a position about the centre needs its x and y.")
    cx, cy = (0.0, 0.0) if rotation_centre is None else rotation_centre
    cos, sin = np.cos(angle), np.sin(angle)
    dx, dy = position.x - cx, position.y - cy
    target = deepcopy(position)
    target.x = float(cx + cos * dx - sin * dy)
    target.y = float(cy + sin * dx + cos * dy)
    return target


def repose(
    position: FibsemStagePosition,
    current: FibsemStagePosition,
    target: FibsemStagePosition,
    rotation_centre: Optional[Tuple[float, float]],
    has_rotation: bool = True,
    exact_rotation: bool = False,
) -> FibsemStagePosition:
    """``position``, held in pose ``target`` rather than ``current``. A new position.

    Re-posing is always a rewrite of r and t to the target's. What decides whether x and
    y move with it is whether the *rotation* changes by a half turn: turning the sample
    round swings it about the compucentric centre, so its coordinates are carried round
    with it (:func:`compucentric_rotation`). A change of tilt alone pivots about an axis
    through the sample and leaves x and y where they were.

    The test is "is the rotation a half turn" (within 5 degrees, wrap-aware), measured
    between the two *poses* rather than from ``position.r``: a real stage sits a few
    degrees off nominal, and the correction is a half turn or nothing, so firing it for
    a few degrees of slop would throw the sample across the grid. A stage with no
    rotation axis (``has_rotation`` False, a compustage) has nothing to be compucentric
    about, so x and y stay.

    ``exact_rotation`` turns x and y about the centre by the poses' own rotation,
    whatever its size (:func:`rotate_about_centre`), in place of the half turn or
    nothing. The caller asks for it where one pose is an offset FM's own, a few degrees
    from FIB's: there those few degrees are the configured poses' difference, not
    slop, and leaving them out puts the sample hundreds of microns off at a few mm from
    the centre. The sign (``current.r - target.r`` counter-clockwise in raw x-y) was
    measured on a Hydra with a METEOR: FIB 110 to FM 107 degrees turned the sample
    +3 degrees about the AutoScript centre, within 10 um at four sites on two grids.
    """
    if stage_model_active("orientation"):
        # The tree keeps the site under the beams through any change of rotation, by
        # the position's own rotation where it records one.
        held = deepcopy(position)
        if held.r is None:
            held.r = current.r
        cx, cy = rotation_centre or (0.0, 0.0)
        tree = StageTree(rotation_centre=(cx, cy), has_rotation=has_rotation)
        return tree.move_to_view(held, (target.r, target.t))
    position = deepcopy(position)
    rotation = angle_difference(current.r, target.r)
    if has_rotation and exact_rotation:
        position = rotate_about_centre(
            position, rotation_centre, wrap_angle(current.r - target.r)
        )
    elif has_rotation and rotation_angle_is_smaller(rotation, np.pi, atol=5):
        position = compucentric_rotation(position, rotation_centre)
    position.r = target.r
    position.t = target.t
    return position
