"""Reprojection: mapping stage positions onto an acquired image, and back.

Pure maths over image metadata -- no microscope. Note the asymmetry with
`tiled.convert_image_coord_to_stage_position`, which goes the other way and *does*
need a live microscope, because it projects through `project_stable_move` rather than
through the baked-in inverse here.
"""

from __future__ import annotations

import logging
from copy import deepcopy
from typing import List, Optional, Tuple

import numpy as np

from fibsem.conversions import is_inside_image_bounds
from fibsem.geometry.kinematics import StageTree, stage_model_active
from fibsem.geometry.movement import (
    _image_y_flip,
    beam_view_tilt,
    inverse_view_corrected_dy,
)
from fibsem.structures.image import FibsemImage
from fibsem.structures.settings import BeamType, FibsemStagePosition, Point
from fibsem.structures.system import LEGACY_ROTATION_CENTRE

logger = logging.getLogger(__name__)


def calculate_reprojected_stage_position(
    image: FibsemImage, pos: FibsemStagePosition
) -> Point:
    """Calculate the reprojected stage position on an image.
    Args:
        image: The image.
        pos: The stage position.
    Returns:
        The reprojected stage position on the image."""

    delta = pos - image.metadata.stage_position

    dx = delta.x
    dy = np.sqrt(delta.y**2 + delta.z**2)
    dy = dy if (delta.y < 0) else -dy

    pt_delta = Point(dx, dy)
    px_delta = pt_delta / image.metadata.pixel_size.x

    beam_type = image.metadata.image_settings.beam_type
    if beam_type is BeamType.ELECTRON:
        scan_rotation = image.metadata.microscope_state.electron_beam.scan_rotation
    if beam_type is BeamType.ION:
        scan_rotation = image.metadata.microscope_state.ion_beam.scan_rotation

    if np.isclose(scan_rotation, np.pi):
        px_delta = -px_delta

    # turned over, on an instrument that mirrors its images of the back of the grid
    # (an image with no geometry recorded keeps the flip it always had)
    geometry = image.metadata.hardware_geometry
    mirrors = geometry is None or geometry.mirrors_back_view
    if mirrors and np.isclose(
        image.metadata.stage_position.t, np.radians(-180), atol=np.radians(5)
    ):
        px_delta.y *= -1.0

    image_centre = Point(x=image.data.shape[1] / 2, y=image.data.shape[0] / 2)
    point = image_centre + px_delta

    # NB: there is a small reprojection error that grows with distance from centre

    return point


def reproject_stage_positions_onto_image(
    image: FibsemImage, positions: List[FibsemStagePosition], bound: bool = False
) -> List[Point]:
    """Reproject stage positions onto an image. Assumes image is flat to beam.
    Args:
        image: The image.
        positions: The positions.
        bound: Whether to only return points inside the image.
    Returns:
        The reprojected stage positions on the image plane."""
    points = []
    for pos in positions:
        # a demo microscope's image has no stage position
        if image.metadata.microscope_state.stage_position.x is None:
            image.metadata.microscope_state.stage_position.x = 0
        if image.metadata.microscope_state.stage_position.y is None:
            image.metadata.microscope_state.stage_position.y = 0
        if image.metadata.microscope_state.stage_position.z is None:
            image.metadata.microscope_state.stage_position.z = 0
        if image.metadata.microscope_state.stage_position.r is None:
            image.metadata.microscope_state.stage_position.r = 0
        if image.metadata.microscope_state.stage_position.t is None:
            image.metadata.microscope_state.stage_position.t = 0

        # automate logic for transforming positions
        # assume only two valid positions are when stage is flat to either beam...
        # r needs to be 180 degrees different
        # currently only one way: Flat to Ion -> Flat to Electron
        dr = abs(np.rad2deg(image.metadata.microscope_state.stage_position.r - pos.r))
        if np.isclose(dr, 180, atol=2):
            pos = _transform_position(pos, _rotation_centre(image))

        pt = calculate_reprojected_stage_position(image, pos)
        pt.name = pos.name

        if bound and not is_inside_image_bounds([pt.y, pt.x], image.data.shape):
            continue

        points.append(pt)

    return points


def calculate_reprojected_stage_position2(
    image: FibsemImage, pos: FibsemStagePosition
) -> Point:
    """Calculate the reprojected stage position on an image.
    Args:
        image: The image.
        pos: The stage position.
    Returns:
        The reprojected stage position on the image."""

    if image.metadata is None or image.metadata.microscope_state is None:
        raise ValueError(
            "Image metadata or microscope state is not set. Cannot reproject stage position."
        )

    if image.metadata.microscope_state.stage_position is None:
        raise ValueError(
            "Image metadata does not contain a valid stage position. Cannot reproject stage position."
        )

    beam_type = image.metadata.image_settings.beam_type
    base_stage_position = image.metadata.microscope_state.stage_position
    pixel_size = image.metadata.pixel_size.x

    scan_rotation = None
    if beam_type is BeamType.ELECTRON:
        if image.metadata.microscope_state.electron_beam is None:
            raise ValueError(
                "Image metadata does not contain a valid electron beam state. Cannot reproject stage position."
            )
        scan_rotation = image.metadata.microscope_state.electron_beam.scan_rotation
    if beam_type is BeamType.ION:
        if image.metadata.microscope_state.ion_beam is None:
            raise ValueError(
                "Image metadata does not contain a valid ion beam state. Cannot reproject stage position."
            )
        scan_rotation = image.metadata.microscope_state.ion_beam.scan_rotation

    if scan_rotation is None:
        raise ValueError(
            "Image metadata does not contain a valid scan rotation. Cannot reproject stage position."
        )

    on_tree = _tree_point(image, pos)
    if on_tree is not None:
        return on_tree

    delta = pos - base_stage_position

    dx = delta.x
    if dx is None:
        raise ValueError(
            "Stage position x coordinate is None. Cannot reproject stage position."
        )

    dy = _inverse_y_corrected_stage_movement(
        image, dy=delta.y, dz=delta.z, beam_type=beam_type
    )  # type: ignore

    pt_delta = Point(dx, -dy)
    px_delta = pt_delta / pixel_size

    if np.isclose(scan_rotation, np.pi):
        px_delta = -px_delta

    image_centre = Point(x=image.data.shape[1] / 2, y=image.data.shape[0] / 2)
    point = image_centre + px_delta

    return point


def reproject_stage_positions_onto_image2(
    image: FibsemImage, positions: List[FibsemStagePosition], bound: bool = False
) -> List[Point]:
    """Reproject stage positions onto an image. Assumes image is flat to beam.
    Args:
        image: The image.
        positions: The positions.
        bound: Whether to only return points inside the image.
    Returns:
        The reprojected stage positions on the image plane."""
    points = []
    for pos in positions:
        # compucentric rotation correction
        if image.metadata is None or image.metadata.microscope_state is None:
            raise ValueError(
                "Image metadata or microscope state is not set. Cannot reproject stage position."
            )
        if image.metadata.microscope_state.stage_position is None:
            raise ValueError(
                "Image metadata does not contain a valid stage position. Cannot reproject stage position."
            )
        if image.metadata.microscope_state.stage_position is None:
            raise ValueError(
                "Image metadata does not contain a valid stage position. Cannot reproject stage position."
            )
        if image.metadata.microscope_state.stage_position.r is None:
            raise ValueError(
                "Image metadata does not contain a valid stage position r coordinate. Cannot reproject stage position."
            )
        if pos.r is None:
            raise ValueError(
                "Stage position r coordinate is None. Cannot reproject stage position."
            )
        # automate logic for transforming positions
        dr = abs(np.rad2deg(image.metadata.microscope_state.stage_position.r - pos.r))
        if np.isclose(dr, 180, atol=2) and _tree_point(image, pos) is None:
            pos = _transform_position(pos, _rotation_centre(image))

        pt = calculate_reprojected_stage_position2(image, pos)
        pt.name = pos.name

        if bound and not is_inside_image_bounds((pt.y, pt.x), image.data.shape):
            continue

        points.append(pt)

    return points


def _tree_point(image: FibsemImage, pos: FibsemStagePosition) -> Optional[Point]:
    """Where the stage tree draws ``pos`` on ``image``, in pixels, or None where the
    tree is off or the image carries no geometry to build it from."""
    if not stage_model_active("drawing"):
        return None
    metadata = image.metadata
    geometry = getattr(metadata, "hardware_geometry", None)
    if metadata is None or geometry is None or metadata.microscope_state is None:
        return None
    state = metadata.microscope_state
    beam_type = metadata.image_settings.beam_type
    beam = state.electron_beam if beam_type is BeamType.ELECTRON else state.ion_beam
    base = state.stage_position
    if beam is None or beam.scan_rotation is None or base is None:
        return None
    view = beam_view_tilt(beam_type, geometry)
    x, y = StageTree.from_geometry(geometry).project(pos, base, view)
    y *= _image_y_flip(geometry, view, base.r or 0.0, base.t or 0.0)
    if np.isclose(beam.scan_rotation, np.pi):
        x, y = -x, -y
    pixel_size = metadata.pixel_size.x
    return Point(
        x=image.data.shape[1] / 2 + x / pixel_size,
        y=image.data.shape[0] / 2 - y / pixel_size,
    )


def _rotation_centre(image: FibsemImage) -> Optional[Tuple[float, float]]:
    """The half-turn centre an image was acquired under.

    The legacy one for an image with no geometry at all (saved before it was
    recorded); None when the driver reported no centre.
    """
    geometry = getattr(image.metadata, "hardware_geometry", None)
    if geometry is None:
        return LEGACY_ROTATION_CENTRE
    return geometry.rotation_centre


_warned_no_rotation_centre = False


def _centre_or_origin(
    rotation_centre: Optional[Tuple[float, float]],
) -> Tuple[float, float]:
    """The centre to turn about: the stage origin when none was recorded, said once."""
    global _warned_no_rotation_centre
    if rotation_centre is not None:
        return rotation_centre
    if not _warned_no_rotation_centre:
        _warned_no_rotation_centre = True
        logger.warning(
            "No stage rotation centre was recorded for this image; positions from "
            "the other side of the stage are drawn turned about the stage origin."
        )
    return (0.0, 0.0)


def _transform_position(
    pos: FibsemStagePosition,
    rotation_centre: Optional[Tuple[float, float]] = None,
) -> FibsemStagePosition:
    """This function takes in a position flat to a beam, and outputs the position if stage was rotated / tilted flat to the other beam).

    A half turn reflects x and y through the rotation centre: p -> 2c - p. It is its
    own inverse, so it serves both directions. z, r and t are carried unchanged.

    Args:
        pos: The position flat to the beam.
        rotation_centre: where the half turn is centred, raw (x, y) in metres; callers
            holding an image pass the centre it was acquired under. None (no centre
            known) turns about the stage origin and warns once.
    Returns:
        The position flat to the other beam."""

    cx, cy = _centre_or_origin(rotation_centre)
    transformed_position = deepcopy(pos)
    transformed_position.x = 2 * cx - pos.x
    transformed_position.y = 2 * cy - pos.y

    # Debug, not info: this runs for every position drawn from the other side of the
    # stage -- three times per aligned image per redraw -- and at info it buried the
    # rest of the log (366 lines in five minutes of aligning an image).
    logger.debug(f"Initial position {pos} was transformed to {transformed_position}")

    return transformed_position


def _inverse_y_corrected_stage_movement(
    image: FibsemImage,
    dy: float,
    dz: float,
    beam_type: BeamType = BeamType.ELECTRON,
) -> float:
    """Recover the in-image y-displacement from a y/z stage movement, off an image.

    The inverse of `StageMovement.y_corrected_movement`, answered from the image's own
    metadata rather than a live instrument -- so a saved overview projects as it was
    taken.

    Deferred to :func:`fibsem.geometry.movement.inverse_view_corrected_dy` rather than
    derived here. This function used to carry its own copy of the trigonometry, as did
    `StageMovement.inverse_view_corrected_movement`, so one decision about the
    geometry lived in three places and only stayed consistent by everyone editing all
    three.

    The compustage FIB orientation needs the rotation to match the reference as well as
    the tilt.

    Args:
        image: the image whose geometry and pose the projection is taken from.
        dy: actual y stage movement
        dz: actual z stage movement
        beam_type: beam the image was acquired with. Defaults to ELECTRON.

    Returns:
        float: expected_y input that would produce the given dy, dz movements
    """
    if image.metadata is None or image.metadata.hardware_geometry is None:
        raise ValueError(
            "Image metadata or hardware geometry is not set. Cannot calculate inverse y corrected stage movement."
        )

    geometry = image.metadata.hardware_geometry
    position = image.metadata.stage_position
    # The live moves' rule, read from the image's geometry instead of the instrument.
    return inverse_view_corrected_dy(
        dy=dy,
        dz=dz,
        view_tilt=beam_view_tilt(beam_type, geometry),
        geometry=geometry,
        stage_rotation=position.r if position.r is not None else 0.0,
        stage_tilt=position.t if position.t is not None else 0.0,
    )
