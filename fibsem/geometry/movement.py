"""Movement geometry: what stage movement a displacement seen in an image needs.

Pure functions, with no microscope and no I/O. Each takes a displacement in the image
the user is looking at, the geometry of the view it was seen in, and the stage pose, and
returns a stage movement. Reading those inputs off an instrument, commanding the move and
restoring the working distance afterwards is the caller's job -- today
``FibsemMicroscope.stable_move`` and ``vertical_move``, which every backend shares.

A beam and the fluorescence camera are the same kind of view here. They differ only in
how far their viewing axis is tilted from the electron column (``view_tilt``) and in the
display transform undone before projecting: a beam's scan rotation, the camera's image
transform. The projection itself is :func:`view_corrected_stage_movement`, which the saved-image
reprojection shares, and :func:`inverse_view_corrected_dy` is where a stage movement lands
in the image.

Tescan's stage converts its own axes (y on the tilted plate, z chamber-vertical) to this
frame inside its stage device, so these hold for it too.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Optional, Tuple

import numpy as np

from fibsem.geometry.frames import (
    StageModel,
    image_y_shift,
    in_plane_move,
    in_plane_slide,
    views_back,
)
from fibsem.geometry.kinematics import (
    StageTree,
    sample_move_tree,
    stage_model_active,
)
from fibsem.structures.settings import BeamType, FibsemStagePosition
from fibsem.structures.system import FibsemHardwareGeometry

# ── the view projection, without a microscope ────────────────────────────────
#
# Every view of the sample runs the same projection and differs only in how far its
# viewing axis is tilted from the electron column: 0 for the electron column, the ion
# column's `column_tilt`, the fluorescence camera's `camera_tilt`. These are the
# microscope-free form of `StageMovement.view_corrected_movement`, taking a
# recorded `FibsemHardwareGeometry` and pose, because they answer questions about a
# saved image, which the live instrument's state no longer describes.


def _image_y_flip(
    geometry: FibsemHardwareGeometry,
    view_tilt: float,
    stage_rotation: float,
    stage_tilt: float,
) -> float:
    """-1 where the instrument mirrors the image, so image y runs against the geometry.

    Some instruments flip an image the beam takes of the back of the grid, so it reads
    as if seen from the front. Which side a view sees is the model's
    (`fibsem.geometry.frames.views_back`); that the instrument mirrors it is the
    driver's fact, `mirrors_back_view`. Others present the image as the beam sees it.
    """
    if not geometry.mirrors_back_view:
        return 1.0
    model = StageModel.from_geometry(geometry)
    return -1.0 if views_back(model, view_tilt, stage_rotation, stage_tilt) else 1.0


def view_corrected_stage_movement(
    expected_y: float,
    view_tilt: float,
    geometry: FibsemHardwareGeometry,
    stage_rotation: float,
    stage_tilt: float,
) -> Tuple[float, float]:
    """Split an in-image y-displacement across the stage y- and z-axes.

    The microscope-free form of
    :meth:`StageMovement.view_corrected_movement`.

    Args:
        expected_y: displacement along the image y-axis, in metres.
        view_tilt: tilt of the viewing axis from the electron column, in radians.
            0 for the electron beam, the ion column tilt for the ion beam, the camera
            tilt for fluorescence.
        geometry: the geometry the image was captured under.
        stage_rotation: stage rotation at acquisition, in radians.
        stage_tilt: stage tilt at acquisition, in radians.

    Returns:
        (dy, dz) stage movement, in metres.
    """
    flip = _image_y_flip(geometry, view_tilt, stage_rotation, stage_tilt)
    if stage_model_active("moves"):
        _, y_move, z_move = sample_move_tree(geometry).move_along_sample(
            0.0, flip * expected_y, view_tilt, stage_rotation, stage_tilt
        )
        return y_move, z_move
    return in_plane_move(
        StageModel.from_geometry(geometry),
        flip * expected_y,
        view_tilt,
        stage_rotation,
        stage_tilt,
    )


def inverse_view_corrected_dy(
    dy: float,
    dz: float,
    view_tilt: float,
    geometry: FibsemHardwareGeometry,
    stage_rotation: float,
    stage_tilt: float,
) -> float:
    """Where a y/z stage movement lands in the image, as an in-image y-displacement.

    The microscope-free form of
    :meth:`StageMovement.inverse_view_corrected_movement`, parameterised by
    the geometry rather than reading it off a live instrument. The two are held
    together by a parity test across the full pose matrix, because a projection that
    silently disagrees with the one used to move the stage puts every overlay in the
    wrong place.

    Not just the algebraic undo of :func:`view_corrected_stage_movement`, and the
    difference is the point. The forward map only ever *produces* in-plane
    movements -- a click slides the sample along its own surface -- but this is fed
    arbitrary position deltas: two saved positions can differ in height, and a
    coincidence correction is a chamber-vertical move. So the delta is resolved into
    its in-plane and surface-normal components and each is projected through the view:

        u   = dy*cos(a) - dz*sin(a)       in-plane component
        n   = dy*sin(a) + dz*cos(a)       surface-normal component
        e_y = u*cos(phi) - n*sin(phi)     phi = folded_tilt - a - view_tilt

    On in-plane deltas (n = 0) this agrees exactly with inverting the forward, which
    is what the parity tests pin. Off-plane, a chamber-vertical move projects to zero
    in the SEM view (its u and n image shifts cancel), and to sin(view_tilt) times the
    height in a tilted view (the FIB really does see a height change move). Verified
    against an independently calibrated 3D model in tests/test_projection_height.py.

    Args:
        dy: stage y movement, in metres.
        dz: stage z movement, in metres.
        view_tilt: tilt of the viewing axis from the electron column, in radians.
        geometry: the geometry the image was captured under.
        stage_rotation: stage rotation at acquisition, in radians.
        stage_tilt: stage tilt at acquisition, in radians.

    Returns:
        The in-image y-displacement produced by that stage movement, in metres.
    """
    flip = _image_y_flip(geometry, view_tilt, stage_rotation, stage_tilt)
    model = StageModel.from_geometry(geometry)
    return flip * image_y_shift(model, dy, dz, view_tilt, stage_tilt)


def beam_view_tilt(beam_type: BeamType, geometry: FibsemHardwareGeometry) -> float:
    """How far a beam's viewing axis is tilted from the electron column, in radians.

    The electron column is the reference axis, so 0; the ion column is its column tilt.
    The live moves and the saved-image projections all ask this one rule.
    """
    if beam_type is BeamType.ELECTRON:
        return 0.0
    if beam_type is BeamType.ION:
        return float(np.deg2rad(geometry.fib_column_tilt))
    raise ValueError(f"Unsupported beam type: {beam_type}")


def undo_scan_rotation(
    dx: float, dy: float, scan_rotation: float
) -> Tuple[float, float]:
    """A displacement in the displayed image, in the beam's unrotated scan frame.

    A half-turn of scan rotation inverts both image axes. Other scan rotations are not
    corrected, as they never have been.
    """
    if np.isclose(scan_rotation, np.pi):
        return dx * -1.0, dy * -1.0
    return dx, dy


def image_to_stage_delta(
    dx: float,
    dy: float,
    view_tilt: float,
    geometry: FibsemHardwareGeometry,
    stage_rotation: float,
    stage_tilt: float,
) -> FibsemStagePosition:
    """Relative stage movement that slides the sample by (dx, dy) in a view.

    The image x-axis is the stage x-axis. The y-displacement moves the sample along its
    own tilted surface, so it is split across the stage y- and z-axes. Where the
    surface also leans along x (a rotation away from the reference and its half turn),
    the x-displacement takes a little y and z as well, to stay on the surface.

    Args:
        dx: displacement along the image x-axis, in metres, display transform undone.
        dy: displacement along the image y-axis, in metres, display transform undone.
        view_tilt: tilt of the viewing axis from the electron column, in radians.
        geometry: the instrument geometry.
        stage_rotation: stage rotation, in radians.
        stage_tilt: stage tilt, in radians.

    Returns:
        FibsemStagePosition: relative movement along the stage axes.
    """
    flip = _image_y_flip(geometry, view_tilt, stage_rotation, stage_tilt)
    if stage_model_active("moves"):
        x_move, y_move, z_move = sample_move_tree(geometry).move_along_sample(
            dx, flip * dy, view_tilt, stage_rotation, stage_tilt
        )
        return FibsemStagePosition(x=x_move, y=y_move, z=z_move, r=0, t=0)
    x_move, y_move, z_move = in_plane_slide(
        StageModel.from_geometry(geometry),
        dx,
        flip * dy,
        view_tilt,
        stage_rotation,
        stage_tilt,
    )
    return FibsemStagePosition(x=x_move, y=y_move, z=z_move, r=0, t=0)


def vertical_move_delta(
    dx: float,
    dy: float,
    scan_rotation: float,
    column_tilt: float,
    stage_tilt: float,
    turned_over: bool,
    relaxation: float = 1.0,
) -> FibsemStagePosition:
    """Relative stage movement that cancels an offset seen in the FIB view by height.

    A chamber-vertical displacement of dz appears in the FIB view as
    dz * sin(column_tilt), whatever the stage tilt, so the height change that cancels an
    observed dy is dy / sin(column_tilt). It is invisible to the electron beam, which is
    what keeps a feature already centred in the SEM where it is.

    The chamber-vertical is then decomposed into the tilted stage axes: y = m*sin(t),
    z = m*cos(t). Where the stage has the sample turned over the offset is
    reversed. The stage device says where that is (`Stage.turned_over`), not the stage
    type: past -90 degrees of tilt by default, which only a compustage reaches today,
    at its FIB and FM poses.

    Args:
        dx: offset along the displayed FIB image x-axis, in metres; moved as is.
        dy: offset along the displayed FIB image y-axis, in metres.
        scan_rotation: the ion beam's scan rotation, in radians.
        column_tilt: the ion column tilt, in radians.
        stage_tilt: stage tilt, in radians.
        turned_over: whether the stage has the sample turned over at this tilt.
        relaxation: under-relaxation of the correction; 1.0 is geometrically exact.

    Returns:
        FibsemStagePosition: relative movement in the RAW coordinate system.
    """
    dx, dy = undo_scan_rotation(dx, dy, scan_rotation)

    if turned_over:
        dy *= -1.0

    if stage_model_active("along_view"):
        # Along the electron view, so far that the ion view sees dy.
        _, y_move, z_move = StageTree().move_along_view(
            0.0, stage_tilt, seen_tilt=column_tilt, dy=dy * relaxation
        )
        return FibsemStagePosition(x=dx, y=y_move, z=z_move)
    z_move = dy / np.sin(column_tilt) * relaxation

    return FibsemStagePosition(
        x=dx,
        y=z_move * np.sin(stage_tilt),
        z=z_move * np.cos(stage_tilt),
    )


def fib_offset_after_sem_move(
    stage_dy: float,
    ion_scan_rotation: float,
    milling_angle: Optional[float] = None,
) -> float:
    """The FIB-view offset to correct after a stable move in the SEM view.

    Restoring coincidence from the SEM is a stable move that centres the feature in the
    SEM, then a vertical move that puts the FIB back. This is the offset handed to the
    second: the stage y the first one travelled, scaled by the milling angle when the
    stage is at the SEM or milling orientation, with the sign the vertical move expects.
    Accurate for small moves; less so over long distances and at high tilt.

    Args:
        stage_dy: stage y travelled by the SEM stable move, in metres.
        ion_scan_rotation: the ion beam's scan rotation, in radians.
        milling_angle: the current milling angle in degrees, when the stage is at the
            SEM or milling orientation; None elsewhere, which leaves dy unscaled.

    Returns:
        The offset along the FIB image y-axis, in metres.
    """
    dy = stage_dy
    if milling_angle is not None:
        dy = dy * np.sin(np.radians(milling_angle))

    # the vertical move also undoes the scan rotation, so it is pre-inverted at 0
    if np.isclose(ion_scan_rotation, 0):
        dy *= -1.0
    return dy


def apply_delta(
    base_position: FibsemStagePosition, delta: FibsemStagePosition
) -> FibsemStagePosition:
    """Where a relative x/y/z movement from ``base_position`` lands.

    A copy: ``base_position`` is not modified. Rotation and tilt are carried over.
    """
    new_position = deepcopy(base_position)
    new_position.x += delta.x
    new_position.y += delta.y
    new_position.z += delta.z
    return new_position
