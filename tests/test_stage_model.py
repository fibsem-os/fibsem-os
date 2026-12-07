"""The 3D stage model agrees with today's projection and vertical move.

`fibsem.geometry.frames` is plain geometry: the stage tilting about x, the shuttle and
its pre-tilt turning with r on top of the translation axes, and views fixed in the
chamber. These tests hold it to what the readers do, on every stage type the pins
cover, at every declared pose and a sweep of tilts between.

Where they differ is written down here rather than fitted away:
- a compustage mirrors the image wherever the view sees the back of the grid
  (`views_back`). The projection used to name the one place, the FIB pose; the two
  agree at every pose a view images at, and where they differ is pinned below;
- vertical_move on a stage tilted past -90 degrees, which reverses the same way
  everywhere there (`Stage.turned_over`), not only at the FIB pose;
- a rotating stage between its SEM and FIB rotations, where today's projection takes
  the pre-tilt sign from the nearer of the two (or + if neither is within 5 degrees),
  and the model takes the shuttle's actual lean.
"""

import numpy as np
import pytest

from fibsem.geometry.angles import rotation_angle_is_smaller
from fibsem.geometry.frames import (
    StageModel,
    image_y_shift,
    in_plane_move,
    in_plane_slide,
    off_surface,
    vertical_move,
    views_back,
)
from fibsem.geometry.movement import (
    image_to_stage_delta,
    inverse_view_corrected_dy,
    vertical_move_delta,
    view_corrected_stage_movement,
)
from fibsem.structures.system import FibsemHardwareGeometry
from tests.test_stage_poses_pinned import STAGE_TYPES, _microscope

TILTS_DEG = (-180, -160, -128, -100, -90, -60, -23, -10, 0, 10, 20, 38, 52)


@pytest.fixture(scope="module", params=list(STAGE_TYPES), ids=list(STAGE_TYPES))
def stage(request):
    """Every configuration the pins cover, as the stage type they pin."""
    microscope = _microscope(request.param)
    geometry = microscope.hardware_geometry()
    poses = geometry.declared_poses()
    return geometry, poses


def _views(geometry):
    return {"SEM": 0.0, "FIB": float(np.deg2rad(geometry.fib_column_tilt))}


def _poses_to_check(geometry, poses):
    """Every declared pose, and each declared rotation swept through the tilts."""
    rotations = sorted({round(p.r, 9) for p in poses.values()})
    checked = [(name, p.r, p.t) for name, p in poses.items()]
    checked += [
        (f"t={tilt}", r, float(np.deg2rad(tilt)))
        for r in rotations
        for tilt in TILTS_DEG
    ]
    return checked


def _mirror(geometry, model, view_tilt, r, t) -> float:
    if geometry.mirrors_back_view and views_back(model, view_tilt, r, t):
        return -1.0
    return 1.0


def _rules_before_the_model(geometry, r, t):
    """The projection's rules before the model, kept here as the reference.

    Returns (mirror, pre-tilt): a compustage mirrored image y at its FIB pose only, and
    the pre-tilt took its sign from the nearer of the SEM and FIB rotations (+ if
    neither is within 5 degrees, - at a compustage's FIB pose).
    """
    reference = np.deg2rad(geometry.rotation_reference) % (2 * np.pi)
    half_turn = np.deg2rad(geometry.rotation_180) % (2 * np.pi)
    r = r % (2 * np.pi)
    at_fib = bool(
        geometry.fm_is_pose
        and np.isclose(
            t,
            np.deg2rad(geometry.fib_column_tilt - geometry.shuttle_pre_tilt - 180),
            atol=0.1,
        )
        and rotation_angle_is_smaller(r, reference, atol=5)
    )
    sign = 1.0
    if rotation_angle_is_smaller(r, half_turn, atol=5) or at_fib:
        sign = -1.0
    pretilt = sign * np.deg2rad(geometry.shuttle_pre_tilt + geometry.column_tilt)
    return (-1.0 if at_fib else 1.0), pretilt


def _named_fib_pose_mirror(geometry, r, t) -> float:
    """The rule the projection carried before: a compustage mirrors at its FIB pose."""
    return _rules_before_the_model(geometry, r, t)[0]


# Where mirroring back views parts from the named FIB-pose rule, at a declared pose: on
# a compustage, the beams at the FM pose and the FM camera, which looks up from under
# the grid, at the beam poses. No image is taken at any of them.
MIRROR_DIFFERS_AT = {("SEM", "FM"), ("FIB", "FM"), ("FM", "SEM"), ("FM", "FIB")}


def test_the_model_is_built_from_an_images_geometry(stage):
    geometry, _ = stage
    model = StageModel.from_geometry(geometry)
    assert model.shuttle_pre_tilt == pytest.approx(
        np.deg2rad(geometry.shuttle_pre_tilt)
    )
    assert model.rotation_reference == pytest.approx(
        np.deg2rad(geometry.rotation_reference)
    )


def test_a_click_moves_the_stage_as_today(stage):
    """`view_corrected_stage_movement`, both views, every pose: the model's in-plane
    move, mirrored where a compustage sees the back of the grid."""
    geometry, poses = stage
    model = StageModel.from_geometry(geometry)
    for name, r, t in _poses_to_check(geometry, poses):
        for view, view_tilt in _views(geometry).items():
            today = view_corrected_stage_movement(20e-6, view_tilt, geometry, r, t)
            if abs(today[0]) > 1:  # the view sees the surface edge-on here
                continue
            flip = _mirror(geometry, model, view_tilt, r, t)
            model_move = in_plane_move(model, flip * 20e-6, view_tilt, r, t)
            assert model_move == pytest.approx(today, rel=1e-9, abs=1e-15), (
                f"{name} in the {view} view"
            )


def test_a_stage_move_shows_in_the_image_as_today(stage):
    """`inverse_view_corrected_dy`, in-plane and off-plane moves alike, with the same
    back-view mirror."""
    geometry, poses = stage
    model = StageModel.from_geometry(geometry)
    rng = np.random.default_rng(1101)
    for name, r, t in _poses_to_check(geometry, poses):
        for view, view_tilt in _views(geometry).items():
            flip = _mirror(geometry, model, view_tilt, r, t)
            for dy, dz in rng.uniform(-50e-6, 50e-6, size=(4, 2)):
                today = inverse_view_corrected_dy(dy, dz, view_tilt, geometry, r, t)
                shown = flip * image_y_shift(model, dy, dz, view_tilt, t)
                assert shown == pytest.approx(today, rel=1e-9, abs=1e-18), (
                    f"{name} in the {view} view"
                )


def test_the_mirror_is_the_named_one_at_every_declared_pose(stage):
    """Every view at every declared pose, apart from the pairs no image is taken at."""
    geometry, poses = stage
    model = StageModel.from_geometry(geometry)
    views = dict(_views(geometry), FM=np.pi)
    differs = {
        (view, name)
        for name, pose in poses.items()
        for view, view_tilt in views.items()
        if _mirror(geometry, model, view_tilt, pose.r, pose.t)
        != _named_fib_pose_mirror(geometry, pose.r, pose.t)
    }
    assert differs == (MIRROR_DIFFERS_AT if geometry.mirrors_back_view else set())


def test_where_the_mirror_differs_from_the_named_one(stage):
    """Only tilts no view images at: the SEM past vertical, the FIB past edge-on."""
    geometry, poses = stage
    model = StageModel.from_geometry(geometry)
    differs = {
        (view, tilt)
        for view, view_tilt in _views(geometry).items()
        for tilt in TILTS_DEG
        for r in {p.r for p in poses.values()}
        if _mirror(geometry, model, view_tilt, r, np.deg2rad(tilt))
        != _named_fib_pose_mirror(geometry, r, np.deg2rad(tilt))
    }
    expected = set()
    if geometry.fm_is_pose:
        expected = {("SEM", t) for t in (-180, -160, -100)}
        expected |= {("FIB", t) for t in (-180, -160, -100, -90, -60)}
    assert differs == expected


def test_vertical_move_goes_straight_up_as_today(stage):
    """`vertical_move_delta`, reversed today where the sample is turned over."""
    geometry, poses = stage
    model = StageModel.from_geometry(geometry)
    column = np.deg2rad(geometry.fib_column_tilt)
    for name, r, t in _poses_to_check(geometry, poses):
        turned_over = t < np.deg2rad(-90)
        today = vertical_move_delta(
            dx=0.0,
            dy=1e-6,
            scan_rotation=0.0,
            column_tilt=column,
            stage_tilt=t,
            turned_over=turned_over,
        )
        flip = -1.0 if turned_over else 1.0
        assert vertical_move(model, flip * 1e-6, column, t) == pytest.approx(
            (today.y, today.z), rel=1e-9, abs=1e-18
        ), name


class TestPhysicsTheReadersCannotState:
    """What the model gives for free, convention-free."""

    def test_the_sem_is_blind_to_a_chamber_vertical_move(self, stage):
        geometry, _ = stage
        model = StageModel.from_geometry(geometry)
        for tilt in TILTS_DEG:
            t = np.deg2rad(tilt)
            up_y, up_z = model.chamber_vertical(t)
            assert image_y_shift(model, up_y, up_z, 0.0, t) == pytest.approx(
                0.0, abs=1e-15
            )

    def test_the_fib_sees_sin_column_of_a_chamber_vertical_move(self, stage):
        geometry, _ = stage
        model = StageModel.from_geometry(geometry)
        column = np.deg2rad(geometry.fib_column_tilt)
        for tilt in TILTS_DEG:
            t = np.deg2rad(tilt)
            up_y, up_z = model.chamber_vertical(t)
            assert image_y_shift(model, up_y, up_z, column, t) == pytest.approx(
                np.sin(column)
            )

    def test_the_pre_tilt_leans_the_other_way_half_a_turn_round(self, stage):
        geometry, _ = stage
        model = StageModel.from_geometry(geometry)
        ref = model.rotation_reference
        at_ref = model.surface_normal(ref, 0.0)
        half_turn = model.surface_normal(ref + np.pi, 0.0)
        assert half_turn[1] == pytest.approx(-at_ref[1])
        assert half_turn[2] == pytest.approx(at_ref[2])

    def test_between_the_poses_the_pre_tilt_is_the_shuttles_actual_lean(self):
        """Today's projection rounds to the nearer of SEM and FIB (or + beyond 5
        degrees of both); the model follows the shuttle. At a quarter turn the lean
        is all along x, so a y-z slide stays flat."""
        model = StageModel(shuttle_pre_tilt=np.deg2rad(35.0))
        direction_y, direction_z = model.in_plane_direction(np.pi / 2)
        assert direction_y > 0
        assert direction_z == pytest.approx(0.0, abs=1e-15)


def test_a_click_between_the_poses_follows_the_shuttles_lean():
    """A quarter turn from the reference, the pre-tilt leans along x, so a click in
    the SEM slides the stage in y alone. The pre-tilt sign buckets gave a slide
    tilted by the full pre-tilt here, as if at the reference rotation."""
    from fibsem.structures.system import FibsemHardwareGeometry

    geometry = FibsemHardwareGeometry(
        column_tilt=0, fib_column_tilt=52, shuttle_pre_tilt=35.0, rotation_reference=0
    )
    dy, dz = view_corrected_stage_movement(20e-6, 0.0, geometry, np.pi / 2, 0.0)
    assert dy == pytest.approx(20e-6)
    assert dz == pytest.approx(0.0, abs=1e-18)


def test_the_surface_slope_is_todays_corrected_pre_tilt(stage):
    """What coincidence's tilt walk and the sim scene read: the pre-tilt with the
    sign the projection gave it before the model, at every pose."""
    geometry, poses = stage
    model = StageModel.from_geometry(geometry)
    for name, r, t in _poses_to_check(geometry, poses):
        _, pretilt = _rules_before_the_model(geometry, r, t)
        assert model.surface_slope(r) == pytest.approx(pretilt, abs=1e-12), name


def test_turned_round_is_the_half_turn_from_the_reference():
    model = StageModel(rotation_reference=np.deg2rad(180.0))
    assert not model.turned_round(np.deg2rad(180.0))
    assert not model.turned_round(np.deg2rad(-95.0))
    assert not model.turned_round(np.deg2rad(90.0))
    assert model.turned_round(np.deg2rad(85.0))
    assert model.turned_round(0.0)


# A rotation away from the reference and its half turn leans the pre-tilted surface
# along x. An offset FM re-posed to correct its image rotation sits there (r 107
# against a half turn of 110), and a tiled overview's x steps went out of focus.
METEOR = StageModel(shuttle_pre_tilt=np.deg2rad(35), rotation_reference=np.deg2rad(-70))


@pytest.mark.parametrize("r_deg", (107.0, 110.0, 125.0, -70.0, -60.0))
def test_an_x_slide_stays_on_the_surface(r_deg):
    r, t, view_tilt = np.deg2rad(r_deg), np.deg2rad(20.3), np.deg2rad(55.26)
    x, y, z = in_plane_slide(METEOR, 120e-6, 50e-6, view_tilt, r, t)
    move = METEOR.stage_axes(t) @ np.array([x, y, z])

    assert x == pytest.approx(120e-6)
    assert move @ METEOR.surface_normal(r, t) == pytest.approx(0.0, abs=1e-12)
    assert image_y_shift(METEOR, y, z, view_tilt, t) == pytest.approx(50e-6)


def test_an_x_slide_at_the_half_turn_is_x_alone():
    x, y, z = in_plane_slide(
        METEOR, 120e-6, 0.0, np.deg2rad(52), np.deg2rad(110), np.deg2rad(17)
    )

    assert (x, y, z) == pytest.approx((120e-6, 0.0, 0.0), abs=1e-15)


def test_an_fm_x_step_at_a_re_posed_fm_keeps_focus():
    geometry = FibsemHardwareGeometry(shuttle_pre_tilt=35, rotation_reference=-70)
    r, t = np.deg2rad(107), np.deg2rad(20.3)
    delta = image_to_stage_delta(120e-6, 0.0, np.deg2rad(55.26), geometry, r, t)
    move = METEOR.stage_axes(t) @ np.array([delta.x, delta.y, delta.z])

    # Before, z stayed 0 and the surface left the focal plane by 3.6 um.
    assert abs(delta.z) > 1e-6
    assert move @ METEOR.surface_normal(r, t) == pytest.approx(0.0, abs=1e-12)


def test_off_surface_is_zero_along_the_surface_and_not_up_it():
    r = np.deg2rad(107)
    x, y, z = in_plane_slide(METEOR, 300e-6, 1e-3, np.deg2rad(55.26), r, 0.3)

    assert abs(z) > 0.5e-3  # far away in z, and still on the surface
    assert off_surface(METEOR, x, y, z, r) == pytest.approx(0.0, abs=1e-12)
    assert abs(off_surface(METEOR, 0.0, 0.0, -1.3e-3, r)) > 1e-3
