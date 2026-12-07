"""The stage tree: its chain inverts, its operations agree with each other, and
it gives today's answers wherever today's code has one."""

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from fibsem.devices.stage import flip_stage_poses, rotating_stage_poses
from fibsem.geometry import kinematics
from fibsem.geometry.frames import StageModel, in_plane_slide, rotate_x
from fibsem.geometry.kinematics import BEAMS, DeviceFrame, StageTree
from fibsem.geometry.movement import (
    image_to_stage_delta,
    vertical_move_delta,
    view_corrected_stage_movement,
)
from fibsem.geometry.orientations import (
    milling_angle_at,
    milling_angle_from_tilt,
    repose,
    rotate_about_centre,
    tilt_for_milling_angle,
)
from fibsem.geometry.projection import BeamStageProjection, FMStageProjection
from fibsem.geometry.stage_places import StagePlane
from fibsem.structures.settings import BeamType, FibsemStagePosition
from fibsem.structures.system import FibsemHardwareGeometry

R = math.radians
UM, MM = 1e-6, 1e-3
CENTRE = (-422.66 * UM, 383.17 * UM)
SEM, FIB, FM = (R(-70), R(35)), (R(110), R(17)), (R(107), R(20.3))
TRAVEL = (48.7852 * MM, -0.087 * MM, 0.0)
ROOT = Path(__file__).parent.parent
GOLDEN = ROOT / "tests" / "fixtures" / "stage-model-golden.json"


def _tree(**changes) -> StageTree:
    fm = DeviceFrame("FM", travel=TRAVEL, tilt=FM[1], view_tilt=R(55.26))
    settings = dict(
        shuttle_pre_tilt=R(35),
        rotation_reference=SEM[0],
        rotation_centre=CENTRE,
        devices={BEAMS: DeviceFrame(BEAMS), "FM": fm},
    )
    settings.update(changes)
    return StageTree(**settings)


def _at(orientation, x=2.038 * MM, y=-3.013 * MM, z=4 * MM) -> FibsemStagePosition:
    return FibsemStagePosition(x=x, y=y, z=z, r=orientation[0], t=orientation[1])


def _xyz(position) -> tuple:
    return position.x, position.y, position.z


@pytest.mark.parametrize("height", [0.0, 1 * MM])
def test_the_chain_inverts(height):
    tree = _tree(tilt_axis_height=height)
    rng = np.random.default_rng(0)
    for _ in range(20):
        point, chamber = rng.normal(0, 5 * MM, 3), rng.normal(0, 5 * MM, 3)
        r, t = rng.uniform(-np.pi, np.pi, 2)
        x, y, z = tree.solve(point, chamber, r, t)
        position = FibsemStagePosition(x=x, y=y, z=z, r=r, t=t)
        assert tree.forward(position, point) == pytest.approx(chamber, abs=1e-12)
        assert tree.point_at(position, chamber) == pytest.approx(point, abs=1e-12)


@pytest.mark.parametrize("target", [SEM, FM, (R(15), R(-5))])
def test_a_placed_site_is_drawn_at_the_centre_of_the_view(target):
    tree, site = _tree(), _at(FIB)
    placed = tree.move_to_view(site, target)
    assert tree.project(site, placed, R(52)) == pytest.approx((0.0, 0.0), abs=1e-12)


def test_a_half_turn_is_todays_change_of_orientation():
    tree, site = _tree(), _at(FIB)
    today = repose(site, _at(FIB), _at(SEM), CENTRE)
    assert _xyz(tree.move_to_view(site, SEM)) == pytest.approx(_xyz(today), abs=1e-12)


def test_a_few_degrees_is_todays_exact_rotation():
    tree, site = _tree(), _at(FIB)
    today = repose(site, _at(FIB), _at(FM), CENTRE, exact_rotation=True)
    assert _xyz(tree.move_to_view(site, FM)) == pytest.approx(_xyz(today), abs=1e-12)


def test_a_device_is_its_travel_from_the_beams_and_back():
    tree, site = _tree(), _at(FIB)
    at_fm = tree.move_to_view(site, FM, "FM")
    turned = rotate_about_centre(site, CENTRE, R(3))
    travel = [a - b for a, b in zip(_xyz(at_fm), _xyz(turned))]
    assert travel == pytest.approx(TRAVEL, abs=1e-12)
    back = tree.move_to_view(at_fm, FIB, BEAMS, "FM")
    assert _xyz(back) == pytest.approx(_xyz(site), abs=1e-12)


def test_a_stage_without_rotation_keeps_its_place_when_turned_over():
    tree = StageTree(has_rotation=False)
    site = FibsemStagePosition(x=1 * MM, y=2 * MM, z=3 * MM, r=0.0, t=R(-128))
    assert _xyz(tree.move_to_view(site, (0.0, R(-180)))) == pytest.approx(_xyz(site))
    assert [link.name for link in tree.links()][-2:] == ["carriage_z", "shuttle"]


@pytest.mark.parametrize("orientation", [SEM, FIB, FM])
@pytest.mark.parametrize("view", [0.0, R(52), R(55.26)])
def test_a_step_stays_on_the_surface_and_lands_where_asked(orientation, view):
    tree, base = _tree(), _at(orientation)
    dx, dy, dz = tree.move_along_sample(120 * UM, -80 * UM, view, *orientation)
    # A stage move, as the direction the site it reaches lies in the chamber.
    carried = -tree.translation_sense * rotate_x(orientation[1]) @ [dx, dy, dz]
    assert carried @ tree.surface_normal(*orientation) == pytest.approx(0, abs=1e-15)
    moved = _at(orientation, base.x + dx, base.y + dy, base.z + dz)
    assert tree.project(moved, base, view) == pytest.approx((120 * UM, -80 * UM))


@pytest.mark.parametrize("orientation", [SEM, FIB])
def test_a_step_is_todays_at_the_reference_and_its_half_turn(orientation):
    tree, today = _tree(), StageModel(R(35), SEM[0])
    args = (120 * UM, 120 * UM, R(55.26), *orientation)
    assert tree.move_along_sample(*args) == pytest.approx(
        in_plane_slide(today, *args), abs=1e-12
    )


def test_the_pitch_away_from_the_half_turn_is_the_open_question():
    """Three degrees from the half turn the tree pitches the surface (turns it about
    y) the other way from today's step: twice the pitch, in the surface normal."""
    tree, today = _tree(), StageModel(R(35), SEM[0])
    args = (120 * UM, 0.0, R(55.26), *FM)
    gap = np.subtract(tree.move_along_sample(*args), in_plane_slide(today, *args))
    pitch = 120 * UM * math.sin(R(3)) * math.sin(R(35))
    assert np.linalg.norm(gap) == pytest.approx(2 * pitch, rel=0.02)


def _board():
    path = ROOT / "scripts" / "stage_model_board.py"
    spec = importlib.util.spec_from_file_location("stage_model_board", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("label", ["sim-arctis", "offset-fm-own-orientation"])
def test_todays_outputs_are_the_golden_values(label):
    board = _board()
    shipped, change = next(row[1:] for row in board.configurations() if row[0] == label)
    cells = board.collect(board.session(shipped, change))
    golden = json.loads(GOLDEN.read_text())[label]
    for key, cell in cells.items():
        assert np.allclose(cell["today"], golden[key], atol=1e-9), key


def test_the_board_names_every_difference():
    board = _board()
    shipped, change = next(
        row[1:] for row in board.configurations() if row[0] == board.OWN_ORIENTATION
    )
    cells = board.collect(board.session(shipped, change))
    kinds = {key: board.status(cell)[0] for key, cell in cells.items()}
    assert kinds == {
        "orientation": "match",
        "device": "match",
        "step": "open",
        "image": "fixed",
        "map": "match",
        "milling": "fixed",
        "table": "match",
    }


@pytest.fixture
def on_the_tree():
    """Callers take their geometry from the tree for the length of one test."""
    with kinematics.stage_model(True):
        yield


def _beam_view():
    geometry = FibsemHardwareGeometry(
        shuttle_pre_tilt=35, rotation_reference=-70, rotation_centre=CENTRE
    )
    return BeamStageProjection(geometry, BeamType.ELECTRON, scan_rotation=0.0)


def test_callers_keep_todays_geometry_unless_asked(monkeypatch):
    monkeypatch.delenv("FIBSEM_STAGE_MODEL", raising=False)
    assert not kinematics.stage_model_active()
    monkeypatch.setenv("FIBSEM_STAGE_MODEL", "1")
    assert kinematics.stage_model_active()
    kinematics.use_stage_model(False)
    assert not kinematics.stage_model_active()
    kinematics.use_stage_model(None)


def test_one_part_can_be_turned_on_alone(monkeypatch):
    monkeypatch.setenv("FIBSEM_STAGE_MODEL", "moves,milling_angle")
    kinematics.use_stage_model(None)
    assert kinematics.stage_model_active("moves")
    assert kinematics.stage_model_active("milling_angle")
    assert not kinematics.stage_model_active("drawing")
    assert not kinematics.stage_model_active()


@pytest.mark.parametrize("orientation", [SEM, FIB])
def test_a_beam_image_draws_the_same_at_no_turn_and_a_half_turn(orientation):
    view, base = _beam_view(), _at(SEM, 2 * MM, -3 * MM, 0.0)
    position = _at(orientation, -1.9 * MM, 2.8 * MM, 0.0)
    with kinematics.stage_model(False):
        today = view.to_plane(position, base)
    with kinematics.stage_model(True):
        assert view.to_plane(position, base) == pytest.approx(today, abs=1e-9)


def test_a_beam_image_draws_a_site_three_degrees_from_the_half_turn(on_the_tree):
    """A site held at the FM's own orientation is drawn where the same site held at
    the FIB's is, not mirrored through the rotation centre."""
    view, base = _beam_view(), _at(SEM, 2 * MM, -3 * MM, 0.0)
    at_fib = _at(FIB, -1.9 * MM, 2.8 * MM, 0.0)
    at_fm = _tree().move_to_view(at_fib, FM)
    assert view.to_plane(at_fm, base) == pytest.approx(
        view.to_plane(at_fib, base), abs=1e-9
    )
    recast = view._compucentric_corrected(at_fm, base, CENTRE)
    assert (recast.r, recast.t) == (base.r, at_fm.t)
    assert view.to_plane(recast, base) == pytest.approx(
        view.to_plane(at_fm, base), abs=1e-9
    )


def test_an_fm_image_draws_the_same_within_one_orientation():
    geometry = FibsemHardwareGeometry(
        shuttle_pre_tilt=35,
        rotation_reference=-70,
        rotation_centre=CENTRE,
        camera_tilt=55.26,
    )
    base = _at(FM, 50 * MM, -3 * MM, 0.0)
    position = _at(FM, 50.1 * MM, -2.9 * MM, 10 * UM)
    for device in (None, _tree().devices["FM"]):
        view = FMStageProjection(geometry, 0.1 * UM, (2048, 2048), device)
        with kinematics.stage_model(False):
            today = view.to_plane(position, base)
        with kinematics.stage_model(True):
            assert view.to_plane(position, base) == pytest.approx(today, abs=1e-12)


def test_the_stage_map_draws_a_turned_position_without_its_own_turn(on_the_tree):
    """On the tree the map hands the position over as recorded; turning it first, as
    today's map does, lands on the same point."""
    plane = StagePlane(_beam_view(), _at(SEM, 0.0, 0.0, 4 * MM))
    at_fm = _at(FM, 50 * MM, -3 * MM, 4 * MM)
    assert plane.point(at_fm) == pytest.approx(
        plane.projection.to_plane(plane.in_pose(at_fm), plane.origin), abs=1e-9
    )


@pytest.mark.parametrize("orientation", [SEM, FIB, FM])
@pytest.mark.parametrize("view", [0.0, R(52), R(55.26)])
def test_a_click_moves_the_stage_as_today_at_every_orientation(orientation, view):
    """With the surface turning the way today's step turns it, which is the default,
    a click on the tree is today's move even three degrees from the half turn."""
    geometry = _beam_view().geometry
    args = (120 * UM, 80 * UM, view, geometry, *orientation)
    with kinematics.stage_model(False):
        today = image_to_stage_delta(*args)
        today_y = view_corrected_stage_movement(80 * UM, view, geometry, *orientation)
    with kinematics.stage_model(True):
        moved = image_to_stage_delta(*args)
        moved_y = view_corrected_stage_movement(80 * UM, view, geometry, *orientation)
    assert (moved.x, moved.y, moved.z) == pytest.approx(
        (today.x, today.y, today.z), abs=1e-12
    )
    assert moved_y == pytest.approx(today_y, abs=1e-12)


def test_a_click_with_the_rigid_pitch_differs_only_off_the_half_turn(
    on_the_tree, monkeypatch
):
    geometry = _beam_view().geometry
    monkeypatch.setenv("FIBSEM_STAGE_MODEL_PITCH", "rigid")
    rigid_fib = image_to_stage_delta(120 * UM, 0.0, R(52), geometry, *FIB)
    rigid_fm = image_to_stage_delta(120 * UM, 0.0, R(55.26), geometry, *FM)
    monkeypatch.delenv("FIBSEM_STAGE_MODEL_PITCH")
    fib = image_to_stage_delta(120 * UM, 0.0, R(52), geometry, *FIB)
    fm = image_to_stage_delta(120 * UM, 0.0, R(55.26), geometry, *FM)
    assert rigid_fib.z == pytest.approx(fib.z, abs=1e-12)
    assert abs(rigid_fm.z - fm.z) > 1 * UM


@pytest.mark.parametrize("exact", [False, True])
@pytest.mark.parametrize("pair", [(SEM, FIB), (FIB, SEM), (FIB, FM), (FM, SEM)])
def test_a_change_of_orientation_is_todays_where_today_turns_exactly(pair, exact):
    """A half turn is today's with or without the exact flag; three degrees is today's
    only with it, and on the tree it is turned whether or not a caller asks."""
    current, target = (_at(o) for o in pair)
    position = _at(pair[0], 1.1 * MM, -2.2 * MM, 3 * MM)
    with kinematics.stage_model(False):
        today = repose(position, current, target, CENTRE, exact_rotation=True)
    with kinematics.stage_model(True):
        moved = repose(position, current, target, CENTRE, exact_rotation=exact)
    assert [getattr(moved, k) for k in "xyzrt"] == pytest.approx(
        [getattr(today, k) for k in "xyzrt"], abs=1e-12
    )


def test_a_change_of_orientation_without_a_rotation_axis_leaves_x_and_y(on_the_tree):
    position, target = _at(SEM), _at(FIB)
    moved = repose(position, _at(SEM), target, CENTRE, has_rotation=False)
    assert (moved.x, moved.y, moved.z) == (position.x, position.y, position.z)
    assert (moved.r, moved.t) == (target.r, target.t)


def test_the_offset_fm_is_on_the_right_from_behind_the_ion_column():
    """The tree's frame is the chamber's mirror image along x; in the real chamber the
    objective is to the right (+x) of someone standing behind the ion column (-y)."""
    tree = _tree()
    focus = tree.focus("FM")
    assert focus[0] < 0
    assert tree.in_chamber(focus)[0] > 0
    assert tree.in_chamber(tree.in_chamber(focus)) == pytest.approx(focus)
    ion_column = rotate_x(R(52)) @ np.array([0.0, 0.0, 1.0])
    assert tree.in_chamber(ion_column)[1] < 0


def test_a_saved_overview_draws_a_site_at_any_rotation(on_the_tree):
    """A saved beam image draws a site held three degrees from the half turn where it
    draws the same site held at the half turn."""
    from fibsem import utils
    from fibsem.imaging.tiling.reprojection import (
        reproject_stage_positions_onto_image2,
    )
    from fibsem.structures.settings import ImageSettings

    microscope, _ = utils.setup_session(manufacturer="Demo")
    image = microscope.imaging.acquire(
        image_settings=ImageSettings(
            hfw=2e-3, resolution=[64, 64], beam_type=BeamType.ELECTRON, save=False
        )
    )
    base = image.metadata.microscope_state.stage_position
    tree = StageTree.from_geometry(image.metadata.hardware_geometry)
    half = tree.move_to_view(base, (base.r + math.pi, base.t))
    near = tree.move_to_view(base, (base.r + math.pi - R(3), base.t))
    drawn = reproject_stage_positions_onto_image2(image, [base, half, near])
    for point in drawn[1:]:
        assert (point.x, point.y) == pytest.approx((drawn[0].x, drawn[0].y), abs=1e-6)


def test_every_shipped_configuration_keeps_todays_answer_on_the_objective():
    """Whether the objective is drawn under the grid comes from the device's own view
    direction on the tree, and is today's answer on every shipped configuration."""
    board = _board()
    for label, shipped, change in board.configurations():
        microscope = board.session(shipped, change)
        today = bool(microscope._fm_is_a_pose())
        with kinematics.stage_model(True):
            assert kinematics.looks_from_below(microscope) == today, label
        with kinematics.stage_model(False):
            assert kinematics.looks_from_below(microscope) == today, label


def test_a_device_frame_says_how_it_is_reached_and_where_it_looks_from():
    tree = _tree()
    assert tree.needs_travel("FM") and not tree.needs_travel(BEAMS)
    assert not tree.looks_from_below("FM")
    under = DeviceFrame("FM", view_tilt=R(180))
    flipped = _tree(devices={BEAMS: DeviceFrame(BEAMS), "FM": under})
    assert flipped.looks_from_below("FM") and not flipped.needs_travel("FM")


GEOMETRIES = [(35, 0, 52), (45, 0, 52), (0, 0, 52), (35, 180, 55), (27, -70, 52)]


@pytest.mark.parametrize("pre_tilt, reference, column", GEOMETRIES)
def test_the_milling_angle_is_todays_at_every_rotation(pre_tilt, reference, column):
    model = StageModel(R(pre_tilt), R(reference))
    for r in range(-180, 181, 15):
        for t in range(-88, 89, 8):
            with kinematics.stage_model(False):
                today = milling_angle_at(R(r), R(t), model, column, False)
            with kinematics.stage_model(True):
                tree = milling_angle_at(R(r), R(t), model, column, False)
            assert tree == pytest.approx(today, abs=1e-9)


@pytest.mark.parametrize("turned_over", [False, True])
def test_the_milling_angle_at_the_reference_is_the_tilt_plane_formula(turned_over):
    for t in range(-60, 90, 5):
        tilt = R(t) - (math.pi if turned_over else 0.0)
        with kinematics.stage_model(False):
            today = milling_angle_from_tilt(tilt, 35, 52, turned_over)
        with kinematics.stage_model(True):
            tree = milling_angle_from_tilt(tilt, 35, 52, turned_over)
        assert tree == pytest.approx(today, abs=1e-9)


@pytest.mark.parametrize("r", [-70, -67, -40, 20, 107, 110])
@pytest.mark.parametrize("angle", [8.0, 15.0, 30.0, 50.0])
def test_the_tilt_for_a_milling_angle_gives_that_angle(r, angle):
    tree = kinematics.sample_tree(R(35), R(-70))
    tilt = tree.tilt_for_milling_angle(angle, R(r), R(52))
    assert tree.milling_angle(R(r), tilt, R(52)) == pytest.approx(angle, abs=1e-6)


def test_the_tilt_for_a_milling_angle_is_todays_search_to_its_step(on_the_tree):
    model = StageModel(R(35), R(-70))
    tree = kinematics.sample_tree(R(35), R(-70))

    def angle_at(t):
        return tree.milling_angle(R(-40), t, R(52))

    solved = tilt_for_milling_angle(15.0, R(-40), R(35), model, 52, angle_at)
    with kinematics.stage_model(False):
        searched = tilt_for_milling_angle(15.0, R(-40), R(35), model, 52, angle_at)
    assert solved == pytest.approx(searched, abs=R(0.05))
    assert angle_at(solved) == pytest.approx(15.0, abs=1e-6)


@pytest.mark.parametrize("pre_tilt, reference, column", GEOMETRIES)
def test_the_named_orientations_are_todays_tables(pre_tilt, reference, column):
    tables = (
        (rotating_stage_poses, {}),
        (rotating_stage_poses, {"rotates": False}),
        (flip_stage_poses, {}),
    )
    for table, options in tables:
        with kinematics.stage_model(False):
            today = table(reference, pre_tilt, column, **options)
        with kinematics.stage_model(True):
            tree = table(reference, pre_tilt, column, **options)
        assert tree.keys() == today.keys()
        for name, at in today.items():
            assert (tree[name].r, tree[name].t) == pytest.approx(
                (at.r, at.t), abs=1e-12
            )


def test_the_surface_faces_each_beam_in_its_orientation():
    tree = StageTree(shuttle_pre_tilt=R(35), rotation_reference=R(-70))
    table = kinematics.stage_orientations(-70, 35, 52)
    assert tree.milling_angle(table["SEM"].r, table["SEM"].t, 0.0) == pytest.approx(90)
    assert tree.milling_angle(table["FIB"].r, table["FIB"].t, R(52)) == pytest.approx(
        90
    )


def test_a_milling_angle_out_of_reach_gets_the_nearest_tilt():
    # A quarter turn from the reference the pre-tilt slopes across the beam, so the
    # surface never faces it square on: 90 degrees is out of reach there.
    tree = kinematics.sample_tree(R(35), R(-70))
    tilt = tree.tilt_for_milling_angle(90.0, R(20), R(52))
    reached = tree.milling_angle(R(20), tilt, R(52))
    nearby = [tree.milling_angle(R(20), tilt + R(d), R(52)) for d in (-2, 2)]
    assert all(abs(angle - 90.0) >= abs(reached - 90.0) for angle in nearby)


@pytest.mark.parametrize("column", [52, 55])
@pytest.mark.parametrize("tilt", [-10, 0, 17, 35, -170])
@pytest.mark.parametrize("scan_rotation", [0.0, math.pi])
def test_the_coincidence_move_is_a_move_along_the_electron_view(
    column, tilt, scan_rotation
):
    turned_over = tilt < -90
    args = (3 * UM, 10 * UM, scan_rotation, R(column), R(tilt), turned_over, 0.8)
    with kinematics.stage_model(False):
        today = vertical_move_delta(*args)
    with kinematics.stage_model(True):
        tree = vertical_move_delta(*args)
    assert _xyz(tree) == pytest.approx(_xyz(today), abs=1e-15)


def test_a_move_along_a_view_leaves_that_view_as_it_was():
    tree = _tree()
    base = _at(SEM)
    move = tree.move_along_view(R(52), SEM[1], distance=50 * UM)
    moved = FibsemStagePosition(
        x=base.x + move[0], y=base.y + move[1], z=base.z + move[2], r=base.r, t=base.t
    )
    assert tree.project(moved, base, R(52)) == pytest.approx((0.0, 0.0), abs=1e-12)
    assert tree.project(moved, base, 0.0)[1] != pytest.approx(0.0, abs=1 * UM)


def test_a_move_along_a_view_is_refused_for_a_second_view_on_the_same_line():
    with pytest.raises(ValueError, match="same line"):
        _tree().move_along_view(0.0, 0.0, seen_tilt=math.pi, dy=1 * UM)


def test_the_tree_says_which_device_the_stage_is_at():
    tree = _tree()
    at_beams = _at(FIB)
    at_fm = tree.move_to_view(at_beams, FM, "FM")
    assert tree.device_at(at_beams) == BEAMS
    assert tree.device_at(at_fm) == "FM"


def test_a_device_under_the_sample_is_told_by_the_tilt_the_stage_holds():
    under = DeviceFrame("FM", tilt=R(-180), view_tilt=R(180))
    beside = DeviceFrame("FM", tilt=R(17), view_tilt=R(52))
    flipped = FibsemStagePosition(x=0.0, y=0.0, z=0.0, r=0.0, t=R(-180))
    upright = FibsemStagePosition(x=0.0, y=0.0, z=0.0, r=0.0, t=R(17))
    tree = StageTree(devices={BEAMS: DeviceFrame(BEAMS), "FM": under})
    assert tree.device_at(flipped) == "FM"
    assert tree.device_at(upright) == BEAMS
    same_place = StageTree(devices={BEAMS: DeviceFrame(BEAMS), "FM": beside})
    assert same_place.device_at(upright) == BEAMS


class _Movement:
    """Just enough of the stage movement service for the shadow to ask."""

    def __init__(self, broken=False):
        self.broken = broken

    def _device(self, name):
        if self.broken:
            raise ValueError("no such device")
        return name

    def _resolved_origin(self, device):
        return FibsemStagePosition(x=0.0, y=0.0, z=0.0)


def test_the_shadow_never_changes_todays_answer(monkeypatch, caplog):
    monkeypatch.setattr(
        StageTree, "from_microscope", classmethod(lambda cls, microscope: _tree())
    )
    monkeypatch.setattr(_Movement, "parent", None, raising=False)
    kinematics._SHADOWED.clear()
    at_fm = _tree().move_to_view(_at(FIB), FM, "FM")
    with kinematics.stage_model(False):
        assert kinematics.shadow_device(_Movement(), at_fm, BEAMS) == BEAMS
    assert not caplog.records
    with kinematics.stage_model(True), caplog.at_level("WARNING"):
        assert kinematics.shadow_device(_Movement(), at_fm, "FM") == "FM"
        assert not caplog.records
        assert kinematics.shadow_device(_Movement(), at_fm, BEAMS) == BEAMS
        assert kinematics.shadow_device(_Movement(), at_fm, BEAMS) == BEAMS
    assert len(caplog.records) == 1
    assert "Today's answer is used" in caplog.text


def test_a_shadow_that_cannot_answer_says_nothing(on_the_tree, caplog):
    with caplog.at_level("WARNING"):
        assert kinematics.shadow_device(_Movement(broken=True), _at(FIB), "FM") == "FM"
    assert not caplog.records
