"""Stage and image geometry, checked over random instruments and poses rather
than a fixed table: wrapping angles, moving by what an image shows and reading
the move back, and fitting a map between two sets of points."""

import math
import os

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

import fibsem.config as fibsem_config
from fibsem import utils
from fibsem.geometry.angles import (
    angle_difference,
    rotation_angle_is_larger,
    rotation_angle_is_smaller,
    wrap_angle,
    wrap_degrees,
)
from fibsem.geometry.movement import (
    inverse_view_corrected_dy,
    view_corrected_stage_movement,
)
from fibsem.geometry.projection import image_point_to_stage, stage_to_pixel
from fibsem.geometry.similarity import SimilarityFit, fit_similarity
from fibsem.structures.image import FibsemImage
from fibsem.structures.settings import BeamType, FibsemStagePosition, ImageSettings
from fibsem.structures.system import FibsemHardwareGeometry

ANGLE = st.floats(-20 * math.pi, 20 * math.pi, allow_nan=False)
DEGREES = st.floats(-3600.0, 3600.0, allow_nan=False)
TURN = 2 * math.pi
EXAMPLES = settings(max_examples=200, deadline=None)


@EXAMPLES
@given(ANGLE)
def test_a_wrapped_angle_is_in_one_turn_and_stays_put(angle):
    wrapped = wrap_angle(angle)

    assert -math.pi < wrapped <= math.pi + 1e-12
    assert wrap_angle(wrapped) == pytest.approx(wrapped, abs=1e-12)
    # The same direction: a whole number of turns away.
    turns = (angle - wrapped) / TURN
    assert turns == pytest.approx(round(turns), abs=1e-9)


@EXAMPLES
@given(DEGREES)
def test_wrapped_degrees_are_the_wrapped_angle(angle):
    assert wrap_degrees(angle) == pytest.approx(
        math.degrees(wrap_angle(math.radians(angle))), abs=1e-6
    )


@EXAMPLES
@given(ANGLE, ANGLE, st.integers(-5, 5))
def test_the_difference_of_two_angles_ignores_order_and_whole_turns(a, b, turns):
    difference = angle_difference(a, b)

    assert 0.0 <= difference <= math.pi + 1e-12
    assert angle_difference(b, a) == pytest.approx(difference, abs=1e-9)
    assert angle_difference(a + turns * TURN, b) == pytest.approx(difference, abs=1e-9)
    assert angle_difference(a, a) == pytest.approx(0.0, abs=1e-9)


@EXAMPLES
@given(ANGLE, ANGLE, st.floats(0.5, 179.0), st.integers(-3, 3))
def test_larger_and_smaller_rotations_are_read_off_the_difference_in_degrees(
    a, b, atol, turns
):
    apart = math.degrees(angle_difference(a, b))
    assume(abs(apart - atol) > 1e-6)  # on the threshold itself, either answer

    larger = rotation_angle_is_larger(a + turns * TURN, b, atol)
    smaller = rotation_angle_is_smaller(a, b + turns * TURN, atol)

    assert bool(larger) is (apart > atol)
    assert bool(smaller) is (apart < atol)
    assert not (larger and smaller)


GEOMETRY = st.builds(
    FibsemHardwareGeometry,
    column_tilt=st.sampled_from([0.0, 0.0, 15.0]),
    fib_column_tilt=st.floats(30.0, 60.0),
    shuttle_pre_tilt=st.sampled_from([0.0, 27.0, 35.0, 45.0]),
    rotation_reference=st.floats(-180.0, 180.0),
    rotation_180=st.floats(-180.0, 360.0),
    fm_is_pose=st.booleans(),
    mirrors_back_view=st.booleans(),
)


@EXAMPLES
@given(
    geometry=GEOMETRY,
    expected_y=st.floats(-1e-4, 1e-4),
    view=st.sampled_from(["sem", "fib"]),
    r=st.floats(-math.pi, math.pi),
    t=st.floats(math.radians(-10), math.radians(60)),
)
def test_a_move_by_what_the_image_shows_reads_back_as_that_shift(
    geometry, expected_y, view, r, t
):
    view_tilt = math.radians(
        geometry.column_tilt if view == "sem" else geometry.fib_column_tilt
    )
    dy, dz = view_corrected_stage_movement(expected_y, view_tilt, geometry, r, t)
    # A view that looks along the surface sees no in-plane move: nothing to invert.
    assume(np.isfinite(dy) and np.isfinite(dz))
    assume(math.hypot(dy, dz) < 1.0)

    seen = inverse_view_corrected_dy(dy, dz, view_tilt, geometry, r, t)

    assert seen == pytest.approx(expected_y, rel=1e-6, abs=1e-12)


POINT = st.floats(-1e-3, 1e-3)


@EXAMPLES
@given(
    points=st.lists(st.tuples(POINT, POINT), min_size=3, max_size=12, unique=True),
    scale=st.floats(0.1, 10.0),
    rotation=st.floats(-179.0, 179.0),
    shift=st.tuples(POINT, POINT),
)
def test_a_similarity_is_found_again_from_the_points_it_moved(
    points, scale, rotation, shift
):
    src = np.array(points)
    spread = np.ptp(src, axis=0)
    # Points nearly on top of one another determine no turn.
    assume(min(spread) > 1e-5)
    truth = SimilarityFit(scale=scale, rotation=rotation, translation=shift)

    fit = fit_similarity(src, truth.apply(src))

    assert fit.scale == pytest.approx(scale, rel=1e-6)
    assert angle_difference(math.radians(fit.rotation), math.radians(rotation)) < 1e-6
    assert fit.rms <= 1e-9 * max(1.0, scale)


@pytest.fixture(scope="module")
def scope():
    path = os.path.join(
        os.path.dirname(fibsem_config.__file__),
        "config",
        "sim-arctis-configuration.yaml",
    )
    microscope, _ = utils.setup_session(manufacturer="Demo", config_path=path)
    yield microscope
    microscope.disconnect()


def _frame(scope, beam_type, hfw, position):
    image = FibsemImage.generate_blank_image(resolution=(1536, 1024), hfw=hfw)
    image.metadata.image_settings = ImageSettings(hfw=hfw, beam_type=beam_type)
    state = scope.get_state(beam_type=beam_type)
    state.stage_position = position
    image.metadata.microscope_state = state
    image.metadata.system_info = scope.system.info
    image.metadata.hardware_geometry = scope.hardware_geometry()
    return image


@settings(max_examples=100, deadline=None)
@given(
    data=st.data(),
    x=st.floats(0.0, 1536.0),
    y=st.floats(0.0, 1024.0),
    hfw=st.floats(10e-6, 900e-6),
    r=st.floats(-math.pi, math.pi),
    t=st.floats(math.radians(-10), math.radians(60)),
)
def test_a_click_on_a_frame_comes_back_to_the_same_pixel(scope, data, x, y, hfw, r, t):
    beam_type = data.draw(st.sampled_from([BeamType.ELECTRON, BeamType.ION]))
    position = FibsemStagePosition(x=1e-4, y=-2e-4, z=0.0, r=r, t=t)
    frame = _frame(scope, beam_type, hfw, position)

    there = image_point_to_stage(frame, x, y)

    assert stage_to_pixel(frame, there) == pytest.approx((x, y), abs=1e-6)
