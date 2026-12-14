"""A circle's thickness makes it a ring, measured in from the radius."""

import numpy as np
import pytest

from fibsem.structures.settings import FibsemCircleSettings


def _circle(thickness):
    return FibsemCircleSettings(
        radius=5e-6, depth=1e-6, centre_x=0.0, centre_y=0.0, thickness=thickness
    )


@pytest.mark.parametrize(
    "thickness, inner_radius",
    [(0.0, 0.0), (1e-6, 4e-6), (5e-6, 0.0), (8e-6, 0.0)],
)
def test_the_inner_radius_is_zero_for_a_solid_circle(thickness, inner_radius):
    assert _circle(thickness).inner_radius == pytest.approx(inner_radius)


def test_a_rings_volume_leaves_out_its_hole():
    assert _circle(1e-6).volume == pytest.approx(np.pi * (25 - 16) * 1e-12 * 1e-6)
    assert _circle(8e-6).volume == pytest.approx(_circle(0.0).volume)
