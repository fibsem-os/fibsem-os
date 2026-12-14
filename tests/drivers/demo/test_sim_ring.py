"""A circle with a thickness mills a ring in the sim, not a disc: its hole is
left standing. A thickness of the radius or more mills the whole disc, as the
microscopes are sent it."""

import numpy as np
import pytest

from fibsem.geometry.projection import BeamStageProjection
from fibsem.structures.settings import BeamType, FibsemCircleSettings
from tests.fixtures.microscopes import demo_microscope
from tests.fixtures.sim_scenes import mammalian_scene

microscope = demo_microscope("sim-iflm-configuration.yaml", scope="function")


@pytest.fixture
def scene(microscope):
    scene = mammalian_scene(cell_type="none")
    scene.anchor(microscope._connection.scene_stage_position())
    microscope._connection.sample_scene = scene
    return scene


def _mill(microscope, scene, thickness):
    projection = BeamStageProjection.from_microscope(microscope, beam_type=BeamType.ION)
    circle = FibsemCircleSettings(
        radius=5e-6, depth=1e-6, centre_x=0.0, centre_y=0.0, thickness=thickness
    )
    position = microscope._connection.scene_stage_position()
    return scene.mill([circle], BeamType.ION, position, projection)


def _gone(scene, point):
    return float(scene.milled_fraction(np.array([point[0]]), np.array([point[1]]))[0])


def test_a_ring_leaves_its_hole_standing(microscope, scene):
    regions = _mill(microscope, scene, thickness=2e-6)
    centre = np.vstack([r.points for r in regions]).mean(axis=0)
    assert _gone(scene, centre) == 0.0
    # each piece is a side of the ring: its middle is in the band. The cut runs
    # along the tilted beam, so a narrow band doesn't clear the whole column.
    assert _gone(scene, regions[0].points.mean(axis=0)) > 0.5
    assert _gone(scene, centre + (50e-6, 0.0)) == 0.0


def test_a_thickness_of_the_radius_or_more_mills_the_disc(microscope, scene):
    (region,) = _mill(microscope, scene, thickness=5e-6)
    assert _gone(scene, region.points.mean(axis=0)) == 1.0
