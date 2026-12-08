"""A configured simulator's SEM overview of an uncoated grid shows its bars
the way a real one does: the film over the squares brighter than the bars,
plainly enough that the grid-square finder fits the lattice."""

import os

import pytest
import yaml

from fibsem import utils
from fibsem.ai.evals.sim.live_sites import microscope_config
from fibsem.analysis.grid import lattice
from fibsem.analysis.images import load_planes
from fibsem.structures.settings import BeamType, ImageSettings


def _overview(tmp_path, **sample):
    config = microscope_config(1, sample)
    path = tmp_path / "microscope.yaml"
    path.write_text(yaml.safe_dump(config))
    os.environ.setdefault("FIBSEM_SIM_NO_DELAY", "1")
    microscope, _ = utils.setup_session(
        manufacturer="Demo", config_path=str(path), setup_logging=False
    )
    try:
        image = microscope.imaging.acquire(
            image_settings=ImageSettings(
                resolution=(1536, 1024),
                hfw=1.4e-3,
                dwell_time=1e-6,
                save=False,
                beam_type=BeamType.ELECTRON,
            )
        )
    finally:
        microscope.disconnect()
    saved = tmp_path / "overview.tif"
    image.save(str(saved))
    return load_planes(str(saved))


@pytest.mark.slow
def test_an_uncoated_overview_has_bright_squares_and_a_lattice(tmp_path):
    fit = lattice.fit_lattice(_overview(tmp_path))
    assert fit["accepted"], fit["reason"]
    assert fit["bars"]["darker"]


@pytest.mark.slow
def test_a_coated_overview_has_bright_bars_and_a_lattice(tmp_path):
    fit = lattice.fit_lattice(
        _overview(tmp_path, sputter_thickness=15e-9, gis_thickness=4.8e-6)
    )
    assert fit["accepted"], fit["reason"]
    assert not fit["bars"]["darker"]
