"""Fading an overview, on both overview widgets, so one under it shows through."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pytest

pytest.importorskip("qtpy.QtWidgets")

from fibsem import utils  # noqa: E402
from fibsem.imaging.overview_session import FLUORESCENCE, OverviewSession  # noqa: E402
from fibsem.structures.image import FibsemImage  # noqa: E402
from fibsem.structures.settings import BeamType, ImageSettings  # noqa: E402


@pytest.fixture(autouse=True)
def _destroy_widgets(destroy_widgets_after_test):
    """Every widget a test builds goes with it."""


def _tile(microscope, hfw=100e-6):
    """An acquired-looking image that records where it was taken."""
    image = FibsemImage.generate_blank_image(resolution=(64, 64), hfw=hfw)
    image.data = (np.random.default_rng(0).random((64, 64)) * 255).astype(np.uint8)
    state = microscope.get_state(beam_type=BeamType.ELECTRON)
    image.metadata.image_settings = ImageSettings(hfw=hfw, beam_type=BeamType.ELECTRON)
    image.metadata.microscope_state = state
    image.metadata.system_info = microscope.system.info
    image.metadata.hardware_geometry = microscope.hardware_geometry()
    return image


def test_an_overview_fades_as_one_thing(qapp):
    """Every tile of a run fades together, and its row says so."""
    from fibsem.ui.widgets.overview_widget import FibsemOverviewWidget

    microscope, _ = utils.setup_session(manufacturer="Demo")
    widget = FibsemOverviewWidget(OverviewSession(microscope))
    widget.set_image(_tile(microscope))
    record = widget.overviews[0]

    assert widget.set_overview_opacity(record.id, 0.3)
    assert record.opacity == 0.3
    assert widget.canvas.placed_keys
    for key in widget.canvas.placed_keys:
        assert widget.canvas._placed[key].artist.get_alpha() == 0.3
    assert widget.overview_list._rows[record.id].opacity_slider.value() == 30
    assert widget.set_overview_opacity("nope", 0.5) is False
    widget.close()


def test_an_fm_overview_keeps_its_fade_through_a_reshaped_frame(qapp):
    """A reshaped frame is placed as a new artist, which must not start opaque."""
    from fibsem.fm.structures import ChannelSettings
    from fibsem.ui.fm.widgets.fm_overview_widget import FMOverviewWidget
    from tests.fixtures.fm_microscope import build_microscope

    microscope = build_microscope()
    widget = FMOverviewWidget(OverviewSession(microscope, FLUORESCENCE))

    def acquire():
        # One date: a frame with the same date replaces its overview, not adds one.
        image = microscope.fm.acquire_image(ChannelSettings(name="Channel-01"))
        image.metadata.acquisition_datetime = datetime(2026, 8, 7, 9, 0)
        return image

    widget.set_image(acquire())
    qapp.processEvents()
    record = widget.overviews()[0]
    placed = widget.canvas.canvas._placed

    assert widget.set_overview_opacity(record.id, 0.4)
    assert placed[record.id].artist.get_alpha() == 0.4

    smaller = acquire()
    smaller.data = smaller.data[..., :64, :64]
    widget.set_image(smaller)
    qapp.processEvents()
    assert len(widget.overviews()) == 1
    assert placed[record.id].artist.get_alpha() == 0.4

    widget.set_overview_opacity(record.id, 1.0)
    assert placed[record.id].artist.get_alpha() is None
    assert widget.set_overview_opacity("overview-404", 0.5) is False
    widget.close()
