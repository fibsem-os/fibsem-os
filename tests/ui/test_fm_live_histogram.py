"""The FM channels panel shows the selected channel's intensity histogram, and redraws it
on every new frame, so it can be watched while focusing.

Run directly (no display needed):
    QT_QPA_PLATFORM=offscreen python -m pytest tests/ui/test_fm_live_histogram.py
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import sys

import numpy as np
import pytest

pytest.importorskip("qtpy.QtWidgets")

from qtpy.QtWidgets import QApplication

from fibsem.ui.widgets.canvas.fm_canvas import FMCanvasWidget
from fibsem.ui.widgets.canvas.intensity_histogram import histogram

_app = QApplication.instance() or QApplication(sys.argv)


@pytest.fixture(autouse=True)
def _forget_panel_position():
    FMCanvasWidget._panel_offset = None
    yield
    FMCanvasWidget._panel_offset = None


def _frame(lo: int, hi: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(lo, hi, size=(64, 64)).astype(np.uint16)


def _canvas_with_open_panel() -> FMCanvasWidget:
    w = FMCanvasWidget()
    w.resize(600, 500)
    w.show()
    w.set_channel("GFP", _frame(100, 200), "green")
    w._btn_layers.setChecked(True)
    w._toggle_layers_panel()
    _app.processEvents()
    return w


def test_histogram_counts_every_pixel_between_min_and_max():
    data = np.array([[0, 1], [2, 10]], dtype=np.uint16)
    counts, lo, hi = histogram(data, bins=10)
    assert (lo, hi) == (0.0, 10.0)
    assert counts.sum() == 4
    assert counts[0] == 1 and counts[-1] == 1


def test_histogram_of_a_flat_image_has_one_full_bin():
    counts, lo, hi = histogram(np.full((8, 8), 7.0), bins=4)
    assert (lo, hi) == (7.0, 7.0)
    assert counts.sum() == 64


def test_histogram_of_a_large_image_keeps_the_true_min_and_max():
    data = np.zeros((2048, 2048), dtype=np.uint16)
    data[1, 1] = 4000  # a single pixel the striding would skip
    counts, lo, hi = histogram(data)
    assert hi == 4000.0
    assert counts.sum() < data.size  # strided


def test_open_panel_shows_the_selected_channels_histogram():
    w = _canvas_with_open_panel()
    hist = w._panel.histogram
    assert hist.counts is not None
    assert hist.data_range[0] >= 100 and hist.data_range[1] < 200
    assert "Max" in w._panel.hist_stats.text()
    w._close_layers_panel()


def test_a_new_live_frame_redraws_the_histogram():
    w = _canvas_with_open_panel()
    w.set_channel("GFP", _frame(1000, 3000, seed=1), "green")
    lo, hi = w._panel.histogram.data_range
    assert lo >= 1000 and hi >= 2000
    w._close_layers_panel()


def test_manual_contrast_limits_are_marked():
    w = _canvas_with_open_panel()
    layer = w._layers[0]
    layer.autocontrast = False
    layer.manual = True
    layer.clim = (120.0, 180.0)
    w._panel.refresh_histogram()
    assert w._panel.histogram.clim == (120.0, 180.0)
    w._close_layers_panel()


def test_closed_panel_does_no_histogram_work():
    w = FMCanvasWidget()
    w.set_channel("GFP", _frame(100, 200), "green")
    assert w._panel.histogram.counts is None
