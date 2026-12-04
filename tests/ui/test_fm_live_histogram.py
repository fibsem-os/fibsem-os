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

from qtpy.QtCore import Qt
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QApplication

from fibsem.ui.widgets.canvas.fm_canvas import FMCanvasWidget
from fibsem.ui.widgets.canvas.intensity_histogram import full_scale_of, histogram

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
    hist = histogram(data, bins=10)
    assert hist.span == (0.0, 10.0)
    assert (hist.minimum, hist.maximum) == (0.0, 10.0)
    assert hist.counts.sum() == 4
    assert hist.counts[0] == 1 and hist.counts[-1] == 1


def test_histogram_of_a_flat_image_has_one_full_bin():
    hist = histogram(np.full((8, 8), 7.0), bins=4)
    assert (hist.minimum, hist.maximum) == (7.0, 7.0)
    assert hist.counts.sum() == 64


def test_histogram_of_a_large_image_keeps_the_true_min_and_max():
    data = np.zeros((2048, 2048), dtype=np.uint16)
    data[1, 1] = 4000  # a single pixel the striding would skip
    hist = histogram(data)
    assert hist.maximum == 4000.0
    assert hist.counts.sum() < data.size  # strided


def test_histogram_counts_the_saturated_share():
    data = np.array([[0, 100], [4095, 4095]], dtype=np.uint16)
    hist = histogram(data, span=(0.0, 4095.0), saturation=4095.0)
    assert hist.saturated == 0.5
    assert histogram(data, saturation=None).saturated == 0.0


def test_full_scale_comes_from_the_images_type_without_a_camera():
    assert full_scale_of(np.zeros(2, np.uint16)) == 65535.0
    assert full_scale_of(np.zeros(2, np.uint8)) == 255.0
    assert full_scale_of(np.zeros(2, np.float32)) is None


def test_open_panel_shows_the_camera_full_range():
    w = _canvas_with_open_panel()
    hist = w._panel.histogram
    assert hist.counts is not None
    assert hist.span == (0.0, 65535.0)  # the uint16 type, as no camera said
    w.set_full_scale(4095)
    assert hist.span == (0.0, 4095.0)
    result = hist.result
    assert result is not None and 100 <= result.minimum and result.maximum < 200
    assert "Max" in w._panel.hist_stats.text()
    assert "Saturated" not in w._panel.hist_stats.text()
    w._close_layers_panel()


def test_a_click_zooms_to_the_images_range_and_back():
    w = _canvas_with_open_panel()
    hist = w._panel.histogram
    QTest.mouseClick(hist, Qt.MouseButton.LeftButton)
    lo, hi = hist.span
    assert lo >= 100 and hi < 200
    QTest.mouseClick(hist, Qt.MouseButton.LeftButton)
    assert hist.span == (0.0, 65535.0)
    w._close_layers_panel()


def test_saturated_pixels_are_reported():
    w = _canvas_with_open_panel()
    w.set_full_scale(4095)
    frame = _frame(100, 200)
    frame[:8, :] = 4095  # an eighth of the image at the camera's maximum
    w.set_channel("GFP", frame, "green")
    assert w._panel.histogram.result.saturated == pytest.approx(0.125)
    assert "Saturated 12%" in w._panel.hist_stats.text()
    w._close_layers_panel()


def test_a_new_live_frame_redraws_the_histogram():
    w = _canvas_with_open_panel()
    w.set_channel("GFP", _frame(1000, 3000, seed=1), "green")
    result = w._panel.histogram.result
    assert result.minimum >= 1000 and result.maximum >= 2000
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


def test_the_gamma_curve_follows_the_gamma_slider():
    w = _canvas_with_open_panel()
    w._panel.gamma.setValue(250)
    assert w._panel.histogram.gamma == 2.5
    w._close_layers_panel()


def test_closed_panel_does_no_histogram_work():
    w = FMCanvasWidget()
    w.set_channel("GFP", _frame(100, 200), "green")
    assert w._panel.histogram.counts is None


def test_a_camera_that_says_nothing_of_its_depth_gives_no_max_value():
    from fibsem.drivers.demo import devices as demo
    from fibsem.fm.microscope import FluorescenceMicroscope

    assert FluorescenceMicroscope(demo.bind_demo_fm()).camera.max_value is None
