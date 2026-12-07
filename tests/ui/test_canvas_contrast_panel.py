"""Every image canvas's contrast panel: the image's histogram, limits in its own
values that hold across frames, Auto, gamma, and the black and saturated shares.

Run directly (no display needed):
    QT_QPA_PLATFORM=offscreen python -m pytest tests/ui/test_canvas_contrast_panel.py
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import sys

import numpy as np
import pytest

pytest.importorskip("qtpy.QtWidgets")

from qtpy.QtWidgets import QApplication

from fibsem.ui.widgets.canvas.contrast_panel import ContrastPanel
from fibsem.ui.widgets.canvas.image_canvas import FibsemImageCanvas
from fibsem.ui.widgets.canvas.intensity_histogram import histogram, stats_text

_app = QApplication.instance() or QApplication(sys.argv)


def _frame(lo: int, hi: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(lo, hi, size=(64, 64)).astype(np.uint8)


def _canvas_with_open_panel() -> FibsemImageCanvas:
    canvas = FibsemImageCanvas()
    canvas.resize(600, 500)
    canvas.show()
    canvas.set_array(_frame(50, 150))
    canvas.btn_contrast.setChecked(True)
    canvas.toggle_contrast()
    _app.processEvents()
    return canvas


def _shown(canvas: FibsemImageCanvas):
    return canvas._ax.get_images()[0]


def test_an_untouched_panel_draws_the_image_as_it_comes():
    canvas = _canvas_with_open_panel()
    panel = canvas._contrast
    assert panel.is_default()
    assert _shown(canvas).get_clim() == (50.0, 149.0)
    # the histogram spans the image type's range, its handles at the drawn limits
    assert panel.section.histogram.span == (0.0, 255.0)
    assert panel.section.min_val.text() == "50"
    assert panel.section.max_val.text() == "149"


def test_limits_set_by_hand_hold_across_frames():
    canvas = _canvas_with_open_panel()
    panel = canvas._contrast
    panel.section.range_edited.emit(60.0, 120.0)
    assert _shown(canvas).get_clim() == (60.0, 120.0)

    canvas.update_display(_frame(0, 255, seed=1))  # a live frame, brighter
    assert _shown(canvas).get_clim() == (60.0, 120.0)
    assert panel.section.histogram.clim == (60.0, 120.0)


def test_auto_follows_each_frame_and_hands_its_limits_to_a_hand_edit():
    canvas = _canvas_with_open_panel()
    panel = canvas._contrast
    panel.section.auto.click()
    assert panel.auto and not panel.section.limits.isEnabled()
    first = panel.clim
    assert first is not None and 50 <= first[0] < first[1] <= 149

    canvas.update_display(_frame(150, 250, seed=2))
    second = panel.clim
    assert second is not None and second[0] >= 150
    assert _shown(canvas).get_clim() == pytest.approx(second)

    panel.section.auto.click()  # off: the image stays where Auto had it
    assert not panel.auto and panel.clim == second


def test_gamma_redraws_through_the_curve():
    canvas = _canvas_with_open_panel()
    panel = canvas._contrast
    panel.section.gamma.setValue(200)
    assert panel.gamma == 2.0
    assert _shown(canvas).get_clim() == (0.0, 1.0)
    data = np.asarray(_shown(canvas).get_array())
    assert data.min() >= 0.0 and data.max() <= 1.0


def test_reset_puts_the_raw_image_back():
    canvas = _canvas_with_open_panel()
    panel = canvas._contrast
    panel.section.range_edited.emit(60.0, 120.0)
    panel.section.gamma.setValue(150)
    panel.btn_reset.click()
    assert panel.is_default()
    assert _shown(canvas).get_clim() == (50.0, 149.0)


def test_black_and_saturated_shares_are_reported():
    frame = _frame(50, 150)
    frame[:8, :] = 0  # an eighth at black
    frame[8:16, :] = 255  # an eighth saturated
    hist = histogram(frame, span=(0.0, 255.0), saturation=255.0, black=0.0)
    assert hist.black == pytest.approx(0.125)
    assert hist.saturated == pytest.approx(0.125)
    text = stats_text(hist)
    assert "Black 12%" in text and "Saturated 12%" in text


def test_an_rgb_image_is_left_alone():
    canvas = FibsemImageCanvas()
    rgb = np.zeros((32, 32, 3), dtype=np.uint8)
    canvas.set_array(rgb)
    canvas._contrast._on_range(10.0, 20.0)
    assert canvas._contrast_display()[1] is None


def test_a_stretched_host_draws_gamma_at_its_own_range():
    """The overview's values are already 0 to 1; gamma alone must not re-stretch a
    patch to its own minimum and maximum."""
    panel = ContrastPanel(value_range=(0.0, 1.0))
    panel._on_gamma(2.0)
    patch = np.array([[0.4, 0.6]], dtype=np.float32)
    assert np.allclose(panel.apply(patch), patch**2)
