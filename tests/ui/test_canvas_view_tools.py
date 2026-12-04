"""The image canvas's view tools: the pixel readout and its mark on the contrast
histogram, the zoom chip and 1:1 pixels, the keyboard shortcuts, dragging a
contrast limit on the histogram, the ruler's profile and the loupe.

Run directly (no display needed):
    QT_QPA_PLATFORM=offscreen python -m pytest tests/ui/test_canvas_view_tools.py
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import sys

import numpy as np
import pytest

pytest.importorskip("qtpy.QtWidgets")

from qtpy.QtCore import QEvent, QPoint, QPointF, Qt
from qtpy.QtGui import QKeyEvent, QMouseEvent
from qtpy.QtWidgets import QApplication

from fibsem.ui.widgets.canvas.image_canvas import FibsemImageCanvas

_app = QApplication.instance() or QApplication(sys.argv)


def _canvas() -> FibsemImageCanvas:
    canvas = FibsemImageCanvas()
    canvas.resize(600, 500)
    canvas.show()
    frame = np.arange(64 * 64, dtype=np.uint16).reshape(64, 64)
    canvas.set_array(frame)
    _app.processEvents()
    return canvas


def _key(canvas, key) -> None:
    canvas.keyPressEvent(
        QKeyEvent(QEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier)
    )


def test_the_readout_names_the_pixel_and_its_value_and_marks_it():
    canvas = _canvas()
    canvas.cursor_moved.emit(10.2, 3.9)
    assert canvas._readout_text == "10, 4 · 266"  # row 4, column 10: 4 * 64 + 10
    assert canvas._contrast.section.histogram._marker == 266.0
    canvas.cursor_moved.emit(None, None)
    assert canvas._readout_text is None
    assert canvas._contrast.section.histogram._marker is None


def test_off_the_image_there_is_no_readout():
    canvas = _canvas()
    canvas.cursor_moved.emit(-3.0, 10.0)
    assert canvas._readout_text is None


def test_the_zoom_chip_reads_the_zoom_and_one_goes_to_one_to_one():
    canvas = _canvas()
    assert not canvas.btn_zoom.isHidden()
    assert canvas.btn_zoom.text().endswith("%")
    _key(canvas, Qt.Key.Key_1)
    assert canvas.zoom_percent() == pytest.approx(100.0)
    assert canvas.btn_zoom.text() == "100%"
    canvas.btn_zoom.click()  # at 1:1, the chip fits again
    assert canvas.zoom_percent() != pytest.approx(100.0)


def test_f_fits_c_opens_contrast_a_switches_auto_and_escape_closes():
    canvas = _canvas()
    canvas.zoom_to_pixels()
    _key(canvas, Qt.Key.Key_F)
    fitted = canvas.zoom_percent()
    assert fitted != pytest.approx(100.0)
    _key(canvas, Qt.Key.Key_C)
    assert canvas.btn_contrast.isChecked() and canvas._contrast.isVisible()
    _key(canvas, Qt.Key.Key_A)
    assert canvas._contrast.auto
    _key(canvas, Qt.Key.Key_Escape)
    assert not canvas.btn_contrast.isChecked() and not canvas._contrast.isVisible()
    _key(canvas, Qt.Key.Key_M)
    assert canvas.btn_toggle_ruler.isChecked()
    _key(canvas, Qt.Key.Key_Escape)
    assert not canvas.btn_toggle_ruler.isChecked()


def test_no_chip_on_an_empty_canvas():
    canvas = FibsemImageCanvas()
    canvas.show()
    _app.processEvents()
    assert canvas.btn_zoom.isHidden()


def _mouse(widget, kind, x: float) -> None:
    y = widget.height() / 2
    event = QMouseEvent(
        kind,
        QPointF(x, y),
        widget.mapToGlobal(QPoint(int(x), int(y))),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    {
        QEvent.Type.MouseButtonPress: widget.mousePressEvent,
        QEvent.Type.MouseMove: widget.mouseMoveEvent,
        QEvent.Type.MouseButtonRelease: widget.mouseReleaseEvent,
    }[kind](event)


def test_a_limit_drags_on_the_histogram_and_a_click_elsewhere_zooms():
    canvas = _canvas()
    canvas.btn_contrast.click()
    panel = canvas._contrast
    hist = panel.section.histogram
    lo, hi = hist.clim
    area = hist._area()
    x_hi = hist._x(hi, area)

    _mouse(hist, QEvent.Type.MouseButtonPress, x_hi)
    target = x_hi + area.width() / 4
    _mouse(hist, QEvent.Type.MouseMove, target)
    _mouse(hist, QEvent.Type.MouseButtonRelease, target)
    assert panel.clim is not None
    assert panel.clim[0] == pytest.approx(lo)
    assert panel.clim[1] == pytest.approx(hist._value(int(target)))
    assert not hist.zoomed  # a drag is not a click

    _mouse(hist, QEvent.Type.MouseButtonPress, (hist._x(lo, area) + target) / 2)
    assert hist.zoomed


def test_under_auto_the_limits_do_not_drag():
    canvas = _canvas()
    canvas.btn_contrast.click()
    panel = canvas._contrast
    panel.section.auto.click()
    hist = panel.section.histogram
    assert not hist.limits_draggable
    before = panel.clim
    lo, _ = hist.clim
    _mouse(hist, QEvent.Type.MouseButtonPress, hist._x(lo, hist._area()))
    assert panel.clim == before


def test_the_ruler_plots_the_intensity_along_it_and_follows_new_frames():
    from fibsem.ui.widgets.canvas.overlays.ruler_profile import line_profile

    canvas = _canvas()
    canvas.btn_toggle_ruler.click()
    ruler = canvas._ruler_overlay
    profile = ruler._profile
    assert profile.isVisible()
    expected = line_profile(canvas._frame, ruler._p1, ruler._p2)
    assert np.array_equal(profile.values, expected)

    canvas.update_display(np.zeros((64, 64), dtype=np.uint16))
    assert profile.values is not None and not profile.values.any()

    canvas.btn_toggle_ruler.click()
    assert not profile.isVisible()


def test_a_profile_samples_one_value_per_pixel_of_length():
    from fibsem.ui.widgets.canvas.overlays.ruler_profile import line_profile

    frame = np.arange(100, dtype=np.uint8).reshape(10, 10)
    assert list(line_profile(frame, (0, 2), (9, 2))) == list(range(20, 30))
    assert line_profile(frame, (3, 3), (3.4, 3)) is None
    assert line_profile(np.zeros((4, 4, 3)), (0, 0), (3, 0)) is None


def test_the_ruler_on_fm_plots_the_selected_channel():
    from fibsem.ui.widgets.canvas.fm_canvas import FMCanvasWidget
    from fibsem.ui.widgets.canvas.overlays.ruler_profile import line_profile

    fm = FMCanvasWidget()
    fm.resize(600, 500)
    fm.show()
    channel = np.arange(64 * 64, dtype=np.uint16).reshape(64, 64)
    fm.set_channel("GFP", channel, "green")
    _app.processEvents()
    canvas = fm.canvas
    canvas.btn_toggle_ruler.click()
    ruler = canvas._ruler_overlay
    assert np.array_equal(
        ruler._profile.values, line_profile(channel, ruler._p1, ruler._p2)
    )


def test_the_loupe_shows_the_pixels_round_the_pointer_as_drawn():
    from fibsem.ui.widgets.canvas.overlays.loupe import pixels_across

    canvas = _canvas()
    loupe = canvas._loupe
    _key(canvas, Qt.Key.Key_L)
    assert canvas.btn_loupe.isChecked() and loupe.isVisible()
    assert not loupe.has_patch  # nothing pointed at yet

    canvas.cursor_moved.emit(10.0, 4.0)
    assert loupe.has_patch
    rgba = canvas.loupe_patch(10, 4)
    across = pixels_across(canvas.zoom_percent())
    assert rgba.shape == (across, across, 4)
    im = canvas._ax.get_images()[0]
    middle = rgba[across // 2, across // 2]
    assert tuple(middle) == tuple(im.to_rgba(266, bytes=True))  # row 4, column 10

    corner = canvas.loupe_patch(0, 0)
    assert corner[0, 0, 3] == 0  # off the image: clear
    assert corner[across // 2, across // 2, 3] == 255

    canvas.cursor_moved.emit(None, None)
    assert not loupe.has_patch
    _key(canvas, Qt.Key.Key_Escape)
    assert not canvas.btn_loupe.isChecked() and not loupe.isVisible()


def test_the_loupe_follows_the_contrast():
    canvas = _canvas()
    canvas.btn_loupe.click()
    before = canvas.loupe_patch(32, 32)
    canvas._contrast.section.gamma.setValue(200)  # gamma 2.0
    assert not np.array_equal(before, canvas.loupe_patch(32, 32))


def test_the_loupe_sits_left_of_the_ruler_profile():
    canvas = _canvas()
    canvas.btn_toggle_ruler.click()
    profile = canvas._ruler_overlay._profile
    alone = profile.x()
    canvas.btn_loupe.click()
    loupe = canvas._loupe
    assert loupe.x() == alone
    assert profile.x() == loupe.x() + loupe.width() + 6
    assert loupe.geometry().bottom() == profile.geometry().bottom()
    canvas.btn_loupe.click()
    assert profile.x() == alone
