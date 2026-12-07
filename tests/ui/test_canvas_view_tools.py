"""The image canvas's view tools: the pixel readout and its mark on the contrast
histogram, the zoom chip and 1:1 pixels, the keyboard shortcuts, dragging a
contrast limit on the histogram, the ruler's profile and the loupe, and the Measure
button that holds the ruler, the loupe and the image stats.

Run directly (no display needed):
    QT_QPA_PLATFORM=offscreen python -m pytest tests/ui/test_canvas_view_tools.py
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import sys

import numpy as np
import pytest
from scipy import ndimage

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


def test_the_zoom_chip_reads_the_zoom_and_goes_to_one_to_one():
    canvas = _canvas()
    assert not canvas.btn_zoom.isHidden()
    assert canvas.btn_zoom.text().endswith("%")
    canvas.btn_zoom.click()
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
    _key(canvas, Qt.Key.Key_Z)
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


def test_the_ruler_gives_its_angle_as_seen():
    from fibsem.ui.widgets.canvas.overlays.ruler_overlay import line_angle

    assert line_angle((0, 0), (10, 0)) == 0.0
    assert line_angle((0, 0), (10, 10)) == pytest.approx(45.0)  # up and right
    assert line_angle((10, 10), (0, 0)) == pytest.approx(45.0)  # no direction
    assert line_angle((0, 0), (10, -10)) == pytest.approx(-45.0)
    assert line_angle((0, 0), (0, 10)) == pytest.approx(90.0)

    canvas = _canvas()
    canvas.btn_toggle_ruler.click()
    ruler = canvas._ruler_overlay
    ruler._p2 = [ruler._p1[0] + 10, ruler._p1[1] - 10]  # up the image, so up the screen
    ruler._update_artists()
    assert ruler._label.get_text().endswith("45.0°")


def test_the_profile_measures_its_sharpest_edge():
    from fibsem.ui.widgets.canvas.overlays.ruler_profile import edge_width

    step = np.r_[np.zeros(20), np.linspace(0, 100, 11), np.full(20, 100.0)]
    a, b = edge_width(step)
    assert 20 < a < b < 30  # 10 to 90% of a ramp across samples 20 to 30
    a2, b2 = edge_width(step[::-1])
    assert b2 - a2 == pytest.approx(b - a)
    a3, b3 = edge_width(np.r_[np.zeros(10), np.full(10, 1000.0)])
    assert b3 - a3 == pytest.approx(0.8)  # a sharp step is not widened
    assert edge_width(np.full(30, 7.0)) is None
    assert edge_width(np.array([1.0, 2.0])) is None


def test_the_edge_is_given_in_metres_when_the_pixel_size_is_known():
    canvas = FibsemImageCanvas()
    canvas.resize(600, 500)
    canvas.show()
    frame = np.zeros((64, 64), dtype=np.uint16)
    frame[:, 32:] = 1000
    canvas.set_array(frame, pixel_size=10e-9)
    _app.processEvents()
    canvas.btn_toggle_ruler.click()
    profile = canvas._ruler_overlay._profile
    assert profile.edge is not None
    assert profile.edge_text().startswith("Edge ") and "nm" in profile.edge_text()


def test_region_stats_read_the_box_and_say_its_snr():
    from fibsem.ui.widgets.canvas.overlays.image_stats import region_stats

    frame = np.zeros((10, 10))
    frame[:, 5:] = 10.0
    whole = region_stats(frame)
    assert whole.mean == 5.0 and whole.std == 5.0 and whole.snr == 1.0
    left = region_stats(frame, (0, 0, 5, 10))
    assert left.mean == 0.0 and left.snr is None  # flat: no SNR
    assert region_stats(frame, (20, 20, 30, 30)) is None
    rgb = np.stack([frame, frame, frame], axis=-1)
    assert region_stats(rgb).mean == 5.0


def test_image_stats_show_the_image_and_the_box_and_follow_frames():
    from fibsem.ui.widgets.canvas.overlays.image_stats import region_stats

    canvas = _canvas()
    _key(canvas, Qt.Key.Key_S)
    assert canvas.btn_stats.isChecked() and canvas._stats.isVisible()
    (name, image), (box_name, box) = canvas._stats.rows
    full = 65535.0  # a 16-bit frame, as the contrast histogram reads it
    assert image == region_stats(canvas._frame, None, full, focus=True)
    r = canvas._stats_box.get_rect()
    assert box_name == f"Box {r['width']}×{r['height']}"
    box_at = (r["x0"], r["y0"], r["x1"], r["y1"])
    assert box == region_stats(canvas._frame, box_at, full, focus=True)

    canvas._stats_box.set_rect(0, 0, 8, 8)
    canvas._stats_box.rect_changed.emit(canvas._stats_box.get_rect())
    assert canvas._stats.rows[1][0] == "Box 8×8"

    canvas.update_display(np.full((64, 64), 3, dtype=np.uint16))
    assert canvas._stats.rows[0][1].mean == 3.0

    _key(canvas, Qt.Key.Key_Escape)
    assert not canvas.btn_stats.isChecked() and not canvas._stats.isVisible()
    assert canvas._stats_box is None and canvas._active_overlay is None


def test_region_stats_read_clipping_range_noise_and_focus():
    from fibsem.ui.widgets.canvas.overlays.image_stats import region_stats

    rng = np.random.default_rng(0)
    frame = np.clip(rng.normal(100, 4, (200, 200)), 0, 255).astype(np.uint8)
    frame[:10] = 0  # 5% clipped black
    frame[-20:] = 255  # 10% clipped white
    stats = region_stats(frame, None, 255.0)
    assert stats.black == 0.05 and stats.white == 0.1
    assert stats.range_used == 1.0  # 0 to 255 is the whole 8-bit range
    middle = region_stats(frame, (0, 50, 200, 150), 255.0)
    assert middle.black == 0.0 and middle.white == 0.0
    assert 3.0 < middle.noise < 5.0  # the noise added, not the structure
    assert middle.range_used < 0.2
    assert middle.focus is None  # only when asked: it is the costliest

    # texture a few pixels across, as a focused sample shows; then defocused
    sharp = np.kron(rng.random((16, 16)), np.ones((4, 4))) * 100.0
    blurred = ndimage.gaussian_filter(sharp, 2.0)
    focused = region_stats(sharp, focus=True).focus
    assert focused > 2 * region_stats(blurred, focus=True).focus
    # a float frame says nothing of a detector's range
    assert region_stats(sharp, None, None).black is None


def test_the_box_trends_follow_new_frames_and_restart_when_it_moves():
    canvas = _canvas()
    canvas.btn_stats.click()
    stats = canvas._stats
    assert stats.trend("Mean") == ()  # turning on is not a new frame
    for level in (10, 20, 30):
        canvas.update_display(np.full((64, 64), level, dtype=np.uint16))
    assert stats.trend("Mean") == (10.0, 20.0, 30.0)
    assert len(stats.trend("Focus")) == 3
    canvas._stats_box.set_rect(0, 0, 8, 8)
    canvas._stats_box.rect_changed.emit(canvas._stats_box.get_rect())
    assert stats.trend("Mean") == ()  # the old frames read somewhere else
    canvas.btn_stats.click()
    canvas.btn_stats.click()
    assert stats.trend("Focus") == ()


def test_on_fm_the_stats_saturate_at_the_cameras_value():
    from fibsem.ui.widgets.canvas.fm_canvas import FMCanvasWidget

    widget = FMCanvasWidget()
    widget.resize(600, 500)
    widget.show()
    widget.set_channel("GFP", np.full((32, 32), 4095, dtype=np.uint16), "green")
    widget.set_full_scale(4095.0)
    _app.processEvents()
    canvas = widget.canvas
    canvas.btn_stats.click()
    assert canvas._stats.rows[0][1].white == 1.0  # a 12-bit camera, saturated


def test_the_ruler_and_the_stats_box_share_input():
    canvas = _canvas()
    canvas.btn_toggle_ruler.click()
    canvas.btn_stats.click()
    ruler, box = canvas._ruler_overlay, canvas._stats_box
    assert canvas._overlay_input_allowed(ruler) and canvas._overlay_input_allowed(box)
    canvas.btn_toggle_ruler.click()
    assert canvas._active_overlay is box
    canvas.btn_stats.click()
    assert canvas._active_overlay is None


def test_the_view_map_shows_while_zoomed_in_and_moves_the_view():
    canvas = _canvas()
    view_map = canvas._view_map
    assert view_map.isHidden()  # fitted: the whole image is in view
    canvas._ax.set_xlim(-0.5, 15.5)  # the left quarter, all the way down
    canvas._schedule_redraw()
    assert not view_map.isHidden()
    x0, y0, x1, y1 = view_map.view
    assert (x0, x1) == pytest.approx((0.0, 0.25))

    canvas._centre_view_on(0.5, 0.5)
    lo, hi = canvas._ax.get_xlim()
    assert (lo + hi) / 2 == pytest.approx(31.5)  # the image's middle
    assert hi - lo == pytest.approx(16.0)  # at the same zoom
    assert view_map.view[0] == pytest.approx(0.375)

    canvas.reset_view()
    assert view_map.isHidden()
    canvas.clear()
    assert view_map.isHidden()


def test_the_view_map_reads_the_image_as_drawn():
    from fibsem.ui.widgets.canvas.overlays.view_map import thumbnail_step, view_share

    assert thumbnail_step(64, 64) == 1 and thumbnail_step(1024, 4096) == 30
    # an axis that runs upward (ylim high to low) reads the same
    assert view_share((-0.5, 9.5), (9.5, -0.5), 20, 10) == (0.0, 0.0, 0.5, 1.0)
    canvas = _canvas()
    assert canvas._view_map._image is not None
    assert canvas._view_map._image.width() == 64


def test_on_fm_c_opens_the_channels_panel_and_a_switches_its_auto():
    from fibsem.ui.widgets.canvas.fm_canvas import FMCanvasWidget

    fm = FMCanvasWidget()
    fm.resize(600, 500)
    fm.show()
    fm.set_channel("GFP", np.arange(64 * 64, dtype=np.uint16).reshape(64, 64), "green")
    _app.processEvents()
    canvas = fm.canvas
    _key(canvas, Qt.Key.Key_C)
    assert fm._btn_layers.isChecked() and fm._panel.isVisible()
    auto = fm._panel.section.auto
    before = auto.isChecked()
    _key(canvas, Qt.Key.Key_A)
    assert auto.isChecked() is not before
    _key(canvas, Qt.Key.Key_Escape)
    assert not fm._btn_layers.isChecked() and not fm._panel.isVisible()


def test_one_measure_button_holds_the_ruler_loupe_and_stats():
    """The three are rows of one panel, not toolbar buttons of their own."""
    canvas = _canvas()
    rows = canvas._measure.tools()
    assert rows == [canvas.btn_toggle_ruler, canvas.btn_loupe, canvas.btn_stats]
    assert not any(row in canvas._overlay_buttons for row in rows)
    assert canvas.btn_measure in canvas._overlay_buttons

    canvas.btn_measure.click()
    assert canvas._measure.isVisible() and canvas.btn_measure.isChecked()
    canvas.btn_loupe.click()  # picking a tool closes the panel
    assert not canvas._measure.isVisible() and canvas._loupe.isVisible()
    assert canvas.btn_measure.isChecked()  # lit while a tool is on
    _key(canvas, Qt.Key.Key_Z)
    assert not canvas.btn_measure.isChecked()


def test_measure_and_contrast_do_not_stack_and_escape_closes_measure():
    canvas = _canvas()
    canvas.btn_contrast.click()
    canvas.btn_measure.click()
    assert canvas._measure.isVisible() and not canvas._contrast.isVisible()
    canvas.btn_contrast.click()
    assert canvas._contrast.isVisible() and not canvas._measure.isVisible()
    _key(canvas, Qt.Key.Key_Escape)
    canvas.btn_measure.click()
    _key(canvas, Qt.Key.Key_Escape)
    assert not canvas._measure.isVisible()


def test_a_hidden_ruler_leaves_the_rest_and_no_tool_hides_the_button():
    canvas = _canvas()
    canvas.btn_toggle_ruler.hide()
    _key(canvas, Qt.Key.Key_M)
    assert not canvas.btn_toggle_ruler.isChecked()
    assert not canvas.btn_measure.isHidden()
    canvas.btn_loupe.hide()
    canvas.btn_stats.hide()
    assert canvas.btn_measure.isHidden()
    canvas.btn_stats.show()
    assert not canvas.btn_measure.isHidden()


def test_with_the_toolbar_hidden_the_measure_keys_do_nothing():
    canvas = _canvas()
    canvas.set_toolbar_visible(False)
    _key(canvas, Qt.Key.Key_S)
    assert not canvas.btn_stats.isChecked()
    canvas.btn_stats.show()  # a row shown meanwhile must not bring the button back
    assert canvas.btn_measure.isHidden()
    canvas.set_toolbar_visible(True)
    _key(canvas, Qt.Key.Key_S)
    assert canvas.btn_stats.isChecked()


def test_a_host_can_offer_no_measuring_at_all():
    canvas = _canvas()
    canvas.hide_measure_tools()
    assert canvas.btn_measure.isHidden()
    for key in (Qt.Key.Key_M, Qt.Key.Key_Z, Qt.Key.Key_S):
        _key(canvas, key)
    assert not any(row.isChecked() for row in canvas._measure.tools())
