"""Mouse controls for the beam on its canvas: Shift+drag moves the stigmation,
Ctrl+drag the beam shift (the image follows the pointer), and Ctrl+Shift+scroll
steps the working distance ten notches at once (tested with the Shift+scroll nudge,
in test_viewer_less_widgets)."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import sys

import numpy as np
import pytest

pytest.importorskip("qtpy.QtWidgets")

from matplotlib.backend_bases import MouseEvent
from qtpy.QtWidgets import QApplication

from fibsem import utils
from fibsem.structures.settings import BeamType, Point
from fibsem.ui.widgets.beam_settings_widget import FibsemBeamSettingsWidget
from fibsem.ui.widgets.canvas import canvas_base
from fibsem.ui.widgets.canvas.canvas_base import CanvasDrag
from fibsem.ui.widgets.canvas.image_canvas import FibsemImageCanvas

_app = QApplication.instance() or QApplication(sys.argv)


def _canvas(claim=("Shift", "Control")):
    canvas = FibsemImageCanvas()
    canvas.resize(400, 400)
    canvas.set_array(np.zeros((100, 100), dtype=np.uint8), pixel_size=1e-8)
    canvas.set_drag_modifiers(claim)
    canvas.figure.canvas.draw()
    return canvas


def _gesture(canvas, monkeypatch, mods, start, end):
    """Press at *start*, move to *end*, release there, with *mods* held."""
    monkeypatch.setattr(canvas_base, "_modifiers_from_event", lambda _e: mods)
    ax = canvas.figure.axes[0]
    for kind, at in (
        ("button_press_event", start),
        ("motion_notify_event", end),
        ("button_release_event", end),
    ):
        x, y = ax.transData.transform(at)
        MouseEvent(kind, canvas.figure.canvas, x, y, button=1)._process()


def test_a_claimed_drag_is_reported_and_does_not_pan(monkeypatch):
    canvas = _canvas()
    seen = []
    canvas.canvas_dragged.connect(seen.append)
    view = canvas.figure.axes[0].get_xlim()

    _gesture(canvas, monkeypatch, ("Shift",), (50, 50), (60, 45))

    assert [d.phase for d in seen] == ["start", "move", "end"]
    assert (seen[-1].dx, seen[-1].dy) == pytest.approx((10, -5), abs=0.01)
    assert seen[-1].fx > 0 and seen[-1].fy > 0  # right, and up on screen
    assert seen[-1].modifiers == ("Shift",)
    assert canvas.figure.axes[0].get_xlim() == view


def test_an_unclaimed_drag_still_pans(monkeypatch):
    canvas = _canvas(claim=())
    seen = []
    canvas.canvas_dragged.connect(seen.append)
    view = canvas.figure.axes[0].get_xlim()

    _gesture(canvas, monkeypatch, ("Shift",), (50, 50), (60, 45))

    assert not seen
    assert canvas.figure.axes[0].get_xlim() != view


def test_a_claimed_click_is_still_a_click(monkeypatch):
    canvas = _canvas()
    drags, clicks = [], []
    canvas.canvas_dragged.connect(drags.append)
    canvas.canvas_clicked.connect(lambda x, y, m: clicks.append(m))

    _gesture(canvas, monkeypatch, ("Control",), (50, 50), (50.1, 50))

    assert not drags
    assert clicks == [("Control",)]


def test_a_drag_an_overlay_takes_stays_the_overlays(monkeypatch):
    canvas = _canvas()
    seen = []
    canvas.canvas_dragged.connect(seen.append)

    def overlay_takes(_event):
        canvas._overlay_consuming_event = True

    canvas.mpl_connect("button_press_event", overlay_takes)
    _gesture(canvas, monkeypatch, ("Shift",), (50, 50), (60, 45))

    assert not seen


# --- the beam's side ----------------------------------------------------------

_microscope = None


def _settings_widget():
    global _microscope
    if _microscope is None:
        _microscope, _ = utils.setup_session(manufacturer="Demo")
    widget = FibsemBeamSettingsWidget(_microscope, BeamType.ELECTRON)
    widget.populate_beam_combos()
    return widget


def _drag(widget, canvas, phase, dx=0.0, dy=0.0, fx=0.0, fy=0.0, mods=("Shift",)):
    # sender() is the canvas in the app; called directly, it is the widget's own
    widget.sender = lambda: canvas
    widget._on_canvas_drag(CanvasDrag(phase, dx, dy, fx, fy, mods))


def test_shift_drag_moves_the_stigmation_and_records_it_once(monkeypatch):
    widget = _settings_widget()
    beam = _microscope.beams[BeamType.ELECTRON]
    beam.stigmation.set_value(Point(0, 0))
    recorded = []
    monkeypatch.setattr(widget, "_record", lambda *a, **k: recorded.append(k))
    canvas = _canvas()

    _drag(widget, canvas, "start")
    _drag(widget, canvas, "move", fx=0.5, fy=-0.25)
    _drag(widget, canvas, "end", fx=0.5, fy=-0.25)

    box = widget.stigmation_x_spinbox
    span = 0.1 * (box.maximum() - box.minimum())
    stig = beam.stigmation.get_value()
    assert (stig.x, stig.y) == pytest.approx((0.5 * span, -0.25 * span))
    assert box.value() == pytest.approx(stig.x, abs=1e-4)
    assert [r.get("via") for r in recorded] == ["Shift+drag"]


def test_ctrl_drag_shifts_the_beam_so_the_image_follows(monkeypatch):
    widget = _settings_widget()
    beam = _microscope.beams[BeamType.ELECTRON]
    steps = []
    monkeypatch.setattr(beam, "shift_by", lambda dx, dy: steps.append((dx, dy)))
    canvas = _canvas()  # 10 nm pixels

    _drag(widget, canvas, "start", mods=("Control",))
    _drag(widget, canvas, "move", dx=10, dy=-4, mods=("Control",))
    assert widget._drag_timer.isActive() and not steps  # spaced, not every move
    widget._write_drag()  # the timer's turn
    _drag(widget, canvas, "end", dx=30, dy=-4, mods=("Control",))

    # as an alignment measures a shift: the image moved right and up, so the
    # beam shifts by minus that, in two steps that add up
    flat = [value for step in steps for value in step]
    assert flat == pytest.approx([-100e-9, 40e-9, -200e-9, 0.0])


def test_a_refused_write_ends_the_drag(monkeypatch):
    widget = _settings_widget()
    monkeypatch.setattr(widget, "_set", lambda *a: False)
    canvas = _canvas()

    _drag(widget, canvas, "start")
    _drag(widget, canvas, "move", fx=0.2)
    widget._write_drag()

    assert widget._drag is None
