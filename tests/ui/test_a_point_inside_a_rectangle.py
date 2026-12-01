"""A point drawn inside an editable rectangle (a point of interest inside an
alignment area) is dragged by pressing on it; the rectangle is moved from
anywhere else in it."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import sys

import numpy as np
import pytest

pytest.importorskip("qtpy.QtWidgets")

from matplotlib.backend_bases import MouseEvent
from qtpy.QtWidgets import QApplication

from fibsem.ui.widgets.canvas.image_canvas import FibsemImageCanvas
from fibsem.ui.widgets.canvas.overlays.point_overlay import PointOverlay
from fibsem.ui.widgets.canvas.overlays.rect_overlay import RectOverlay

_app = QApplication.instance() or QApplication(sys.argv)


def _drag(canvas, start, end):
    ax = canvas.figure.axes[0]
    for kind, at in (
        ("button_press_event", start),
        ("motion_notify_event", end),
        ("button_release_event", end),
    ):
        x, y = ax.transData.transform(at)
        MouseEvent(kind, canvas.figure.canvas, x, y, button=1)._process()


def _canvas():
    canvas = FibsemImageCanvas()
    canvas.resize(400, 400)
    canvas.set_array(np.zeros((100, 100), dtype=np.uint8))
    rect = RectOverlay()
    canvas.add_overlay(rect)
    rect.set_rect(20, 20, 60, 60)
    point = PointOverlay()
    canvas.add_overlay(point)
    point.set_points([(50.0, 50.0)])
    canvas.figure.canvas.draw()
    return canvas, rect, point


def test_the_point_is_dragged_not_the_rectangle_round_it():
    canvas, rect, point = _canvas()
    before = rect.get_rect()

    _drag(canvas, (50, 50), (60, 55))

    assert point.get_points()[0] == pytest.approx((60, 55), abs=0.5)
    assert rect.get_rect() == before


def test_the_rectangle_still_moves_from_elsewhere_in_it():
    canvas, rect, point = _canvas()
    before = rect.get_rect()

    _drag(canvas, (30, 30), (35, 30))

    assert rect.get_rect() != before
    assert point.get_points()[0] == pytest.approx((50, 50))
