"""A drag on a pattern's edge handle resizes it evenly, and with Shift every
pattern of the same type takes the size."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import sys

import numpy as np
import pytest

pytest.importorskip("qtpy.QtWidgets")

from qtpy.QtWidgets import QApplication

from fibsem import utils
from fibsem.milling.base import FibsemMillingStage
from fibsem.milling.patterning.patterns import (
    CirclePattern,
    RectanglePattern,
    TrenchPattern,
)
from fibsem.milling.patterning.shapes import COLOURS
from fibsem.milling.tasks import FibsemMillingTaskConfig
from fibsem.structures.image import FibsemImage, FibsemImageMetadata
from fibsem.structures.settings import BeamType, ImageSettings, MicroscopeState, Point
from fibsem.ui.widgets.canvas.image_canvas import FibsemImageCanvas
from fibsem.ui.widgets.canvas.overlays.milling_overlay import (
    MillingPatternOverlay,
    PatternDrag,
)
from fibsem.ui.widgets.milling_task_viewer_widget import MillingTaskViewerWidget

_app = QApplication.instance() or QApplication(sys.argv)

SIZE = 512
PIXEL = 2e-7  # a ~102 um field
UM = 1e-6


@pytest.fixture()
def fib_image() -> FibsemImage:
    return FibsemImage(
        data=np.zeros((SIZE, SIZE), dtype=np.uint8),
        metadata=FibsemImageMetadata(
            image_settings=ImageSettings(
                resolution=(SIZE, SIZE), beam_type=BeamType.ION
            ),
            pixel_size=Point(PIXEL, PIXEL),
            microscope_state=MicroscopeState(),
        ),
    )


def _stages():
    return [
        FibsemMillingStage(
            name="rough 1",
            pattern=TrenchPattern(width=10 * UM, spacing=2 * UM),
        ),
        FibsemMillingStage(
            name="rough 2",
            pattern=TrenchPattern(width=8 * UM, spacing=1 * UM),
        ),
        FibsemMillingStage(
            name="hole", pattern=CirclePattern(radius=2 * UM, point=Point(0, 30 * UM))
        ),
    ]


@pytest.fixture()
def widget(fib_image):
    microscope, _ = utils.setup_session(manufacturer="Demo")
    w = MillingTaskViewerWidget(
        microscope=microscope,
        milling_task_config=FibsemMillingTaskConfig(stages=_stages()),
        milling_enabled=True,
    )
    w.set_fib_image(fib_image)
    yield w
    w.deleteLater()


def _patterns(widget):
    stages = widget.config_widget.milling_stages_widget.get_enabled_stages()
    return [s.pattern for s in stages]


def _edge_drag(widget, index, part, dx, dy, modifiers=()):
    for phase, x, y in (("press", 0.0, 0.0), ("move", dx, dy), ("release", dx, dy)):
        widget._on_overlay_edited(
            BeamType.ION,
            "milling",
            PatternDrag(index, x, y, phase, tuple(modifiers), part=part),
        )
        _app.processEvents()


def test_an_edge_drag_widens_the_pattern_on_both_sides(widget):
    _edge_drag(widget, 0, "right", 1 * UM, 0.5 * UM)  # only the outward part counts
    first, second, _ = _patterns(widget)
    assert first.width == pytest.approx(12 * UM)
    assert first.point.x == pytest.approx(0.0)
    assert second.width == pytest.approx(8 * UM)


def test_shift_gives_every_pattern_of_the_type_the_size(widget):
    _edge_drag(widget, 0, "spacing_top", 0.5 * UM, 0.0, ())  # sideways: nothing
    _edge_drag(widget, 0, "spacing_top", 0.0, 0.5 * UM, ("Shift",))
    first, second, hole = _patterns(widget)
    assert first.spacing == pytest.approx(3 * UM)
    assert second.spacing == pytest.approx(3 * UM)
    assert second.width == pytest.approx(8 * UM)  # only the size dragged
    assert hole.radius == pytest.approx(2 * UM)


def test_a_size_past_the_image_is_not_taken(widget):
    _edge_drag(widget, 2, "radius", 500 * UM, 0.0)
    assert _patterns(widget)[2].radius == pytest.approx(2 * UM)


def test_the_change_is_announced_once_when_the_drag_ends(widget):
    announced = []
    widget.settings_changed.connect(announced.append)
    _edge_drag(widget, 0, "right", 1 * UM, 0.0)
    _app.processEvents()
    assert len(announced) == 1


def test_the_overlay_grabs_the_selected_patterns_handle(fib_image):
    canvas = FibsemImageCanvas()
    canvas.set_image(fib_image)
    overlay = MillingPatternOverlay()
    canvas.add_overlay(overlay)
    stage = FibsemMillingStage(
        name="r", pattern=RectanglePattern(width=10 * UM, height=4 * UM)
    )
    overlay.set_stages([stage], fib_image, selected_index=0)
    drags = []
    overlay.on_drag = drags.append

    assert overlay.press(5 * UM, 0.0)  # the right edge's handle
    assert drags[-1].part == "right"
    overlay.release()
    assert overlay.press(1 * UM, 0.5 * UM)  # inside: the body
    assert drags[-1].part == "body"
    overlay.release()

    overlay.set_stages([stage], fib_image, selected_index=None)
    assert overlay.press(4.9 * UM, 0.0)  # no selection: no handles, the body
    assert drags[-1].part == "body"
    canvas.deleteLater()


class _Controller:
    """Keeps the milling spec the viewer last pushed to the FIB canvas."""

    spec = None

    def set_overlay(self, beam, spec) -> None:
        self.spec = spec

    def set_alignment_display(self, *args) -> None:
        pass


def test_choosing_a_stage_in_the_list_marks_it_on_the_canvas(widget):
    widget._controller = _Controller()
    stages_widget = widget.config_widget.milling_stages_widget
    for index in (1, 0):
        stages_widget._list.select_stage(stages_widget.get_enabled_stages()[index])
        for _ in range(3):
            _app.processEvents()
        assert widget._controller.spec.selected_index == index


def _body_drag(widget, index, dx, dy):
    _edge_drag(widget, index, "body", dx, dy)


def test_undo_puts_a_resize_back_and_redo_does_it_again(widget):
    _edge_drag(widget, 0, "right", 1 * UM, 0.0)
    assert _patterns(widget)[0].width == pytest.approx(12 * UM)
    assert widget.undo_pattern_change()
    assert _patterns(widget)[0].width == pytest.approx(10 * UM)
    assert widget.redo_pattern_change()
    assert _patterns(widget)[0].width == pytest.approx(12 * UM)
    assert not widget.redo_pattern_change()  # nothing more to redo


def test_undo_steps_back_through_moves_and_a_shift_resize(widget):
    _body_drag(widget, 1, 2 * UM, 1 * UM)
    _edge_drag(widget, 0, "right", 1 * UM, 0.0, ("Shift",))
    assert _patterns(widget)[1].width == pytest.approx(12 * UM)
    widget.undo_pattern_change()
    first, second, _ = _patterns(widget)
    assert (first.width, second.width) == pytest.approx((10 * UM, 8 * UM))
    assert second.point.x == pytest.approx(2 * UM)
    widget.undo_pattern_change()
    assert _patterns(widget)[1].point.x == pytest.approx(0.0)


def test_a_click_that_changes_nothing_leaves_nothing_to_undo(widget):
    _body_drag(widget, 0, 0.0, 0.0)
    assert not widget.undo_pattern_change()


def test_showing_other_stages_clears_the_history(widget):
    _edge_drag(widget, 0, "right", 1 * UM, 0.0)
    widget.set_config(FibsemMillingTaskConfig(stages=_stages()))
    assert not widget.undo_pattern_change()


def test_ctrl_z_and_ctrl_shift_z_on_the_canvas(widget):
    from qtpy.QtCore import QEvent, Qt
    from qtpy.QtGui import QKeyEvent

    def key(k, mods):
        return widget._on_canvas_key(QKeyEvent(QEvent.KeyPress, k, mods))

    _edge_drag(widget, 0, "right", 1 * UM, 0.0)
    assert key(Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    assert _patterns(widget)[0].width == pytest.approx(10 * UM)
    shift = Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier
    assert key(Qt.Key.Key_Z, shift)
    assert _patterns(widget)[0].width == pytest.approx(12 * UM)
    assert key(Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    assert key(Qt.Key.Key_Y, Qt.KeyboardModifier.ControlModifier)
    assert _patterns(widget)[0].width == pytest.approx(12 * UM)
    assert not key(Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)


def test_an_edge_drag_shows_the_size_it_sets_on_the_canvas(widget):
    from qtpy.QtWidgets import QWidget

    canvas = QWidget()
    canvas.resize(800, 600)
    widget._fib_canvas = canvas

    def shown():
        return widget._size_flash.text if widget._size_flash else ""

    _edge_drag(widget, 0, "right", 0.25 * UM, 0.0)
    assert shown() == "Width: 10.50 µm"
    label = widget._size_flash._label
    assert label.x() + label.width() / 2 == pytest.approx(400, abs=1)  # top centre
    assert COLOURS[0] in label.styleSheet()  # framed in the stage's colour
    _edge_drag(widget, 0, "spacing_top", 0.0, 0.5 * UM)
    assert shown() == "Spacing: 3.00 µm"
    label.hide()
    _body_drag(widget, 0, 1 * UM, 0.0)  # a move shows nothing
    assert shown() == ""
    widget._fib_canvas = None
    canvas.deleteLater()
