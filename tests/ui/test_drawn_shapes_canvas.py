"""Drawn shapes on the ion canvas: draw with a tool, select and move one shape,
Shift moves them all, drag a handle to resize, Delete and Esc, Ctrl+Z."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import sys

import numpy as np
import pytest

pytest.importorskip("qtpy.QtWidgets")

from qtpy.QtCore import QEvent, Qt
from qtpy.QtGui import QKeyEvent
from qtpy.QtWidgets import QApplication

from fibsem import utils
from fibsem.geometry.drawn import DrawnCircle, DrawnLine, DrawnRectangle
from fibsem.milling.base import FibsemMillingStage
from fibsem.milling.patterning.patterns import CustomPattern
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
PIXEL = 2e-7
UM = 1e-6
POINT = Point(2 * UM, 1 * UM)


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


def _pattern():
    return CustomPattern(
        drawn=[
            DrawnRectangle(0.0, 0.0, 4 * UM, 2 * UM),
            DrawnCircle(10 * UM, 0.0, 1 * UM),
        ],
        point=POINT,
    )


@pytest.fixture()
def widget(fib_image):
    microscope, _ = utils.setup_session(manufacturer="Demo")
    stage = FibsemMillingStage(name="drawn", pattern=_pattern())
    w = MillingTaskViewerWidget(
        microscope=microscope,
        milling_task_config=FibsemMillingTaskConfig(stages=[stage]),
        milling_enabled=True,
    )
    w.set_fib_image(fib_image)
    for _ in range(3):
        _app.processEvents()
    yield w
    w.deleteLater()


def _drawn(widget):
    return widget.config_widget.milling_stages_widget.get_enabled_stages()[0].pattern


def _panel(widget):
    return widget._drawn_panel()


def _drag(widget, part, x, y, dx, dy, item=None, modifiers=()):
    for phase, ddx, ddy in (("press", 0.0, 0.0), ("move", dx, dy), ("release", dx, dy)):
        widget._on_overlay_edited(
            BeamType.ION,
            "milling",
            PatternDrag(0, ddx, ddy, phase, tuple(modifiers), part, x, y, item),
        )
        _app.processEvents()


def _key(widget, key, mods=Qt.KeyboardModifier.NoModifier):
    return widget._on_canvas_key(QKeyEvent(QEvent.KeyPress, key, mods))


def test_the_panel_lists_the_shapes(widget):
    panel = _panel(widget)
    assert not panel.isHidden()
    assert panel.row_texts() == [
        ("Rectangle", "4.00 × 2.00 µm"),
        ("Circle", "r 1.00 µm"),
    ]


def test_the_panel_hides_for_other_patterns(widget):
    from fibsem.milling.patterning.patterns import RectanglePattern

    pattern_widget = widget.config_widget.milling_stages_widget._pattern_widget
    pattern_widget.set_pattern(RectanglePattern())
    assert _panel(widget).isHidden()
    pattern_widget.set_pattern(_pattern())
    assert not _panel(widget).isHidden()


def test_a_draw_adds_a_shape_at_the_press_as_an_offset_from_the_point(widget):
    _panel(widget).set_tool("line")
    x, y = POINT.x + 5 * UM, POINT.y + 5 * UM
    _drag(widget, "draw", x, y, 3 * UM, 4 * UM)
    pattern = _drawn(widget)
    assert len(pattern.drawn) == 3
    line = pattern.drawn[2]
    assert isinstance(line, DrawnLine)
    assert (line.x0, line.y0, line.x1, line.y1) == pytest.approx(
        (5 * UM, 5 * UM, 8 * UM, 9 * UM)
    )
    assert widget._drawn.selected == 2
    assert _panel(widget).selected() == 2
    assert _key(widget, Qt.Key.Key_Escape)
    assert _panel(widget).tool() is None


def test_a_click_with_a_tool_draws_nothing(widget):
    _panel(widget).set_tool("rectangle")
    _drag(widget, "draw", 0.0, 0.0, 0.0, 0.0)
    assert len(_drawn(widget).drawn) == 2
    assert not widget.undo_pattern_change()


def test_a_drag_on_a_shape_moves_only_it_and_shift_moves_all(widget):
    _drag(widget, "body", POINT.x, POINT.y, 1 * UM, 0.0, item=0)
    pattern = _drawn(widget)
    assert pattern.drawn[0].x == pytest.approx(1 * UM)
    assert pattern.drawn[1].x == pytest.approx(10 * UM)
    assert pattern.point.x == pytest.approx(POINT.x)
    assert widget._drawn.selected == 0
    _drag(widget, "body", POINT.x, POINT.y, 0.0, 2 * UM, item=0, modifiers=("Shift",))
    pattern = _drawn(widget)
    assert pattern.point.y == pytest.approx(POINT.y + 2 * UM)
    assert pattern.drawn[0].x == pytest.approx(1 * UM)  # offsets kept


def test_a_handle_resizes_the_selected_shape(widget):
    _drag(widget, "body", POINT.x, POINT.y, 0.0, 0.0, item=0)  # select
    right = POINT.x + 2 * UM
    _drag(widget, "shape:right", right, POINT.y, 2 * UM, 0.0, item=0)
    rect = _drawn(widget).drawn[0]
    assert (rect.x, rect.width) == pytest.approx((1 * UM, 6 * UM))
    assert _panel(widget).row_texts()[0] == ("Rectangle", "6.00 × 2.00 µm")


def test_delete_removes_the_selected_shape_and_ctrl_z_brings_it_back(widget):
    _drag(widget, "body", POINT.x + 10 * UM, POINT.y, 0.0, 0.0, item=1)
    assert _key(widget, Qt.Key.Key_Delete)
    assert [type(s) for s in _drawn(widget).drawn] == [DrawnRectangle]
    assert not _key(widget, Qt.Key.Key_Delete)  # nothing selected now
    assert _key(widget, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    assert len(_drawn(widget).drawn) == 2


def test_the_trash_button_removes_a_shape(widget):
    panel = _panel(widget)
    panel.list.cellWidget(0, panel.COL_REMOVE).click()
    _app.processEvents()
    assert [type(s) for s in _drawn(widget).drawn] == [DrawnCircle]


class _Controller:
    spec = None

    def set_overlay(self, beam, spec) -> None:
        self.spec = spec

    def set_alignment_display(self, *args) -> None:
        pass

    def remove_overlay(self, *args) -> None:
        pass


def test_the_canvas_is_told_the_tool_and_the_selected_shape(widget):
    widget._controller = _Controller()
    _panel(widget).set_tool("circle")
    _panel(widget).list.selectRow(1)
    for _ in range(3):
        _app.processEvents()
    spec = widget._controller.spec
    assert (spec.draw_kind, spec.selected_item) == ("circle", 1)


def test_the_overlay_reports_draws_shapes_and_their_handles(fib_image):
    canvas = FibsemImageCanvas()
    canvas.set_image(fib_image)
    overlay = MillingPatternOverlay()
    canvas.add_overlay(overlay)
    stage = FibsemMillingStage(name="d", pattern=_pattern())
    drags = []
    overlay.on_drag = drags.append

    overlay.set_stages([stage], fib_image, selected_index=0)
    assert overlay.press(POINT.x + 10 * UM, POINT.y)  # on the circle
    assert (drags[-1].part, drags[-1].item) == ("body", 1)
    overlay.release()
    assert not overlay.press(POINT.x + 30 * UM, POINT.y)  # on nothing: pans

    overlay.set_stages([stage], fib_image, selected_index=0, selected_item=1)
    assert overlay.press(POINT.x + 11 * UM, POINT.y)  # the circle's radius handle
    assert (drags[-1].part, drags[-1].item) == ("shape:radius", 1)
    overlay.release()

    overlay.set_stages([stage], fib_image, selected_index=0, draw_kind="line")
    assert overlay.press(POINT.x + 30 * UM, POINT.y)  # anywhere: a draw
    assert drags[-1].part == "draw"
    assert drags[-1].x == pytest.approx(POINT.x + 30 * UM)
    overlay.release()
    canvas.deleteLater()


def test_the_right_click_menu_adds_and_removes_shapes(widget):
    from fibsem.ui.widgets.custom_widgets import ContextMenuConfig

    stage = widget.config_widget.milling_stages_widget.get_enabled_stages()[0]

    def menu(x, y):
        cfg = ContextMenuConfig()
        widget._add_drawn_actions(cfg, Point(x, y), stage)
        return {
            a.label: a.callback or {c.label: c.callback for c in a.children}
            for a in cfg.actions
        }

    actions = menu(POINT.x + 30 * UM, POINT.y)  # on no shape
    assert list(actions) == ["Add Shape"]
    add = actions["Add Shape"]
    assert list(add) == ["Add Rectangle", "Add Circle", "Add Line"]
    add["Add Circle"]()
    added = _drawn(widget).drawn[-1]
    assert isinstance(added, DrawnCircle)
    assert (added.x, added.y) == pytest.approx((30 * UM, 0.0))
    assert added.radius == pytest.approx(SIZE * PIXEL / 40)
    assert widget._drawn.selected == 2
    assert _panel(widget).selected() == 2

    actions = menu(POINT.x + 10 * UM, POINT.y)  # on the first circle
    assert "Remove This Circle" in actions
    actions["Duplicate This Circle"]()
    copy = _drawn(widget).drawn[-1]
    step = SIZE * PIXEL / 40
    assert (copy.x, copy.y, copy.radius) == pytest.approx(
        (10 * UM + step, -step, 1 * UM)
    )
    assert widget._drawn.selected == 3
    assert widget.undo_pattern_change()
    actions["Remove This Circle"]()
    assert [type(s) for s in _drawn(widget).drawn] == [DrawnRectangle, DrawnCircle]
    assert widget.undo_pattern_change()
    assert len(_drawn(widget).drawn) == 3


def test_a_submenu_shows_its_entries_one_level_down():
    from fibsem.ui.widgets.custom_widgets import ContextMenu, ContextMenuConfig

    picked = []
    cfg = ContextMenuConfig()
    cfg.add_action("Move Here", callback=lambda: picked.append("move"))
    cfg.add_submenu("Add Shape", [("Add Circle", lambda: picked.append("circle"))])
    menu = ContextMenu(cfg)
    top = [a.text() for a in menu.actions()]
    assert top == ["Move Here", "Add Shape"]
    sub = menu.actions()[1].menu()
    assert [a.text() for a in sub.actions()] == ["Add Circle"]
    child = menu._action_map[sub.actions()[0]]
    menu._invoke_action_callback(child)
    assert picked == ["circle"]


def test_the_plus_menu_adds_at_the_point_or_arms_a_draw_tool(widget):
    panel = _panel(widget)
    menu = panel.add_menu()
    labels = [a.text() for a in menu.actions() if not a.isSeparator()]
    assert labels == ["Rectangle", "Circle", "Line", "Draw on Image"]
    menu.actions()[2].trigger()  # Line
    line = _drawn(widget).drawn[-1]
    assert isinstance(line, DrawnLine)
    assert (line.x0 + line.x1, line.y0) == pytest.approx((0.0, 0.0))  # on the point
    assert panel.selected() == 2
    draw = menu.actions()[-1].menu()
    draw.actions()[1].trigger()  # Draw on Image > Circle
    assert panel.tool() == "circle"
    assert not panel.drawing.isHidden()
    assert _key(widget, Qt.Key.Key_Escape)
    assert panel.tool() is None and panel.drawing.isHidden()
