from __future__ import annotations

import copy
import dataclasses
import logging
from typing import TYPE_CHECKING, Callable, List, Optional, Sequence

from qtpy.QtCore import QEvent, Qt, QTimer, Signal
from qtpy.QtGui import QKeySequence
from qtpy.QtWidgets import QVBoxLayout, QWidget

from fibsem import conversions
from fibsem.geometry import drawn
from fibsem.microscope import FibsemMicroscope
from fibsem.milling.base import FibsemMillingStage
from fibsem.milling.patterning import handles as edge_handles
from fibsem.milling.patterning.patterns import LinePattern
from fibsem.milling.patterning.shapes import COLOURS, is_pattern_placement_valid
from fibsem.milling.tasks import FibsemMillingTaskConfig
from fibsem.structures.image import FibsemImage
from fibsem.structures.settings import BeamType, Point
from fibsem.ui import notification_service
from fibsem.ui.widgets.canvas.canvas_state import MillingSpec
from fibsem.ui.widgets.canvas.centre_flash import CentreFlash
from fibsem.ui.widgets.canvas.overlays.milling_overlay import PatternDrag
from fibsem.ui.widgets.custom_widgets import ContextMenu, ContextMenuConfig
from fibsem.ui.widgets.drawn_shapes_edit import DrawnShapesEdit
from fibsem.ui.widgets.milling_task_config_widget import MillingTaskConfigWidget
from fibsem.ui.widgets.milling_widget import FibsemMillingWidget
from fibsem.ui.widgets.pattern_history import PatternHistory

if TYPE_CHECKING:
    from fibsem.ui.FibsemImageSettingsWidget import FibsemImageSettingsWidget

logger = logging.getLogger(__name__)


def _apply_diff_to_pattern(pattern, diff: Point) -> None:
    """Shift a pattern's position by diff (in-place). Handles LinePattern start/end offsets."""
    pattern.point = pattern.point + diff
    if isinstance(pattern, LinePattern):
        pattern.start_x += diff.x
        pattern.start_y += diff.y
        pattern.end_x += diff.x
        pattern.end_y += diff.y


class MillingTaskViewerWidget(QWidget):
    """MillingTaskConfigWidget + canvas pattern visualization + milling execution.

    Layout (top → bottom):
        MillingTaskConfigWidget — collapsible config panels (Task / Alignment /
                                  Acquisition / Stages)
        FibsemMillingWidget     — Run / Pause / Stop + progress bars (hidden when
                                  milling_enabled=False)

    Pattern visualization is driven by ``settings_changed``: whenever the config changes the
    stages are pushed to the FIB canvas through the reducer as a ``MillingSpec``. This needs
    a :class:`MicroscopeViewController` — supplied directly via :meth:`set_controller`, or
    discovered from an injected ``image_widget`` — and a FIB image, from
    :meth:`set_fib_image` or the same image widget. Without a controller the widget is a
    config editor with no display, which is how the coincidence viewer uses it (it draws
    its own overlay on its own canvas).

    Right-click on the FIB canvas shows a context menu to move patterns and any extra
    actions injected by the parent widget.
    """

    settings_changed = Signal(FibsemMillingTaskConfig)
    # a click on a background stage (another task's, drawn for context): the stage
    background_stage_clicked = Signal(object)

    def __init__(
        self,
        microscope: FibsemMicroscope,
        milling_task_config: Optional[FibsemMillingTaskConfig] = None,
        milling_enabled: bool = True,
        image_widget: Optional["FibsemImageSettingsWidget"] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.microscope = microscope
        self._milling_enabled = milling_enabled
        self._image_widget = image_widget
        self._show_alignment_area: bool = True

        self._fib_image: Optional[FibsemImage] = None
        # Quad-view path (set in _init_canvas_overlay when a controller exists)
        self._controller = None
        self._fib_canvas = None
        self._history = PatternHistory()  # Ctrl+Z on the canvas
        self._size_flash: Optional[CentreFlash] = None  # an edge drag's size
        self._drawn = DrawnShapesEdit()  # a pattern of drawn shapes, on the canvas
        self._background_milling_stages: List[FibsemMillingStage] = []
        # while the point of interest is dragged: where the patterns would go
        self._poi_preview: Optional[tuple] = None
        self._patterns_visible = (
            True  # eye-toggle state (mirrored onto MillingSpec.visible)
        )
        self._pattern_update_pending = False
        self._settings_emit_pending: bool = False
        self._pending_settings: Optional[FibsemMillingTaskConfig] = None
        self._right_click_menu_action_provider: Optional[
            Callable[[ContextMenuConfig, Point], None]
        ] = None
        self._point_of_interest: Optional[Callable[[], Optional[Point]]] = None
        # each stage's pattern as an edge drag found it
        self._resize_origin: Optional[list] = None

        self._setup_ui(milling_task_config)
        self._connect_signals()
        self._setup_viewer_integration()

    # ------------------------------------------------------------------
    # UI setup
    # ------------------------------------------------------------------

    def _setup_ui(self, milling_task_config: Optional[FibsemMillingTaskConfig]) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.config_widget = MillingTaskConfigWidget(
            microscope=self.microscope,
            milling_task_config=milling_task_config,
            parent=self,
        )
        layout.addWidget(self.config_widget)

        self.milling_widget = FibsemMillingWidget(
            microscope=self.microscope,
            parent=self,
        )
        self.milling_widget.setVisible(self._milling_enabled)
        layout.addWidget(self.milling_widget)

    def _connect_signals(self) -> None:
        self.config_widget.settings_changed.connect(self._on_settings_changed)
        self.config_widget.eye_toggled.connect(self._on_eye_toggled)
        # the selected pattern is drawn thicker
        self.config_widget.milling_stages_widget._list.stage_selected.connect(
            lambda _: self._schedule_pattern_update()
        )
        self.config_widget.btn_reset_to_poi.clicked.connect(self._reset_to_poi)
        self.config_widget.installEventFilter(self)
        panel = self._drawn_panel()
        panel.tool_changed.connect(lambda _: self._schedule_pattern_update())
        panel.selection_changed.connect(self._on_drawn_selected)
        panel.add_requested.connect(self._on_drawn_add_requested)

    def _drawn_panel(self):
        return self.config_widget.milling_stages_widget._pattern_widget.drawn_panel

    def _on_drawn_add_requested(self, kind: str) -> None:
        """The panel's + menu: a *kind* shape at the selected pattern's point."""
        stage = self.config_widget.milling_stages_widget._selected_stage
        if stage is not None and getattr(stage.pattern, "drawn", None) is not None:
            self._add_drawn_shape(stage, kind, stage.pattern.point)

    def _on_drawn_selected(self, index: Optional[int]) -> None:
        stage = self.config_widget.milling_stages_widget._selected_stage
        if stage is not None:
            self._drawn.follow(stage)
        self._drawn.selected = index
        self._schedule_pattern_update()

    # ------------------------------------------------------------------
    # Section visibility API
    # ------------------------------------------------------------------

    def set_parameters_visible(self, visible: bool) -> None:
        """Show or hide the Milling Parameters panel."""
        self.config_widget.core_panel.setVisible(visible)

    def set_alignment_visible(self, visible: bool) -> None:
        """Show or hide the Alignment panel."""
        self.config_widget.alignment_panel.setVisible(visible)

    def set_acquisition_visible(self, visible: bool) -> None:
        """Show or hide the Acquisition panel."""
        self.config_widget.acquisition_panel.setVisible(visible)

    def _setup_viewer_integration(self) -> None:
        """Connect to the image widget, when there is one."""
        iw = self._image_widget
        if iw is not None:
            try:
                self._fib_image = iw.ib_image
                # NOTE this connect sits inside the try with a load-bearing statement
                # after it — an exception on the line above silently skips both it and
                # the wiring below, and patterns quietly stop following the live image.
                iw.viewer_update_signal.connect(self._on_viewer_image_updated)
            except Exception:
                logger.warning("could not follow the live image", exc_info=True)
                pass
        self._init_canvas_overlay()
        self._register_right_click_callback()

    def _init_canvas_overlay(self) -> None:
        """Wire this widget to the quad-view controller when one is available.

        Milling patterns and the read-only alignment-area display are reducer-owned
        (pushed via ``controller.set_overlay`` / ``set_alignment_display``); this just
        stores the controller + FIB canvas. Only the main microscope tab injects an
        image_widget tied to the controller, so only it takes this path. Callers with no
        image widget attach one themselves via :meth:`set_controller` (the Lamella
        Editor), or leave ``_controller`` None and display nothing (the coincidence
        viewer, which renders its own overlay).
        """
        self._controller = None
        self._fib_canvas = None
        controller = self._view_controller()
        if controller is None:
            return
        self._controller = controller
        self._fib_canvas = controller.fib_canvas

    def _view_controller(self):
        """Return the quad-view controller via the injected image widget, or None."""
        iw = self._image_widget
        if iw is None:
            return None
        try:
            return iw._view_controller()
        except Exception:
            return None

    def set_controller(self, controller) -> None:
        """Directly attach a :class:`MicroscopeViewController` for callers that have no
        ``image_widget`` to discover one through (e.g. the Lamella Editor).

        Switches this widget onto the canvas pattern path — patterns and the read-only
        alignment display go through the reducer, and right-click reposition is driven by
        the FIB canvas signal.
        """
        self._controller = controller
        self._fib_canvas = (
            controller.get_canvas(BeamType.ION) if controller is not None else None
        )
        if self._fib_canvas is not None:
            self._fib_canvas.canvas_right_clicked.connect(self._on_canvas_right_click)
            controller.overlay_edited.connect(self._on_overlay_edited)
            self._fib_canvas.installEventFilter(self)
        self._schedule_pattern_update()

    def eventFilter(self, obj, event) -> bool:
        if obj is self._fib_canvas and event.type() == QEvent.KeyPress:
            if self._on_canvas_key(event):
                return True
        if event.type() == QEvent.EnabledChange:  # a locked editor's patterns stay put
            self._schedule_pattern_update()
        return super().eventFilter(obj, event)

    def closeEvent(self, event) -> None:
        if self._controller is not None and self._fib_canvas is not None:
            try:
                self._fib_canvas.canvas_right_clicked.disconnect(
                    self._on_canvas_right_click
                )
            except Exception:
                pass
            try:
                self._controller.overlay_edited.disconnect(self._on_overlay_edited)
            except Exception:
                pass
            try:
                self._controller.remove_overlay(BeamType.ION, "milling")
            except Exception:
                pass
            try:
                self._controller.set_alignment_display(BeamType.ION, None, False)
            except Exception:
                pass
        super().closeEvent(event)

    # ------------------------------------------------------------------
    # Right-click pattern movement
    # ------------------------------------------------------------------

    def set_right_click_menu_actions(
        self, action_provider: Optional[Callable[[ContextMenuConfig, Point], None]]
    ) -> None:
        """
        Register a callable that appends additional actions to the right-click context menu.

        The provider receives the context menu config and the click point in
        microscope image coordinates. Pass ``None`` to remove all custom actions.
        """
        self._right_click_menu_action_provider = action_provider

    def _register_right_click_callback(self) -> None:
        if self._controller is None:
            return
        # quad-view: reposition via the FIB canvas right-click signal
        self._fib_canvas.canvas_right_clicked.connect(self._on_canvas_right_click)
        self._controller.overlay_edited.connect(self._on_overlay_edited)
        self._fib_canvas.installEventFilter(self)

    def _on_overlay_edited(self, beam, overlay_id: str, drag) -> None:
        """A drag on a pattern in the FIB view moves it, and with Shift held every
        pattern with it, by changing the point each is placed at. A drag on one
        of its edge handles resizes it instead."""
        if overlay_id != "milling" or not isinstance(drag, PatternDrag):
            return
        if drag.part == "background":
            if drag.index < len(self._background_milling_stages):
                self.background_stage_clicked.emit(
                    self._background_milling_stages[drag.index]
                )
            return
        if self.is_milling:
            return
        stages_widget = self.config_widget.milling_stages_widget
        stages = stages_widget.get_enabled_stages()
        if drag.index >= len(stages):
            return
        stage = stages[drag.index]
        if drag.phase == "press":
            self._history.record(stages_widget.get_stages())
        if getattr(stage.pattern, "drawn", None) is not None and self._drawn.handles(
            drag
        ):
            self._edit_drawn(stage, drag)
        elif drag.part != "body":
            self._resize_from_edge(stages, stage, drag)
        elif drag.phase == "press":
            self._drag_origin = stage.pattern.point
            if stages_widget._list._selected_stage is not stage:
                stages_widget._list.select_stage(stage)
            self._schedule_pattern_update()
        elif drag.phase == "move":
            self._move_patterns(
                self._drag_origin + Point(drag.dx, drag.dy),
                move_all="Shift" in drag.modifiers,
                live=True,
            )
        else:
            self._on_settings_changed(self.config_widget.get_settings())
        if drag.phase == "release":
            self._history.drop_if_unchanged(stages_widget.get_stages())

    def _edit_drawn(self, stage, drag: PatternDrag) -> None:
        """One step of a draw, a shape move or a shape resize on *stage*'s drawn
        shapes; the size label follows a draw or a resize."""
        sw = self.config_widget.milling_stages_widget
        if drag.phase == "press" and sw._list._selected_stage is not stage:
            sw._list.select_stage(stage)
        self._drawn.follow(stage)
        size = self._drawn.apply(stage.pattern, drag, self._drawn_panel().tool())
        if drag.phase == "release":
            self._on_settings_changed(self.config_widget.get_settings())
        sw._list.refresh_all()
        if sw._selected_stage is stage:
            sw._sync_panels_from_stage(stage)
            self._drawn_panel().select(self._drawn.selected)
        self._schedule_pattern_update()
        if size and self._fib_canvas is not None:
            if (
                self._size_flash is None
                or self._size_flash.parent() is not self._fib_canvas
            ):
                self._size_flash = CentreFlash(self._fib_canvas)
            index = sw.get_enabled_stages().index(stage)
            self._size_flash.show(size, border=COLOURS[index % len(COLOURS)])

    def _on_drawn_key(self, event) -> bool:
        """Esc stops drawing; Delete removes the selected drawn shape."""
        panel = self._drawn_panel()
        if event.key() == Qt.Key.Key_Escape and panel.tool() is not None:
            panel.set_tool(None)
            return True
        if event.key() not in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            return False
        sw = self.config_widget.milling_stages_widget
        stage = sw._selected_stage
        if stage is None or getattr(stage.pattern, "drawn", None) is None:
            return False
        if self.is_milling or not self.config_widget.isEnabled():
            return False
        self._drawn.follow(stage)
        self._history.record(sw.get_stages())
        if not self._drawn.remove_selected(stage.pattern):
            self._history.drop_if_unchanged(sw.get_stages())
            return False
        self._after_drawn_change(stage)
        return True

    def _on_canvas_key(self, event) -> bool:
        """Ctrl+Z undoes the last pattern change made on the canvas; Ctrl+Shift+Z
        or Ctrl+Y redoes it. Esc and Delete act on drawn shapes. True when the key
        was one of those."""
        if self._on_drawn_key(event):
            return True
        ctrl = bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
        shift = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        if event.matches(QKeySequence.StandardKey.Redo) or (
            ctrl
            and (event.key() == Qt.Key.Key_Y or (shift and event.key() == Qt.Key.Key_Z))
        ):
            self.redo_pattern_change()
            return True
        if event.matches(QKeySequence.StandardKey.Undo):
            self.undo_pattern_change()
            return True
        return False

    def undo_pattern_change(self) -> bool:
        """Put the patterns back as they were before the last canvas change."""
        return self._restore(self._history.undo)

    def redo_pattern_change(self) -> bool:
        return self._restore(self._history.redo)

    def _restore(self, step) -> bool:
        if self.is_milling or not self.config_widget.isEnabled():
            return False
        sw = self.config_widget.milling_stages_widget
        stages = sw.get_stages()
        patterns = step(stages)
        if patterns is None:
            return False
        for stage, pattern in zip(stages, patterns):
            if type(stage.pattern) is type(pattern):
                # in place, as a move is: the panels hold these pattern objects
                for field in dataclasses.fields(pattern):
                    setattr(stage.pattern, field.name, getattr(pattern, field.name))
            else:
                stage.pattern = pattern
        sw._list.refresh_all()
        if sw._selected_stage is not None:
            sw._sync_panels_from_stage(sw._selected_stage)
        self._on_settings_changed(self.config_widget.get_settings())
        return True

    def _resize_from_edge(self, stages: list, stage, drag: PatternDrag) -> None:
        """One step of a drag on *stage*'s edge handle, which resizes it evenly;
        with Shift, every enabled pattern of the same type
        takes the sizes this one is given (each keeps its own place). A size
        that would put a pattern outside the image is not taken."""
        if drag.phase == "press":
            self._resize_origin = [copy.deepcopy(s.pattern) for s in stages]
            return
        if drag.phase != "move":
            self._resize_origin = None
            self._on_settings_changed(self.config_widget.get_settings())
            return
        origins = self._resize_origin
        if origins is None or len(origins) != len(stages):
            return
        resized = copy.deepcopy(origins[drag.index])
        handle = edge_handles.handle(resized, drag.part)
        if handle is None or self._fib_image is None:
            return
        distance = drag.dx * handle.ux + drag.dy * handle.uy
        edge_handles.resize(resized, drag.part, distance)
        updates = {drag.index: resized}
        if "Shift" in drag.modifiers:
            names = edge_handles.shared_sizes(resized, drag.part)
            for i, origin in enumerate(origins):
                if i == drag.index or type(origin) is not type(resized):
                    continue
                follower = copy.deepcopy(origin)
                for name in names:
                    setattr(follower, name, getattr(resized, name))
                updates[i] = follower
        if not all(
            is_pattern_placement_valid(p, self._fib_image) for p in updates.values()
        ):
            return
        # in place, as a move is: the panels hold these pattern objects
        for i, pattern in updates.items():
            for field in dataclasses.fields(pattern):
                setattr(stages[i].pattern, field.name, getattr(pattern, field.name))
        sw = self.config_widget.milling_stages_widget
        sw._list.refresh_all()
        if sw._selected_stage is not None:
            sw._sync_panels_from_stage(sw._selected_stage)
        self._schedule_pattern_update()
        self._flash_size(resized, drag.part, drag.index)

    def _flash_size(self, pattern, part: str, index: int) -> None:
        """Show the size a drag is setting at the top centre of the canvas, e.g.
        "Width: 10.50 µm", until shortly after the drag stops; framed in the
        stage's colour on the canvas (the overlay's, by index)."""
        canvas = self._fib_canvas
        names = edge_handles.shared_sizes(pattern, part)
        if canvas is None or not names:
            return
        if self._size_flash is None or self._size_flash.parent() is not canvas:
            self._size_flash = CentreFlash(canvas)
        self._size_flash.show(
            ", ".join(
                f"{edge_handles.size_name(pattern, name)}: "
                f"{getattr(pattern, name) * 1e6:.2f} µm"
                for name in names
            ),
            border=COLOURS[index % len(COLOURS)],
        )

    def _on_canvas_right_click(self, x: float, y: float, modifiers) -> None:
        """FIB canvas right-click → pattern reposition menu.

        Takes pixel coords straight from the canvas signal and reuses
        ``_move_patterns``.
        """
        # The canvas is not part of the editor, so disabling that panel does not reach
        # this menu -- it has to be turned away itself while a mill is running.
        # Offering "Move Patterns Here" over a lamella being milled invites
        # exactly the edit the lock exists to prevent.
        if self.is_milling or not self.isEnabled():
            return
        if self._fib_image is None or self._fib_image.metadata is None:
            return
        stages = self.config_widget.milling_stages_widget.get_enabled_stages()
        if not stages:
            return
        h, w = self._fib_image.data.shape[:2]
        if not (0 <= x < w and 0 <= y < h):
            return

        point_clicked = conversions.image_to_microscope_image_coordinates(
            coord=Point(x=x, y=y),
            image=self._fib_image.data,
            pixelsize=self._fib_image.metadata.pixel_size.x,
        )

        self._show_reposition_menu(point_clicked, stages)

    def _show_reposition_menu(self, point_clicked: Point, stages: list) -> None:
        """Build + show the pattern-reposition context menu at the cursor."""
        selected = self.config_widget.milling_stages_widget._list._selected_stage
        # Fall back to first enabled stage if selected stage is disabled
        if selected is None or not selected.enabled:
            selected = stages[0]
        selected_name = selected.name

        cfg = ContextMenuConfig()
        if self._right_click_menu_action_provider is not None:
            try:
                self._right_click_menu_action_provider(cfg, point_clicked)
            except Exception:
                logger.exception("Failed to add custom context-menu actions.")
                notification_service.show_toast(
                    "Failed to add point-of-interest menu action; pattern movement options will still be shown.",
                    "warning",
                )
        if len(stages) > 1:
            cfg.add_action(
                "Move All Patterns Here",
                callback=lambda: self._move_patterns(point_clicked, move_all=True),
            )
        cfg.add_action(
            f"Move '{selected_name}' Here",
            callback=lambda: self._move_patterns(point_clicked, move_all=False),
        )
        self._add_drawn_actions(cfg, point_clicked, selected)
        ContextMenu(cfg, parent=self).show_at_cursor()

    def _add_drawn_actions(self, cfg, point: Point, stage) -> None:
        """For a stage of drawn shapes: add a shape where the menu was opened, or
        remove the shape it was opened on."""
        pattern = stage.pattern
        if getattr(pattern, "drawn", None) is None or self._fib_image is None:
            return
        if cfg.actions:
            cfg.actions[-1].separator_after = True
        cfg.add_submenu(
            "Add Shape",
            [
                (
                    f"Add {kind.capitalize()}",
                    lambda k=kind: self._add_drawn_shape(stage, k, point),
                )
                for kind in drawn.KINDS
            ],
        )
        pixel = self._fib_image.metadata.pixel_size.x
        index = drawn.pick(
            pattern.drawn,
            point.x - pattern.point.x,
            point.y - pattern.point.y,
            6 * pixel,
        )
        if index is not None:
            kind = drawn.kind_of(pattern.drawn[index]).capitalize()
            cfg.add_action(
                f"Duplicate This {kind}",
                callback=lambda: self._duplicate_drawn_shape(stage, index),
            )
            cfg.add_action(
                f"Remove This {kind}",
                callback=lambda: self._remove_drawn_shape(stage, index),
            )

    def _add_drawn_shape(self, stage, kind: str, point: Point) -> None:
        """Add a *kind* shape centred on *point*, a twentieth of the image wide
        (5 µm with no image)."""
        if self.is_milling or not self.config_widget.isEnabled():
            return
        sw = self.config_widget.milling_stages_widget
        width = 100e-6
        image = self._fib_image
        if image is not None and image.metadata is not None:
            width = image.data.shape[1] * image.metadata.pixel_size.x
        pattern = stage.pattern
        shape = drawn.placed(
            kind, point.x - pattern.point.x, point.y - pattern.point.y, width / 20
        )
        self._history.record(sw.get_stages())
        pattern.drawn.append(shape)
        self._drawn.follow(stage)
        self._drawn.selected = len(pattern.drawn) - 1
        self._after_drawn_change(stage)

    def _duplicate_drawn_shape(self, stage, index: int) -> None:
        """Add a copy of shape *index*, a little below and to the right of it."""
        if self.is_milling or self._fib_image is None:
            return
        if not 0 <= index < len(stage.pattern.drawn):
            return
        width = self._fib_image.data.shape[1] * self._fib_image.metadata.pixel_size.x
        step = width / 40
        self._history.record(self.config_widget.milling_stages_widget.get_stages())
        stage.pattern.drawn.append(drawn.moved(stage.pattern.drawn[index], step, -step))
        self._drawn.follow(stage)
        self._drawn.selected = len(stage.pattern.drawn) - 1
        self._after_drawn_change(stage)

    def _remove_drawn_shape(self, stage, index: int) -> None:
        if self.is_milling or not 0 <= index < len(stage.pattern.drawn):
            return
        self._history.record(self.config_widget.milling_stages_widget.get_stages())
        del stage.pattern.drawn[index]
        self._drawn.follow(stage)
        self._drawn.selected = None
        self._after_drawn_change(stage)

    def _after_drawn_change(self, stage) -> None:
        sw = self.config_widget.milling_stages_widget
        sw._list.refresh_all()
        if sw._selected_stage is stage:
            sw._sync_panels_from_stage(stage)
            self._drawn_panel().select(self._drawn.selected)
        self._on_settings_changed(self.config_widget.get_settings())

    def set_point_of_interest(
        self, point_of_interest: Optional[Callable[[], Optional[Point]]]
    ) -> None:
        """Give the host's point of interest, read when asked, and show the
        Milling Stages button that resets every pattern to it. None hides it."""
        self._point_of_interest = point_of_interest
        self.config_widget.btn_reset_to_poi.setVisible(point_of_interest is not None)

    def _reset_to_poi(self) -> None:
        point = self._point_of_interest() if self._point_of_interest else None
        if point is not None:
            self.reset_patterns_to(point)

    def reset_patterns_to(self, point: Point) -> None:
        """Put every enabled pattern's point on *point*, so all of them are
        centred there again. Nothing moves when one would leave the image."""
        if self.is_milling:
            return
        stages = self.config_widget.milling_stages_widget.get_enabled_stages()
        if not stages or self._fib_image is None:
            return
        for stage in stages:
            moved = copy.deepcopy(stage.pattern)
            _apply_diff_to_pattern(moved, point - stage.pattern.point)
            if not is_pattern_placement_valid(moved, self._fib_image):
                msg = f"'{stage.name}' pattern would be outside the FIB image."
                logger.warning(msg)
                notification_service.show_toast(msg, "warning")
                return
        self._history.record(self.config_widget.milling_stages_widget.get_stages())
        for stage in stages:
            _apply_diff_to_pattern(stage.pattern, point - stage.pattern.point)
        sw = self.config_widget.milling_stages_widget
        sw._list.refresh_all()
        if sw._selected_stage is not None:
            sw._sync_panels_from_stage(sw._selected_stage)
        self._on_settings_changed(self.config_widget.get_settings())

    def _move_patterns(self, point: Point, move_all: bool, live: bool = False) -> None:
        """Move patterns to point. move_all=True shifts all relative to selected; False
        moves only selected. live=True is one step of a drag: a step off the image is
        skipped quietly, and the change is announced when the drag ends."""
        # Guarded as well as the menu that opens it: this is the mutation, and a menu
        # already on screen when a run starts would otherwise still act on it.
        if self.is_milling:
            return
        stages = self.config_widget.milling_stages_widget.get_enabled_stages()
        if not stages or self._fib_image is None:
            return

        selected = self.config_widget.milling_stages_widget._list._selected_stage
        ref_idx = 0
        if selected is not None:
            for i, s in enumerate(stages):
                if s is selected:
                    ref_idx = i
                    break

        diff = point - stages[ref_idx].pattern.point

        for idx, stage in enumerate(stages):
            if not move_all and idx != ref_idx:
                continue
            pattern_copy = copy.deepcopy(stage.pattern)
            _apply_diff_to_pattern(pattern_copy, diff)
            if not is_pattern_placement_valid(pattern_copy, self._fib_image):
                if not live:
                    msg = f"'{stage.name}' pattern would be outside the FIB image."
                    logger.warning(msg)
                    notification_service.show_toast(msg, "warning")
                return

        if not live:  # a drag recorded its start when it pressed
            self._history.record(self.config_widget.milling_stages_widget.get_stages())
        for idx, stage in enumerate(stages):
            if not move_all and idx != ref_idx:
                continue
            _apply_diff_to_pattern(stage.pattern, diff)

        self.config_widget.milling_stages_widget._list.refresh_all()
        sw = self.config_widget.milling_stages_widget
        if sw._selected_stage is not None:
            sw._sync_panels_from_stage(sw._selected_stage)
        if live:
            self._schedule_pattern_update()
        else:
            self._on_settings_changed(self.config_widget.get_settings())

    # ------------------------------------------------------------------
    # Pattern display
    # ------------------------------------------------------------------

    def set_fib_image(self, image: FibsemImage) -> None:
        """Inject the FIB image that patterns are drawn against."""
        self._fib_image = image
        self._schedule_pattern_update()

    def set_alignment_area_visible(self, visible: bool) -> None:
        """Show/hide the alignment area rectangle on the canvas."""
        self._show_alignment_area = visible
        self._schedule_pattern_update()

    def _on_viewer_image_updated(self) -> None:
        try:
            self._fib_image = self._image_widget.ib_image
            self._schedule_pattern_update()
        except Exception as e:
            logger.error(f"MillingTaskViewerWidget: viewer image update error: {e}")

    def _update_pattern_display(self) -> None:
        """Debounced entry point: render the current stages onto the FIB canvas.

        Clears the pending flag first, so a change arriving while the reducer call is in
        flight schedules a fresh pass rather than being swallowed.
        """
        self._pattern_update_pending = False
        if self._controller is not None:
            self._update_canvas_patterns()

    def _update_canvas_patterns(self) -> None:
        """Push the current enabled stages to the FIB canvas via the reducer."""
        if self._controller is None:
            return
        if self._fib_image is None or self._fib_image.metadata is None:
            return
        config = self.config_widget.get_settings()
        stages = config.enabled_stages
        background = self._background_milling_stages
        if self._poi_preview is not None:
            background = self._preview_moves(config, background)
        if not stages:
            self._update_canvas_alignment(None)  # no patterns → no alignment
            if not background:
                self._controller.remove_overlay(BeamType.ION, "milling")
                return
            # only the background: drawn for context, with nothing to drag
            self._controller.set_overlay(
                BeamType.ION,
                MillingSpec(
                    background_stages=background,
                    visible=self._patterns_visible,
                    draggable=False,
                ),
            )
            return
        self._update_canvas_alignment(config)
        # the list's own stages: the config's are copies, so never the selected one
        stages_widget = self.config_widget.milling_stages_widget
        selected = stages_widget._list._selected_stage
        selected_index = next(
            (
                i
                for i, s in enumerate(stages_widget.get_enabled_stages())
                if s is selected
            ),
            None,
        )
        self._controller.set_overlay(
            BeamType.ION,
            MillingSpec(
                stages=stages,
                background_stages=background,
                selected_index=selected_index,
                visible=self._patterns_visible,
                # Disabled with this widget, and by the run controls while milling.
                draggable=self.config_widget.isEnabled(),
                **self._drawn_spec(selected),
            ),
        )

    def _drawn_spec(self, selected) -> dict:
        """The draw tool and selected shape, for a selected pattern of drawn
        shapes."""
        if selected is None or getattr(selected.pattern, "drawn", None) is None:
            return {}
        self._drawn.follow(selected)
        return {
            "draw_kind": self._drawn_panel().tool(),
            "selected_item": self._drawn.selected,
        }

    def _update_canvas_alignment(self, config) -> None:
        """Push the read-only alignment-area display to the controller (quad-view).

        Only shown alongside patterns (i.e. when stages exist); pass ``config=None`` to
        hide. Yields to an active edit in the reducer.
        """
        if self._controller is None:
            return
        show = (
            config is not None
            and config.alignment.enabled
            and self._show_alignment_area
        )
        rect = config.alignment.rect if show else None
        self._controller.set_alignment_display(BeamType.ION, rect, show)

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    def _on_settings_changed(self, config: FibsemMillingTaskConfig) -> None:
        self._pending_settings = config
        if self._settings_emit_pending:
            return
        self._settings_emit_pending = True
        QTimer.singleShot(0, self._flush_settings_changed)
        self._schedule_pattern_update()

    def _flush_settings_changed(self) -> None:
        self._settings_emit_pending = False
        config = self._pending_settings
        self._pending_settings = None
        if config is None:
            return
        self.settings_changed.emit(config)

    def _schedule_pattern_update(self) -> None:
        if self._pattern_update_pending:
            return
        self._pattern_update_pending = True
        QTimer.singleShot(0, self._update_pattern_display)

    def _on_eye_toggled(self, visible: bool) -> None:
        self._patterns_visible = visible
        if self._controller is not None:
            # toggle the milling overlay's visibility through the reducer
            self._controller.set_overlay_visible(BeamType.ION, "milling", visible)

    # ------------------------------------------------------------------
    # Public API — required by FibsemMillingWidget
    # ------------------------------------------------------------------

    @property
    def is_milling(self) -> bool:
        """Whether a milling task is currently running.

        Delegates to the embedded run controls, which own the milling thread. Hosts hold
        *this* widget as ``milling_widget``, so callers asking "is it milling?" land here
        rather than on ``FibsemMillingWidget`` — ``FibsemMovementWidget`` blocks
        click-to-move on it. That guard was written against the widget this class
        replaced and had been raising ``AttributeError`` in ``FibsemUI`` ever since,
        which is what broke click-to-move there.
        """
        return self.milling_widget.is_milling

    def get_config(self) -> FibsemMillingTaskConfig:
        return self.config_widget.get_config()

    # ------------------------------------------------------------------
    # Public API — mirrors MillingTaskConfigWidget
    # ------------------------------------------------------------------

    def get_settings(self) -> FibsemMillingTaskConfig:
        return self.config_widget.get_settings()

    def set_config(self, config: FibsemMillingTaskConfig) -> None:
        self._history.clear()  # another task's stages: nothing of theirs to undo
        self.config_widget.set_config(config)
        self._schedule_pattern_update()

    def update_from_settings(self, settings: FibsemMillingTaskConfig) -> None:
        self._history.clear()
        self.config_widget.update_from_settings(settings)
        self._schedule_pattern_update()

    def clear(self) -> None:
        self._history.clear()
        self.config_widget.clear()
        self._schedule_pattern_update()

    def preview_point_of_interest(
        self,
        point: Optional[Point],
        background: Sequence[Optional[Point]] = (),
    ) -> None:
        """Draw the patterns where moving the point of interest would put them,
        changing none (while it is dragged): this config's stages follow
        *point* (the first stage's point onto it, the rest keeping their
        offsets; None: they stay), and each background stage goes to its point
        in *background* (None: it stays). No point and no background point ends
        the preview."""
        if point is None and not any(p is not None for p in background):
            preview = None
        else:
            preview = (point, list(background))
        if preview is None and self._poi_preview is None:
            return
        self._poi_preview = preview
        self._schedule_pattern_update()

    def _preview_moves(
        self, config: FibsemMillingTaskConfig, background: List[FibsemMillingStage]
    ) -> List[FibsemMillingStage]:
        """Move *config*'s stages (copies, here) as the preview says, and return
        copies of *background* moved as it says."""
        point, moved = self._poi_preview
        if point is not None and config.stages:
            diff = point - config.stages[0].pattern.point
            for stage in config.stages:
                stage.pattern.point = stage.pattern.point + diff
        if len(moved) != len(background):
            return background
        shifted = []
        for stage, to in zip(background, moved):
            if to is not None:
                stage = copy.deepcopy(stage)
                stage.pattern.point = to
            shifted.append(stage)
        return shifted

    def set_background_milling_stages(self, stages: List[FibsemMillingStage]) -> None:
        self._background_milling_stages = stages
        self._schedule_pattern_update()
