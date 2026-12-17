"""Guided Fluorescence Microscope Travel calibration for an offset FM (METEOR, iFLM).

Walks the operator through `fibsem.fm.sem_to_fm.SemToFmCalibration`: the
rotation centre, then slot 1 (and more sites, as a check or when the FM is
tilted from FIB) at the beams and under the objective, each with a round trip
back, then the check and save. The steps are the calibration's; this dialog
shows the images and passes on the clicks.

One page. On the left, what is being measured: the rotation centre, the sites
(each Beams, FM and Return, with what it measured beside it) and Check & save.
On the right, the images, the imaging controls for the beam or FM in use, and a
short checklist for the part in hand.

Acquiring is the imaging panel's job ("Acquire Image", any time); the checklist
holds only what records a position (Confirm) and the stage moves between them.
A move is never made without asking (Move), and "I've moved" takes a move made
elsewhere, in the instrument's own software, after checking the stage is there.

A click on the large image marks the point a step asks for and moves nothing. A
double-click is a stable move (an FM stable move on an FM image), and Alt +
double-click a vertical move, through the same service calls as the Microscope
tab. At the FM the SEM image of the site sits in a corner of the FM image;
clicking it swaps the two. Non-modal, like the holder calibration.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

from qtpy import QtWidgets
from qtpy.QtCore import Qt, Signal

from fibsem import conversions
from fibsem.fm.sem_to_fm import SITES, CalibrationRefused, SemToFmCalibration
from fibsem.fm.structures import FluorescenceImage
from fibsem.imaging.export import image_fields
from fibsem.structures.settings import BeamType, Point
from fibsem.structures.system import BEAMS_STAGE_DEVICE
from fibsem.theme.tokens import (
    ACCENT_COLOR,
    BORDER_COLOR,
    ERROR_COLOR,
    OK_COLOR,
    PANEL_COLOR,
    PRIMARY_COLOR,
    SURFACE_COLOR,
    TEXT_COLOR,
    TEXT_MUTED_COLOR,
    TEXT_STRONG_COLOR,
    WARN_COLOR,
)
from fibsem.ui import stylesheets
from fibsem.ui.control import control_of
from fibsem.ui.fm.widgets.channel_settings_widget import (
    ChannelSettingsWidget,
)
from fibsem.ui.fm.widgets.objective_control_widget import (
    ObjectiveControlWidget,
)
from fibsem.ui.qt.threading import FunctionWorker
from fibsem.ui.widgets.canvas.image_canvas import FibsemImageCanvas
from fibsem.ui.widgets.canvas.overlays.point_overlay import PointOverlay
from fibsem.ui.widgets.canvas.view_info_bar import ViewInfoBar
from fibsem.ui.widgets.image_settings_widget import ImageSettingsWidget

logger = logging.getLogger(__name__)

# The parts of the calibration, in order. A site goes Beams, FM, Return; more
# sites repeat them.
STEP_ROTATION, STEP_BEAMS, STEP_FM, STEP_RETURN, STEP_SAVE = range(5)
STEP_TITLES = {
    STEP_ROTATION: "Rotation centre",
    STEP_BEAMS: "Beams",
    STEP_FM: "FM",
    STEP_RETURN: "Return",
    STEP_SAVE: "Check & save",
}

# What each kind of image is, for a click on it: the beam it was taken with, or
# None for the FM.
FM_VIEW = None

CONFIRM = "Confirm"
MOVE = "Move"
MOVED = "I've moved"

PANEL_WIDTH = 340
INSET_FRACTION = 0.32
# The parts that show one image large and the other in its corner.
INSET_STEPS = (STEP_BEAMS, STEP_FM)


def _label(
    text: str,
    size: int = 12,
    color: str = TEXT_COLOR,
    bold: bool = False,
    wrap: bool = False,
) -> QtWidgets.QLabel:
    label = QtWidgets.QLabel(text)
    label.setWordWrap(wrap)
    label.setStyleSheet(
        f"background: transparent; color: {color}; font-size: {size}px;"
        f"{' font-weight: bold;' if bold else ''}"
    )
    return label


def _site_title(index: int) -> str:
    """Slot 1 is the first site: the calibration is measured against it."""
    return "Slot 1" if index == 0 else f"Site {index + 1}"


@dataclass
class _Line:
    """One line of the checklist: what to do, and its buttons."""

    key: str
    text: str
    kind: str  # "confirm" or "move"
    done: bool = False
    value: str = ""


class _SideRow(QtWidgets.QWidget):
    """One row on the left: a tick or dot, the title, and a value on the right."""

    def __init__(self, title: str, indent: int = 0, parent=None) -> None:
        super().__init__(parent)
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(8 + indent, 4, 8, 4)
        layout.setSpacing(8)
        self.tick = _label("", 12, OK_COLOR)
        self.tick.setFixedWidth(14)
        self.title = _label(title, 12, TEXT_MUTED_COLOR)
        self.value = _label("", 11, TEXT_MUTED_COLOR)
        layout.addWidget(self.tick)
        layout.addWidget(self.title, 1)
        layout.addWidget(self.value)
        self.set_state("pending")

    def set_state(self, state: str, value: str = "") -> None:
        self.tick.setText({"done": "✓", "current": "●"}.get(state, ""))
        colour = {
            "done": TEXT_COLOR,
            "current": TEXT_STRONG_COLOR,
            "pending": TEXT_MUTED_COLOR,
        }[state]
        bold = " font-weight: bold;" if state == "current" else ""
        self.title.setStyleSheet(
            f"background: transparent; color: {colour}; font-size: 12px;{bold}"
        )
        self.setStyleSheet(
            "background: #2d3f5c; border-radius: 3px;" if state == "current" else ""
        )
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, state == "current")
        self.value.setText(value)


class _InsetView(QtWidgets.QWidget):
    """A large image canvas with a small one in its bottom-right corner.

    The inset is a canvas of its own, without a toolbar; a click on it emits
    ``swap_requested``. The host decides what each canvas shows."""

    swap_requested = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.canvas = FibsemImageCanvas()
        layout.addWidget(self.canvas)
        self.inset = FibsemImageCanvas(self)
        self.inset.set_toolbar_visible(False)
        self.inset.setStyleSheet(f"border: 1px solid {BORDER_COLOR};")
        self.inset.canvas_clicked.connect(lambda *_: self.swap_requested.emit())
        self.inset_label = _label("", 10, TEXT_MUTED_COLOR)
        self.inset_label.setParent(self)
        self.set_inset_visible(False)

    def set_inset_visible(self, visible: bool) -> None:
        self.inset.setVisible(visible)
        self.inset_label.setVisible(visible)
        self._place()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt naming
        super().resizeEvent(event)
        self._place()

    def _place(self) -> None:
        w = max(80, int(self.width() * INSET_FRACTION))
        h = max(60, int(w * 0.75))
        x, y = self.width() - w - 10, self.height() - h - 10
        self.inset.setGeometry(x, y, w, h)
        self.inset_label.setGeometry(x + 6, y - 16, w, 14)
        self.inset.raise_()
        self.inset_label.raise_()


class SemToFmDialog(QtWidgets.QDialog):
    """``calibration_saved`` carries the saved `DeviceCalibration`."""

    calibration_saved = Signal(object)

    def __init__(
        self, microscope, parent=None, configuration_path: Optional[str] = None
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Calibrate Fluorescence Microscope Travel")
        self.setModal(False)
        self.setMinimumSize(1100, 720)
        self.setStyleSheet(f"background: {SURFACE_COLOR}; color: {TEXT_COLOR};")
        self.microscope = microscope
        self.calibration = SemToFmCalibration(microscope, configuration_path)
        self._step = STEP_ROTATION
        self._lines: List[_Line] = []
        self._worker: Optional[FunctionWorker] = None
        # Cleared by the worker's finished signal: its thread can still be alive
        # when that slot runs, so is_alive() would leave the buttons off.
        self._running = False
        self._closed = False
        self._saved = False
        # The large image, and what took it, for a click to be read in.
        self._current_image = None
        self._current_view: Optional[BeamType] = BeamType.ELECTRON
        self._reference_image = None
        self._swapped = False
        # Moves made in other software: the round trip measured after one is
        # that move's error, not the calibration's.
        self._moved_by_hand: Dict[int, bool] = {}
        self._routes: Dict[tuple, List[str]] = {}
        self._build_ui()
        self._show_step(STEP_ROTATION)

    # -- layout ------------------------------------------------------------------

    def _build_ui(self) -> None:
        outer = QtWidgets.QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        side = QtWidgets.QWidget()
        side.setFixedWidth(220)
        side.setStyleSheet(f"background: {PANEL_COLOR};")
        self._side_layout = QtWidgets.QVBoxLayout(side)
        self._side_layout.setContentsMargins(10, 16, 10, 12)
        self._side_layout.setSpacing(2)
        outer.addWidget(side)

        divider = QtWidgets.QFrame()
        divider.setFrameShape(QtWidgets.QFrame.Shape.VLine)
        divider.setStyleSheet(f"color: {BORDER_COLOR};")
        outer.addWidget(divider)

        right = QtWidgets.QVBoxLayout()
        right.setContentsMargins(18, 16, 18, 14)
        right.setSpacing(10)
        self._title = _label("", 16, TEXT_STRONG_COLOR, bold=True)
        right.addWidget(self._title)

        # The images and the imaging panel, or the Check & save table.
        self._body = QtWidgets.QStackedWidget()
        right.addWidget(self._body, 1)

        self._body.addWidget(self._build_images_page())
        self._body.addWidget(self._build_save_page())

        self.hint_label = _label("", 11, TEXT_MUTED_COLOR, wrap=True)
        right.addWidget(self.hint_label)

        self._lines_box = QtWidgets.QVBoxLayout()
        self._lines_box.setSpacing(2)
        right.addLayout(self._lines_box)

        self.status_label = _label("", 12, TEXT_MUTED_COLOR, wrap=True)
        right.addWidget(self.status_label)

        line = QtWidgets.QFrame()
        line.setFrameShape(QtWidgets.QFrame.Shape.HLine)
        line.setStyleSheet(f"color: {BORDER_COLOR};")
        right.addWidget(line)

        right.addLayout(self._build_footer())
        outer.addLayout(right, 1)

        for button in self.findChildren(QtWidgets.QPushButton):
            button.setAutoDefault(False)

    def _build_images_page(self) -> QtWidgets.QWidget:
        """The reference and current images, and the imaging panels."""
        images_page = QtWidgets.QWidget()
        images = QtWidgets.QHBoxLayout(images_page)
        images.setContentsMargins(0, 0, 0, 0)
        images.setSpacing(10)
        self.reference_label = _label("Reference", 11, TEXT_MUTED_COLOR)
        self.reference_canvas = FibsemImageCanvas()
        self._reference_column = QtWidgets.QWidget()
        column = QtWidgets.QVBoxLayout(self._reference_column)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(self.reference_label)
        column.addWidget(self.reference_canvas, 1)
        self._reference_bars = self._info_bars(column)
        images.addWidget(self._reference_column, 1)

        self.current_label = _label("Current", 11, TEXT_MUTED_COLOR)
        self.current_view = _InsetView()
        self.current_canvas = self.current_view.canvas
        self.current_view.swap_requested.connect(self._swap)
        column = QtWidgets.QVBoxLayout()
        column.addWidget(self.current_label)
        column.addWidget(self.current_view, 1)
        self._current_bars = self._info_bars(column)
        images.addLayout(column, 1)

        self._panels = QtWidgets.QStackedWidget()
        self._panels.setFixedWidth(PANEL_WIDTH)
        self.sem_panel = self._build_beam_panel()
        self.fm_panel = self._build_fm_panel()
        self._panels.addWidget(self.sem_panel)
        self._panels.addWidget(self.fm_panel)
        images.addWidget(self._panels)

        self.current_canvas.canvas_clicked.connect(self._on_click)
        self.current_canvas.canvas_double_clicked.connect(self._on_double_click)
        # Where a click marked the point; modal, so it never takes the clicks.
        self.click_marker = PointOverlay(
            color="magenta",
            selected_color="magenta",
            marker="+",
            size=14,
            edge_width=1.2,
            add_on_right_click=False,
            removable=False,
            modal=True,
        )
        self.current_canvas.add_overlay(self.click_marker)

        return images_page

    def _build_save_page(self) -> QtWidgets.QWidget:
        """The Check & save page: the summary, the sites table, the problems."""
        save_page = QtWidgets.QWidget()
        save_layout = QtWidgets.QVBoxLayout(save_page)
        save_layout.setContentsMargins(0, 0, 0, 0)
        self.summary_label = _label("", 13, TEXT_STRONG_COLOR, wrap=True)
        save_layout.addWidget(self.summary_label)
        self.table = QtWidgets.QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Site", "Travel", "Return error"])
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.horizontalHeader().setDefaultAlignment(Qt.AlignmentFlag.AlignLeft)
        self.table.setColumnWidth(0, 140)
        self.table.setColumnWidth(1, 260)
        self.table.setEditTriggers(
            QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self.table.setSelectionMode(
            QtWidgets.QAbstractItemView.SelectionMode.NoSelection
        )
        self.table.setShowGrid(False)
        self.table.setStyleSheet(
            f"QTableWidget {{ background: transparent; border: none; }}"
            f"QHeaderView::section {{ background: transparent; color: {TEXT_MUTED_COLOR};"
            f" border: none; border-bottom: 1px solid {BORDER_COLOR}; padding: 4px; }}"
        )
        save_layout.addWidget(self.table, 1)
        self.problems_label = _label("", 12, ERROR_COLOR, wrap=True)
        save_layout.addWidget(self.problems_label)
        return save_page

    def _build_footer(self) -> QtWidgets.QHBoxLayout:
        """Cancel, Keep the current rotation centre, Check round trip, Save."""
        footer = QtWidgets.QHBoxLayout()
        self.button_cancel = QtWidgets.QPushButton("Cancel")
        self.button_cancel.setStyleSheet(stylesheets.SECONDARY_BUTTON_STYLESHEET)
        self.button_cancel.clicked.connect(self.reject)
        footer.addWidget(self.button_cancel)
        footer.addStretch()
        self.button_keep = QtWidgets.QPushButton("Keep the current rotation centre")
        self.button_keep.setFlat(True)
        self.button_keep.setStyleSheet(
            f"QPushButton {{ background: transparent; border: none; color: {ACCENT_COLOR};"
            " padding: 5px 4px; }"
            f"QPushButton:disabled {{ color: {TEXT_MUTED_COLOR}; }}"
        )
        self.button_keep.clicked.connect(lambda: self._show_step(STEP_BEAMS))
        footer.addWidget(self.button_keep)
        self.button_check = QtWidgets.QPushButton("Check round trip")
        self.button_check.setStyleSheet(stylesheets.SECONDARY_BUTTON_STYLESHEET)
        self.button_check.clicked.connect(self._check)
        footer.addWidget(self.button_check)
        self.button_save = QtWidgets.QPushButton("Save")
        self.button_save.setStyleSheet(stylesheets.PRIMARY_BUTTON_STYLESHEET)
        self.button_save.clicked.connect(self._save)
        footer.addWidget(self.button_save)
        return footer

    @staticmethod
    def _info_bars(column: QtWidgets.QVBoxLayout) -> Dict[str, QtWidgets.QWidget]:
        """The Microscope tab's metadata bars under a view, one per kind of image;
        the one for the image shown is visible."""

        bars = {}
        for kind in ("SEM", "FIB", "FM"):
            bar = ViewInfoBar(kind)
            bar.setVisible(False)
            column.addWidget(bar)
            bars[kind] = bar
        return bars

    def _show_info(self, canvas, image) -> None:
        bars = {
            id(self.reference_canvas): getattr(self, "_reference_bars", None),
            id(self.current_canvas): getattr(self, "_current_bars", None),
        }.get(id(canvas))
        if not bars:
            return
        try:
            info = image_fields(image)
        except Exception as e:  # noqa: BLE001 - metadata is a label, not a gate
            logger.debug(f"No image metadata to show: {e}")
            return
        for kind, bar in bars.items():
            bar.setVisible(kind == info.kind)
            if kind == info.kind:
                bar.set_image_fields(info)

    def _panel_frame(self, title: str) -> tuple:
        frame = QtWidgets.QFrame()
        frame.setObjectName("panel")
        frame.setStyleSheet(
            f"QFrame#panel {{ background: {PANEL_COLOR}; border: 1px solid {BORDER_COLOR};"
            " border-radius: 4px; }"
        )
        layout = QtWidgets.QVBoxLayout(frame)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)
        layout.addWidget(_label(title, 12, TEXT_STRONG_COLOR, bold=True))
        return frame, layout

    def _build_beam_panel(self) -> QtWidgets.QWidget:
        """Field of view, dwell and resolution, as the Microscope tab sets them, and
        Acquire Image. At the beams it acquires both, SEM and FIB."""

        frame, layout = self._panel_frame("Imaging")
        self.image_settings = ImageSettingsWidget(show_advanced=False)
        self.image_settings.set_show_advanced_button(False)
        self.image_settings.set_show_autocontrast(False)
        try:
            self.image_settings.use_beam(self.microscope, BeamType.ELECTRON)
            self.image_settings.update_from_settings(
                self.microscope.electron.image_settings()
            )
        except Exception as e:  # noqa: BLE001 - the defaults are a fair start
            logger.debug(f"Imaging settings not read: {e}")
        layout.addWidget(self.image_settings)
        self.button_acquire_beam = QtWidgets.QPushButton("Acquire Image")
        self.button_acquire_beam.setStyleSheet(stylesheets.PRIMARY_BUTTON_STYLESHEET)
        self.button_acquire_beam.clicked.connect(self._acquire_beams)
        layout.addWidget(self.button_acquire_beam)
        self.button_autocontrast = QtWidgets.QPushButton("Auto Contrast")
        self.button_autocontrast.setStyleSheet(stylesheets.SECONDARY_BUTTON_STYLESHEET)
        self.button_autocontrast.clicked.connect(self._autocontrast)
        layout.addWidget(self.button_autocontrast)
        layout.addStretch()
        layout.addWidget(
            _label(
                "The same controls as the Microscope tab.",
                11,
                TEXT_MUTED_COLOR,
                wrap=True,
            )
        )
        return frame

    def _build_fm_panel(self) -> QtWidgets.QWidget:
        """The Fluorescence tab's channel and objective controls, and Acquire Image."""
        frame, layout = self._panel_frame("Objective")
        fm = getattr(self.microscope, "fm", None)
        self.channel_widget = None
        self.objective_widget = None
        self._channel = None
        if fm is not None:
            try:
                self._channel = fm.default_channel()
                self.objective_widget = ObjectiveControlWidget(
                    fm, parent=frame, microscope=self.microscope
                )
                layout.addWidget(self.objective_widget)
                layout.addWidget(_label("Channel", 12, TEXT_STRONG_COLOR, bold=True))
                self.channel_widget = ChannelSettingsWidget(fm)
                self.channel_widget.set_channel(self._channel)
                layout.addWidget(self.channel_widget)
            except Exception as e:  # noqa: BLE001 - an FM without these controls
                logger.warning(f"FM controls not shown: {e}")
        self.button_acquire_fm = QtWidgets.QPushButton("Acquire Image")
        self.button_acquire_fm.setStyleSheet(stylesheets.PRIMARY_BUTTON_STYLESHEET)
        self.button_acquire_fm.clicked.connect(self._acquire_fm)
        layout.addWidget(self.button_acquire_fm)
        layout.addStretch()
        return frame

    # -- the side list -----------------------------------------------------------

    def _rebuild_side(self) -> None:
        """Rotation centre; the sites, the one in hand opened into its three parts;
        Check & save at the bottom."""
        layout = self._side_layout
        while layout.count():
            item = layout.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        self.side_rows: Dict[str, _SideRow] = {}

        def add(key: str, row: _SideRow, state: str, value: str = "") -> None:
            row.set_state(state, value)
            self.side_rows[key] = row
            layout.addWidget(row)

        step = self._step
        add(
            "rotation",
            _SideRow(STEP_TITLES[STEP_ROTATION]),
            "current" if step == STEP_ROTATION else "done",
        )

        header = QtWidgets.QHBoxLayout()
        header.setContentsMargins(8, 10, 8, 4)
        header.addWidget(_label("Sites", 11, TEXT_MUTED_COLOR, bold=True))
        header.addStretch()
        self.button_add_site = QtWidgets.QToolButton()
        self.button_add_site.setText("+")
        self.button_add_site.setToolTip("Add a site")
        self.button_add_site.setStyleSheet(
            f"QToolButton {{ background: #3a3f4b; color: {TEXT_STRONG_COLOR};"
            " border: none; border-radius: 3px; font-weight: bold;"
            " min-width: 18px; min-height: 18px; }"
            f"QToolButton:disabled {{ color: {TEXT_MUTED_COLOR}; background: transparent; }}"
        )
        self.button_add_site.clicked.connect(self._add_site)
        self.button_add_site.setEnabled(step == STEP_SAVE and self._can_add_site())
        header.addWidget(self.button_add_site)
        holder = QtWidgets.QWidget()
        holder.setLayout(header)
        layout.addWidget(holder)

        sites = self.calibration.sites
        in_hand = self._site_in_hand()
        count = max(
            len(sites),
            in_hand + 1 if step in (STEP_BEAMS, STEP_FM, STEP_RETURN) else 0,
            1,
        )
        for i in range(count):
            site = sites[i] if i < len(sites) else None
            complete = site is not None and site.residual is not None
            title = _site_title(i)
            if i == in_hand and step in (STEP_BEAMS, STEP_FM, STEP_RETURN):
                add(f"site-{i}", _SideRow(title), "done" if complete else "pending")
                parts = (
                    (STEP_BEAMS, self._coincidence_text(site)),
                    (STEP_FM, ""),
                    (STEP_RETURN, self._residual_text(site)),
                )
                for part, value in parts:
                    state = (
                        "current"
                        if part == step
                        else "done"
                        if part < step
                        else "pending"
                    )
                    add(
                        f"site-{i}-{STEP_TITLES[part]}",
                        _SideRow(STEP_TITLES[part], indent=14),
                        state,
                        value if state == "done" else "",
                    )
            else:
                add(
                    f"site-{i}",
                    _SideRow(title),
                    "done" if complete else "pending",
                    self._residual_text(site) if complete else "",
                )
        layout.addStretch()
        add(
            "save",
            _SideRow(STEP_TITLES[STEP_SAVE]),
            "current" if step == STEP_SAVE else "pending",
        )

    def _site_in_hand(self) -> int:
        """The site the Beams, FM and Return steps are about."""
        sites = self.calibration.sites
        if self._step == STEP_BEAMS:
            last = sites[-1] if sites else None
            if last is not None and last.fm is None:
                return len(sites) - 1
            return len(sites)
        return max(len(sites) - 1, 0)

    @staticmethod
    def _coincidence_text(site) -> str:
        if site is None:
            return ""
        dz = site.coincidence.get("dz")
        return "" if dz is None else f"coinc. {abs(dz) * 1e6:.1f} µm"

    @staticmethod
    def _residual_text(site) -> str:
        if site is None or site.residual is None:
            return ""
        dx, dy = site.residual
        text = f"{(dx * dx + dy * dy) ** 0.5 * 1e6:.1f} µm"
        return f"{text}, by hand" if site.returned_by_hand else text

    # -- the steps ---------------------------------------------------------------

    def _lines_for(self, step: int) -> List[_Line]:
        where = _site_title(self._site_in_hand()).lower()
        if step == STEP_ROTATION:
            return [
                _Line(
                    "centre", "Centre a mark near slot 1 in the SEM image", "confirm"
                ),
                _Line(
                    "turn",
                    "Turn to the FIB orientation, keeping the point under the beam",
                    "move",
                ),
                _Line("mark", "Click the same mark in the new SEM image", "confirm"),
            ]
        if step == STEP_BEAMS:
            return [
                _Line("beams", f"Centre {where} in both images", "confirm"),
                _Line("travel", "Travel to the FM and insert the objective", "move"),
            ]
        if step == STEP_FM:
            return [
                _Line("fm", "Centre the mark and focus with the objective", "confirm"),
                _Line("back", "Return to the beams by what this site measured", "move"),
            ]
        if step == STEP_RETURN:
            return [_Line("residual", "Click the mark in the SEM image", "confirm")]
        return []

    def _show_step(self, step: int) -> None:
        self._step = step
        self._lines = self._lines_for(step)
        self._title.setText(self._step_title(step))
        self._set_status("")
        self._body.setCurrentIndex(1 if step == STEP_SAVE else 0)
        self._panels.setCurrentWidget(
            self.fm_panel if step == STEP_FM else self.sem_panel
        )
        self._reference_column.setVisible(step not in INSET_STEPS)
        self._swapped = False
        self.current_view.set_inset_visible(self._inset()[0] is not None)
        self.button_keep.setVisible(step == STEP_ROTATION)
        self.button_check.setVisible(step == STEP_SAVE)
        self.button_save.setVisible(step == STEP_SAVE)
        self.hint_label.setText(self._hint(step))
        if step == STEP_SAVE:
            self._show_summary()
        if step in INSET_STEPS:
            self._draw_inset()
        self._rebuild_side()
        self._rebuild_lines()
        if step == STEP_BEAMS:
            # Fresh images of both beams to centre the site in.
            self._acquire_beams()

    def _step_title(self, step: int) -> str:
        if step in (STEP_BEAMS, STEP_FM, STEP_RETURN):
            where = {
                STEP_BEAMS: "at the beams",
                STEP_FM: "at the FM",
                STEP_RETURN: "back at the beams",
            }[step]
            return f"{_site_title(self._site_in_hand())} {where}"
        return STEP_TITLES[step]

    def _hint(self, step: int) -> str:
        moves = "Double-click to centre; Alt + double-click for a vertical move."
        if step == STEP_ROTATION:
            return f"SEM at the beams. {moves}"
        if step == STEP_BEAMS:
            text = f"SEM on the left, FIB on the right. {moves} {self._fm_pose_text()}"
            if self._site_in_hand() > 0:
                if self._sites_needed() > 1:
                    text += " This site must be at least 3 mm from slot 1 in y."
            return text
        if step == STEP_FM:
            return "Double-click to centre the mark. The SEM image of the site is in the corner; click it to swap."
        if step == STEP_RETURN:
            if self._moved_by_hand.get(self._site_in_hand()):
                return (
                    "The return was made by hand, so what is measured here is that "
                    "move's error, not the calibration's."
                )
            return "The SEM image from before the round trip is on the left."
        return ""

    def _rebuild_lines(self) -> None:
        while self._lines_box.count():
            item = self._lines_box.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        self.line_buttons: Dict[str, Dict[str, QtWidgets.QPushButton]] = {}
        current = self._current_line()
        for n, line in enumerate(self._lines, start=1):
            row = QtWidgets.QWidget()
            layout = QtWidgets.QHBoxLayout(row)
            layout.setContentsMargins(0, 3, 0, 3)
            layout.setSpacing(10)
            is_current = line is current
            number = QtWidgets.QLabel("✓" if line.done else str(n))
            number.setFixedSize(18, 18)
            number.setAlignment(Qt.AlignmentFlag.AlignCenter)
            if line.done:
                style = f"background: {OK_COLOR}; color: white; border-radius: 9px;"
            elif is_current:
                style = (
                    f"background: {PRIMARY_COLOR}; color: white; border-radius: 9px;"
                )
            else:
                style = (
                    f"background: transparent; color: {TEXT_MUTED_COLOR};"
                    f" border: 1px solid {BORDER_COLOR}; border-radius: 9px;"
                )
            number.setStyleSheet(style + " font-size: 10px;")
            layout.addWidget(number)
            colour = (
                TEXT_STRONG_COLOR
                if is_current
                else TEXT_COLOR
                if line.done
                else TEXT_MUTED_COLOR
            )
            text = QtWidgets.QVBoxLayout()
            text.setSpacing(1)
            text.addWidget(_label(line.text, 12, colour))
            if line.kind == "move" and is_current:
                # Where the move ends, read before Move is pressed.
                route = self._route(line.key)
                if route:
                    detail = _label("\n".join(route), 11, TEXT_MUTED_COLOR, wrap=True)
                    detail.setObjectName(f"route-{line.key}")
                    text.addWidget(detail)
            layout.addLayout(text, 1)
            layout.addWidget(_label(line.value, 11, TEXT_MUTED_COLOR))
            buttons = {}
            names = [CONFIRM] if line.kind == "confirm" else [MOVED, MOVE]
            for name in names:
                button = QtWidgets.QPushButton(name)
                button.setAutoDefault(False)
                primary = is_current and name != MOVED
                button.setStyleSheet(
                    stylesheets.PRIMARY_BUTTON_STYLESHEET
                    if primary
                    else stylesheets.SECONDARY_BUTTON_STYLESHEET
                )
                button.clicked.connect(self._handler(line, name))
                layout.addWidget(button)
                buttons[name] = button
            self.line_buttons[line.key] = buttons
            self._lines_box.addWidget(row)
        self._set_buttons(not self._busy())

    def _current_line(self) -> Optional[_Line]:
        return next((line for line in self._lines if not line.done), None)

    def _line(self, key: str) -> _Line:
        return next(line for line in self._lines if line.key == key)

    def _handler(self, line: _Line, name: str) -> Callable[[], None]:
        handlers = {
            ("centre", CONFIRM): self._capture_rotation_reference,
            ("turn", MOVE): lambda: self._move("turn", by_hand=False),
            ("turn", MOVED): lambda: self._move("turn", by_hand=True),
            ("mark", CONFIRM): self._apply_rotation_centre,
            ("beams", CONFIRM): self._capture_beams,
            ("travel", MOVE): lambda: self._move("travel", by_hand=False),
            ("travel", MOVED): lambda: self._move("travel", by_hand=True),
            ("fm", CONFIRM): self._capture_fm,
            ("back", MOVE): lambda: self._move("back", by_hand=False),
            ("back", MOVED): lambda: self._move("back", by_hand=True),
            ("residual", CONFIRM): self._confirm_residual,
        }
        return handlers[(line.key, name)]

    def _complete(self, key: str, value: str = "") -> None:
        """Tick a line; when it was the last, go on to the next part."""
        line = self._line(key)
        line.done = True
        line.value = value
        if self._current_line() is None:
            self._show_step(self._next_step())
        else:
            self._rebuild_lines()
            self._rebuild_side()

    def _next_step(self) -> int:
        step = self._step
        if step == STEP_ROTATION:
            return STEP_BEAMS
        if step == STEP_BEAMS:
            return STEP_FM
        if step == STEP_FM:
            return STEP_RETURN
        if step == STEP_RETURN:
            done = [
                site for site in self.calibration.sites if site.residual is not None
            ]
            return STEP_SAVE if len(done) >= self._sites_needed() else STEP_BEAMS
        return STEP_SAVE

    def _add_site(self) -> None:
        if self._can_add_site():
            self._show_step(STEP_BEAMS)

    # -- what the buttons do -----------------------------------------------------

    def _capture_rotation_reference(self) -> None:
        def done(_) -> None:
            self._reference_image = self._current_image
            self._show_on(
                self.reference_canvas,
                self._current_image,
                "SEM, centred",
                self.reference_label,
            )
            self._complete("centre")

        self._run(self.calibration.capture_rotation_reference, done)

    def _apply_rotation_centre(self) -> None:
        try:
            correction = self.calibration.apply_rotation_centre()
        except ValueError as e:
            self._set_status(str(e), ERROR_COLOR)
            return
        self._complete(
            "mark", f"{correction[0] * 1e6:.1f}, {correction[1] * 1e6:.1f} µm"
        )

    def _capture_beams(self) -> None:
        self._set_status("Measuring the coincidence…")

        def done(site) -> None:
            self._reference_image = self._sem_at_beams
            self._complete("beams", self._coincidence_text(site))
            self._set_status(
                f"Recorded {_site_title(len(self.calibration.sites) - 1).lower()} at the beams.",
                OK_COLOR,
            )

        self._run(self.calibration.capture_beams, done)

    def _capture_fm(self) -> None:
        self._run(self.calibration.capture_fm, lambda site: self._complete("fm"))

    def _confirm_residual(self) -> None:
        site = self.calibration.sites[-1] if self.calibration.sites else None
        if site is None or site.residual is None:
            self._set_status("Click the mark in the SEM image first.", ERROR_COLOR)
            return
        self._complete("residual", self._residual_text(site))

    # The moves: what each does, what it asks first, and where the stage must
    # be for a move made elsewhere to count.
    _MOVE_QUESTIONS = {
        "turn": "Turn the stage to the FIB orientation at the beams?",
        "travel": "Retract the objective, travel to the FM and insert the objective?",
        "back": "Retract the objective and travel back to the beams?",
    }

    def _confirm_move(self, text: str) -> bool:
        """Ask before the stage moves. Replaced in tests."""
        box = QtWidgets.QMessageBox(self)
        box.setWindowTitle("Move the stage")
        box.setText(text)
        move = box.addButton("Move", QtWidgets.QMessageBox.ButtonRole.AcceptRole)
        box.addButton("Cancel", QtWidgets.QMessageBox.ButtonRole.RejectRole)
        box.exec()
        return box.clickedButton() is move

    def _where_refused(self, key: str) -> Optional[str]:
        """Why the stage is not where *key*'s move ends, or None."""
        movement = self.microscope.stage_movement
        device = movement.current_device()
        if key == "turn":
            if device != BEAMS_STAGE_DEVICE or movement.stage_orientation() != "FIB":
                return "The stage is not at the FIB orientation at the beams."
        elif key == "travel":
            if device != "FM":
                return "The stage is not at the FM."
        elif key == "back":
            if device != BEAMS_STAGE_DEVICE:
                return "The stage is not at the beams."
        return None

    def _move(self, key: str, by_hand: bool) -> None:
        if self._busy():
            return
        if by_hand:
            refused = self._where_refused(key)
            if refused:
                self._set_status(refused, ERROR_COLOR)
                return
            move = None
        else:
            route = self._route(key, fresh=True)
            question = self._MOVE_QUESTIONS[key]
            if route:
                question += "\n\n" + "\n".join(
                    f"{n}. {step}" for n, step in enumerate(route, 1)
                )
            if not self._confirm_move(question):
                return
            move = {
                "turn": lambda: self.calibration.turn("FIB"),
                "travel": self.calibration.travel_to_fm,
                "back": self.calibration.return_to_beams,
            }[key]
        if key == "back":
            self._moved_by_hand[self._site_in_hand()] = by_hand
            if self.calibration.sites:
                self.calibration.sites[-1].returned_by_hand = by_hand
        fm = key == "travel"

        def move_and_image():
            if move is not None:
                move()
            if fm:
                return self.microscope.fm.acquire_image(self._channel)
            return self.microscope.imaging.acquire(
                image_settings=self._image_settings(BeamType.ELECTRON)
            )

        def done(image) -> None:
            if key == "back":
                self._reference_image = self._sem_at_beams_of_site()
            self._show_current(
                image, FM_VIEW if fm else BeamType.ELECTRON, "FM" if fm else "SEM"
            )
            if key == "back":
                self._show_on(
                    self.reference_canvas,
                    self._reference_image,
                    "SEM, before the round trip",
                    self.reference_label,
                )
            if key == "turn":
                self._show_on(
                    self.reference_canvas,
                    self._reference_image,
                    "SEM, centred",
                    self.reference_label,
                )
                self.current_label.setText("SEM, after the half turn")
            self._complete(key, "by hand" if by_hand else "")

        self._run(move_and_image, done)

    def _save(self) -> None:
        try:
            calibration = self.calibration.save()
        except ValueError as e:
            self._set_status(str(e), ERROR_COLOR)
            return
        self._saved = True
        self.button_cancel.setText("Close")
        self._set_status("Saved. Travel to the FM is on.", OK_COLOR)
        self._set_buttons(True)
        self.calibration_saved.emit(calibration)

    def _check(self) -> None:
        if not self._confirm_move(
            "Travel to the FM and back to the beams in SEM, by the saved calibration?"
        ):
            return

        def round_trip():
            self.calibration.check()
            return self.microscope.imaging.acquire(
                image_settings=self._image_settings(BeamType.ELECTRON)
            )

        def done(image) -> None:
            self._body.setCurrentIndex(0)
            self._show_current(image, BeamType.ELECTRON, "SEM, after the round trip")
            self._set_status("Back at the beams in SEM: is the mark centred?")

        self._run(round_trip, done)

    # -- images and clicks -------------------------------------------------------

    def _image_settings(self, beam_type: BeamType):
        settings = self.image_settings.get_settings()
        settings = type(settings).from_dict(settings.to_dict())
        settings.beam_type = beam_type
        settings.save = False
        return settings

    def _acquire_beams(self) -> None:
        """SEM at the rotation centre and the return; SEM and FIB at the beams."""
        if self._step == STEP_BEAMS:
            both = self._both_beams

            self._run(both, self._show_beams)
            return
        self._run(
            lambda: self.microscope.imaging.acquire(
                image_settings=self._image_settings(BeamType.ELECTRON)
            ),
            lambda image: self._show_current(image, BeamType.ELECTRON, "SEM"),
        )

    def _autocontrast(self) -> None:
        beams = (
            [BeamType.ELECTRON, BeamType.ION]
            if self._step == STEP_BEAMS
            else [BeamType.ELECTRON]
        )

        def run() -> None:
            for beam in beams:
                self.microscope.imaging.autocontrast(beam)

        self._run(run, lambda _: self._acquire_beams())

    def _acquire_fm(self) -> None:
        self._run(
            lambda: self.microscope.fm.acquire_image(self._channel),
            lambda image: self._show_current(image, FM_VIEW, "FM"),
        )

    _sem_at_beams = None

    def _both_beams(self):
        sem = self.microscope.imaging.acquire(
            image_settings=self._image_settings(BeamType.ELECTRON)
        )
        fib = self.microscope.imaging.acquire(
            image_settings=self._image_settings(BeamType.ION)
        )
        return sem, fib

    def _show_beams(self, images) -> None:
        """At the beams: FIB large, SEM in the corner (or swapped)."""
        sem, fib = images
        self._sem_at_beams = sem
        self._show_current(fib, BeamType.ION, "FIB")

    def _sem_at_beams_of_site(self):
        return self._sem_at_beams

    def _show_current(self, image, view: Optional[BeamType], name: str) -> None:
        self._current_image, self._current_view = image, view
        self.click_marker.clear_points()
        if self._step in INSET_STEPS:
            self._draw_inset()
        else:
            self._show_on(self.current_canvas, image, name, self.current_label)

    def _inset(self) -> tuple:
        """The corner image: (image, view, live). Live means it is where the stage
        is now, so a click on it, once swapped large, counts. At the beams it is
        the SEM image beside the FIB one; at the FM, the site's SEM image from the
        beams, a picture of where it was, not live."""
        if self._step == STEP_BEAMS:
            return self._sem_at_beams, BeamType.ELECTRON, True
        if self._step == STEP_FM:
            return self._reference_image, BeamType.ELECTRON, False
        return None, None, False

    def _big(self) -> tuple:
        """The large image: (image, view, live)."""
        if self._swapped:
            return self._inset()
        return self._current_image, self._current_view, True

    @staticmethod
    def _view_name(view: Optional[BeamType]) -> str:
        if view is FM_VIEW:
            return "FM"
        return "SEM" if view is BeamType.ELECTRON else "FIB"

    def _draw_inset(self) -> None:
        """One image large and the other in its corner; a click on the corner swaps."""
        inset, inset_view, _ = self._inset()
        big, big_view = self._current_image, self._current_view
        small, small_view = inset, inset_view
        if self._swapped:
            big, big_view, small, small_view = small, small_view, big, big_view
        if big is not None:
            self._show_on(
                self.current_canvas, big, self._view_name(big_view), self.current_label
            )
        if small is not None:
            self._show_on(self.current_view.inset, small, "", None)
            self.current_view.inset_label.setText(self._view_name(small_view))
        self.current_view.set_inset_visible(small is not None)

    def _swap(self) -> None:
        if self._step not in INSET_STEPS or self._inset()[0] is None:
            return
        if self._current_image is None:
            return
        self._swapped = not self._swapped
        self.click_marker.clear_points()
        self._draw_inset()

    def _show_on(
        self, canvas, image, name: str, label: Optional[QtWidgets.QLabel]
    ) -> None:
        if image is None:
            return
        try:
            canvas.set_array(image.data, pixel_size=self._pixel_size(image))
        except Exception as e:  # noqa: BLE001 - an image that won't draw
            logger.warning(f"Could not show the {name} image: {e}")
            return
        self._show_info(canvas, image)
        if label is not None and name:
            label.setText(name)

    @staticmethod
    def _pixel_size(image) -> Optional[float]:
        if isinstance(image, FluorescenceImage):
            return image.metadata.pixel_size_x
        pixel_size = getattr(image.metadata, "pixel_size", None)
        if pixel_size is None:
            return None
        return getattr(pixel_size, "x", pixel_size)

    def _clicked_offset(self, x: float, y: float) -> Optional[Point]:
        """A click on the large image, in metres from its centre, +y up."""
        image, _, live = self._big()
        pixel_size = None if image is None else self._pixel_size(image)
        if pixel_size is None or not live:
            return None
        h, w = image.data.shape[:2]
        if not (0 <= x < w and 0 <= y < h):
            return None
        return conversions.image_to_microscope_image_coordinates(
            coord=Point(x=x, y=y), image=image.data, pixelsize=pixel_size
        )

    def _on_click(self, x: float, y: float, modifiers) -> None:
        """A click marks the point the step asks for; nothing moves."""
        point = self._clicked_offset(x, y)
        if point is None or self._busy():
            return
        view = self._big()[1]
        try:
            marks = self._step in (STEP_ROTATION, STEP_RETURN, STEP_SAVE)
            if marks and view is not None:
                self.click_marker.set_points([(x, y)])
            if (
                self._step == STEP_ROTATION
                and view is BeamType.ELECTRON
                and self._line("turn").done
            ):
                centre = self.calibration.measure_rotation_centre(point.x, point.y)
                correction = self.calibration.rotation_centre_correction()
                self._set_status(
                    f"Rotation centre {centre[0] * 1e3:.4f}, {centre[1] * 1e3:.4f} mm; "
                    f"correction {correction[0] * 1e6:.1f}, {correction[1] * 1e6:.1f} µm."
                )
            elif self._step in (STEP_RETURN, STEP_SAVE) and view:
                residual = self.calibration.record_residual(point.x, point.y, view)
                self._set_status(
                    f"Return error {residual[0] * 1e6:.1f}, {residual[1] * 1e6:.1f} µm."
                )
        except ValueError as e:
            self._set_status(str(e), ERROR_COLOR)
        self._set_buttons(not self._busy())

    def _on_double_click(self, x: float, y: float, modifiers) -> None:
        """Double-click is a stable move, Alt + double-click a vertical move, as on
        the Microscope tab; on an FM image, an FM stable move."""
        point = self._clicked_offset(x, y)
        if point is None or self._busy():
            return
        movement = self.microscope.stage_movement
        view = self._big()[1]
        if view is FM_VIEW:
            move = lambda: movement.fm_stable_move(dx=point.x, dy=point.y)  # noqa: E731
            again = lambda: self.microscope.fm.acquire_image(self._channel)  # noqa: E731
        elif "Alt" in modifiers:
            dx = point.x if view is BeamType.ION else 0.0
            move = lambda: movement.vertical_move(dy=point.y, dx=dx, beam_type=view)  # noqa: E731
            again = lambda: self.microscope.imaging.acquire(
                image_settings=self._image_settings(view)
            )  # noqa: E731
        else:
            move = lambda: movement.stable_move(dx=point.x, dy=point.y, beam_type=view)  # noqa: E731
            again = lambda: self.microscope.imaging.acquire(
                image_settings=self._image_settings(view)
            )  # noqa: E731

        def move_and_image():
            move()
            return again()

        if self._step == STEP_BEAMS:
            # Both images move with the stage: take both again.
            def move_and_both():
                move()
                return self._both_beams()

            self._run(move_and_both, self._show_beams)
            return
        name = self._view_name(view)
        self._run(move_and_image, lambda image: self._show_current(image, view, name))

    # -- plumbing ----------------------------------------------------------------

    def _route(self, key: str, fresh: bool = False) -> List[str]:
        """Where the move *key* ends, planned once per step and site rather than
        at every redraw; *fresh* plans again, as Move does before it asks."""
        cache_key = (key, self._step, len(self.calibration.sites))
        if fresh or cache_key not in self._routes:
            self._routes = {cache_key: self.calibration.plan(key)}
        return self._routes[cache_key]

    def _busy(self) -> bool:
        return self._running

    def _run(self, func, on_done) -> None:
        """Run one step off the GUI thread, with the buttons off until it ends."""
        if self._busy():
            return
        self._running = True
        self._set_buttons(False)
        self._worker = FunctionWorker(func)
        self._worker.returned.connect(lambda result: self._done(on_done, result))
        self._worker.errored.connect(self._failed)
        self._worker.finished.connect(self._finished)
        self._worker.start(
            control=control_of(self.microscope),
            action="calibrate Fluorescence Microscope Travel",
        )

    def _finished(self) -> None:
        self._running = False
        self._routes = {}  # the stage has moved: plan again
        self._set_buttons(True)

    def _done(self, on_done, result) -> None:
        if self._closed:
            return
        on_done(result)

    def _failed(self, error) -> None:
        if not self._closed:
            self._set_status(str(error), ERROR_COLOR)

    def _set_buttons(self, enabled: bool) -> None:
        """Only the line in hand takes a click; the rest wait their turn."""
        if self._closed:
            return
        current = self._current_line()
        for key, buttons in getattr(self, "line_buttons", {}).items():
            line = self._line(key)
            for button in buttons.values():
                ok = enabled and line is current
                if ok and key == "mark":
                    ok = self.calibration.rotation_centre is not None
                if ok and key == "residual":
                    sites = self.calibration.sites
                    ok = bool(sites) and sites[-1].residual is not None
                button.setEnabled(ok)
        for button in (
            self.button_acquire_beam,
            self.button_autocontrast,
            self.button_acquire_fm,
            self.button_cancel,
        ):
            button.setEnabled(enabled)
        # Until Apply, the rotation centre is still the one there was.
        self.button_keep.setEnabled(enabled)
        if self._step == STEP_SAVE:
            summary = self.calibration.summary()
            self.button_save.setEnabled(
                enabled and not self._saved and summary["can_save"]
            )
            self.button_check.setEnabled(enabled and self._saved)
        if hasattr(self, "button_add_site"):
            self.button_add_site.setEnabled(
                enabled and self._step == STEP_SAVE and self._can_add_site()
            )

    def _set_status(self, text: str, colour: str = TEXT_MUTED_COLOR) -> None:
        self.status_label.setText(text)
        self.status_label.setStyleSheet(
            f"background: transparent; color: {colour}; font-size: 12px;"
        )

    def _sites_needed(self) -> int:
        try:
            return self.calibration.sites_needed()
        except CalibrationRefused:
            return SITES

    def _can_add_site(self) -> bool:
        return not self._saved and len(self.calibration.sites) < SITES

    def _fm_pose_text(self) -> str:
        try:
            dr, dt = self.calibration.fm_pose_difference()
        except ValueError as e:
            return str(e)
        if abs(dr) < 0.05 and abs(dt) < 0.05:
            return ""
        return (
            f"The FM's pose is {dr:+.1f}° from FIB's in rotation and {dt:+.1f}° in "
            "tilt: re-pose by that much before confirming."
        )

    def _show_summary(self) -> None:
        summary = self.calibration.summary()
        if summary["travel"] is not None:
            travel = (
                f"Travel {summary['travel']['x'] * 1e3:.4f}, "
                f"{summary['travel']['y'] * 1e3:.4f} mm"
            )
            done = len([s for s in summary["sites"] if s["travel"] is not None])
            self.summary_label.setText(
                f"{travel} · spread {summary['spread'] * 1e6:.1f} µm across {done} sites"
                if summary["checked"]
                else f"{travel}, from one site"
            )
        else:
            self.summary_label.setText("No site is measured yet.")
        self.table.setRowCount(len(summary["sites"]))
        for row, site in enumerate(summary["sites"]):
            travel, residual = site["travel"], site["residual"]
            cells = [
                _site_title(row),
                "–"
                if travel is None
                else f"{travel['x'] * 1e3:.4f}, {travel['y'] * 1e3:.4f} mm",
                "by hand, not recorded"
                if site.get("returned_by_hand")
                else "–"
                if residual is None
                else f"{residual[0] * 1e6:.1f}, {residual[1] * 1e6:.1f} µm",
            ]
            for column, text in enumerate(cells):
                self.table.setItem(row, column, QtWidgets.QTableWidgetItem(text))
        self.problems_label.setText("\n".join(summary["problems"]))

    def accept(self) -> None:
        if not self._saved:
            self.calibration.restore()
        super().accept()

    def _refuse_close_while_busy(self) -> bool:
        """A step is running: closing now would put back the rotation centre under
        a moving stage. Wait for it instead."""
        if not self._busy():
            return False
        self._set_status("Wait for the stage to stop before closing.", WARN_COLOR)
        return True

    def reject(self) -> None:
        if self._refuse_close_while_busy():
            return
        if not self._saved:
            self.calibration.restore()
        self._cleanup()
        super().reject()

    def _cleanup(self) -> None:
        if self.objective_widget is not None:
            try:
                self.objective_widget.cleanup()
            except Exception as e:  # noqa: BLE001 - closing regardless
                logger.debug(f"Objective panel cleanup: {e}")

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt naming
        if self._refuse_close_while_busy():
            event.ignore()
            return
        self._closed = True
        if not self._saved:
            self.calibration.restore()
        self._cleanup()
        super().closeEvent(event)


__all__ = ["SemToFmDialog", "CONFIRM", "MOVE", "MOVED"]
