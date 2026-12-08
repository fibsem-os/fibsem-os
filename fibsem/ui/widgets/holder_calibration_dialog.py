"""Calibration of a sample holder's slot positions, on one page.

A slot position captured at any orientation other than the calibration one keeps
its x/y/z but would be re-expressed with that orientation's r/t -- silently wrong.
So this dialog reads x/y/z from the stage and stamps r/t from the calibration
orientation, and refuses to set a grid centre anywhere else.

The page lists every slot with its positions under it: the grid centre, and on an
instrument whose GIS has no fixed deposition position, where the GIS deposits on
that grid (captured as the stage is, its own height and tilt included, so at any
orientation). Each position has Set (from the stage) and Move (there, after a
confirmation). Problems -- outside the stage limits, two slots closer than a grid
-- show under the position they are about. Only what was set is saved; Cancel
leaves the holder exactly as it was.

Non-modal on purpose: the operator drives the stage from the Microscope tab while
this sits beside it. The live position comes from the stage device's
``position.changed`` signal; nothing here polls the hardware.
"""

from __future__ import annotations

import copy
import logging
import math
import os
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Tuple

from qtpy import QtWidgets
from qtpy.QtCore import Signal

from fibsem import utils
from fibsem.structures.settings import (
    GIS_DEPOSITION_POSITION,
    GRID_RADIUS,
    FibsemStagePosition,
    SampleHolder,
    SlotCalibration,
)
from fibsem.theme.tokens import (
    BORDER_COLOR,
    ERROR_COLOR,
    OK_COLOR,
    PANEL_COLOR,
    SURFACE_COLOR,
    TEXT_COLOR,
    TEXT_MUTED_COLOR,
    TEXT_STRONG_COLOR,
    WARN_COLOR,
)
from fibsem.ui import stylesheets
from fibsem.ui.control import control_of
from fibsem.ui.qt.threading import FunctionWorker
from fibsem.ui.utils import install_wheel_blocker_recursive
from fibsem.ui.widgets.custom_widgets import ValueSpinBox
from fibsem.util import wording
from fibsem.util.timestamps import now
from fibsem.workflows.grid.coating import needs_registered_position

logger = logging.getLogger(__name__)

# Slot positions are stored at this orientation; every other pose is derived from
# them by the stable-move projection, which is what the startup stamping of the
# holder has always assumed. Now it is written down, and enforced.
CALIBRATION_ORIENTATION = "SEM"

# Two slots whose captured centres are closer than this cannot both be right.
MIN_SLOT_SEPARATION = 2 * GRID_RADIUS

# The kinds of position a slot has, in the order they are listed under it.
CENTRE = "centre"
GIS = "gis"
KIND_TITLES = {CENTRE: "Grid Centre", GIS: "GIS"}

# How tall the slot list grows before it scrolls, in pixels.
MAX_LIST_HEIGHT = 480


def fibsem_version() -> str:
    try:
        from fibsem import __version__

        return str(__version__)
    except Exception:  # noqa: BLE001 - provenance, not a dependency
        return "unknown"


def _label(
    text: str,
    size: int = 12,
    color: str = TEXT_COLOR,
    bold: bool = False,
    wrap: bool = False,
) -> QtWidgets.QLabel:
    label = QtWidgets.QLabel(text)
    label.setWordWrap(wrap)
    _style(label, color, size, bold)
    return label


def _style(
    label: QtWidgets.QLabel, color: str, size: int = 12, bold: bool = False
) -> None:
    label.setStyleSheet(
        f"background: transparent; color: {color}; font-size: {size}px;"
        f"{' font-weight: bold;' if bold else ''}"
    )


def _mm(position: FibsemStagePosition) -> str:
    """x, y, z in mm: the short form the list shows."""
    values = [getattr(position, axis, None) for axis in ("x", "y", "z")]
    return ", ".join("—" if v is None else f"{v * 1e3:.2f}" for v in values) + " mm"


def _angles(position: FibsemStagePosition) -> str:
    """Rotation and tilt in degrees: a GIS position is saved at any orientation,
    so the list shows both."""
    return ", ".join(
        f"{label} {'—' if value is None else wording.degrees(value)}"
        for label, value in (("r", position.r), ("t", position.t))
    )


class _RailRow(QtWidgets.QLabel):
    """One step in a guided dialog's left-hand rail: pending, current, or done."""

    def __init__(self, title: str, parent=None) -> None:
        super().__init__(title, parent)
        self.setContentsMargins(10, 6, 10, 6)
        self.set_state("pending")

    def set_state(self, state: str) -> None:
        colour = {
            "done": OK_COLOR,
            "current": TEXT_STRONG_COLOR,
            "pending": TEXT_MUTED_COLOR,
        }[state]
        background = "#2d3f5c" if state == "current" else "transparent"
        self.setStyleSheet(
            f"background: {background}; color: {colour}; border-radius: 3px;"
            f" font-size: 12px;{' font-weight: bold;' if state == 'current' else ''}"
        )


@dataclass
class _PositionLine:
    """The widgets of one position under a slot."""

    value: QtWidgets.QLabel
    tag: QtWidgets.QLabel
    note: QtWidgets.QLabel
    button_set: QtWidgets.QPushButton
    button_move: QtWidgets.QPushButton


class HolderCalibrationDialog(QtWidgets.QDialog):
    """Set every slot's positions from the stage, on one page, then save.

    ``holder_saved`` carries the holder after the configuration file is written.
    The holder is saved into the microscope configuration -- `calibration.holders`,
    selected as `calibration.active_holder` -- so it is part of what every experiment
    keeps a copy of, and the next connect uses it rather than `sample-holder.yaml`.
    The holder object is the live one; its slots are only modified on Save, so
    Cancel leaves it exactly as it was.
    """

    holder_saved = Signal(object)  # SampleHolder
    # The microscope's position signal is a psygnal, emitted on whichever thread
    # moved the stage. This Qt signal is the hop onto the GUI thread.
    _stage_moved = Signal(object)  # FibsemStagePosition

    def __init__(
        self,
        microscope,
        holder: SampleHolder,
        parent=None,
        configuration_path: Optional[str] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Sample Holder")
        self.setModal(False)
        self.setMinimumWidth(560)
        self.setStyleSheet(f"background: {SURFACE_COLOR}; color: {TEXT_COLOR};")

        self._microscope = microscope
        self._holder = holder
        # A built-in shuttle's holder is the autoloader's one working slot: its name
        # and capacity are not the operator's to change, and its position is where
        # a loaded grid sits, height included. Asked of the service that
        # built the holder, not read from its name.
        sample_handling = getattr(microscope, "sample_handling", None)
        self._builtin = (
            sample_handling is not None
            and sample_handling.holder is holder
            and bool(getattr(sample_handling, "holder_is_builtin", False))
        )
        # The configuration the microscope was connected with; tests point it
        # elsewhere. None when the session was not started from a file.
        self._configuration_path: Optional[str] = configuration_path or getattr(
            microscope, "configuration_path", None
        )
        # The working set: set this session, applied to the holder on Save.
        self._captured: Dict[str, FibsemStagePosition] = {}
        # Where the GIS deposits on each slot's grid, on an instrument whose GIS
        # has no fixed deposition position: GIS Deposition refuses a slot without one.
        self._gis = not self._builtin and needs_registered_position(microscope)
        self._captured_gis: Dict[str, FibsemStagePosition] = {}
        self._capacity = max(1, int(holder.capacity))
        self._lines: Dict[Tuple[str, str], _PositionLine] = {}
        self._at_calibration = False
        self._worker: Optional[FunctionWorker] = None
        self._closed = False

        self._build_ui()
        self._rebuild_slots()
        try:
            self._on_stage_moved(self._microscope.stage.position.get_value())
        except Exception as e:  # noqa: BLE001 - shown as a dash until it moves
            logger.debug(f"Could not read the stage position: {e}")

        self._stage_moved.connect(self._on_stage_moved)
        try:
            microscope.stage.position.changed.connect(self._stage_moved.emit)
        except Exception as e:  # noqa: BLE001 - a microscope without a stage
            logger.debug(f"No stage position signal to subscribe to: {e}")

    # -- what the page lists ---------------------------------------------------

    @property
    def slot_names(self) -> List[str]:
        if self._builtin:  # the shuttle's slot has a name of its own
            return [
                slot.name
                for slot in sorted(self._holder.slots.values(), key=lambda s: s.index)
            ]
        return [f"Slot-{i + 1:02d}" for i in range(self._capacity)]

    @property
    def kinds(self) -> List[str]:
        return [CENTRE, GIS] if self._gis else [CENTRE]

    def line(self, slot: str, kind: str = CENTRE) -> _PositionLine:
        return self._lines[(slot, kind)]

    # -- layout ----------------------------------------------------------------

    def _build_ui(self) -> None:
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 14)
        layout.setSpacing(10)

        layout.addWidget(_label("Sample Holder", 16, TEXT_STRONG_COLOR, bold=True))

        layout.addLayout(self._build_holder_row())

        stage_row = QtWidgets.QHBoxLayout()
        stage_row.setSpacing(8)
        stage_row.addWidget(_label("Stage", 12, TEXT_MUTED_COLOR))
        self.live_position = _label("—", 12, TEXT_STRONG_COLOR, bold=True)
        stage_row.addWidget(self.live_position)
        self.orientation_label = _label("", 12, TEXT_MUTED_COLOR)
        stage_row.addWidget(self.orientation_label)
        stage_row.addStretch()
        layout.addLayout(stage_row)

        self._build_orientation_warning()
        layout.addWidget(self.orientation_warning)

        if self._builtin:
            layout.addWidget(
                _label(
                    "With a grid loaded, centre it under the electron beam with the "
                    "beams in coincidence: the height is set too.",
                    12,
                    TEXT_MUTED_COLOR,
                    wrap=True,
                )
            )

        self._slots_widget = QtWidgets.QWidget()
        self._slots_layout = QtWidgets.QVBoxLayout(self._slots_widget)
        self._slots_layout.setContentsMargins(0, 0, 0, 0)
        self._slots_layout.setSpacing(0)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        scroll.setWidget(self._slots_widget)
        scroll.setStyleSheet("QScrollArea { background: transparent; }")
        self._scroll = scroll
        layout.addWidget(scroll, 1)

        footer = QtWidgets.QHBoxLayout()
        footer.setSpacing(8)
        self.status = _label("", 12, TEXT_MUTED_COLOR, wrap=True)
        footer.addWidget(self.status, 1)
        self.button_cancel = QtWidgets.QPushButton("Cancel")
        self.button_cancel.setStyleSheet(stylesheets.SECONDARY_BUTTON_STYLESHEET)
        self.button_cancel.clicked.connect(self.reject)
        footer.addWidget(self.button_cancel)
        self.button_save = QtWidgets.QPushButton("Save")
        self.button_save.setStyleSheet(stylesheets.PRIMARY_BUTTON_STYLESHEET)
        self.button_save.clicked.connect(self._save)
        footer.addWidget(self.button_save)
        layout.addLayout(footer)

        install_wheel_blocker_recursive(self)
        self._no_default_buttons()

    def _build_holder_row(self) -> QtWidgets.QHBoxLayout:
        """The holder's name and slot count, and its pre-tilt."""
        holder_row = QtWidgets.QHBoxLayout()
        holder_row.setSpacing(8)
        self.name_edit = QtWidgets.QLineEdit(self._holder.name)
        self.name_edit.setMinimumWidth(160)
        self.capacity_spin = ValueSpinBox(
            minimum=1.0,
            maximum=12.0,
            step=1.0,
            decimals=0,
            tooltip="Number of grid slots on this holder",
        )
        self.capacity_spin.setValue(float(self._capacity))
        self.capacity_spin.valueChanged.connect(self._on_capacity_changed)
        if self._builtin:
            self.name_edit.setReadOnly(True)
            self.capacity_spin.setEnabled(False)
            fixed = "The autoloader's one working slot, where it puts every grid"
            self.name_edit.setToolTip(fixed)
            self.capacity_spin.setToolTip(fixed)
        stage = getattr(self._microscope.system, "stage", None)
        pre_tilt = float(getattr(stage, "shuttle_pre_tilt", 0.0))
        rotation = float(getattr(stage, "rotation_reference", 0.0))
        holder_row.addWidget(_label("Name", 12, TEXT_MUTED_COLOR))
        holder_row.addWidget(self.name_edit)
        holder_row.addSpacing(8)
        holder_row.addWidget(_label("Slots", 12, TEXT_MUTED_COLOR))
        holder_row.addWidget(self.capacity_spin)
        holder_row.addStretch()
        geometry = _label(f"pre-tilt {pre_tilt:.0f}°", 12, TEXT_MUTED_COLOR)
        geometry.setToolTip(
            f"Pre-tilt {pre_tilt:.1f}° and reference rotation {rotation:.1f}° "
            "come from the system configuration."
        )
        holder_row.addWidget(geometry)
        return holder_row

    def _build_orientation_warning(self) -> None:
        """The line shown when the stage is not at the calibration orientation."""
        self.orientation_warning = QtWidgets.QWidget()
        warning_row = QtWidgets.QHBoxLayout(self.orientation_warning)
        warning_row.setContentsMargins(0, 0, 0, 0)
        warning_row.addWidget(
            _label(
                "Grid centres can only be set at the "
                f"{CALIBRATION_ORIENTATION} orientation.",
                12,
                WARN_COLOR,
            )
        )
        warning_row.addStretch()
        self.button_orientation = QtWidgets.QPushButton(
            f"Move to {CALIBRATION_ORIENTATION} orientation"
        )
        self.button_orientation.setStyleSheet(stylesheets.SECONDARY_BUTTON_STYLESHEET)
        self.button_orientation.clicked.connect(self._on_move_to_orientation)
        warning_row.addWidget(self.button_orientation)

    def _no_default_buttons(self) -> None:
        for button in self.findChildren(QtWidgets.QPushButton):
            button.setAutoDefault(False)
            button.setDefault(False)

    def _rebuild_slots(self) -> None:
        while self._slots_layout.count():
            item = self._slots_layout.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        self._lines = {}
        for slot in self.slot_names:
            self._slots_layout.addWidget(self._build_slot(slot))
        self._slots_layout.addStretch()
        install_wheel_blocker_recursive(self._slots_widget)
        self._no_default_buttons()
        self._refresh()

    def _build_slot(self, slot: str) -> QtWidgets.QWidget:
        box = QtWidgets.QFrame()
        box.setObjectName("slot")
        box.setStyleSheet(
            f"QFrame#slot {{ border-top: 1px solid {BORDER_COLOR}; background: transparent; }}"
        )
        layout = QtWidgets.QVBoxLayout(box)
        layout.setContentsMargins(0, 8, 0, 6)
        layout.setSpacing(2)
        layout.addWidget(_label(slot, 12, TEXT_STRONG_COLOR, bold=True))
        for kind in self.kinds:
            row = QtWidgets.QHBoxLayout()
            row.setContentsMargins(14, 0, 0, 0)
            row.setSpacing(8)
            title = _label(KIND_TITLES[kind], 12, TEXT_MUTED_COLOR)
            title.setFixedWidth(86)
            value = _label("", 12)
            tag = _label("new", 10, OK_COLOR)
            tag.setStyleSheet(
                f"background: {PANEL_COLOR}; color: {OK_COLOR}; font-size: 10px;"
                " border-radius: 7px; padding: 1px 6px;"
            )
            button_set = QtWidgets.QPushButton("Set")
            button_set.setStyleSheet(stylesheets.SECONDARY_BUTTON_STYLESHEET)
            button_set.clicked.connect(
                lambda _=False, s=slot, k=kind: self.set_from_stage(s, k)
            )
            button_move = QtWidgets.QPushButton("Move")
            button_move.setStyleSheet(stylesheets.SECONDARY_BUTTON_STYLESHEET)
            button_move.clicked.connect(
                lambda _=False, s=slot, k=kind: self.move_to(s, k)
            )
            row.addWidget(title)
            row.addWidget(value, 1)
            row.addWidget(tag)
            row.addWidget(button_set)
            row.addWidget(button_move)
            layout.addLayout(row)
            note = _label("", 11, WARN_COLOR, wrap=True)
            note.setContentsMargins(14 + 86 + 8, 0, 0, 0)
            layout.addWidget(note)
            self._lines[(slot, kind)] = _PositionLine(
                value, tag, note, button_set, button_move
            )
        return box

    # -- state -----------------------------------------------------------------

    def _position_for(self, slot: str) -> Optional[FibsemStagePosition]:
        if slot in self._captured:
            return self._captured[slot]
        existing = self._holder.slots.get(slot)
        return existing.position if existing is not None else None

    def _gis_position_for(self, slot: str) -> Optional[FibsemStagePosition]:
        if slot in self._captured_gis:
            return self._captured_gis[slot]
        existing = self._holder.slots.get(slot)
        return existing.named_position(GIS_DEPOSITION_POSITION) if existing else None

    def position(self, slot: str, kind: str) -> Optional[FibsemStagePosition]:
        return (
            self._position_for(slot) if kind == CENTRE else self._gis_position_for(slot)
        )

    def is_new(self, slot: str, kind: str) -> bool:
        return slot in (self._captured if kind == CENTRE else self._captured_gis)

    @property
    def changes(self) -> int:
        return len(self._captured) + len(self._captured_gis)

    def _refresh(self) -> None:
        """Every line, the orientation warning and the footer, from the state."""
        notes = self.review_notes()
        for (slot, kind), line in self._lines.items():
            position = self.position(slot, kind)
            new = self.is_new(slot, kind)
            if position is None:
                line.value.setText("not set")
                # Only a missing GIS position stops anything (GIS Deposition).
                _style(line.value, WARN_COLOR if kind == GIS else TEXT_MUTED_COLOR)
            else:
                text = _mm(position)
                if kind == GIS:
                    text += f" · {_angles(position)}"
                line.value.setText(text)
                line.value.setToolTip(position.pretty)
                _style(line.value, TEXT_STRONG_COLOR if new else TEXT_MUTED_COLOR)
            line.tag.setVisible(new)
            busy = self._busy()
            line.button_move.setEnabled(position is not None and not busy)
            settable = kind == GIS or self._at_calibration
            line.button_set.setEnabled(settable and not busy)
            line.button_set.setToolTip(
                "Set from the stage as it is now"
                if settable
                else f"Grid centres can only be set at the {CALIBRATION_ORIENTATION} "
                "orientation"
            )
            problems = notes.get(slot, []) if kind == CENTRE else self._gis_notes(slot)
            line.note.setText("; ".join(problems))
            _style(
                line.note,
                ERROR_COLOR if any("outside" in p for p in problems) else WARN_COLOR,
                11,
            )
            line.note.setVisible(bool(problems))
        self.orientation_warning.setVisible(not self._at_calibration)
        self._fit_list()
        self._refresh_footer()

    def _gis_notes(self, slot: str) -> List[str]:
        """A GIS position kept from before this slot's grid centre was set again."""
        if (
            slot in self._captured
            and slot not in self._captured_gis
            and self._gis_position_for(slot) is not None
        ):
            return ["set before the grid centre changed: check it"]
        return []

    def _fit_list(self) -> None:
        """Show every slot without scrolling, up to a screenful; scroll beyond it."""
        self._slots_layout.activate()
        self._scroll.setMinimumHeight(
            min(self._slots_widget.sizeHint().height(), MAX_LIST_HEIGHT)
        )

    def _refresh_footer(self, message: str = "", colour: str = "") -> None:
        self.button_save.setEnabled(self.can_save())
        if self._configuration_path:
            self.button_save.setToolTip(
                f"Writes the holder into {os.path.basename(self._configuration_path)}"
            )
        if message:
            _style(self.status, colour or TEXT_MUTED_COLOR)
            self.status.setText(message)
            return
        if not self._configuration_path:
            _style(self.status, ERROR_COLOR)
            self.status.setText(
                "This session was not started from a configuration file, so there "
                "is nowhere to save the calibration."
            )
            return
        n = self.changes
        _style(self.status, TEXT_MUTED_COLOR)
        self.status.setText(
            "No changes" if n == 0 else f"{n} change" + ("" if n == 1 else "s")
        )

    def _on_capacity_changed(self) -> None:
        self._capacity = max(1, int(self.capacity_spin.value()))
        for working in (self._captured, self._captured_gis):
            for name in list(working):
                if name not in self.slot_names:
                    del working[name]
        self._rebuild_slots()

    # -- the stage -------------------------------------------------------------

    def _stage_orientation(self, position=None) -> Optional[str]:
        try:
            if position is None:
                return self._microscope.stage_movement.stage_orientation()
            return self._microscope.stage_movement.stage_orientation(position)
        except Exception as e:  # noqa: BLE001 - no stage, or no r/t
            logger.debug(f"Could not read the stage orientation: {e}")
            return None

    def _on_stage_moved(self, position: FibsemStagePosition) -> None:
        if self._closed or position is None:
            return
        self.live_position.setText(f"{_mm(position)} · {_angles(position)}")
        self.live_position.setToolTip(position.pretty)
        orientation = self._stage_orientation(position)
        self.orientation_label.setText(
            f"at the {orientation} orientation"
            if orientation
            else "at no named orientation"
        )
        self._at_calibration = orientation == CALIBRATION_ORIENTATION
        self._refresh()

    def _on_move_to_orientation(self) -> None:
        if self._busy():
            return
        self.button_orientation.setEnabled(False)
        self._run(
            "Moving to the SEM orientation…",
            "move stage to orientation",
            self._microscope.stage_movement.move_to_orientation,
            CALIBRATION_ORIENTATION,
        )

    def _busy(self) -> bool:
        return self._worker is not None and self._worker.is_alive()

    def _run(self, message: str, action: str, fn, *args) -> None:
        self._worker = FunctionWorker(fn, *args)
        self._worker.returned.connect(lambda _: self._after_move(None))
        self._worker.errored.connect(self._after_move)
        self._worker.start(control=control_of(self._microscope), action=action)
        self._refresh()  # Set and Move are off while the stage moves
        self._refresh_footer(message)

    def _after_move(self, error) -> None:
        if self._closed:
            return
        self._worker = None
        self.button_orientation.setEnabled(True)
        if error is not None:
            self._refresh()
            self._refresh_footer(f"Move failed: {error}", ERROR_COLOR)
            return
        try:
            self._on_stage_moved(self._microscope.stage.position.get_value())
        except Exception as e:  # noqa: BLE001 - the signal will follow
            logger.debug(f"Could not read the stage position: {e}")
            self._refresh()

    # -- set and move ----------------------------------------------------------

    def set_from_stage(self, slot: str, kind: str = CENTRE) -> bool:
        """Set one position from the stage. A grid centre reads x/y/z from the stage
        and r/t from the calibration orientation, and is refused anywhere else; a
        GIS position is the stage as it is, tilt included. Refused while a move
        runs: the stage is not where it will stop."""
        if self._busy():
            return False
        if kind == CENTRE:
            orientation = self._stage_orientation()
            if orientation != CALIBRATION_ORIENTATION:
                self._at_calibration = False
                self._refresh()
                self._refresh_footer(
                    f"Refused: the stage is at {orientation or 'an unknown orientation'}"
                    f", not {CALIBRATION_ORIENTATION}.",
                    ERROR_COLOR,
                )
                return False
        try:
            live = self._microscope.stage.position.get_value()
            reference = (
                self._microscope.stage_movement.orientation(CALIBRATION_ORIENTATION)
                if kind == CENTRE
                else live
            )
        except Exception as e:  # noqa: BLE001 - surfaced, not swallowed
            self._refresh_footer(f"Could not read the stage: {e}", ERROR_COLOR)
            return False
        position = FibsemStagePosition(
            name=slot if kind == CENTRE else f"{slot} GIS deposition",
            x=live.x,
            y=live.y,
            z=live.z,
            r=reference.r,
            t=reference.t,
            coordinate_system=live.coordinate_system,
        )
        (self._captured if kind == CENTRE else self._captured_gis)[slot] = position
        self._refresh()
        return True

    def _confirm_move(self, text: str) -> bool:
        """Ask before driving the stage. Tests replace this."""
        box = QtWidgets.QMessageBox(self)
        box.setWindowTitle("Move stage")
        box.setText(text)
        move = box.addButton("Move", QtWidgets.QMessageBox.ButtonRole.AcceptRole)
        box.addButton("Cancel", QtWidgets.QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(move)
        box.exec()
        return box.clickedButton() is move

    def move_to(self, slot: str, kind: str = CENTRE) -> bool:
        """Drive the stage to one position, once the operator confirms."""
        position = self.position(slot, kind)
        if position is None or self._busy():
            return False
        if not self._confirm_move(
            f"Move the stage to {slot} {KIND_TITLES[kind]} at {_mm(position)}?"
        ):
            return False
        self._run(
            f"Moving to {slot} {KIND_TITLES[kind]}…",
            "move stage",
            self._microscope.stage_movement.safe_absolute_stage_movement,
            position,
        )
        return True

    # -- checks and save -------------------------------------------------------

    def review_notes(self) -> Dict[str, List[str]]:
        """The problems with each slot's grid centre: warnings, and refusals."""
        notes: Dict[str, List[str]] = {name: [] for name in self.slot_names}
        stage = getattr(self._microscope, "stage", None)
        limits = (stage.position.limits if stage is not None else None) or {}
        positions = {name: self._position_for(name) for name in self.slot_names}
        for name, position in positions.items():
            if position is None:
                continue
            for axis in ("x", "y"):
                limit = limits.get(axis)
                value = getattr(position, axis, None)
                if limit is not None and value is not None:
                    if value < limit.min or value > limit.max:
                        notes[name].append(f"outside the stage {axis} limit")
        names = list(positions)
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                pa, pb = positions[a], positions[b]
                if pa is None or pb is None:
                    continue
                if None in (pa.x, pa.y, pb.x, pb.y):
                    continue
                if math.hypot(pa.x - pb.x, pa.y - pb.y) < MIN_SLOT_SEPARATION:
                    notes[a].append(f"less than a grid from {b}")
                    notes[b].append(f"less than a grid from {a}")
        return notes

    def can_save(self) -> bool:
        if not self._configuration_path:
            return False
        return not any(
            "outside" in note
            for notes in self.review_notes().values()
            for note in notes
        )

    def _record(self) -> SlotCalibration:
        stage_settings = getattr(self._microscope.system, "stage", None)
        return SlotCalibration(
            orientation=CALIBRATION_ORIENTATION,
            pre_tilt=float(getattr(stage_settings, "shuttle_pre_tilt", 0.0)),
            rotation_reference=float(
                getattr(stage_settings, "rotation_reference", 0.0)
            ),
            captured_at=now(),
            fibsem_version=fibsem_version(),
        )

    def _apply(self, holder: SampleHolder, record: SlotCalibration) -> None:
        """The page's name, slot count and positions, onto *holder*."""
        holder.name = self.name_edit.text().strip() or holder.name
        holder.capacity = self._capacity
        holder._ensure_slots()
        for name, position in self._captured.items():
            holder.slots[name].position = position
            holder.slots[name].calibration = replace(record)
        for name, position in self._captured_gis.items():
            holder.slots[name].named_positions[GIS_DEPOSITION_POSITION] = position

    def _name_taken(self) -> Optional[str]:
        """The new name, when another of the session's holders already has it."""
        name = self.name_edit.text().strip()
        stage_settings = getattr(self._microscope.system, "stage", None)
        holders = getattr(stage_settings, "holders", None) or {}
        other = holders.get(name)
        return name if other is not None and other is not self._holder else None

    def _save(self) -> None:
        """Write the file first; the session's holder changes only once it is
        written, so a failed save leaves the session as it was."""
        if not self.can_save():
            self._refresh()
            return
        taken = self._name_taken()
        if taken:
            self._refresh_footer(
                f"Another holder is already called '{taken}': choose another name.",
                ERROR_COLOR,
            )
            return
        record = self._record()
        live = self._holder
        saved = copy.deepcopy(live)
        self._apply(saved, record)
        stage_settings = getattr(self._microscope.system, "stage", None)
        holders = getattr(stage_settings, "holders", None)
        others = {k: h for k, h in (holders or {}).items() if h is not live}
        try:
            utils.write_holder_calibration(
                self._configuration_path,
                {
                    **{name: h.to_dict() for name, h in others.items()},
                    saved.name: saved.to_dict(),
                },
                saved.name,
            )
        except Exception as e:  # noqa: BLE001 - surfaced in the footer
            self._refresh_footer(f"Save failed: {e}", ERROR_COLOR)
            return
        # Written: now the session's holder, under its (possibly new) name and
        # selected, so a later save or an experiment's copy carries the same.
        self._apply(live, record)
        if holders is not None:
            for key in [k for k, h in holders.items() if h is live]:
                del holders[key]
            holders[live.name] = live
            stage_settings.active_holder = live.name
        logger.info(
            f"Saved sample holder '{live.name}' with {len(self._captured)} "
            f"recalibrated slot(s) to {self._configuration_path}."
        )
        # On the microscope as well as here: this dialog is opened from more than one
        # place, and what draws the slots is not told by whichever opened it.
        handling = getattr(self._microscope, "sample_handling", None)
        if handling is not None:
            handling.holder_changed.emit(live)
        self.holder_saved.emit(live)
        self.accept()

    # -- plumbing --------------------------------------------------------------

    def _stop_listening(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._microscope.stage.position.changed.disconnect(self._stage_moved.emit)
        except Exception:  # noqa: BLE001 - never subscribed, or already gone
            pass

    def done(self, result: int) -> None:
        """Save, Cancel and Escape all end here."""
        self._stop_listening()
        super().done(result)

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt naming
        self._stop_listening()
        super().closeEvent(event)


__all__ = ["HolderCalibrationDialog", "CALIBRATION_ORIENTATION", "CENTRE", "GIS"]
