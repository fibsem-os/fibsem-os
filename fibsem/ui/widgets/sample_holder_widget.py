"""The sample holder as hardware: its slots, whether each is calibrated, and what sits in it.

Slot *positions* are set only by the calibration dialog (``holder_calibration_dialog``),
which sets them only at the right orientation and writes a record saying so.
Holder *geometry* -- the slot
count -- is set in the calibration dialog, because changing it means recalibrating.

This shows what an operator needs at a glance: is each slot calibrated, when,
against what, which grid is in it, and a way to drive to it. Pre-tilt and reference
rotation come from the system configuration and are shown as facts, not as inputs.
"""

from __future__ import annotations

import logging
from typing import Callable, List, NamedTuple, Optional, Tuple

from qtpy.QtCore import QSize, Qt, Signal
from qtpy.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QToolButton,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from fibsem.structures.settings import (
    GIS_DEPOSITION_POSITION,
    FibsemStagePosition,
    GridSlot,
    SampleGrid,
    SampleHolder,
)
from fibsem.structures.system import BEAM_ORIENTATIONS
from fibsem.theme import tokens
from fibsem.theme.tokens import (
    NEUTRAL_700,
    OK_COLOR,
    TEXT_COLOR,
    TEXT_MUTED_COLOR,
    TEXT_STRONG_COLOR,
)
from fibsem.ui import stylesheets
from fibsem.ui.icon import ICON_MOVE_TO_POSITION, fibsem_icon
from fibsem.ui.widgets.custom_widgets import TitledPanel, style_with_tooltip
from fibsem.util.timestamps import to_datetime

logger = logging.getLogger(__name__)

_ROW_HEIGHT = 40
_SLOT_LABEL_WIDTH = 64
_ICON_BTN = 26
ICON_CALIBRATE = "mdi:pencil-outline"
_ICON_BTN_STYLE = """
QToolButton {
    background: transparent;
    border: none;
    border-radius: 4px;
    padding: 1px;
}
QToolButton:hover { background: rgba(255, 255, 255, 30); }
QToolButton:pressed { background: rgba(255, 255, 255, 15); }
QToolButton:disabled { background: transparent; }
"""
_NAME_FIELD_STYLE = (
    "QLineEdit { background: transparent; border: 1px solid transparent;"
    " border-radius: 3px; padding: 2px 6px; }"
    "QLineEdit:hover, QLineEdit:focus { border-color: #3d4251; background: #1e2027; }"
)


def _captured_when(slot: GridSlot) -> str:
    """'2 Sep 2026 11:24' from the calibration record, or what there is of it."""
    record = slot.calibration
    if record is None:
        return ""
    # In the viewer's zone when the record has an offset; as written when
    # it has none, as records from before that do.
    when = to_datetime(record.captured_at)
    if when is None:
        return ""
    if when.tzinfo is not None:
        when = when.astimezone()  # displayed in the viewer's zone, as format_time does
    months = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
    return f"{when.day} {months[when.month - 1]} {when:%Y %H:%M}"


def slot_status(slot: GridSlot) -> str:
    """'available' (calibrated, holds a grid), 'calibrated' (no grid), 'unavailable'.

    The dot on each row. Unavailable means nothing can move to the slot, because
    it has no trusted position; a grid named in it is still recorded, just not
    reachable until the slot is calibrated.
    """
    if not slot.is_calibrated:
        return "unavailable"
    return "available" if slot.loaded_grid is not None else "calibrated"


_STATUS_COLOUR = {
    "available": OK_COLOR,
    "calibrated": TEXT_COLOR,
    "unavailable": NEUTRAL_700,
}
_STATUS_TEXT = {
    "available": "Available: calibrated, with a grid in it",
    "calibrated": "Calibrated, no grid in it",
    "unavailable": "Unavailable: not calibrated",
}


def calibration_tooltip(slot: GridSlot) -> str:
    """Everything about a slot's calibration, for hovering; the row itself stays quiet."""
    text = _calibration_text(slot)
    gis = slot.named_position(GIS_DEPOSITION_POSITION)
    if gis is not None:
        text += f"\nGIS position: {gis.pretty}"
    return text


def _calibration_text(slot: GridSlot) -> str:
    status = _STATUS_TEXT[slot_status(slot)]
    if not slot.is_calibrated:
        return (
            f"{slot.name}: {status}.\nNo trusted position; use the pencil to run "
            "the calibration."
        )
    record = slot.calibration
    if record.is_builtin:
        return (
            f"{slot.name}: {status}.\nThe working slot, at the stage origin until "
            "calibrated. If a loaded grid sits off it, calibrate it with the pencil."
            f"\n{slot.position.pretty}"
        )
    return (
        f"{slot.name}: {status}.\nCalibrated {_captured_when(slot)}\n"
        f"at the {record.orientation} orientation, pre-tilt {record.pre_tilt:g}°, "
        f"reference rotation {record.rotation_reference:g}°\n"
        f"{slot.position.pretty}"
    )


class SlotMove(NamedTuple):
    """How to arrive at a slot: `move_to_slot`'s orientation and device, None for
    each meaning as calibrated (SEM) and at the beams."""

    orientation: Optional[str] = None
    device: Optional[str] = None


def slot_orientations(microscope) -> List[Tuple[str, Optional[str]]]:
    """The picker's orientations, (label, orientation): as calibrated, then each
    other beam orientation the stage declares. Slots are calibrated at SEM, so
    "as calibrated" is the SEM entry."""
    choices: List[Tuple[str, Optional[str]]] = [("SEM (as calibrated)", None)]
    if microscope is None:
        return choices
    for name in BEAM_ORIENTATIONS:
        if name != "SEM" and name in microscope.stage_movement.orientations:
            choices.append(("Milling" if name == "MILLING" else name, name))
    return choices


def slot_devices(microscope) -> List[Tuple[str, Optional[str]]]:
    """The picker's devices, (label, device): the beams, and the FM where there
    is one."""
    choices: List[Tuple[str, Optional[str]]] = [("Beams", None)]
    if getattr(microscope, "fm", None) is not None and (
        "FM" in microscope.system.stage.devices
    ):
        choices.append(("FM", "FM"))
    return choices


class _SlotRow(QWidget):
    """One slot: name, the grid in it (editable inline), calibration, and Move."""

    move_clicked = Signal(object)  # GridSlot
    grid_named = Signal(object, str)  # GridSlot, new name ("" clears it)

    def __init__(
        self,
        slot: GridSlot,
        has_microscope: bool,
        names_editable: bool = True,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.slot = slot
        self._has_microscope = has_microscope
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)

        self.setFixedHeight(_ROW_HEIGHT)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 0, 6, 0)
        layout.setSpacing(8)

        self.dot = QLabel()
        self.dot.setFixedSize(10, 10)
        layout.addWidget(self.dot)

        self.slot_label = QLabel()
        self.slot_label.setFixedWidth(_SLOT_LABEL_WIDTH)
        layout.addWidget(self.slot_label)

        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("empty")
        self.name_edit.setStyleSheet(_NAME_FIELD_STYLE)
        self.name_edit.setFixedHeight(26)
        if names_editable:
            self.name_edit.setToolTip("The grid in this slot; leave blank for none")
            self.name_edit.setClearButtonEnabled(True)
            self.name_edit.editingFinished.connect(self._on_name_edited)
        else:
            # An autoloader knows what is in its working slot; the name follows a load.
            self.name_edit.setReadOnly(True)
            self.name_edit.setToolTip(
                "The grid the autoloader put here; set by loading, not by typing"
            )
        layout.addWidget(self.name_edit, 1)

        self.btn_move = QToolButton()
        self.btn_move.setFixedSize(_ICON_BTN, _ICON_BTN)
        self.btn_move.setIconSize(QSize(18, 18))
        self.btn_move.setStyleSheet(_ICON_BTN_STYLE)
        self.btn_move.setIcon(
            fibsem_icon(ICON_MOVE_TO_POSITION, color=tokens.GRAY_ICON_COLOR)
        )
        self.btn_move.clicked.connect(lambda: self.move_clicked.emit(self.slot))
        layout.addWidget(self.btn_move)

        self.refresh()

    def refresh(self) -> None:
        slot = self.slot
        self.slot_label.setText(slot.name)
        grid = slot.loaded_grid
        if self.name_edit.text() != (grid.name if grid else ""):
            self.name_edit.setText(grid.name if grid else "")

        # Calibration state is in the tooltip and in the slot label's weight: a
        # calibrated slot is bold, an uncalibrated one muted. No chip.
        tooltip = calibration_tooltip(slot)
        self.setToolTip(tooltip)
        self.slot_label.setToolTip(tooltip)
        self.status = slot_status(slot)
        style_with_tooltip(
            self.dot, f"background: {_STATUS_COLOUR[self.status]}; border-radius: 5px;"
        )
        self.dot.setToolTip(tooltip)
        # Selector-less rules leak into the QToolTip (a bold label makes a bold
        # tooltip), so these go through style_with_tooltip.
        style_with_tooltip(
            self.slot_label,
            f"font-weight: bold; background: transparent; color: {TEXT_STRONG_COLOR};"
            if slot.is_calibrated
            else f"font-style: italic; background: transparent; color: {TEXT_MUTED_COLOR};",
        )

        movable = self._has_microscope and slot.is_calibrated
        self.btn_move.setEnabled(movable)
        if movable:
            tip = f"Move to {slot.name}, as chosen above the list"
        elif self._has_microscope:
            tip = f"{slot.name} is not calibrated: nothing to move to"
        else:
            tip = "No microscope connected"
        self.btn_move.setToolTip(tip)

    def _on_name_edited(self) -> None:
        name = self.name_edit.text().strip()
        current = self.slot.loaded_grid.name if self.slot.loaded_grid else ""
        if name != current:
            self.grid_named.emit(self.slot, name)


class SampleHolderWidget(QWidget):
    """The holder's slots: calibration state, the grid in each, and Move.

    ``holder_changed`` fires after a grid was named or cleared here and after the
    calibration dialog saved a calibration, for hosts that draw the holder. Nothing is saved
    from here: the dialog writes the holder into the configuration, and naming a
    grid goes through ``Stage.assign_grid``, which records the occupancy in the
    session state (or, with a loader, writes the hardware). ``set_holder`` swaps
    which holder is shown.

    A host that keeps records under the grids' names can refuse a rename with
    ``set_rename_check``, and hears of one through ``grid_renamed``, before
    ``holder_changed``. Naming an empty slot or clearing one is not a rename.
    """

    holder_changed = Signal(object)  # SampleHolder
    grid_renamed = Signal(str, str)  # old name, new name
    # A request to drive to a calibrated slot. The host (the Movement widget) routes
    # it through its own move path, so the position readout and the post-move
    # images follow, exactly as for a saved position. Unhosted, `move_directly`
    # sends the stage itself.
    move_to_requested = Signal(object)  # FibsemStagePosition

    def __init__(self, microscope=None, parent=None, move_directly: bool = False):
        super().__init__(parent)
        self._microscope = microscope
        self._move_directly = move_directly
        stage = getattr(microscope, "sample_handling", None)
        self._has_loader = getattr(stage, "magazine", None) is not None
        self._holder: Optional[SampleHolder] = None
        self._calibration_dialog = None
        self._rows: List[_SlotRow] = []
        self._rename_check: Optional[Callable[[str, str], str]] = None
        self._setup_ui()
        self.setEnabled(False)

    def set_rename_check(self, check: Optional[Callable[[str, str], str]]) -> None:
        """``check(old, new)`` says why the grid named *old* may not become *new*,
        or returns "" to allow it. None, the default, allows every rename."""
        self._rename_check = check

    # -- layout ----------------------------------------------------------------

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        inner = QWidget()
        inner_layout = QVBoxLayout(inner)
        inner_layout.setContentsMargins(6, 6, 6, 6)
        inner_layout.setSpacing(6)

        # The pencil sits in the panel's title bar, where the app keeps a panel's
        # edit action, rather than in the body beside the name.
        self.btn_calibrate = QToolButton()
        self.btn_calibrate.setFixedSize(_ICON_BTN, _ICON_BTN)
        self.btn_calibrate.setIconSize(QSize(18, 18))
        self.btn_calibrate.setStyleSheet(_ICON_BTN_STYLE)
        self.btn_calibrate.setIcon(
            fibsem_icon(ICON_CALIBRATE, color=tokens.GRAY_ICON_COLOR)
        )
        self.btn_calibrate.setToolTip(
            "Edit the holder: name, slot count, and calibrate each slot's position"
        )
        self.btn_calibrate.clicked.connect(self._on_calibrate)

        self.facts_label = QLabel()
        self.facts_label.setWordWrap(True)
        self.facts_label.setStyleSheet(
            f"color: {TEXT_MUTED_COLOR}; font-size: 11px; background: transparent;"
        )
        inner_layout.addWidget(self.facts_label)

        # Where a slot's Move goes: one choice for every row, shown at once.
        self.picker = QWidget()
        picker_layout = QHBoxLayout(self.picker)
        picker_layout.setContentsMargins(0, 0, 0, 0)
        picker_layout.setSpacing(6)
        picker_layout.addWidget(QLabel("Move to slots in"))
        self.combo_orientation = QComboBox()
        for label, orientation in slot_orientations(self._microscope):
            self.combo_orientation.addItem(label, orientation)
        self.combo_orientation.setToolTip(
            "The orientation a slot's Move arrives in. Slots are calibrated at SEM; "
            "another orientation carries the slot centre across."
        )
        picker_layout.addWidget(self.combo_orientation)
        self.label_at = QLabel("at")
        picker_layout.addWidget(self.label_at)
        self.combo_device = QComboBox()
        for label, device in slot_devices(self._microscope):
            self.combo_device.addItem(label, device)
        self.combo_device.setToolTip(
            "Where a slot's Move arrives: under the beams, or under the FM."
        )
        picker_layout.addWidget(self.combo_device)
        picker_layout.addStretch(1)
        has_fm = self.combo_device.count() > 1
        self.label_at.setVisible(has_fm)
        self.combo_device.setVisible(has_fm)
        self.picker.setVisible(self._microscope is not None)
        inner_layout.addWidget(self.picker)

        self._list = QListWidget()
        self._list.setStyleSheet(stylesheets.LIST_WIDGET_STYLESHEET)
        self._list.setSelectionMode(QListWidget.SelectionMode.NoSelection)
        # Fixed (the default) lays item widgets out once, at whatever width the
        # list had then; a later resize or restyle leaves them clipped.
        self._list.setResizeMode(QListWidget.ResizeMode.Adjust)
        self._list.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._list.setMinimumHeight(2 * _ROW_HEIGHT)
        inner_layout.addWidget(self._list)

        self.hint_label = QLabel(
            "Some slots have no calibrated position: nothing can move to them and "
            "overviews draw no outline for them. Use the pencil to calibrate."
        )
        self.hint_label.setWordWrap(True)
        self.hint_label.setStyleSheet(
            f"color: {TEXT_MUTED_COLOR}; font-size: 11px; background: transparent;"
        )
        inner_layout.addWidget(self.hint_label)

        self._panel = TitledPanel("Sample Holder", content=inner, collapsible=True)
        self._panel.add_header_widget(self.btn_calibrate)
        layout.addWidget(self._panel)

    # -- public API ------------------------------------------------------------

    def set_holder(self, holder: Optional[SampleHolder]) -> None:
        self._holder = holder
        self.setEnabled(holder is not None)
        self.refresh()

    @property
    def current_holder(self) -> Optional[SampleHolder]:
        return self._holder

    def refresh(self) -> None:
        holder = self._holder
        self._list.clear()
        self._rows = []
        if holder is None:
            self._panel.set_title("Sample Holder")
            self.facts_label.setText("")
            return

        # One title, not two: the panel is named after the holder it shows. The
        # name itself is set in the calibration dialog, with the slot count.
        self._panel.set_title(holder.name)
        slots = sorted(holder.slots.values(), key=lambda s: s.index)
        calibrated = sum(1 for s in slots if s.is_calibrated)
        self.btn_calibrate.setEnabled(self._microscope is not None)
        self.hint_label.setVisible(calibrated < len(slots))

        plural = "" if len(slots) == 1 else "s"
        self.facts_label.setText(
            f"{len(slots)} slot{plural}, {calibrated} calibrated · "
            f"pre-tilt {holder.pre_tilt:g}° · reference rotation "
            f"{holder.reference_rotation:g}°   (system configuration)"
        )

        has_microscope = self._microscope is not None
        for slot in slots:
            row = _SlotRow(
                slot,
                has_microscope=has_microscope,
                names_editable=not self._has_loader,
            )
            row.move_clicked.connect(self._on_move_slot)
            row.grid_named.connect(self._on_grid_named)
            item = QListWidgetItem(self._list)
            item.setSizeHint(QSize(0, _ROW_HEIGHT))
            item.setFlags(Qt.ItemFlag.ItemIsEnabled)
            self._list.addItem(item)
            self._list.setItemWidget(item, row)
            self._rows.append(row)
        self._list.setFixedHeight(
            max(2, len(slots)) * _ROW_HEIGHT + 2 * self._list.frameWidth()
        )

    def _row_widget(self, i: int) -> Optional[_SlotRow]:
        return self._rows[i] if 0 <= i < len(self._rows) else None

    # -- edits -----------------------------------------------------------------

    def _on_grid_named(self, slot: GridSlot, name: str) -> None:
        """Record the grid in a slot. Through the stage when there is one, so the
        occupancy is saved and a restart still knows what is in the shuttle."""
        if self._holder is None:
            return
        old = slot.loaded_grid.name if slot.loaded_grid is not None else ""
        renaming = bool(old and name)
        refusal = (
            self._rename_check(old, name) if renaming and self._rename_check else ""
        )
        if refusal:
            self._refuse(slot, refusal)
            return
        grid: Optional[SampleGrid]
        if not name:
            grid = None
        elif slot.loaded_grid is not None:
            grid = slot.loaded_grid
            grid.name = name
        else:
            grid = SampleGrid(name=name)
        if self._microscope is not None:
            try:
                self._microscope.sample_handling.assign_grid(
                    slot.name, grid, persist=True
                )
            except Exception as e:  # noqa: BLE001 - keep the in-memory change, say so
                logger.warning(f"Could not record the grid in {slot.name}: {e}")
                slot.loaded_grid = grid
        else:
            slot.loaded_grid = grid
        if renaming:
            self.grid_renamed.emit(old, name)
        self.holder_changed.emit(self._holder)

    def _refuse(self, slot: GridSlot, reason: str) -> None:
        """Put the slot's name back and say why, beside the field: this view has
        no status line of its own."""
        for row in self._rows:
            if row.slot is slot:
                row.refresh()
                field = row.name_edit
                QToolTip.showText(
                    field.mapToGlobal(field.rect().bottomLeft()), reason, field
                )
        logger.info(f"Rename of {slot.name} refused: {reason}")

    def slot_move(self) -> SlotMove:
        """The orientation and device the picker above the list says."""
        return SlotMove(
            self.combo_orientation.currentData(), self.combo_device.currentData()
        )

    def _on_move_slot(self, slot: GridSlot) -> None:
        if self._microscope is None or slot.position is None:
            return
        move = self.slot_move()
        handling = self._microscope.sample_handling
        try:
            position: FibsemStagePosition = handling.slot_target(
                slot.name, move.orientation, move.device
            )
        except Exception as e:  # noqa: BLE001 - a refused conversion is reported
            self._say_refused(slot, f"Cannot move to {slot.name}: {e}")
            return
        if not self._confirm_slot_travel(slot, move, position):
            return
        if self._move_directly:
            try:
                handling.move_to_slot(slot.name, move.orientation, move.device)
            except Exception as e:  # noqa: BLE001 - a refused or failed move is reported
                logger.warning(f"Failed to move to slot '{slot.name}': {e}")
            return
        self.move_to_requested.emit(position)

    def _confirm_slot_travel(
        self, slot: GridSlot, move: SlotMove, position: FibsemStagePosition
    ) -> bool:
        """Ask first when the move travels to another device, as a move to the FM
        does from the beams; any other slot move goes without asking."""
        if self._microscope is None:
            return False
        movement = self._microscope.stage_movement
        if move.device is None or not movement.travels_to_fm():
            return True
        try:
            here = movement.current_device()
        except Exception:  # noqa: BLE001 - unknown: ask
            here = None
        if here == move.device:
            return True
        text = (
            f"Move to {slot.name} at the {move.device}.\n\n"
            "The stage retracts the objective, turns at the beams if it has to, "
            f"travels to the {move.device} and inserts the objective there.\n\n"
            f"Arrives at {position.pretty}"
        )
        return self._ask(text)

    def _ask(self, text: str) -> bool:
        answer = QMessageBox.question(
            self,
            "Move the stage",
            text,
            QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel,
        )
        return answer == QMessageBox.StandardButton.Ok

    def _say_refused(self, slot: GridSlot, reason: str) -> None:
        logger.warning(reason)
        for row in self._rows:
            if row.slot is slot:
                button = row.btn_move
                QToolTip.showText(
                    button.mapToGlobal(button.rect().bottomLeft()), reason, button
                )

    # -- calibration -----------------------------------------------------------

    def _on_calibrate(self) -> None:
        """Open the guided calibration beside the main window; refresh when it saves."""
        if self._microscope is None or self._holder is None:
            return
        from fibsem.ui.widgets.holder_calibration_dialog import (
            HolderCalibrationDialog,
        )

        dialog = HolderCalibrationDialog(self._microscope, self._holder, parent=self)
        dialog.holder_saved.connect(self._on_calibration_saved)
        self._calibration_dialog = dialog  # keep it alive; it is non-modal
        dialog.show()

    def _on_calibration_saved(self, holder: SampleHolder) -> None:
        self.set_holder(holder)
        # The dialog already wrote the calibration; this tells hosts the slots moved.
        self.holder_changed.emit(holder)
