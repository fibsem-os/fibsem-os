"""Choose how to arrive at a holder slot -- its orientation and device -- and move.

Opened by a slot's Move button in the Sample Holder panel. The two choices sit side
by side and open on where the stage is now, so Move with nothing changed keeps the
stage's orientation and device. Below them, the steps the move takes and where the
stage arrives, from `SampleHandling.slot_target`: the same conversion the move uses.
"""

from __future__ import annotations

import logging
from typing import List, NamedTuple, Optional, Tuple

from qtpy.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QGridLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
)

from fibsem.structures.settings import FibsemStagePosition, GridSlot
from fibsem.theme.tokens import TEXT_MUTED_COLOR

logger = logging.getLogger(__name__)

BEAMS = "FIBSEM"


class SlotMove(NamedTuple):
    """How to arrive at a slot: `move_to_slot`'s orientation and device."""

    orientation: Optional[str] = None
    device: Optional[str] = None


def slot_orientations(microscope, device: str) -> List[Tuple[str, str]]:
    """(label, orientation) for each orientation *device* can image from, as its
    configuration lists them (an offset FM: FIB, so no SEM there)."""
    declared = microscope.stage_movement.orientations
    allowed = microscope.system.stage.devices[device].available_orientations
    return [
        ("Milling" if name == "MILLING" else name, name)
        for name in allowed
        if name in declared
    ]


def slot_devices(microscope) -> List[Tuple[str, str]]:
    """(label, device): the beams, and the FM where there is one."""
    choices = [("FIB/SEM", BEAMS)]
    if getattr(microscope, "fm", None) is not None and (
        "FM" in microscope.system.stage.devices
    ):
        choices.append(("FM", "FM"))
    return choices


def current_move(microscope) -> SlotMove:
    """The stage's own orientation and device, where it has them; SEM at the beams
    otherwise."""
    movement = microscope.stage_movement
    try:
        orientation = movement.stage_orientation()
    except Exception:  # noqa: BLE001 - an unreadable stage opens on the default
        orientation = None
    try:
        device = movement.current_device()
    except Exception:  # noqa: BLE001
        device = None
    return SlotMove(orientation, device or BEAMS)


def slot_route(
    slot_name: str, move: SlotMove, here: Optional[str], travels: bool
) -> List[str]:
    """The steps, one line each, from the stage's device *here*."""
    where = f"Move to {slot_name} in the {move.orientation} orientation"
    if not travels or (move.device or BEAMS) == here:
        return [where]
    steps = ["Retract the objective"]
    if here == "FM":
        steps.append("Travel back to the FIB/SEM")
    if move.device == "FM":
        steps += [where + " at the FIB/SEM", "Travel to the FM", "Insert the objective"]
    else:
        steps.append(where)
    return steps


class SlotMoveDialog(QDialog):
    """Device and orientation side by side, the route, and Move or Cancel. The
    orientations are the ones the chosen device can image from.

    `move` is the choice once accepted."""

    def __init__(self, microscope, slot: GridSlot, parent=None) -> None:
        super().__init__(parent)
        self._microscope = microscope
        self._slot = slot
        self.target: Optional[FibsemStagePosition] = None
        self.setWindowTitle(f"Move to {slot.name}")

        layout = QVBoxLayout(self)
        # Labels above their selectors, the two side by side.
        choices = QGridLayout()
        choices.setHorizontalSpacing(12)
        self.label_device = QLabel("Device")
        choices.addWidget(self.label_device, 0, 0)
        self.combo_device = QComboBox()
        for label, device in slot_devices(microscope):
            self.combo_device.addItem(label, device)
        choices.addWidget(self.combo_device, 1, 0)
        has_fm = self.combo_device.count() > 1
        self.label_device.setVisible(has_fm)
        self.combo_device.setVisible(has_fm)
        choices.addWidget(QLabel("Orientation"), 0, 1)
        self.combo_orientation = QComboBox()
        choices.addWidget(self.combo_orientation, 1, 1)
        choices.setColumnStretch(0, 1)
        choices.setColumnStretch(1, 1)
        layout.addLayout(choices)

        self.route_label = QLabel()
        self.route_label.setWordWrap(True)
        layout.addWidget(self.route_label)
        self.target_label = QLabel()
        self.target_label.setWordWrap(True)
        self.target_label.setStyleSheet(f"color: {TEXT_MUTED_COLOR};")
        layout.addWidget(self.target_label)

        buttons = QDialogButtonBox()
        self.btn_move: QPushButton = buttons.addButton(
            "Move", QDialogButtonBox.ButtonRole.AcceptRole
        )
        buttons.addButton(QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        now = current_move(microscope)
        self._select(self.combo_device, now.device)
        self._fill_orientations(now.orientation)
        self.combo_device.currentIndexChanged.connect(
            lambda: self._fill_orientations(self.combo_orientation.currentData())
        )
        self.combo_orientation.currentIndexChanged.connect(self._update)
        self._update()
        self.setMinimumWidth(420)

    def _fill_orientations(self, keep: Optional[str]) -> None:
        """The chosen device's orientations; *keep* stays selected where the device
        can image from it, else the device's first."""
        combo = self.combo_orientation
        combo.blockSignals(True)
        combo.clear()
        device = self.combo_device.currentData() or BEAMS
        for label, orientation in slot_orientations(self._microscope, device):
            combo.addItem(label, orientation)
        self._select(combo, keep)
        combo.blockSignals(False)
        self._update()

    @staticmethod
    def _select(combo: QComboBox, value: Optional[str]) -> None:
        index = combo.findData(value)
        if index >= 0:
            combo.setCurrentIndex(index)

    @property
    def move(self) -> SlotMove:
        # The beams go as None, so SEM at the beams is the calibrated position
        # itself rather than one re-posed onto the nominal SEM pose.
        device = self.combo_device.currentData()
        return SlotMove(
            self.combo_orientation.currentData(), None if device == BEAMS else device
        )

    def _update(self) -> None:
        move = self.move
        movement = self._microscope.stage_movement
        try:
            target = self._microscope.sample_handling.slot_target(
                self._slot.name, move.orientation, move.device
            )
        except Exception as e:  # noqa: BLE001 - a refused conversion is shown here
            self.target = None
            self.route_label.setText(f"Cannot move there: {e}")
            self.target_label.setText("")
            self.btn_move.setEnabled(False)
            return
        self.target = target
        try:
            here = movement.current_device()
        except Exception:  # noqa: BLE001
            here = None
        steps = slot_route(self._slot.name, move, here, movement.travels_to_fm())
        self.route_label.setText(
            "The stage will:\n"
            + "\n".join(f"{i}. {step}" for i, step in enumerate(steps, 1))
        )
        self.target_label.setText(f"Arrives at {target.pretty}")
        self.btn_move.setEnabled(True)
