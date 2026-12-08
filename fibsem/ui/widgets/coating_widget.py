"""Microscope tab · Sample · coating: a sputter coat and a GIS deposition.

Each panel runs one command of the coating service (`fibsem.services.coating`),
the same command the agent's coating tools call, off the GUI thread and in control
of the microscope. A panel shows only when its device is fitted. A fixed
deposition position (an Arctis) is shown, not edited. Elsewhere the operator
chooses the grid, and Deposit stays off until the chosen grid's holder slot has a
saved GIS position. The devices' single commands (insert, open, ...) stay in the
configuration window's Devices tab.
"""

from __future__ import annotations

import logging
from typing import Any, List, Optional

from qtpy.QtCore import QTimer
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from fibsem.devices.runs import RUNNING
from fibsem.services.coating import (
    PURGE_SECONDS,
    CoatingProgress,
    CoatingStatus,
    position_text,
)
from fibsem.structures.settings import GIS_DEPOSITION_POSITION
from fibsem.structures.system import InsertableDeviceState
from fibsem.theme.tokens import TEXT_MUTED_COLOR, WARN_COLOR
from fibsem.ui import stylesheets
from fibsem.ui.control import control_of
from fibsem.ui.qt.main_thread import ensure_main_thread
from fibsem.ui.qt.threading import FunctionWorker
from fibsem.ui.widgets.custom_widgets import TitledPanel, ValueComboBox, ValueSpinBox
from fibsem.ui.widgets.progress_widget import FibsemProgressWidget, ProgressUpdate

logger = logging.getLogger(__name__)

HIDE_PROGRESS_DELAY_MS = 2000  # how long the "Done" bar stays up before hiding
_MAX_SECONDS = 600


def progress_update(report: CoatingProgress) -> ProgressUpdate:
    """A coating report as the progress bar shows it."""
    if report.status is CoatingStatus.FAILED:
        return ProgressUpdate.failed(report.error or "Failed")
    if report.status is CoatingStatus.CANCELLED:
        return ProgressUpdate(finished=True, message="Cancelled")
    if report.status is CoatingStatus.FINISHED:
        return ProgressUpdate.done()
    if report.remaining_time is not None and report.total_time:
        return ProgressUpdate.countdown(
            report.remaining_time, report.total_time, message=report.step
        )
    return ProgressUpdate.indeterminate(report.step)


def _muted(text: str) -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    label.setStyleSheet(f"color: {TEXT_MUTED_COLOR}; background: transparent;")
    return label


class _GridCombo(QComboBox):
    """The holder's grids, read again each time the list opens."""

    def __init__(self, refresh: Any, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._refresh = refresh

    def showPopup(self) -> None:
        self._refresh()
        super().showPopup()


def _seconds_box(value: float) -> ValueSpinBox:
    box = ValueSpinBox(suffix="s", minimum=1, maximum=_MAX_SECONDS, step=1, decimals=0)
    box.setValue(value)
    return box


class CoatingWidget(QWidget):
    """The Sputter Coater and GIS Deposition panels over ``microscope.coating``."""

    def __init__(self, microscope: Any, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.microscope = microscope
        self.coating = microscope.coating
        self.worker: Optional[FunctionWorker] = None
        self._running: Optional[str] = None  # "sputter" or "deposit" while one runs

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        self.sputter_panel: Optional[TitledPanel] = None
        self.gis_panel: Optional[TitledPanel] = None
        self.deposit_grid: Optional[_GridCombo] = None
        self._holder_signal: Any = None
        if self.coating.commands["sputter"].available:
            self.sputter_panel = self._build_sputter()
            layout.addWidget(self.sputter_panel)
        if self.coating.commands["deposit"].available:
            self.gis_panel = self._build_gis()
            layout.addWidget(self.gis_panel)

        self.coating.progress.changed.connect(self._on_progress)
        # A coating someone else started (the agent's) shows here too.
        self.coating.runs.changed.connect(self._on_coating_run)
        if self.gis_panel is not None:
            gis = self.coating.gis
            for name in ("state", "heated", "opened", "temperature"):
                if name in gis.parameters:
                    getattr(gis, name).changed.connect(self._on_gis_changed)
            self._show_gis_state()
        if self.deposit_grid is not None:
            self._fill_grids()
            sample_handling = getattr(microscope, "sample_handling", None)
            self._holder_signal = getattr(sample_handling, "holder_changed", None)
            if self._holder_signal is not None:
                self._holder_signal.connect(self._on_holder_changed)

    # -- the panels ----------------------------------------------------------------

    def _build_sputter(self) -> TitledPanel:
        coater = self.coating.sputter_coater
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(8, 8, 8, 8)
        form = QFormLayout()
        current = coater.current.get_value()
        choices = list(coater.current.metadata.choices or []) or [current]
        self.sputter_current = ValueComboBox(
            items=choices, value=current, unit="A", decimals=1
        )
        form.addRow("Current", self.sputter_current)
        self.sputter_seconds = _seconds_box(30)
        form.addRow("Time", self.sputter_seconds)
        self.sputter_grids: List[QCheckBox] = []
        if coater.coats_grids:
            row = QHBoxLayout()
            for number in (1, 2):
                box = QCheckBox(str(number))
                box.setChecked(True)
                self.sputter_grids.append(box)
                row.addWidget(box)
            row.addStretch(1)
            form.addRow("Grids", row)
        lay.addLayout(form)
        self.sputter_progress = FibsemProgressWidget(inner)
        self.sputter_progress.setVisible(False)
        lay.addWidget(self.sputter_progress)
        self.sputter_button = QPushButton("Sputter")
        self.sputter_button.setStyleSheet(stylesheets.PRIMARY_BUTTON_STYLESHEET)
        self.sputter_button.clicked.connect(self.run_sputter)
        lay.addWidget(self.sputter_button)
        return TitledPanel("Sputter Coater", content=inner)

    def _build_gis(self) -> TitledPanel:
        gis = self.coating.gis
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(8, 8, 8, 8)
        form = QFormLayout()
        form.addRow("Gas", QLabel(gis.gas.get_value() or "-"))
        self.gis_state = QLabel()
        form.addRow("State", self.gis_state)
        self.deposit_seconds = _seconds_box(30)
        form.addRow("Time", self.deposit_seconds)
        self.purge_seconds = ValueSpinBox(
            suffix="s", minimum=0, maximum=60, step=1, decimals=0
        )
        self.purge_seconds.setValue(0)
        self.purge_seconds.setToolTip(
            "Purge the line with the needle out before inserting; 0 for no purge. "
            f"Purge on its own uses this time, or {PURGE_SECONDS:g} s at 0."
        )
        form.addRow("Purge", self.purge_seconds)
        position = None
        if "deposition_position" in self.coating.parameters:
            position = self.coating.deposition_position.get_value()
        self.deposit_note = QLabel()
        self.deposit_note.setWordWrap(True)
        self.deposit_note.setStyleSheet(
            f"color: {WARN_COLOR}; background: transparent;"
        )
        self.deposit_note.setVisible(False)
        if position is None:
            self.deposit_grid = _GridCombo(self._fill_grids)
            self.deposit_grid.currentIndexChanged.connect(self._on_grid_chosen)
            form.addRow("Grid", self.deposit_grid)
        self.deposit_position = QLabel(position_text(position))
        self.deposit_position.setWordWrap(True)
        form.addRow("Position", self.deposit_position)
        lay.addLayout(form)
        lay.addWidget(self.deposit_note)
        lay.addWidget(
            _muted(
                "Moves there, inserts, warms, opens for the time, closes and "
                "retracts, then returns the stage to where it started."
            )
        )
        self.deposit_progress = FibsemProgressWidget(inner)
        self.deposit_progress.setVisible(False)
        lay.addWidget(self.deposit_progress)
        buttons = QHBoxLayout()
        self.purge_button = QPushButton("Purge")
        self.purge_button.setStyleSheet(stylesheets.SECONDARY_BUTTON_STYLESHEET)
        self.purge_button.setToolTip(
            "Warm the gas and open the valve with the needle out, so the first gas "
            "goes into the chamber. The stage doesn't move."
        )
        self.purge_button.clicked.connect(self.run_purge)
        buttons.addWidget(self.purge_button)
        self.deposit_button = QPushButton("Deposit")
        self.deposit_button.setStyleSheet(stylesheets.PRIMARY_BUTTON_STYLESHEET)
        self.deposit_button.clicked.connect(self._on_deposit_clicked)
        buttons.addWidget(self.deposit_button, 1)
        lay.addLayout(buttons)
        return TitledPanel("GIS Deposition", content=inner)

    # -- running -------------------------------------------------------------------

    def run_sputter(self) -> None:
        grids = [i + 1 for i, box in enumerate(self.sputter_grids) if box.isChecked()]
        self._start(
            "sputter",
            self.coating.sputter,
            self.sputter_seconds.value(),
            current=self.sputter_current.value(),
            grids=grids or None,
        )

    def run_deposit(self) -> None:
        grid = self._chosen_grid()
        if self.deposit_grid is not None and self._grid_problem(grid) is not None:
            return
        self._start(
            "deposit",
            self.coating.deposit,
            self.deposit_seconds.value(),
            grid=grid,
            purge_seconds=self.purge_seconds.value(),
        )

    def run_purge(self) -> None:
        self._start(
            "purge", self.coating.purge, self.purge_seconds.value() or PURGE_SECONDS
        )

    # -- the grid to deposit on ------------------------------------------------------

    def _holder(self) -> Any:
        sample_handling = getattr(self.microscope, "sample_handling", None)
        return getattr(sample_handling, "holder", None)

    def _fill_grids(self) -> None:
        """The holder's loaded grids, keeping the one chosen; with none chosen
        yet, the grid the stage is over."""
        combo = self.deposit_grid
        if combo is None:
            return
        holder = self._holder()
        names = [
            slot.loaded_grid.name
            for slot in (holder.occupied_slots if holder is not None else [])
            if slot.loaded_grid is not None
        ]
        chosen = self._chosen_grid() or self._current_grid()
        combo.blockSignals(True)
        combo.clear()
        combo.setPlaceholderText("Choose a grid")
        combo.addItems(names)
        combo.setCurrentIndex(names.index(chosen) if chosen in names else -1)
        combo.blockSignals(False)
        self._on_grid_chosen()

    def _current_grid(self) -> Optional[str]:
        sample_handling = getattr(self.microscope, "sample_handling", None)
        try:
            grid = sample_handling.current_grid if sample_handling else None
        except Exception:  # noqa: BLE001 - no position read yet shows no grid
            logger.debug("could not tell which grid the stage is over", exc_info=True)
            return None
        return grid.name if grid is not None else None

    def _chosen_grid(self) -> Optional[str]:
        combo = self.deposit_grid
        if combo is None or combo.currentIndex() < 0:
            return None
        return combo.currentText() or None

    def _grid_problem(self, grid: Optional[str]) -> Optional[str]:
        """Why Deposit can't run on *grid*, or None when it can."""
        if grid is None:
            return "Choose the grid to deposit on."
        holder = self._holder()
        slot = holder.find_slot_by_grid_name(grid) if holder is not None else None
        if slot is None:
            return f"{grid} is not in a holder slot."
        if slot.named_position(GIS_DEPOSITION_POSITION) is None:
            return (
                f"No GIS position is saved for {slot.name}. Save one in the "
                "sample holder calibration (the pencil in the Sample Holder panel)."
            )
        return None

    @ensure_main_thread
    def _on_holder_changed(self, *_: Any) -> None:
        self._fill_grids()

    def _on_grid_chosen(self, *_: Any) -> None:
        grid = self._chosen_grid()
        problem = self._grid_problem(grid)
        holder = self._holder()
        slot = holder.find_slot_by_grid_name(grid) if holder and grid else None
        position = slot.named_position(GIS_DEPOSITION_POSITION) if slot else None
        self.deposit_position.setText(
            position_text(position) if position is not None else "-"
        )
        # "Choose a grid" is the placeholder's to say; only a real problem shows.
        self.deposit_note.setText(problem or "")
        self.deposit_note.setVisible(problem is not None and grid is not None)
        self._show_running()

    def _which(self) -> Optional[str]:
        """ "sputter" or "deposit" while one runs, this panel's or anyone's."""
        if self._running is not None:
            return self._running
        latest = self.coating.runs.latest
        if latest is not None and latest.state == RUNNING:
            if latest.command in ("sputter", "deposit", "purge"):
                return latest.command
        return None

    def _on_deposit_clicked(self) -> None:
        if self._which() == "deposit":
            logger.info("Stopping the deposition...")
            self.coating.stop()
        else:
            self.run_deposit()

    def _start(self, which: str, fn: Any, *args: Any, **kwargs: Any) -> None:
        self._running = which
        self._show_running()
        self.worker = FunctionWorker(fn, *args, **kwargs)
        self.worker.returned.connect(self._finished)
        self.worker.errored.connect(self._errored)
        action = {"sputter": "sputter coat", "purge": "GIS purge"}.get(
            which, "GIS deposition"
        )
        self.worker.start(control=control_of(self.microscope), action=action)

    def _finished(self, _result: Any) -> None:
        bar = self._bar()
        self._running = None
        self._show_running()
        if bar is not None:
            QTimer.singleShot(HIDE_PROGRESS_DELAY_MS, bar.reset_if_finished)

    def _errored(self, error: Any) -> None:
        # the failed bar stays up, so a failure is still there to read
        logger.error(f"Coating failed: {error}")
        self._running = None
        self._show_running()

    def _bar(self, which: Optional[str] = None) -> Optional[FibsemProgressWidget]:
        which = which or self._which()
        if which == "sputter" and self.sputter_panel is not None:
            return self.sputter_progress
        if which in ("deposit", "purge") and self.gis_panel is not None:
            return self.deposit_progress
        return None

    @ensure_main_thread
    def _on_coating_run(self, run: Any) -> None:
        """A coating run started or ended, whoever started it. One this panel
        did not start leaves its bar up for a moment once it ends, as its own
        does."""
        if run.state != RUNNING and self._running is None:
            bar = self._bar(run.command)
            if bar is not None:
                QTimer.singleShot(HIDE_PROGRESS_DELAY_MS, bar.reset_if_finished)
        self._show_running()

    def _show_running(self) -> None:
        """The buttons as the run in progress leaves them: Deposit is Cancel while
        a deposition runs; a sputter run can't be stopped."""
        which = self._which()
        busy = which is not None
        if self.sputter_panel is not None:
            self.sputter_button.setEnabled(not busy)
        if self.gis_panel is not None:
            depositing = which == "deposit"
            self.deposit_button.setText("Cancel" if depositing else "Deposit")
            self.deposit_button.setStyleSheet(
                stylesheets.DANGER_BUTTON_STYLESHEET
                if depositing
                else stylesheets.PRIMARY_BUTTON_STYLESHEET
            )
            ready = (
                self.deposit_grid is None
                or self._grid_problem(self._chosen_grid()) is None
            )
            self.deposit_button.setEnabled(depositing or (not busy and ready))
            self.purge_button.setEnabled(not busy)

    @ensure_main_thread
    def _on_progress(self, report: CoatingProgress) -> None:
        bar = self._bar()
        if bar is None or report is None:
            return
        bar.setVisible(True)
        bar.update_progress(progress_update(report))

    @ensure_main_thread
    def _on_gis_changed(self, *_: Any) -> None:
        self._show_gis_state()

    def _show_gis_state(self) -> None:
        gis = self.coating.gis
        try:
            state = gis.state.get_value()
            words = [
                "Inserted" if state is InsertableDeviceState.INSERTED else "Retracted",
                "Heated" if gis.heated.get_value() else "Heater off",
                "Open" if gis.opened.get_value() else "Closed",
            ]
        except Exception:  # noqa: BLE001 - a read that fails shows as unknown
            logger.debug("could not read the GIS state", exc_info=True)
            words = ["Unknown"]
        self.gis_state.setText(" · ".join(words))

    def _teardown_connections(self) -> None:
        """Drop the service's and devices' connections; the microscope outlives this
        widget. Idempotent."""
        for signal, slot in (
            (self.coating.progress.changed, self._on_progress),
            (self.coating.runs.changed, self._on_coating_run),
        ):
            try:
                signal.disconnect(slot)
            except Exception:
                pass
        if self._holder_signal is not None:
            try:
                self._holder_signal.disconnect(self._on_holder_changed)
            except Exception:
                pass
            self._holder_signal = None
        if self.gis_panel is not None:
            gis = self.coating.gis
            for name in ("state", "heated", "opened", "temperature"):
                if name in gis.parameters:
                    try:
                        getattr(gis, name).changed.disconnect(self._on_gis_changed)
                    except Exception:
                        pass
