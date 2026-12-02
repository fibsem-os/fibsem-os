"""The Grids tab: the experiment's grid records, one card each.

Mirrors the Lamella tab: cards on the left, the selected grid on the right, as
its Results or as Positions -- its stored overviews with lamellae marked on them
(`GridPositionsWidget`); the grid protocol is edited on the Protocol tab beside
the lamella one. The tab's object is what grids are *available to this experiment*, not
what the hardware holds; empty magazine slots never appear here (that is
Microscope → Sample). Slot, present and loaded are read from the stage's
inventory on every refresh and drawn as chips.

Run inventory, Load and Unload are conveniences over the same ``Stage``
primitives the Sample view uses, run off the GUI thread. ``generate_report``
writes the grid screening report under the experiment folder and
opens it; Tools → Reporting is what calls it, and the outcome is said on this tab's
strip. Running tasks is not on this tab; that is Workflow → Grids.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Callable, Dict, Optional

from qtpy.QtCore import QSize, Qt, QUrl, Signal
from qtpy.QtGui import QDesktopServices
from qtpy.QtWidgets import (
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSplitter,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from fibsem.acting import OPERATOR, acting
from fibsem.applications.autolamella.run_edits import grid_edit_refusal
from fibsem.applications.autolamella.structures import Experiment, Lamella
from fibsem.applications.autolamella.ui.grids.card import GridCardContainer
from fibsem.applications.autolamella.ui.grids.overview import GridPositionsWidget
from fibsem.applications.autolamella.ui.grids.results import GridResultsWidget
from fibsem.structures.settings import GridInventoryEntry, GridSlotState
from fibsem.theme import tokens
from fibsem.theme.tokens import ERROR_COLOR, PANEL_COLOR, TEXT_MUTED_COLOR
from fibsem.ui.control import control_of
from fibsem.ui.icon import fibsem_icon
from fibsem.ui.qt.threading import thread_worker
from fibsem.ui.widgets.overview_widget import MODALITY_CHIP_STYLE, VIEW_CHIP_SPACING
from fibsem.ui.widgets.sample_loader_widget import _ICON_BTN_STYLE, ICON_INVENTORY
from fibsem.workflows.actions import NOTE
from fibsem.workflows.grid.edits import keep_grid_note, remove_grid_record
from fibsem.workflows.grid.naming import grid_rename_refusal, rename_and_save_grid
from fibsem.workflows.grids import GridRecord

if TYPE_CHECKING:
    from fibsem.applications.session import AppSession

logger = logging.getLogger(__name__)

_STRIP_WIDTH = 340
VIEW_RESULTS = "Results"
VIEW_POSITIONS = "Positions"


class GridsTabWidget(QWidget):
    """Cards for the experiment's grids, with Protocol and Results beside them."""

    grid_selected = Signal(object)  # GridRecord | None
    # The experiment's grid records changed here (inventory, a rename, a quality),
    # and were saved; hosts drawing them elsewhere should refresh.
    experiment_changed = Signal()

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        synchronous: bool = False,
        *,
        session: Optional["AppSession"] = None,
        add_lamella: Optional[Callable[..., Lamella]] = None,
    ):
        super().__init__(parent)
        self._session = session
        self._add_lamella = add_lamella
        self._experiment: Optional[Experiment] = None
        self._microscope = None
        self._synchronous = synchronous
        self._busy = False
        self._controls_enabled = True
        self._worker = None
        self._after: Optional[Callable[[], None]] = None
        self._inventory: Dict[str, GridInventoryEntry] = {}
        self._setup_ui()
        self.refresh()

    # -- layout ----------------------------------------------------------------

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(True)

        # -- left: the strip -----------------------------------------------------
        strip = QWidget()
        strip_layout = QVBoxLayout(strip)
        strip_layout.setContentsMargins(0, 0, 0, 4)
        strip_layout.setSpacing(4)

        # No title over the strip: the cards start where the lamella strip's do.
        # The count and the inventory action sit under the cards instead.
        self.btn_inventory = QToolButton()
        self.btn_inventory.setFixedSize(26, 26)
        self.btn_inventory.setIconSize(QSize(18, 18))
        self.btn_inventory.setStyleSheet(_ICON_BTN_STYLE)
        self.btn_inventory.setIcon(
            fibsem_icon(ICON_INVENTORY, color=tokens.GRAY_ICON_COLOR)
        )
        self.btn_inventory.setToolTip(
            "Refresh: read what the hardware knows it holds and add a record for "
            "every grid it finds. A magazine scan is on Microscope → Sample"
        )
        self.btn_inventory.clicked.connect(self._on_run_inventory)

        self.cards = GridCardContainer()
        self.cards.grid_selected.connect(self.grid_selected)
        self.cards.quality_changed.connect(self._on_quality_changed)
        self.cards.load_requested.connect(self._on_load)
        self.cards.unload_requested.connect(self._on_unload)
        self.cards.on_stage_requested.connect(self._on_on_stage)
        self.cards.rename_requested.connect(self._on_rename)
        self.cards.note_requested.connect(self._on_note)
        self.cards.remove_requested.connect(self._on_remove)
        scroll = QScrollArea()
        scroll.setWidget(self.cards)
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea { border: none; background: transparent; }")
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        strip_layout.addWidget(scroll, 1)

        footer = QHBoxLayout()
        footer.setContentsMargins(4, 0, 0, 0)
        footer.setSpacing(6)
        self.summary_label = QLabel()
        self.summary_label.setStyleSheet(
            f"font-size: 11px; color: {TEXT_MUTED_COLOR}; background: transparent;"
        )
        footer.addWidget(self.summary_label, 1)
        footer.addWidget(self.btn_inventory)
        strip_layout.addLayout(footer)
        # The inventory's or an exchange's state, under the count, only while
        # there is something to say.
        self.status_label = QLabel()
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet(
            f"font-size: 11px; color: {TEXT_MUTED_COLOR}; background: transparent; "
            "padding-left: 4px;"
        )
        self.status_label.setVisible(False)
        strip_layout.addWidget(self.status_label)

        strip.setMaximumWidth(_STRIP_WIDTH)
        splitter.addWidget(strip)
        splitter.setStretchFactor(0, 0)

        # -- right: the selected grid, as Results or as Positions ----------------
        # The grid protocol is edited on the Protocol tab, beside the lamella one.
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)
        switch = QWidget()
        switch.setStyleSheet(f"background: {PANEL_COLOR};")
        switch_layout = QHBoxLayout(switch)
        switch_layout.setContentsMargins(12, 4, 12, 4)
        switch_layout.setSpacing(VIEW_CHIP_SPACING)
        self.view_chips: Dict[str, QPushButton] = {}
        for name in (VIEW_RESULTS, VIEW_POSITIONS):
            chip = QPushButton(name)
            chip.setCheckable(True)
            chip.setCursor(Qt.CursorShape.PointingHandCursor)
            # Accent when selected, as the Overview tab's modality chips: which
            # of the two the panel is showing should read at a glance.
            chip.setStyleSheet(MODALITY_CHIP_STYLE)
            chip.clicked.connect(lambda _checked=False, n=name: self.show_view(n))
            switch_layout.addWidget(chip)
            self.view_chips[name] = chip
        switch_layout.addStretch(1)
        right_layout.addWidget(switch)

        self.stack = QStackedWidget()
        self.results_widget = GridResultsWidget()
        self.cards.grid_selected.connect(self.results_widget.set_grid)
        self.results_widget.mark_requested.connect(self._on_mark_requested)
        self.stack.addWidget(self.results_widget)
        self.positions_widget = GridPositionsWidget(
            session=self._session, add_lamella=self._add_lamella
        )
        self.positions_widget.load_requested.connect(self._on_load)
        self.positions_widget.done_requested.connect(
            lambda: self.show_view(VIEW_RESULTS)
        )
        self.cards.grid_selected.connect(self._on_grid_selected_for_positions)
        self.stack.addWidget(self.positions_widget)
        right_layout.addWidget(self.stack, 1)
        splitter.addWidget(right)
        splitter.setStretchFactor(1, 1)
        self.show_view(VIEW_RESULTS)
        splitter.setSizes([_STRIP_WIDTH, 99999])
        layout.addWidget(splitter)

    # -- model -----------------------------------------------------------------

    def set_experiment(self, experiment: Optional[Experiment]) -> None:
        self._experiment = experiment
        self.results_widget.set_experiment(experiment)
        self.positions_widget.set_experiment(experiment)
        self._rebuild()

    # -- Results | Positions -----------------------------------------------------

    @property
    def view(self) -> str:
        return (
            VIEW_POSITIONS
            if self.stack.currentWidget() is self.positions_widget
            else VIEW_RESULTS
        )

    def show_view(self, name: str) -> None:
        """Results, or Positions for the selected grid."""
        if name == VIEW_POSITIONS:
            grid = self.cards.selected_grid
            if grid is None:
                self.show_view(VIEW_RESULTS)
                return
            self._sync_positions_grid(grid)
            self.stack.setCurrentWidget(self.positions_widget)
        else:
            self.stack.setCurrentWidget(self.results_widget)
        for chip_name, chip in self.view_chips.items():
            chip.setChecked(chip_name == self.view)

    def select_grid(self, grid: GridRecord) -> None:
        """Select *grid* as a click would, so Results and the host follow."""
        if self.cards.selected_grid is not grid:
            self.cards.select_grid(grid)
            self.cards.grid_selected.emit(grid)

    def show_positions(self, grid: GridRecord, path: Optional[str] = None) -> None:
        """Positions for *grid*, showing the view holding the overview at *path*."""
        if self.cards.selected_grid is not grid:
            # `select_grid` is the programmatic one and does not emit; the
            # Results view and the host are told the way a click tells them.
            self.cards.select_grid(grid)
            self.cards.grid_selected.emit(grid)
        self.show_view(VIEW_POSITIONS)
        if path is not None:
            self.positions_widget.show_overview(path)

    def _on_mark_requested(self, grid: GridRecord, path: str) -> None:
        self.show_positions(grid, path)

    def _on_grid_selected_for_positions(self, grid: Optional[GridRecord]) -> None:
        """The Positions chip is offered whenever a card is selected, and the
        Positions view follows the card selection while it is showing; a
        deselection goes back to Results, which has something to say without a
        grid."""
        self.view_chips[VIEW_POSITIONS].setEnabled(grid is not None)
        if self.view != VIEW_POSITIONS:
            return
        if grid is None:
            self.show_view(VIEW_RESULTS)
            return
        self._sync_positions_grid(grid)

    def _sync_positions_grid(self, grid: GridRecord) -> None:
        entry = self._inventory.get(grid.name)
        loaded = entry is not None and entry.loaded
        can_load = (
            self.stage is not None
            and self.stage.magazine is not None
            and entry is not None
            and entry.present
            and self._controls_enabled
            and not self._busy
        )
        self.positions_widget.set_grid(grid, loaded=loaded, can_load=can_load)

    def set_microscope(self, microscope) -> None:
        self._microscope = microscope
        self.refresh()

    @property
    def stage(self):
        return getattr(self._microscope, "sample_handling", None)

    @property
    def selected_grid(self) -> Optional[GridRecord]:
        return self.cards.selected_grid

    @property
    def busy(self) -> bool:
        return self._busy

    def _rebuild(self) -> None:
        """A new experiment: new cards. Everything else is a refresh."""
        selected = self.cards.selected_grid
        self.cards.clear()
        if self._experiment is not None:
            for grid in self._experiment.grids:
                self.cards.add_grid(grid, self._experiment)
            if selected is not None:
                again = self._experiment.get_grid_by_id(selected.id)
                self.cards.select_grid(again)
        self.refresh()

    def refresh(self) -> None:
        """Re-read the inventory and redraw every card from it and its record.
        No hardware call: the stage answers from what it already knows."""
        stage = self.stage
        self._inventory = {}
        has_loader = False
        if stage is not None:
            try:
                self._inventory = {e.name: e for e in stage.grid_inventory() if e.name}
            except Exception as e:  # noqa: BLE001 - drawn as "not present", said once
                logger.warning(f"Could not read the grid inventory: {e}")
            has_loader = stage.magazine is not None

        # A record added since the last rebuild (an inventory just created it)
        # needs a card; one removed needs its card gone.
        if self._experiment is not None:
            known = {card.grid.id for card in self.cards.cards}
            for grid in self._experiment.grids:
                if grid.id not in known:
                    self.cards.add_grid(grid, self._experiment)
        for card in self.cards.cards:
            card.set_inventory(self._inventory.get(card.grid.name), has_loader)
            card.set_edits_enabled(not self._busy)
            card.set_controls_enabled(self._controls_enabled and not self._busy)
        self.results_widget.refresh()
        if self.view == VIEW_POSITIONS and self.cards.selected_grid is not None:
            self._sync_positions_grid(self.cards.selected_grid)
        self.view_chips[VIEW_POSITIONS].setEnabled(self.cards.selected_grid is not None)

        n = len(self.cards.cards)
        present = sum(1 for c in self.cards.cards if c.is_present)
        if self._experiment is None:
            self.summary_label.setText("No experiment loaded.")
        elif n == 0:
            self.summary_label.setText(
                "No grids yet. Run inventory to add a record for every grid the "
                "hardware holds."
            )
        else:
            self.summary_label.setText(f"{n} in this experiment · {present} present")
        self.btn_inventory.setEnabled(
            self._experiment is not None
            and stage is not None
            and self._controls_enabled
            and not self._busy
        )

    def set_controls_enabled(self, enabled: bool) -> None:
        """The host's lockout while a workflow owns the loader."""
        self._controls_enabled = enabled
        self.refresh()

    # -- edits -----------------------------------------------------------------

    def _on_quality_changed(self, grid: GridRecord) -> None:
        if self._experiment is not None:
            self._saving(lambda: self._experiment.save_verdict(grid))
        self.experiment_changed.emit()

    def _on_rename(self, grid: GridRecord, name: str) -> None:
        experiment = self._experiment
        if experiment is None:
            return
        # The card greys Rename out for a grid that has run; this is the rule
        # itself, for any other way in.
        why = self._run_refusal(grid.name, "rename it", renaming=True)
        why = why or grid_rename_refusal(experiment, grid.name, name)
        if why:
            self._say(why, error=True)
            return
        old = grid.name
        try:
            rename_and_save_grid(experiment, self.stage, old, name, self._record)
        except Exception as e:  # noqa: BLE001 - not renamed; say why
            logger.warning(f"Could not rename {old}: {e}")
            self._say(f"Could not rename {old}: {e}", error=True)
            self.refresh()
            return
        self.refresh()
        self.experiment_changed.emit()

    def _on_note(self, grid: GridRecord, note: str) -> None:
        """Keep the operator's note on the record. An empty note clears it. The
        record's own field, apart from the verdict, so judging a grid again does
        not wipe what was written about it. A note (not a clearing) goes on the
        session's record as the operator's."""
        if self._experiment is None:
            return
        record = self._saving(lambda: keep_grid_note(self._experiment, grid, note))
        if record is not None:
            with acting(OPERATOR):
                self._record(NOTE, record)
        self.refresh()
        self.experiment_changed.emit()

    def _on_remove(self, grid: GridRecord) -> None:
        """Stop tracking a grid. Its files stay; its lamellae are orphaned, not
        deleted (Experiment.remove_grid)."""
        if self._experiment is None:
            return
        why = self._run_refusal(grid.name, "remove it")
        if why:
            self._say(why, error=True)
            return
        self._saving(lambda: remove_grid_record(self._experiment, grid))
        self.cards.remove_grid(grid)
        self.refresh()
        self.experiment_changed.emit()

    def _run_refusal(self, grid_name: str, what: str, renaming: bool = False) -> str:
        """Why *what* on the grid must wait for the run, or "" (run_edits)."""
        if self._session is None or self._experiment is None:
            return ""
        return grid_edit_refusal(
            self._session.runner, self._experiment, grid_name, what, renaming
        )

    def _save(self) -> None:
        if self._experiment is not None:
            self._saving(self._experiment.save)

    def _saving(self, edit):
        """*edit*'s answer; None, said in the log, when its save failed."""
        try:
            return edit()
        except Exception as e:  # noqa: BLE001 - a failed save is worth a line
            logger.warning(f"Could not save the experiment: {e}")
            return None

    def _record(self, kind: str, payload: dict) -> None:
        """Put *payload* on the session's record, as the App Server's edits do."""
        if self._microscope is not None:
            self._microscope.record_event(kind, payload)

    # -- hardware, off the GUI thread --------------------------------------------

    def _on_run_inventory(self) -> None:
        stage = self.stage
        if stage is None or self._experiment is None:
            return
        experiment = self._experiment

        def job() -> None:
            # A read: nothing moves, so nothing to ask. The physical scan lives
            # on the Sample view, where the hardware is.
            stage.get_inventory()
            experiment.sync_grids_from_inventory(stage)

        self._start(job, "Reading inventory…", "Inventory read.")

    def _on_load(self, grid: GridRecord) -> None:
        stage = self.stage
        if stage is None:
            return

        def job() -> None:
            stage.ensure_loaded(grid.name)

        self._start(job, f"Loading {grid.name}…", f"{grid.name} is loaded.", acts=True)

    def _on_unload(self, grid: GridRecord) -> None:
        stage = self.stage
        if stage is None:
            return

        def job() -> None:
            stage.unload()

        self._start(
            job,
            f"Unloading {grid.name}…",
            f"{grid.name} returned to the magazine.",
            acts=True,
        )

    def _on_on_stage(self, grid: GridRecord) -> None:
        """The grid is on the stage already: name it there, nothing moves. Asks
        which magazine slot it came from, where it goes back on unload."""
        stage = self.stage
        if stage is None:
            return
        empty = [
            e.slot_name
            for e in stage.grid_inventory()
            if e.state is GridSlotState.EMPTY
        ]
        home: Optional[str] = None
        if not self._synchronous:
            not_known = "Not known"
            choice, ok = QInputDialog.getItem(
                self,
                "Is on the stage",
                f"Record {grid.name} as the grid on the stage. Nothing moves, "
                "so be sure it is the one there.\n\nWhich magazine slot did it "
                "come from? It goes back there on unload.",
                [not_known, *empty],
                0,
                False,
            )
            if not ok:
                return
            home = None if choice == not_known else choice

        def job() -> None:
            stage.set_current(grid.name, home)

        self._start(
            job,
            f"Naming {grid.name} on the stage…",
            f"{grid.name} is loaded.",
            acts=True,
        )

    # -- the report ---------------------------------------------------------------

    def generate_report(self) -> None:
        """Write the grid screening report under the experiment folder, print it to
        a PDF beside it where a browser can, and open the page.

        Needs records, not hardware: the report reads the experiment only, so this
        works with nothing connected. The stage inventory the tab holds, if any,
        supplies the slot column.
        """
        experiment = self._experiment
        if experiment is None:
            self._say("No experiment loaded.", error=True)
            return
        if not experiment.grids:
            self._say("No grids to report. Run inventory first.", error=True)
            return
        inventory = list(self._inventory.values())
        written: Dict[str, str] = {}

        def job() -> None:
            written["path"] = str(experiment.write_grid_report(inventory))

        def opened() -> None:
            path = written.get("path")
            if path:
                # The name only: the strip is narrow and the folder is the experiment's.
                self._say(f"Report written: {os.path.basename(path)}")
                self.open_report(path)

        self._start(job, "Writing the grid screening report…", "", after=opened)

    def open_report(self, path: str) -> None:
        """Open the page in the desktop's browser. Separate so a test can watch it."""
        QDesktopServices.openUrl(QUrl.fromLocalFile(path))

    def _confirm(self, title: str, text: str) -> bool:
        if self._synchronous:
            return True
        return (
            QMessageBox.question(
                self,
                title,
                text,
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            == QMessageBox.StandardButton.Yes
        )

    def _start(
        self,
        job: Callable[[], None],
        doing: str,
        done: str,
        after: Optional[Callable[[], None]] = None,
        acts: bool = False,
    ) -> None:
        """Run *job* off the GUI thread, saying *doing* meanwhile and *done* when
        it returns; *after*, if given, runs on the GUI thread after that. One that
        ``acts`` on the loader holds control of the microscope while it runs."""
        if self._busy:
            return
        self._set_busy(True)
        self._say(doing)
        self._done_text = done
        self._after = after
        if self._synchronous:
            try:
                job()
                self._on_returned()
            except Exception as e:  # noqa: BLE001 - reported on the strip
                self._on_errored(e)
            finally:
                self._on_finished()
            return
        worker = self._job_worker(job)
        worker.returned.connect(self._on_returned)
        worker.errored.connect(self._on_errored)
        worker.finished.connect(self._on_finished)
        self._worker = worker
        worker.start(
            control=control_of(self._microscope) if acts else None,
            action=doing.rstrip("…"),
        )

    @thread_worker
    def _job_worker(self, job: Callable[[], None]) -> None:
        job()

    def _on_returned(self, _result: object = None) -> None:
        self._say(self._done_text)
        after, self._after = self._after, None
        if after is not None:
            after()

    def _on_errored(self, error: Exception) -> None:
        logger.warning(f"Grid operation failed: {error}")
        self._say(str(error), error=True)

    def _on_finished(self) -> None:
        self._worker = None
        self._set_busy(False)
        self._save()
        self.refresh()
        self.experiment_changed.emit()

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        self.refresh()

    def _say(self, text: str, error: bool = False) -> None:
        colour = ERROR_COLOR if error else TEXT_MUTED_COLOR
        self.status_label.setStyleSheet(
            f"font-size: 11px; color: {colour}; background: transparent;"
        )
        self.status_label.setText(text)
        self.status_label.setVisible(bool(text))
