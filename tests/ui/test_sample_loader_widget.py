"""The magazine panel on the Arctis simulator, and the Sample view that holds it."""

import os

import pytest

pytest.importorskip(
    "qtpy.QtWidgets"
)  # CI installs .[test] only; the UI extra is deliberate

import fibsem.config as cfg
from fibsem import utils
from fibsem.ui.FibsemSampleWidget import FibsemSampleWidget
from fibsem.ui.widgets.sample_loader_widget import SampleLoaderWidget
from fibsem.ui.widgets.slot_move_dialog import SlotMove


@pytest.fixture
def arctis():
    microscope, _ = utils.setup_session(
        manufacturer="Demo",
        config_path=os.path.join(
            cfg.SHIPPED_CONFIG_PATH, "sim-arctis-configuration.yaml"
        ),
    )
    assert microscope.sample_handling.magazine is not None
    return microscope


@pytest.fixture
def widget(qapp, arctis):
    return SampleLoaderWidget(microscope=arctis, synchronous=True)


def states(widget):
    return [r.state for r in widget._rows]


def test_every_magazine_slot_has_a_row(widget):
    assert len(widget._rows) == 12
    assert states(widget)[:4] == ["occupied", "occupied", "occupied", "empty"]
    assert "12 slots · 3 grids · not scanned this session" in widget.facts_label.text()
    first, empty = widget._row_widget(0), widget._row_widget(3)
    assert first.slot_label.text() == "01" and first.name_edit.text() == "Grid-01"
    assert (
        first.btn_action.isEnabled() and "onto the stage" in first.btn_action.toolTip()
    )
    assert not first.name_edit.isReadOnly()
    assert empty.name_edit.text() == "" and empty.name_edit.isReadOnly()
    assert not empty.btn_action.isEnabled() and empty.btn_action.icon().isNull()


def test_load_brings_the_grid_into_the_beam(widget, arctis):
    changed = []
    widget.loader_changed.connect(lambda: changed.append(True))
    widget._row_widget(1).btn_action.click()
    assert arctis.sample_handling.loaded_grids[0].name == "Grid-02"
    assert states(widget)[:3] == ["occupied", "loaded", "occupied"]
    # the loaded row's action turns into Unload; the others still offer Load
    assert "Return Grid-02" in widget._row_widget(1).btn_action.toolTip()
    assert "onto the stage" in widget._row_widget(0).btn_action.toolTip()
    assert widget.status_label.text() == "Grid-02 is loaded."
    assert changed == [True]
    assert not widget.busy


def test_unload_returns_it(widget, arctis):
    widget._row_widget(0).btn_action.click()
    widget._row_widget(0).btn_action.click()  # now the unload action
    assert arctis.sample_handling.loaded_grids == []
    assert states(widget)[0] == "occupied"
    assert "returned to the magazine" in widget.status_label.text()


def test_refresh_reads_without_asking_and_the_scan_asks_first(widget, monkeypatch):
    """Two buttons: the refresh reads what the autoloader knows (instant, nothing
    moves, no question); the scan is the slow physical inventory and asks."""
    asked = []
    widget._synchronous = False  # so a confirmation, if any, is consulted...
    monkeypatch.setattr(
        widget, "_confirm", lambda title, text: asked.append(title) or False
    )
    widget.btn_scan.click()
    assert asked == ["Scan magazine"] and "not scanned" in widget.facts_label.text()
    monkeypatch.undo()
    widget._synchronous = True  # ...and answered yes without a dialog
    widget.btn_inventory.click()
    assert widget.status_label.text() == "Inventory read."
    assert "read " in widget.facts_label.text()
    assert "not scanned this session" in widget.facts_label.text()
    widget.btn_scan.click()
    assert "scanned " in widget.facts_label.text()
    assert widget.status_label.text() == "Scan complete."


def test_a_refused_exchange_is_reported_and_the_controls_come_back(widget, arctis):
    arctis.sample_handling.magazine.device.fail_next_exchange = True
    widget._row_widget(0).btn_action.click()
    assert arctis.sample_handling.loaded_grids == []
    assert "Simulated autoloader exchange failure" in widget.status_label.text()
    assert widget._row_widget(0).btn_action.isEnabled()
    assert not widget.busy


def test_naming_a_grid_goes_through_the_stage(widget, arctis, monkeypatch):
    written = []
    monkeypatch.setattr(
        arctis.sample_handling.magazine,
        "_write_slot_description",
        lambda slot: written.append((slot.name, slot.loaded_grid.name)),
    )
    row = widget._row_widget(2)
    row.name_edit.setText("grid-cedar")
    row.name_edit.editingFinished.emit()
    assert written == [("Slot-03", "grid-cedar")]
    assert (
        arctis.sample_handling.magazine.slots["Slot-03"].loaded_grid.name
        == "grid-cedar"
    )
    assert widget._row_widget(2).name_edit.text() == "grid-cedar"


def test_a_grid_cannot_be_unnamed(widget, arctis):
    row = widget._row_widget(0)
    row.name_edit.setText("")
    row.name_edit.editingFinished.emit()
    assert row.name_edit.text() == "Grid-01"
    assert (
        arctis.sample_handling.magazine.slots["Slot-01"].loaded_grid.name == "Grid-01"
    )


def test_the_host_can_lock_the_exchange_controls(widget):
    widget.set_controls_enabled(False)
    assert not widget.btn_inventory.isEnabled()
    assert not widget._row_widget(0).btn_action.isEnabled()
    assert "workflow" in widget._row_widget(0).btn_action.toolTip()
    widget.set_controls_enabled(True)
    assert widget._row_widget(0).btn_action.isEnabled()


class TestSampleView:
    def test_has_the_loader_only_when_there_is_one(self, qapp, arctis):
        view = FibsemSampleWidget(microscope=arctis)
        assert view.loader_widget is not None
        assert view.holder_widget.current_holder is arctis.sample_handling.holder

        plain, _ = utils.setup_session(manufacturer="Demo")
        assert FibsemSampleWidget(microscope=plain).loader_widget is None

    def test_an_exchange_repaints_the_holder(self, qapp, arctis):
        view = FibsemSampleWidget(microscope=arctis)
        view.loader_widget._synchronous = True
        view.loader_widget._row_widget(0).btn_action.click()
        assert view.holder_widget._row_widget(0).name_edit.text() == "Grid-01"

    def test_move_requests_pass_through(self, qapp, arctis):
        view = FibsemSampleWidget(microscope=arctis)
        received = []
        view.move_to_requested.connect(received.append)
        holder = view.holder_widget
        # Accept the slot move dialog as it opens: SEM at the FIB/SEM.
        holder._choose_move = lambda s: (SlotMove("SEM"), s.position)
        holder._row_widget(0).btn_move.click()
        assert (
            len(received) == 1
        )  # the compustage working slot is calibrated by construction


def test_a_rename_is_announced_before_the_loader_changes(widget, arctis):
    """A host keeping records under the name renames its record first, so the
    inventory sync that follows loader_changed finds it under the new name."""
    heard = []
    widget.grid_renamed.connect(lambda old, new: heard.append(("renamed", old, new)))
    widget.loader_changed.connect(lambda: heard.append(("changed",)))
    row = widget._row_widget(1)
    row.name_edit.setText("grid-birch")
    row.name_edit.editingFinished.emit()
    assert heard == [("renamed", "Grid-02", "grid-birch"), ("changed",)]


def test_the_host_can_refuse_a_rename(widget, arctis):
    asked = []

    def check(old, new):
        asked.append((old, new))
        return f"{old} cannot be renamed."

    widget.set_rename_check(check)
    renamed = []
    widget.grid_renamed.connect(lambda *a: renamed.append(a))
    row = widget._row_widget(0)
    row.name_edit.setText("grid-aspen")
    row.name_edit.editingFinished.emit()
    assert asked == [("Grid-01", "grid-aspen")]
    assert renamed == []
    assert (
        arctis.sample_handling.magazine.slots["Slot-01"].loaded_grid.name == "Grid-01"
    )
    assert widget._row_widget(0).name_edit.text() == "Grid-01"
    assert widget.status_label.text() == "Grid-01 cannot be renamed."


def test_a_name_the_hardware_does_not_take_is_put_back(widget, arctis, monkeypatch):
    def refuse(slot):
        raise RuntimeError("the name did not stick")

    monkeypatch.setattr(
        arctis.sample_handling.magazine, "_write_slot_description", refuse
    )
    renamed = []
    widget.grid_renamed.connect(lambda *a: renamed.append(a))
    row = widget._row_widget(0)
    row.name_edit.setText("grid-aspen")
    row.name_edit.editingFinished.emit()
    assert renamed == []
    assert (
        arctis.sample_handling.magazine.slots["Slot-01"].loaded_grid.name == "Grid-01"
    )
    assert widget._row_widget(0).name_edit.text() == "Grid-01"
    assert "did not stick" in widget.status_label.text()
