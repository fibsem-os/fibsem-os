"""The coating panels in Microscope tab > Sample, on the Arctis simulator."""

import os

import pytest

pytest.importorskip(
    "qtpy.QtWidgets"
)  # CI installs .[test] only; the UI extra is deliberate

import fibsem.config as cfg
from fibsem import utils
from fibsem.services.coating import CoatingProgress, CoatingStatus
from fibsem.ui.FibsemSampleWidget import FibsemSampleWidget
from fibsem.ui.widgets.coating_widget import CoatingWidget, progress_update
from tests.waiting import qt_wait_for


@pytest.fixture
def arctis():
    microscope, _ = utils.setup_session(
        manufacturer="Demo",
        config_path=os.path.join(
            cfg.SHIPPED_CONFIG_PATH, "sim-arctis-configuration.yaml"
        ),
    )
    return microscope


def test_the_sample_tab_shows_both_panels(qapp, arctis):
    widget = FibsemSampleWidget(microscope=arctis)
    coating = widget.coating_widget
    assert isinstance(coating, CoatingWidget)
    assert coating.sputter_panel is not None and coating.gis_panel is not None
    widget._teardown_connections()


def test_the_arctis_position_is_shown_not_edited(qapp, arctis):
    widget = CoatingWidget(microscope=arctis)
    assert widget.deposit_position.text() == "x 0 µm, y 0 µm, z −990 µm, tilt 10°"
    assert widget.gis_state.text() == "Retracted · Heater off · Closed"
    widget._teardown_connections()


def test_deposit_runs_the_service_command(qapp, arctis):
    widget = CoatingWidget(microscope=arctis)
    widget.deposit_seconds.setValue(2)
    widget.deposit_button.click()
    assert widget.deposit_button.text() == "Cancel"
    assert not widget.sputter_button.isEnabled()
    assert qt_wait_for(lambda: widget._running is None)
    assert widget.deposit_button.text() == "Deposit"
    assert arctis.coating.progress.get_value().status is CoatingStatus.FINISHED
    widget._teardown_connections()


def test_sputter_runs_the_service_command(qapp, arctis):
    widget = CoatingWidget(microscope=arctis)
    widget.sputter_seconds.setValue(4)
    widget.sputter_button.click()
    assert qt_wait_for(lambda: widget._running is None)
    assert arctis.devices["sputter_coater"].sim_runs[-1][0] == 4.0
    widget._teardown_connections()


def test_a_report_reads_as_its_step():
    running = progress_update(
        CoatingProgress(CoatingStatus.RUNNING, "Depositing", 12.0, 30.0)
    )
    assert running.message == "Depositing" and running.remaining_seconds == 12.0
    assert progress_update(CoatingProgress(CoatingStatus.FINISHED)).finished
    failed = progress_update(CoatingProgress(CoatingStatus.FAILED, error="stuck"))
    assert failed.is_failed and failed.message == "stuck"


def test_a_deposit_someone_else_started_shows_here(qapp, arctis, monkeypatch):
    """The agent's deposition, a run on the service from another thread: the
    panel shows Cancel, and Cancel stops it."""
    import threading

    widget = CoatingWidget(microscope=arctis)
    stopped = threading.Event()
    monkeypatch.setattr(arctis.coating, "stop", stopped.set)

    def deposit():
        with arctis.coating.runs.tracking("deposit"):
            stopped.wait(10)

    threading.Thread(target=deposit, daemon=True).start()
    assert qt_wait_for(lambda: widget.deposit_button.text() == "Cancel")
    assert widget.deposit_button.text() == "Cancel"
    assert widget._running is None, "not this panel's run"
    assert widget.deposit_button.isEnabled()
    assert not widget.sputter_button.isEnabled()

    widget.deposit_button.click()
    assert stopped.wait(5)
    assert qt_wait_for(lambda: widget.deposit_button.text() == "Deposit")
    assert widget.deposit_button.text() == "Deposit"
    assert widget.sputter_button.isEnabled()
    widget._teardown_connections()


def test_without_a_fixed_position_deposit_waits_for_a_grid_with_a_gis_position(
    qapp,
):
    from fibsem.structures.settings import GIS_DEPOSITION_POSITION, SampleGrid
    from tests.fixtures.demo_stage import demo_session

    arctis, _ = demo_session(compustage=False, config="sim-arctis-configuration.yaml")
    arctis.coating._position = None
    slots = list(arctis.sample_handling.holder.slots.values())
    slots[0].loaded_grid = SampleGrid(name="grid-a")
    slots[1].loaded_grid = SampleGrid(name="grid-b")
    slots[0].named_positions[GIS_DEPOSITION_POSITION] = (
        arctis.stage.position.get_value()
    )
    widget = CoatingWidget(microscope=arctis)
    combo = widget.deposit_grid
    assert combo is not None
    assert [combo.itemText(i) for i in range(combo.count())] == ["grid-a", "grid-b"]
    # Nothing chosen: the stage is over no calibrated slot.
    assert combo.currentIndex() == -1
    assert not widget.deposit_button.isEnabled()

    combo.setCurrentIndex(1)
    assert not widget.deposit_button.isEnabled()
    assert "No GIS position is saved" in widget.deposit_note.text()

    combo.setCurrentIndex(0)
    assert widget.deposit_button.isEnabled()
    assert not widget.deposit_note.text()
    assert widget._chosen_grid() == "grid-a"
    # Purge needs no grid: the stage doesn't move.
    assert widget.purge_button.isEnabled()
    widget._teardown_connections()
    arctis.disconnect()


def test_purge_runs_the_service_command(qapp, arctis):
    widget = CoatingWidget(microscope=arctis)
    widget.purge_seconds.setValue(1)
    widget.purge_button.click()
    assert qt_wait_for(lambda: arctis.devices["gis"].sim_purges == [1.0])
    assert qt_wait_for(lambda: widget.purge_button.isEnabled())
    widget._teardown_connections()
