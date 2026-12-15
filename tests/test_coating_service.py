"""The coating service on the Arctis simulator: a deposition's sequence and its
clean-up, a sputter coat, and the service built only where a device is."""

import math
import os
from copy import deepcopy
from dataclasses import replace

import pytest

import fibsem.config as cfg
from fibsem import utils
from fibsem.devices.core import SafetyHalted
from fibsem.services.coating import (
    ARCTIS_DEPOSITION_POSITION,
    CoatingStatus,
    position_text,
)
from fibsem.structures.settings import GIS_DEPOSITION_POSITION, SampleGrid
from fibsem.structures.system import InsertableDeviceState


@pytest.fixture
def arctis():
    microscope, _ = utils.setup_session(
        manufacturer="Demo",
        config_path=os.path.join(
            cfg.SHIPPED_CONFIG_PATH, "sim-arctis-configuration.yaml"
        ),
    )
    return microscope


def _moves(microscope, monkeypatch):
    moves = []
    movement = microscope.stage_movement
    move = movement.safe_absolute_stage_movement
    monkeypatch.setattr(
        movement,
        "safe_absolute_stage_movement",
        lambda position: (moves.append(position), move(position))[1],
    )
    return moves


def _calls(device, monkeypatch, names):
    calls = []
    for name in names:
        original = getattr(device, name)

        def record(*args, _name=name, _original=original, **kwargs):
            calls.append(_name)
            return _original(*args, **kwargs)

        monkeypatch.setattr(device, name, record)
    return calls


GIS_STEPS = ("insert", "heater_on", "open", "close", "retract")


def test_an_arctis_deposits_from_its_position_and_moves_back(arctis, monkeypatch):
    coating = arctis.coating
    gis = arctis.devices["gis"]
    start = arctis.stage.position.get_value()
    moves = _moves(arctis, monkeypatch)
    calls = _calls(gis, monkeypatch, GIS_STEPS)

    assert coating.deposition_position.get_value() == ARCTIS_DEPOSITION_POSITION
    assert coating.deposit(2) is CoatingStatus.FINISHED

    assert calls == list(GIS_STEPS)
    assert moves[0] == ARCTIS_DEPOSITION_POSITION
    assert moves[-1].z == pytest.approx(start.z)
    assert gis.state.get_value() is InsertableDeviceState.RETRACTED
    assert not gis.opened.get_value()
    assert coating.progress.get_value().status is CoatingStatus.FINISHED


def test_the_arctis_position_reads_as_its_numbers():
    assert position_text(ARCTIS_DEPOSITION_POSITION) == (
        "x 0 µm, y 0 µm, z −990 µm, t 10°"
    )
    assert position_text(None) == "the grid's GIS position"
    assert math.degrees(ARCTIS_DEPOSITION_POSITION.t) == pytest.approx(10)


def test_a_failed_deposition_closes_retracts_and_moves_back(arctis, monkeypatch):
    coating = arctis.coating
    gis = arctis.devices["gis"]
    moves = _moves(arctis, monkeypatch)

    def fail(seconds):
        raise RuntimeError("the valve stuck")

    monkeypatch.setattr(coating, "_wait", fail)
    with pytest.raises(RuntimeError, match="the valve stuck"):
        coating.deposit(2)

    assert not gis.opened.get_value()
    assert gis.state.get_value() is InsertableDeviceState.RETRACTED
    assert len(moves) == 2  # there, and back
    report = coating.progress.get_value()
    assert report.status is CoatingStatus.FAILED
    assert "the valve stuck" in report.error


def test_a_stop_closes_the_valve_early(arctis, monkeypatch):
    coating = arctis.coating
    gis = arctis.devices["gis"]
    waits = []

    def wait(seconds):
        waits.append(seconds)
        coating.stop()

    monkeypatch.setattr(coating, "_wait", wait)
    assert coating.deposit(10) is CoatingStatus.CANCELLED
    assert waits == [1.0]
    assert not gis.opened.get_value()
    assert gis.state.get_value() is InsertableDeviceState.RETRACTED


GRID = "grid-a"


def _without_a_fixed_position(microscope):
    """The simulator as an instrument with no fixed deposition position (a
    Hydra), with grid-a in slot 1 and a GIS position saved for that slot, 100 um
    from where the stage is."""
    microscope.coating._position = None
    slot = next(iter(microscope.sample_handling.holder.slots.values()))
    slot.loaded_grid = SampleGrid(name=GRID)
    here = microscope.stage.position.get_value()
    slot.position = deepcopy(here)
    gis = replace(here, x=here.x + 100e-6)
    slot.named_positions[GIS_DEPOSITION_POSITION] = gis
    return slot, here, gis


def test_without_a_fixed_position_it_deposits_from_the_grids_and_moves_back(
    arctis, monkeypatch
):
    coating = arctis.coating
    _, here, gis = _without_a_fixed_position(arctis)
    moves = _moves(arctis, monkeypatch)
    assert "deposition_position" not in coating.parameters or (
        coating.deposition_position.get_value() is None
    )
    assert coating.deposit(1, grid=GRID) is CoatingStatus.FINISHED
    assert moves[0] == gis
    assert moves[-1].x == pytest.approx(here.x)


def test_without_a_grid_it_uses_the_slot_the_stage_is_over(arctis, monkeypatch):
    coating = arctis.coating
    slot, _, gis = _without_a_fixed_position(arctis)
    over = arctis.sample_handling.slot_at_position(arctis.stage.position.get_value())
    assert over is slot
    moves = _moves(arctis, monkeypatch)
    assert coating.deposit(1) is CoatingStatus.FINISHED
    assert moves[0] == gis


def test_without_a_fixed_position_it_refuses_before_anything_moves(arctis, monkeypatch):
    coating = arctis.coating
    slot, _, _ = _without_a_fixed_position(arctis)
    calls = _calls(arctis.devices["gis"], monkeypatch, GIS_STEPS)
    moves = _moves(arctis, monkeypatch)

    with pytest.raises(ValueError, match="not in a holder slot"):
        coating.deposit(1, grid="grid-z")
    del slot.named_positions[GIS_DEPOSITION_POSITION]
    with pytest.raises(ValueError, match="No GIS deposition position is saved"):
        coating.deposit(1, grid=GRID)
    assert calls == []
    assert moves == []


def test_it_refuses_where_the_stage_did_not_arrive(arctis, monkeypatch):
    coating = arctis.coating
    _without_a_fixed_position(arctis)
    calls = _calls(arctis.devices["gis"], monkeypatch, GIS_STEPS)
    movement = arctis.stage_movement
    monkeypatch.setattr(movement, "safe_absolute_stage_movement", lambda p: None)
    with pytest.raises(RuntimeError, match="did not reach the deposition position"):
        coating.deposit(1, grid=GRID)
    assert calls == []


def _a_stage_that_links(microscope, monkeypatch, linked):
    """The simulator's stage as one that can be linked (not a compustage),
    reading *linked*."""
    stage = microscope.stage
    monkeypatch.setattr(stage, "compustage", False)
    monkeypatch.setattr(stage, "sim_linked", linked)
    stage.bind_implemented("linked")


def test_it_refuses_an_unlinked_stage_before_anything_moves(arctis, monkeypatch):
    coating = arctis.coating
    _without_a_fixed_position(arctis)
    _a_stage_that_links(arctis, monkeypatch, linked=False)
    calls = _calls(arctis.devices["gis"], monkeypatch, GIS_STEPS)
    moves = _moves(arctis, monkeypatch)
    with pytest.raises(RuntimeError, match="stage is not linked"):
        coating.deposit(1, grid=GRID)
    assert calls == []
    assert moves == []
    assert coating.progress.get_value().status is CoatingStatus.FAILED


def test_a_linked_stage_deposits(arctis, monkeypatch):
    coating = arctis.coating
    _without_a_fixed_position(arctis)
    _a_stage_that_links(arctis, monkeypatch, linked=True)
    calls = _calls(arctis.devices["gis"], monkeypatch, GIS_STEPS)
    assert coating.deposit(1, grid=GRID) is CoatingStatus.FINISHED
    assert calls == list(GIS_STEPS)


def test_a_link_that_cannot_be_read_is_refused(arctis, monkeypatch):
    coating = arctis.coating
    _without_a_fixed_position(arctis)
    _a_stage_that_links(arctis, monkeypatch, linked=True)
    calls = _calls(arctis.devices["gis"], monkeypatch, GIS_STEPS)

    def broken():
        raise OSError("no answer")

    monkeypatch.setattr(arctis.stage.linked, "get_value", broken)
    with pytest.raises(RuntimeError, match="Can't read whether the stage is linked"):
        coating.deposit(1, grid=GRID)
    assert calls == []


def test_it_refuses_with_the_objective_in(arctis, monkeypatch):
    coating = arctis.coating
    gis = arctis.devices["gis"]
    _without_a_fixed_position(arctis)
    calls = _calls(gis, monkeypatch, GIS_STEPS)
    # The objective goes in after the move, which retracts it.
    move = coating._move_to

    def move_then_insert(position):
        move(position)
        arctis.fm.objective.insert()

    monkeypatch.setattr(coating, "_move_to", move_then_insert)
    with pytest.raises(RuntimeError, match="FM objective is inserted"):
        coating.deposit(1, grid=GRID)
    assert calls == []
    assert coating.progress.get_value().status is CoatingStatus.FAILED


def test_it_refuses_when_the_objective_cannot_be_read(arctis, monkeypatch):
    coating = arctis.coating
    _without_a_fixed_position(arctis)
    calls = _calls(arctis.devices["gis"], monkeypatch, GIS_STEPS)
    monkeypatch.setattr(coating, "_move_to", lambda position: None)
    monkeypatch.setattr(coating, "_refuse_away_from", lambda target: None)

    def unreachable(self):
        raise ConnectionError("the FM computer does not answer")

    monkeypatch.setattr(type(arctis.fm.objective), "state", property(unreachable))
    with pytest.raises(RuntimeError, match="Can't read the FM objective"):
        coating.deposit(1, grid=GRID)
    assert calls == []


def test_at_a_fixed_position_the_objective_is_retracted_first(arctis):
    arctis.fm.objective.insert()
    assert arctis.coating.deposit(1) is CoatingStatus.FINISHED
    assert arctis.fm.objective.state is InsertableDeviceState.RETRACTED


def test_an_objective_already_out_is_not_retracted_again(arctis, monkeypatch):
    assert arctis.fm.objective.state is InsertableDeviceState.RETRACTED
    calls = _calls(arctis.fm.objective, monkeypatch, ["retract"])
    assert arctis.coating.deposit(1) is CoatingStatus.FINISHED
    assert calls == []


def test_an_objective_that_cannot_be_read_is_retracted_before_the_move(
    arctis, monkeypatch
):
    calls = _calls(arctis.fm.objective, monkeypatch, ["retract"])

    def unreachable(self):
        raise ConnectionError("the FM computer does not answer")

    monkeypatch.setattr(type(arctis.fm.objective), "state", property(unreachable))
    arctis.coating._move_to(arctis.stage.position.get_value())
    assert calls == ["retract"]


def test_a_sputter_coat_runs_at_the_current_asked(arctis):
    coater = arctis.devices["sputter_coater"]
    assert arctis.coating.sputter(3, current=2e-7) is CoatingStatus.FINISHED
    assert coater.sim_runs == [(3.0, None, 2e-7)]


def test_a_deposition_refuses_no_time(arctis):
    with pytest.raises(ValueError):
        arctis.coating.deposit(0)


def test_no_gis_and_no_coater_means_no_coating():
    microscope, _ = utils.setup_session(manufacturer="Demo")
    if "gis" in microscope.devices or "sputter_coater" in microscope.devices:
        pytest.skip("the default simulator lists a GIS or a coater")
    assert microscope.coating is None
    assert "coating" not in microscope.services


def test_the_agent_may_coat_but_never_drive_the_devices_one_by_one(arctis):
    from fibsem.server.access.blocklist import blocked

    for command in ("deposit", "sputter", "stop"):
        assert blocked(arctis.coating, "command", command) is None
    assert blocked(arctis.devices["gis"], "command", "open")
    assert blocked(arctis.devices["sputter_coater"], "command", "run")


def test_a_purge_warms_and_purges_with_the_needle_out_before_inserting(
    arctis, monkeypatch
):
    coating = arctis.coating
    gis = arctis.devices["gis"]
    _without_a_fixed_position(arctis)
    calls = _calls(gis, monkeypatch, ("heater_on", "purge", "insert", "open"))
    assert coating.deposit(1, grid=GRID, purge_seconds=2) is CoatingStatus.FINISHED
    assert calls == ["heater_on", "purge", "insert", "open"]
    assert gis.sim_purges == [2.0]


def test_no_purge_by_default(arctis):
    gis = arctis.devices["gis"]
    assert arctis.coating.deposit(1) is CoatingStatus.FINISHED
    assert gis.sim_purges == []


def test_a_purge_on_its_own_leaves_the_needle_out_and_the_stage_put(
    arctis, monkeypatch
):
    gis = arctis.devices["gis"]
    moves = _moves(arctis, monkeypatch)
    assert arctis.coating.purge(3) is CoatingStatus.FINISHED
    assert gis.sim_purges == [3.0]
    assert gis.state.get_value() is InsertableDeviceState.RETRACTED
    assert not gis.opened.get_value()
    assert moves == []


def test_a_purge_refuses_with_the_needle_in(arctis):
    gis = arctis.devices["gis"]
    gis.insert()
    with pytest.raises(RuntimeError, match="retract the needle"):
        arctis.coating.purge(1)
    assert arctis.coating.progress.get_value().status is CoatingStatus.FAILED


def test_a_safety_halt_closes_the_valve_and_retracts_the_needle(arctis, monkeypatch):
    coating = arctis.coating
    gis = arctis.devices["gis"]
    _without_a_fixed_position(arctis)
    waits = []

    def halt_while_open(seconds):
        waits.append(seconds)
        assert gis.opened.get_value()
        gis.safety_halt.set("a test")

    monkeypatch.setattr(coating, "_wait", halt_while_open)
    try:
        with pytest.raises(SafetyHalted, match="valve is closed"):
            coating.deposit(30, grid=GRID)
        assert waits == [1.0]  # the wait ends at the next poll
        assert not gis.opened.get_value()
        assert gis.state.get_value() is InsertableDeviceState.RETRACTED
        assert coating.progress.get_value().status is CoatingStatus.FAILED
    finally:
        gis.safety_halt.clear()


def test_close_retract_and_stop_run_during_a_safety_halt(arctis):
    gis = arctis.devices["gis"]
    gis.insert()
    gis.open()
    gis.safety_halt.set("a test")
    try:
        gis.close()
        gis.retract()
        arctis.coating.stop()
        with pytest.raises(SafetyHalted):
            gis.insert()
    finally:
        gis.safety_halt.clear()
    assert not gis.opened.get_value()
    assert gis.state.get_value() is InsertableDeviceState.RETRACTED
