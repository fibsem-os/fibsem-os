"""The loader magazine, the Demo autoloader, and ``Stage.grid_inventory()``.

Two hardware shapes, one query. On a compustage the inventory is the loader's
magazine and "loaded" is whichever grid sits in the holder's working slot; on a
fixed holder the inventory is the holder itself and every present grid is in the
beam. Nothing here is cached: every answer is re-derived from the slots.
"""

import logging
from types import SimpleNamespace

import pytest

from fibsem.devices.sample_loader import GridExchangeError, StageSample
from fibsem.drivers.demo import devices as demo_devices
from fibsem.services import sample_handling as stage_module
from fibsem.services.sample_handling import (
    BUILTIN_HOLDER_NAME,
    BUILTIN_SLOT_NAME,
    DeviceGridMagazine,
    GridMagazine,
    GridSlotState,
    bind_sample_handling,
)
from fibsem.structures.settings import (
    FibsemStagePosition,
    GridSlot,
    SampleGrid,
    SampleHolder,
    SlotCalibration,
)
from tests.fixtures.demo_stage import demo_grid_loader, demo_session

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _compustage_demo():
    microscope, _ = demo_session(compustage=True)
    microscope.sample_handling = bind_sample_handling(microscope)
    return microscope


def _fixed_demo():
    microscope, _ = demo_session(compustage=False)
    microscope.sample_handling = bind_sample_handling(microscope)
    return microscope


def _with_magazine(microscope, occupied=(1, 2, 5), names=None) -> DeviceGridMagazine:
    loader = demo_grid_loader(microscope, capacity=12, occupied=occupied, names=names)
    microscope.sample_handling.magazine = loader
    return loader


def _entry(microscope, slot_name):
    return next(
        e
        for e in microscope.sample_handling.grid_inventory()
        if e.slot_name == slot_name
    )


# ---------------------------------------------------------------------------
# GridSlot: magazine slots have no position
# ---------------------------------------------------------------------------


class TestGridSlotPosition:
    def test_position_is_optional(self):
        slot = GridSlot(name="Slot-01", index=0)
        assert slot.position is None

    def test_roundtrip_without_position(self):
        slot = GridSlot(name="Slot-03", index=2, loaded_grid=SampleGrid(name="g"))
        again = GridSlot.from_dict(slot.to_dict())
        assert again.position is None
        assert again.loaded_grid.name == "g"

    def test_roundtrip_with_position_still_names_it(self):
        slot = GridSlot(
            name="Slot-01", index=0, position=FibsemStagePosition(x=1e-3, y=0, z=0)
        )
        again = GridSlot.from_dict(slot.to_dict())
        assert again.position.name == "Slot-01"


# ---------------------------------------------------------------------------
# The magazine
# ---------------------------------------------------------------------------


class TestMagazine:
    def test_capacity_slots_without_positions(self):
        microscope = _compustage_demo()
        loader = GridMagazine(microscope, capacity=4)
        assert list(loader.slots) == ["Slot-01", "Slot-02", "Slot-03", "Slot-04"]
        assert all(s.position is None for s in loader.slots.values())
        assert loader.loaded_magazine_slots == []

    def test_demo_occupancy_and_default_names(self):
        microscope = _compustage_demo()
        loader = _with_magazine(microscope, occupied=(1, 2, 5), names={2: "grid-birch"})
        names = {s.name: s.loaded_grid.name for s in loader.loaded_magazine_slots}
        assert names == {
            "Slot-01": "Grid-01",
            "Slot-02": "grid-birch",
            "Slot-05": "Grid-05",
        }
        assert loader.slots["Slot-03"].loaded_grid is None

    def test_demo_names_accept_string_keys_as_yaml_gives_them(self):
        microscope = _compustage_demo()
        loader = _with_magazine(microscope, occupied=(7,), names={"7": "grid-fir"})
        assert loader.slots["Slot-07"].loaded_grid.name == "grid-fir"

    def test_demo_occupied_outside_capacity_refused(self):
        microscope = _compustage_demo()
        with pytest.raises(ValueError):
            demo_grid_loader(microscope, capacity=4, occupied=(5,))

    def test_run_inventory_reports_occupied_slots(self):
        microscope = _compustage_demo()
        loader = _with_magazine(microscope)
        assert [s.name for s in loader.run_inventory()] == [
            "Slot-01",
            "Slot-02",
            "Slot-05",
        ]

    def test_assign_and_find_grid(self):
        microscope = _compustage_demo()
        loader = _with_magazine(microscope)
        # a grid in slot 5, renamed: the device writes the name to the slot
        loader.assign_grid("Slot-05", SampleGrid(name="grid-cedar"))
        assert loader.find_grid("grid-cedar") is loader.slots["Slot-05"]
        loader.assign_grid("Slot-05", None)
        assert loader.find_grid("grid-cedar") is None

    def test_assign_to_unknown_slot_raises(self):
        microscope = _compustage_demo()
        loader = _with_magazine(microscope)
        with pytest.raises(GridExchangeError):
            loader.assign_grid("Slot-99", SampleGrid(name="x"))


# ---------------------------------------------------------------------------
# Exchange: magazine <-> working slot
# ---------------------------------------------------------------------------


class TestExchange:
    def test_load_puts_the_same_grid_object_in_the_working_slot(self):
        microscope = _compustage_demo()
        loader = _with_magazine(microscope)
        grid = loader.load_grid("Slot-02")
        working = microscope.sample_handling.holder.slots[BUILTIN_SLOT_NAME]
        assert working.loaded_grid is grid
        # the magazine slot is the grid's home; it keeps the grid while it is loaded
        assert loader.slots["Slot-02"].loaded_grid is grid

    def test_load_another_grid_exchanges(self):
        microscope = _compustage_demo()
        loader = _with_magazine(microscope)
        loader.load_grid("Slot-01")
        loader.load_grid("Slot-05")
        working = microscope.sample_handling.holder.slots[BUILTIN_SLOT_NAME]
        assert working.loaded_grid.name == "Grid-05"
        assert loader.slots["Slot-01"].loaded_grid.name == "Grid-01"  # still present

    def test_load_same_grid_is_a_noop(self):
        microscope = _compustage_demo()
        loader = _with_magazine(microscope)
        loader.load_grid("Slot-02")
        loader.device.fail_next_exchange = True  # would raise if an exchange happened
        loader.load_grid("Slot-02")
        assert loader.device.fail_next_exchange is True

    def test_unload_clears_the_working_slot(self):
        microscope = _compustage_demo()
        loader = _with_magazine(microscope)
        loader.load_grid("Slot-02")
        loader.unload_grid()
        assert (
            microscope.sample_handling.holder.slots[BUILTIN_SLOT_NAME].loaded_grid
            is None
        )
        assert loader.slots["Slot-02"].loaded_grid is not None

    def test_unload_when_empty_is_a_noop(self):
        microscope = _compustage_demo()
        loader = _with_magazine(microscope)
        loader.device.fail_next_exchange = True
        loader.unload_grid()
        assert loader.device.fail_next_exchange is True

    def test_load_empty_slot_raises(self):
        microscope = _compustage_demo()
        loader = _with_magazine(microscope)
        with pytest.raises(GridExchangeError):
            loader.load_grid("Slot-03")

    def test_failed_exchange_raises_and_leaves_state_untouched(self):
        microscope = _compustage_demo()
        loader = _with_magazine(microscope)
        loader.load_grid("Slot-01")
        loader.device.fail_next_exchange = True
        with pytest.raises(GridExchangeError):
            loader.load_grid("Slot-02")
        working = microscope.sample_handling.holder.slots[BUILTIN_SLOT_NAME]
        # the unload half of the exchange failed, so Grid-01 is still loaded
        assert working.loaded_grid.name == "Grid-01"
        assert loader.device.fail_next_exchange is False

    def test_exchanges_are_on_the_record(self):
        """A load and an unload are events, as a stage move is."""
        microscope = _compustage_demo()
        loader = _with_magazine(microscope)
        recorded = []
        microscope.session.record_signal.connect(lambda k, p: recorded.append((k, p)))
        loader.load_grid("Slot-01")
        loader.load_grid("Slot-05")  # an exchange: unload Grid-01, load Grid-05
        loader.load_grid("Slot-05")  # already loaded: nothing to record
        loader.device.fail_next_exchange = True
        with pytest.raises(GridExchangeError):
            loader.unload_grid()
        kinds = [(k, p["grid"], p["slot"], p["error"]) for k, p in recorded]
        assert kinds == [
            ("grid_loaded", "Grid-01", "Slot-01", None),
            ("grid_unloaded", "Grid-01", "Slot-01", None),
            ("grid_loaded", "Grid-05", "Slot-05", None),
            ("grid_unloaded", "Grid-05", "Slot-05", kinds[-1][3]),
        ]
        assert kinds[-1][3].startswith("GridExchangeError")
        working = microscope.sample_handling.holder.slots["Shuttle"].name
        assert all(p["working_slot"] == working for _, p in recorded)


# ---------------------------------------------------------------------------
# Stage.grid_inventory()
# ---------------------------------------------------------------------------


class TestInventoryWithLoader:
    def test_one_row_per_magazine_slot(self):
        microscope = _compustage_demo()
        _with_magazine(microscope)
        rows = microscope.sample_handling.grid_inventory()
        assert len(rows) == 12
        assert {r.source for r in rows} == {"magazine"}
        assert [r.slot_name for r in rows[:3]] == ["Slot-01", "Slot-02", "Slot-03"]

    def test_present_and_in_beam_are_separate(self):
        microscope = _compustage_demo()
        loader = _with_magazine(microscope)
        loader.load_grid("Slot-02")
        one, two, three = (_entry(microscope, f"Slot-0{i}") for i in (1, 2, 3))
        assert (one.present, one.loaded) == (True, False)
        assert (two.present, two.loaded) == (True, True)
        assert (three.present, three.loaded, three.name) == (False, False, None)

    def test_in_beam_follows_the_holder_not_a_cache(self):
        microscope = _compustage_demo()
        loader = _with_magazine(microscope)
        loader.load_grid("Slot-02")
        # an operator hand-loads something else: the inventory must say so
        microscope.sample_handling.holder.slots[
            BUILTIN_SLOT_NAME
        ].loaded_grid = loader.slots["Slot-05"].loaded_grid
        assert _entry(microscope, "Slot-02").loaded is False
        assert _entry(microscope, "Slot-05").loaded is True


class TestUnscannedMagazine:
    """A magazine as the Arctis reads one after it has been undocked: every slot
    unknown and no grid in any, until a scan finds them."""

    @staticmethod
    def _unscanned(microscope, scan_delay=0.0) -> DeviceGridMagazine:
        loader = demo_grid_loader(
            microscope,
            capacity=12,
            occupied=(1, 2, 5),
            names={2: "grid-elm"},
            start_unscanned=True,
            scan_delay=scan_delay,
        )
        microscope.sample_handling.magazine = loader
        return loader

    def test_every_slot_reads_unknown_with_no_grid(self):
        microscope = _compustage_demo()
        self._unscanned(microscope)
        rows = microscope.sample_handling.grid_inventory()
        assert {r.state for r in rows} == {GridSlotState.UNKNOWN}
        assert not any(r.present or r.name for r in rows)

    def test_a_read_does_not_scan(self):
        microscope = _compustage_demo()
        loader = self._unscanned(microscope)
        rows = microscope.sample_handling.get_inventory()
        assert {r.state for r in rows} == {GridSlotState.UNKNOWN}
        assert loader.loaded_magazine_slots == []

    def test_a_scan_finds_the_grids_under_their_names(self):
        microscope = _compustage_demo()
        self._unscanned(microscope)
        rows = microscope.sample_handling.run_inventory()
        assert [(r.slot_name, r.name) for r in rows if r.present] == [
            ("Slot-01", "Grid-01"),
            ("Slot-02", "grid-elm"),
            ("Slot-05", "Grid-05"),
        ]
        assert _entry(microscope, "Slot-03").state is GridSlotState.EMPTY

    def test_a_grid_cannot_be_loaded_before_the_scan(self):
        microscope = _compustage_demo()
        self._unscanned(microscope)
        with pytest.raises(GridExchangeError, match="not in the magazine"):
            microscope.sample_handling.ensure_loaded("Grid-01")
        microscope.sample_handling.run_inventory()
        microscope.sample_handling.ensure_loaded("Grid-01")
        assert _entry(microscope, "Slot-01").loaded

    def test_the_scan_waits_through_sim_sleep(self, monkeypatch):
        slept = []
        monkeypatch.setattr(demo_devices, "sim_sleep", slept.append)
        microscope = _compustage_demo()
        self._unscanned(microscope, scan_delay=10.0)
        microscope.sample_handling.get_inventory()
        assert slept == []  # a read is instant
        microscope.sample_handling.run_inventory()
        assert slept == [10.0]


class TestInventoryOnFixedHolder:
    def test_rows_are_holder_slots_and_present_means_in_beam(self):
        microscope = _fixed_demo()
        holder = microscope.sample_handling.holder
        holder.slots["Slot-01"].loaded_grid = SampleGrid(name="grid-aspen")
        rows = microscope.sample_handling.grid_inventory()
        assert len(rows) == len(holder.slots)
        assert {r.source for r in rows} == {"holder"}
        first = _entry(microscope, "Slot-01")
        assert (first.name, first.present, first.loaded) == ("grid-aspen", True, True)
        second = _entry(microscope, "Slot-02")
        assert (second.name, second.present, second.loaded) == (None, False, False)


# ---------------------------------------------------------------------------
# bind_sample_handling wires the right loader
# ---------------------------------------------------------------------------


class TestCreateSampleStage:
    def test_compustage_demo_builds_the_loader_from_sim_config(self):
        microscope, _ = demo_session(
            compustage=True,
            sim={
                "loader": {"capacity": 6, "occupied": [1, 4], "names": {4: "grid-elm"}}
            },
        )
        stage = bind_sample_handling(microscope)
        assert isinstance(stage.magazine, DeviceGridMagazine)
        assert stage.magazine.capacity == 6
        assert [s.loaded_grid.name for s in stage.magazine.loaded_magazine_slots] == [
            "Grid-01",
            "grid-elm",
        ]

    def test_compustage_demo_can_start_unscanned(self):
        microscope, _ = demo_session(
            compustage=True,
            sim={
                "loader": {
                    "occupied": [1, 4],
                    "start_unscanned": True,
                    "scan_delay": 10.0,
                }
            },
        )
        stage = bind_sample_handling(microscope)
        assert stage.magazine.device.scan_delay == 10.0
        assert stage.magazine.loaded_magazine_slots == []
        stage.run_inventory()
        assert [s.loaded_grid.name for s in stage.magazine.loaded_magazine_slots] == [
            "Grid-01",
            "Grid-04",
        ]

    @staticmethod
    def _captured_working_slot(
        microscope, x=150e-6, pre_tilt=None, name=BUILTIN_HOLDER_NAME
    ):
        """The built-in holder in the configuration, its slot captured at x."""
        stage = microscope.system.stage
        slot = GridSlot(
            name="Slot-01",
            index=0,
            position=FibsemStagePosition(name="Slot-01", x=x, y=-50e-6, z=20e-6),
            calibration=SlotCalibration(
                orientation="SEM",
                pre_tilt=float(
                    stage.shuttle_pre_tilt if pre_tilt is None else pre_tilt
                ),
                rotation_reference=float(stage.rotation_reference),
                captured_at="2026-10-02T12:00:00",
                fibsem_version="test",
            ),
        )
        stage.holders = {
            name: SampleHolder(
                pre_tilt=float(stage.shuttle_pre_tilt),
                name=name,
                capacity=1,
                slots={"Slot-01": slot},
            )
        }

    def test_compustage_working_slot_is_the_origin_until_calibrated(self):
        microscope = _compustage_demo()
        slot = microscope.sample_handling.holder.slots[BUILTIN_SLOT_NAME]
        assert (slot.position.x, slot.position.y, slot.position.z) == (0.0, 0.0, 0.0)
        assert slot.calibration.is_builtin

    def test_a_working_slot_saved_under_the_old_name_is_kept(self):
        """Configurations written before the neutral name keyed the built-in holder
        "CompuStage Holder"; its calibration is read and renamed, not dropped."""
        microscope, _ = demo_session(compustage=True)
        self._captured_working_slot(microscope, name="CompuStage Holder")
        stage = bind_sample_handling(microscope)
        (slot,) = stage.holder.slots.values()
        assert stage.holder.name == BUILTIN_HOLDER_NAME
        assert stage.holder_is_builtin
        assert slot.position.x == 150e-6
        assert not slot.calibration.is_builtin
        assert set(microscope.system.stage.holders) == {BUILTIN_HOLDER_NAME}

    def test_compustage_uses_a_captured_working_slot(self):
        microscope, _ = demo_session(compustage=True)
        self._captured_working_slot(microscope)
        stage = bind_sample_handling(microscope)
        (slot,) = stage.holder.slots.values()
        assert stage.holder.name == BUILTIN_HOLDER_NAME
        assert (slot.position.x, slot.position.y, slot.position.z) == (
            150e-6,
            -50e-6,
            20e-6,
        )
        assert not slot.calibration.is_builtin
        assert slot.loaded_grid is None  # occupancy is the session's, not copied

    def test_the_shuttle_slot_has_its_own_name(self):
        """Not "Slot-01", the loader's first magazine slot too."""
        microscope = _compustage_demo()
        loader = _with_magazine(microscope)
        assert list(microscope.sample_handling.holder.slots) == [BUILTIN_SLOT_NAME]
        assert BUILTIN_SLOT_NAME not in loader.slots
        # A script that names it the old way still reaches it.
        microscope.sample_handling.ensure_loaded("Grid-01")
        microscope.sample_handling.move_to_slot("Slot-01")
        assert microscope.sample_handling.current_slot.name == BUILTIN_SLOT_NAME

    def test_occupancy_recorded_under_the_old_name_comes_back(self):
        microscope = _compustage_demo()
        holder = microscope.sample_handling.holder
        recorded = {"Slot-01": SampleGrid(name="grid-aspen").to_dict()}
        state = SimpleNamespace(load_section=lambda section, migrate=None: recorded)
        assert stage_module.load_holder_occupancy(holder, state)
        assert holder.slots[BUILTIN_SLOT_NAME].loaded_grid.name == "grid-aspen"

    def test_compustage_drops_a_working_slot_captured_at_another_pre_tilt(self, caplog):
        microscope, _ = demo_session(compustage=True)
        self._captured_working_slot(microscope, pre_tilt=12.0)
        # setup_session configures the root logger; listen after it has
        logging.getLogger().addHandler(caplog.handler)
        try:
            stage = bind_sample_handling(microscope)
        finally:
            logging.getLogger().removeHandler(caplog.handler)
        slot = stage.holder.slots[BUILTIN_SLOT_NAME]
        assert slot.position.x == 0.0 and slot.calibration.is_builtin
        assert "Using the stage origin" in caplog.text

    def test_compustage_demo_without_loader_block_has_an_empty_magazine(self):
        microscope = _compustage_demo()
        assert isinstance(microscope.sample_handling.magazine, DeviceGridMagazine)
        assert microscope.sample_handling.magazine.loaded_magazine_slots == []

    def test_fixed_holder_has_no_loader(self):
        microscope = _fixed_demo()
        assert microscope.sample_handling.magazine is None


# ---------------------------------------------------------------------------
# Stage.ensure_loaded / unload: the one "make reachable" primitive
# ---------------------------------------------------------------------------


class TestEnsureLoadedWithLoader:
    def test_exchange_when_not_in_beam(self):
        microscope = _compustage_demo()
        loader = _with_magazine(microscope, names={2: "grid-birch"})
        slot = microscope.sample_handling.ensure_loaded("grid-birch")
        assert slot is loader.working_slot
        assert slot.loaded_grid.name == "grid-birch"
        assert [g.name for g in microscope.sample_handling.loaded_grids] == [
            "grid-birch"
        ]

    def test_noop_when_already_in_beam(self):
        microscope = _compustage_demo()
        loader = _with_magazine(microscope, names={2: "grid-birch"})
        microscope.sample_handling.ensure_loaded("grid-birch")
        loader.device.fail_next_exchange = True  # would raise if anything moved
        microscope.sample_handling.ensure_loaded("grid-birch")
        assert loader.device.fail_next_exchange is True

    def test_unknown_grid_raises(self):
        microscope = _compustage_demo()
        _with_magazine(microscope)
        with pytest.raises(GridExchangeError, match="not in the magazine"):
            microscope.sample_handling.ensure_loaded("grid-nowhere")

    def test_hardware_failure_propagates(self):
        microscope = _compustage_demo()
        loader = _with_magazine(microscope)
        loader.device.fail_next_exchange = True
        with pytest.raises(GridExchangeError):
            microscope.sample_handling.ensure_loaded("Grid-01")
        assert microscope.sample_handling.loaded_grids == []

    def test_does_not_move_the_stage(self):
        microscope = _compustage_demo()
        _with_magazine(microscope)
        before = microscope.stage.position.get_value()
        microscope.sample_handling.ensure_loaded("Grid-01")
        assert microscope.stage.position.get_value().is_close2(before, tol=1e-9)

    def test_unload_retracts(self):
        microscope = _compustage_demo()
        _with_magazine(microscope)
        microscope.sample_handling.ensure_loaded("Grid-01")
        microscope.sample_handling.unload()
        assert microscope.sample_handling.loaded_grids == []


class TestEnsureLoadedOnFixedHolder:
    def test_present_grid_is_already_reachable(self):
        microscope = _fixed_demo()
        holder = microscope.sample_handling.holder
        holder.slots["Slot-02"].loaded_grid = SampleGrid(name="grid-aspen")
        holder.slots["Slot-02"].position = FibsemStagePosition(
            name="Slot-02", x=3e-3, y=0.0, z=4e-3, r=0.0, t=0.0
        )
        before = microscope.stage.position.get_value()
        slot = microscope.sample_handling.ensure_loaded("grid-aspen")
        assert slot is holder.slots["Slot-02"]
        assert microscope.stage.position.get_value().is_close2(before, tol=1e-9)

    def test_present_but_uncalibrated_slot_is_refused(self):
        microscope = _fixed_demo()
        microscope.sample_handling.holder.slots["Slot-01"].loaded_grid = SampleGrid(
            name="g"
        )
        with pytest.raises(GridExchangeError, match="Calibrate slot positions"):
            microscope.sample_handling.ensure_loaded("g")

    def test_absent_grid_raises_with_a_manual_instruction(self):
        microscope = _fixed_demo()
        with pytest.raises(GridExchangeError, match="Place it in the holder"):
            microscope.sample_handling.ensure_loaded("grid-aspen")

    def test_unload_is_a_noop(self):
        microscope = _fixed_demo()
        microscope.sample_handling.holder.slots["Slot-01"].loaded_grid = SampleGrid(
            name="g"
        )
        microscope.sample_handling.unload()
        assert (
            microscope.sample_handling.holder.slots["Slot-01"].loaded_grid is not None
        )

    def test_move_to_grid_resolves_the_slot(self):
        microscope = _fixed_demo()
        holder = microscope.sample_handling.holder
        holder.slots["Slot-02"].loaded_grid = SampleGrid(name="grid-aspen")
        holder.slots["Slot-02"].position = FibsemStagePosition(
            name="Slot-02", x=3e-3, y=-2e-3, z=4e-3, r=0.0, t=0.0
        )
        microscope.sample_handling.move_to_grid("grid-aspen")
        pos = microscope.stage.position.get_value()
        assert abs(pos.x - 3e-3) < 1e-9 and abs(pos.y + 2e-3) < 1e-9

    def test_move_to_grid_unknown_raises(self):
        microscope = _fixed_demo()
        with pytest.raises(ValueError):
            microscope.sample_handling.move_to_grid("grid-nowhere")


# ---------------------------------------------------------------------------
# Stage.assign_grid / run_inventory: naming on either shape
# ---------------------------------------------------------------------------


class TestAssignGrid:
    def test_with_loader_names_the_magazine_slot(self):
        microscope = _compustage_demo()
        loader = _with_magazine(microscope)
        microscope.sample_handling.assign_grid("Slot-05", SampleGrid(name="grid-cedar"))
        assert loader.slots["Slot-05"].loaded_grid.name == "grid-cedar"
        assert _entry(microscope, "Slot-05").present is True

    def test_on_fixed_holder_names_the_slot_and_saves_the_occupancy(self):
        microscope = _fixed_demo()
        microscope.sample_handling.assign_grid(
            "Slot-02", SampleGrid(name="grid-birch"), persist=True
        )
        assert _entry(microscope, "Slot-02").name == "grid-birch"
        # the next session's holder picks it up; the calibration file is untouched
        again = _fixed_demo()
        assert (
            again.sample_handling.holder.slots["Slot-02"].loaded_grid.name
            == "grid-birch"
        )

    def test_on_fixed_holder_a_script_does_not_persist(self):
        """Persisting is the application's to ask for; a script names a grid for
        its own run and leaves what the operator declared alone."""
        from fibsem.session_state import session_state_for

        microscope = _fixed_demo()
        microscope.sample_handling.assign_grid("Slot-01", SampleGrid(name="g"))
        assert not session_state_for(microscope).path.exists()
        assert _fixed_demo().sample_handling.holder.slots["Slot-01"].loaded_grid is None

    def test_on_fixed_holder_clearing_persists_too(self):
        microscope = _fixed_demo()
        microscope.sample_handling.assign_grid(
            "Slot-01", SampleGrid(name="g"), persist=True
        )
        microscope.sample_handling.assign_grid("Slot-01", None, persist=True)
        assert _fixed_demo().sample_handling.holder.slots["Slot-01"].loaded_grid is None

    def test_unknown_holder_slot_raises(self):
        microscope = _fixed_demo()
        with pytest.raises(ValueError):
            microscope.sample_handling.assign_grid(
                "Slot-99", SampleGrid(name="g"), persist=False
            )


class TestNameGridOnStage:
    """The grid on the stage, named without an exchange: for a grid the loader's
    record lost, as after a restart."""

    def _lost(self, microscope, loader, slot="Slot-02"):
        """Slot-02's grid on the stage, its home reading empty and the stage
        unnamed: a loader that forgot it across a restart."""
        loader.get_inventory()
        loader.slots[slot].loaded_grid = None
        loader.working_slot.loaded_grid = SampleGrid(name="Grid-on-stage")
        loader._on_stage = lambda: StageSample(present=True)

    def test_a_default_name_goes_home_to_its_slot(self):
        microscope = _compustage_demo()
        loader = _with_magazine(microscope)
        self._lost(microscope, loader)
        answer = microscope.sample_handling.set_current("Grid-02")
        assert answer["home_slot"] == "Slot-02"
        assert loader.working_slot.loaded_grid is loader.slots["Slot-02"].loaded_grid
        assert _entry(microscope, "Slot-02").state is GridSlotState.LOADED
        assert [g.name for g in microscope.sample_handling.loaded_grids] == ["Grid-02"]

    def test_another_name_with_the_slot_it_came_from(self):
        microscope = _compustage_demo()
        loader = _with_magazine(microscope)
        self._lost(microscope, loader)
        microscope.sample_handling.set_current("grid-cedar", "Slot-02")
        assert loader.slots["Slot-02"].loaded_grid.name == "grid-cedar"
        assert _entry(microscope, "Slot-02").loaded

    def test_another_name_with_no_slot_is_on_the_stage_only(self):
        microscope = _compustage_demo()
        loader = _with_magazine(microscope)
        self._lost(microscope, loader)
        answer = microscope.sample_handling.set_current("grid-cedar")
        assert answer["home_slot"] is None
        assert [g.name for g in microscope.sample_handling.loaded_grids] == [
            "grid-cedar"
        ]

    def test_a_grid_the_loader_reads_in_the_magazine_is_refused(self):
        microscope = _compustage_demo()
        loader = _with_magazine(microscope)
        self._lost(microscope, loader)
        with pytest.raises(GridExchangeError, match="in Slot-01"):
            microscope.sample_handling.set_current("Grid-01")
        assert loader.working_slot.loaded_grid.name == "Grid-on-stage"

    def test_a_slot_holding_another_grid_is_refused(self):
        microscope = _compustage_demo()
        loader = _with_magazine(microscope)
        self._lost(microscope, loader)
        with pytest.raises(GridExchangeError, match="Slot-05 holds"):
            microscope.sample_handling.set_current("grid-cedar", "Slot-05")

    def test_a_wrong_name_is_corrected_in_place(self):
        """The loader's record had the wrong grid on the stage: its old home
        lets the name go."""
        microscope = _compustage_demo()
        loader = _with_magazine(microscope)
        loader.get_inventory()
        microscope.sample_handling.ensure_loaded("Grid-01")
        loader.slots["Slot-02"].loaded_grid = None
        microscope.sample_handling.set_current("Grid-02")
        assert loader.slots["Slot-01"].loaded_grid is None
        assert loader.slots["Slot-02"].loaded_grid is loader.working_slot.loaded_grid

    def test_without_a_loader_it_is_refused(self):
        microscope = _fixed_demo()
        with pytest.raises(GridExchangeError, match="No loader"):
            microscope.sample_handling.set_current("g")

    def test_it_is_on_the_record(self):
        microscope = _compustage_demo()
        loader = _with_magazine(microscope)
        self._lost(microscope, loader)
        events = []
        session = stage_module.session_of(microscope)
        session.record_signal.connect(lambda kind, payload: events.append(kind))
        microscope.sample_handling.set_current("Grid-02")
        assert "grid_named_on_stage" in events


class TestRunInventory:
    def test_with_loader_scans_and_returns_rows(self):
        microscope = _compustage_demo()
        loader = _with_magazine(microscope)
        scanned = []
        loader._scan_magazine = lambda: scanned.append(True)  # type: ignore[assignment]
        rows = microscope.sample_handling.run_inventory()
        assert scanned == [True]
        assert [r.name for r in rows if r.present] == ["Grid-01", "Grid-02", "Grid-05"]

    def test_get_inventory_reads_without_a_scan(self):
        microscope = _compustage_demo()
        loader = _with_magazine(microscope)
        calls = []
        loader._read_magazine = lambda: calls.append("read")  # type: ignore[assignment]
        loader._scan_magazine = lambda: calls.append("scan")  # type: ignore[assignment]
        rows = microscope.sample_handling.get_inventory()
        assert calls == ["read"]
        assert [r.name for r in rows if r.present] == ["Grid-01", "Grid-02", "Grid-05"]

    def test_on_fixed_holder_is_a_refresh(self):
        microscope = _fixed_demo()
        microscope.sample_handling.holder.slots["Slot-01"].loaded_grid = SampleGrid(
            name="g"
        )
        rows = microscope.sample_handling.run_inventory()
        assert [r.name for r in rows if r.present] == ["g"]


# ---------------------------------------------------------------------------
# current_slot / current_grid before the position cache is filled
# ---------------------------------------------------------------------------


def test_current_grid_is_none_before_the_first_position_read():
    """A fresh connection has no cached stage position. Asking which grid the
    stage is at then means "not known", not an AttributeError."""
    microscope = _compustage_demo()
    _with_magazine(microscope)
    stage = microscope.sample_handling
    stage.ensure_loaded("Grid-01")
    from fibsem.devices.core import _UNSET

    microscope.stage.position._cached = _UNSET  # nothing read since connecting

    assert stage.current_slot is None
    assert stage.current_grid is None

    microscope.stage.position.get_value()  # the first read fills the cache
    stage.move_to_slot(BUILTIN_SLOT_NAME)
    assert stage.current_grid is not None
    assert stage.current_grid.name == "Grid-01"


# ---------------------------------------------------------------------------
# The slot state: where the grid is, as one word
# ---------------------------------------------------------------------------


class TestSlotState:
    def test_a_magazine_reads_occupied_loaded_and_empty(self):
        from fibsem.services.sample_handling import GridSlotState

        microscope = _compustage_demo()
        _with_magazine(microscope, occupied=(1, 2))
        stage = microscope.sample_handling
        stage.ensure_loaded("Grid-02")
        rows = {e.slot_name: e for e in stage.grid_inventory()}
        assert rows["Slot-01"].state is GridSlotState.OCCUPIED
        assert rows["Slot-02"].state is GridSlotState.LOADED
        assert rows["Slot-03"].state is GridSlotState.EMPTY
        # present and loaded are read off the state
        assert rows["Slot-01"].present and not rows["Slot-01"].loaded
        assert rows["Slot-02"].present and rows["Slot-02"].loaded
        assert not rows["Slot-03"].present

    def test_a_fixed_holder_slot_with_a_grid_is_loaded_outright(self):
        """Its grid is already in the holder: reaching it is a stage move."""
        from fibsem.services.sample_handling import GridSlotState

        microscope = _fixed_demo()
        stage = microscope.sample_handling
        stage.assign_grid("Slot-01", SampleGrid(name="grid-ash"), persist=False)
        rows = {e.slot_name: e for e in stage.grid_inventory()}
        assert rows["Slot-01"].state is GridSlotState.LOADED
        assert rows["Slot-02"].state is GridSlotState.EMPTY
        assert GridSlotState.UNKNOWN not in {e.state for e in rows.values()}

    def test_the_demo_magazine_is_known_from_the_start(self):
        """An in-memory magazine has nothing to scan, so its slots are never
        UNKNOWN; the tests and the simulator rely on reading it before any
        inventory has run."""
        from fibsem.services.sample_handling import GridSlotState

        microscope = _compustage_demo()
        _with_magazine(microscope, occupied=(1,))
        states = {e.state for e in microscope.sample_handling.grid_inventory()}
        assert states == {GridSlotState.OCCUPIED, GridSlotState.EMPTY}


class TestGridAtPosition:
    def test_a_calibrated_slot_matches_within_the_grid_radius(self):
        microscope = _fixed_demo()
        stage = microscope.sample_handling
        slot = stage.holder.slots["Slot-01"]
        slot.position = FibsemStagePosition(
            name="Slot-01", x=-4e-3, y=1e-3, z=4e-3, r=0, t=0
        )
        slot.loaded_grid = SampleGrid(name="grid-ash")
        near = FibsemStagePosition(x=-3.5e-3, y=1.4e-3, z=0, r=0, t=0)
        far = FibsemStagePosition(x=-1e-3, y=1e-3, z=0, r=0, t=0)
        assert stage.slot_at_position(near) is slot
        assert stage.grid_at_position(near).name == "grid-ash"
        assert stage.grid_at_position(far) is None
        assert stage.grid_at_position(None) is None

    def test_an_uncalibrated_slot_is_never_matched(self):
        microscope = _fixed_demo()
        stage = microscope.sample_handling
        for slot in stage.holder.slots.values():
            slot.position = None
            slot.loaded_grid = SampleGrid(name="g")
        assert (
            stage.grid_at_position(FibsemStagePosition(x=0, y=0, z=0, r=0, t=0)) is None
        )
