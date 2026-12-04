"""Slot positions are trusted only with a calibration record that matches the stage.

Every holder file in the field before this existed carries positions with no
record, captured by a button that took whatever the stage said at whatever
orientation. Those load as "not calibrated" so nothing moves to them; the wizard
is the only thing that writes a trusted position.
"""

import pytest

from fibsem.services.sample_handling import BUILTIN_SLOT_NAME, bind_sample_handling
from fibsem.structures.settings import (
    FibsemStagePosition,
    GridSlot,
    SampleHolder,
    SlotCalibration,
)
from tests.fixtures.demo_stage import demo_session


def _position(name="Slot-01", x=-5e-3):
    return FibsemStagePosition(name=name, x=x, y=0.0, z=4e-3, r=0.0, t=0.61)


def _record(pre_tilt=35.0, rotation=0.0):
    return SlotCalibration(
        orientation="SEM",
        pre_tilt=pre_tilt,
        rotation_reference=rotation,
        captured_at="2026-09-02T11:20:00",
        fibsem_version="0.5.2",
    )


class TestRecordRoundTrip:
    def test_slot_with_record_survives_the_file(self):
        slot = GridSlot(
            name="Slot-01", index=0, position=_position(), calibration=_record()
        )
        again = GridSlot.from_dict(slot.to_dict())
        assert again.is_calibrated
        assert again.calibration.pre_tilt == 35.0
        assert again.calibration.to_dict()["captured_at"] == "2026-09-02T11:20:00"

    def test_old_file_without_the_key_loads(self):
        slot = GridSlot.from_dict(
            {"name": "Slot-01", "index": 0, "position": {"x": 1e-3, "y": 0, "z": 0}}
        )
        assert slot.position is not None
        assert slot.calibration is None
        assert not slot.is_calibrated


class TestDiscardUntrustedPositions:
    def _holder(self, **slots):
        holder = SampleHolder(pre_tilt=0.0, name="h", capacity=2)
        holder._ensure_slots()
        for name, (position, record) in slots.items():
            holder.slots[name].position = position
            holder.slots[name].calibration = record
        return holder

    def test_position_without_a_record_is_discarded(self):
        holder = self._holder(**{"Slot-01": (_position(), None)})
        notes = holder.discard_untrusted_positions(35.0, 0.0)
        assert holder.slots["Slot-01"].position is None
        assert notes == [
            "Slot-01: position discarded because it has no calibration record"
        ]

    def test_matching_record_is_kept(self):
        holder = self._holder(**{"Slot-01": (_position(), _record())})
        assert holder.discard_untrusted_positions(35.0, 0.0) == []
        assert holder.slots["Slot-01"].is_calibrated

    def test_record_against_other_geometry_is_discarded_with_the_numbers(self):
        holder = self._holder(**{"Slot-01": (_position(), _record(pre_tilt=35.0))})
        notes = holder.discard_untrusted_positions(45.0, 0.0)
        assert holder.slots["Slot-01"].position is None
        assert "pre-tilt 35°" in notes[0] and "45°" in notes[0]

    def test_rotation_reference_counts_too(self):
        holder = self._holder(**{"Slot-01": (_position(), _record(rotation=0.0))})
        assert holder.discard_untrusted_positions(35.0, 180.0)
        assert holder.slots["Slot-01"].position is None

    def test_uncalibrated_slots_are_left_alone(self):
        holder = self._holder(**{"Slot-01": (None, None)})
        assert holder.discard_untrusted_positions(35.0, 0.0) == []

    def test_only_the_slot_with_a_record_stays_calibrated(self):
        holder = self._holder(
            **{
                "Slot-01": (_position(), _record()),
                "Slot-02": (_position("Slot-02", 5e-3), None),
            }
        )
        holder.discard_untrusted_positions(35.0, 0.0)
        assert [s.name for s in holder.slots.values() if s.is_calibrated] == ["Slot-01"]


class TestStageRefusesUncalibratedSlots:
    def _fixed(self):
        microscope, _ = demo_session(compustage=False)
        microscope.sample_handling = bind_sample_handling(microscope)
        return microscope

    def test_move_to_slot_refuses(self):
        microscope = self._fixed()
        with pytest.raises(ValueError, match="Calibrate slot positions"):
            microscope.sample_handling.move_to_slot("Slot-01")

    def test_move_to_slot_works_once_calibrated(self):
        microscope = self._fixed()
        slot = microscope.sample_handling.holder.slots["Slot-01"]
        slot.position = _position()
        slot.calibration = _record()
        microscope.sample_handling.move_to_slot("Slot-01")
        assert abs(microscope.stage.position.get_value().x + 5e-3) < 1e-9

    def test_compustage_working_slot_is_the_origin_by_construction(self):
        microscope, _ = demo_session(compustage=True)
        stage = bind_sample_handling(microscope)
        slot = stage.holder.slots[BUILTIN_SLOT_NAME]
        assert slot.is_calibrated and slot.calibration.is_builtin
        assert (slot.position.x, slot.position.y) == (0.0, 0.0)


class TestLoadingAnOldFile:
    def test_field_file_positions_are_dropped_on_load(self, tmp_path, monkeypatch):
        import fibsem.services.sample_handling as stage_module

        path = tmp_path / "holder.yaml"
        path.write_text(
            "name: old\ncapacity: 1\nslots:\n  Slot-01:\n    name: Slot-01\n"
            "    index: 0\n    position: {x: -5.0e-3, y: 0.0, z: 0.0}\n"
            "    loaded_grid: {name: grid-a, description: '', radius: 1.0e-3}\n"
        )
        monkeypatch.setattr(stage_module, "SAMPLE_HOLDER_CONFIGURATION_PATH", str(path))
        microscope, _ = demo_session(compustage=False)
        stage = bind_sample_handling(microscope)
        slot = stage.holder.slots["Slot-01"]
        assert slot.position is None  # the number is gone
        assert slot.loaded_grid.name == "grid-a"  # the name is not
        assert path.read_text().count("-5.0e-3") == 1  # the file is untouched


class TestSlotMoveLine:
    """The confirmation line for a slot move names the orientation or device and
    shows where the stage arrives, not the calibrated SEM position."""

    def _ctx(self, target):
        from fibsem.util import wording

        def read(route, kwargs=None):
            if route.endswith("slot_target"):
                assert kwargs["orientation"] == "FIB"
                return {"result": target}
            if route.endswith("holder_slots"):
                return {"result": [{"name": "Slot-01", "position": {"x": -5e-3}}]}
            return None

        return wording.ActionContext(read=read)

    def test_the_line_shows_the_converted_target(self):
        from fibsem.services.sample_handling import _to_slot_line

        target = {"x": 1e-3, "y": 2e-3, "z": 3e-3, "r": 0.0, "t": 0.3}
        line = _to_slot_line(
            {"slot_name": "Slot-01", "orientation": "FIB"}, self._ctx(target)
        )
        assert line["change"].startswith(
            "Move to slot 'Slot-01', in the FIB orientation:"
        )
        assert line["change"].endswith(
            "x 1 mm, y 2 mm, z 3 mm, tilt 17.2°, rotation 0°"
        )

    def test_slot_where_names_the_device(self):
        from fibsem.services.sample_handling import slot_where

        assert slot_where(None, "FM") == " at the FM"
        assert slot_where("fib", "FM") == ", in the FIB orientation at the FM"
