"""The one-page slot calibration: orientation gate, set, move, checks, save."""

import os
import shutil
from pathlib import Path

import pytest

pytest.importorskip(
    "qtpy.QtWidgets"
)  # CI installs .[test] only; the UI extra is deliberate

from qtpy import QtWidgets

import fibsem.config as cfg
from fibsem import utils
from fibsem.services.sample_handling import BUILTIN_SLOT_NAME, bind_sample_handling
from fibsem.structures.settings import (
    GIS_DEPOSITION_POSITION,
    FibsemStagePosition,
    SampleHolder,
)
from fibsem.ui.widgets.holder_calibration_dialog import (
    CALIBRATION_ORIENTATION,
    CENTRE,
    GIS,
    HolderCalibrationDialog,
)
from fibsem.util import wording


@pytest.fixture
def microscope():
    microscope, _ = utils.setup_session(manufacturer="Demo")
    microscope.stage_device.compustage = False
    microscope.sample_handling = bind_sample_handling(microscope)
    return microscope


def _holder(capacity: int = 2) -> SampleHolder:
    # 35 degrees, as the Demo configuration says: saved and selected, the holder's
    # pre-tilt becomes the stage's, and a slot captured at another is not trusted.
    holder = SampleHolder(pre_tilt=35.0, name="Test shuttle", capacity=capacity)
    holder._ensure_slots()
    return holder


def _configuration(tmp_path) -> Path:
    """A copy of a shipped configuration for the wizard to save into."""
    path = tmp_path / "configuration.yaml"
    if not path.exists():
        shutil.copyfile(
            os.path.join(cfg.SHIPPED_CONFIG_PATH, "microscope-configuration.yaml"), path
        )
    return path


def _dialog(qapp, microscope, holder, tmp_path):
    return HolderCalibrationDialog(
        microscope, holder, configuration_path=str(_configuration(tmp_path))
    )


def _saved_holder(tmp_path, name: str) -> SampleHolder:
    """The holder as the configuration now records it."""
    stage = utils.load_microscope_configuration(
        str(_configuration(tmp_path))
    ).system.stage
    assert stage.active_holder == name
    return stage.holders[name]


def _move_to(microscope, x, y, z=4e-3):
    sem = microscope.stage_movement.orientation(CALIBRATION_ORIENTATION)
    microscope.stage_movement.safe_absolute_stage_movement(
        FibsemStagePosition(x=x, y=y, z=z, r=sem.r, t=sem.t)
    )


def test_one_line_per_slot_follows_the_capacity(qapp, microscope, tmp_path):
    dialog = _dialog(qapp, microscope, _holder(2), tmp_path)
    assert dialog.windowTitle() == "Sample Holder"
    assert sorted(dialog._lines) == [("Slot-01", CENTRE), ("Slot-02", CENTRE)]
    dialog.capacity_spin.setValue(3.0)
    assert [slot for slot, _ in sorted(dialog._lines)] == [
        "Slot-01",
        "Slot-02",
        "Slot-03",
    ]


def test_set_is_disabled_away_from_sem_and_the_warning_says_why(
    qapp, microscope, tmp_path
):
    microscope.stage_movement.move_to_orientation("FIB")
    dialog = _dialog(qapp, microscope, _holder(1), tmp_path)
    assert not dialog.line("Slot-01").button_set.isEnabled()
    assert not dialog.orientation_warning.isHidden()
    assert "FIB" in dialog.orientation_label.text()

    microscope.stage_movement.move_to_orientation(CALIBRATION_ORIENTATION)
    dialog._on_stage_moved(microscope.stage.position.get_value())
    assert dialog.line("Slot-01").button_set.isEnabled()
    assert dialog.orientation_warning.isHidden()


def test_set_refused_at_another_orientation(qapp, microscope, tmp_path):
    microscope.stage_movement.move_to_orientation(CALIBRATION_ORIENTATION)
    dialog = _dialog(qapp, microscope, _holder(1), tmp_path)
    microscope.stage_movement.move_to_orientation(
        "FIB"
    )  # before the signal reaches the dialog
    assert not dialog.set_from_stage("Slot-01")
    assert dialog._captured == {}
    assert "Refused" in dialog.status.text()


def test_set_reads_xyz_and_stamps_sem_rt(qapp, microscope, tmp_path):
    _move_to(microscope, x=2.5e-3, y=-1.0e-3)
    dialog = _dialog(qapp, microscope, _holder(2), tmp_path)
    assert dialog.set_from_stage("Slot-01")
    captured = dialog._captured["Slot-01"]
    sem = microscope.stage_movement.orientation(CALIBRATION_ORIENTATION)
    assert abs(captured.x - 2.5e-3) < 1e-9 and abs(captured.y + 1.0e-3) < 1e-9
    assert captured.r == sem.r and captured.t == sem.t
    assert captured.name == "Slot-01"
    line = dialog.line("Slot-01")
    assert line.button_move.isEnabled()
    assert not line.tag.isHidden()  # "new"
    assert "2.50, -1.00" in line.value.text()
    assert dialog.status.text() == "1 change"


def test_move_asks_first_and_does_nothing_when_cancelled(qapp, microscope, tmp_path):
    holder = _holder(1)
    holder.slots["Slot-01"].position = FibsemStagePosition(
        name="Slot-01", x=1e-3, y=0.0, z=4e-3, r=0.0, t=0.0
    )
    dialog = _dialog(qapp, microscope, holder, tmp_path)
    asked = []
    dialog._confirm_move = lambda text: asked.append(text) or False
    moved = []
    microscope.stage_movement.safe_absolute_stage_movement = moved.append
    assert not dialog.move_to("Slot-01")
    assert asked == ["Move the stage to Slot-01 Grid Centre at 1.00, 0.00, 4.00 mm?"]
    assert moved == []


def test_a_slot_with_no_position_cannot_be_moved_to(qapp, microscope, tmp_path):
    dialog = _dialog(qapp, microscope, _holder(1), tmp_path)
    dialog._holder.slots["Slot-01"].position = None
    dialog._refresh()
    assert not dialog.line("Slot-01").button_move.isEnabled()
    assert dialog.line("Slot-01").value.text() == "not set"


def test_two_slots_less_than_a_grid_apart_warn_on_their_lines(
    qapp, microscope, tmp_path
):
    dialog = _dialog(qapp, microscope, _holder(2), tmp_path)
    _move_to(microscope, x=0.0, y=0.0)
    dialog.set_from_stage("Slot-01")
    _move_to(microscope, x=0.5e-3, y=0.0)  # half a grid away
    dialog.set_from_stage("Slot-02")
    assert "less than a grid from Slot-02" in dialog.review_notes()["Slot-01"]
    note = dialog.line("Slot-01").note
    assert not note.isHidden() and "Slot-02" in note.text()
    assert dialog.can_save()  # a warning, not a refusal


def test_a_slot_outside_the_stage_limits_blocks_save(qapp, microscope, tmp_path):
    dialog = _dialog(qapp, microscope, _holder(1), tmp_path)
    dialog._captured["Slot-01"] = FibsemStagePosition(
        name="Slot-01", x=5.0, y=0.0, z=4e-3, r=0.0, t=0.0
    )
    dialog._refresh()
    assert not dialog.can_save()
    assert not dialog.button_save.isEnabled()
    assert "outside" in dialog.line("Slot-01").note.text()


def test_an_untouched_slot_keeps_its_saved_position(qapp, microscope, tmp_path):
    holder = _holder(2)
    kept = FibsemStagePosition(name="Slot-02", x=7e-3, y=1e-3, z=4e-3, r=0.0, t=0.0)
    holder.slots["Slot-02"].position = kept
    _move_to(microscope, x=1e-3, y=1e-3)
    dialog = _dialog(qapp, microscope, holder, tmp_path)
    dialog.set_from_stage("Slot-01")
    assert dialog._position_for("Slot-02") is kept
    assert dialog.line("Slot-02").tag.isHidden()
    dialog._save()
    assert holder.slots["Slot-02"].position is kept


def test_save_writes_the_config_and_emits(qapp, microscope, tmp_path):
    holder = _holder(2)
    dialog = _dialog(qapp, microscope, holder, tmp_path)
    saved = []
    dialog.holder_saved.connect(saved.append)
    # And on the microscope, which is what the overview tabs listen to: they are not
    # told by whichever widget opened the dialog.
    announced = []
    microscope.sample_handling.holder_changed.connect(announced.append)
    dialog.name_edit.setText("Two-grid shuttle")

    _move_to(microscope, x=-3e-3, y=0.0)
    dialog.set_from_stage("Slot-01")
    _move_to(microscope, x=3e-3, y=0.0)
    dialog.set_from_stage("Slot-02")
    dialog._save()

    assert saved == [holder]
    assert announced == [holder]
    assert holder.name == "Two-grid shuttle"
    again = _saved_holder(tmp_path, "Two-grid shuttle")
    assert again.name == "Two-grid shuttle"
    assert abs(again.slots["Slot-01"].position.x + 3e-3) < 1e-9
    assert abs(again.slots["Slot-02"].position.x - 3e-3) < 1e-9
    sem = microscope.stage_movement.orientation(CALIBRATION_ORIENTATION)
    assert again.slots["Slot-01"].position.t == sem.t


def test_cancel_leaves_the_holder_untouched(qapp, microscope, tmp_path):
    holder = _holder(1)
    before = holder.slots["Slot-01"].position
    _move_to(microscope, x=1e-3, y=2e-3)
    dialog = _dialog(qapp, microscope, holder, tmp_path)
    dialog.set_from_stage("Slot-01")
    dialog.reject()
    assert holder.slots["Slot-01"].position is before
    assert (
        "holders"
        not in (utils.load_yaml(str(_configuration(tmp_path))).get("calibration") or {})
        or not utils.load_yaml(str(_configuration(tmp_path)))["calibration"]["holders"]
    )


def test_live_position_follows_the_stage_signal(qapp, microscope, tmp_path):
    dialog = _dialog(qapp, microscope, _holder(1), tmp_path)
    dialog._on_stage_moved(FibsemStagePosition(x=1e-3, y=2e-3, z=3e-3, r=0.0, t=0.0))
    assert dialog.live_position.text() == "1.00, 2.00, 3.00 mm · r 0°, t 0°"


def test_a_configured_holder_named_like_the_built_in_one_stays_editable(
    qapp, microscope, tmp_path
):
    """Whether the holder is the stage's built-in one is the service's fact, not its
    name: a configured holder of that name keeps its name and capacity editable."""
    holder = _holder(2)
    holder.name = "Built-in holder"
    dialog = _dialog(qapp, microscope, holder, tmp_path)
    assert not dialog.name_edit.isReadOnly()
    assert dialog.capacity_spin.isEnabled()


def test_save_writes_a_calibration_record_that_survives_reload(
    qapp, microscope, tmp_path
):
    holder = _holder(1)
    dialog = _dialog(qapp, microscope, holder, tmp_path)
    _move_to(microscope, x=-3e-3, y=0.0)
    dialog.set_from_stage("Slot-01")
    dialog._save()

    again = _saved_holder(tmp_path, "Test shuttle")
    slot = again.slots["Slot-01"]
    assert slot.is_calibrated
    assert slot.calibration.orientation == CALIBRATION_ORIENTATION
    assert slot.calibration.pre_tilt == microscope.system.stage.shuttle_pre_tilt
    assert slot.calibration.captured_at  # provenance
    # and the stage trusts it against the same geometry
    assert (
        again.discard_untrusted_positions(
            microscope.system.stage.shuttle_pre_tilt,
            microscope.system.stage.rotation_reference,
        )
        == []
    )


def _calibrate_one_slot(dialog, microscope, x=-3e-3):
    _move_to(microscope, x=x, y=0.0)
    dialog.set_from_stage("Slot-01")
    dialog._save()


def test_the_holder_is_saved_into_the_configuration_not_its_own_file(
    qapp, microscope, tmp_path
):
    """Where it used to go: `sample-holder.yaml`, which nothing copies into an
    experiment and which every connect re-imported."""
    dialog = _dialog(qapp, microscope, _holder(1), tmp_path)

    _calibrate_one_slot(dialog, microscope)

    assert (
        not Path(cfg.SAMPLE_HOLDER_CONFIGURATION_PATH).read_text().count("Test shuttle")
    )
    assert _saved_holder(tmp_path, "Test shuttle").slots["Slot-01"].is_calibrated


def test_a_renamed_holder_leaves_no_entry_under_its_old_name(
    qapp, microscope, tmp_path
):
    holder = _holder(1)
    microscope.system.stage.holders = {"Test shuttle": holder}
    microscope.system.stage.active_holder = "Test shuttle"
    dialog = _dialog(qapp, microscope, holder, tmp_path)
    dialog.name_edit.setText("Renamed shuttle")

    _calibrate_one_slot(dialog, microscope)

    stage = utils.load_microscope_configuration(
        str(_configuration(tmp_path))
    ).system.stage
    assert list(stage.holders) == ["Renamed shuttle"]
    assert stage.active_holder == "Renamed shuttle"
    assert microscope.system.stage.active_holder == "Renamed shuttle"


def test_the_next_connect_uses_the_calibrated_holder(qapp, microscope, tmp_path):
    dialog = _dialog(qapp, microscope, _holder(1), tmp_path)
    _calibrate_one_slot(dialog, microscope, x=-3e-3)

    again, _ = utils.setup_session(
        config_path=str(_configuration(tmp_path)), manufacturer="Demo"
    )

    holder = again.sample_handling.holder
    assert holder.name == "Test shuttle"
    assert holder.slots["Slot-01"].is_calibrated
    assert abs(holder.slots["Slot-01"].position.x + 3e-3) < 1e-9


def test_without_a_configuration_file_there_is_nowhere_to_save(
    qapp, microscope, tmp_path
):
    microscope.configuration_path = None
    dialog = HolderCalibrationDialog(microscope, _holder(1))
    _move_to(microscope, x=-3e-3, y=0.0)
    dialog.set_from_stage("Slot-01")

    assert not dialog.can_save()
    assert not dialog.button_save.isEnabled()
    assert "nowhere to save" in dialog.status.text()


# ---------------------------------------------------------------------------
# The compustage's working slot (FIB-1144)
# ---------------------------------------------------------------------------


def _arctis_configuration(tmp_path) -> Path:
    path = tmp_path / "arctis-configuration.yaml"
    if not path.exists():
        shutil.copyfile(
            os.path.join(cfg.SHIPPED_CONFIG_PATH, "sim-arctis-configuration.yaml"), path
        )
    return path


def test_on_a_compustage_the_working_slot_is_calibrated_and_kept(qapp, tmp_path):
    """The autoloader puts every grid a fixed distance off the origin on a real
    Arctis: the wizard captures it, and the next connect uses it, not the origin."""
    path = str(_arctis_configuration(tmp_path))
    arctis, _ = utils.setup_session(config_path=path, manufacturer="Demo")
    holder = arctis.sample_handling.holder
    assert holder.slots[BUILTIN_SLOT_NAME].calibration.is_builtin
    dialog = HolderCalibrationDialog(arctis, holder, configuration_path=path)
    # one working slot, named for what it is: not the operator's to change
    assert dialog.name_edit.isReadOnly()
    assert not dialog.capacity_spin.isEnabled()
    assert dialog.slot_names == [BUILTIN_SLOT_NAME]
    assert any(
        "coincidence" in label.text() for label in dialog.findChildren(QtWidgets.QLabel)
    )

    _move_to(arctis, x=150e-6, y=-50e-6, z=20e-6)
    assert dialog.set_from_stage(BUILTIN_SLOT_NAME)
    dialog._save()
    arctis.disconnect()

    again, _ = utils.setup_session(config_path=path, manufacturer="Demo")
    try:
        slot = again.sample_handling.holder.slots[BUILTIN_SLOT_NAME]
        assert again.sample_handling.holder.name == "Built-in holder"
        assert not slot.calibration.is_builtin
        assert abs(slot.position.x - 150e-6) < 1e-9
        assert abs(slot.position.y + 50e-6) < 1e-9
        assert abs(slot.position.z - 20e-6) < 1e-9
    finally:
        again.disconnect()


def _gis_microscope():
    """The Arctis simulator on a fixed holder, with its GIS and no fixed
    deposition position: each slot needs a GIS position."""
    from tests.fixtures.demo_stage import demo_session

    microscope, _ = demo_session(
        compustage=False, config="sim-arctis-configuration.yaml"
    )
    microscope.coating._position = None
    return microscope


def test_a_gis_only_pass_keeps_the_slot_positions(qapp, tmp_path):
    microscope = _gis_microscope()
    holder = _holder(2)
    kept = FibsemStagePosition(name="Slot-01", x=-3e-3, y=0.0, z=4e-3, r=0.0, t=0.0)
    holder.slots["Slot-01"].position = kept
    microscope.stage_movement.move_to_orientation("FIB")
    dialog = _dialog(qapp, microscope, holder, tmp_path)
    # GIS positions have their own tilt: settable away from SEM, centres are not
    assert dialog.line("Slot-01", GIS).button_set.isEnabled()
    assert not dialog.line("Slot-01", CENTRE).button_set.isEnabled()
    assert dialog.line("Slot-02", GIS).value.text() == "not set"

    gis = microscope.stage.position.get_value()
    assert dialog.set_from_stage("Slot-01", GIS)
    assert dialog._captured == {}
    assert not dialog.line("Slot-01", GIS).tag.isHidden()
    # saved at any orientation, so the line shows rotation and tilt as well
    assert (
        dialog.line("Slot-01", GIS)
        .value.text()
        .endswith(f"· r {wording.degrees(gis.r)}, t {wording.degrees(gis.t)}")
    )
    dialog._save()

    assert holder.slots["Slot-01"].position is kept
    again = _saved_holder(tmp_path, holder.name)
    saved = again.slots["Slot-01"].named_position(GIS_DEPOSITION_POSITION)
    assert abs(saved.t - gis.t) < 1e-9 and abs(saved.x - gis.x) < 1e-9
    assert again.slots["Slot-02"].named_position(GIS_DEPOSITION_POSITION) is None
    microscope.disconnect()


def test_without_a_gis_there_is_no_gis_line(qapp, microscope, tmp_path):
    dialog = _dialog(qapp, microscope, _holder(1), tmp_path)
    assert ("Slot-01", GIS) not in dialog._lines


def test_a_failed_save_leaves_the_session_s_holder_as_it_was(
    qapp, microscope, tmp_path, monkeypatch
):
    holder = _holder(2)
    before = holder.slots["Slot-01"].position
    dialog = _dialog(qapp, microscope, holder, tmp_path)
    dialog.name_edit.setText("Renamed")
    _move_to(microscope, x=-3e-3, y=0.0)
    dialog.set_from_stage("Slot-01")

    def refuse(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(utils, "write_holder_calibration", refuse)
    dialog._save()

    assert "Save failed" in dialog.status.text()
    assert holder.name == "Test shuttle"
    assert holder.slots["Slot-01"].position is before


def test_a_name_another_holder_has_is_refused(qapp, microscope, tmp_path):
    holder = _holder(1)
    stage = microscope.system.stage
    other = _holder(1)
    other.name = "Other shuttle"
    stage.holders = {holder.name: holder, other.name: other}
    dialog = _dialog(qapp, microscope, holder, tmp_path)
    dialog.name_edit.setText("Other shuttle")

    dialog._save()

    assert "already called 'Other shuttle'" in dialog.status.text()
    assert stage.holders["Other shuttle"] is other
    assert holder.name == "Test shuttle"


def test_set_and_move_are_off_while_the_stage_moves(qapp, microscope, tmp_path):
    holder = _holder(1)
    _move_to(microscope, x=1e-3, y=0.0)
    dialog = _dialog(qapp, microscope, holder, tmp_path)
    dialog.set_from_stage("Slot-01")
    dialog._busy = lambda: True

    dialog._refresh()

    line = dialog.line("Slot-01")
    assert not line.button_set.isEnabled()
    assert not line.button_move.isEnabled()
    assert dialog.set_from_stage("Slot-01") is False


def test_closing_stops_following_the_stage(qapp, microscope, tmp_path):
    dialog = _dialog(qapp, microscope, _holder(1), tmp_path)
    dialog.reject()
    shown = dialog.live_position.text()

    _move_to(microscope, x=2e-3, y=1e-3)

    assert dialog.live_position.text() == shown


def test_a_gis_position_kept_after_a_new_centre_is_flagged(qapp, tmp_path):
    microscope = _gis_microscope()
    holder = _holder(1)
    holder.slots["Slot-01"].named_positions[GIS_DEPOSITION_POSITION] = (
        FibsemStagePosition(name="gis", x=0.0, y=0.0, z=4e-3, r=0.0, t=0.0)
    )
    microscope.stage_movement.move_to_orientation(CALIBRATION_ORIENTATION)
    dialog = _dialog(qapp, microscope, holder, tmp_path)
    assert dialog.line("Slot-01", GIS).note.isHidden()

    dialog.set_from_stage("Slot-01")

    note = dialog.line("Slot-01", GIS).note
    assert not note.isHidden()
    assert "before the grid centre changed" in note.text()
    microscope.disconnect()
