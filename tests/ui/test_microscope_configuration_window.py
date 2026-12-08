"""The configuration window: what the connected instrument is, and its defaults."""

import os
from datetime import datetime, timezone

import numpy as np
import pytest

from tests.fixtures.microscopes import demo_microscope

pytest.importorskip("qtpy.QtWidgets")

import fibsem.config as cfg  # noqa: E402
from fibsem import utils  # noqa: E402
from fibsem.ui.widgets.microscope_configuration_window import (  # noqa: E402
    MicroscopeConfigurationWindow,
    devices_rows,
    session_sections,
    slot_rows,
)

microscope = demo_microscope("sim-iflm-configuration.yaml", scope="function")


def _texts(widget) -> str:
    from qtpy.QtWidgets import QLabel, QTableWidget

    parts = [label.text() for label in widget.findChildren(QLabel)]
    for table in widget.findChildren(QTableWidget):
        for r in range(table.rowCount()):
            for c in range(table.columnCount()):
                item = table.item(r, c)
                if item is not None:
                    parts.append(item.text())
    return "\n".join(parts)


def test_the_window_has_its_tabs(qapp, microscope):
    window = MicroscopeConfigurationWindow(microscope, development=False)

    assert [window.tabs.tabText(i) for i in range(window.tabs.count())] == [
        "Instrument",
        "Calibration",
        "Defaults",
        "Session",
    ]


def test_development_mode_adds_the_devices_tab(qapp, microscope):
    window = MicroscopeConfigurationWindow(microscope, development=True)

    assert window.tabs.tabText(window.tabs.count() - 1) == "Devices"


def test_the_instrument_tab_shows_the_live_session(qapp, microscope):
    window = MicroscopeConfigurationWindow(microscope)
    text = _texts(window.tabs.widget(0))

    assert microscope.system.info.name in text
    assert "sim-iflm-configuration.yaml" in text
    assert "config/session/sim-iflm-configuration.yaml" in text


def test_the_instrument_tab_shows_the_geometry(qapp, microscope):
    window = MicroscopeConfigurationWindow(microscope)
    text = _texts(window.tabs.widget(0))

    assert f"{microscope.system.ion.column_tilt:g}°" in text
    assert f"{microscope.system.ion.eucentric_height * 1e3:.2f} mm" in text
    assert "FIBSEM position" in text
    # an offset FM's position is measured: it is on the Calibration tab
    assert "FM position" not in text
    assert window.tabs.widget(1).isAncestorOf(window.fm_place)


def test_the_instrument_tab_shows_the_declared_fib_pose_rotation(qapp, microscope):
    """Read from the pose the stage declares, not `stage.rotation_180`."""
    import math

    microscope.stage_movement.orientation("FIB").r = math.radians(123.0)
    window = MicroscopeConfigurationWindow(microscope)

    assert "123°  (derived)" in _texts(window.tabs.widget(0))


def test_devices_say_who_reported_them(microscope):
    """sim-iflm says nothing about the manipulator, so the backend's default answers
    for it."""
    rows = {
        name: (fitted, source) for name, fitted, source, _ in devices_rows(microscope)
    }

    assert rows["Manipulator"] == (True, "Backend default")
    assert rows["Fluorescence"] == (True, "Configuration")


@pytest.mark.parametrize(
    "configuration, detail",
    [
        ("sim-iflm-configuration.yaml", ""),
        ("sim-arctis-configuration.yaml", "No rotation"),
    ],
    ids=["rotating-stage", "compustage"],
)
def test_the_stage_row_says_when_the_stage_does_not_rotate(configuration, detail):
    """Read from the stage's axes at connect, not from the stage type."""
    path = os.path.join(cfg.SHIPPED_CONFIG_PATH, configuration)
    microscope, _ = utils.setup_session(
        config_path=path, manufacturer="Demo", setup_logging=False
    )
    try:
        rows = {row[0]: row[3] for row in devices_rows(microscope)}
        assert rows["Stage"] == detail
    finally:
        microscope.disconnect()


def test_a_simulated_probe_is_reported_as_the_instrument(microscope):
    """`sim.has_manipulator` is the simulator's stand-in for the instrument
    answering."""
    microscope.system.sim["has_manipulator"] = False
    # what connecting with that answer does: the device says so and is not kept
    microscope._keep_if_fitted("manipulator")
    microscope._read_hardware_capabilities()

    rows = {
        name: (fitted, source) for name, fitted, source, _ in devices_rows(microscope)
    }

    assert rows["Manipulator"] == (False, "Instrument")


def _fake_calibrated_slot(microscope):
    from fibsem.structures.settings import FibsemStagePosition, SlotCalibration

    holder = microscope.sample_handling.holder
    slot = holder.slots["Slot-01"]
    slot.position = FibsemStagePosition(
        name="Slot-01", x=-3.1e-3, y=0.4e-3, z=4e-3, r=0.0, t=0.61
    )
    slot.calibration = SlotCalibration(
        orientation="SEM",
        pre_tilt=holder.pre_tilt,
        rotation_reference=microscope.system.stage.rotation_reference,
        captured_at="2026-09-24T17:51:10",
        fibsem_version="0.5.2",
    )


def test_the_calibration_tab_shows_each_slot(qapp, microscope):
    _fake_calibrated_slot(microscope)

    rows = slot_rows(microscope.sample_handling.holder)

    assert rows[0] == (
        "Slot-01",
        "Calibrated",
        "—",
        "x -3.10  y 0.40 mm",
        "2026-09-24 17:51:10",
    )
    assert rows[1][1] == "Not calibrated"
    window = MicroscopeConfigurationWindow(microscope)
    assert "1 of 2 slots calibrated" in _texts(window.tabs.widget(1))


def test_the_objective_values_are_shown_read_only(qapp, microscope):
    microscope.system.fm.focus_position = 8.0e-3
    microscope.system.fm.limit_position = None

    window = MicroscopeConfigurationWindow(microscope)
    text = _texts(window.tabs.widget(1))

    assert "8.00 mm" in text
    assert "Not calibrated" in text
    assert "Calibrate Objective" not in text


def test_saving_a_slot_calibration_refreshes_the_tab(qapp, microscope):
    window = MicroscopeConfigurationWindow(microscope)
    assert "0 of 2 slots calibrated" in _texts(window.tabs.widget(1))

    _fake_calibrated_slot(microscope)
    window.refresh_calibration(microscope.sample_handling.holder)

    assert window.tabs.tabText(1) == "Calibration"
    assert "1 of 2 slots calibrated" in _texts(window.tabs.widget(1))


def test_a_loader_holder_has_no_slots_to_calibrate(qapp):
    from qtpy.QtWidgets import QPushButton

    path = os.path.join(cfg.SHIPPED_CONFIG_PATH, "sim-arctis-configuration.yaml")
    microscope, _ = utils.setup_session(
        config_path=path, manufacturer="Demo", setup_logging=False
    )
    try:
        window = MicroscopeConfigurationWindow(microscope)
        buttons = window.tabs.widget(1).findChildren(QPushButton, "calibrate_slots")
        assert microscope.sample_handling.magazine is not None
        assert buttons == []
        assert [row[1] for row in slot_rows(microscope.sample_handling.holder)] == [
            "Built in"
        ]
    finally:
        microscope.disconnect()


def test_each_session_section_shows_what_it_holds():
    sections = {
        title: rows
        for title, _, rows in session_sections(
            {
                "saved_positions": [
                    {"name": "cryo", "x": 1e-3, "y": -2e-3, "z": 0.0, "r": 0.0}
                ],
                "holder_occupancy": {"Slot-01": {"name": "grid-ash"}},
                "fm": {
                    "working": {
                        "channel_settings": [
                            {
                                "name": "GFP",
                                "excitation_wavelength": 488,
                                "emission_wavelength": 520,
                                "power": 0.05,
                                "exposure_time": 0.2,
                            }
                        ]
                    },
                    "recent_channels": [{"name": "Reflection"}],
                },
                "from_the_future": {"x": 1},
            }
        )
    }

    assert sections["Saved positions"] == [
        ("cryo", "1.00", "-2.00", "0.00", "0.0°", "—")
    ]
    assert sections["Grids in the holder"] == [("Slot-01", "grid-ash")]
    assert sections["Fluorescence channels"] == [
        ("GFP", "488 nm", "520 nm", "5.0 %", "200 ms")
    ]
    assert sections["Recent channels"] == [("Reflection", "—", "Reflection", "—", "—")]
    assert sections["Not used by this version"] == [("from_the_future", "dict")]


def test_an_empty_session_has_nothing_in_each_section():
    sections = session_sections({})

    assert [title for title, _, _ in sections] == [
        "Saved positions",
        "Grids in the holder",
        "Fluorescence channels",
        "Recent channels",
    ]
    assert all(rows == [] for _, _, rows in sections)


def test_the_calibration_tab_shows_the_grid_in_each_slot(qapp, microscope):
    from fibsem.structures.settings import SampleGrid

    microscope.sample_handling.assign_grid("Slot-01", SampleGrid(name="grid-ash"))

    assert slot_rows(microscope.sample_handling.holder)[0][2] == "grid-ash"
    window = MicroscopeConfigurationWindow(microscope)
    assert "grid-ash" in _texts(window.tabs.widget(1))


def test_the_session_tab_shows_this_configuration_s_file(qapp, microscope):
    from fibsem.saved_positions import save_saved_positions
    from fibsem.session_state import session_state_for
    from fibsem.structures.settings import FibsemStagePosition

    save_saved_positions(
        [FibsemStagePosition(name="cryo")], session_state_for(microscope, writable=True)
    )
    window = MicroscopeConfigurationWindow(microscope)
    text = _texts(window.tabs.widget(3))

    assert session_state_for(microscope).path.name in text
    assert "Saved positions  ·  1" in text
    assert "cryo" in text


# ---------------------------------------------------------------------------
# The Defaults tab: one Save for the window
# ---------------------------------------------------------------------------


@pytest.fixture
def site(tmp_path):
    """A copy of a shipped configuration, so Save writes somewhere disposable."""
    import shutil

    path = tmp_path / "site.yaml"
    shutil.copy(
        os.path.join(cfg.SHIPPED_CONFIG_PATH, "sim-iflm-configuration.yaml"), path
    )
    microscope, _ = utils.setup_session(
        config_path=str(path), manufacturer="Demo", setup_logging=False
    )
    yield microscope
    microscope.disconnect()


def _edit(window, micrometres: float = 80.0) -> None:
    window.defaults.electron.hfw.setValue(micrometres)


def test_a_new_window_has_nothing_to_save(qapp, site, toasts):
    window = MicroscopeConfigurationWindow(site)

    assert not window.has_unsaved_changes()
    assert window.label_unsaved.text() == ""
    assert not window.pushButton_save.isEnabled()
    assert window.tabs.tabText(2) == "Defaults"


def test_an_edit_says_where_the_unsaved_change_is(qapp, site, toasts):
    window = MicroscopeConfigurationWindow(site)

    _edit(window)

    assert window.label_unsaved.text() == "Unsaved changes  ·  Defaults  ·  site.yaml"
    assert window.tabs.tabText(2) == "Defaults •"
    assert window.pushButton_save.isEnabled()


def test_save_writes_the_defaults_and_clears_the_change(qapp, site, toasts):
    window = MicroscopeConfigurationWindow(site)
    _edit(window)

    window.pushButton_save.click()

    written = utils.load_yaml(site.configuration_path)
    assert written["defaults"]["electron"]["hfw"] == pytest.approx(80.0e-6)
    assert not window.has_unsaved_changes()
    assert window.tabs.tabText(2) == "Defaults"


@pytest.mark.parametrize(
    "answer, closed, saved",
    [("Cancel", False, False), ("Discard", True, False), ("Save", True, True)],
)
def test_closing_with_unsaved_changes_asks_first(
    qapp, site, toasts, monkeypatch, answer, closed, saved
):
    from qtpy.QtWidgets import QMessageBox

    asked = []
    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *a, **k: asked.append(a) or getattr(QMessageBox, answer),
    )
    before = utils.load_yaml(site.configuration_path)["defaults"]["electron"]["hfw"]
    window = MicroscopeConfigurationWindow(site)
    window.show()
    _edit(window)

    window.pushButton_close.click()

    assert len(asked) == 1
    assert window.isVisible() is not closed
    after = utils.load_yaml(site.configuration_path)["defaults"]["electron"]["hfw"]
    assert (after == pytest.approx(80.0e-6)) is saved
    assert saved or after == before
    window.close_without_asking()


def test_closing_with_nothing_to_save_does_not_ask(qapp, site, toasts, monkeypatch):
    from qtpy.QtWidgets import QMessageBox

    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: pytest.fail("asked"))
    window = MicroscopeConfigurationWindow(site)
    window.show()

    window.pushButton_close.click()

    assert not window.isVisible()


def test_a_calibration_with_an_offset_shows_in_the_viewers_zone(qapp, microscope):
    """New records carry their UTC offset; the fake slot's does not."""
    _fake_calibrated_slot(microscope)
    holder = microscope.sample_handling.holder
    holder.slots["Slot-01"].calibration.captured_at = "2026-09-24T17:51:10+00:00"
    local = datetime(2026, 9, 24, 17, 51, 10, tzinfo=timezone.utc).astimezone()

    rows = slot_rows(holder)
    assert rows[0][4] == f"{local:%Y-%m-%d %H:%M:%S}"


# The FM's place: an offset FM's offset and pose, saved by the same Save
# ---------------------------------------------------------------------------


def test_the_fm_place_shows_the_configured_offset(qapp, site, toasts):
    window = MicroscopeConfigurationWindow(site)
    offset = site.system.stage.devices["FM"].offset

    assert window.fm_place.offset_x.value() == pytest.approx(offset.x * 1e3)
    assert window.fm_place.offset_y.value() == pytest.approx((offset.y or 0.0) * 1e3)
    fib = site.stage_movement.orientation("FIB")
    assert window.fm_place.pose_r.value() == pytest.approx(np.degrees(fib.r), abs=0.01)
    assert window.fm_place.pose_t.value() == pytest.approx(np.degrees(fib.t), abs=0.01)
    assert window.fm_place.values()[1] is None  # FIB's pose: nothing to save


def test_an_fm_place_edit_is_unsaved_on_the_calibration_tab(qapp, site, toasts):
    window = MicroscopeConfigurationWindow(site)

    window.fm_place.offset_x.setValue(48.7852)

    assert window.has_unsaved_changes()
    assert (
        window.label_unsaved.text() == "Unsaved changes  ·  Calibration  ·  site.yaml"
    )
    assert window.tabs.tabText(1) == "Calibration •"


def test_save_writes_the_fm_offset_and_pose(qapp, site, toasts):
    """The METEOR of 2026-10-29: CALIB dx, dy, and odemis's FM posture."""
    window = MicroscopeConfigurationWindow(site)
    form = window.fm_place
    form.offset_x.setValue(48.7852)
    form.offset_y.setValue(-0.087)
    form.pose_r.setValue(107.0)
    form.pose_t.setValue(20.3)

    window.pushButton_save.click()

    devices = utils.load_yaml(site.configuration_path)["hardware"]["devices"]
    (fm,) = [d for d in devices if d["name"] == "fm"]
    assert fm["offset"]["x"] == pytest.approx(48.7852e-3)
    assert fm["offset"]["y"] == pytest.approx(-0.087e-3)
    assert fm["orientations"] == [{"name": "FM", "r": 107.0, "t": 20.3}]
    assert not window.has_unsaved_changes()
    assert "Reconnect to use them" in " ".join(str(t[0]) for t in toasts)
    # and the file reads back with that pose
    settings = utils.load_microscope_configuration(site.configuration_path)
    pose = settings.system.stage.devices["FM"].pose
    assert (pose.r, pose.t) == pytest.approx(
        (float(np.radians(107.0)), float(np.radians(20.3)))
    )


def _place(path, offset, pose):
    """Write the FM's place and orientation as the gateway's FM page does."""
    from pathlib import Path

    from fibsem.gateway import configuration_fm

    first = "FIB" if pose is None else {"name": "FM", "r": pose[0], "t": pose[1]}
    configuration_fm.save(
        Path(path),
        {"offset": {"x": offset[0], "y": offset[1]}, "orientations": [first]},
    )


def test_a_pose_put_back_to_fib_s_saves_no_pose(qapp, site, toasts):
    _place(site.configuration_path, (0.05, 0.0), (107.0, 20.3))
    window = MicroscopeConfigurationWindow(site)  # the session's FM is still at FIB's
    form = window.fm_place
    form.pose_r.setValue(107.0)
    fib = site.stage_movement.orientation("FIB")
    form.pose_r.setValue(float(np.degrees(fib.r)))
    form.offset_x.setValue(49.0)

    window.pushButton_save.click()

    devices = utils.load_yaml(site.configuration_path)["hardware"]["devices"]
    (fm,) = [d for d in devices if d["name"] == "fm"]
    assert fm["orientations"] == ["FIB"]


def test_clearing_the_pose_goes_back_to_imaging_in_fib(qapp, site, toasts):
    _place(site.configuration_path, (0.05, 0.0), (107.0, 20.3))

    _place(site.configuration_path, (0.05, 0.0), None)

    devices = utils.load_yaml(site.configuration_path)["hardware"]["devices"]
    (fm,) = [d for d in devices if d["name"] == "fm"]
    assert fm["orientations"] == ["FIB"]


def test_use_the_stage_s_pose_takes_r_and_t_from_the_stage(qapp, site, toasts):
    site.stage_movement.move_to_orientation("SEM")
    window = MicroscopeConfigurationWindow(site)

    window.fm_place.use_stage_pose()

    here = site.stage.position.get_value()
    assert window.fm_place.pose_r.value() == pytest.approx(
        float(np.degrees(here.r)) % 360.0, abs=0.01
    )
    assert window.fm_place.pose_t.value() == pytest.approx(
        float(np.degrees(here.t)), abs=0.01
    )


def test_read_from_the_vendor_fills_the_offset_and_pose(
    qapp, site, toasts, monkeypatch
):
    monkeypatch.setattr(type(site), "fm_placement_source", "odemis")
    site.vendor_fm_placement = lambda: ((0.0487852, -8.7e-05), (107.0, 20.3))
    window = MicroscopeConfigurationWindow(site)
    form = window.fm_place

    form.button_vendor.click()

    assert form.values() == (
        pytest.approx((0.0487852, -8.7e-05)),
        pytest.approx((107.0, 20.3)),
    )
    assert window.has_unsaved_changes()  # saved only by Save


def test_a_backend_with_nothing_to_read_has_no_read_button(qapp, site, toasts):
    assert MicroscopeConfigurationWindow(site).fm_place.button_vendor is None


def test_a_compustage_has_no_fm_place_to_edit(qapp, toasts):
    from tests.fixtures.fm_microscope import SIM_COMPUSTAGE_CONFIG

    microscope, _ = utils.setup_session(
        config_path=SIM_COMPUSTAGE_CONFIG, manufacturer="Demo", setup_logging=False
    )
    try:
        assert MicroscopeConfigurationWindow(microscope).fm_place is None
    finally:
        microscope.disconnect()


def test_the_rest_of_the_fm_entry_shows_with_its_source(qapp, site, toasts):
    _place(site.configuration_path, (0.05, 0.0), (107.0, 20.3))
    window = MicroscopeConfigurationWindow(site)
    form = window.fm_place

    assert "FM at r 107°, t 20.3°" in form.summary["orientations"].text()
    assert "worked out" in form.summary["camera_tilt"].text()
    assert "(from the file)" in form.summary["range"].text()
    assert form.offset_x.isReadOnly() and form.pose_r.isReadOnly()
    assert form.button_edit.text() == "Edit on the gateway page"
