"""Fluorescence Microscope Travel in the Qt app: the stage control's FM button, the Calibration tab's
entry, and the calibration dialog, on the offset simulator."""

import os
import sys

import pytest

pytest.importorskip(
    "qtpy.QtWidgets"
)  # CI installs .[test] only; the UI extra is deliberate

from qtpy.QtCore import QEventLoop, QTimer
from qtpy.QtWidgets import QLabel

import fibsem.config as cfg
from fibsem import utils
from fibsem.structures.image import FibsemImage
from fibsem.structures.settings import BeamType, FibsemStagePosition
from fibsem.structures.system import DeviceCalibration, InsertableDeviceState
from fibsem.ui.FibsemImageSettingsWidget import FibsemImageSettingsWidget
from fibsem.ui.FibsemMovementWidget import FibsemMovementWidget
from fibsem.ui.widgets.microscope_configuration_window import (
    MicroscopeConfigurationWindow,
)
from fibsem.ui.widgets.sem_to_fm_dialog import (
    CONFIRM,
    MOVE,
    MOVED,
    STEP_BEAMS,
    STEP_FM,
    STEP_RETURN,
    STEP_ROTATION,
    STEP_SAVE,
    SemToFmDialog,
)
from fibsem.ui.widgets.stage_control_widget import FM_NEEDS_CALIBRATION, travel_route

sys.path.insert(0, os.path.dirname(__file__))  # not str.rsplit: Windows paths
from test_viewer_less_widgets import _CanvasHost  # noqa: E402

from tests.waiting import qt_wait_for

IFLM_CONFIG = os.path.join(cfg.SHIPPED_CONFIG_PATH, "sim-iflm-configuration.yaml")
NOMINAL_X = 48.8e-3


def _pump(ms: int = 200) -> None:
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


def _offset_session(tmp_path, calibrated: bool):
    settings = utils.load_yaml(IFLM_CONFIG)
    if not calibrated:
        del settings["calibration"]["devices"]
    path = tmp_path / "configuration.yaml"
    utils.save_yaml(path, settings)
    microscope, image = utils.setup_session(config_path=str(path))
    return microscope, image, str(path)


def _control(host, microscope, image):
    host.image_widget = FibsemImageSettingsWidget(
        microscope=microscope,
        image_settings=image.image,
        parent=host,
        view_controller=lambda: host.view_controller,
        toggle_movement=lambda enable: host.movement_widget._toggle_interactions(
            enable, caller="ui"
        ),
    )
    host.movement_widget = FibsemMovementWidget(
        microscope=microscope,
        image_widget=host.image_widget,
        view_controller=lambda: host.view_controller,
        milling_widget=lambda: host.milling_widget,
        parent=host,
    )
    return host.movement_widget.control_widget


@pytest.fixture
def stage_control(qapp, tmp_path, monkeypatch):
    """The stage control on a calibrated offset simulator. Images are not retaken
    after a move, and every travel confirmation is answered OK and recorded."""
    microscope, image, _ = _offset_session(tmp_path, calibrated=True)
    host = _CanvasHost()
    control = _control(host, microscope, image)
    monkeypatch.setattr(control, "update_ui_after_movement", lambda *a, **k: None)
    asked = []

    def confirm(steps):
        asked.append(steps)
        return True

    monkeypatch.setattr(control, "_confirm_travel", confirm)
    yield microscope, control, asked
    host.deleteLater()


def _press(control, button) -> None:
    button.click()
    assert qt_wait_for(lambda: control.pushButton_move.isEnabled())


# ── the FM button ────────────────────────────────────────────────────────


def test_the_fm_button_is_off_until_sem_to_fm_is_calibrated(qapp, tmp_path):
    microscope, image, _ = _offset_session(tmp_path, calibrated=False)
    host = _CanvasHost()
    control = _control(host, microscope, image)

    assert not control.pushButton_move_to_fm.isHidden()
    assert control.pushButton_move_to_fm.isEnabled() is False
    assert control.pushButton_move_to_fm.toolTip() == FM_NEEDS_CALIBRATION

    microscope.system.stage.device_calibration = DeviceCalibration(
        fibsem=FibsemStagePosition(x=0.0, y=0.0, z=0.0),
        fm=FibsemStagePosition(x=NOMINAL_X, y=0.0, z=0.0),
    )
    control.update_ui()
    _pump()
    assert control.pushButton_move_to_fm.isEnabled() is True
    host.deleteLater()


def test_a_compustage_has_no_fm_button(qapp):
    microscope, image = utils.setup_session(
        config_path=os.path.join(
            cfg.SHIPPED_CONFIG_PATH, "sim-arctis-configuration.yaml"
        )
    )
    host = _CanvasHost()
    control = _control(host, microscope, image)
    assert control.pushButton_move_to_fm.isHidden()
    host.deleteLater()


def test_the_route_is_listed_for_a_travel_and_not_for_a_turn(stage_control):
    microscope, _, _ = stage_control
    microscope.stage_movement.move_to_orientation("SEM")

    assert travel_route(microscope, "FM", "FIB") == [
        "Retract the objective to z = -10.000 mm",
        "Turn to the FIB orientation at the beams (r = 180.0°, t = 17.0°)",
        "Travel 48.8 mm to the FM, to x = 48.800 mm, y = 0.000 mm, z = 0.000 mm",
        "Insert the objective to z = 6.000 mm",
    ]
    assert travel_route(microscope, "FIBSEM", "FIB") == []


def test_the_fm_button_travels_and_sem_brings_the_stage_back(stage_control):
    microscope, control, asked = stage_control
    movement = microscope.stage_movement
    microscope.stage_movement.move_to_orientation("FIB")

    _press(control, control.pushButton_move_to_fm)
    assert movement.current_device() == "FM"
    assert microscope.fm.objective.state is InsertableDeviceState.INSERTED
    assert asked[-1][-2:] == [
        "Travel 48.8 mm to the FM, to x = 48.800 mm, y = 0.000 mm, z = 0.000 mm",
        "Insert the objective to z = 6.000 mm",
    ]

    _press(control, control.pushButton_move_to_sem_orientation)
    assert movement.current_device() == "FIBSEM"
    assert movement.stage_orientation() == "SEM"
    assert microscope.fm.objective.state is InsertableDeviceState.RETRACTED
    assert asked[-1] == [
        "Retract the objective to z = -10.000 mm",
        "Travel 48.8 mm back to the beams, to x = 0.000 mm, y = 0.000 mm, z = 0.000 mm",
        "Turn to the SEM orientation at the beams (r = 0.0°, t = 35.0°)",
    ]


def test_a_turn_at_the_beams_is_not_asked_about(stage_control):
    microscope, control, asked = stage_control
    microscope.stage_movement.move_to_orientation("FIB")

    _press(control, control.pushButton_move_to_sem_orientation)

    assert microscope.stage_movement.stage_orientation() == "SEM"
    assert asked == []


def test_a_cancelled_travel_does_not_move(stage_control, monkeypatch):
    microscope, control, _ = stage_control
    microscope.stage_movement.move_to_orientation("FIB")
    before = microscope.stage.position.get_value()
    monkeypatch.setattr(control, "_confirm_travel", lambda steps: False)

    control.pushButton_move_to_fm.click()
    _pump()

    assert microscope.stage.position.get_value().x == pytest.approx(before.x)
    assert control.pushButton_move_to_fm.isEnabled()


# ── the Calibration tab ──────────────────────────────────────────────────


def _calibration_tab_button(window):
    from qtpy.QtWidgets import QPushButton

    return window.tabs.widget(1).findChild(QPushButton, "calibrate_sem_to_fm")


def test_the_calibration_tab_offers_sem_to_fm_on_an_offset_mount(qapp, tmp_path):
    microscope, _, _ = _offset_session(tmp_path, calibrated=False)
    window = MicroscopeConfigurationWindow(microscope)

    assert window.tabs.tabText(1) == "Calibration"
    assert _calibration_tab_button(window) is not None
    window.close_without_asking()

    arctis, _ = utils.setup_session(
        config_path=os.path.join(
            cfg.SHIPPED_CONFIG_PATH, "sim-arctis-configuration.yaml"
        )
    )
    window = MicroscopeConfigurationWindow(arctis)
    assert _calibration_tab_button(window) is None
    window.close_without_asking()


# ── the dialog ───────────────────────────────────────────────────────────


def _dialog(tmp_path, monkeypatch):
    """The dialog on an uncalibrated offset simulator, at SEM, with blank images,
    no coincidence measurement and every move answered yes and recorded."""
    microscope, _, path = _offset_session(tmp_path, calibrated=False)
    microscope.stage_movement.move_to_orientation("SEM")
    dialog = SemToFmDialog(microscope, configuration_path=path)
    monkeypatch.setattr(dialog.calibration, "measure_coincidence", lambda name: {})
    blank = FibsemImage.generate_blank_image(resolution=(64, 48))
    monkeypatch.setattr(microscope.imaging, "acquire", lambda *a, **k: blank)
    asked = []

    def confirm(text):
        asked.append(text)
        return True

    monkeypatch.setattr(dialog, "_confirm_move", confirm)
    return microscope, dialog, asked


def _press_line(dialog, key, name) -> None:
    button = dialog.line_buttons[key][name]
    assert qt_wait_for(lambda: button.isEnabled())
    button.click()
    assert qt_wait_for(lambda: not dialog._busy())
    _pump(50)


def test_only_the_line_in_hand_takes_a_click(qapp, tmp_path, monkeypatch):
    _, dialog, _ = _dialog(tmp_path, monkeypatch)
    assert dialog._step == STEP_ROTATION
    assert dialog.line_buttons["centre"][CONFIRM].isEnabled()
    assert not dialog.line_buttons["turn"][MOVE].isEnabled()
    assert not dialog.line_buttons["mark"][CONFIRM].isEnabled()
    dialog.reject()


def test_a_move_lists_its_route_and_asks_first(qapp, tmp_path, monkeypatch):
    microscope, dialog, asked = _dialog(tmp_path, monkeypatch)
    dialog.button_keep.click()
    assert dialog._step == STEP_BEAMS
    microscope.stage_movement.move_to_orientation("FIB")
    _press_line(dialog, "beams", CONFIRM)

    route = dialog.findChild(QLabel, "route-travel")
    assert route is not None and "Travel 48.8 mm to the FM" in route.text()

    monkeypatch.setattr(dialog, "_confirm_move", lambda text: False)
    dialog.line_buttons["travel"][MOVE].click()
    _pump()
    assert microscope.stage_movement.current_device() != "FM"
    assert dialog._step == STEP_BEAMS
    dialog.reject()


def test_one_site_round_trip_to_save(qapp, tmp_path, monkeypatch):
    microscope, dialog, asked = _dialog(tmp_path, monkeypatch)
    before = microscope.system.stage.rotation_centre_correction

    _press_line(dialog, "centre", CONFIRM)
    _press_line(dialog, "turn", MOVE)
    assert "Turn to the FIB orientation at the beams, to x =" in asked[-1]
    dialog._on_click(30.0, 20.0, [])
    _press_line(dialog, "mark", CONFIRM)
    assert dialog._step == STEP_BEAMS

    _press_line(dialog, "beams", CONFIRM)
    _press_line(dialog, "travel", MOVE)
    assert dialog._step == STEP_FM
    assert microscope.stage_movement.current_device() == "FM"
    assert "Travel 48.8 mm to the FM" in asked[-1]

    _press_line(dialog, "fm", CONFIRM)
    _press_line(dialog, "back", MOVE)
    assert dialog._step == STEP_RETURN
    assert not dialog.line_buttons["residual"][CONFIRM].isEnabled()
    dialog._on_click(32.0, 24.0, [])
    _press_line(dialog, "residual", CONFIRM)
    assert dialog._step == STEP_SAVE
    assert dialog.table.rowCount() == 1
    assert dialog.button_save.isEnabled()

    dialog.reject()
    assert microscope.system.stage.rotation_centre_correction == before


def test_closing_waits_for_the_stage_to_stop(qapp, tmp_path, monkeypatch):
    _, dialog, _ = _dialog(tmp_path, monkeypatch)
    dialog._running = True
    dialog._set_buttons(False)
    assert not dialog.button_cancel.isEnabled()
    dialog.reject()
    assert "Wait for the stage to stop" in dialog.status_label.text()
    dialog._finished()
    assert dialog.button_cancel.isEnabled()
    dialog.reject()


def test_a_return_by_hand_is_shown_but_not_recorded(qapp, tmp_path, monkeypatch):
    microscope, dialog, _ = _dialog(tmp_path, monkeypatch)
    dialog.button_keep.click()
    microscope.stage_movement.move_to_orientation("FIB")
    _press_line(dialog, "beams", CONFIRM)
    _press_line(dialog, "travel", MOVE)
    _press_line(dialog, "fm", CONFIRM)
    microscope.stage_movement.move_to_device("FIBSEM", orientation="FIB")
    _press_line(dialog, "back", MOVED)
    dialog._on_click(32.0, 24.0, [])
    _press_line(dialog, "residual", CONFIRM)
    site = dialog.calibration.sites[-1]
    assert site.returned_by_hand
    assert site.to_dict()["residual"] is None
    dialog.reject()


def test_ive_moved_counts_only_where_the_stage_is(qapp, tmp_path, monkeypatch):
    microscope, dialog, asked = _dialog(tmp_path, monkeypatch)
    dialog.button_keep.click()
    microscope.stage_movement.move_to_orientation("FIB")
    _press_line(dialog, "beams", CONFIRM)

    dialog.line_buttons["travel"][MOVED].click()
    _pump()
    assert dialog._step == STEP_BEAMS
    assert "not at the FM" in dialog.status_label.text()

    with microscope.stage_movement.calibrating():
        microscope.stage_movement.move_to_device("FM")
    _press_line(dialog, "travel", MOVED)
    assert dialog._step == STEP_FM
    assert asked == []
    dialog.reject()


def test_the_fm_step_shows_the_sem_image_in_a_corner_and_swaps(
    qapp, tmp_path, monkeypatch
):
    microscope, dialog, _ = _dialog(tmp_path, monkeypatch)
    dialog.button_keep.click()
    microscope.stage_movement.move_to_orientation("FIB")
    dialog.button_acquire_beam.click()
    assert qt_wait_for(lambda: not dialog._busy())
    _press_line(dialog, "beams", CONFIRM)
    _press_line(dialog, "travel", MOVE)
    dialog.show()
    _pump()

    assert dialog.current_view.inset.isVisible()
    assert dialog.current_view.inset_label.text() == "SEM"
    dialog._swap()
    assert dialog.current_view.inset_label.text() == "FM"
    # Swapped, the large image is the SEM one: a double-click there moves nothing.
    assert dialog._clicked_offset(10.0, 10.0) is None
    dialog.reject()


def test_a_double_click_on_the_fm_image_centres_the_point(qapp, tmp_path, monkeypatch):
    microscope, dialog, _ = _dialog(tmp_path, monkeypatch)
    dialog.button_keep.click()
    microscope.stage_movement.move_to_orientation("FIB")
    dialog.button_acquire_beam.click()
    assert qt_wait_for(lambda: not dialog._busy())
    _press_line(dialog, "beams", CONFIRM)
    _press_line(dialog, "travel", MOVE)
    image = dialog._current_image
    h, w = image.data.shape[:2]
    before = microscope.stage.position.get_value()

    dialog._on_double_click(w / 2 + 50, h / 2, ())
    assert qt_wait_for(lambda: not dialog._busy())

    after = microscope.stage.position.get_value()
    assert after.x - before.x == pytest.approx(50 * image.metadata.pixel_size_x)
    assert after.y == pytest.approx(before.y)
    dialog.reject()


def test_at_the_beams_fib_is_large_and_a_swap_makes_sem_clickable(
    qapp, tmp_path, monkeypatch
):
    microscope, dialog, _ = _dialog(tmp_path, monkeypatch)
    dialog.button_keep.click()
    dialog.button_acquire_beam.click()
    assert qt_wait_for(lambda: not dialog._busy())

    assert dialog._big()[1] is BeamType.ION
    assert dialog.current_view.inset_label.text() == "SEM"
    dialog._swap()
    assert dialog._big()[1] is BeamType.ELECTRON
    assert dialog._clicked_offset(10.0, 10.0) is not None
    dialog.reject()


def test_a_click_is_marked_on_the_image_until_the_next_one(qapp, tmp_path):
    microscope, _, path = _offset_session(tmp_path, calibrated=False)
    dialog = SemToFmDialog(microscope, configuration_path=path)
    blank = FibsemImage.generate_blank_image(resolution=(64, 48))
    dialog._show_current(blank, BeamType.ELECTRON, "SEM")

    dialog._on_click(10.0, 12.0, [])
    assert dialog.click_marker.get_points() == [(10.0, 12.0)]

    dialog._show_current(blank, BeamType.ELECTRON, "SEM")
    assert dialog.click_marker.get_points() == []
    dialog.reject()
