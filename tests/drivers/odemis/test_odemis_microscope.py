"""OdemisThermoMicroscope against an odemis client that has only the real methods.

The client is a hand-written stand-in for ``odemis.driver.autoscript_client.SEM``:
every method on it exists on the real client with the same name and arguments, and
nothing else does, so a call to a method odemis does not have fails here as it would
on a METEOR. A ``MagicMock`` answers every call, which is how ``run_auto_focus`` and
``connection.vacuum`` went unnoticed.

No odemis installation or hardware required: odemis is replaced by the stub modules
in tests/fm/_odemis_stubs.py, and the microscope is created without __init__.
"""

import os

import numpy as np
import pytest

import fibsem.config as cfg
from fibsem import utils
from fibsem.microscope import MovedWarning, _chamber_state_name
from fibsem.milling import FibsemMillingStage
from fibsem.milling.patterning.patterns import PolygonPattern
from fibsem.milling.progress import MillingProgressStatus
from fibsem.milling.tasks import FibsemMillingTask, FibsemMillingTaskConfig
from fibsem.structures.image import FibsemImage
from fibsem.structures.settings import (
    BeamType,
    FibsemBitmapSettings,
    FibsemCircleSettings,
    FibsemMillingSettings,
    FibsemPolygonSettings,
    FibsemRectangleSettings,
    ImageSettings,
    MillingState,
)
from fibsem.structures.system import FibsemExperimentRef, FibsemUser
from tests.fm import _odemis_stubs as stubs

ODEMIS_CONFIG_PATH = os.path.join(cfg.SHIPPED_CONFIG_PATH, "odemis-configuration.yaml")

FRAME_SHAPE = (1024, 1536)  # rows, columns


class FakeOdemisClient:
    """The subset of ``autoscript_client.SEM`` the microscope uses, by its real names.

    Return values follow the AutoScript adapter (xtadapter 1.16.0): ion currents as
    choices and electron currents as a range.
    """

    def __init__(self):
        self.calls = []
        self.settings = {
            channel: {
                "resolution": (FRAME_SHAPE[1], FRAME_SHAPE[0]),
                "hfw": 150e-6,
                "dwell_time": 1e-6,
                "working_distance": 4e-3,
            }
            for channel in ("electron", "ion")
        }
        self.chamber_state = "Pumped"

    def _record(self, name, *args):
        self.calls.append((name, *args))

    # imaging
    def acquire_image(self, channel, frame_settings=None):
        self._record("acquire_image", channel, frame_settings)
        width, height = self.settings[channel]["resolution"]
        return np.zeros((height, width), dtype=np.uint8), {}

    def set_full_frame_scan_mode(self, channel):
        self._record("set_full_frame_scan_mode", channel)

    def set_reduced_area_scan_mode(self, channel, left, top, width, height):
        self._record("set_reduced_area_scan_mode", channel)

    def run_auto_contrast_brightness(self, channel, parameters=None):
        self._record("run_auto_contrast_brightness", channel)

    # beam
    def get_resolution(self, channel):
        return self.settings[channel]["resolution"]

    def set_resolution(self, resolution, channel):
        self._record("set_resolution", resolution, channel)
        self.settings[channel]["resolution"] = tuple(resolution)

    def get_field_of_view(self, channel):
        return self.settings[channel]["hfw"]

    def set_field_of_view(self, hfw, channel):
        self._record("set_field_of_view", hfw, channel)
        self.settings[channel]["hfw"] = hfw

    def get_dwell_time(self, channel):
        return self.settings[channel]["dwell_time"]

    def set_dwell_time(self, dwell_time, channel):
        self._record("set_dwell_time", dwell_time, channel)
        self.settings[channel]["dwell_time"] = dwell_time

    def get_working_distance(self, channel):
        return self.settings[channel]["working_distance"]

    def set_working_distance(self, working_distance, channel):
        self._record("set_working_distance", working_distance, channel)
        self.settings[channel]["working_distance"] = working_distance

    def get_beam_is_on(self, channel):
        return True

    def beam_is_blanked(self, channel):
        return False

    def get_beam_current(self, channel):
        return 1e-9

    def get_high_voltage(self, channel):
        return 30e3

    def get_scan_rotation(self, channel):
        return 0.0

    def get_beam_shift(self, channel):
        return (0.0, 0.0)

    def get_stigmator(self, channel):
        return (0.0, 0.0)

    def beam_current_info(self, channel):
        if channel == "ion":
            return {"unit": "A", "choices": [1e-12, 1e-11, 1e-10]}
        return {"unit": "A", "range": (1e-12, 1e-11)}

    def high_voltage_info(self, channel):
        return {"unit": "V", "range": (1000, 20000)}

    def field_of_view_info(self, channel):
        return {"unit": "m", "range": (1e-6, 1.5e-3)}

    def dwell_time_info(self, channel):
        return {"unit": "s", "range": (25e-9, 1e-3)}

    # detector
    def get_detector_type(self, channel):
        return "ETD"

    def get_detector_mode(self, channel):
        return "SecondaryElectrons"

    def get_brightness(self, channel):
        return 0.5

    def get_contrast(self, channel):
        return 0.5

    def detector_type_info(self, channel):
        return {"choices": {"ETD", "TLD"}}

    def detector_mode_info(self, channel):
        return {"choices": {"SecondaryElectrons", "BackscatterElectrons"}}

    # stage
    def is_homed(self):
        return True

    def is_linked(self):
        return False

    # chamber
    def get_chamber_state(self):
        return self.chamber_state

    def get_pressure(self):
        return 1e-4

    # beam control, as milling uses it
    def set_high_voltage(self, voltage, channel):
        self._record("set_high_voltage", voltage, channel)

    def set_beam_current(self, current, channel):
        self._record("set_beam_current", current, channel)

    def set_beam_shift(self, x, y, channel):
        self._record("set_beam_shift", x, y, channel)

    def set_active_view(self, view):
        self._record("set_active_view", view)

    def set_active_device(self, device):
        self._record("set_active_device", device)

    # patterning
    def set_patterning_mode(self, mode):
        self._record("set_patterning_mode", mode)

    def set_default_application_file(self, application_file):
        self._record("set_default_application_file", application_file)

    def set_default_patterning_beam_type(self, channel):
        self._record("set_default_patterning_beam_type", channel)

    def clear_patterns(self):
        self._record("clear_patterns")

    def get_patterning_state(self):
        self._record("get_patterning_state")
        return "Idle"

    def create_rectangle(self, parameters):
        self._record("create_rectangle", parameters)
        return {"id": 1, "time": 1.0}

    def create_circle(self, parameters):
        self._record("create_circle", parameters)
        return {"id": 2, "time": 1.0}

    def create_line(self, parameters):
        self._record("create_line", parameters)
        return {"id": 3, "time": 1.0}


class FakeStage:
    def __init__(self):
        self.position = stubs.FakeVA({"x": 0, "y": 0, "z": 0, "rz": 0, "rx": 0})
        self.moves = []
        # meteor0012, 2026-10-29
        self.metadata = {
            stubs.MD_CALIB: {"version": "tfs_3", "dx": 0.0487852, "dy": -8.7e-05},
            stubs.MD_FAV_FM_POS_ACTIVE: {"rx": 0.3543018, "rz": 1.8675},
        }

    def getMetadata(self):
        return dict(self.metadata)

    def moveAbs(self, pos):
        self.moves.append(dict(pos))
        self.position._value = {**self.position.value, **pos}
        return stubs.FakeFuture()

    def moveRel(self, shift):
        self.moves.append({k: self.position.value[k] + v for k, v in shift.items()})
        self.position._value = {**self.position.value, **self.moves[-1]}
        return stubs.FakeFuture()


@pytest.fixture
def microscope(odemis_microscope_cls):
    microscope = object.__new__(odemis_microscope_cls)  # skip __init__ (hardware)
    microscope.system = utils.load_microscope_configuration(ODEMIS_CONFIG_PATH).system
    from fibsem.drivers.odemis.connection import OdemisConnection

    microscope._connection = OdemisConnection(
        FakeOdemisClient(), FakeStage(), microscope._threading_lock
    )
    microscope.fm = None
    microscope.user = FibsemUser()
    microscope.experiment = FibsemExperimentRef()
    microscope.milling_channel = BeamType.ION
    microscope._build_odemis_devices()
    microscope._build_milling()
    microscope._build_imaging()
    microscope._connection.sdk.calls.clear()
    return microscope


def test_acquire_image_with_settings_stamps_the_shared_metadata(microscope):
    image_settings = ImageSettings(
        beam_type=BeamType.ELECTRON, resolution=[1536, 1024], hfw=100e-6
    )

    image = microscope.imaging.acquire(image_settings=image_settings)

    assert isinstance(image, FibsemImage)
    assert image.data.shape == FRAME_SHAPE
    assert image.metadata.pixel_size.x == pytest.approx(100e-6 / 1536)
    # what Session.stamp adds, as on every other backend
    assert image.metadata.system_info is not None
    assert image.metadata.hardware_geometry is not None
    assert image.metadata.experiment is not microscope.experiment


def test_acquire_image_with_beam_type_uses_the_current_settings(microscope):
    microscope._connection.sdk.settings["ion"]["hfw"] = 80e-6

    image = microscope.imaging.acquire(BeamType.ION)

    assert image.metadata.image_settings.beam_type is BeamType.ION
    assert image.metadata.image_settings.hfw == pytest.approx(80e-6)
    assert image.metadata.image_settings.resolution == [1536, 1024]
    # nothing about the beam was changed to take it
    names = [call[0] for call in microscope._connection.sdk.calls]
    assert names == ["acquire_image"]
    assert microscope._connection.sdk.calls[0] == ("acquire_image", "ion", None)


def test_acquire_image_needs_settings_or_a_beam(microscope):
    with pytest.raises(ValueError), pytest.warns(MovedWarning):
        microscope.acquire_image()


def test_there_is_no_chamber_camera(microscope):
    assert "chamber_camera" not in microscope.devices


def test_auto_focus_runs_the_working_distance_sweep(microscope):
    microscope.imaging.auto_focus(BeamType.ELECTRON)

    names = [call[0] for call in microscope._connection.sdk.calls]
    assert "set_working_distance" in names
    assert "acquire_image" in names


@pytest.mark.parametrize(
    "reported, expected",
    [
        ("Pumped", "Pumped"),
        ("vacuum", "Pumped"),
        ("vented", "Vented"),
        ("prevac", "Unknown"),  # a state the chamber device does not list
    ],
)
def test_chamber_state(microscope, reported, expected):
    microscope._connection.sdk.chamber_state = reported
    assert _chamber_state_name(microscope.chamber_device.state.get_value()) == expected


def test_chamber_pressure(microscope):
    assert microscope.chamber_device.pressure.get_value() == pytest.approx(1e-4)


def test_current_choices(microscope):
    assert microscope.beams[BeamType.ION].parameters["current"].choices == [
        1e-12,
        1e-11,
        1e-10,
    ]
    # the electron range, stepped by doubling as ThermoMicroscope does
    electron = microscope.beams[BeamType.ELECTRON].parameters["current"].choices
    assert electron[0] == pytest.approx(1e-12)
    assert electron[-1] <= 1e-11
    assert all(b == pytest.approx(2 * a) for a, b in zip(electron, electron[1:]))


def test_voltage_choices(microscope):
    assert microscope.beams[BeamType.ELECTRON].parameters["voltage"].choices == [
        1000,
        2000,
        3000,
        5000,
        10000,
        20000,
    ]
    assert microscope.beams[BeamType.ION].parameters["voltage"].choices == [
        1000,
        2000,
        8000,
        16000,
    ]


# -- milling ------------------------------------------------------------


def test_finish_milling_restores_the_beam_and_the_patterning_mode(microscope):
    microscope.milling.finish()

    calls = microscope._connection.sdk.calls
    assert ("clear_patterns",) in calls
    assert ("set_patterning_mode", "Serial") in calls


def test_set_patterning_mode_refuses_unknown_modes(microscope):
    with pytest.raises(ValueError, match="Sideways"):
        microscope.milling.setup(FibsemMillingSettings(patterning_mode="Sideways"))


def test_milling_state_is_read_on_the_milling_channel(microscope):
    assert microscope.milling.state.get_value() is MillingState.IDLE

    names = [call[0] for call in microscope._connection.sdk.calls]
    assert names.index("set_active_view") < names.index("get_patterning_state")


@pytest.mark.parametrize(
    "settings",
    [
        FibsemBitmapSettings(
            width=1e-6, height=1e-6, depth=1e-6, centre_x=0, centre_y=0
        ),
        FibsemPolygonSettings(vertices=[(0, 0), (1e-6, 0), (0, 1e-6)], depth=1e-6),
    ],
)
def test_unsupported_patterns_raise_naming_the_microscope(microscope, settings):
    with pytest.raises(NotImplementedError, match="OdemisThermoMicroscope cannot draw"):
        microscope.milling.draw([settings])


def test_a_task_with_an_unsupported_pattern_fails_and_cleans_up(microscope):
    """The raise replaces a silent no-op that left an empty stage to wait on.

    The stage never reports finished, the task ends failed with the error, and the
    task's cleanup still restores the beam.
    """
    progress = []
    microscope.milling.progress.changed.connect(progress.append)
    stage = FibsemMillingStage(
        name="polygon",
        pattern=PolygonPattern(
            vertices=np.array([[0, 0], [1e-6, 0], [0, 1e-6]]), depth=1e-6
        ),
    )
    stage.milling.milling_voltage = 16e3  # one this fake's ion column offers
    config = FibsemMillingTaskConfig.from_stages([stage], name="polygon")
    config.alignment.enabled = False
    config.acquisition.acquire_final_image = False

    task = FibsemMillingTask(microscope, config)
    task.run()

    statuses = [p.status for p in progress]
    assert MillingProgressStatus.STAGE_STARTED in statuses
    assert MillingProgressStatus.STAGE_FINISHED not in statuses
    assert statuses[-1] is MillingProgressStatus.TASK_FAILED
    assert isinstance(task.error, NotImplementedError)
    assert ("set_patterning_mode", "Serial") in microscope._connection.sdk.calls
    assert "start_milling" not in [call[0] for call in microscope._connection.sdk.calls]


def test_dropped_pattern_settings_are_warned_about(microscope, caplog):
    settings = FibsemRectangleSettings(
        width=1e-6, height=1e-6, depth=1e-6, centre_x=0, centre_y=0, passes=3
    )
    with caplog.at_level("WARNING"):
        microscope.milling.draw([settings])
    assert "passes" in caplog.text

    caplog.clear()
    plain = FibsemRectangleSettings(
        width=1e-6, height=1e-6, depth=1e-6, centre_x=0, centre_y=0
    )
    with caplog.at_level("WARNING"):
        microscope.milling.draw([plain])
    assert "ignores them" not in caplog.text


def test_an_annulus_is_drawn_with_its_inner_diameter(microscope):
    microscope.milling.draw(
        [
            FibsemCircleSettings(
                radius=5e-6, depth=1e-6, centre_x=0, centre_y=0, thickness=1e-6
            )
        ]
    )
    (parameters,) = [
        call[1]
        for call in microscope._connection.sdk.calls
        if call[0] == "create_circle"
    ]
    assert parameters["outer_diameter"] == pytest.approx(10e-6)
    assert parameters["inner_diameter"] == pytest.approx(8e-6)


def test_a_thickness_of_the_radius_or_more_draws_the_whole_disc(microscope):
    microscope.milling.draw(
        [
            FibsemCircleSettings(
                radius=5e-6, depth=1e-6, centre_x=0, centre_y=0, thickness=6e-6
            )
        ]
    )
    (parameters,) = [
        call[1]
        for call in microscope._connection.sdk.calls
        if call[0] == "create_circle"
    ]
    assert parameters["inner_diameter"] == 0.0


def test_a_move_to_an_orientation_carries_x_and_y_round_the_rotation_centre(microscope):
    """Delmic's adapter turns compucentric rotation off, so the driver gives
    the centre and the move itself carries x and y round it. Seen on the odemis sim:
    without it, SEM (1.0, 0.5) mm to FIB turned the stage and left x and y."""
    assert microscope.rotation_centre == (0.0, 0.0)
    stage = microscope._connection.vendor_stage
    microscope._build_stage_movement()  # the fixture skips it; __init__ builds it
    sem = microscope.stage_movement.orientation("SEM")
    stage.position._value = {
        "x": 1e-3,
        "y": 0.5e-3,
        "z": 0.032,
        "rz": sem.r,
        "rx": sem.t,
    }

    microscope.stage_movement.move_to_orientation("FIB")

    fib = microscope.stage_movement.orientation("FIB")
    position = stage.position.value
    assert position["x"] == pytest.approx(-1e-3)
    assert position["y"] == pytest.approx(-0.5e-3)
    assert position["rz"] == pytest.approx(fib.r)
    assert position["rx"] == pytest.approx(fib.t)

    microscope.stage_movement.move_to_orientation("SEM")

    position = stage.position.value
    assert (position["x"], position["y"]) == pytest.approx((1e-3, 0.5e-3))


def test_the_rotation_centre_takes_the_calibrated_correction(microscope):
    microscope.system.stage.rotation_centre_correction = (2e-6, -3e-6)
    assert microscope.rotation_centre == (2e-6, -3e-6)


def test_the_fm_place_is_read_from_stage_bare(microscope):
    origin, pose = microscope.vendor_fm_placement()

    assert microscope.fm_placement_source == "odemis"
    assert origin == pytest.approx((0.0487852, -8.7e-05))
    assert pose == pytest.approx((107.0, 20.3), abs=0.01)


def test_an_fm_place_odemis_does_not_state_is_none(microscope):
    microscope._connection.vendor_stage._target.metadata = {}

    assert microscope.vendor_fm_placement() == (None, None)
