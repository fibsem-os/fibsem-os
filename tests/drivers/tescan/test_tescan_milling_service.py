"""Tescan milling through the milling service, against the calls it always made.

Each case runs over the fake SDK (tests/fixtures/tescan_sdk.py) through
``microscope.milling`` (TescanMilling). tests/fixtures/tescan_milling_calls.json holds
the DrawBeam calls, the presets activated and the results of the same milling by the
microscope's own DrawBeam code, before that code moved into the service; the service
must match them. What the service changes on purpose is asserted on its own: the field
of view is put back too.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

import fibsem.config as cfg
from fibsem import utils
from fibsem.drivers.tescan import sdk
from fibsem.drivers.tescan.services import TescanMilling
from fibsem.milling.progress import MillingProgressStatus
from fibsem.services.milling import UnsupportedPattern
from fibsem.structures.settings import (
    BeamType,
    FibsemBitmapSettings,
    FibsemCircleSettings,
    FibsemLineSettings,
    FibsemMillingSettings,
    FibsemPolygonSettings,
    FibsemRectangleSettings,
    MillingState,
)
from tests.fixtures import tescan_sdk

MILL_PRESET = "30 keV; 1 nA"
IMAGING_PRESET = "30 keV; 100 pA"

# The DrawBeam fakes live with the rest of the fake SDK; imported from here too.
DBStatus = tescan_sdk.DBStatus
FakeDrawBeam = tescan_sdk.FakeDrawBeam


@pytest.fixture
def connect(monkeypatch, tescan_system):
    def make():
        fake = tescan_sdk.FakeTescan()
        fake.FIB.Preset.names = [
            MILL_PRESET,
            IMAGING_PRESET,
            sdk.DEFAULT_IMAGING_PRESET,
        ]
        return tescan_sdk.connect(monkeypatch, tescan_system, fake)

    return make


@pytest.fixture
def tescan_system():
    return utils.load_microscope_configuration(
        os.path.join(cfg.SHIPPED_CONFIG_PATH, "tescan-configuration.yaml")
    ).system


def _recipe(**fields):
    """A recipe milling with MILL_PRESET, read as a protocol file gives it."""
    return FibsemMillingSettings.from_dict(
        {**fields, "driver": {"Tescan": {"preset": MILL_PRESET}}}
    )


def mill(microscope, fake, imaging_preset=IMAGING_PRESET):
    if imaging_preset is not None:
        microscope.ion.preset.value = imaging_preset
    fake.log.clear()
    microscope.milling.setup(_recipe(hfw=80e-6))
    microscope.milling.draw(
        [
            FibsemRectangleSettings(
                width=10e-6, height=5e-6, depth=1e-6, centre_x=0, centre_y=0
            )
        ]
    )
    microscope.milling.draw(
        [FibsemLineSettings(start_x=0, end_x=1e-6, start_y=0, end_y=0, depth=1e-6)]
    )
    microscope.milling.draw(
        [FibsemCircleSettings(radius=2e-6, depth=1e-6, centre_x=0, centre_y=0)]
    )
    estimate = microscope.milling.estimate_time()["seconds"]
    microscope.milling.start()
    running = microscope.milling.state.get_value()
    microscope.milling.pause()
    paused = microscope.milling.state.get_value()
    microscope.milling.resume()
    microscope.milling.finish()
    return estimate, running, paused


def drawbeam(fake):
    return [(p, a, k) for p, a, k in fake.log if p.startswith(("DrawBeam", "Layer"))]


def activated(fake):
    return [a[0] for p, a, _ in fake.log if p == "FIB.Preset.Activate"]


def test_tescan_builds_its_milling_service(connect):
    microscope, _ = connect()
    assert isinstance(microscope.milling, TescanMilling)
    assert microscope.milling.ion is microscope.beams[BeamType.ION]


def test_tescan_draws_rectangles_lines_and_circles():
    assert TescanMilling.supported_pattern_types() == (
        FibsemRectangleSettings,
        FibsemLineSettings,
        FibsemCircleSettings,
    )


@pytest.mark.parametrize(
    "pattern",
    [
        FibsemBitmapSettings(
            width=1e-6, height=1e-6, depth=1e-6, centre_x=0, centre_y=0
        ),
        FibsemPolygonSettings(
            vertices=np.array([[0, 0], [1e-6, 0], [0, 1e-6]]), depth=1e-6
        ),
    ],
    ids=["bitmap", "polygon"],
)
def test_a_pattern_drawbeam_has_no_shape_for_raises(connect, pattern):
    """A bitmap used to be drawn as nothing, which mills nothing; now it raises,
    before anything is added to the layer."""
    microscope, fake = connect()
    microscope.milling.setup(_recipe(hfw=80e-6))
    fake.log.clear()
    with pytest.raises(UnsupportedPattern, match="TescanMicroscope cannot draw"):
        microscope.milling.draw(
            [
                FibsemLineSettings(
                    start_x=0, end_x=1e-6, start_y=0, end_y=0, depth=1e-6
                ),
                pattern,
            ]
        )
    assert drawbeam(fake) == []


with open(Path(__file__).parents[2] / "fixtures" / "tescan_milling_calls.json") as f:
    OLD_CALLS = json.load(f)


def _plain(value):
    """As the old calls were stored: JSON, with an enum as its name."""
    return json.loads(json.dumps(value, default=lambda o: getattr(o, "name", repr(o))))


@pytest.mark.parametrize("imaging_preset", [IMAGING_PRESET, None])
def test_milling_makes_the_same_drawbeam_calls(connect, imaging_preset):
    microscope, fake = connect()
    old = OLD_CALLS[str(imaging_preset)]

    assert _plain(list(mill(microscope, fake, imaging_preset))) == old["result"]
    assert _plain(microscope.milling.state.get_value()) == old["state"]

    # the same layer, patterns, run and unload
    assert _plain(drawbeam(fake)) == old["drawbeam"]
    # the milling preset, then the one milling found (or the imaging default)
    restored = imaging_preset or sdk.DEFAULT_IMAGING_PRESET
    assert activated(fake) == old["activated"] == [MILL_PRESET, restored]


@pytest.mark.parametrize("thickness, inner", [(1e-6, 1e-6), (2e-6, 0.0)])
def test_a_circle_with_a_thickness_draws_an_annulus(connect, thickness, inner):
    """RadiusB is the hole: a thickness of the radius or more mills the disc."""
    microscope, fake = connect()
    microscope.milling.setup(_recipe(hfw=80e-6))
    fake.log.clear()
    circle = FibsemCircleSettings(
        radius=2e-6, depth=1e-6, centre_x=0, centre_y=0, thickness=thickness
    )
    microscope.milling.draw([circle])
    (kwargs,) = [k for p, _, k in fake.log if p == "Layer.addAnnulusFilled"]
    assert kwargs["RadiusA"] == pytest.approx(2e-6)
    assert kwargs["RadiusB"] == pytest.approx(inner)


def test_the_service_puts_the_field_of_view_back(connect):
    microscope, fake = connect()
    fake.FIB.Optics.viewfield = 0.15  # mm
    microscope.milling.setup(_recipe(hfw=80e-6))
    fake.FIB.Optics.viewfield = 0.08  # the user zoomed in while it milled
    microscope.milling.finish()
    assert fake.FIB.Optics.viewfield == pytest.approx(0.15)


def test_the_ion_current_and_voltage_are_left_to_the_preset(connect):
    """Neither is settable on the ion column, so neither is saved or restored: no
    "not supported" write after milling."""
    microscope, fake = connect()
    microscope.milling.setup(_recipe())
    assert set(microscope.milling._saved) == {"preset", "hfw"}
    fake.log.clear()
    microscope.milling.finish()
    paths = [p for p, _, _ in fake.log]
    assert "FIB.Beam.SetCurrent" not in paths
    assert "FIB.Beam.SetVoltage" not in paths


def test_a_preset_that_fails_to_come_back_still_ends_milling(connect, monkeypatch):
    microscope, fake = connect()
    microscope.ion.preset.value = IMAGING_PRESET
    microscope.milling.setup(_recipe())

    def fail(name):
        raise RuntimeError("preset unavailable")

    monkeypatch.setattr(fake.FIB.Preset, "Activate", fail)
    fake.log.clear()
    microscope.milling.finish()  # must not raise

    assert "DrawBeam.UnloadLayer" in [p for p, _, _ in fake.log]
    assert microscope.milling._saved is None


def test_stop_uses_a_second_connection(connect):
    microscope, fake = connect()
    microscope.milling.setup(_recipe())
    microscope.milling.start()
    microscope.stop_milling()  # Automation is patched to return the same fake
    assert fake.DrawBeam.status == DBStatus.ProjectLoadedExpositionIdle


def test_stop_connects_on_the_port_the_microscope_connected_on(connect, monkeypatch):
    microscope, fake = connect()
    microscope.connect_to_microscope(ip_address="localhost", port=8301)
    opened = []

    def automation(*args, **kwargs):
        opened.append((args, kwargs))
        return fake

    monkeypatch.setattr(sdk, "Automation", automation, raising=False)
    microscope.stop_milling()
    assert opened == [(("localhost",), {"port": 8301})]


def test_tescan_mills_with_the_settings_it_says(connect):
    from tests.fixtures.milling_reads import fields_setup_reads

    microscope, _ = connect()
    supported = microscope.milling.supported_settings()
    # the preset sets the current and voltage, so the recipe's are not used
    assert "milling_current" not in supported
    assert "milling_voltage" not in supported
    assert MILL_PRESET in supported["driver.Tescan.preset"].choices
    assert supported["milling_channel"].choices == (BeamType.ION,)
    read = fields_setup_reads(microscope.milling, _recipe(hfw=80e-6))
    assert set(supported) == read
    # an electron beam it can't mill with
    assert microscope.milling.supported_settings(BeamType.ELECTRON) == {}
    directions = microscope.milling.supported_pattern_settings()["scan_direction"]
    assert "Flyback" in directions.choices  # the fallback a pattern draws with


def test_the_settings_it_lists_are_the_ones_it_mills_with(connect):
    microscope, _ = connect()
    settings = microscope.milling.list_options()["settings"]
    # Tescan mills on the ion beam only
    assert list(settings) == ["ION"]
    properties = settings["ION"]["properties"]
    assert set(properties) == set(microscope.milling.supported_settings())
    preset = properties["driver.Tescan.preset"]
    assert MILL_PRESET in preset["enum"]
    assert properties["driver.Tescan.spacing"]["maximum"] == 100.0
    assert "milling_current" not in properties


def test_fields_tescan_ignores_are_warned_of(connect, caplog):
    microscope, _ = connect()
    recipe = _recipe(hfw=80e-6, milling_current=7.6e-9, application_file="Si-ccs")
    with caplog.at_level("WARNING"):
        prepared = microscope.milling.prepare(recipe, [])
    warning = prepared["warning"]
    assert warning == (
        "milling_current: 7.6e-09, application_file: 'Si-ccs' are ignored on this "
        "instrument (TescanMilling)."
    )
    assert warning in caplog.text
    # a recipe left at the defaults has none
    assert microscope.milling.prepare(_recipe(hfw=80e-6), [])["warning"] is None


def _finishing(fake, running_looks=2):
    """GetStatus reports the exposition running for *running_looks* looks, then over."""
    looks = []

    def get_status():
        fake.DrawBeam._call("GetStatus")
        looks.append(1)
        if len(looks) > running_looks:
            fake.DrawBeam.status = DBStatus.ProjectLoadedExpositionIdle
        return (fake.DrawBeam.status, 10.0, 2.0 * len(looks))

    fake.DrawBeam.GetStatus = get_status


def _drawn(microscope):
    microscope.milling.setup(_recipe(hfw=80e-6))
    microscope.milling.draw(
        [
            FibsemRectangleSettings(
                width=10e-6, height=5e-6, depth=1e-6, centre_x=0, centre_y=0
            )
        ]
    )


def test_run_milling_loads_runs_and_unloads_the_layer(connect):
    microscope, fake = connect()
    microscope.milling.poll_interval = 0
    _drawn(microscope)
    _finishing(fake)
    updates = []
    microscope.milling.progress.changed.connect(updates.append)
    fake.log.clear()

    microscope.milling.run()

    paths = [p for p, _, _ in fake.log]
    for step in ("DrawBeam.LoadLayer", "connection.Progress.Show", "DrawBeam.Start"):
        assert step in paths
    assert paths.index("DrawBeam.LoadLayer") < paths.index("DrawBeam.EstimateTime")
    assert paths.index("DrawBeam.EstimateTime") < paths.index("DrawBeam.Start")
    # the bar follows DrawBeam's own times, and goes away before the layer does
    assert ["connection.Progress.SetPercents", [20.0], {}] in fake.log
    assert paths[-2:] == ["connection.Progress.Hide", "DrawBeam.UnloadLayer"]
    # and so does the progress: DrawBeam's total and elapsed, not the estimate
    # a run outside a task starts as a task does
    started, *ticks, ended = updates
    assert started.status is MillingProgressStatus.TASK_STARTED
    progress = ticks[-1]
    assert progress.milling_state is MillingState.IDLE
    assert (progress.estimated_time, progress.remaining_time) == (10.0, 4.0)
    assert [u.remaining_time for u in ticks] == [8.0, 6.0, 4.0]
    # a run outside a task ends its own progress
    assert ended.status.is_terminal


def test_a_failure_while_milling_stops_and_unloads_then_raises(connect):
    """The old loop lost the error (an UnboundLocalError in its `finally`) and left
    the layer loaded and running."""
    microscope, fake = connect()
    microscope.milling.poll_interval = 0
    _drawn(microscope)

    status = fake.DrawBeam.GetStatus
    looks = []

    def broken():
        looks.append(1)
        if len(looks) == 2:  # the run's second look; the stop's own look works
            raise RuntimeError("connection lost")
        return status()

    fake.DrawBeam.GetStatus = broken
    fake.log.clear()
    with pytest.raises(RuntimeError, match="connection lost"):
        microscope.milling.run()

    paths = [p for p, _, _ in fake.log]
    assert "DrawBeam.Stop" in paths
    assert paths[-2:] == ["connection.Progress.Hide", "DrawBeam.UnloadLayer"]


def _no_layer(fake):
    """UnloadLayer raises, as DrawBeam does when no layer is loaded."""

    def unload():
        fake.DrawBeam._call("UnloadLayer")
        raise RuntimeError("no layer loaded")

    fake.DrawBeam.UnloadLayer = unload


def test_clearing_with_no_layer_loaded_is_quiet(connect):
    microscope, fake = connect()
    _no_layer(fake)
    fake.log.clear()
    for _ in range(3):
        microscope.milling.clear()  # must not raise
    assert [p for p, _, _ in fake.log] == ["DrawBeam.UnloadLayer"] * 3


def test_a_second_setup_keeps_the_preset_milling_found(connect):
    microscope, fake = connect()
    microscope.ion.preset.value = IMAGING_PRESET
    microscope.milling.setup(_recipe())
    microscope.milling.setup(_recipe())
    microscope.milling.finish()
    assert activated(fake)[-1] == IMAGING_PRESET


def test_each_milling_puts_back_the_preset_it_found(connect):
    microscope, fake = connect()
    for found in (IMAGING_PRESET, sdk.DEFAULT_IMAGING_PRESET):
        microscope.ion.preset.value = found
        microscope.milling.setup(_recipe())
        microscope.milling.finish()
        assert activated(fake)[-1] == found


def test_finishing_survives_the_preset_and_the_unload_failing(connect, monkeypatch):
    microscope, fake = connect()
    microscope.ion.preset.value = IMAGING_PRESET
    microscope.milling.setup(_recipe())

    def fail(name):
        raise RuntimeError("preset unavailable")

    monkeypatch.setattr(fake.FIB.Preset, "Activate", fail)
    _no_layer(fake)
    microscope.milling.finish()  # must not raise
    assert microscope.milling._saved is None


def test_only_the_ion_beam_mills(connect):
    microscope, _ = connect()
    with pytest.raises(ValueError):
        microscope.milling.setup(
            FibsemMillingSettings(milling_channel=BeamType.ELECTRON)
        )
