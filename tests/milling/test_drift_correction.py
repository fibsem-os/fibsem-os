"""Drift correction during a mill: pause, image the alignment area, correct the
shift with beam shift, resume; refuse what looks wrong."""

import threading
import time
from types import SimpleNamespace

import pytest

from fibsem import utils
from fibsem.codec import decode, encode
from fibsem.milling import FibsemMillingStage
from fibsem.milling.monitors import get_monitors
from fibsem.milling.monitors.base import ON_TRIGGER_END
from fibsem.milling.monitors.drift import (
    DriftCheck,
    DriftCorrectionConfig,
    DriftCorrectionMonitor,
    judge,
)
from fibsem.structures.settings import BeamType


@pytest.fixture
def no_pyplot(monkeypatch):
    monkeypatch.setattr(DriftCorrectionMonitor, "_plot", lambda self: None)


@pytest.fixture
def demo(monkeypatch):
    """A Demo microscope whose pattern mills in real time, for a few seconds."""
    import fibsem.drivers.demo.services as demo_services

    monkeypatch.setattr(demo_services, "_PATTERN_TIME", 6)
    monkeypatch.setattr(demo_services, "sim_sleep", time.sleep)
    microscope, _ = utils.setup_session(manufacturer="Demo", setup_logging=False)
    microscope.milling.poll_interval = 0.1
    return microscope


@pytest.fixture
def scene(demo):
    """The demo with its sample scene: something for the alignment area to see,
    where the noise images match nothing."""
    demo.system.sim["sample"] = {"enabled": True}
    demo._connection.setup_sample_scene()
    return demo


def _stage(**config) -> FibsemMillingStage:
    config = {"interval": 1.5, "max_pause": 30, **config}
    monitor = DriftCorrectionConfig(**config).made_for(DriftCorrectionMonitor)
    return FibsemMillingStage(name="dc", monitors=[monitor])


@pytest.fixture
def drifting(scene):
    """The ion beam drifts 20 nm a second while the test runs, as a sample would."""
    stop = threading.Event()
    beam = scene.beams[BeamType.ION]

    def drift():
        while not stop.wait(1.0):
            beam.shift_by(20e-9, 10e-9)

    thread = threading.Thread(target=drift, daemon=True)
    thread.start()
    yield scene
    stop.set()
    thread.join()


# ── the rule ─────────────────────────────────────────────────────────────────


def test_a_good_small_shift_is_corrected():
    assert judge(50e-9, 0.0, True, (0.0, 0.0), DriftCorrectionConfig()) is None


def test_a_weak_match_is_refused():
    assert "weak match" in judge(10e-9, 0.0, False, (0.0, 0.0), DriftCorrectionConfig())


def test_a_shift_over_one_step_is_refused():
    assert "over the 200 nm" in judge(
        300e-9, 0.0, True, (0.0, 0.0), DriftCorrectionConfig()
    )


def test_a_shift_past_the_total_is_refused():
    reason = judge(150e-9, 0.0, True, (900e-9, 0.0), DriftCorrectionConfig())
    assert "over 1000 nm from where" in reason


def test_a_correction_back_towards_the_start_is_not_refused():
    assert judge(-150e-9, 0.0, True, (900e-9, 0.0), DriftCorrectionConfig()) is None


def test_it_is_built_in_and_its_config_round_trips():
    assert get_monitors()["Drift Correction"] is DriftCorrectionMonitor
    config = DriftCorrectionConfig(interval=20, max_step=100e-9)
    assert decode(DriftCorrectionConfig, encode(config)) == config


# ── on the demo ──────────────────────────────────────────────────────────────


def test_setup_keeps_the_aligned_view_at_the_milling_current(demo):
    from fibsem.milling import setup_milling

    stage = FibsemMillingStage(name="ref")
    setup_milling(demo, stage)
    try:
        assert stage.reference_image_milling is not None
        assert stage.reference_image_milling.metadata.beam_type is BeamType.ION
    finally:
        demo.milling.finish()


@pytest.mark.slow
def test_it_holds_a_drifting_beam_in_place(drifting, tmp_path, no_pyplot):
    # A check here comes about 10 s after the last, and the demo measures in
    # 98 nm pixels give or take one, so the step limit is set well above the
    # drift: the guards have their own tests.
    stage = _stage(max_step=500e-9, max_total=5e-6, max_interval=1.5)
    beam = drifting.beams[BeamType.ION]

    answer = drifting.milling.run_stage(stage, path=str(tmp_path))

    (step,) = answer["stages"][0]["steps"]
    (record,) = step["monitors"]
    facts = record["facts"]
    assert facts["Checks"] >= 2
    assert facts["Corrected"] >= 1
    assert facts["Refused"] == 0
    assert all(p["by"] == "monitor:Drift Correction" for p in step["pauses"])
    # Corrected back: the beam ends near where the alignment left it, not a few
    # hundred nm off as the drift alone would leave it.
    shift = beam.shift.value
    assert abs(shift.x) < 300e-9 and abs(shift.y) < 300e-9


def test_a_refused_check_ends_the_step_when_asked(
    scene, tmp_path, no_pyplot, monkeypatch
):
    """A check that is refused ends the step, with nothing corrected."""
    demo = scene
    stage = _stage(max_step=100e-9, on_trigger=ON_TRIGGER_END)
    _shift_the_image_at_start(demo, monkeypatch, 400e-9)

    answer = demo.milling.run_stage(stage, path=str(tmp_path))

    (step,) = answer["stages"][0]["steps"]
    assert step["end"]["by"] == "monitor:Drift Correction"
    (record,) = step["monitors"]
    assert record["facts"]["Refused"] == 1
    assert record["facts"]["Corrected"] == 0


def test_checks_space_out_while_nothing_moves():
    monitor = DriftCorrectionMonitor(
        DriftCorrectionConfig(interval=10, max_interval=35)
    )
    still = DriftCheck(0.0, 0.0, 0.0, 1.0, False, still=True)
    moved = DriftCheck(0.0, 1e-7, 0.0, 1.0, True)
    spacing = []
    for check in (still, still, still, moved):
        monitor._space(check)
        spacing.append(monitor.next_interval())
    assert spacing == [20, 35, 35, 10]


def test_the_check_image_is_no_longer_than_the_dwell_time(demo):
    from fibsem.milling import setup_milling

    stage = FibsemMillingStage(name="ref")
    setup_milling(demo, stage)
    try:
        monitor = DriftCorrectionMonitor(DriftCorrectionConfig(dwell_time=0.1e-6))
        monitor.reference = stage.reference_image_milling
        monitor.step = SimpleNamespace(microscope=demo)
        image = monitor._acquire_check()
        assert image.metadata.image_settings.dwell_time == pytest.approx(0.1e-6)
        assert image.metadata.image_settings.reduced_area == (
            stage.reference_image_milling.metadata.image_settings.reduced_area
        )
    finally:
        demo.milling.finish()


def _shift_the_image_at_start(demo, monkeypatch, shift: float) -> None:
    """Move the image by *shift* once the monitor has its reference, as a
    sudden drift would."""
    start = DriftCorrectionMonitor.on_start

    def on_start(self):
        start(self)
        demo.beams[BeamType.ION].shift_by(shift, 0.0)

    monkeypatch.setattr(DriftCorrectionMonitor, "on_start", on_start)
