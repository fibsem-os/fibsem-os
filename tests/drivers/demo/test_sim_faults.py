"""Faults a sample is set to have: each fires once, on the event it was set
for, and is logged."""

import os

import numpy as np
import pytest

import fibsem.config as cfg
from fibsem import utils
from fibsem.devices.core import CommandUnavailable, SafetyHalted
from fibsem.drivers.demo.sim.faults import ARMED_ENV, Faults, SimulatedFault
from fibsem.drivers.demo.sim.scene import SampleScene
from fibsem.structures.settings import (
    BeamType,
    FibsemRectangleSettings,
    FibsemStagePosition,
    ImageSettings,
)

CONFIG = os.path.join(cfg.SHIPPED_CONFIG_PATH, "microscope-configuration.yaml")


def _microscope(*faults):
    microscope, _ = utils.setup_session(manufacturer="Demo", config_path=CONFIG)
    microscope.system.sim["sample"] = {
        "enabled": True,
        "seed": 3,
        "charging": 0.0,
        "beam_optics": False,
        "faults": list(faults),
    }
    microscope._connection.setup_sample_scene()
    return microscope


def _image(microscope, beam_type=BeamType.ELECTRON) -> np.ndarray:
    settings = ImageSettings(
        resolution=(256, 170),
        hfw=60e-6,
        dwell_time=1e-9,
        save=False,
        beam_type=beam_type,
    )
    return microscope.imaging.acquire(image_settings=settings).data.astype(np.float32)


def _mill(microscope):
    microscope.milling.draw(
        [
            FibsemRectangleSettings(
                width=10e-6, height=4e-6, depth=10e-6, centre_x=0.0, centre_y=0.0
            )
        ]
    )
    microscope.milling.run()


def test_a_fault_fires_once_on_its_count_and_is_logged():
    faults = Faults([{"kind": "blank_image", "at": 2, "beam": "ion"}])
    assert faults.due("image", "ion") == []
    assert faults.due("image", "electron") == []
    assert [f.kind for f in faults.due("image", "ion")] == ["blank_image"]
    assert faults.due("image", "ion") == []
    assert [(e["kind"], e["at"], e["beam"]) for e in faults.log] == [
        ("blank_image", 2, "ion")
    ]


def test_a_count_given_as_a_pair_is_drawn_from_the_seed():
    entries = [{"kind": "stage_fails", "at": [3, 9]}]
    ats = {Faults(entries, seed).faults[0].at for seed in range(20)}
    assert ats <= set(range(3, 10)) and len(ats) > 2
    assert Faults(entries, 5).faults[0].at == Faults(entries, 5).faults[0].at


@pytest.mark.parametrize(
    "entry",
    [
        {"kind": "smoke"},
        {"kind": "charging", "on": "mill"},
        {"kind": "beam_off", "x": 1},
    ],
)
def test_a_fault_the_simulator_does_not_have_is_refused(entry):
    with pytest.raises(ValueError):
        SampleScene.from_config({"faults": [entry]})


@pytest.mark.slow
def test_the_beam_turns_off_until_it_is_turned_on_again():
    microscope = _microscope({"kind": "beam_off", "at": 2})
    try:
        first = _image(microscope)
        assert _image(microscope).mean() < 0.2 * first.mean()
        assert not microscope.electron.on.value
        assert _image(microscope).mean() < 0.2 * first.mean()
        microscope.electron.turn_on()
        assert _image(microscope).mean() > 0.8 * first.mean()
        fired = microscope._connection.sample_scene.record()["faults"]
        assert [f["kind"] for f in fired] == ["beam_off"]
    finally:
        microscope.disconnect()


def test_a_blank_and_a_noisy_frame_are_one_frame_each():
    microscope = _microscope(
        {"kind": "blank_image", "at": 2}, {"kind": "noisy_image", "at": 3}
    )
    try:
        first = _image(microscope)
        assert _image(microscope).mean() < 0.2 * first.mean()
        noisy = _image(microscope)
        after = _image(microscope)
        assert (
            np.abs(np.diff(noisy, axis=1)).mean()
            > 2 * np.abs(np.diff(after, axis=1)).mean()
        )
        assert after.mean() == pytest.approx(first.mean(), rel=0.1)
    finally:
        microscope.disconnect()


def test_the_current_drops_and_stays_dropped():
    microscope = _microscope({"kind": "current_drop", "beam": "ion", "amount": 0.25})
    try:
        before = microscope.ion.current.value
        _image(microscope, BeamType.ION)
        assert microscope.ion.current.value == pytest.approx(0.25 * before)
    finally:
        microscope.disconnect()


def test_a_pass_drifts_more_and_one_with_no_beam_mills_nothing():
    microscope = _microscope(
        {"kind": "mill_drift", "at": 1, "amount": 1e-6},
        {"kind": "beam_off", "on": "mill", "at": 2},
    )
    try:
        scene = microscope._connection.sample_scene
        _mill(microscope)
        assert scene.mill_passes[0]["drift"][1] == pytest.approx(1e-6, abs=0.2e-6)
        _mill(microscope)
        assert len(scene.mill_passes) == 1 and len(scene.milled) == 1
    finally:
        microscope.disconnect()


def test_a_stage_move_fails_where_it_was_and_another_lands_off():
    microscope = _microscope(
        {"kind": "stage_fails", "at": 1}, {"kind": "stage_off", "at": 2, "amount": 4e-6}
    )
    try:
        start = microscope.stage.position.get_value()
        with pytest.raises(SimulatedFault):
            microscope.stage.move_relative(FibsemStagePosition(x=10e-6))
        assert microscope.stage.position.get_value().x == pytest.approx(start.x)
        microscope.stage.move_relative(FibsemStagePosition(x=10e-6))
        assert microscope.stage.position.get_value().x == pytest.approx(start.x + 10e-6)
        actual = microscope._connection.scene_stage_position()
        assert actual.x == pytest.approx(start.x + 14e-6)
    finally:
        microscope.disconnect()


def test_a_valve_that_does_not_open_lays_nothing_down():
    microscope, _ = utils.setup_session(
        manufacturer="Demo",
        config_path=os.path.join(
            cfg.SHIPPED_CONFIG_PATH, "sim-arctis-configuration.yaml"
        ),
    )
    try:
        scene = microscope._connection.sample_scene
        scene.faults = [{"kind": "gis_closed"}]
        gis = microscope.devices["gis"]
        microscope.coating.deposit(2)
        assert scene.gis_thickness == 0
        assert [f["kind"] for f in scene.faults_fired()] == ["gis_closed"]
        microscope.coating.deposit(2)
        assert scene.gis_thickness > 0
        assert not gis.opened.get_value()
    finally:
        microscope.disconnect()


def test_a_pass_fails_with_the_instruments_words_and_mills_nothing():
    microscope = _microscope({"kind": "mill_fails", "at": 2})
    try:
        scene = microscope._connection.sample_scene
        _mill(microscope)
        with pytest.raises(SimulatedFault, match="Module is Unavailable"):
            _mill(microscope)
        assert len(scene.mill_passes) == 1
        fired = scene.faults_fired()
        assert fired[0]["message"] == "Module is Unavailable (hardware is degraded)"
    finally:
        microscope.disconnect()


def test_a_lost_link_fails_every_image_move_and_pass_after_it():
    microscope = _microscope({"kind": "link_lost", "at": 2})
    try:
        _image(microscope)
        for _ in range(2):
            with pytest.raises(SimulatedFault, match="No connection"):
                _image(microscope)
        with pytest.raises(SimulatedFault, match="No connection"):
            microscope.stage.move_relative(FibsemStagePosition(x=10e-6))
        with pytest.raises(SimulatedFault, match="No connection"):
            _mill(microscope)
        # logged once, when it began
        assert len(microscope._connection.sample_scene.faults_fired()) == 1
    finally:
        microscope.disconnect()


def test_a_settling_stage_refuses_the_move_and_the_next_one_goes():
    microscope = _microscope({"kind": "stage_settling", "at": 1})
    try:
        start = microscope.stage.position.get_value()
        with pytest.raises(CommandUnavailable):
            microscope.stage.move_relative(FibsemStagePosition(x=10e-6))
        assert microscope.stage.position.get_value().x == pytest.approx(start.x)
        microscope.stage.move_relative(FibsemStagePosition(x=10e-6))
        assert microscope.stage.position.get_value().x == pytest.approx(start.x + 10e-6)
    finally:
        microscope.disconnect()


def test_a_safety_halt_refuses_its_pass_and_what_comes_after():
    microscope = _microscope({"kind": "safety_halt", "at": 1})
    try:
        with pytest.raises(SafetyHalted, match="Chamber pressure"):
            _mill(microscope)
        assert (
            microscope.resources.safety_halt.reason == "Chamber pressure out of range"
        )
        with pytest.raises(SafetyHalted):
            microscope.stage.move_relative(FibsemStagePosition(x=10e-6))
    finally:
        microscope.disconnect()


def test_nothing_counts_until_the_armed_file_is_made(tmp_path, monkeypatch):
    armed = tmp_path / "armed"
    monkeypatch.setenv(ARMED_ENV, str(armed))
    faults = Faults([{"kind": "stage_fails", "at": 1}])
    assert faults.due("move") == []
    armed.touch()
    assert [f.kind for f in faults.due("move")] == ["stage_fails"]
