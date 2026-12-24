"""When a beam's focus sweep found a focus: its scores rise above their own noise.

A flat sweep is no focus: the working distance goes back where it started and the
result says ``found`` False. A flat finer pass keeps the coarser pass's answer.
"""

import numpy as np
import pytest

from fibsem.autofunctions.autofocus import (
    AutoFocusSettings,
    FocusSweepPass,
    run_auto_focus,
    stands_out,
)
from fibsem.structures.settings import BeamType
from tests.fixtures.microscopes import demo_microscope

microscope = demo_microscope(scope="function")

X = np.linspace(-1, 1, 11)
NOISE = np.random.default_rng(7).normal(0, 0.05, 11)


@pytest.mark.parametrize(
    "scores, peak",
    [
        (10 + NOISE, False),  # noise alone, a few percent of spread
        (10 + 0.4 * np.exp(-((X / 0.3) ** 2)) + NOISE, True),  # a peak in noise
        (10 + 0.3 * X + NOISE, True),  # rising to one end: focus past the range
        (np.full(11, 10.0), False),  # nothing changes at all
        ([9.0, 10.0, 9.5], True),  # too short to read a noise from
        ([10.0, 10.0, 10.0], False),
    ],
    ids=["noise", "peak", "slope", "constant", "short", "short-flat"],
)
def test_a_sweep_stands_out_only_above_its_noise(scores, peak):
    assert stands_out(list(scores)) is peak


def test_a_flat_finer_pass_keeps_the_coarser_answer(microscope):
    """On the noise-free sim the 0.2 um pass sees no change at all; the 5 um pass's
    best stays, and the focus counts as found."""
    microscope.system.sim["sample"] = {
        "enabled": True,
        "seed": 3,
        "noise_sigma": 0.0,
        "noise_fraction": 0.0,
        "charging": 0.0,
    }
    microscope._connection.setup_sample_scene()
    focus = microscope._connection.scene_focus(BeamType.ELECTRON, here=True)
    microscope.electron.working_distance.value = focus + 10e-6
    settings = AutoFocusSettings(
        passes=[FocusSweepPass(50e-6, 5e-6), FocusSweepPass(2e-6, 0.2e-6)]
    )

    result = run_auto_focus(
        microscope, BeamType.ELECTRON, hfw=100e-6, settings=settings
    )

    coarse = [it for it in result.iterations if it.pass_index == 0]
    best = max(coarse, key=lambda it: it.focus_score).working_distance
    assert result.found is True
    assert {it.pass_index for it in result.iterations} == {0, 1}
    assert result.working_distance == pytest.approx(best)
    assert microscope.electron.working_distance.value == pytest.approx(best)
