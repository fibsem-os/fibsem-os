"""The Scene tab: a simulator's sample and stage, saved line by line, with
the sections it needs added."""

import pytest
import yaml

from fibsem.gateway import configuration_scene as scene
from fibsem.gateway.device_servers import EntryRefused

HEAD = """\
info:
    manufacturer: Demo
hardware:
    devices:
      - name: stage
"""
CONFIG = (
    HEAD
    + """\
sim:
    use_cycle: true
    sample:                     # the synthetic grid
        enabled: true
        cell_type: rpe          # what grows on the film
        beam_offset: {ion: [1.3e-6, 0.0]}
        cell_size:
          - 1.8e-6
          - 2.8e-6
    is_compustage: true
defaults:
    apply_on_connect: false
"""
)


@pytest.fixture
def sim(tmp_path):
    path = tmp_path / "sim.yaml"
    path.write_text(CONFIG)
    return path


def test_the_saved_scene_is_read(sim):
    values = scene.read(sim)
    assert values["sample.enabled"] is True
    assert values["sample.cell_type"] == "rpe"
    assert values["sample.film"] is None
    assert values["stage_error.enabled"] is None


def test_a_save_changes_its_lines_and_adds_what_is_missing(sim):
    scene.save(
        sim,
        {
            "sample.cell_type": "yeast",
            "sample.grid_pitch": 9e-05,
            "sample.seed": 7,
            "stage_error.enabled": True,
            "sample.film": None,
        },
    )
    text = sim.read_text()
    lines = text.splitlines()
    assert "        cell_type: yeast        # what grows on the film" in lines
    assert "    sample:                     # the synthetic grid" in lines
    settings = yaml.safe_load(text)
    sample = settings["sim"]["sample"]
    assert sample["grid_pitch"] == 9e-05 and sample["seed"] == 7
    assert sample["cell_size"] == [1.8e-6, 2.8e-6]
    assert settings["sim"]["stage_error"] == {"enabled": True}
    assert settings["sim"]["is_compustage"] is True
    assert "film" not in sample
    assert settings["defaults"] == {"apply_on_connect": False}


def test_a_file_without_a_sim_section_gets_one(tmp_path):
    path = tmp_path / "bare.yaml"
    path.write_text(HEAD)
    scene.save(path, {"sample.enabled": False})
    assert yaml.safe_load(path.read_text())["sim"] == {"sample": {"enabled": False}}


@pytest.mark.parametrize(
    "values, words",
    [
        ({"sample.cell_type": "plankton"}, "one of rpe"),
        ({"sample.seed": 1.5}, "a whole number"),
        ({"sample.grid_pitch": "fine"}, "a number"),
        ({"sample.fiducial": "yes"}, "on or off"),
        ({"sample.faults": []}, "no parameter"),
    ],
)
def test_a_bad_value_is_refused_and_writes_nothing(sim, values, words):
    with pytest.raises(EntryRefused, match=words):
        scene.save(sim, values)
    assert sim.read_text() == CONFIG


def test_the_window_is_given_the_choices_the_save_takes():
    picks = scene.choices()
    assert picks["sample.film"] == ["holey", "continuous"]
    assert "sample.seed" not in picks
