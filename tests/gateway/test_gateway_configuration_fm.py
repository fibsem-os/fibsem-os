"""The Fluorescence microscope tab: the fm entry's values with where each comes
from, saved line by line, and refused where an offset FM would lose a key."""

import shutil
from pathlib import Path

import pytest
import yaml

from fibsem import config as cfg
from fibsem.gateway import configuration_fm as fm
from fibsem.gateway.device_servers import EntryRefused
from fibsem.structures.system import SystemSettings

HYDRA2 = Path(cfg.SHIPPED_CONFIG_PATH) / "tfs-hydra2-meteor-configuration.yaml"

BLOCKS = """\
hardware:
    devices:
      - name: stage
        type: stage
        rotation_reference: 0
      - name: fm
        type: fm
        offset:                 # the FM from the beams
          x: 0.05
          y: 0.0
        range: {x: 0.02, y: 0.03}
        orientations:
          - FIB
        objective_blocked_axes: [t]
        tunnel: meteor@meteor   # the gateway's ssh
calibration:
    shuttle_pre_tilt: 35.0
"""


@pytest.fixture
def hydra2(tmp_path):
    path = tmp_path / "hydra2.yaml"
    shutil.copyfile(HYDRA2, path)
    return path


@pytest.fixture
def blocks(tmp_path):
    path = tmp_path / "blocks.yaml"
    path.write_text(BLOCKS)
    return path


def _fm_entry(path):
    data = yaml.safe_load(path.read_text())
    return next(d for d in data["hardware"]["devices"] if d["name"] == "fm")


def test_each_value_says_where_it_comes_from(hydra2):
    found = fm.read(hydra2)
    assert found["values"]["orientations"] == [{"name": "FM", "r": 107, "t": 20.3}]
    assert found["values"]["rotation_reference"] == -70
    assert found["sources"]["offset"] == {"source": "file"}
    assert found["offset_fm"] and found["remote_fm"] and found["missing"] == []
    tilt = found["sources"]["camera_tilt"]
    assert tilt["source"] == "derived"
    assert tilt["value"] == pytest.approx(55.26, abs=0.01)
    assert "face on" in tilt["rule"]
    assert found["calibration"]["travel"]["measured"] is False


def test_an_fm_in_the_fib_orientation_shares_the_ion_columns_tilt(blocks):
    assert fm.read(blocks)["sources"]["camera_tilt"]["value"] == 52.0


def test_a_flip_stage_fm_looks_up_from_below(tmp_path):
    path = tmp_path / "arctis.yaml"
    path.write_text(BLOCKS.replace("          - FIB", "          - FM"))
    assert fm.read(path)["sources"]["camera_tilt"]["value"] == 180.0


def test_a_missing_required_key_is_named(tmp_path):
    path = tmp_path / "missing.yaml"
    path.write_text(BLOCKS.replace("        objective_blocked_axes: [t]\n", ""))
    found = fm.read(path)
    assert found["missing"] == ["objective_blocked_axes"]
    assert found["sources"]["objective_blocked_axes"] == {"source": "missing"}


def test_no_fm_entry_reads_as_none(tmp_path):
    path = tmp_path / "none.yaml"
    path.write_text("hardware:\n    devices:\n      - name: stage\n")
    assert fm.read(path) is None


def test_a_save_changes_only_its_lines_and_still_loads(hydra2):
    before = hydra2.read_text().splitlines()
    fm.save(
        hydra2,
        {
            "orientations": [{"name": "FM", "r": 104, "t": 20.3}],
            "offset": {"x": 0.048, "y": -0.0001},
            "camera_tilt": 55.0,
            "rotation_reference": -69.5,
        },
    )
    after = hydra2.read_text().splitlines()
    changed = [b for a, b in zip(before, after) if a != b]
    assert len(after) == len(before) + 1  # camera_tilt added
    assert any("rotation_reference" in line for line in after)
    assert all("#" in line for line in changed if "orientations" in line)
    entry = _fm_entry(hydra2)
    assert entry["orientations"] == [{"name": "FM", "r": 104.0, "t": 20.3}]
    assert entry["offset"] == {"x": 0.048, "y": -0.0001}
    assert entry["camera_tilt"] == 55.0
    SystemSettings.from_dict(yaml.safe_load(hydra2.read_text()))
    assert fm.read(hydra2)["sources"]["camera_tilt"] == {"source": "file"}


def test_a_value_on_several_lines_is_replaced_whole(blocks):
    fm.save(blocks, {"offset": {"x": 0.06, "y": 0.001}, "orientations": ["FIB"]})
    entry = _fm_entry(blocks)
    assert entry["offset"] == {"x": 0.06, "y": 0.001}
    assert entry["orientations"] == ["FIB"]
    assert "the FM from the beams" in blocks.read_text()


def test_an_empty_string_takes_a_removable_key_out(blocks):
    fm.save(blocks, {"tunnel": ""})
    assert "tunnel" not in _fm_entry(blocks)


@pytest.mark.parametrize(
    "values, words",
    [
        ({"orientations": [{"name": "FIB", "r": 1, "t": 2}]}, "only FM"),
        ({"orientations": []}, "empty"),
        ({"range": {"x": 0.0, "y": 0.01}}, "half-width"),
        ({"remote": "meteor"}, "<address>:<port>"),
        ({"tunnel": "no at sign"}, "user@host"),
        ({"objective_blocked_axes": ["q"]}, "axes"),
        ({"pose": {"r": 1}}, "no FM setting"),
    ],
)
def test_a_wrong_value_is_refused_and_nothing_written(blocks, values, words):
    before = blocks.read_text()
    with pytest.raises(EntryRefused, match=words):
        fm.save(blocks, values)
    assert blocks.read_text() == before


def test_an_offset_fm_cannot_lose_a_required_key(tmp_path):
    path = tmp_path / "missing.yaml"
    path.write_text(BLOCKS.replace("        range: {x: 0.02, y: 0.03}\n", ""))
    with pytest.raises(EntryRefused, match="states range"):
        fm.save(path, {"camera_tilt": 50.0})
    fm.save(path, {"range": {"x": 0.02, "y": 0.03}})
    assert _fm_entry(path)["range"] == {"x": 0.02, "y": 0.03}
