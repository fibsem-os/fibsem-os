"""Making cases from a live simulator run: the parts that read the record."""

import json
from pathlib import Path

import pytest

from fibsem.ai.evals.sim import create


def _image(path, beam="ION", t=0.6, time=0.0):
    return {"path": path, "beam": beam, "stage_position": {"t": t}, "time": time}


def test_seconds_reads_numbers_and_iso_dates():
    assert create._seconds(12.5) == 12.5
    assert create._seconds("2026-12-07T10:00:00") == pytest.approx(
        create.datetime.fromisoformat("2026-12-07T10:00:00").timestamp()
    )
    assert create._seconds(None) is None
    assert create._seconds("not a date") is None


def test_item_images_skip_other_items_and_alignment_references():
    record = {
        "images": [
            _image("lamella-01/ref_Setup_position_ib.tif", time=2.0),
            _image("lamella-01/ref_alignment_reference_ib.tif", time=3.0),
            _image("lamella-02/ref_Setup_position_ib.tif", time=1.0),
            _image("lamella-01/first_ib.tif", time=1.0),
        ]
    }
    names = [Path(i["path"]).name for i in create._item_images(record, "lamella-01")]
    assert names == ["first_ib.tif", "ref_Setup_position_ib.tif"]


def test_setup_image_is_the_last_tilted_fib_image_before_milling():
    images = [
        {**_image("a_ib.tif", t=0.6), "seconds": 1.0},
        {**_image("b_eb.tif", beam="ELECTRON"), "seconds": 2.0},
        {**_image("c_ib.tif", t=0.0), "seconds": 3.0},
        {**_image("d_ib.tif", t=0.6), "seconds": 4.0},
        {**_image("e_ib.tif", t=0.6), "seconds": 9.0},
    ]
    assert create._setup_image(images, first_pass=5.0)["path"] == "d_ib.tif"
    assert create._setup_image(images, first_pass=None)["path"] == "e_ib.tif"
    assert create._setup_image(images, first_pass=0.5) is None


def test_milled_item_has_the_most_images_after_the_first_pass():
    record = {
        "items": [{"name": "lamella-01"}, {"name": "lamella-02"}],
        "images": [
            _image("lamella-01/a.tif", time=1.0),
            _image("lamella-01/b.tif", time=1.0),
            _image("lamella-02/a.tif", time=6.0),
            _image("lamella-02/b.tif", time=7.0),
            _image("overview/x.tif", time=8.0),
            _image("overview/y.tif", time=8.0),
            _image("overview/z.tif", time=8.0),
        ],
    }
    assert create._milled_item(record, [{"time": 5.0}]) == "lamella-02"
    with pytest.raises(create.CreateError):
        create._milled_item(record, [{"time": 100.0}])


def test_passes_keep_only_those_that_cut_a_gap():
    sim = {"passes": [{"gap": 1e-6}, {"gap": None}, {"gap": 2e-7}]}
    assert [p["gap"] for p in create._passes(sim)] == [1e-6, 2e-7]


def test_a_folder_that_is_not_a_live_run_is_refused(tmp_path):
    with pytest.raises(create.CreateError, match="not a live run"):
        create.create(tmp_path, tmp_path / "out")


def test_a_run_of_a_case_without_the_simulator_is_refused(tmp_path):
    case = tmp_path / "case"
    case.mkdir()
    (case / "case.yaml").write_text(
        "id: plain-grid-selection\ntask: grid-selection\ntier: example\nformat: 1\n"
    )
    run = tmp_path / "r1"
    run.mkdir()
    (run / "result.json").write_text(json.dumps({"case_path": str(case)}))
    (run / create.live.RECORD).write_text("{}")
    with pytest.raises(create.CreateError, match="not a live simulator case"):
        create.create(run, tmp_path / "out")


def test_origin_names_the_experiment_and_the_sessions_that_joined_it(tmp_path):
    experiment = tmp_path / "exp"
    experiment.mkdir()
    (experiment / "experiment.yaml").write_text("_id: abc\nname: grid-07\n")
    joined = {
        "kind": "agent_session_joined",
        "payload": {"session_id": "s1", "folder": "/f/s1"},
    }
    other = {"kind": "agent_level_set", "payload": {}}
    (experiment / "events.jsonl").write_text(
        "\n".join(json.dumps(e) for e in (joined, other, joined)) + "\n"
    )
    found = create.origin(experiment)
    assert found["experiment"] == {
        "path": str(experiment),
        "id": "abc",
        "name": "grid-07",
    }
    assert found["agent_sessions"] == [{"id": "s1", "folder": "/f/s1"}]
    assert create.origin(tmp_path / "none")["agent_sessions"] == []
