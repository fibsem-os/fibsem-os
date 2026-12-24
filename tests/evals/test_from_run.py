"""Drafting static cases from a copied real run: the record, each task's inputs
and keys, and the from-run command."""

import json
from pathlib import Path

import numpy as np
import pytest
import tifffile
import yaml

from fibsem import utils
from fibsem.ai.evals.__main__ import main
from fibsem.ai.evals.core.cases import check_case, load_case
from fibsem.ai.evals.real import inputs, make, record, sites
from fibsem.ai.evals.real.record import SETUP, FromRunError, RunRecord
from fibsem.structures.settings import BeamType, ImageSettings

SESSION = "0123abcd-0000-4000-8000-000000000001"
DECIDED_AT = "2026-12-01T10:30:00-08:00"
POI = {"x": 2e-6, "y": -1e-6}  # m from the image centre, y up


@pytest.fixture(scope="module")
def microscope():
    scope, _ = utils.setup_session()
    return scope


def _image(microscope, path: Path, beam=BeamType.ION, resolution=(384, 256)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    settings = ImageSettings(
        resolution=list(resolution), hfw=40e-6, beam_type=beam, save=False
    )
    microscope.imaging.acquire(beam, settings).save(str(path))
    return path


def _trench(width_um, point_x):
    return {
        "name": "Trench",
        "width": width_um * 1e-6,
        "spacing": 3e-6,
        "upper_trench_height": 5e-6,
        "lower_trench_height": 4e-6,
        "point": {"x": point_x, "y": 0.0},
    }


def _rough(width_um, point_x):
    return {
        "task_type": "MILL_ROUGH",
        "task_name": "Rough Milling",
        "milling": {
            "mill_rough": {
                "stages": [{"name": "Rough", "pattern": _trench(width_um, point_x)}]
            }
        },
    }


FIDUCIAL = {
    "task_type": "MILL_FIDUCIAL",
    "task_name": "Mill Fiducial",
    "milling": {
        "fiducial": {
            "stages": [
                {
                    "name": "Fiducial",
                    "pattern": {
                        "name": "Fiducial",
                        "height": 10e-6,
                        "point": {"x": 25e-6, "y": 0.0},
                    },
                }
            ]
        }
    },
}


def _tasks(width_um, point_x):
    return {"Rough Milling": _rough(width_um, point_x), "Mill Fiducial": FIDUCIAL}


def _lamella(name, number, stage=None):
    found = {
        "petname": name,
        "id": f"id-{name}",
        "number": number,
        "milling_angle": 15.0,
        "task_config": _tasks(12.0, 7e-6),
    }
    if stage:
        found["poses"] = {"MILLING": {"stage_position": stage}}
    return found


def _event(kind, t, payload, actor="agent:test", item=None):
    return {
        "kind": kind,
        "t": t,
        "actor": actor,
        "payload": payload,
        **({"item": item} if item else {}),
    }


def _write_run(root: Path, microscope, *, actor="agent:worker", review=None) -> Path:
    """A copied run: lamella 01 placed at Setup on its position image, 02 made
    after the decision on the same spot, one agent session copied elsewhere."""
    run = root / "AutoLamella-2026-12-01-10-00"
    image = _image(
        microscope,
        run / "01-test" / SETUP / "2026-12-01-10-29" / f"ref_{SETUP}_position_ib.tif",
    )
    at = microscope.stage.position.get_value().to_dict()
    data = {
        "_id": "exp-1",
        "name": run.name,
        "metadata": {"sample": "RPE"},
        "session": {"system": {"name": "Hydra"}},
        "positions": [
            _lamella("01-test", 1),
            _lamella("02-late", 2, stage=at),
            _lamella("03-early", 3, stage=at),
        ],
    }
    (run / "experiment.yaml").write_text(yaml.safe_dump(data))
    (run / "protocol.yaml").write_text(
        yaml.safe_dump({"task_config": _tasks(10.0, 0.0)})
    )
    item = {"name": "01-test", "id": "id-01-test"}
    events = [
        _event(
            "agent_session_joined",
            "2026-12-01T10:00:00-08:00",
            {
                "session_id": SESSION,
                "folder": f"C:\\sessions\\2026-12-01-100000-{SESSION}",
            },
        ),
        _event(
            "note",
            "2026-12-01T10:05:00-08:00",
            {},
            item={"name": "03-early", "id": "id-03-early"},
        ),
        _event(
            "edit",
            "2026-12-01T10:10:00-08:00",
            {
                "item": item,
                "task": "Rough Milling",
                "target": "task_config",
                "before": _rough(12.0, 7e-6),
                "after": _rough(11.0, 7e-6),
            },
        ),
        _event(
            "proposal_decided",
            DECIDED_AT,
            {
                "item": item,
                "task": SETUP,
                "kind": "point_of_interest",
                "actor": actor,
                "outcome": "Confirmed",
                "decided": {"poi": POI},
                "image": str(image.relative_to(run / "01-test")).replace("/", "\\"),
            },
        ),
        _event(
            "note",
            "2026-12-01T10:40:00-08:00",
            {},
            item={"name": "02-late", "id": "id-02-late"},
        ),
        _event(
            "edit",
            "2026-12-01T10:50:00-08:00",
            {
                "item": item,
                "task": "Rough Milling",
                "target": "task_config",
                "before": _rough(11.0, 7e-6),
                "after": _rough(15.0, 9e-6),
            },
        ),
    ]
    (run / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events))
    agent = root / "copied-sessions" / f"2026-12-01-100000-{SESSION}" / "agent"
    agent.mkdir(parents=True)
    lines = [
        {
            "op": "add",
            "id": "r1",
            "score": "site-setup",
            "item_name": "01-test",
            "title": "Setup 01",
        }
    ]
    if review:
        lines.append({"op": "answer", "id": "r1", "answer": review})
    (agent / "review-x.jsonl").write_text("\n".join(json.dumps(x) for x in lines))
    return run


def _record(run: Path) -> RunRecord:
    return RunRecord(run, [run.parent / "copied-sessions"])


def test_a_session_is_found_by_its_id_where_it_was_copied(tmp_path, microscope):
    run = _record(_write_run(tmp_path, microscope, review={"choice": "Accept"}))
    assert run.sessions[0]["copy"].endswith(SESSION)
    assert run.review_for("site-placement-static", "01-test")["answer"] == {
        "choice": "Accept"
    }


def test_the_source_names_the_instrument_and_sample(tmp_path, microscope):
    found = _record(_write_run(tmp_path, microscope)).source()["experiment"]
    assert (found["instrument"], found["sample"]) == ("Hydra", "RPE")


def test_a_config_is_read_as_it_was_at_the_decision(tmp_path, microscope):
    run = _record(_write_run(tmp_path, microscope))
    t = record.seconds(DECIDED_AT)
    width = run.config_at("01-test", "Rough Milling", t)["milling"]["mill_rough"][
        "stages"
    ][0]["pattern"]["width"]
    assert width == pytest.approx(11e-6)
    first = run.config_at(
        "01-test", "Rough Milling", record.seconds("2026-12-01T09:00:00-08:00")
    )
    assert first["milling"]["mill_rough"]["stages"][0]["pattern"][
        "width"
    ] == pytest.approx(12e-6)


def _case(folder: Path) -> dict:
    return yaml.safe_load((folder / "case.yaml").read_text())


def test_a_placement_without_an_answer_prefills_the_agents_poi(tmp_path, microscope):
    run = _record(_write_run(tmp_path, microscope))
    made = make.make_placement(run, "01-test", tmp_path / "cases")
    case = _case(made.folder)
    pixel = case["inputs"]["fib_pixel_size_um"] * 1e-6
    assert case["key"]["status"].startswith("todo: the agent's placement")
    assert case["key"]["target_px"]["x"] == pytest.approx(
        192 + POI["x"] / pixel, abs=0.2
    )
    assert case["key"]["target_px"]["y"] == pytest.approx(
        128 - POI["y"] / pixel, abs=0.2
    )
    assert check_case(load_case(made.folder)).ok


def test_a_placements_task_config_has_the_sizes_then_and_the_protocols_points(
    tmp_path, microscope
):
    run = _record(_write_run(tmp_path, microscope))
    made = make.make_placement(run, "01-test", tmp_path / "cases")
    config = yaml.safe_load(
        (made.folder / "experiment" / "task-config.yaml").read_text()
    )
    trench = config["Rough Milling"]["milling"]["mill_rough"]["stages"][0]["pattern"]
    assert trench["width"] == pytest.approx(11e-6)
    assert trench["point"] == {"x": 0.0, "y": 0.0}


def test_a_neighbour_made_after_the_decision_is_left_out(tmp_path, microscope):
    run = _record(_write_run(tmp_path, microscope))
    names = [
        n["name"]
        for n in _case(make.make_placement(run, "01-test", tmp_path / "c").folder)[
            "inputs"
        ].get("neighbours_px", [])
    ]
    assert names == ["03-early"]


@pytest.mark.parametrize(
    "review, actor, keyed, target",
    [
        ({"choice": "Accept"}, "agent:worker", True, True),
        ({"choice": "Accept", "note": "but it cracked"}, "agent:worker", False, False),
        (None, "operator", True, True),
    ],
)
def test_placement_keys(tmp_path, microscope, review, actor, keyed, target):
    run = _record(_write_run(tmp_path, microscope, actor=actor, review=review))
    key = _case(make.make_placement(run, "01-test", tmp_path / "cases").folder)["key"]
    assert (key["status"] == "keyed") is keyed
    assert ("target_px" in key) is target


def test_a_drop_the_review_accepted_keys_a_reject(tmp_path, microscope):
    run = _record(_write_run(tmp_path, microscope, review={"choice": "Accept"}))
    next(iter(run.reviews.values()))["title"] = "01 dropped at Setup"
    key = _case(make.make_placement(run, "01-test", tmp_path / "cases").folder)["key"]
    assert key["reject"] is True and "target_px" not in key


def test_a_missing_decided_image_leaves_the_placement_to_mark(tmp_path, microscope):
    run_dir = _write_run(tmp_path, microscope, review={"choice": "Accept"})
    events = run_dir / "events.jsonl"
    events.write_text(events.read_text().replace("position_ib.tif", "gone_ib.tif"))
    made = make.make_placement(_record(run_dir), "01-test", tmp_path / "cases")
    key = _case(made.folder)["key"]
    assert key["status"].startswith("todo: mark") and "target_px" not in key
    assert any("decided image" in n for n in made.notes)


@pytest.mark.parametrize("choice, rejects", [("Reject", True), ("Accept", False)])
def test_reject_site_keys_only_a_reject(tmp_path, microscope, choice, rejects):
    run = _record(
        _write_run(tmp_path, microscope, review={"choice": choice, "note": "no"})
    )
    made = make.make_placement(run, "01-test", tmp_path / "cases", reject_site=True)
    assert (_case(made.folder)["key"].get("reject") is True) is rejects
    assert any("ignored" in n for n in made.notes) is not rejects


def test_polishing_passes_are_the_checks_after_each_pass_in_order(tmp_path, microscope):
    run_dir = _write_run(tmp_path, microscope)
    checks = run_dir / "01-test" / "checks"
    for n in (2, 1):
        _image(microscope, checks / f"p{n}-after-fib20_ib.tif")
        _image(microscope, checks / f"p{n}-after-sem50_eb.tif", beam=BeamType.ELECTRON)
    _image(microscope, checks / "p1-before-fib20_ib.tif")
    data = checks / "thickness" / "p2-after-fib20_ib" / "data.json"
    data.parent.mkdir(parents=True)
    data.write_text(
        json.dumps({"thickness_nm": {"median": 180.4, "min": 150.0, "max": 210.0}})
    )
    run = _record(run_dir)
    assert [
        (p["n"], p["fib"].name) for p in inputs.polishing_passes(run, "01-test")
    ] == [(1, "p1-after-fib20_ib.tif"), (2, "p2-after-fib20_ib.tif")]
    made = make.make_polishing(run, "01-test", tmp_path / "cases")
    case = _case(made.folder)
    assert (
        case["key"]["stop_after"] == "P02"
        and case["key"]["target_nm"] == make.DEFAULT_TARGET_NM
    )
    assert case["passes"][1]["measured"]["median_nm"] == 180
    assert made.notes and check_case(load_case(made.folder)).ok


@pytest.mark.parametrize(
    "beam, slanted", [(BeamType.ION, True), (BeamType.ELECTRON, False)]
)
def test_a_fib_overview_gets_its_foreshortening_from_its_geometry(
    tmp_path, microscope, beam, slanted
):
    run_dir = _write_run(tmp_path, microscope)
    name = "overview-1_ib.tif" if beam is BeamType.ION else "overview-1_eb.tif"
    _image(microscope, run_dir / "grids" / "Grid-01" / name, beam=beam)
    made = make.make_grid(_record(run_dir), "Grid-01", tmp_path / "cases")
    case = _case(made.folder)
    assert ("foreshortening" in case) is slanted
    if slanted:
        assert 0 < case["foreshortening"] < 1
    assert case["key"] == {"good": []}


def test_a_grid_case_takes_the_tiles_but_not_the_marks_drawn_on_them(
    tmp_path, microscope
):
    """Marks drawn on the overview's tiles (an agent's picks) stay out of the case."""
    run_dir = _write_run(tmp_path, microscope)
    overview = _image(
        microscope,
        run_dir / "grids" / "Grid-01" / "overview-1_eb.tif",
        BeamType.ELECTRON,
    )
    tiles = overview.with_suffix("")
    for name in ("tile_0_0_eb.tif", "drawn/tile_0_0_eb-1.png", "markers/m.png"):
        (tiles / name).parent.mkdir(parents=True, exist_ok=True)
        (tiles / name).write_bytes(b"x")
    made = make.make_grid(_record(run_dir), "Grid-01", tmp_path / "cases")
    copied = made.folder / "experiment" / "overview"
    assert sorted(p.name for p in copied.iterdir()) == ["tile_0_0_eb.tif"]


def test_a_case_is_never_written_over(tmp_path, microscope):
    run = _record(_write_run(tmp_path, microscope))
    make.make_placement(run, "01-test", tmp_path / "cases")
    with pytest.raises(FromRunError, match="exists"):
        make.make_placement(run, "01-test", tmp_path / "cases")


def test_registration_finds_a_known_shift(tmp_path):
    rng = np.random.default_rng(0)
    scene = rng.normal(size=(300, 400))
    from scipy.ndimage import gaussian_filter

    scene = gaussian_filter(scene, 3)
    tifffile.imwrite(tmp_path / "before.tif", scene[50:250, 50:350].astype(np.float32))
    tifffile.imwrite(tmp_path / "after.tif", scene[56:256, 46:346].astype(np.float32))
    (dx, dy), match = sites.register(tmp_path / "before.tif", tmp_path / "after.tif")
    assert (dx, dy) == (pytest.approx(-4, abs=0.2), pytest.approx(6, abs=0.2))
    assert match > 0.9


def test_from_run_refuses_to_write_inside_the_run(tmp_path, microscope, capsys):
    run = _write_run(tmp_path, microscope)
    code = main(
        [
            "from-run",
            str(run),
            "site-placement-static",
            "01-test",
            "--out",
            str(run / "cases"),
        ]
    )
    assert code == 1 and "inside the run" in capsys.readouterr().err


def test_from_run_lists_and_makes_a_case(tmp_path, microscope, capsys):
    run = _write_run(tmp_path, microscope)
    sessions = ["--sessions", str(tmp_path / "copied-sessions")]
    assert main(["from-run", str(run), *sessions]) == 0
    assert "01-test" in capsys.readouterr().out
    out = tmp_path / "cases"
    assert (
        main(
            [
                "from-run",
                str(run),
                "site-placement-static",
                "01-test",
                "--out",
                str(out),
                *sessions,
            ]
        )
        == 0
    )
    assert (
        out / "site-placement-static" / "2026-12-01-01-test" / "case.yaml"
    ).is_file()
