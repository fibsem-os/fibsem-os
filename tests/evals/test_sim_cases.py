"""Grid cases made from the simulator: the scene's options, the labelling
rules, the key against the rendered overview, and sim scores kept apart."""

import json
import shutil

import numpy as np
import pytest
import tifffile
import yaml

from fibsem.ai.evals.__main__ import main
from fibsem.ai.evals.core import report
from fibsem.ai.evals.core.cases import check_case, load_case
from fibsem.ai.evals.core.scoring import score_case
from fibsem.ai.evals.sim import grid as sim_cases
from fibsem.ai.evals.tasks.milling_fm_check import make as sim_coincidence
from fibsem.ai.evals.tasks.milling_polishing import make as sim_polishing
from fibsem.ai.evals.tasks.milling_rough import make as sim_rough
from fibsem.ai.evals.tasks.site_coincidence import make as sim_site_coincidence
from fibsem.ai.evals.tasks.site_correlation import make as sim_correlation
from fibsem.ai.evals.tasks.site_fm_target import make as sim_fm_target
from fibsem.ai.evals.tasks.site_placement import make as sim_placement

SMALL = {"resolution": (768, 512), "hfw": 520e-6}
# a bare grid: film, bars and nothing else, so a pixel says which it is
BARE = {
    "cell_type": "none",
    "ice_density": 0.0,
    "frost_density": 0.0,
    "sphere_density": 0.0,
    "crack_density": 0.0,
    "contamination_density": 0.0,
    "rip_fraction": 0.0,
    "noise_sigma": 0.0,
    "noise_fraction": 0.0,
    "centre_mark": False,
    "charging": 0.0,
}


def test_a_seed_always_draws_the_same_scene_and_overrides_win():
    assert sim_cases.scene_options(5) == sim_cases.scene_options(5)
    assert sim_cases.scene_options(5) != sim_cases.scene_options(6)
    options = sim_cases.scene_options(5, {"crack_density": 0.0, "seed": 99})
    assert options["crack_density"] == 0.0
    assert options["seed"] == 5


def _measures(rip=0.0, ice=0.0, cells=1, clear=1, **ends):
    end = {"ice_fraction": ice, "cells": cells, "clear_cells": clear}
    return {
        "rip_fraction": rip,
        "crack_length": 0.0,
        "beyond": False,
        "low": {**end, **ends.get("low", {})},
        "mid": dict(end),
        "high": {**end, **ends.get("high", {})},
    }


@pytest.mark.parametrize(
    "measures, label",
    [
        (_measures(rip=0.2, ice=0.5), "damaged"),
        (_measures(ice=0.2), "thick"),
        (_measures(cells=0, clear=0), "no_cells"),
        (_measures(cells=2, clear=0), "cell_near_bar"),
        (_measures(), "good"),
    ],
)
def test_labels_go_by_the_rules_in_order(measures, label):
    assert sim_cases.label_square(measures) == (label, True)


def test_a_square_close_to_a_threshold_is_not_certain():
    # ice just over the line, and a cell that only clears the bars when small
    assert sim_cases.label_square(_measures(ice=0.035)) == ("thick", False)
    near = _measures(high={"clear_cells": 0})
    assert sim_cases.label_square(near) == ("good", False)


@pytest.fixture(scope="module")
def bare(tmp_path_factory):
    out = tmp_path_factory.mktemp("cases")
    folders = sim_cases.write_cases(3, out, BARE, **SMALL)
    return out, folders


def test_two_checked_cases_in_the_sim_tier(bare):
    out, folders = bare
    tasks = set()
    for folder in folders:
        case = load_case(folder)
        assert check_case(case).ok, check_case(case).problems
        assert case.tier == "sim"
        tasks.add(case.task)
        # a bare grid has no good square to pick, so no site to key
        expected = "unkeyed" if case.task == "grid-selection-static" else "keyed"
        assert case.status == expected
    assert tasks == {"grid-selection-static", "grid-squares-static"}
    reference = out / "grid-squares-static" / "sim-0003" / "reference"
    assert (reference / "preview-key.jpg").exists()
    assert json.loads((reference / "measures.json").read_text())


def test_the_key_puts_each_square_on_film_and_its_pitch_on_the_bars(bare):
    out, _ = bare
    case = load_case(out / "grid-squares-static" / "sim-0003")
    image = tifffile.imread(
        out / "grid-selection-static" / "sim-0003" / "experiment" / "overview.tif"
    )
    key = case.key
    h, w = image.shape
    film = np.median(image)
    angle = np.radians(key["angle_deg"])
    # half a pitch along the bars' direction is the middle of a bar
    step = key["pitch_px"] / 2 * np.array([np.cos(angle), np.sin(angle)])
    checked = 0
    for square in key["squares"]:
        x, y = square["x_px"], square["y_px"]
        bx, by = x + step[0], y + step[1]
        if square.get("optional") or not (5 < bx < w - 5 and 5 < by < h - 5):
            continue
        centre = image[int(y) - 3 : int(y) + 4, int(x) - 3 : int(x) + 4].mean()
        bar = image[int(by) - 3 : int(by) + 4, int(bx) - 3 : int(bx) + 4].mean()
        # the centre is on the open film, which glows brighter in the SEM
        # than the bar half a pitch away
        assert bar < film < centre
        assert centre - bar > 10
        checked += 1
    assert checked >= 3


def test_a_bare_grid_has_no_cells_anywhere(bare):
    out, _ = bare
    case = load_case(out / "grid-squares-static" / "sim-0003")
    grades = {
        (sq["grade"], sq.get("reason")) for sq in case.key["squares"] if "grade" in sq
    }
    assert grades == {("unusable", "no_target")}
    assert not load_case(out / "grid-selection-static" / "sim-0003").key["good"]


def _result(tier, result="hit"):
    return {
        "case": f"{tier}-case",
        "tier": tier,
        "spent_usd": 0.1,
        "seconds": 10,
        "scores": [{"task": "grid-squares-static", "result": result, "headline": True}],
    }


def test_sim_scores_get_their_own_rows_after_the_real_ones():
    rows = report.summarise([_result("sim"), _result("real", "miss"), _result("sim")])
    assert [(r["tier"], r["runs"], r["hit"]) for r in rows] == [
        ("real", 1, 0),
        ("sim", 2, 2),
    ]
    table = report.table(rows)
    assert "| real | grid-squares" in table and "| sim | grid-squares" in table


def test_results_from_before_tiers_count_as_real():
    old = _result("real")
    del old["tier"]
    (row,) = report.summarise([old])
    assert row["tier"] == "real"


def test_an_unknown_tier_is_a_problem(tmp_path):
    (tmp_path / "case.yaml").write_text(
        "id: x\ntask: grid-squares\nformat: 0\nbrief: b\ntier: fake\n"
    )
    assert "unknown tier 'fake'" in check_case(load_case(tmp_path)).problems


def test_run_only_the_sim_tier(bare, tmp_path, capsys, monkeypatch):
    out, _ = bare
    seen = []

    def run_cases(cases, config, on_result):
        config.out.mkdir(parents=True, exist_ok=True)  # run.json made it already
        seen.extend(c.tier for c in cases)

    monkeypatch.setattr("fibsem.ai.evals.__main__.run_cases", run_cases)
    assert (
        main(["run", str(out), "--out", str(tmp_path / "runs"), "--tier", "real"]) == 0
    )
    assert seen == []
    assert (
        main(["run", str(out), "--out", str(tmp_path / "runs2"), "--tier", "sim"]) == 0
    )
    assert seen == ["sim"]


def test_draft_cases_run_only_when_asked(bare, tmp_path, monkeypatch):
    # A copy, so marking a case as a draft does not reach the other tests that
    # share the module's cases.
    out = tmp_path / "cases"
    shutil.copytree(bare[0], out)
    folders = [out / f.relative_to(bare[0]) for f in bare[1]]
    # Only keyed cases run, and the bare grid's grid-selection case is not keyed.
    folder = next(f for f in folders if load_case(f).status == "keyed")
    case = folder / "case.yaml"
    data = yaml.safe_load(case.read_text())
    case.write_text(yaml.safe_dump({**data, "status": "draft"}))
    seen = []

    def run_cases(cases, config, on_result):
        config.out.mkdir(parents=True, exist_ok=True)
        seen.append(len(cases))

    monkeypatch.setattr("fibsem.ai.evals.__main__.run_cases", run_cases)
    args = ["run", str(out), "--tier", "sim", "--out"]
    assert main([*args, str(tmp_path / "a")]) == 0
    assert main([*args, str(tmp_path / "b"), "--drafts"]) == 0
    assert seen[1] == seen[0] + 1


def test_a_fib_overview_at_the_milling_angle_skips_the_lattice(tmp_path):
    folders = sim_cases.write_cases(
        3, tmp_path, BARE, beam="FIB", milling_angle=38.0, **SMALL
    )
    assert [f.name for f in folders] == ["sim-0003-fib"] * 2
    case = load_case(tmp_path / "grid-squares-static" / "sim-0003-fib")
    assert check_case(case).ok, check_case(case).problems
    assert case.data["beam"] == "FIB"
    # foreshortened: the short side is shorter than the long one
    assert case.key["short_axis"]["pitch_px"] < 0.9 * case.key["pitch_px"]
    # every required square found and called as the key does scores a hit,
    # whatever pitch is given; the pitch and angle of both sides are detail
    answer = {
        "squares": [s for s in case.key["squares"] if not s.get("optional")],
        "pitch_px": case.key["pitch_px"],
        "angle_deg": case.key["angle_deg"],
        "short_axis": {**case.key["short_axis"], "pitch_px": 1},
    }
    (score,) = score_case(case, answer)
    assert score.result == "hit"
    assert score.details["angle_error_deg"] == 0
    assert score.details["short_angle_error_deg"] == 0
    assert score.details["short_written_pitch_error"] > 0.9


def test_a_coated_grid_keys_only_the_tears_its_coat_leaves_open(tmp_path):
    torn = {**BARE, "rip_fraction": 0.1}
    folders = sim_cases.write_cases(3, tmp_path, torn, coated=True, **SMALL)
    assert [f.name for f in folders] == ["sim-0003-gis"] * 2
    case = load_case(tmp_path / "grid-selection-static" / "sim-0003-gis")
    assert check_case(case).ok, check_case(case).problems
    assert case.data["brief"].endswith(sim_cases.COATED_NOTE)
    gis = case.data["source"]["simulator"]["scene"]["gis_thickness"]
    assert gis > 1e-6
    # the same tears measure smaller under the coat
    torn_by = {}
    for coat in (0.0, gis):
        overview = sim_cases.render_overview(
            3, {**torn, "gis_thickness": coat}, **SMALL
        )
        squares = sim_cases.find_squares(overview)
        torn_by[coat] = sum(q.measures.get("rip_fraction", 0) for q in squares)
    assert torn_by[0.0] > 0
    assert torn_by[gis] < torn_by[0.0]


def _passes(gaps, damage_at=None):
    return [
        {
            "pass": i,
            "gap_nm": g,
            "damage": None
            if damage_at is None or i < damage_at
            else {"kind": "crack", "severity": i - damage_at + 1},
        }
        for i, g in enumerate(gaps)
    ]


@pytest.mark.parametrize(
    "gaps, damage_at, span, damage_follows",
    [
        # reaches the target, no damage: any pass near it, then late
        ([900, 500, 300, 240, 190, 150, 110], None, [3, 4, 5], False),
        # damage after the target: stop before it, then damage
        ([900, 500, 300, 240, 190, 150, 110], 5, [3, 4], True),
        # damage before the target: the last pass before it
        ([900, 500, 300, 240, 190], 2, [1], True),
        # damaged on the first pass: no case
        ([300, 200], 0, [], True),
    ],
)
def test_the_polishing_stop_is_keyed_from_the_milling(
    gaps, damage_at, span, damage_follows
):
    assert sim_polishing.stop_span(_passes(gaps, damage_at)) == (span, damage_follows)


def test_a_polishing_case_from_the_sim(tmp_path):
    folder = sim_polishing.write_case(
        2,
        tmp_path,
        {**BARE, "damage_chance": 1.0, "damage_below": [0.4e-6, 0.4e-6]},
        schedule=(2.0e-6, 0.8e-6, 0.5e-6, 0.3e-6, 0.2e-6),
        resolution=(256, 170),
    )
    case = load_case(folder)
    assert check_case(case).ok, check_case(case).problems
    assert case.tier == "sim"
    assert [p["name"] for p in case.data["passes"]] == [
        "P01",
        "P02",
        "P03",
        "P04",
        "P05",
    ]
    # damage starts on the first pass under 400 nm: stop on the one before
    assert case.key["damage_started"]["pass"] == "P04"
    assert case.key["stop_after"] == "P03"
    for entry in case.data["passes"]:
        assert (folder / entry["sem"]).exists() and (folder / entry["fib"]).exists()
        assert entry["measured"]["min_nm"] <= entry["measured"]["median_nm"]


def test_sim_cases_leave_the_playbook_to_the_run(bare):
    out, folders = bare
    assert not any("playbook" in load_case(f).data for f in folders)


@pytest.mark.slow
def test_a_correlation_case_from_the_sim(tmp_path):
    folder = sim_correlation.write_case(
        1,
        tmp_path,
        fib_resolution=(384, 256),
        z_range=(0.0, 1e-6),
        channels=sim_correlation.CHANNELS[:1],
    )
    case = load_case(folder)
    assert check_case(case).ok, check_case(case).problems
    assert case.tier == "sim"
    w, h = case.data["inputs"]["fib_size_px"]
    target = case.key["target_fib_px"]
    assert 0.3 * w < target["x"] < 0.7 * w and 0.3 * h < target["y"] < 0.7 * h
    burns = case.key["fiducials_fib_px"]
    assert len(burns) == len(case.key["fiducials_fm_px"]) >= 6
    assert all(0 <= x < w and 0 <= y < h for x, y in burns)
    assert case.key["target_kind"] == "cilium"
    assert (folder / case.data["inputs"]["fib_image"]).exists()
    assert (folder / case.data["inputs"]["fm_stack"]).exists()


def test_a_setup_placement_case_from_the_sim(tmp_path):
    folder = sim_placement.write_case(1, tmp_path, resolution=(384, 256))
    case = load_case(folder)
    assert check_case(case).ok, check_case(case).problems
    assert case.tier == "sim"
    assert "ok_mask" not in case.key and not (folder / "reference").exists()
    target = case.key["target_px"]
    y, x = int(target["y"]), int(target["x"])
    offset = 25 / case.data["inputs"]["fib_pixel_size_um"]  # the protocol's fiducial
    fid = {"fiducial_x_px": x + offset, "fiducial_y_px": float(y)}
    [hit] = score_case(case, {"x_px": x + 3.0, "y_px": float(y), **fid})
    assert hit.result == "hit", hit.details
    assert (folder / case.data["inputs"]["fib_patterns"]).is_file()
    [miss] = score_case(case, {"x_px": x + 100.0, "y_px": float(y), **fid})
    assert miss.result == "miss"


@pytest.mark.slow
@pytest.mark.parametrize(
    "seed, kind, usable",
    [
        (1, "cilium", "yes"),
        (2, "centriole", "yes"),
        (3, "cilium", "no"),
        (8, "centriole", "no"),
    ],
)
def test_an_fm_target_case_from_the_sim(tmp_path, seed, kind, usable):
    folder = sim_fm_target.write_case(
        seed, tmp_path, z_range=(0.0, 1e-6), channels=sim_fm_target.CHANNELS[1:2]
    )
    case = load_case(folder)
    assert check_case(case).ok, check_case(case).problems
    assert case.tier == "sim" and case.key["usable"] == usable
    assert case.key["target_kind"] == kind
    assert case.data["stack"]["target_channel"] == (
        "mCherry" if kind == "cilium" else "GFP"
    )
    if usable == "no":
        [score] = score_case(case, {"usable": "no"})
        assert score.result == "hit"
        return
    target = case.key["target"]
    # the site is near the target, not on it: the stack's centre misses
    size = case.data["stack"]["pixel_size_um"]
    w = case.data["stack"]["shape"][-1]
    assert np.hypot(target["x_px"] - w / 2, target["y_px"] - w / 2) * size > 1.0
    [hit] = score_case(case, {"usable": "yes", **target})
    assert hit.result == "hit"
    # the target is not listed among the other candidates
    assert all(
        np.hypot(o["x_px"] - target["x_px"], o["y_px"] - target["y_px"]) * size > 5
        for o in case.key["other_candidates"]
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    "seed, through, intact",
    [
        (1, ["yes", "yes", "yes"], ["yes", "yes", "yes"]),
        (3, ["yes", "yes", "yes"], ["yes", "no", "no"]),
        (10, ["yes", "no", "yes"], ["yes", "yes", "yes"]),
    ],
)
def test_a_rough_milling_case_from_the_sim(tmp_path, seed, through, intact):
    folder = sim_rough.write_case(seed, tmp_path, resolution=(192, 128))
    case = load_case(folder)
    assert check_case(case).ok, check_case(case).problems
    assert case.tier == "sim"
    steps = list(sim_rough.STEPS)
    assert [p["name"] for p in case.data["passes"]] == steps
    assert [case.key["milled_through"][s] for s in steps] == through
    assert [case.key["intact"][s] for s in steps] == intact
    right = {c: dict(case.key[c]) for c in ("milled_through", "intact")}
    [hit] = score_case(case, right)
    assert hit.result == "hit"
    # calling every step good misses a fault
    if "no" in through + intact:
        good = {c: {s: "yes" for s in steps} for c in right}
        [miss] = score_case(case, good)
        assert miss.result == "miss" and miss.details["wrong"]


@pytest.mark.slow
@pytest.mark.parametrize("seed, lost", [(1, False), (3, True)])
def test_a_coincidence_case_from_the_sim(tmp_path, seed, lost):
    folder = sim_coincidence.write_case(
        seed, tmp_path, fib_resolution=(192, 128), z_range=(0.0, 0.5e-6)
    )
    case = load_case(folder)
    assert check_case(case).ok, check_case(case).problems
    assert case.task == "milling-fm-check-static" and case.tier == "sim"
    names = [p["name"] for p in case.data["passes"]]
    assert list(case.key) == names and case.key[names[0]] is True
    assert (False in case.key.values()) == lost
    # once gone, a target stays gone
    flags = [case.key[n] for n in names]
    assert flags == sorted(flags, reverse=True)
    [hit] = score_case(case, {"present": dict(case.key)})
    assert hit.result == "hit"
    if lost:
        [miss] = score_case(case, {"present": {n: True for n in names}})
        assert miss.result == "miss" and miss.details["missed_loss"]


def test_the_example_comes_with_a_crop_of_it(tmp_path):
    sim_cases.write_cases(2, tmp_path, None, **SMALL)
    folder = tmp_path / "grid-selection-static" / "sim-0002-example"
    case = load_case(folder)
    example = case.key["example"]
    crop = folder / "experiment" / sim_cases.EXAMPLE_IMAGE
    assert crop.exists()
    # the crop is a piece of the overview, with the example's cell in it
    overview = tifffile.imread(
        tmp_path / "grid-selection-static" / "sim-0002" / "experiment" / "overview.tif"
    )
    image = tifffile.imread(crop)
    x0, y0, x1, y1 = example["crop_px"]
    side = x1 - x0
    assert image.shape == (side, y1 - y0)
    assert f"example.tif (x {x0}-{x1}, y {y0}-{y1} px" in case.data["brief"]
    assert np.array_equal(image, overview[y0 : y0 + side, x0 : x0 + side])
    assert x0 <= example["cell_x_px"] < x0 + side
    assert y0 <= example["cell_y_px"] < y0 + side


def test_neighbours_are_the_other_lamellae_whose_milling_reaches_the_image(
    monkeypatch, tmp_path
):
    from types import SimpleNamespace

    from fibsem.ai.evals.tasks.site_placement import make as placement_make

    block = {"width": 200, "height": 100, "pixel_size": 0.5e-6}
    # 1 um of stage x is 2 px of image x, with the image's centre at 0, 0
    project = lambda p: SimpleNamespace(x=100 + p.x * 2e6, y=50 + p.y * 2e6)  # noqa: E731
    monkeypatch.setattr(
        placement_make, "stage_projector", lambda path: (block, project)
    )

    def lamella(name, x):
        at = {"x": x, "y": 0.0, "z": 0.0, "r": 0.0, "t": 0.0}
        return {"petname": name, "poses": {"MILLING": {"stage_position": at}}}

    experiment = {
        "positions": [
            lamella("Site-01", 0.0),  # the case's own: left out
            lamella("Site-02", 30e-6),  # on the image
            lamella("Site-03", 58e-6),  # off it, but its cuts reach on
            lamella("Site-04", 500e-6),  # far away
            {"petname": "Site-05", "poses": {}},  # no milling pose yet
        ]
    }
    sizes = {"width": 10.0, "micro_expansion_distance": 10.0}
    found = placement_make.neighbours_on_image(
        experiment, "Site-01", tmp_path / "ib.tif", sizes
    )
    assert [n["name"] for n in found] == ["Site-02", "Site-03"]
    assert found[0]["x"] == 160.0 and found[0]["y"] == 50.0


def test_a_site_coincidence_case_from_the_sim(tmp_path):
    folder = sim_site_coincidence.write_case(1, tmp_path, resolution=(384, 256))
    case = load_case(folder)
    assert check_case(case).ok, check_case(case).problems
    assert case.tier == "sim" and "brief" not in case.data
    target = case.key["target_px"]
    # off coincidence, the SEM's centre is elsewhere on the FIB image but on it
    assert 0 < target["x"] < 384 and 0 < target["y"] < 256
    [hit] = score_case(case, {"fib_x_px": target["x"] + 2, "fib_y_px": target["y"]})
    assert hit.result == "hit", hit.details


def test_a_tiled_overview_keys_its_cells_where_the_stage_really_took_them(tmp_path):
    # a stage that steps 5% long puts the cells somewhere else on the stitched
    # overview than one that steps true; each key follows its own overview
    keys = {}
    for name, error in (("true", None), ("long", {"scale": [1.05, 1.05]})):
        out = tmp_path / name
        sim_cases.write_cases(
            6, out, {"cell_type": "rpe"}, tiles=(2, 2), stage_error=error, **SMALL
        )
        folder = out / "grid-selection-static" / "sim-0006"
        case = load_case(folder)
        assert check_case(case).ok, check_case(case).problems
        assert (folder / "experiment" / "overview.tif").is_file()
        tiles = sorted(
            p.name for p in (folder / "experiment" / "overview").glob("tile_*")
        )
        assert len(tiles) == 4
        assert case.data["source"]["simulator"]["tiles"] == [2, 2]
        good = case.key["good"]
        answer = {"picks": [{"x_px": g["x_px"], "y_px": g["y_px"]} for g in good]}
        (score,) = score_case(case, answer)
        assert score.result == "hit"
        keys[name] = {g["square"]: (g["x_px"], g["y_px"]) for g in good}
    shared = set(keys["true"]) & set(keys["long"])
    assert shared
    assert any(
        np.hypot(*np.subtract(keys["true"][s], keys["long"][s])) > 3 for s in shared
    )
    # the squares case follows its tiles too: found where the tiles put
    # them, every required square called as keyed is a hit
    case = load_case(tmp_path / "long" / "grid-squares-static" / "sim-0006")
    assert check_case(case).ok, check_case(case).problems
    answer = {
        "squares": [s for s in case.key["squares"] if not s.get("optional")],
        "pitch_px": case.key["pitch_px"],
        "angle_deg": case.key["angle_deg"],
    }
    (score,) = score_case(case, answer)
    assert score.result == "hit", score.details


def test_a_square_a_seam_cuts_is_doubtful(tmp_path):
    overview = sim_cases.render_overview(
        4,
        {"cell_type": "rpe"},
        tiles=(2, 2),
        stage_error={"scale": [1.05, 1.05]},
        resolution=SMALL["resolution"],
        hfw=SMALL["hfw"],
        folder=tmp_path,
    )
    squares = sim_cases.find_squares(overview)
    cut = [q for q in squares if q.seam]
    assert cut
    assert all(q.grade() == {"grade": "doubtful", "reason": "seam_cut"} for q in cut)
    assert not any(q.in_view for q in cut)
