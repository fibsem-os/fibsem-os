"""The eval scorers on made-up answers: right, early, late, off and missing."""

import itertools
import json

import numpy as np
import pytest
import yaml
from PIL import Image

from fibsem.ai.evals.__main__ import main
from fibsem.ai.evals.core.cases import case_brief, check_case, find_cases, load_case
from fibsem.ai.evals.core.scoring import score_case
from fibsem.ai.evals.tasks.grid_squares.task import placed_scale


def make_case(root, name, data, files=()):
    folder = root / name
    folder.mkdir(parents=True)
    (folder / "case.yaml").write_text(yaml.safe_dump(data))
    for rel in files:
        (folder / rel).parent.mkdir(parents=True, exist_ok=True)
        (folder / rel).write_bytes(b"")
    return load_case(folder)


BASE = {"format": 0, "brief": "made up", "sample": "test cells"}


@pytest.fixture
def fm_case(tmp_path):
    return make_case(
        tmp_path,
        "fm",
        {
            **BASE,
            "id": "fm",
            "task": "site-fm-target-static",
            "stack": {"file": "experiment/stack.ome.tiff", "pixel_size_um": 0.1},
            "key": {
                "usable": "yes",
                "target": {"x_px": 100, "y_px": 200, "z_slice": 7},
            },
            "scoring": {"xy_tolerance_um": 1.0, "z_tolerance_slices": 1},
        },
        files=["experiment/stack.ome.tiff"],
    )


def result(case, answer):
    (score,) = score_case(case, answer)
    return score


def test_fm_target(fm_case):
    hit = result(fm_case, {"usable": "yes", "x_px": 105, "y_px": 203, "z_slice": 8})
    assert hit.result == "hit"
    assert hit.details["z_hit"] is True
    assert (
        result(fm_case, {"usable": "yes", "x_px": 120, "y_px": 200}).result == "miss"
    )  # 2 um off
    assert result(fm_case, {"usable": "no"}).result == "miss"
    assert result(fm_case, {"usable": "unsure"}).result == "miss"
    assert result(fm_case, {"usable": "yes"}).result == "invalid"
    assert result(fm_case, {}).result == "invalid"


def test_fm_target_none_there(fm_case):
    fm_case.data["key"] = {"usable": "no"}
    assert result(fm_case, {"usable": "no"}).result == "hit"
    called = result(fm_case, {"usable": "yes", "x_px": 1, "y_px": 1})
    assert called.result == "miss"


def test_correlation(tmp_path):
    case = make_case(
        tmp_path,
        "corr",
        {
            **BASE,
            "id": "corr",
            "task": "site-correlation-static",
            "inputs": {"fib_image": "experiment/fib.tif", "fib_pixel_size_um": 0.05},
            "key": {"target_fib_px": {"x": 500.0, "y": 300.0}},
            "scoring": {"xy_tolerance_um": 0.5},
        },
        files=["experiment/fib.tif"],
    )
    assert result(case, {"x_px": 506, "y_px": 300}).result == "hit"  # 0.3 um
    assert result(case, {"x_px": 520, "y_px": 300}).result == "miss"  # 1.0 um
    # Across the lamella (y) tight, along it (x) looser.
    case.data["scoring"] = {"across_tolerance_um": 0.5, "along_tolerance_um": 1.5}
    along = result(case, {"x_px": 520, "y_px": 300})
    assert along.result == "hit" and along.details["along_um"] == 1.0
    across = result(case, {"x_px": 500, "y_px": 312})
    assert across.result == "miss" and across.details["across_um"] == 0.6


@pytest.fixture
def polish_case(tmp_path):
    passes = [
        {"name": n, "fib": f"experiment/{n}.tif"} for n in ("p1", "p2", "p3", "p4")
    ]
    return make_case(
        tmp_path,
        "polish",
        {
            **BASE,
            "id": "polish",
            "task": "milling-polishing-static",
            "passes": passes,
            "key": {"stop_after": "p2", "buffer_passes": 0},
        },
        files=[p["fib"] for p in passes],
    )


def walk(stop_at, names=("p1", "p2", "p3", "p4")):
    passes = []
    for name in names:
        passes.append(
            {"name": name, "decision": "stop" if name == stop_at else "carry_on"}
        )
        if name == stop_at:
            break
    return {"passes": passes}


def test_polishing_stop(polish_case):
    assert result(polish_case, walk("p2")).result == "hit"
    early = result(polish_case, walk("p1"))
    assert early.result == "early" and early.details["passes_early"] == 1
    late = result(polish_case, walk("p3"))
    assert late.result == "late"
    assert result(polish_case, walk(None)).result == "late"  # never stops
    assert (
        result(polish_case, {"passes": [{"name": "p9", "decision": "stop"}]}).result
        == "invalid"
    )
    assert (
        result(polish_case, {"passes": [{"name": "p1", "decision": "perhaps"}]}).result
        == "invalid"
    )


def test_a_case_whose_task_is_gone_scores_invalid(polish_case):
    # a case made before its task was renamed: scored, not a crash
    polish_case.data["task"] = "polishing"
    score = result(polish_case, walk("p2"))
    assert score.result == "invalid"
    assert "no eval task named 'polishing'" in score.details["error"]


def test_a_stop_counts_within_its_buffer_of_passes(polish_case):
    # a person's key is one exact stop by default
    del polish_case.data["key"]["buffer_passes"]
    assert result(polish_case, walk("p1")).result == "early"
    assert result(polish_case, walk("p2")).result == "hit"
    polish_case.data["key"]["buffer_passes"] = 1
    assert result(polish_case, walk("p1")).result == "hit"
    assert result(polish_case, walk("p3")).result == "hit"
    late = result(polish_case, walk("p4"))
    assert late.result == "late" and late.details["passes_late"] == 1
    polish_case.data["key"]["buffer_passes"] = -1
    assert any("buffer_passes" in p for p in check_case(polish_case).problems)


def test_the_call_on_the_last_pass_keys_the_case(polish_case):
    # the draft's stop_after (p2) is ignored once the reviewer makes the call
    key = polish_case.data["key"]
    key["last_pass"] = "stop_now"
    assert check_case(polish_case).ok
    assert result(polish_case, walk("p4")).result == "hit"
    assert result(polish_case, walk("p2")).result == "early"
    key["last_pass"] = "stop_before"
    assert result(polish_case, walk("p3")).result == "hit"
    assert result(polish_case, walk("p4")).result == "late"
    key["last_pass"] = "run_another"
    assert result(polish_case, walk(None)).result == "hit"
    early = result(polish_case, walk("p4"))
    assert early.result == "early" and early.details["passes_early"] == 1
    key["buffer_passes"] = 1
    assert result(polish_case, walk("p4")).result == "hit"
    # the call alone is a key
    del key["stop_after"]
    key["buffer_passes"] = 0
    assert check_case(polish_case).ok
    assert result(polish_case, walk(None)).result == "hit"
    key["last_pass"] = "maybe"
    assert any("last_pass" in p for p in check_case(polish_case).problems)
    del key["last_pass"]
    assert any("no call on the last pass" in p for p in check_case(polish_case).problems)


def test_stop_before_the_only_pass_has_no_right_stop(polish_case):
    polish_case.data["passes"] = polish_case.data["passes"][:1]
    polish_case.data["key"] = {"last_pass": "stop_before"}
    assert check_case(polish_case).ok
    assert result(polish_case, walk("p1")).result == "late"
    assert result(polish_case, walk(None, names=("p1",))).result == "late"


def test_parts(tmp_path):
    passes = [
        {"name": n, "fib": f"experiment/{n}.tif"} for n in ("base", "top1", "bot1")
    ]
    case = make_case(
        tmp_path,
        "coinc",
        {
            **BASE,
            "id": "coinc",
            "task": "milling-polishing-static",
            "passes": passes,
            "parts": {
                "a": {
                    "task": "milling-fm-check-static",
                    "headline": True,
                    "key": {"base": True, "top1": True, "bot1": False},
                },
                "b": {"task": "milling-polishing-static", "headline": False},
            },
            "key": {"stop_after": "top1"},
        },
        files=[p["fib"] for p in passes],
    )
    assert check_case(case).ok
    answer = {
        "parts": {
            "a": {"present": {"base": "yes", "top1": "yes", "bot1": "no"}},
            "b": {
                "passes": [
                    {"name": "base", "decision": "carry_on"},
                    {"name": "top1", "decision": "stop"},
                ]
            },
        }
    }
    a, b = score_case(case, answer)
    assert (a.part, a.result, a.headline) == ("a", "hit", True)
    assert (b.part, b.result, b.headline) == ("b", "hit", False)

    answer["parts"]["a"]["present"]["bot1"] = True  # missed the loss
    answer["parts"].pop("b")
    a, b = score_case(case, answer)
    assert a.result == "miss" and a.details["missed_loss"] == ["bot1"]
    assert b.result == "invalid"

    answer["parts"]["a"]["present"] = {"base": False}
    a, _ = score_case(case, answer)
    assert a.result == "miss" and sorted(a.details["unanswered"]) == ["bot1", "top1"]


@pytest.fixture
def site_case(tmp_path):
    return make_case(
        tmp_path,
        "site",
        {
            **BASE,
            "id": "site",
            "task": "grid-selection-static",
            "inputs": {"overview": "experiment/overview.tif"},
            "pixel_size_um": 0.1,
            "key": {
                "status": "keyed",
                "good": [
                    {"square": 7, "x_px": 1000, "y_px": 1000},
                    {"square": 9, "x_px": 2000, "y_px": 1000},
                ],
            },
        },
        files=["experiment/overview.tif"],
    )


def test_site_selection(site_case):
    s_picks = [
        {"x_px": 1050, "y_px": 1000},  # 5 um from a good cell: within 30
        {"x_px": 1000, "y_px": 950},  # the same cell again
        {"x_px": 5000, "y_px": 5000},
    ]
    s = result(site_case, {"picks": s_picks})
    # One distinct good cell in three picks is under half.
    assert s.result == "miss" and s.details["good_fraction"] == 0.333
    assert (s.details["good_found"], s.details["wrong_picks"]) == (1, 2)
    assert s.details["points"] == -1
    site_case.data["scoring"] = {"min_good_fraction": 0.3}
    assert result(site_case, {"picks": s_picks}).result == "hit"
    site_case.data["scoring"] = {}
    # 31 um off a good cell is a wrong pick
    off = result(site_case, {"picks": [{"x_px": 1310, "y_px": 1000}]})
    assert off.result == "miss" and off.details["wrong_picks"] == 1
    # One wrong pick in two with a good one is half: still a hit.
    mixed = [{"x_px": 1000, "y_px": 1000}, {"x_px": 3010, "y_px": 990}]
    both = result(site_case, {"picks": mixed})
    assert both.result == "hit" and both.details["points"] == 0
    assert result(site_case, {"picks": [{"x_px": 0, "y_px": 0}]}).result == "miss"
    assert result(site_case, {"picks": "1000, 1000"}).result == "invalid"
    many = [{"x_px": 0, "y_px": 0}] * 10 + [{"x_px": 1000, "y_px": 1000}]
    assert (
        result(site_case, {"picks": many}).result == "miss"
    )  # only the first 10 count


def test_a_fib_overview_counts_up_the_image_on_the_film(site_case):
    # at a slant the film is shorter up the image: 200 px up is 40 um
    site_case.data["foreshortening"] = 0.5
    up = result(site_case, {"picks": [{"x_px": 1000, "y_px": 1200}]})
    assert up.result == "miss"
    across = result(site_case, {"picks": [{"x_px": 1100, "y_px": 1000}]})
    assert across.result == "hit" and across.details["per_pick"][0]["to_cell_um"] == 10


def test_an_old_grid_selection_key_is_a_problem(site_case):
    site_case.data["key"]["bad"] = [{"x_px": 3000, "y_px": 1000}]
    site_case.data["key"]["hit_radius_px"] = 100
    problems = check_case(site_case).problems
    assert any("good cells only" in p for p in problems)
    assert any("hit_radius_px" in p for p in problems)


def test_a_pick_on_the_example_site_is_not_scored(site_case):
    site_case.data["key"]["example"] = {"x_px": 2000, "y_px": 1000}
    site_case.data["key"]["good"] = site_case.data["key"]["good"][:1]
    picks = [{"x_px": 2010, "y_px": 1000}, {"x_px": 1000, "y_px": 1000}]
    s = result(site_case, {"picks": picks})
    # the example is left out: one good pick in one
    assert s.result == "hit" and s.details["good_fraction"] == 1.0
    assert s.details["example_picks"] == 1 and s.details["picks"] == 1


def test_a_pick_on_the_example_cell_is_not_scored_either(site_case):
    # the brief points at the example's cell, off its square's centre
    site_case.data["key"]["example"] = {
        "x_px": 2000,
        "y_px": 1000,
        "cell_x_px": 1850,
        "cell_y_px": 1100,
    }
    site_case.data["key"]["good"] = site_case.data["key"]["good"][:1]
    picks = [{"x_px": 1855, "y_px": 1100}, {"x_px": 1000, "y_px": 1000}]
    s = result(site_case, {"picks": picks})
    assert s.details["example_picks"] == 1 and s.details["picks"] == 1


def test_check_finds_problems(tmp_path, site_case, polish_case):
    assert check_case(site_case).ok
    (site_case.path / "experiment/overview.tif").unlink()
    assert check_case(site_case).problems == ["missing input experiment/overview.tif"]

    polish_case.data["key"]["stop_after"] = "p9"
    assert "key stop_after 'p9' is not a pass" in check_case(polish_case).problems

    parked = make_case(
        tmp_path,
        "parked",
        {
            **BASE,
            "id": "parked",
            "task": "grid-selection-static",
            "inputs": {"overview": "experiment/gone.tif"},
            "key": {"status": "parked: poor grid"},
        },
    )
    assert parked.status == "parked" and check_case(parked).ok
    assert [c.id for c in find_cases(tmp_path)] == ["parked", "polish", "site"]


def test_cli(tmp_path, polish_case, capsys):
    answer = tmp_path / "answer.json"
    answer.write_text(json.dumps(walk("p2")))
    assert main(["score", str(polish_case.path), str(answer)]) == 0
    assert json.loads(capsys.readouterr().out)["result"] == "hit"
    assert main(["check", str(tmp_path)]) == 0


@pytest.fixture
def squares_case(tmp_path):
    # A 3 x 3 grid at 100 px pitch, turned 0 degrees: squares 1-4 good, 5
    # broken, 6 no target, 7 doubtful, 8 ungraded; the corner one is cut by
    # a tile edge.
    grades = {
        1: {"grade": "good"},
        2: {"grade": "good"},
        3: {"grade": "good"},
        4: {"grade": "good"},
        5: {"grade": "unusable", "reason": "broken"},
        6: {"grade": "unusable", "reason": "no_target"},
        7: {"grade": "doubtful", "reason": "cell_too_big"},
    }
    squares = []
    for r in range(3):
        for c in range(3):
            n = 3 * r + c + 1
            square = {"square": n, "x_px": 100 * c, "y_px": 100 * r}
            squares.append({**square, **grades.get(n, {})})
    squares[-1]["optional"] = True
    return make_case(
        tmp_path,
        "squares",
        {
            **BASE,
            "id": "squares",
            "task": "grid-squares-static",
            "key": {"squares": squares, "pitch_px": 100, "angle_deg": 0},
        },
    )


def _calls(grades):
    """An answer square for each of the 3 x 3 grid's squares, a little off,
    graded as *grades* says (by square number, unusable unless named)."""
    return [
        {
            "x_px": 100 * c + 5,
            "y_px": 100 * r - 5,
            "grade": grades.get(3 * r + c + 1, "unusable"),
        }
        for r in range(3)
        for c in range(3)
    ]


GOOD = {1: "good", 2: "good", 3: "good", 4: "good"}


USABLE = {**GOOD, 7: "doubtful"}


def test_grid_squares_scores_precision_and_recall_over_the_usable_squares(
    squares_case,
):
    lattice = {"pitch_px": 104, "angle_deg": 88}
    hit = result(squares_case, {"squares": _calls(USABLE), **lattice})
    assert hit.result == "hit"
    assert (hit.details["recall"], hit.details["precision"]) == (1.0, 1.0)
    assert hit.details["squares_found"] == 1.0
    assert hit.details["angle_error_deg"] == 2.0
    # Good and doubtful are one side of the line: half the good ones called
    # doubtful is still a hit, and how they agree with the key is detail...
    swapped = {1: "doubtful", 2: "doubtful", 3: "doubtful", 4: "doubtful", 7: "good"}
    half = {**swapped, 1: "good", 2: "good"}
    assert result(squares_case, {"squares": _calls(half)}).result == "hit"
    # ... but calling every square doubtful is a miss.
    loose = result(squares_case, {"squares": _calls(swapped)})
    assert loose.result == "miss" and loose.details["recall"] == 1.0
    assert (loose.details["good_recall"], loose.details["good_precision"]) == (0, 0)
    # The ungraded square counts neither way.
    ungraded = result(squares_case, {"squares": _calls({**USABLE, 8: "good"})})
    assert ungraded.details["precision"] == 1.0
    assert ungraded.details["called_usable"] == 5
    # A usable square never found, or found and called unusable, is a
    # recall miss; a good one called unusable is a site lost.
    unfound = [c for c in _calls(USABLE) if (c["x_px"], c["y_px"]) != (5, -5)]
    missed = result(squares_case, {"squares": unfound, **lattice})
    assert missed.details["recall"] == 0.8 and missed.details["missed_usable"] == ["1"]
    lost = result(squares_case, {"squares": _calls({2: "good", 3: "good", 7: "good"})})
    assert lost.result == "miss" and lost.details["recall"] == 0.6
    assert lost.details["good_called_unusable"] == ["1", "4"]
    # A broken square called good is a precision miss, listed as bad called
    # good; called doubtful, or one with no target called good, a precision
    # miss only.
    torn = result(squares_case, {"squares": _calls({**USABLE, 5: "good"})})
    assert torn.result == "miss" and torn.details["precision"] == 0.833
    assert torn.details["bad_called_good"] == ["5"]
    unsure = result(squares_case, {"squares": _calls({**USABLE, 5: "doubtful"})})
    assert (
        not unsure.details["bad_called_good"]
        and unsure.details["called_usable_wrongly"] == 1
    )
    empty = result(squares_case, {"squares": _calls({**USABLE, 6: "good"})})
    assert (
        not empty.details["bad_called_good"]
        and empty.details["called_usable_wrongly"] == 1
    )
    # A usable call on no square at all (a bar) counts against precision.
    bar = _calls(USABLE) + [{"x_px": 50, "y_px": 50, "grade": "doubtful"}]
    barred = result(squares_case, {"squares": bar})
    assert barred.details["precision"] == 0.833 and barred.details["extra"] == 1
    # The pitch and angle are detail, never the result.
    turned = result(
        squares_case, {"squares": _calls(USABLE), "pitch_px": 100, "angle_deg": 45}
    )
    assert turned.result == "hit" and turned.details["angle_error_deg"] == 45
    assert result(squares_case, {"squares": _calls(GOOD)}).details["lattice"]
    assert result(squares_case, {"pitch_px": 100}).result == "invalid"
    fine = [{"x_px": 0, "y_px": 0, "grade": "fine"}]
    assert result(squares_case, {"squares": fine}).result == "invalid"
    # every grade counts toward how often it graded a square as the key does
    graded = {**GOOD, 7: "doubtful"}
    assert result(squares_case, {"squares": _calls(graded)}).details["same_grade"] == 1
    # square 8 is ungraded: a key that leaves one is told so
    assert check_case(squares_case).problems == [
        "1 of the key's squares ungraded: an eval key grades every square "
        "(those cut by the edge are optional)"
    ]


def test_a_point_anywhere_inside_a_square_names_it(squares_case):
    # On a cell near a bar, 40 px off a 100 px square's centre: still its square.
    near_bar = [{**c, "x_px": c["x_px"] + 35} for c in _calls(GOOD)]
    hit = result(squares_case, {"squares": near_bar})
    assert hit.result == "hit" and hit.details["extra"] == 0


def test_squares_on_a_foreshortened_view_are_matched_along_each_side(tmp_path):
    # A FIB view: 100 px along x, squashed to 40 px along y.
    squares = [
        {"square": n, "x_px": 100 * c, "y_px": 40 * r, "grade": "good"}
        for n, (r, c) in enumerate(itertools.product(range(3), range(3)))
    ]
    case = make_case(
        tmp_path,
        "fib",
        {
            **BASE,
            "id": "fib",
            "task": "grid-squares-static",
            "key": {
                "squares": squares,
                "pitch_px": 100,
                "angle_deg": 0,
                "short_axis": {"pitch_px": 40, "angle_deg": 0},
            },
        },
    )
    # 30 px off along x is inside; 30 px off along y is the next row's square.
    along = [
        {"x_px": s["x_px"] + 30, "y_px": s["y_px"], "grade": "good"} for s in squares
    ]
    lattice = {
        "pitch_px": 100,
        "angle_deg": 1,
        "short_axis": {"pitch_px": 44, "angle_deg": 89},
    }
    fitted = result(case, {"squares": along, **lattice}).details
    assert fitted["recall"] == 1.0 and fitted["angle_error_deg"] == 1.0
    assert fitted["short_written_pitch_error"] == 0.1
    assert fitted["short_angle_error_deg"] == 1.0
    assert fitted["pitch_error"] == 0 and fitted["short_pitch_error"] == 0
    one_side = result(case, {"squares": along, "pitch_px": 100, "angle_deg": 0})
    assert one_side.details["short_axis"].startswith("no short_axis")
    across = [
        {"x_px": s["x_px"], "y_px": s["y_px"] + 30, "grade": "good"} for s in squares
    ]
    shifted = result(case, {"squares": across})
    assert shifted.details["squares_found"] == 0.667 and shifted.details["extra"] == 3


def test_grid_squares_key_problems(tmp_path):
    case = make_case(
        tmp_path,
        "bad",
        {
            **BASE,
            "id": "bad",
            "task": "grid-squares-static",
            "key": {
                "pitch_px": 100,
                "angle_deg": 0,
                "squares": [
                    {"square": 1, "x_px": 0, "y_px": 0, "grade": "great"},
                    {"square": 3, "x_px": 100, "y_px": 0, "grade": "unusable"},
                    {"square": 2},
                ],
            },
        },
    )
    problems = check_case(case).problems
    assert "square 1: grade 'great' is not one of good, doubtful, unusable" in problems
    assert "square 3: unusable needs its reason" in problems
    assert any("without x_px, y_px" in p for p in problems)


def test_polishing_stop_with_a_span_of_right_passes(tmp_path):
    passes = [{"name": n} for n in ("p1", "p2", "p3", "p4")]
    case = make_case(
        tmp_path,
        "span",
        {
            **BASE,
            "id": "span",
            "task": "milling-polishing-static",
            "passes": passes,
            "key": {"stop_after": ["p2", "p3"], "buffer_passes": 0},
        },
    )
    assert check_case(case).ok

    def stop_at(name):
        return result(case, {"passes": [{"name": name, "decision": "stop"}]}).result

    assert stop_at("p1") == "early"
    assert stop_at("p2") == "hit" and stop_at("p3") == "hit"
    assert stop_at("p4") == "late"


def test_the_placed_spacing_is_measured_on_neighbours_in_the_key():
    squares = [{"x_px": 100 * c, "y_px": 0} for c in range(3)]
    # Squares 0 and 1 placed 110 apart, 1 and 2 placed 110 apart; 0 and 2 are
    # not neighbours, and an extra point matched to nothing is left out.
    points = [(0, 0), (110, 0), (220, 0), (55, 0)]
    matched = {0: 0, 1: 1, 2: 2}
    sides = [np.array([100.0, 0.0]), np.array([0.0, 100.0])]
    assert placed_scale(points, squares, matched, sides) == pytest.approx(1.1)
    assert placed_scale(points, squares, {0: 0}, sides) is None
    # along a side it isn't asked about, no pair counts
    assert placed_scale(points, squares, matched, sides[1:]) is None


@pytest.fixture
def placement_case(tmp_path):
    folder = tmp_path / "place"
    (folder / "reference").mkdir(parents=True)
    ok = np.zeros((100, 200), np.uint8)
    ok[45:55, 95:105] = 255  # on the cell, trenches clear
    Image.fromarray(ok).save(folder / "reference" / "ok.png")
    data = {
        **BASE,
        "id": "place",
        "task": "site-placement-static",
        # 100 x 50 um at 0.5 um/px
        "inputs": {
            "fib_pixel_size_um": 0.5,
            "fib_size_px": [200, 100],
            "lamella_um": {
                "width": 10.0,
                "spacing": 4.6,
                "upper_trench_height": 3.5,
                "lower_trench_height": 3.5,
                "fiducial_offset_x": 25.0,
                "fiducial_height": 10.0,
            },
        },
        "key": {
            "target_px": {"x": 100, "y": 50},
        },
    }
    (folder / "case.yaml").write_text(yaml.safe_dump(data))
    return load_case(folder)


def _placed(x, y, fx=None, fy=None):
    # the fiducial where the protocol starts it, 25 um (50 px) to the right
    return {
        "x_px": x,
        "y_px": y,
        "fiducial_x_px": x + 50 if fx is None else fx,
        "fiducial_y_px": y if fy is None else fy,
    }


def test_setup_placement(placement_case):
    assert check_case(placement_case).ok
    # the mask is for the picture: an answer hits within 2 um (4 px) of the mark
    hit = result(placement_case, _placed(103, 50))
    assert hit.result == "hit" and hit.details["to_target_um"] == 1.5
    miss = result(placement_case, _placed(110, 50))
    assert miss.result == "miss" and miss.details["to_target_um"] == 5.0
    assert result(placement_case, {"y_px": 50}).result == "invalid"
    # the agent must say where the fiducial goes
    assert result(placement_case, {"x_px": 100, "y_px": 50}).result == "invalid"


def test_a_real_placement_is_keyed_by_a_target_and_a_tolerance(placement_case):
    key = placement_case.data["key"]
    assert check_case(placement_case).ok
    assert result(placement_case, _placed(104, 50)).result == "hit"
    assert result(placement_case, _placed(105, 50)).result == "miss"
    key["tolerance_um"] = 3.0
    near = result(placement_case, _placed(105, 50))
    assert near.result == "hit" and near.details["tolerance_um"] == 3.0
    key["tolerance_um"] = 0
    assert any("tolerance_um" in p for p in check_case(placement_case).problems)


def test_the_fiducial_is_scored_by_its_rules(placement_case):
    # clear of the lamella's milling: trenches and stress-relief cuts, whose
    # box runs 10.25 um (20.5 px) either side of the centre
    on_cuts = result(placement_case, _placed(100, 50, fx=125))
    assert on_cuts.result == "miss" and on_cuts.details["lamella_hit"]
    assert on_cuts.details["fiducial_broke"] == ["clear_of_lamella"]
    # wholly inside the image: its 10 um (20 px) cross from 185 to 205 px
    out = result(placement_case, _placed(100, 50, fx=195))
    assert out.details["fiducial_broke"] == ["inside_image"]
    # above the lamella is as good as beside it
    assert result(placement_case, _placed(100, 50, fx=100, fy=10)).result == "hit"
    # clear of a neighbour's milling
    placement_case.data["inputs"]["neighbours_px"] = [{"x": 170, "y": 50}]
    near = result(placement_case, _placed(100, 50))
    assert near.details["fiducial_broke"] == ["clear_of_neighbours"]
    del placement_case.data["inputs"]["lamella_um"]["fiducial_height"]
    assert any("fiducial_height" in p for p in check_case(placement_case).problems)


def test_a_site_can_be_rejected_by_the_key_or_the_answer(placement_case):
    key = placement_case.data["key"]
    reject = {"reject": True, "reason": "a grid bar under the lamella"}
    # the key places: an answer that gives the site up misses
    gave_up = result(placement_case, reject)
    assert gave_up.result == "miss"
    assert gave_up.details == {"rejected": True, "wrong": "rejected a good site"}
    assert result(placement_case, _placed(103, 50)).result == "hit"
    # the key rejects: only a reject hits
    del key["target_px"]
    key["reject"] = True
    assert check_case(placement_case).ok
    assert result(placement_case, reject).result == "hit"
    assert result(placement_case, {"reject": "true"}).result == "hit"
    placed = result(placement_case, _placed(100, 50))
    assert placed.result == "miss"
    assert placed.details["wrong"] == "placed on a rejected site"
    # a reject key with a mark beside it contradicts itself
    key["target_px"] = {"x": 100, "y": 50}
    assert any(
        "reject key has no target_px" in p for p in check_case(placement_case).problems
    )


def test_the_lamella_sizes_come_from_the_shipped_task_config(placement_case):
    from fibsem.ai.evals.tasks.site_placement import make as placement_make
    from fibsem.ai.evals.tasks.site_placement import task as placement_task

    config = placement_make.shipped_task_config()
    (placement_case.path / "experiment").mkdir(exist_ok=True)
    assert "MILL_ROUGH" in {t["task_type"] for t in config.values()}
    sizes = placement_make.write_task_config(placement_case.path, config)
    assert sizes["width"] == pytest.approx(10.0)
    assert sizes["fiducial_offset_x"] == pytest.approx(25.0)
    assert sizes["micro_expansion_distance"] == pytest.approx(10.0)
    assert (
        " path:" not in (placement_case.path / placement_task.TASK_CONFIG).read_text()
    )

    # a case with a task config reads its sizes from it, not lamella_um
    inputs = placement_case.data["inputs"]
    del inputs["lamella_um"]
    inputs["task_config"] = placement_task.TASK_CONFIG
    assert placement_task.case_lamella(placement_case) == sizes
    assert check_case(placement_case).problems == []
    inputs["task_config"] = "experiment/none.yaml"
    assert any("task_config" in p for p in check_case(placement_case).problems)


def test_a_case_without_a_brief_gets_its_task_s(placement_case):
    from fibsem.ai.evals.core.cases import case_brief
    from fibsem.ai.evals.tasks.site_placement import task as placement_task

    placement_case.data.pop("brief")
    assert case_brief(placement_case) == placement_task.BRIEF
    assert not any("brief" in p for p in check_case(placement_case).problems)
    placement_case.data["brief"] = "its own"
    assert case_brief(placement_case) == "its own"


def test_site_coincidence_scores_the_fib_point_within_a_tolerance(tmp_path):
    folder = tmp_path / "site-coincidence-static" / "c1"
    (folder / "experiment").mkdir(parents=True)
    for name in ("sem.tif", "fib.tif"):
        Image.fromarray(np.zeros((100, 200), np.uint8)).save(
            folder / "experiment" / name
        )
    data = {
        "id": "c1",
        "task": "site-coincidence-static",
        "format": 0,
        "inputs": {
            "sem_image": "experiment/sem.tif",
            "fib_image": "experiment/fib.tif",
            "fib_pixel_size_um": 0.5,
        },
        "key": {"status": "keyed", "target_px": {"x": 100, "y": 60}},
    }
    (folder / "case.yaml").write_text(yaml.safe_dump(data))
    case = load_case(folder)
    assert check_case(case).ok and case_brief(case)
    # 5 um at 0.5 um/px is 10 px
    hit = result(case, {"fib_x_px": 106, "fib_y_px": 60})
    assert hit.result == "hit" and hit.details["to_target_um"] == 3.0
    assert result(case, {"fib_x_px": 111, "fib_y_px": 60}).result == "miss"
    assert result(case, {"fib_x_px": 100}).result == "invalid"
    case.data["key"]["tolerance_um"] = 6.0
    assert result(case, {"fib_x_px": 111, "fib_y_px": 60}).result == "hit"
