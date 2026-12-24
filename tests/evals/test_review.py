"""Where a run's repeats disagreed with a case's key: what the run review
flags."""

import json

from fibsem.ai.evals.core import review, visual
from fibsem.ai.evals.core.cases import load_case
from tests.evals.test_visual import run  # noqa: F401  (the fixture)

EXTRA = {"x_px": 400, "y_px": 300, "reason": "two cells, clear of the bars"}


def _with_extra_pick(out, repeats=(1, 2)):
    for repeat in repeats:
        path = out / "site" / f"r{repeat}" / "work" / "answer.json"
        answer = json.loads(path.read_text())
        answer["picks"].append(dict(EXTRA, x_px=400 + repeat))
        path.write_text(json.dumps(answer))


def _with_squares(out, extra):
    for repeat in (1, 2):
        path = out / "find" / f"r{repeat}" / "work" / "answer.json"
        answer = json.loads(path.read_text())
        answer["squares"].append({"x_px": extra[0] + repeat, "y_px": extra[1]})
        path.write_text(json.dumps(answer))


def _runs(out, name):
    return [r for _, r in visual.load_runs(out)[name]]


def test_a_site_not_in_the_key_is_one_item_for_both_repeats(run):  # noqa: F811
    cases_root, out = run
    _with_extra_pick(out)
    case = load_case(cases_root / "site")
    (item,) = review.disagreements(case, _runs(out, "site"))
    assert item["kind"] == "site" and item["repeats"] == [1, 2]
    assert item["said"][0] == EXTRA["reason"]


def test_a_square_graded_other_than_the_key(run):  # noqa: F811
    cases_root, out = run
    case = load_case(cases_root / "quality")
    (item,) = review.disagreements(case, _runs(out, "quality"))
    assert item["id"] == "square:200,200:good" and item["key"] == "unusable"


def test_a_late_stop(run):  # noqa: F811
    cases_root, out = run
    case = load_case(cases_root / "polish")
    (item,) = review.disagreements(case, _runs(out, "polish"))
    assert item["pass"] == "p3" and "late" in item["title"]


def test_a_case_with_parts_has_none(run):  # noqa: F811
    cases_root, out = run
    case = load_case(cases_root / "parts")
    assert review.disagreements(case, _runs(out, "parts")) == []


def test_a_target_placed_elsewhere(run):  # noqa: F811
    cases_root, out = run
    case = load_case(cases_root / "corr")
    (item,) = review.disagreements(case, _runs(out, "corr"))
    assert item["kind"] == "point" and (item["x_px"], item["y_px"]) == (301, 230)


def test_squares_found_and_missed_against_the_key(run):  # noqa: F811
    cases_root, out = run
    case = load_case(cases_root / "find")
    _with_squares(out, extra=(500, 300))
    kinds = [i["kind"] for i in review.disagreements(case, _runs(out, "find"))]
    assert kinds.count("extra") == 1 and kinds.count("missed") >= 1


def test_an_fm_target_called_not_usable(run):  # noqa: F811
    cases_root, out = run
    path = out / "fm" / "r1" / "work" / "answer.json"
    path.write_text(json.dumps({"usable": "no", "reason": "too dim"}))
    case = load_case(cases_root / "fm")
    (item,) = review.disagreements(case, _runs(out, "fm"))
    assert item["id"] == "usable:no" and item["repeats"] == [1]
