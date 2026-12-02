"""The review page: disagreements with the key, settling them, and its routes."""

import json

import yaml
from fastapi.testclient import TestClient

from fibsem.ai.evals.core import review, visual
from fibsem.ai.evals.core.cases import load_case
from fibsem.ai.evals.core.serve import build_app
from tests.evals.test_visual import run  # noqa: F401  (the fixture)

EXTRA = {"x_px": 400, "y_px": 300, "reason": "two cells, clear of the bars"}


def _with_extra_pick(out, repeats=(1, 2)):
    for repeat in repeats:
        path = out / "site" / f"r{repeat}" / "work" / "answer.json"
        answer = json.loads(path.read_text())
        answer["picks"].append(dict(EXTRA, x_px=400 + repeat))
        path.write_text(json.dumps(answer))


def _runs(out, name):
    return [r for _, r in visual.load_runs(out)[name]]


def test_a_site_not_in_the_key_is_asked_once_for_both_repeats(run):  # noqa: F811
    cases_root, out = run
    _with_extra_pick(out)
    case = load_case(cases_root / "site")
    (item,) = review.disagreements(case, _runs(out, "site"))
    assert item["kind"] == "site" and item["repeats"] == [1, 2]
    assert item["said"][0] == EXTRA["reason"]


def test_adding_a_site_as_good_changes_the_key_and_logs_the_old_one(run):  # noqa: F811
    cases_root, out = run
    _with_extra_pick(out)
    case = load_case(cases_root / "site")
    runs = _runs(out, "site")
    (item,) = review.disagreements(case, runs)
    after = review.settle(case, runs, item["id"], "good", run="out")
    assert after.key["good"][-1]["x_px"] == item["x_px"]
    assert review.disagreements(after, runs) == []
    (entry,) = review.read_log(after)
    assert entry["action"] == "good" and entry["run"] == "out"
    assert len(entry["key_before"]["good"]) == 1
    # The rest of the case is as it was.
    data = yaml.safe_load((cases_root / "site" / "case.yaml").read_text())
    assert data["brief"] == "site brief" and data["task"] == "grid-selection"


def test_keeping_the_key_changes_nothing_and_is_not_asked_again(run):  # noqa: F811
    cases_root, out = run
    _with_extra_pick(out)
    case = load_case(cases_root / "site")
    runs = _runs(out, "site")
    before = (cases_root / "site" / "case.yaml").read_text()
    (item,) = review.disagreements(case, runs)
    after = review.settle(case, runs, item["id"], "keep")
    assert (cases_root / "site" / "case.yaml").read_text() == before
    assert review.disagreements(after, runs) == []


def test_a_square_site_can_be_accepted_as_well(run):  # noqa: F811
    cases_root, out = run
    case = load_case(cases_root / "quality")
    runs = _runs(out, "quality")
    (item,) = review.disagreements(case, runs)
    # The simulator's label "damaged" reads as a bad site with that reason.
    assert item["id"] == "square:200,200:good" and item["key"] == ["bad"]
    after = review.settle(case, runs, item["id"], "accept")
    label = after.key["squares"][1]["label"]
    assert label == {"site": ["bad", "good"], "reasons": ["damaged"]}
    assert review.disagreements(after, runs) == []


def test_a_square_site_can_be_changed(run):  # noqa: F811
    cases_root, out = run
    case = load_case(cases_root / "quality")
    runs = _runs(out, "quality")
    (item,) = review.disagreements(case, runs)
    after = review.settle(case, runs, item["id"], "replace")
    label = after.key["squares"][1]["label"]
    assert label == {"site": "good", "reasons": ["damaged"]}


def test_a_late_stop_widens_the_span(run):  # noqa: F811
    cases_root, out = run
    case = load_case(cases_root / "polish")
    runs = _runs(out, "polish")
    (item,) = review.disagreements(case, runs)
    assert item["pass"] == "p3" and "late" in item["title"]
    after = review.settle(case, runs, item["id"], "accept")
    assert after.key["stop_after"] == ["p2", "p3"]


def test_a_case_with_parts_has_nothing_to_settle(run):  # noqa: F811
    cases_root, out = run
    case = load_case(cases_root / "parts")
    assert review.disagreements(case, _runs(out, "parts")) == []


def test_an_unknown_choice_is_refused(run):  # noqa: F811
    cases_root, out = run
    case = load_case(cases_root / "polish")
    runs = _runs(out, "polish")
    for item_id, action in (("stop:p1", "accept"), ("stop:p3", "good")):
        try:
            review.settle(case, runs, item_id, action)
        except review.SettleError:
            continue
        raise AssertionError(f"{item_id} {action} was taken")


def test_the_routes(run):  # noqa: F811
    cases_root, out = run
    _with_extra_pick(out)
    client = TestClient(build_app(out, cases_root))
    (listed,) = client.get("/evals/runs").json()
    assert listed["name"] == "out" and listed["cases"] == 7
    summary = client.get("/evals/runs/out").json()
    site = next(c for c in summary["cases"] if c["id"] == "site")
    assert site["open"] == 1 and site["now"] == [["hit"], ["hit"]]
    detail = client.get("/evals/runs/out/cases/site").json()
    assert detail["can_settle"] and len(detail["repeats"]) == 2
    assert detail["repeats"][0]["did"] == "1 of 2 picks on good squares"
    (item,) = detail["items"]
    figure = client.get("/evals/runs/out/cases/site/figures/0.png")
    assert figure.status_code == 200 and figure.content[:4] == b"\x89PNG"
    close = client.get(f"/evals/runs/out/cases/site/items/{item['id']}.png")
    assert close.status_code == 200 and close.content[:4] == b"\x89PNG"
    settled = client.post(
        "/evals/runs/out/cases/site/settle", json={"item": item["id"], "action": "bad"}
    )
    assert settled.status_code == 200
    assert (
        settled.json()["items"] == []
        and settled.json()["settled"][0]["action"] == "bad"
    )
    again = client.post(
        "/evals/runs/out/cases/site/settle", json={"item": item["id"], "action": "bad"}
    )
    assert again.status_code == 409
    undone = client.post("/evals/runs/out/cases/site/undo")
    assert undone.status_code == 200 and len(undone.json()["items"]) == 1
    assert client.post("/evals/runs/out/cases/site/undo").status_code == 409
    assert client.get("/evals/runs/out/cases/nope").status_code == 404
    assert client.get("/ui/evals").status_code == 200


def test_settling_keeps_the_comments_outside_the_key(run):  # noqa: F811
    cases_root, out = run
    _with_extra_pick(out)
    path = cases_root / "site" / "case.yaml"
    path.write_text("# a note on the case\n" + path.read_text())
    case = load_case(cases_root / "site")
    runs = _runs(out, "site")
    (item,) = review.disagreements(case, runs)
    review.settle(case, runs, item["id"], "good")
    text = path.read_text()
    assert text.startswith("# a note on the case\n")
    data = yaml.safe_load(text)
    assert data["brief"] == "site brief" and len(data["key"]["good"]) == 2


def test_undo_puts_the_key_back_and_asks_again(run):  # noqa: F811
    cases_root, out = run
    _with_extra_pick(out)
    case = load_case(cases_root / "site")
    runs = _runs(out, "site")
    (item,) = review.disagreements(case, runs)
    before = case.key
    after = review.undo(review.settle(case, runs, item["id"], "bad"))
    assert after.key == before
    assert [i["id"] for i in review.disagreements(after, runs)] == [item["id"]]
    # A kept one is asked again after an undo too.
    kept = review.settle(after, runs, item["id"], "keep")
    assert review.disagreements(kept, runs) == []
    assert review.disagreements(review.undo(kept), runs)
    try:
        review.undo(review.undo(load_case(cases_root / "site")))
    except review.SettleError:
        return
    raise AssertionError("undid more than was settled")


def test_what_each_repeat_did(run):  # noqa: F811
    cases_root, out = run
    (out / "site" / "r1" / "agent.log").write_text(
        "10:00:00 Read the screen-grids skill\n"
        "10:00:01 Called mcp__fibsem__experiment_read_file "
        '{"path": "overview.png"}\n'
        "10:00:02 agent: Two clear cells\n"
    )
    client = TestClient(build_app(out, cases_root))
    one, _ = client.get("/evals/runs/out/cases/site/traces").json()
    assert one["skills"] == ["screen-grids"] and one["looked_at"] == ["overview.png"]
    assert one["tools"] == [["experiment_read_file", 1]] and one["said"] == [
        "Two clear cells"
    ]
    assert one["has_log"]


def test_a_target_placed_elsewhere_can_move_the_key(run):  # noqa: F811
    cases_root, out = run
    case = load_case(cases_root / "corr")
    runs = _runs(out, "corr")
    (item,) = review.disagreements(case, runs)
    assert item["kind"] == "point" and (item["x_px"], item["y_px"]) == (301, 230)
    after = review.settle(case, runs, item["id"], "move")
    assert after.key["target_fib_px"] == {"x": 301.0, "y": 230.0}
    assert review.disagreements(after, runs) == []


def test_a_click_places_the_key(run):  # noqa: F811
    cases_root, out = run
    case = load_case(cases_root / "corr")
    runs = _runs(out, "corr")
    (item,) = review.disagreements(case, runs)
    after = review.settle(case, runs, item["id"], "place", at=(299.4, 228.6))
    assert after.key["target_fib_px"] == {"x": 299.4, "y": 228.6}
    (entry,) = review.read_log(after)
    assert entry["at_px"] == [299.4, 228.6]


def test_squares_found_and_missed_against_the_key(run):  # noqa: F811
    cases_root, out = run
    case = load_case(cases_root / "find")
    _with_squares(out, extra=(500, 300))
    runs = _runs(out, "find")
    items = review.disagreements(case, runs)
    kinds = sorted(i["kind"] for i in items)
    assert kinds.count("extra") == 1 and kinds.count("missed") >= 1
    extra = next(i for i in items if i["kind"] == "extra")
    after = review.settle(case, runs, extra["id"], "add")
    assert after.key["squares"][-1] == {"x_px": 502, "y_px": 300, "from": "review"}
    missed = next(i for i in review.disagreements(after, runs) if i["kind"] == "missed")
    after = review.settle(after, runs, missed["id"], "optional")
    assert missed["id"] not in [i["id"] for i in review.disagreements(after, runs)]


def test_an_fm_target_called_not_usable(run):  # noqa: F811
    cases_root, out = run
    path = out / "fm" / "r1" / "work" / "answer.json"
    path.write_text(json.dumps({"usable": "no", "reason": "too dim"}))
    case = load_case(cases_root / "fm")
    runs = _runs(out, "fm")
    (item,) = review.disagreements(case, runs)
    assert item["id"] == "usable:no" and item["repeats"] == [1]
    after = review.settle(case, runs, item["id"], "accept")
    assert after.key["usable"] is False


def test_a_point_picture_is_a_plain_crop_with_its_view(run):  # noqa: F811
    cases_root, out = run
    client = TestClient(build_app(out, cases_root))
    (item,) = client.get("/evals/runs/out/cases/corr").json()["items"]
    view = item["view"]
    assert view["x0"] < 301 < view["x1"] and {m["kind"] for m in view["marks"]} == {
        "key",
        "agent",
    }
    png = client.get(f"/evals/runs/out/cases/corr/items/{item['id']}.png")
    assert png.status_code == 200 and png.content[:4] == b"\x89PNG"
    placed = client.post(
        "/evals/runs/out/cases/corr/settle",
        json={"item": item["id"], "action": "place", "x_px": 300, "y_px": 229},
    )
    assert placed.status_code == 200 and placed.json()["items"] == []


def _with_squares(out, extra):
    for repeat in (1, 2):
        path = out / "find" / f"r{repeat}" / "work" / "answer.json"
        answer = json.loads(path.read_text())
        answer["squares"].append({"x_px": extra[0] + repeat, "y_px": extra[1]})
        path.write_text(json.dumps(answer))
