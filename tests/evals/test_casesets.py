"""Pinned case sets: made, filled with ready cases and drafts, pinned when a
draft is marked ready, refused when a key moved, and run exactly."""

import pytest
import yaml
from fastapi.testclient import TestClient

from fibsem.ai.evals.__main__ import main
from fibsem.ai.evals.core import casebook, casesets, folders
from fibsem.ai.evals.core.cases import FORMAT, find_cases, load_case
from fibsem.ai.evals.core.serve import build_app


def _case(root, case_id, status="ready"):
    folder = root / "milling-polishing-static" / case_id
    (folder / "experiment").mkdir(parents=True)
    (folder / "experiment" / "P01-fib.tif").write_bytes(b"")
    data = {
        "id": case_id,
        "task": "milling-polishing-static",
        "tier": "real",
        "format": FORMAT,
        "status": status,
        "passes": [{"name": "P01", "fib": "experiment/P01-fib.tif"}],
        "key": {"stop_after": "P01"},
    }
    (folder / "case.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    return folder


@pytest.fixture
def evals(tmp_path):
    cases, sets = tmp_path / "cases", tmp_path / "sets"
    sets.mkdir()
    _case(cases, "a")
    _case(cases, "b")
    _case(cases, "c", status="draft")
    folders.add(cases)
    folders.add(sets)
    return cases, sets


def test_a_set_takes_ready_cases_and_pins_their_keys(evals):
    cases, sets = evals
    roots = [cases, sets]
    paper = casesets.create(roots, sets, "paper-v1")
    assert paper.path == sets / "paper-v1.set.yaml"
    casesets.add(paper, casebook.find(roots, "a"))
    with pytest.raises(casesets.SetError, match="already"):
        casesets.create(roots, sets, "paper-v1")
    found = casesets.find(roots, "paper-v1")
    assert found.ids == ["a"]
    all_cases = list(find_cases(cases))
    assert [c.id for c in casesets.choose(found, all_cases)] == ["a"]
    # the key moves: the set won't run until the case is added again
    casebook.save_key(
        load_case(cases / "milling-polishing-static" / "a"),
        {"no_stop": True},
    )
    all_cases = list(find_cases(cases))
    with pytest.raises(casesets.SetError, match="key changed"):
        casesets.choose(found, all_cases)
    casesets.add(found, casebook.find(roots, "a"))
    assert casesets.choose(found, list(find_cases(cases)))
    casesets.remove(found, "a")
    assert casesets.find(roots, "paper-v1").ids == []


def test_run_set_runs_exactly_the_set(evals, tmp_path, monkeypatch):
    cases, sets = evals
    assert main(["sets", "new", "paper-v1", "--in", str(sets)]) == 0
    assert main(["sets", "add", "paper-v1", "b"]) == 0
    seen = []

    def run_cases(chosen, config, on_result):
        seen.append(sorted(c.id for c in chosen))

    monkeypatch.setattr("fibsem.ai.evals.__main__.run_cases", run_cases)
    out = tmp_path / "runs" / "one"
    assert main(["run", str(cases), "--set", "paper-v1", "--out", str(out)]) == 0
    assert seen == [["b"]]
    record = yaml.safe_load((out / "run.json").read_text())
    assert record["set"]["name"] == "paper-v1"
    assert main(["sets", "list"]) == 0


def test_the_routes(evals):
    cases, sets = evals
    client = TestClient(build_app(None, None))
    made = client.post("/evals/sets/new", json={"name": "s1", "folder": str(sets)})
    assert made.status_code == 200 and made.json()["sets"][0]["name"] == "s1"
    added = client.post("/evals/sets/s1/add", json={"case": "a"}).json()
    assert added["sets"][0]["cases"] == [{"id": "a", "problem": ""}]
    gone = client.post("/evals/sets/s1/remove", json={"case": "a"}).json()
    assert gone["sets"][0]["cases"] == []
    assert client.post("/evals/sets/nope/add", json={"case": "a"}).status_code == 409


def test_a_new_set_without_a_folder_makes_the_sets_folder(evals):
    cases, sets = evals
    folders.remove(sets)
    client = TestClient(build_app(None, None))
    made = client.post("/evals/sets/new", json={"name": "s2"})
    assert made.status_code == 200
    assert (cases.parent / "sets" / "s2.set.yaml").is_file()


def test_a_draft_joins_unpinned_and_is_pinned_when_marked_ready(evals):
    """A draft in a set holds the set back as not ready, then not pinned when
    made ready by hand, and marking it ready on the cases page pins its key."""
    cases, sets = evals
    roots = [cases, sets]
    paper = casesets.create(roots, sets, "paper-v1")
    casesets.add(paper, casebook.find(roots, "c"))
    casesets.add(paper, casebook.find(roots, "a"))
    assert paper.cases[0] == {"id": "c", "key_hash": ""}

    def problems():
        found = casesets.find(roots, "paper-v1")
        return {
            r["id"]: r["problem"]
            for r in casesets.state(found, list(find_cases(cases)))
        }

    assert problems() == {"c": "not ready", "a": ""}
    # a set runs its ready cases, the draft left out
    chosen = casesets.choose(casesets.find(roots, "paper-v1"), list(find_cases(cases)))
    assert [c.id for c in chosen] == ["a"]

    draft = cases / "milling-polishing-static" / "c" / "case.yaml"
    data = yaml.safe_load(draft.read_text())
    draft.write_text(yaml.safe_dump({**data, "status": "ready"}, sort_keys=False))
    assert problems() == {"c": "not pinned", "a": ""}
    draft.write_text(yaml.safe_dump(data, sort_keys=False))

    client = TestClient(build_app(None, None))
    ready = client.post("/evals/cases/c/status", json={"status": "ready", "by": "t"})
    assert ready.status_code == 200
    assert problems() == {"c": "", "a": ""}
    assert [
        c.id
        for c in casesets.choose(
            casesets.find(roots, "paper-v1"), list(find_cases(cases))
        )
    ] == ["a", "c"]


def test_a_set_runs_its_ready_cases_and_its_drafts_only_when_asked(evals):
    cases, sets = evals
    roots = [cases, sets]
    paper = casesets.create(roots, sets, "paper-v1")
    casesets.add(paper, casebook.find(roots, "c"))
    casesets.add(paper, casebook.find(roots, "a"))
    found, all_cases = casesets.find(roots, "paper-v1"), list(find_cases(cases))
    assert [c.id for c in casesets.choose(found, all_cases)] == ["a"]
    assert casesets.drafts_in(found, all_cases) == ["c"]
    chosen = casesets.choose(found, all_cases, drafts=True)
    assert sorted(c.id for c in chosen) == ["a", "c"]


def test_a_case_with_no_key_yet_scores_invalid_not_a_crash(evals):
    from fibsem.ai.evals.core.scoring import score_case

    cases, _ = evals
    case = load_case(cases / "milling-polishing-static" / "c")
    case.data["key"] = {"status": "todo"}
    [score] = score_case(case, {"stop_after": "P01"})
    assert (score.result, score.details) == ("invalid", {"error": "no key yet"})
