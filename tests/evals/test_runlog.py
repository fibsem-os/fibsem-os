"""Eval runs kept across runs: run.json, the key each result was scored on,
and reading results again on the keys as they are now."""

import json
import os

import yaml

from fibsem.ai.evals.core import runlog
from fibsem.ai.evals.core.cases import load_case

STOP_AT_P3 = {
    "passes": [
        {"name": "p1", "decision": "carry_on"},
        {"name": "p2", "decision": "carry_on"},
        {"name": "p3", "decision": "stop"},
    ]
}


def _case(tmp_path, stop_after="p3"):
    folder = tmp_path / "cases" / "polish"
    folder.mkdir(parents=True, exist_ok=True)
    data = {
        "id": "polish",
        "task": "milling-polishing-static",
        "format": 0,
        "passes": [{"name": n} for n in ("p1", "p2", "p3")],
        "key": {"stop_after": stop_after},
    }
    (folder / "case.yaml").write_text(yaml.safe_dump(data))
    return load_case(folder)


def _result(out, case, model, repeat=1, commit="abc"):
    folder = out / case.id / f"r{repeat}"
    (folder / "work").mkdir(parents=True)
    (folder / "work" / "answer.json").write_text(json.dumps(STOP_AT_P3))
    result = {
        "case": case.id,
        "repeat": repeat,
        "case_path": str(case.path),
        "key_hash": runlog.key_hash(case),
        "model": model,
        "playbook": "fibsem-agent",
        "ablation": {"mode": "files", "playbook_hash": "p1"},
        "version": {"commit": commit, "skills": "s1", "knowledge": "k1"},
        "spent_usd": 0.5,
        "seconds": 60,
        "scores": [{"result": "hit", "headline": True}],
    }
    (folder / "result.json").write_text(json.dumps(result))


def test_a_changed_key_rescores_and_keeps_the_first_score(tmp_path):
    case = _case(tmp_path)
    out = tmp_path / "runs" / "first"
    runlog.start(out, "run", "First try", [{"model": "opus"}], [case], 1)
    _result(out, case, "opus")
    (run,) = runlog.list_runs(tmp_path / "runs")
    assert (run["label"], run["runs"], run["hits"]) == ("First try", 1, 1)
    assert runlog.rescore(out) == []

    _case(tmp_path, stop_after="p2")
    (changed,) = runlog.rescore(out)
    assert (changed["then"], changed["now"]) == (["hit"], ["late"])
    (run,) = runlog.list_runs(tmp_path / "runs")
    assert (run["hits"], run["setups"][0]["key_changed"]) == (0, 1)
    # nothing is written over
    stored = json.loads((out / "polish" / "r1" / "result.json").read_text())
    assert stored["scores"][0]["result"] == "hit"


def test_rescore_write_saves_todays_scores_and_keeps_the_old(tmp_path):
    case = _case(tmp_path)
    out = tmp_path / "runs" / "first"
    runlog.start(out, "run", "First try", [{"model": "opus"}], [case], 1)
    _result(out, case, "opus")
    _case(tmp_path, stop_after="p2")
    (changed,) = runlog.rescore(out, write=True)
    assert changed["now"] == ["late"]
    stored = json.loads((out / "polish" / "r1" / "result.json").read_text())
    assert stored["scores"][0]["result"] == "late"
    assert stored["key_hash"] == runlog.key_hash(_case(tmp_path, stop_after="p2"))
    (before,) = stored["rescored"]
    assert before["scores"][0]["result"] == "hit" and before["at"]
    # written, so nothing differs any more
    assert runlog.rescore(out) == []
    (run,) = runlog.list_runs(tmp_path / "runs")
    assert run["setups"][0]["key_changed"] == 0


def test_runs_list_across_folders_and_follow_a_setup_over_commits(tmp_path):
    case = _case(tmp_path)
    old = tmp_path / "runs" / "old"
    _result(old, case, "opus", commit="aaa")  # no run.json: an older folder
    os.utime(old / "polish" / "r1" / "result.json", (1e9, 1e9))
    new = tmp_path / "runs" / "new"
    runlog.start(new, "matrix", None, [], [case], 1)
    _result(new / "opus-base-fibsem-agent", case, "opus", commit="bbb")
    _result(new / "sonnet-base-fibsem-agent", case, "sonnet", commit="bbb")
    runs = runlog.list_runs(tmp_path / "runs")
    assert sorted((r["label"], r["runs"]) for r in runs) == [("new", 2), ("old", 1)]
    trend = runlog.by_setup(runs)
    assert [p["commit"] for p in trend["opus fibsem-agent"]][-1] == "bbb"
    assert len(trend["opus fibsem-agent"]) == 2
    assert len(trend["sonnet fibsem-agent"]) == 1


def test_starting_again_keeps_the_start_and_takes_a_new_label(tmp_path):
    case = _case(tmp_path)
    out = tmp_path / "runs" / "one"
    first = runlog.start(out, "run", None, [], [case], 1)
    again = runlog.start(out, "run", "Renamed", [], [case], 2)
    assert first["label"] == "one" and again["label"] == "Renamed"
    assert again["id"] == first["id"] and len(first["id"]) == 8
    assert again["started"] == first["started"] and len(again["starts"]) == 2


def test_compare_pools_the_runs_asked_for_by_setup(tmp_path):
    case = _case(tmp_path)
    one = tmp_path / "runs" / "one"
    two = tmp_path / "runs" / "two"
    a = runlog.start(one, "run", None, [], [case], 1)["id"]
    b = runlog.start(two, "run", None, [], [case], 1)["id"]
    _result(one, case, "opus")
    _result(two, case, "opus", repeat=2)
    _result(two / "x", case, "sonnet")
    found = runlog.compare(tmp_path / "runs", [a, b, "nope"])
    assert found["runs"] == [a, b]
    opus, sonnet = found["setups"]
    assert (opus["setup"]["model"], opus["runs"], sonnet["runs"]) == ("opus", 2, 1)
    (polish,) = opus["cases"]
    assert [(r["run"], r["hit"]) for r in polish["repeats"]] == [(a, True), (b, True)]
    assert opus["tasks"] == [{"task": None, "tier": "real", "runs": 2, "hits": 2}]


def test_a_setup_names_its_ablation_and_which_version_of_the_file():
    result = {
        "model": "opus",
        "playbook": "autolamella",
        "ablation": {"name": "no-skills", "hash": "a1b2c3"},
        "version": {"commit": "abc"},
    }
    setup = runlog.setup_of(result)
    assert runlog.setup_name(setup) == "opus no-skills autolamella @abc #a1b2c3"
    # followed across commits and edits of the file, it is one setup
    assert runlog.setup_name(setup, version=False) == "opus no-skills autolamella"
    # runs from before ablation files named theirs as a variant
    old = {"model": "opus", "playbook": "fibsem-agent", "variant": {"variant": "code"}}
    assert runlog.setup_of(old)["ablation"] == "code"
    base = {**old, "variant": {"variant": "base"}}
    assert runlog.setup_of(base)["ablation"] is None
