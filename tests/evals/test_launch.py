"""Runs started from the eval server's page: planned with what they can spend,
refused when they can't start, started as a process of their own, listed
while they run, and stopped. No run here starts an agent."""

import json
import sys
import time

import pytest
import yaml
from fastapi.testclient import TestClient

from fibsem.ai.evals.core import casebook, casesets, folders, launch
from fibsem.ai.evals.core.serve import build_app
from fibsem.util import process

from .test_casesets import _case


@pytest.fixture
def evals(tmp_path, monkeypatch):
    cases, sets, runs = tmp_path / "cases", tmp_path / "sets", tmp_path / "runs"
    abl = tmp_path / "ablations"
    for f in (sets, runs, abl):
        f.mkdir()
    _case(cases, "a")
    _case(cases, "b")
    (abl / "no-skills.ablation.yaml").write_text(
        yaml.safe_dump({"playbook": "autolamella", "remove": ["skills"]})
    )
    roots = [cases, sets, runs, abl]
    for f in roots:
        folders.add(f)
    paper = casesets.create(roots, sets, "paper-v1")
    for ref in ("a", "b"):
        casesets.add(paper, casebook.find(roots, ref))
    # a checkout with edits would be refused; these tests aren't about that
    monkeypatch.setattr(launch, "code_version", lambda _: {})
    return roots, runs


ASK = {
    "set": "paper-v1",
    "models": ["opus", "sonnet"],
    "ablations": ["no-skills"],
    "repeats": 2,
    "budget_usd": 1.5,
    "label": "Paper first try",
}


def test_a_plan_says_the_runs_the_most_they_spend_and_the_command(evals):
    roots, runs = evals
    p = launch.plan(roots, ASK)
    assert (p["cases"], p["cells"], p["runs"]) == (2, 2, 8)
    assert p["most_usd"] == 12.0
    assert p["out"] == str(runs / "paper-first-try")
    command = p["command"]
    assert command[1:4] == ["-m", "fibsem.ai.evals", "matrix"]
    for flag, value in [
        ("--set", "paper-v1"),
        ("--models", "opus,sonnet"),
        ("--ablations", "no-skills"),
        ("--repeats", "2"),
        ("--budget-usd", "1.5"),
        ("--label", "Paper first try"),
    ]:
        assert command[command.index(flag) + 1] == value
    assert p["refused"] is None


@pytest.mark.parametrize(
    "change, said",
    [
        ({"models": []}, "pick a model"),
        ({"set": "nope"}, "no set"),
        ({"ablations": ["nope"]}, "nope"),
    ],
)
def test_a_run_that_cannot_start_says_why(evals, change, said):
    roots, _ = evals
    with pytest.raises(launch.LaunchError, match=said):
        launch.plan(roots, {**ASK, **change})


def test_new_runs_need_a_runs_folder_and_a_new_name(evals):
    roots, runs = evals
    (runs / "paper-first-try").mkdir()
    with pytest.raises(launch.LaunchError, match="already"):
        launch.plan(roots, ASK)
    with pytest.raises(launch.LaunchError, match="folder named runs"):
        launch.plan([r for r in roots if r != runs], ASK)


def test_uncommitted_changes_refuse_the_start(evals, monkeypatch):
    roots, _ = evals
    monkeypatch.setattr(launch, "code_version", lambda _: {"changed": ["x.py"]})
    assert "uncommitted" in launch.plan(roots, ASK)["refused"]
    with pytest.raises(launch.LaunchError, match="uncommitted"):
        launch.start(roots, ASK)


def test_a_started_run_is_listed_while_it_runs_and_stops(evals, monkeypatch):
    roots, runs = evals
    real = launch.plan

    def stand_in(r, ask):
        # a process that spends nothing in the matrix command's place
        return {**real(r, ask), "command": [sys.executable, "-c", _SLEEP]}

    monkeypatch.setattr(launch, "plan", stand_in)
    client = TestClient(build_app(None, None))
    started = client.post("/evals/launch/start", json=ASK)
    assert started.status_code == 200, started.text
    out = runs / "paper-first-try"
    assert (out / launch.LAUNCH).is_file()
    listed = client.get("/evals/launch").json()
    assert [r["name"] for r in listed["running"]] == ["paper-first-try"]
    assert listed["running"][0]["runs"] == 8
    pid = launch.json.loads((out / launch.LAUNCH).read_text())["pid"]
    assert client.post("/evals/launch/paper-first-try/stop").status_code == 200
    for _ in range(50):
        if not process.pid_alive(pid) or launch.state(out)["state"] != "running":
            break
        time.sleep(0.1)
    assert client.get("/evals/launch").json()["running"] == []
    assert launch.state(out)["state"] == "ended"
    again = client.post("/evals/launch/start", json=ASK)
    assert again.status_code == 409 and "already" in again.json()["detail"]


_SLEEP = "import time; time.sleep(60)"


def test_runs_at_once_pass_through_as_jobs(evals):
    roots, _ = evals
    assert "--jobs" not in launch.plan(roots, ASK)["command"]
    command = launch.plan(roots, {**ASK, "jobs": 4})["command"]
    assert command[command.index("--jobs") + 1] == "4"
    with pytest.raises(launch.LaunchError, match="at once"):
        launch.plan(roots, {**ASK, "jobs": 9})


def test_an_effort_passes_through_and_none_leaves_the_default(evals):
    roots, _ = evals
    assert "--effort" not in launch.plan(roots, ASK)["command"]
    command = launch.plan(roots, {**ASK, "effort": "high"})["command"]
    assert command[command.index("--effort") + 1] == "high"
    with pytest.raises(launch.LaunchError, match="effort"):
        launch.plan(roots, {**ASK, "effort": "huge"})


def test_a_time_limit_passes_through_and_none_leaves_the_default(evals):
    roots, _ = evals
    assert "--timeout-min" not in launch.plan(roots, ASK)["command"]
    command = launch.plan(roots, {**ASK, "timeout_min": 30})["command"]
    assert command[command.index("--timeout-min") + 1] == "30"
    with pytest.raises(launch.LaunchError, match="time limit"):
        launch.plan(roots, {**ASK, "timeout_min": -1})


def test_drafts_pass_through(evals):
    roots, _ = evals
    assert "--drafts" not in launch.plan(roots, ASK)["command"]
    assert "--drafts" in launch.plan(roots, {**ASK, "drafts": True})["command"]


def test_a_plan_leaves_drafts_out_unless_asked(evals):
    roots, _ = evals
    assert launch.plan(roots, ASK)["left_out"] == 0
    _case(roots[0], "c", status="draft")
    casesets.add(casesets.find(roots, "paper-v1"), casebook.find(roots, "c"))
    plan = launch.plan(roots, ASK)
    assert (plan["cases"], plan["left_out"]) == (2, 1)
    plan = launch.plan(roots, {**ASK, "drafts": True})
    assert (plan["cases"], plan["left_out"]) == (3, 0)


def _repeat(out, setup, case, n, result=None):
    folder = out / setup / case / f"r{n}"
    (folder / "work").mkdir(parents=True)
    if result is not None:
        (folder / "result.json").write_text(json.dumps(result))
    return folder


def test_a_running_run_says_its_spend_errors_time_left_and_what_runs_now(
    tmp_path, monkeypatch
):
    out = tmp_path / "paper"
    out.mkdir()
    (out / launch.LAUNCH).write_text(json.dumps({"runs": 6, "jobs": 2}))
    (out / "matrix.json").write_text(
        # as matrix.start writes it: the names in cells, the columns in setups
        json.dumps(
            {
                "cells": ["opus-model-only"],
                "setups": {"opus-model-only": {"column": "model-only"}},
            }
        )
    )
    done = {"spent_usd": 1.5, "seconds": 100}
    _repeat(out, "opus-model-only", "grid-03", 1, done)
    _repeat(out, "opus-model-only", "grid-03", 2, {**done, "status": "api_error"})
    # set aside to run again: not counted
    _repeat(out, "opus-model-only", "grid-03", 3, done).rename(
        out / "opus-model-only" / "grid-03" / "r3.api-error"
    )
    _repeat(out, "opus-model-only", "sim-0001", 1)
    monkeypatch.setattr(launch, "_runs", lambda record: True)

    s = launch.state(out)

    assert (s["finished"], s["spent_usd"], s["api_errors"]) == (2, 3.0, 1)
    assert s["left_s"] == 200  # 4 left x 100 s, 2 at once
    assert [(n["case"], n["column"], n["repeat"]) for n in s["now"]] == [
        ("sim-0001", "model-only", 1)
    ]
    assert s["now"][0]["for_s"] >= 0


def test_an_ended_run_lists_nothing_running(tmp_path, monkeypatch):
    out = tmp_path / "paper"
    out.mkdir()
    (out / launch.LAUNCH).write_text(json.dumps({"runs": 2}))
    _repeat(out, "opus-full", "grid-03", 1)
    monkeypatch.setattr(launch, "_runs", lambda record: False)
    s = launch.state(out)
    assert (s["state"], s["now"], s["left_s"]) == ("ended", [], None)
