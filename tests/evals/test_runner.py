"""The eval runner end to end, with stand-ins for the App Server and the agent."""

import json
import os
import sys
from pathlib import Path

import pytest
import yaml

from fibsem.ai.agent import sources
from fibsem.ai.evals.__main__ import main
from fibsem.ai.evals.core import ablations, report, runlog, runner, visual
from fibsem.ai.evals.core.cases import load_case
from fibsem.ai.evals.core.runner import (
    RunConfig,
    link_inputs,
    run_case,
    run_cases,
    task_text,
)
from fibsem.api import discovery

FAKES = str(Path(__file__).with_name("fakes.py"))


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.delenv("FIBSEM_HOME", raising=False)
    monkeypatch.setattr(
        discovery, "DISCOVERY_FILE", home / ".fibsem" / "app-server.json"
    )
    monkeypatch.setattr(
        discovery, "LEGACY_DISCOVERY_FILE", home / ".fibsem" / "old.json"
    )
    return home


@pytest.fixture
def case(tmp_path):
    folder = tmp_path / "cases" / "polish"
    (folder / "experiment" / "iter").mkdir(parents=True)
    for name in ("p1", "p2", "p3"):
        (folder / "experiment" / "iter" / f"{name}.tif").write_bytes(b"x")
    (folder / "reference").mkdir()
    (folder / "reference" / "what-the-run-did.json").write_text("{}")
    data = {
        "id": "polish",
        "task": "milling-polishing-static",
        "format": 0,
        "brief": "Say carry on or stop after each pass.",
        "sample": "test cells",
        "passes": [
            {"name": n, "fib": f"experiment/iter/{n}.tif", "measured": {"median_nm": m}}
            for n, m in (("p1", 400), ("p2", 210), ("p3", 190))
        ],
        "key": {"stop_after": "p3", "reason": "secret reason"},
    }
    (folder / "case.yaml").write_text(yaml.safe_dump(data))
    return load_case(folder)


def config(tmp_path, **kwargs):
    kwargs.setdefault("repeats", 1)
    return RunConfig(
        out=tmp_path / "out",
        server_command=[sys.executable, FAKES, "server", "--manufacturer", "Demo"],
        agent_command=[sys.executable, FAKES, "agent"],
        server_wait_s=20,
        **kwargs,
    )


STOP_AT_P3 = {
    "passes": [
        {"name": "p1", "decision": "carry_on"},
        {"name": "p2", "decision": "carry_on"},
        {"name": "p3", "decision": "stop"},
    ]
}


def test_run_scores_the_answer(home, case, tmp_path, monkeypatch):
    monkeypatch.setenv("EVAL_FAKE_ANSWER", json.dumps(STOP_AT_P3))
    result = run_case(case, 1, config(tmp_path, timeout_s=20))
    assert result["status"] == "answered"
    assert [s["result"] for s in result["scores"]] == ["hit"]
    assert result["spent_usd"] == 0.25

    folder = tmp_path / "out" / "polish" / "r1"
    task = (folder / "work" / "task.md").read_text()
    assert "iter/p2.tif" in task and "median_nm" in task and "passes" in task
    assert "secret reason" not in task and "stop_after" not in task
    experiment = folder / "home" / "experiments" / "polish"
    assert (experiment / "iter" / "p1.tif").read_bytes() == b"x"
    assert not (experiment / "what-the-run-did.json").exists()
    assert json.loads((folder / "result.json").read_text())["case"] == "polish"
    # the agent's session is kept in the run's home, never this PC's
    assert list((folder / "home" / "agent" / "sessions").iterdir())
    assert not (home / ".fibsem" / "agent" / "sessions").exists()
    assert (folder / "session" / "session.json").is_file()
    # Each run starts from its own state root, its App Server on.
    prefs = yaml.safe_load(
        (folder / "home" / "config" / "user-preferences.yaml").read_text()
    )
    assert prefs["install"]["app_server"] == {"enabled": True}
    assert discovery.read_discovery_file() is None  # the server was ended

    (row,) = report.summarise(report.load_results(tmp_path / "out"))
    assert (row["runs"], row["hit"], row["all_repeats_right"]) == (1, 1, 1)
    assert (
        "| milling-polishing-static | yes | 1/1 | 0 | 0 | 0 | - | - | 1 of 1 |"
        in report.table([row])
    )


def test_code_mode_runs_the_agent_with_code_in_its_work_folder(
    home, case, tmp_path, monkeypatch
):
    monkeypatch.setenv("EVAL_FAKE_ANSWER", json.dumps(STOP_AT_P3))
    path = tmp_path / f"code{ablations.SUFFIX}"
    path.write_text("playbook: fibsem-agent\nset: {session: {mode: code}}\n")
    code = ablations.load(path)
    result = run_case(case, 1, config(tmp_path, timeout_s=20, ablation=code))
    assert result["status"] == "answered" and result["code"] is True
    session = tmp_path / "out" / "polish" / "r1" / "session" / "session.json"
    assert json.loads(session.read_text())["code"] is True
    # the ablation's playbook is kept beside the run, code mode set in it
    run = tmp_path / "out" / "polish" / "r1"
    kept = run / result["ablation"]["files"]["fibsem-agent"]
    assert "mode: code" in kept.read_text()
    assert result["ablation"]["name"] == "code"
    assert (run / result["ablation"]["file"]).read_text() == path.read_text()


def test_an_ablation_with_only_the_file_tools_runs_static_cases_only(
    home, case, tmp_path, monkeypatch
):
    monkeypatch.setenv("EVAL_FAKE_ANSWER", json.dumps(STOP_AT_P3))
    path = tmp_path / f"code-only{ablations.SUFFIX}"
    path.write_text(
        "playbook: fibsem-agent\nset: {session: {mode: code, fibsem_tools: files}}\n"
    )
    only = ablations.load(path)
    result = run_case(case, 1, config(tmp_path, timeout_s=20, ablation=only))
    assert result["status"] == "answered"
    assert result["ablation"]["fibsem_tools"] == "files"
    # an interactive case works the microscope through the tools: refused
    case.data["sim_run"] = {"scene": "x"}
    with pytest.raises(runner.RunnerError, match="static cases only"):
        run_case(case, 2, config(tmp_path, timeout_s=20, ablation=only))


def test_run_stops_an_agent_that_never_answers(home, case, tmp_path, monkeypatch):
    monkeypatch.delenv("EVAL_FAKE_ANSWER", raising=False)
    result = run_case(case, 1, config(tmp_path, timeout_s=1))
    assert result["status"] == "timeout"
    assert result["agent_exit"] == 0  # stopped through its stop file
    assert [s["result"] for s in result["scores"]] == ["invalid"]


def test_an_answer_written_before_the_time_limit_counts(
    home, case, tmp_path, monkeypatch
):
    # The run waits for the agent's turn to end after its answer, so an
    # agent checking its answer is not cut off; at the time limit the
    # answer it wrote is its answer.
    monkeypatch.setenv("EVAL_FAKE_ANSWER", json.dumps(STOP_AT_P3))
    monkeypatch.setenv("EVAL_FAKE_KEEPS_GOING", "1")
    result = run_case(case, 1, config(tmp_path, timeout_s=3))
    assert result["status"] == "answered"
    assert result["seconds"] >= 3
    assert [s["result"] for s in result["scores"]] == ["hit"]


def test_a_run_that_spends_its_cap_is_out_of_budget_and_fails(
    home, case, tmp_path, monkeypatch
):
    # Even with a right answer saved before the cap, the run fails.
    monkeypatch.setenv("EVAL_FAKE_ANSWER", json.dumps(STOP_AT_P3))
    monkeypatch.setenv("EVAL_FAKE_OVER_BUDGET", "1")
    result = run_case(case, 1, config(tmp_path, timeout_s=20))
    assert result["status"] == "out_of_budget"
    assert result["agent_exit"] == 2
    (score,) = result["scores"]
    assert score["result"] == "miss"
    assert score["details"]["out_of_budget"] is True
    assert score["details"]["scored_as"] == "hit"
    assert "0/1 ($1.00, 1 out of budget)" in visual.compare_table([tmp_path / "out"])


def test_runs_beside_another_app_server_and_in_parallel(
    home, case, tmp_path, monkeypatch
):
    # This PC's own App Server stays where it is.
    discovery.DISCOVERY_FILE.parent.mkdir(parents=True)
    discovery.DISCOVERY_FILE.write_text(
        json.dumps({"url": "http://127.0.0.1:8001", "token": "x", "pid": os.getpid()})
    )
    monkeypatch.setenv("EVAL_FAKE_ANSWER", json.dumps(STOP_AT_P3))
    results = run_cases([case], config(tmp_path, repeats=3, jobs=3, timeout_s=20))
    assert sorted(r["repeat"] for r in results) == [1, 2, 3]
    assert all(r["status"] == "answered" for r in results)
    # Each agent was pointed at its own run's server, on its own port.
    servers = {
        json.loads(
            (
                tmp_path / "out" / "polish" / f"r{n}" / "session" / "session.json"
            ).read_text()
        )["server"]
        for n in (1, 2, 3)
    }
    assert len(servers) == 3 and "http://127.0.0.1:8001" not in servers
    assert discovery.read_discovery_file()["url"] == "http://127.0.0.1:8001"


def test_repeats_skips_parked_and_scores_unkeyed_invalid(
    home, case, tmp_path, monkeypatch
):
    monkeypatch.setenv("EVAL_FAKE_ANSWER", json.dumps(STOP_AT_P3))
    case.data["key"] = {"status": "parked: odd image"}
    assert run_cases([case], config(tmp_path / "parked", timeout_s=20)) == []
    case.data["key"] = {"status": "TODO"}
    (result,) = run_cases([case], config(tmp_path / "todo", timeout_s=20))
    assert result["scores"][0]["result"] == "invalid"
    assert result["scores"][0]["details"] == {"error": "no key yet"}
    case.data["key"] = {"stop_after": "p2"}
    cfg = config(tmp_path, timeout_s=20)
    cfg.repeats = 2
    results = run_cases([case], cfg)
    assert [(r["repeat"], r["scores"][0]["result"]) for r in results] == [
        (1, "late"),
        (2, "late"),
    ]


def test_cli_run_and_report(home, case, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("EVAL_FAKE_ANSWER", json.dumps(STOP_AT_P3))
    monkeypatch.setattr(
        "fibsem.ai.evals.core.runner.server_command",
        lambda: [sys.executable, FAKES, "server"],
    )
    monkeypatch.setattr(
        "fibsem.ai.evals.core.runner.agent_command",
        lambda: [sys.executable, FAKES, "agent"],
    )
    out = tmp_path / "out"
    code = main(
        [
            "run",
            str(case.path.parent),
            "--out",
            str(out),
            "--repeats",
            "1",
            "--label",
            "Smoke",
        ]
    )
    assert code == 0
    assert "polish r1: answered, hit" in capsys.readouterr().out
    record = json.loads((out / "run.json").read_text())
    assert (record["label"], record["cases"]) == ("Smoke", ["polish"])
    result = json.loads((out / "polish" / "r1" / "result.json").read_text())
    assert result["key_hash"] == runlog.key_hash(case)
    assert (out / "report.md").is_file()
    assert main(["report", str(out)]) == 0


def test_a_draft_with_no_key_runs_only_with_drafts(
    home, case, tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("EVAL_FAKE_ANSWER", json.dumps(STOP_AT_P3))
    monkeypatch.setattr(
        "fibsem.ai.evals.core.runner.server_command",
        lambda: [sys.executable, FAKES, "server"],
    )
    monkeypatch.setattr(
        "fibsem.ai.evals.core.runner.agent_command",
        lambda: [sys.executable, FAKES, "agent"],
    )
    data = yaml.safe_load((case.path / "case.yaml").read_text())
    data.update(status="draft", key={"status": "todo"})
    (case.path / "case.yaml").write_text(yaml.safe_dump(data))
    common = [str(case.path.parent), "--repeats", "1"]
    assert main(["run", *common, "--out", str(tmp_path / "a")]) == 0
    assert not (tmp_path / "a" / "polish" / "r1" / "result.json").exists()
    assert main(["run", *common, "--drafts", "--out", str(tmp_path / "b")]) == 0
    assert "polish r1: answered, invalid" in capsys.readouterr().out


def test_a_file_shared_from_another_case_is_linked_in(case, tmp_path):
    shared = case.path.parent / "fm" / "experiment" / "stack.ome.tiff"
    shared.parent.mkdir(parents=True)
    shared.write_bytes(b"stack")
    case.data["inputs"] = {"fm_stack": "../fm/experiment/stack.ome.tiff"}
    experiment = tmp_path / "exp"
    placed = link_inputs(case, experiment)
    assert "stack.ome.tiff" in placed and "iter/p1.tif" in placed
    assert (experiment / "stack.ome.tiff").read_bytes() == b"stack"
    assert "- stack.ome.tiff" in task_text(case, placed)


def test_a_case_can_raise_its_own_budget(case, tmp_path):
    from fibsem.ai.evals.core.runner import case_budget

    config = RunConfig(out=tmp_path / "out", budget_usd=1.0)
    assert case_budget(case, config) == 1.0
    case.data["budget_usd"] = 2.0
    assert case_budget(case, config) == 2.0


def test_a_stopped_parallel_run_starts_no_more(case, tmp_path, monkeypatch):
    started = []

    def run(case, repeat, config):
        started.append(repeat)
        raise KeyboardInterrupt

    monkeypatch.setattr("fibsem.ai.evals.core.runner.run_case", run)
    with pytest.raises(KeyboardInterrupt):
        run_cases([case], config(tmp_path, repeats=8, jobs=2))
    assert len(started) < 8


def test_a_run_records_what_it_ran_with(home, case, tmp_path, monkeypatch):
    monkeypatch.setenv("EVAL_FAKE_ANSWER", json.dumps(STOP_AT_P3))
    result = run_case(case, 1, config(tmp_path, timeout_s=20))
    version = result["version"]
    assert version["fibsem"] and len(version["skills"]) == 12
    out = tmp_path / "out"
    assert "Ran with:" in visual.compare_table([out])
    assert "(MIXED)" not in visual.compare_table([out])


def test_a_run_keeps_the_commit_its_batch_launched_with(
    home, case, tmp_path, monkeypatch
):
    monkeypatch.setenv("EVAL_FAKE_ANSWER", json.dumps(STOP_AT_P3))
    launch = {"commit": "launched", "changed": []}
    result = run_case(case, 1, config(tmp_path, timeout_s=20, version=launch))
    version = result["version"]
    assert version["commit"] == "launched" and len(version["skills"]) == 12
    # The checkout here is at another commit, so the run says where it moved.
    assert version["moved"]["commit"] != "launched"


def test_a_run_says_moved_only_when_the_checkout_changed():
    launch = {"commit": "a", "changed": [], "skills": "s1"}
    same = runner.stamped(launch, {"commit": "a", "changed": [], "skills": "s2"})
    assert same == {"commit": "a", "changed": [], "skills": "s2"}
    moved = runner.stamped(launch, {"commit": "b", "changed": ["x.py"]})
    assert moved["commit"] == "a" and moved["changed"] == []
    assert moved["moved"] == {"commit": "b", "changed": ["x.py"]}
    assert runner.stamped(None, {"commit": "b"}) == {"commit": "b"}


def test_the_skills_hash_reads_only_the_agent_folders(tmp_path):
    claude = tmp_path / ".claude"
    (claude / "skills" / "a").mkdir(parents=True)
    (claude / "skills" / "a" / "SKILL.md").write_text("a skill")
    before = runner._digest(claude, sources.AGENT_FOLDERS)
    (claude / "worktrees" / "w").mkdir(parents=True)
    (claude / "worktrees" / "w" / "big.bin").write_bytes(b"x" * 1024)
    (claude / "settings.local.json").write_text("{}")
    assert runner._digest(claude, sources.AGENT_FOLDERS) == before
    (claude / "agents").mkdir()
    (claude / "agents" / "b.md").write_text("an agent")
    assert runner._digest(claude, sources.AGENT_FOLDERS) != before


def test_running_a_folder_again_keeps_finished_runs(home, case, tmp_path, monkeypatch):
    monkeypatch.setenv("EVAL_FAKE_ANSWER", json.dumps(STOP_AT_P3))
    first = run_cases([case], config(tmp_path, timeout_s=20, repeats=2))
    assert len(first) == 2
    stopped = tmp_path / "out" / "polish" / "r2"
    (stopped / "result.json").unlink()  # as if stopped part way
    again = run_cases([case], config(tmp_path, timeout_s=20, repeats=2))
    assert [r["repeat"] for r in again] == [2]
    assert (tmp_path / "out" / "polish" / "r2.stopped" / "work").is_dir()
    assert len(report.load_results(tmp_path / "out")) == 2


def test_the_grid_squares_task_says_how_pitch_is_measured(tmp_path):
    folder = tmp_path / "finding"
    folder.mkdir()
    data = {"id": "finding", "task": "grid-squares-static", "brief": "Find squares."}
    (folder / "case.yaml").write_text(yaml.safe_dump(data))
    assert "along a grid bar" in task_text(load_case(folder), [])


def test_a_live_run_ends_when_the_turn_ends_not_at_the_first_answer(tmp_path):
    log = tmp_path / "agent.log"
    assert not runner._turn_ended(log)
    log.write_text("21:43 Wrote answer.json\n")
    assert not runner._turn_ended(log)
    log.write_text(
        "21:44 Turn ended: error_max_turns, 41 steps, $1.93 so far.\n"
        "21:45 Wrote answer.json\n"
    )
    assert not runner._turn_ended(log)
    log.write_text(
        "21:44 Turn ended: error_max_turns, 41 steps, $1.93 so far.\n"
        "21:46 Wrote answer.json\n"
        "21:47 Turn ended: success, 30 steps, $0.81 ($2.75 so far).\n"
    )
    assert runner._turn_ended(log)


def _transcript(path: Path, *entries) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(e) for e in entries))
    return path


def test_a_model_call_that_failed_for_good_is_read_from_the_transcript(tmp_path):
    said = {
        "type": "assistant",
        "message": {"content": [{"type": "text", "text": "ok"}]},
    }
    failed = {
        "type": "assistant",
        "isApiErrorMessage": True,
        "message": {"content": [{"type": "text", "text": "API Error: 429 rate limit"}]},
    }
    path = tmp_path / "t.jsonl"
    assert runner.last_api_error(_transcript(path, said)) is None
    # a subagent's failed call is its own; the run's agent may carry on
    assert (
        runner.last_api_error(_transcript(path, {**failed, "isSidechain": True}))
        is None
    )
    assert runner.last_api_error(_transcript(path, said, failed)) == (
        "API Error: 429 rate limit"
    )
    assert runner.last_api_error(tmp_path / "missing.jsonl") is None


def test_a_run_the_model_could_not_answer_is_not_scored(case):
    scores = runner.run_scores(case, {}, {"status": runner.API_ERROR})
    assert scores and {s.result for s in scores} == {"invalid"}
    assert all(s.details["api_error"] for s in scores)


def test_a_run_that_hit_an_api_error_runs_again(case, tmp_path, monkeypatch):
    tries = []

    def run(case, repeat, config):
        folder = runner.run_dir(config, case, repeat)
        folder.mkdir(parents=True)
        tries.append(folder)
        status = runner.API_ERROR if len(tries) == 1 else "answered"
        return {"case": case.id, "repeat": repeat, "status": status}

    monkeypatch.setattr(runner, "run_case", run)
    monkeypatch.setattr(runner, "API_WAIT_S", 0)
    results = run_cases([case], config(tmp_path))
    assert [r["status"] for r in results] == ["answered"]
    assert len(tries) == 2
    assert (tmp_path / "out" / "polish" / "r1.api-error").is_dir()
