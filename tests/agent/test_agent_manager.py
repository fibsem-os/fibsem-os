"""The agent manager against a stand-in ``fibsem-agent`` (``stand_in.py``):
real processes and real session folders, no model."""

import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

import pytest

from fibsem.ai.agent import manager
from fibsem.ai.agent.manager import (
    MANAGED,
    RECORD,
    AgentRunning,
    AgentSessionManager,
    SessionFolder,
    SessionRunning,
    read_json,
)
from fibsem.util.process import process_started

ROOT = Path(__file__).resolve().parents[2]
STAND_IN = Path(__file__).with_name("stand_in.py")


class Clock:
    def __init__(self) -> None:
        self.now = time.time()

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def make(tmp_path):
    """A manager over *tmp_path*'s sessions, whose agents follow *plan*."""
    made = []

    def make(plan="wait", reachable=lambda microscope: True, **kwargs):
        env = {
            "STAND_IN_ROOT": str(tmp_path),
            "STAND_IN_PLAN": plan,
            "PYTHONPATH": str(ROOT),
        }
        kwargs.setdefault("env_for", lambda microscope: env)
        made.append(
            AgentSessionManager(
                root=tmp_path,
                command=[sys.executable, str(STAND_IN)],
                reachable=reachable,
                end_wait_s=kwargs.pop("end_wait_s", 5.0),
                **kwargs,
            )
        )
        return made[-1], env

    yield make
    for each in made:
        for agent in list(each._agents.values()):
            if agent.process is not None and agent.process.poll() is None:
                agent.process.kill()
                agent.process.wait(10)


def until(test, manager_=None, timeout=20.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if manager_ is not None:
            manager_.poll()
        if test():
            return
        time.sleep(0.05)
    raise AssertionError("timed out")


def start(mgr, env, microscope="arctis-1", **kwargs):
    return mgr.start(
        microscope, str(uuid.uuid4()), ["--files", "/w"], env=env, **kwargs
    )


def runs(agent):
    return read_json(agent.folder / RECORD).get("runs", [])


def test_a_new_session_has_its_own_folder_with_its_record(make):
    mgr, env = make("0")
    agent = start(mgr, env, goal="mill 01")
    until(lambda: agent.state == "ended", mgr)

    assert agent.folder.name.endswith(agent.session_id)
    record = read_json(agent.folder / RECORD)
    assert record["session_id"] == agent.session_id
    assert record["goal"] == "mill 01"
    assert record["args"] == ["--files", "/w"]
    assert runs(agent)[0]["exit_code"] == 0
    managed = read_json(agent.folder / MANAGED)
    assert managed["microscope"] == "arctis-1"
    assert managed["args"] == ["--files", "/w"]
    assert "STAND_IN_PLAN" not in (agent.folder / MANAGED).read_text(), (
        "the environment (the token) is never written down"
    )


@pytest.mark.parametrize(
    "plan, why",
    [("0", "stopped"), ("2", "its budget is spent"), ("fatal", "can't answer")],
)
def test_an_agent_that_ends_for_good_is_not_restarted(make, plan, why):
    told = []
    mgr, env = make(plan, gave_up=lambda *a: told.append(a))
    agent = start(mgr, env)
    until(lambda: agent.state == "ended", mgr)
    assert why in agent.ended
    assert len(runs(agent)) == 1
    assert told == [], "an end it reported itself is its own record's"


def test_an_agent_whose_app_went_away_resumes_the_same_session_once_it_answers(make):
    answers = {"arctis-1": False}
    mgr, env = make("1,wait", reachable=lambda microscope: answers[microscope])
    agent = start(mgr, env, goal="mill 01")
    until(lambda: agent.state == "waiting", mgr)
    mgr.poll()
    assert agent.state == "waiting", "not while the app doesn't answer"

    answers["arctis-1"] = True
    until(lambda: len(runs(agent)) == 2, mgr)
    record = read_json(agent.folder / RECORD)
    assert record["args"] == ["--files", "/w"], "the same flags again"
    assert record["goal"] == "mill 01", "a resume keeps the first run's goal"
    assert manager.folders(agent.folder.parent) == [agent.folder], "one folder"
    assert agent.state == "running"


def test_restarts_after_the_app_went_away_are_three_an_hour(make):
    clock = Clock()
    mgr, env = make("1,1,1,1,wait", clock=clock)
    agent = start(mgr, env)
    until(lambda: agent.state == "ended", mgr)
    assert agent.ended == "restarts used up"
    assert len(runs(agent)) == 4


def test_a_restarted_agent_that_keeps_running_has_its_restarts_forgotten(make):
    clock = Clock()
    mgr, env = make("1,1,1,wait", clock=clock)
    agent = start(mgr, env)
    until(lambda: len(runs(agent)) == 4 and agent.state == "running", mgr)
    assert not mgr._may_restart(agent, "app"), "three in the last hour"
    clock.now += manager.STABLE_S - 1
    mgr.poll()
    assert not mgr._may_restart(agent, "app"), "not yet: it may still fail"
    clock.now += 1
    mgr.poll()
    assert read_json(agent.folder / MANAGED)["restarts"] == []
    assert mgr._may_restart(agent, "app")


def test_a_restart_counts_as_working_only_after_the_agent_could_give_up():
    from fibsem.ai.agent.harness.settings import SERVER_WAIT_S

    assert manager.STABLE_S > SERVER_WAIT_S


def test_a_restart_budget_frees_up_after_an_hour(tmp_path):
    clock = Clock()
    mgr = AgentSessionManager(root=tmp_path, clock=clock)
    agent = manager.Agent("arctis-1", "abc", tmp_path / "x")
    old = clock.now - manager.HOUR_S - 1
    manager.write_json(
        agent.folder / MANAGED,
        {
            "restarts": [{"at": old, "kind": "app"}] * 3
            + [{"at": clock.now, "kind": "crash"}]
        },
    )
    assert mgr._may_restart(agent, "app"), "three, but over an hour ago"
    assert not mgr._may_restart(agent, "crash")


def test_a_crash_is_resumed_once_an_hour(make):
    told = []
    mgr, env = make(
        "crash,crash,wait", gave_up=lambda microscope, sid: told.append(microscope)
    )
    agent = start(mgr, env)
    until(lambda: agent.state == "ended", mgr)
    assert agent.ended == "restarts used up"
    assert told == ["arctis-1"], "told once its restarts are used up"
    assert len(runs(agent)) == 2
    assert "exit_code" not in runs(agent)[1], "a crash records nothing"


def test_what_an_agent_printed_before_it_died_is_kept(make):
    # A refusal before fibsem-agent opens its log is only on its console.
    mgr, env = make("refuse,refuse")
    agent = start(mgr, env)
    until(lambda: agent.state == "ended", mgr)
    assert agent.ended == "restarts used up"
    said = (agent.folder / manager.OUTPUT).read_text()
    assert said.count("The lab-x playbook isn't on this PC.") == 2
    output = read_json(agent.folder / MANAGED)["output"]
    assert output == "The lab-x playbook isn't on this PC."


def test_one_agent_per_microscope(make):
    mgr, env = make("wait")
    start(mgr, env)
    with pytest.raises(AgentRunning):
        start(mgr, env)
    other = start(mgr, env, microscope="arctis-2")
    assert other.state == "running"


def test_end_stops_the_agent_with_its_stop_file(make):
    mgr, env = make("wait")
    agent = start(mgr, env)
    until(lambda: len(runs(agent)) == 1)
    mgr.end("arctis-1")
    assert agent.state == "ended"
    assert agent.ended == "ended by the operator"
    assert runs(agent)[0]["exit_code"] == 0, "it stopped itself"
    assert start(mgr, env).state == "running", "the microscope is free again"


def test_an_agent_that_does_not_stop_is_killed(make):
    mgr, env = make("ignore", end_wait_s=0.5)
    agent = start(mgr, env)
    until(lambda: len(runs(agent)) == 1)
    mgr.end("arctis-1")
    assert agent.ended == "killed: it didn't stop"
    assert agent.process.poll() is not None


def test_agents_outlive_their_manager_and_a_new_one_takes_them_back(make):
    first, env = make("wait")
    agent = start(first, env)
    until(lambda: len(runs(agent)) == 1)

    second, _ = make("wait")
    taken = second.agent("arctis-1")
    assert taken is not None and taken.session_id == agent.session_id
    second.poll()
    assert taken.state == "running"
    # Here the first manager is this process: reap its child as the system
    # would once it has gone.
    threading.Thread(target=agent.process.wait, daemon=True).start()
    second.end("arctis-1")
    assert taken.ended == "ended by the operator"
    until(lambda: agent.process.poll() is not None)


def test_a_new_manager_resumes_an_agent_that_lost_its_app_while_none_ran(make):
    first, env = make("1,wait")
    agent = start(first, env)
    until(lambda: agent.process.poll() is not None)

    second, _ = make("1,wait")
    taken = second.agent("arctis-1")
    until(lambda: len(runs(taken)) == 2, second)
    assert taken.state == "running"


def test_an_agent_left_by_a_gateway_closed_on_purpose_waits_for_resume(make):
    first, env = make("1,wait")
    agent = start(first, env)
    until(lambda: agent.process.poll() is not None)
    first.left()

    second, _ = make("1,wait")
    taken = second.agent("arctis-1")
    second.poll()
    assert taken.state == "ended"
    assert taken.ended == "did not finish (the gateway closed)"
    assert len(runs(taken)) == 1, "never resumed by itself"
    assert read_json(agent.folder / MANAGED)["ended"] == taken.ended


def test_an_agent_quiet_too_long_before_the_gateway_started_waits_for_resume(make):
    first, env = make("1,wait")
    agent = start(first, env)
    until(lambda: agent.process.poll() is not None)

    later = Clock()
    later.now += manager.RESUME_YOUNG_S + 60
    second, _ = make("1,wait", clock=later)
    taken = second.agent("arctis-1")
    second.poll()
    assert taken.state == "ended"
    assert taken.ended.startswith("did not finish (last heard 16 min")
    assert len(runs(taken)) == 1


def test_an_agent_still_running_when_its_gateway_comes_back_carries_on(make):
    first, env = make("wait")
    agent = start(first, env)
    until(lambda: len(runs(agent)) == 1)
    first.left()

    second, _ = make("wait")
    taken = second.agent("arctis-1")
    second.poll()
    assert taken.state == "running"
    assert "left" not in read_json(agent.folder / MANAGED)
    threading.Thread(target=agent.process.wait, daemon=True).start()
    second.end("arctis-1")
    until(lambda: agent.process.poll() is not None)


def test_a_note_joins_what_each_resume_is_given(make):
    seen = []
    mgr, env = make("1,wait", on_resume=lambda microscope, about: seen.append(about))
    agent = start(mgr, env, about={"level": "drive"})
    mgr.note("arctis-1", level_now="assist")
    until(lambda: len(runs(agent)) == 2, mgr)
    assert seen == [{"level": "drive", "level_now": "assist"}]


def test_an_automatic_resume_carries_the_run_on(make):
    mgr, env = make("1,wait")
    spawned = []
    spawn = mgr._spawn
    mgr._spawn = lambda args, *rest: spawned.append(args) or spawn(args, *rest)
    agent = start(mgr, env)
    until(lambda: len(runs(agent)) == 2, mgr)
    assert "--carry-on" not in spawned[0]
    assert spawned[1][-3:] == ["--resume", agent.session_id, "--carry-on"]


def test_an_ended_session_is_not_taken_back(make):
    first, env = make("0")
    agent = start(first, env)
    until(lambda: agent.state == "ended", first)
    second, _ = make()
    assert second.agent("arctis-1") is None


def test_the_last_session_is_the_newest_run_in_the_same_folder(tmp_path):
    work, other = tmp_path / "work", tmp_path / "other"
    assert manager.last_session(work, tmp_path) is None
    for session_id, cwd, started in [
        ("first", work, 1000.0),
        ("elsewhere", other, 2000.0),
        ("second", work, 3000.0),
    ]:
        folder = tmp_path / manager.folder_name(session_id, started)
        manager.write_json(folder / RECORD, {"session_id": session_id, "cwd": str(cwd)})
    assert manager.last_session(work, tmp_path) == "second"
    assert manager.last_session(other, tmp_path) == "elsewhere"


def test_a_resume_keeps_the_sessions_playbook_and_its_skills(tmp_path):
    about = {"cwd": "/w", "playbook": "autolamella", "playbook_hash": "h1"}
    session = SessionFolder.open("abc", about, tmp_path)
    kept = {
        "name": "autolamella-lead",
        "hash": "h2",
        "chosen_by": "the agent",
        "skills": [{"skill": "screen-grids", "state": "done", "summary": "ok"}],
    }
    session.keep_playbook({"playbook": kept})
    session.end(0, "stopped")

    again = SessionFolder.open("abc", {**about, "playbook": "default"}, tmp_path)
    record = again.record()
    assert record["playbook"] == kept
    assert record["playbook_hash"] == "h1", "the launch's hash isn't written either"


def test_a_session_folder_records_each_run_and_how_it_ended(tmp_path):
    session = SessionFolder.open("abc", {"cwd": "/w", "goal": "mill 01"}, tmp_path)
    session.end(
        1, "the app could not be watched", spent_usd=0.5, turns=3, tokens={"output": 9}
    )
    (session.folder / manager.STOP).touch()
    again = SessionFolder.open("abc", {"cwd": "/w", "goal": None}, tmp_path)

    assert again.folder == session.folder
    assert not again.stop_requested(), "an old stop is not for this run"
    record = again.record()
    assert record["goal"] == "mill 01"
    first, second = record["runs"]
    assert first["exit_code"] == 1 and first["spent_usd"] == 0.5 and first["turns"] == 3
    assert first["tokens"] == {"output": 9}
    assert "ended" not in second


def test_a_session_runs_in_one_process_at_a_time(tmp_path):
    session = SessionFolder.open("abc", {}, tmp_path)
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        record = session.record()
        record["runs"][-1]["pid"] = other.pid
        record["runs"][-1]["pid_started"] = process_started(other.pid)
        manager.write_json(session.folder / RECORD, record)
        with pytest.raises(SessionRunning, match="already running"):
            SessionFolder.open("abc", {}, tmp_path)
        assert session.record() == record, "the running one's record is left alone"
    finally:
        other.kill()
        other.wait(10)
    # Its process gone without an end (a crash): the session runs again.
    assert len(SessionFolder.open("abc", {}, tmp_path).record()["runs"]) == 2


def test_runs_starting_together_open_the_record_one_at_a_time(tmp_path):
    session = SessionFolder.open("abc", {}, tmp_path)
    session.end(0, "stopped")
    lock = session.folder / manager.OPENING
    lock.touch()
    with pytest.raises(SessionRunning, match="is starting"):
        with manager._opening(session.folder, wait_s=0.2):
            pass
    assert lock.exists(), "the holder's lock is left alone"
    # One left by a process that died holding it is taken over.
    old = time.time() - manager.OPENING_STALE_S - 1
    os.utime(lock, (old, old))
    assert len(SessionFolder.open("abc", {}, tmp_path).record()["runs"]) == 2
    assert not lock.exists()


def test_a_session_folder_keeps_the_instrument_and_experiment_it_works_on(tmp_path):
    session = SessionFolder.open("abc", {}, root=tmp_path)
    session.keep_where(
        {"instrument_id": "i-1", "instrument_serial": "SN-1", "experiment_id": "exp-1"}
    )
    # A report the server names no experiment in does not forget the last one.
    session.keep_where({"instrument_serial": "SN-1"})
    record = session.record()
    assert record["instrument_id"] == "i-1"
    assert record["instrument_serial"] == "SN-1"
    assert record["experiment_id"] == "exp-1"
    session.keep_where({"experiment_id": "exp-2"})
    assert session.record()["experiment_id"] == "exp-2"


def test_a_bare_resume_finds_the_last_session_that_worked_in_its_own_folder(tmp_path):
    own = manager.session_folder("own", tmp_path)
    SessionFolder.open("own", {"cwd": str(own / manager.WORK)}, tmp_path, own)
    work = tmp_path / "w"
    later = SessionFolder.open("later", {"cwd": str(work)}, tmp_path)
    assert manager.session_folder("own", tmp_path) == own
    assert later.folder.parent == tmp_path
    assert manager.last_session(None, tmp_path) == "own"
    assert manager.last_session(work, tmp_path) == "later"


def test_resume_carries_an_ended_session_on_in_its_own_folder(make, tmp_path):
    mgr, env = make("0,wait")
    agent = start(mgr, env, about={"who": "operator"})
    until(lambda: agent.state == "ended", mgr)
    again = mgr.resume(
        "arctis-1", agent.session_id, ["--files", "/w"], env=env, about={"level": "x"}
    )
    assert again.folder == agent.folder
    until(lambda: len(read_json(agent.folder / RECORD).get("runs", [])) == 2)
    managed = read_json(agent.folder / MANAGED)
    assert managed["args"] == ["--files", "/w"]
    assert managed["about"] == {"level": "x"}
    assert "ended" not in managed and managed["restarts"] == []
    assert mgr.agent("arctis-1").state == "running"
    mgr.end("arctis-1")


def test_resume_takes_on_a_session_no_manager_started(make, tmp_path):
    mgr, env = make("wait")
    SessionFolder.open("by-hand", {"cwd": "/w"}, tmp_path).end(0, "stopped")
    assert mgr.folder("by-hand") is not None
    agent = mgr.resume("arctis-1", "by-hand", [], env=env)
    until(lambda: len(read_json(agent.folder / RECORD).get("runs", [])) == 2)
    assert read_json(agent.folder / MANAGED)["microscope"] == "arctis-1"
    mgr.end("arctis-1")


def test_resume_is_refused_for_an_unknown_session_or_a_running_agent(make):
    mgr, env = make("wait")
    with pytest.raises(FileNotFoundError):
        mgr.resume("arctis-1", "nowhere", [], env=env)
    agent = start(mgr, env)
    with pytest.raises(AgentRunning):
        mgr.resume("arctis-1", agent.session_id, [], env=env)
    until(lambda: len(runs(agent)) == 1)
    mgr.end("arctis-1")


def test_on_windows_the_agent_gets_a_hidden_console_not_none(monkeypatch):
    """With no console (DETACHED_PROCESS), the Claude CLI the agent starts
    would open a console window of its own."""
    import subprocess

    monkeypatch.setattr(manager.sys, "platform", "win32")
    for name, value in (
        ("CREATE_NEW_PROCESS_GROUP", 0x200),
        ("CREATE_NO_WINDOW", 0x8000000),
        ("DETACHED_PROCESS", 0x8),
    ):
        monkeypatch.setattr(subprocess, name, value, raising=False)
    flags = manager._detached()["creationflags"]
    assert flags & 0x8000000 and flags & 0x200
    assert not flags & 0x8


def test_an_agent_keeps_its_session_where_its_manager_looks(tmp_path, monkeypatch):
    # A manager with its own sessions folder (the Hub's): the agent it starts
    # reads the stop file and writes its record there, not in the default.
    seen = {}

    class Started:
        pid = 1

        def poll(self):
            return None

    def popen(command, **kwargs):
        seen.update(kwargs["env"])
        return Started()

    monkeypatch.setattr(manager.subprocess, "Popen", popen)
    root = tmp_path / "hub" / "sessions"
    mgr = AgentSessionManager(root=root, command=["fibsem-agent"])
    mgr.start("arctis-1", str(uuid.uuid4()), [], env={})
    assert seen[manager.SESSIONS_ENV] == str(root)
    monkeypatch.setenv(manager.SESSIONS_ENV, str(root))
    assert manager.sessions_dir() == root
    assert manager.session_folder("abc").parent == root
    monkeypatch.delenv(manager.SESSIONS_ENV)
    assert manager.sessions_dir() != root
