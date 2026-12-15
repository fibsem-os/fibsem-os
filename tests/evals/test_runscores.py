"""Scoring a real run after it: a session's review list opened from disk and
answered with no agent or App Server."""

import json
import os
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from fibsem.ai.agent import manager
from fibsem.ai.evals.core import folders, labruns, runscores
from fibsem.ai.evals.core.serve import build_app
from fibsem.applications.autolamella.structures import (
    AutoLamellaTaskProtocol,
    Experiment,
)
from fibsem.structures.settings import MicroscopeState
from fibsem.workflows.grids import GridRecord
from fibsem.workflows.status import TaskState, TaskStatus

T0 = datetime(2026, 12, 10, 9, 0, tzinfo=timezone.utc)
SESSION = "abc123"


def _run(task_type, start_min, minutes=5):
    start = T0 + timedelta(minutes=start_min)
    return TaskState(
        name=task_type.title(),
        task_type=task_type,
        start_timestamp=start,
        end_timestamp=start + timedelta(minutes=minutes),
        status=TaskStatus.Completed,
    )


@pytest.fixture
def experiment_dir(tmp_path):
    exp = Experiment(path=tmp_path, name="hydra-1")
    (tmp_path / "hydra-1").mkdir()
    exp.task_protocol = AutoLamellaTaskProtocol()
    grid = GridRecord(name="Grid-01")
    grid.task_history.append(_run("SCREEN_GRID", 0, 20))
    exp.add_grid(grid)
    for name, history in [
        ("site-01", [labruns.SETUP, "MILL_ROUGH", "MILL_POLISHING"]),
        ("site-02", [labruns.SETUP, "MILL_ROUGH"]),
        ("never", []),
    ]:
        exp.add_new_lamella(
            microscope_state=MicroscopeState(),
            task_config=exp.task_protocol.task_config,
            name=name,
            grid_id=grid.id,
        )
        for n, task_type in enumerate(history):
            exp.positions[-1].task_history.append(_run(task_type, 30 + 10 * n))
    exp.save()
    folder = tmp_path / "hydra-1"
    (folder / "site-02").mkdir(exist_ok=True)
    (folder / "site-02" / "ref_final_ib.tif").write_bytes(b"not read here")
    return folder


def _site(exp_dir, name):
    exp = Experiment.load(exp_dir / "experiment.yaml")
    return next(s for s in exp.positions if s.name == name)


@pytest.fixture
def sessions_root(tmp_path, experiment_dir):
    root = tmp_path / "sessions"
    folder = root / f"2026-12-10-090000-{SESSION}"
    agent = folder / "agent"
    agent.mkdir(parents=True)
    (folder / "session.json").write_text(
        json.dumps(
            {
                "session_id": SESSION,
                "playbook": {"name": "autolamella"},
                "goal": "Make lamellae on Grid-01.",
                "runs": [
                    {
                        "pid": os.getpid(),
                        "started": (T0 - timedelta(minutes=1)).isoformat(),
                        "ended": (T0 + timedelta(hours=2)).isoformat(),
                    }
                ],
            }
        )
    )
    (agent / "experiment.json").write_text(
        json.dumps({"session_id": SESSION, "path": str(experiment_dir)})
    )
    one = _site(experiment_dir, "site-01")
    lines = [
        {
            "op": "add",
            "id": "r1",
            "level": "done",
            "title": "site-01 polished to 180 nm",
            "text": "",
            "about": "site-01",
            "images": [],
            "facts": [],
            "options": ["Accept", "Reject"],
            "score": "milling-polishing",
            "item_id": one.id,
            "item_name": "site-01",
        },
        {
            "op": "add",
            "id": "r2",
            "level": "check",
            "title": "A question",
            "text": "",
            "about": "",
            "images": [],
            "facts": [],
            "options": ["Accept", "Reject"],
        },
    ]
    (agent / f"review-{SESSION}.jsonl").write_text(
        "".join(json.dumps(line) + "\n" for line in lines)
    )
    return root


def test_lists_and_opens_a_session_with_what_is_due(sessions_root):
    sessions = runscores.Sessions(home=sessions_root)
    (listed,) = sessions.list()
    assert (listed["id"], listed["running"], listed["to_score"]) == (
        SESSION,
        False,
        1,
    )
    opened = sessions.open(SESSION)
    assert [i["id"] for i in opened["items"]] == ["r1", "r2"]
    assert opened["counts"]["scores"]["milling-polishing"]["open"] == 1
    # Every site whose Setup ran is due its outcome, polished or not; one
    # never set up is not.
    missing = {(m["kind"], m["name"]): m["images"] for m in opened["missing"]}
    assert set(missing) >= {
        ("site-outcome", "site-01"),
        ("site-outcome", "site-02"),
        ("site-placement", "site-01"),
    }
    assert ("site-outcome", "never") not in missing
    # Lamellae only, as the Agent page counts them: a grid is never due a pick.
    assert ("grid-selection", "Grid-01") not in missing
    assert missing[("site-outcome", "site-02")] == ["site-02/ref_final_ib.tif"]


def test_answers_and_adds_are_kept_in_the_session_list(sessions_root):
    sessions = runscores.Sessions(home=sessions_root)
    answered = sessions.answer(SESSION, "r1", "Reject", "too thick")
    assert answered["answer"]["by"] == runscores.AFTER
    added = sessions.add(SESSION, "site-outcome", "Site 02", "Accept")
    assert (added["item_name"], added["answer"]["choice"]) == ("site-02", "Accept")
    assert added["images"] == ["site-02/ref_final_ib.tif"]
    # A pick is filed under its grid, as the agent files one.
    picked = sessions.add(SESSION, "grid-selection", "site-01", "Accept")
    assert (picked["about"], picked["item_name"]) == ("Grid-01", "site-01")
    # Read back from disk as the Agent page and import-run read it.
    opened = runscores.Sessions(home=sessions_root).open(SESSION)
    tally = opened["counts"]["scores"]
    assert tally["milling-polishing"]["failed"] == 1
    assert tally["site-outcome"]["passed"] == 1
    assert "site-02" not in tally["site-outcome"]["missing"]
    lines = labruns.session_lines(sessions_root / f"2026-12-10-090000-{SESSION}")
    outcomes = labruns.outcomes(labruns.replay(lines))
    assert [o["outcome"] for o in outcomes.values()] == ["good"]


def test_refuses_what_it_cannot_score(sessions_root):
    sessions = runscores.Sessions(home=sessions_root)
    with pytest.raises(runscores.ScoreRefused) as refused:
        sessions.add(SESSION, "site-outcome", "never", "Accept")
    assert refused.value.status == 404
    with pytest.raises(runscores.ScoreRefused) as refused:
        sessions.answer(SESSION, "r1", "Maybe")
    assert refused.value.status == 422
    record = sessions_root / f"2026-12-10-090000-{SESSION}" / "session.json"
    data = json.loads(record.read_text())
    del data["runs"][0]["ended"]
    record.write_text(json.dumps(data))
    with pytest.raises(runscores.ScoreRefused) as refused:
        sessions.answer(SESSION, "r1", "Accept")
    assert refused.value.status == 409


def test_score_routes_and_pictures(sessions_root, experiment_dir, monkeypatch):
    monkeypatch.setenv(manager.SESSIONS_ENV, str(sessions_root))
    client = TestClient(build_app(None))
    assert client.get("/app/experiment/files").status_code == 404
    listed = client.get("/evals/score/sessions").json()
    assert [s["id"] for s in listed["sessions"]] == [SESSION]
    assert client.get(f"/evals/score/sessions/{SESSION}").status_code == 200
    # Opened, its experiment's files are read as the App Server serves them.
    names = [f["name"] for f in client.get("/app/experiment/files").json()["entries"]]
    assert "experiment.yaml" in names
    said = client.post(
        f"/evals/score/sessions/{SESSION}/items/r1/answer",
        json={"choice": "Accept"},
    )
    assert said.status_code == 200 and said.json()["state"] == "answered"
    added = client.post(
        f"/evals/score/sessions/{SESSION}/items",
        json={"kind": "site-outcome", "name": "site-01", "choice": "Reject"},
    )
    assert added.status_code == 200
    assert client.get("/evals/score/sessions/nope").status_code == 404


def test_reads_copied_sessions_and_experiments_from_the_folder_list(
    tmp_path, sessions_root, experiment_dir, monkeypatch
):
    link = sessions_root / f"2026-12-10-090000-{SESSION}" / "agent" / "experiment.json"
    link.write_text(
        json.dumps({"session_id": SESSION, "path": "D:\\AutoLamella\\hydra-1"})
    )
    home = tmp_path / "home-sessions"
    assert runscores.Sessions(home=home).list() == []
    # The copied sessions folder listed: the session shows, its experiment not found.
    listed = [sessions_root]
    sessions = runscores.Sessions(lambda: listed, home=home)
    assert sessions.roots() == [home, sessions_root]
    assert sessions.open(SESSION)["experiment"]["path"] is None
    # The copied experiments folder listed too: found by its folder's name.
    listed.append(experiment_dir.parent)
    opened = sessions.open(SESSION)
    assert opened["experiment"]["path"] == str(experiment_dir)
    assert any(m["kind"] == "site-outcome" for m in opened["missing"])
    # The Folders panel says what each folder holds.
    monkeypatch.setenv(manager.SESSIONS_ENV, str(home))
    for folder in listed:
        folders.add(folder)
    rows = TestClient(build_app(None)).get("/evals/folders").json()["folders"]
    assert [(r["sessions"], r["experiments"]) for r in rows] == [(1, 0), (0, 1)]


def test_reads_the_sessions_an_agent_hub_ran_on_this_computer(tmp_path, sessions_root):
    home = tmp_path / "home-sessions"
    sessions = runscores.Sessions(home=home, hub=sessions_root)
    assert sessions.roots() == [home, sessions_root]
    assert [row["id"] for row in sessions.list()] == [SESSION]
