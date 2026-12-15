"""The agent's review list: ``/app/agent/review``, and the operator's answer."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile
from fastapi import FastAPI
from fastapi.testclient import TestClient

from fibsem.ai.agent import playbooks, sources
from fibsem.ai.agent.files import session_folder
from fibsem.server import AuthConfig
from fibsem.server.access.levels import AgentLevel
from fibsem.server.agent.operator import build_operator_router
from fibsem.server.agent.review import (
    ADDED,
    CLOSED,
    ReviewStore,
    build_agent_review_router,
    reached_in,
    resolve_review_item,
)
from fibsem.server.agent.session import build_agent_session_router

# The kinds the shipped AutoLamella playbook scores.
SCORE_KINDS = playbooks.load("autolamella", sources.find_root()).scores
OPERATOR = "operator-token-for-tests"


class FakeAgent:
    """What the answer route uses of the operator's agent: where the
    experiment is, and the message it puts on the record."""

    def __init__(self, path):
        self.path = path
        self.messages = []
        self.reached = {}
        run = SimpleNamespace(
            task_id="t-polish-1", name="Polishing", task_type="MILL_POLISHING"
        )
        setup = SimpleNamespace(
            task_id="t-setup-1", name="Setup", task_type="SELECT_MILLING_POSITION"
        )
        self.experiment = SimpleNamespace(
            positions=[
                SimpleNamespace(
                    id="id-01", name="Lamella 01", task_history=[setup, run]
                ),
                SimpleNamespace(id="id-02", name="Lamella 02", task_history=[]),
            ]
        )
        self.since = []

    def experiment_path(self):
        return self.path

    def message(self, text, evidence=None):
        self.messages.append((text, evidence))
        return f"m{len(self.messages)}"


@pytest.fixture
def server(tmp_path):
    recorded = []
    experiment = tmp_path / "grid-1"
    (experiment / "lamella-01").mkdir(parents=True)
    tifffile.imwrite(
        experiment / "lamella-01" / "polish.tif", np.zeros((8, 12), np.uint8)
    )
    app = FastAPI()
    app.state.auth = AuthConfig.generate(level=AgentLevel.WATCH)
    app.state.auth.operator_token = OPERATOR
    fake = FakeAgent(str(experiment))

    def emit(kind, payload, actor=None):
        recorded.append((kind, payload, actor))

    app.include_router(build_agent_session_router(lambda kind, data: None))
    app.include_router(
        build_agent_review_router(
            lambda: str(experiment),
            emit,
            reached=lambda since, kinds: fake.since.append(since) or fake.reached,
            resolve=lambda item, task, task_types: resolve_review_item(
                fake.experiment, item, task, task_types
            ),
            kinds=lambda: SCORE_KINDS,
        )
    )
    app.include_router(build_operator_router(fake))
    agent = TestClient(app, headers={"Authorization": f"Bearer {app.state.auth.token}"})
    operator = TestClient(app, headers={"Authorization": f"Bearer {OPERATOR}"})
    agent.post("/app/agent/session", json={"session_id": "s1"})
    return agent, operator, recorded, experiment, fake


def add(client, **body):
    return client.post("/app/agent/review", json=body)


def test_the_agent_adds_finished_work_checks_and_waits_beside_the_plan(server):
    agent, operator, recorded, experiment, _ = server
    done = add(agent, title="Rough mill done", about="Lamella 01").json()
    check = add(
        agent,
        title="Polished to 290 nm",
        level="check",
        about="Lamella 01",
        images=["lamella-01/polish.tif"],
        facts=[{"label": "Thickness", "value": "290 nm (target 300 ± 20)"}],
    ).json()
    wait = add(
        agent,
        title="Keep site 3 or move it 1 µm in?",
        level="wait",
        about="Lamella 03",
        options=["Keep it", "Move 1 µm in"],
    ).json()
    assert [done["id"], check["id"], wait["id"]] == ["r1", "r2", "r3"]
    assert [done["state"], check["state"], wait["state"]] == [
        "done",
        "to_check",
        "waiting",
    ]
    assert check["options"] == ["Accept", "Reject"]
    assert wait["options"] == ["Keep it", "Move 1 µm in"]
    # The operator reads it all; the agent a slice.
    listed = operator.get("/app/agent/review").json()
    assert [i["id"] for i in listed["items"]] == ["r1", "r2", "r3"]
    assert listed["counts"] == {
        "waiting": 1,
        "to_check": 1,
        "rejected": 0,
        "all": 3,
        "scores": {},
        "by_score": {
            "grid": {"passed": 0, "failed": 0, "open": 0},
            "site": {"passed": 0, "failed": 0, "open": 0},
            "milling": {"passed": 0, "failed": 0, "open": 0},
        },
    }
    waiting = agent.get("/app/agent/review", params={"show": "waiting"}).json()
    assert [i["id"] for i in waiting["items"]] == ["r3"]
    about = agent.get("/app/agent/review", params={"about": "lamella 01"}).json()
    assert [i["id"] for i in about["items"]] == ["r1", "r2"]
    kept = session_folder("s1") / "review-s1.jsonl"
    assert not (experiment / "agent").exists()
    assert [json.loads(line)["op"] for line in kept.read_text().splitlines()] == [
        "add",
        "add",
        "add",
    ]
    assert [(k, p["id"], a) for k, p, a in recorded] == [
        (ADDED, "r1", "agent"),
        (ADDED, "r2", "agent"),
        (ADDED, "r3", "agent"),
    ]


def test_what_an_item_takes_is_checked(server):
    agent, operator, *_ = server
    assert add(agent, title="").status_code == 422
    assert add(agent, title="x", level="maybe").status_code == 422
    assert add(agent, title="x", images=["../outside.png"]).status_code == 422
    assert add(agent, title="x", images=["/abs.png"]).status_code == 422
    assert add(agent, title="x", options=["Only one"]).status_code == 422
    # The operator answers items; adding them is the agent's.
    assert add(operator, title="x").status_code == 403


def test_the_operators_answer_reaches_the_agent_as_a_message_with_its_marks(
    server,
):
    agent, operator, _, experiment, fake = server
    add(
        agent,
        title="Polished to 290 nm",
        level="check",
        images=["lamella-01/polish.tif"],
    )
    answer = operator.post(
        "/app/agent/review/r1/answer",
        json={
            "choice": "Reject",
            "note": "Curtaining at the lower right.",
            "evidence": {
                "image": "lamella-01/polish.tif",
                "marks": {
                    "areas": [
                        {"x": 2, "y": 2, "width": 4, "height": 3, "verdict": "bad"}
                    ]
                },
            },
        },
    )
    assert answer.status_code == 200, answer.text
    item = answer.json()
    assert item["state"] == "answered"
    assert item["told"] is True
    assert item["answer"]["choice"] == "Reject"
    assert item["answer"]["evidence"]
    text, evidence = fake.messages[0]
    assert (
        text == 'Review r1 "Polished to 290 nm": Reject. Curtaining at the lower right.'
    )
    assert evidence["evidence_id"] == item["answer"]["evidence"]
    assert operator.get("/app/agent/review").json()["counts"]["rejected"] == 1
    # The operator may change their answer: the new one counts, the one
    # before is kept, and the agent, told the first, is told of the change.
    again = operator.post("/app/agent/review/r1/answer", json={"choice": "Accept"})
    assert again.status_code == 200
    assert again.json()["answer"]["choice"] == "Accept"
    assert again.json()["earlier"][0]["choice"] == "Reject"
    assert again.json()["told"] is True
    assert fake.messages[-1][0] == (
        'Review r1 "Polished to 290 nm": changed to Accept (was Reject).'
    )
    assert operator.get("/app/agent/review").json()["counts"]["rejected"] == 0
    # The agent's token can't answer.
    add(agent, title="Thinned", level="check")
    refused = agent.post("/app/agent/review/r2/answer", json={"choice": "Accept"})
    assert refused.status_code == 403
    assert (
        operator.post(
            "/app/agent/review/r2/answer", json={"choice": "Maybe"}
        ).status_code
        == 422
    )


def test_the_agent_closes_an_item_it_no_longer_needs_answered(server):
    agent, operator, recorded, *_ = server
    add(agent, title="Keep site 3?", level="wait")
    closed = agent.post(
        "/app/agent/review/r1/close", json={"reason": "Answered in the chat."}
    ).json()
    assert closed["state"] == "closed"
    assert recorded[-1][0] == CLOSED
    assert operator.get("/app/agent/review").json()["counts"]["waiting"] == 0
    assert (
        agent.post("/app/agent/review/r1/close", json={"reason": "again"}).status_code
        == 409
    )
    # A closed item is no longer answered.
    late = operator.post("/app/agent/review/r1/answer", json={"choice": "Accept"})
    assert late.status_code == 409
    assert (
        agent.post("/app/agent/review/r9/close", json={"reason": "x"}).status_code
        == 404
    )


def test_a_restarted_app_reads_the_list_back(server, tmp_path):
    agent, operator, _, experiment, _ = server
    add(agent, title="Rough mill done")
    add(agent, title="Keep site 3?", level="wait")
    operator.post("/app/agent/review/r2/answer", json={"choice": "Accept"})
    store = ReviewStore(lambda: str(experiment))
    items = store.current("s1")
    assert [(i["id"], i.get("answer", {}).get("choice")) for i in items] == [
        ("r1", None),
        ("r2", "Accept"),
    ]


def test_accepting_done_work_with_nothing_to_add_is_not_told(server):
    agent, operator, _, _, fake = server
    add(agent, title="Rough mill done")
    add(agent, title="Thinned")
    quiet = operator.post("/app/agent/review/r1/answer", json={"choice": "Accept"})
    assert quiet.json()["state"] == "answered"
    assert quiet.json()["told"] is False
    assert fake.messages == []
    # A Reject, or an Accept with a note, still reaches the agent.
    told = operator.post(
        "/app/agent/review/r2/answer", json={"choice": "Accept", "note": "Nice."}
    )
    assert told.json()["told"] is True
    assert fake.messages[0][0] == 'Review r2 "Thinned": Accept. Nice.'


def test_scored_items_count_a_pass_or_a_fail_per_kind(server):
    agent, operator, recorded, *_ = server
    sites = add(
        agent, title="Site 1 on Grid 1", item_name="Lamella 01", score="grid-selection"
    ).json()
    assert sites["score"] == "grid-selection"
    assert sites["options"] == ["Accept", "Reject"]
    add(agent, title="Target found", item_name="Lamella 01", score="site-coincidence")
    add(agent, title="Target found", item_name="Lamella 02", score="site-coincidence")
    add(
        agent,
        title="Polished to 190 nm",
        item_name="Lamella 01",
        score="milling-polishing",
    )
    add(agent, title="Rough mill done", about="Lamella 01")
    assert recorded[0][1]["score"] == "grid-selection"
    operator.post("/app/agent/review/r1/answer", json={"choice": "Accept"})
    operator.post(
        "/app/agent/review/r2/answer",
        json={"choice": "Reject", "note": "The other cilium."},
    )
    operator.post("/app/agent/review/r3/answer", json={"choice": "Accept"})
    counts = agent.get("/app/agent/review").json()["counts"]
    assert counts["scores"] == {
        "grid-selection": {
            "passed": 1,
            "failed": 0,
            "open": 0,
            "after_help": 0,
            "missing": [],
            "closed": [],
        },
        "site-coincidence": {
            "passed": 1,
            "failed": 1,
            "open": 0,
            "after_help": 0,
            "missing": [],
            "closed": [],
        },
        "milling-polishing": {
            "passed": 0,
            "failed": 0,
            "open": 1,
            "after_help": 0,
            "missing": [],
            "closed": [],
        },
    }


def test_a_score_fails_where_any_of_its_parts_failed(server):
    agent, operator, _, _, fake = server
    fake.reached = {
        "milling-polishing": [{"item_id": "id-02", "item_name": "Lamella 02"}]
    }
    # Lamella 01: placement passed, coincidence failed; Lamella 02: placed,
    # its coincidence still to answer.
    add(agent, title="Placed", item_name="Lamella 01", score="site-placement")
    add(agent, title="Coincident", item_name="Lamella 01", score="site-coincidence")
    add(agent, title="Placed", item_name="Lamella 02", score="site-placement")
    add(agent, title="Coincident", item_name="Lamella 02", score="site-coincidence")
    # Grid 1: its squares and both its sites passed.
    add(agent, title="Squares", about="Grid 1", score="grid-squares")
    add(
        agent,
        title="Site 1",
        item_name="Lamella 01",
        about="Grid 1",
        score="grid-selection",
    )
    add(
        agent,
        title="Site 2",
        item_name="Lamella 02",
        about="Grid 1",
        score="grid-selection",
    )
    for n, choice in [(1, "Accept"), (2, "Reject"), (3, "Accept"), (5, "Accept")]:
        operator.post(f"/app/agent/review/r{n}/answer", json={"choice": choice})
    for n in (6, 7):
        operator.post(f"/app/agent/review/r{n}/answer", json={"choice": "Accept"})
    # A redo of the failed part passes, but the lamella's first answer stays.
    add(
        agent,
        title="Coincident again",
        item_name="Lamella 01",
        score="site-coincidence",
    )
    operator.post("/app/agent/review/r8/answer", json={"choice": "Accept"})
    counts = agent.get("/app/agent/review").json()["counts"]
    assert counts["by_score"] == {
        "grid": {"passed": 1, "failed": 0, "open": 0},
        "site": {"passed": 0, "failed": 1, "open": 1},
        # Lamella 02 polished with no item: missing, a fail.
        "milling": {"passed": 0, "failed": 1, "open": 0},
    }
    assert counts["scores"]["site-coincidence"]["after_help"] == 1


def test_a_changed_score_counts_its_new_answer(server):
    agent, operator, *_ = server
    add(agent, title="Target found", item_name="Lamella 01", score="site-coincidence")
    operator.post("/app/agent/review/r1/answer", json={"choice": "Reject"})
    operator.post("/app/agent/review/r1/answer", json={"choice": "Accept"})
    target = agent.get("/app/agent/review").json()["counts"]["scores"][
        "site-coincidence"
    ]
    assert (target["passed"], target["failed"]) == (1, 0)


def test_a_redo_after_a_reject_keeps_one_score_per_lamella(server):
    agent, operator, *_ = server
    add(agent, title="Target found", item_name="Lamella 01", score="site-coincidence")
    operator.post("/app/agent/review/r1/answer", json={"choice": "Reject"})
    # The agent tries again on the same lamella, with its own label.
    add(
        agent,
        title="Target found again",
        item_name="Lamella 01",
        about="L01 redo",
        score="site-coincidence",
    )
    operator.post("/app/agent/review/r2/answer", json={"choice": "Accept"})
    target = agent.get("/app/agent/review").json()["counts"]["scores"][
        "site-coincidence"
    ]
    assert (target["passed"], target["failed"], target["after_help"]) == (0, 1, 1)


def test_a_lamella_polished_with_no_scored_item_counts_as_a_fail(server):
    agent, operator, _, _, fake = server
    fake.reached = {
        "milling-polishing": [
            {"item_id": "id-01", "item_name": "Lamella 01"},
            {"item_id": "id-02", "item_name": "Lamella 02"},
        ]
    }
    add(
        agent,
        title="Polished to 190 nm",
        item_name="Lamella 01",
        score="milling-polishing",
    )
    operator.post("/app/agent/review/r1/answer", json={"choice": "Accept"})
    polishing = agent.get("/app/agent/review").json()["counts"]["scores"][
        "milling-polishing"
    ]
    assert polishing["passed"] == 1
    assert polishing["failed"] == 1
    assert polishing["missing"] == ["Lamella 02"]


def test_an_unscored_item_for_a_polish_with_no_scored_item_reminds_the_agent(server):
    agent, _, _, _, fake = server
    fake.reached = {
        "milling-polishing": [{"item_id": "id-01", "item_name": "Lamella 01"}],
        "site-outcome": [{"item_id": "id-01", "item_name": "Lamella 01"}],
    }
    said = add(agent, title="Polished to 190 nm", item_name="Lamella 01").json()
    assert "score milling-polishing" in said["reminder"]
    assert "score site-outcome" in said["reminder"]
    assert "Lamella 01" in said["reminder"]
    # Once one kind is filed, only the other is said.
    add(agent, title="Polished", item_name="Lamella 01", score="milling-polishing")
    said = add(agent, title="Pictures", item_name="Lamella 01").json()
    assert "site-outcome" in said["reminder"]
    assert "milling-polishing" not in said["reminder"]


def test_no_reminder_where_nothing_is_due(server):
    agent, _, _, _, fake = server
    fake.reached = {
        "milling-polishing": [{"item_id": "id-01", "item_name": "Lamella 01"}]
    }
    # Another lamella, an item with no lamella, and a scored item.
    assert "reminder" not in add(agent, title="x", item_name="Lamella 02").json()
    assert "reminder" not in add(agent, title="x", about="Lamella 01").json()
    scored = add(
        agent, title="x", item_name="Lamella 01", score="milling-polishing"
    ).json()
    assert "reminder" not in scored


def test_which_lamellae_reached_polishing_is_read_from_their_tasks():
    from types import SimpleNamespace as NS

    def run(task_type, status, at="2026-11-24T10:00:00+11:00"):
        return NS(task_type=task_type, status=NS(name=status), start_timestamp=at)

    positions = [
        NS(name="L1", task_history=[run("MILL_POLISHING", "Completed")]),
        NS(name="L2", task_history=[run("MILL_COINCIDENT", "Failed")]),
        NS(name="L3", task_history=[run("MILL_POLISHING", "InProgress")]),
        NS(name="L4", task_history=[run("MILL_ROUGH", "Completed")]),
        NS(name="L5", task_history=None),
        # Polished the day before: an earlier session's.
        NS(
            name="L6",
            task_history=[
                run("MILL_POLISHING", "Completed", "2026-11-23T10:00:00+11:00")
            ],
        ),
    ]
    since = "2026-11-24T09:00:00+11:00"

    def names_of(found, kind):
        return [r["item_name"] for r in found[kind]]

    def names(found):
        return names_of(found, "milling-polishing")

    assert names(reached_in(positions, SCORE_KINDS, since)) == ["L1"]
    assert names(reached_in(positions, SCORE_KINDS)) == ["L1", "L6"]
    # Polishing with the FM between passes is its own part.
    coincident = reached_in(positions, SCORE_KINDS, since)
    assert names_of(coincident, "milling-coincident") == ["L2"]
    # Each site picked in the session: any position but one run before it.
    setup = NS(name="L7", task_history=[run("SELECT_MILLING_POSITION", "Completed")])
    assert names_of(reached_in([setup], SCORE_KINDS, since), "site-placement") == ["L7"]
    picked = [
        r["item_name"]
        for r in reached_in(positions, SCORE_KINDS, since)["grid-selection"]
    ]
    assert picked == ["L1", "L2", "L3", "L4", "L5"]
    assert len(reached_in(positions, SCORE_KINDS)["grid-selection"]) == 6


def test_each_site_picked_is_scored_on_its_own_and_the_grid_for_coverage(server):
    agent, operator, _, _, fake = server
    fake.reached = {
        "grid-selection": [
            {"item_id": "id-01", "item_name": "Lamella 01"},
            {"item_id": "id-02", "item_name": "Lamella 02"},
        ]
    }
    # The grid's overview scores whether good squares were missed.
    grid = add(agent, title="Sites on Grid 1: 2 picked", score="grid-squares")
    assert grid.status_code == 422
    add(agent, title="Sites on Grid 1: 2 picked", about="Grid 1", score="grid-squares")
    add(agent, title="Site 1", item_name="Lamella 01", score="grid-selection")
    operator.post("/app/agent/review/r1/answer", json={"choice": "Reject"})
    operator.post("/app/agent/review/r2/answer", json={"choice": "Accept"})
    scores = agent.get("/app/agent/review").json()["counts"]["scores"]
    assert scores["grid-squares"]["failed"] == 1
    sites = scores["grid-selection"]
    assert (sites["passed"], sites["failed"], sites["missing"]) == (
        1,
        1,
        ["Lamella 02"],
    )


def test_missing_lamellae_are_counted_from_the_session_start(server):
    agent, _, _, _, fake = server
    agent.get("/app/agent/review")
    assert fake.since[-1] is not None


def test_a_scored_item_names_a_lamella_the_experiment_has(server):
    agent, _, recorded, *_ = server
    refused = add(
        agent, title="x", score="milling-polishing", item_name="Lamella 01 polish"
    )
    assert refused.status_code == 404
    assert refused.json()["detail"]["item_names"] == ["Lamella 01", "Lamella 02"]
    # The server fills in the ids, and the latest polishing run.
    added = add(
        agent, title="x", score="milling-polishing", item_name="Lamella 01"
    ).json()
    assert (added["item_id"], added["item_name"], added["about"]) == (
        "id-01",
        "Lamella 01",
        "Lamella 01",
    )
    assert (added["task_id"], added["task_name"]) == ("t-polish-1", "Polishing")
    assert recorded[-1][1]["item_id"] == "id-01"
    assert recorded[-1][1]["task_id"] == "t-polish-1"
    # A placement takes the lamella's Setup run.
    placed = add(
        agent, title="x", score="site-placement", item_name="Lamella 01"
    ).json()
    assert placed["task_id"] == "t-setup-1"
    # A site is scored on its own position, about free for the grid.
    site = add(
        agent, title="x", score="grid-selection", item_name="Lamella 02", about="Grid 1"
    )
    assert (site.json()["item_id"], site.json()["about"]) == ("id-02", "Grid 1")


def test_item_and_task_names_are_optional_but_checked(server):
    agent, *_ = server
    plain = add(agent, title="Rough mill done").json()
    assert "item_id" not in plain
    named = add(agent, title="Rough mill done", item_name="Lamella 02").json()
    assert named["item_id"] == "id-02" and "task_id" not in named
    task = add(agent, title="x", item_name="Lamella 01", task_name="polishing").json()
    assert task["task_id"] == "t-polish-1"
    wrong = add(agent, title="x", item_name="Lamella 01", task_name="Trench")
    assert wrong.status_code == 404
    assert wrong.json()["detail"]["task_names"] == ["Polishing", "Setup"]
    assert add(agent, title="x", task_name="Polishing").status_code == 422


def test_a_scored_item_the_agent_closed_unanswered_is_a_closed_fail(server):
    agent, _, _, _, fake = server
    fake.reached = {"polishing": [{"item_id": "id-01", "item_name": "Lamella 01"}]}
    add(agent, title="Polished", item_name="Lamella 01", score="milling-polishing")
    agent.post("/app/agent/review/r1/close", json={"reason": "Asked in the chat."})
    polishing = agent.get("/app/agent/review").json()["counts"]["scores"][
        "milling-polishing"
    ]
    assert polishing["failed"] == 1
    assert polishing["closed"] == ["Lamella 01"]
    assert polishing["missing"] == []


def test_an_answer_kept_when_the_agent_cannot_be_told(server, monkeypatch):
    agent, operator, _, _, fake = server
    add(agent, title="Thinned", level="check")

    def broken(text, evidence=None):
        raise RuntimeError("no agent")

    monkeypatch.setattr(fake, "message", broken)
    answer = operator.post(
        "/app/agent/review/r1/answer", json={"choice": "Reject", "note": "Too thick."}
    )
    assert answer.status_code == 200
    assert answer.json()["told"] is False
    assert answer.json()["state"] == "answered"


def test_a_list_that_cannot_be_saved_refuses_and_tells_nobody(
    server, tmp_path, monkeypatch
):
    agent, operator, _, _, fake = server
    add(agent, title="Thinned", level="check")
    blocker = tmp_path / "blocker"
    blocker.write_text("not a folder")
    monkeypatch.setattr(ReviewStore, "_file", lambda self, sid: blocker / "r.jsonl")
    refused = add(agent, title="Rough mill done")
    assert refused.status_code == 503
    assert refused.json()["detail"]["error_type"] == "not_saved"
    answer = operator.post(
        "/app/agent/review/r1/answer", json={"choice": "Reject", "note": "Too thick."}
    )
    assert answer.status_code == 503
    # Nothing held that the file doesn't have, and the agent wasn't told.
    assert fake.messages == []
    monkeypatch.undo()
    items = agent.get("/app/agent/review").json()["items"]
    assert [(i["id"], i["state"]) for i in items] == [("r1", "to_check")]


def test_a_scored_item_names_what_it_scores_and_keeps_accept_or_reject(server):
    agent, *_ = server
    assert add(agent, title="x", score="speed", about="L1").status_code == 422
    # The lamella it scores goes in item_name; the grid in about.
    assert (
        add(agent, title="x", score="site-coincidence", about="L1").status_code == 422
    )
    assert add(agent, title="x", score="grid-selection").status_code == 422
    assert (
        add(
            agent,
            title="x",
            score="site-coincidence",
            item_name="Lamella 01",
            options=["Good", "Bad"],
        ).status_code
        == 422
    )


def test_several_items_are_added_in_one_call_in_order(server):
    agent, operator, recorded, *_ = server
    added = add(
        agent,
        items=[
            {"title": "Site 1 placed", "about": "Lamella 01"},
            {"title": "Keep site 2?", "level": "wait", "options": ["Keep", "Drop"]},
        ],
    )
    assert added.status_code == 200
    assert [(i["id"], i["state"]) for i in added.json()["items"]] == [
        ("r1", "done"),
        ("r2", "waiting"),
    ]
    listed = operator.get("/app/agent/review").json()["items"]
    assert [i["title"] for i in listed] == ["Site 1 placed", "Keep site 2?"]


def test_one_refused_item_adds_none_of_them(server):
    agent, operator, *_ = server
    refused = add(agent, items=[{"title": "Fine"}, {"title": "x", "level": "later"}])
    assert refused.status_code == 422
    assert refused.json()["detail"]["message"].startswith("Item 2: level")
    # Fields beside items, an empty list or an entry that is not an item.
    assert add(agent, title="x", items=[{"title": "y"}]).status_code == 422
    assert add(agent, items=[]).status_code == 422
    assert add(agent, items=[{"titel": "y"}]).status_code == 422
    assert operator.get("/app/agent/review").json()["items"] == []


def test_review_add_with_its_optional_fields_left_out_sends_none_of_them():
    """The MCP server hands a left-out optional argument over as None; sent as
    null, ReviewAddBody (level: str = "done") refused the call."""
    from fibsem.api.catalog import CATALOG, route_call

    spec = next(s for s in CATALOG if s.name == "review_add")
    left_out = {name: None for name in spec.optional if name != "title"}
    method, path, body = route_call(spec, {"title": "Sites", **left_out})
    assert (method, path, body) == ("POST", "/app/agent/review", {"title": "Sites"})


def test_an_items_pictures_carry_the_agents_marks(server):
    agent, operator, _, experiment, _ = server
    from fibsem.imaging.marks import save_drawn

    drawn = experiment / "lamella-01" / "drawn" / "polish.png"
    drawn.parent.mkdir()
    picked = {"points": [{"x": 3, "y": 4, "label": "site"}]}
    save_drawn(
        np.zeros((8, 12, 3), np.uint8),
        str(drawn),
        source=str(experiment / "lamella-01" / "polish.tif"),
        marks=picked,
    )
    tifffile.imwrite(
        experiment / "lamella-01" / "after.tif", np.zeros((8, 12), np.uint8)
    )
    item = add(
        agent,
        title="Polished to 290 nm",
        images=[
            {
                "image": "lamella-01/after.tif",
                "marks": {"areas": [{"x": 1, "y": 1, "width": 4, "height": 3}]},
            },
            {"image": "lamella-01/drawn/polish.png"},
            "lamella-01/after.tif",
        ],
    )
    assert item.status_code == 200, item.text
    item = item.json()
    # A drawn picture shows the image it was drawn on, with the marks drawn there.
    assert item["images"] == ["lamella-01/after.tif", "lamella-01/polish.tif"]
    assert item["marks"]["lamella-01/polish.tif"]["points"][0]["label"] == "site"
    assert item["marks"]["lamella-01/after.tif"]["areas"][0]["width"] == 4
    assert "evidence" not in item
    listed = operator.get("/app/agent/review").json()["items"][0]
    assert listed["marks"] == item["marks"]
    # Marks on a plain image are kept as evidence, a drawn picture the item
    # cites: the list's file holds no marks of its own.
    file = session_folder("s1") / "review-s1.jsonl"
    kept = [json.loads(line) for line in file.read_text().splitlines()]
    cited = kept[0]["images"][0]
    assert "marks" not in kept[0]
    assert cited.startswith("lamella-01/drawn/after") and cited.endswith(".png")
    assert (experiment / cited).is_file()
    bad = add(
        agent,
        title="x",
        images=[{"image": "lamella-01/after.tif", "marks": {"areas": [{"x": 1}]}}],
    )
    assert bad.status_code == 422
    assert add(agent, title="x", images=[{"image": "../out.tif"}]).status_code == 422


def test_review_add_takes_no_evidence_argument():
    from fibsem.api.catalog import CATALOG

    spec = next(s for s in CATALOG if s.name == "review_add")
    assert not spec.takes_evidence


def test_the_kinds_scored_are_the_apps(server, tmp_path):
    agent, *_ = server
    listed = agent.get("/app/agent/review").json()["kinds"]
    assert [k["name"] for k in listed] == [k.name for k in SCORE_KINDS]
    assert listed[0] == {
        "name": "grid-squares",
        "score": "grid",
        "part": "squares",
        "label": "Squares",
        "on_fail": (
            "Mark the good squares it missed, and say which squares it called wrong."
        ),
        "per_grid": True,
        "grid_in_about": False,
    }
    # A session whose playbook scores nothing takes no score.
    app = FastAPI()
    app.state.auth = AuthConfig.generate(level=AgentLevel.WATCH)
    app.include_router(build_agent_session_router(lambda kind, data: None))
    app.include_router(build_agent_review_router(lambda: str(tmp_path)))
    plain = TestClient(app, headers={"Authorization": f"Bearer {app.state.auth.token}"})
    plain.post("/app/agent/session", json={"session_id": "s2"})
    refused = add(plain, title="x", score="milling-polishing", item_name="Lamella 01")
    assert refused.status_code == 422
    assert "scores nothing" in refused.text
    assert plain.get("/app/agent/review").json()["kinds"] == []
    # The kinds are the running session's playbook's.
    app.state.auth.agent_session["playbook"] = {"name": "autolamella"}
    listed = plain.get("/app/agent/review").json()["kinds"]
    assert [k["name"] for k in listed] == [k.name for k in SCORE_KINDS]
