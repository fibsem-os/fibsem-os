"""Persistent agents on the Hub: one agent by name over many sessions, woken
by name, carrying its notes from one session to the next and never its old
conversation; and the Hub agent's reads of the instruments and the history."""

import pytest
from fastapi.testclient import TestClient

from fibsem.acting import ActorKind
from fibsem.ai.agent.manager import find_folder
from fibsem.gateway.gateway import GatewayRefused
from fibsem.hub import agents as hub_agents
from fibsem.hub.ask import ASK_EVERY_S, Asking, build_ask_router
from fibsem.hub.persistent import (
    NOTES,
    PersistentAgents,
    brief,
    build_persistent_router,
)
from fibsem.hub.server import build_hub_app
from fibsem.workflows.actions import NOTE, note_record
from tests.hub.test_hub_agents_no_instrument import (  # noqa: F401 - the fixture
    HUB_URL,
    OPERATOR,
    _started,
    made,
)


@pytest.fixture
def lasting(made, tmp_path):
    clock = {"now": 1_000_000.0}
    made.persistent = PersistentAgents(
        made.agents,
        made.history,
        tmp_path / "persistent.json",
        clock=lambda: clock["now"],
    )
    made.clock = clock
    return made


def _goal(run):
    return run["args"][run["args"].index("--goal") + 1]


def _notes_of(made, session_id):
    return find_folder(session_id, made.root) / "work" / NOTES


def test_a_first_wake_starts_a_hub_agent_session_with_its_brief(lasting):
    lasting.persistent.make("Hub", "Oversee the lab.", "pat", budget_usd=5)
    assert lasting.persistent.get("Hub")["state"] is None
    woke = lasting.persistent.wake(
        "Hub", "morning summary", "pat", sender="the schedule Morning"
    )
    assert woke["how"] == "fresh"
    run = _started(lasting)
    args = run["args"]
    assert args[args.index("--playbook") + 1] == hub_agents.HUB_PLAYBOOK
    assert args[args.index("--max-budget-usd") + 1] == "5"
    goal = _goal(run)
    assert "You are Hub" in goal and "Oversee the lab." in goal
    assert "Woken now because: morning summary (from the schedule Morning)" in goal
    assert "last session" not in goal
    about = lasting.persistent.get("Hub")
    assert about["state"] == "running" and about["session_id"] == woke["session_id"]
    said = [e["what"] for e in lasting.history.read(10)["events"]]
    assert "Made the persistent agent Hub" in said


def test_a_wake_while_it_runs_tells_the_running_session(lasting):
    lasting.persistent.make("Hub", "Oversee the lab.", "pat")
    first = lasting.persistent.wake("Hub", None, "pat")
    _started(lasting)
    again = lasting.persistent.wake(
        "Hub", "the Hydra went quiet", "pat", sender="the event gateway quiet"
    )
    assert again == {**first, "how": "told"}
    host = lasting.agents.servers.get(first["session_id"]).state.host
    (line,) = [e for e in host.buffer.events_since(0)["events"] if e["kind"] == "note"]
    # Said as from its sender, never as the operator.
    assert line["actor"] == "script"
    assert line["payload"]["text"] == "the Hydra went quiet"
    assert line["payload"]["sender"] == "the event gateway quiet"
    assert line["payload"]["to"] == "agent"
    lasting.persistent.wake("Hub", "a question", "sam")
    said = [e["payload"].get("sender") for e in host.buffer.events_since(0)["events"]]
    assert "the Hub, for sam" in said
    assert len(lasting.runs()) == 1


def test_a_young_session_that_ended_is_carried_on(lasting):
    lasting.persistent.make("Hub", "Oversee the lab.", "pat")
    first = lasting.persistent.wake("Hub", None, "pat")["session_id"]
    _started(lasting)
    lasting.agents.end(first, "pat")
    lasting.clock["now"] += 3600
    woke = lasting.persistent.wake("Hub", "a question", "sam")
    assert woke == {"name": "Hub", "session_id": first, "how": "resumed"}
    run = _started(lasting, 2)
    assert run["args"][run["args"].index("--resume") + 1] == first


def test_an_old_session_gives_way_to_a_fresh_one_with_its_notes(lasting):
    lasting.persistent.make("Hub", "Oversee the lab.", "pat", fresh_hours=24)
    first = lasting.persistent.wake("Hub", None, "pat")["session_id"]
    _started(lasting)
    _notes_of(lasting, first).write_text("- Grid 3 still to polish\n")
    lasting.agents.end(first, "pat")
    lasting.clock["now"] += 25 * 3600
    woke = lasting.persistent.wake("Hub", "morning summary", "schedule")
    assert woke["how"] == "fresh" and woke["session_id"] != first
    goal = _goal(_started(lasting, 2))
    assert f"Your last session was {first}" in goal
    assert "carried over from your last session" in goal
    # In the new folder before the agent starts: the notes, and only them.
    fresh = _notes_of(lasting, woke["session_id"])
    assert fresh.read_text() == "- Grid 3 still to polish\n"
    assert lasting.persistent.get("Hub")["sessions"] == 2


def test_an_old_session_at_work_is_never_cut_short(lasting):
    lasting.persistent.make("Hub", "Oversee the lab.", "pat")
    first = lasting.persistent.wake("Hub", None, "pat")["session_id"]
    _started(lasting)
    lasting.clock["now"] += 48 * 3600
    # Not waiting on a person: it is told, and carries on.
    assert lasting.persistent.wake("Hub", "x", "pat")["how"] == "told"
    assert len(lasting.runs()) == 1
    # Waiting on a person: it ends, and a fresh one starts.
    lasting.agents.servers.get(first).state.host.add_message("Anything?", waits=True)
    woke = lasting.persistent.wake("Hub", "y", "pat")
    assert woke["how"] == "fresh" and woke["session_id"] != first
    _started(lasting, 2)


def test_people_read_and_change_the_notes(lasting):
    lasting.persistent.make("Hub", "Oversee the lab.", "pat")
    with pytest.raises(GatewayRefused) as refused:
        lasting.persistent.set_notes("Hub", "x", "pat")
    assert refused.value.error_type == "no_session"
    assert lasting.persistent.notes("Hub")["notes"] == ""
    session_id = lasting.persistent.wake("Hub", None, "pat")["session_id"]
    _started(lasting)
    lasting.persistent.set_notes("Hub", "- Watch the Hydra's focus\n", "sam")
    assert _notes_of(lasting, session_id).read_text() == "- Watch the Hydra's focus\n"
    assert lasting.persistent.notes("Hub")["notes"] == "- Watch the Hydra's focus\n"


def test_names_goals_and_doubles_are_checked(lasting):
    make = lasting.persistent.make
    for name, goal, error in [
        ("", "g", "bad_name"),
        ("../etc", "g", "bad_name"),
        ("Hub", "", "bad_goal"),
        ("Hub", "g" * 3000, "bad_goal"),
    ]:
        with pytest.raises(GatewayRefused) as refused:
            make(name, goal, "pat")
        assert refused.value.error_type == error
    with pytest.raises(GatewayRefused) as refused:
        make("Hub", "g", "pat", fresh_hours=0)
    assert refused.value.error_type == "bad_fresh_hours"
    make("Hub", "g", "pat")
    with pytest.raises(GatewayRefused) as refused:
        make("Hub", "g", "pat")
    assert refused.value.error_type == "agent_exists"
    with pytest.raises(GatewayRefused) as refused:
        lasting.persistent.wake("Nobody", None, "pat")
    assert refused.value.error_type == "no_agent"
    assert lasting.persistent.remove("Hub", "pat") == {"removed": "Hub"}
    assert lasting.persistent.list() == {"agents": []}


def test_the_brief_stays_inside_a_goals_limit():
    from fibsem.api.report import MAX_GOAL

    long = brief("A" * 40, "g" * 2000, "s" * 36, "w" * 500, True)
    assert len(long) < MAX_GOAL


def test_the_routes_make_wake_and_change_notes(lasting):
    app = build_hub_app(lasting.hub, lasting.auth, agents=lasting.agents)
    app.include_router(build_persistent_router(lasting.persistent, lasting.auth))
    client = TestClient(app)
    assert client.get("/hub/persistent").status_code == 401
    made = client.post(
        "/hub/persistent", json={"name": "Hub", "goal": "Oversee."}, headers=OPERATOR
    )
    assert made.status_code == 200 and made.json()["name"] == "Hub"
    woke = client.post(
        "/hub/persistent/Hub/wake", json={"why": "hello"}, headers=OPERATOR
    )
    assert woke.status_code == 200 and woke.json()["how"] == "fresh"
    _started(lasting)
    put = client.put(
        "/hub/persistent/Hub/notes", json={"notes": "- one\n"}, headers=OPERATOR
    )
    assert put.status_code == 200
    got = client.get("/hub/persistent/Hub/notes", headers=OPERATOR).json()
    assert got["notes"] == "- one\n"
    missing = client.post("/hub/persistent/Nobody/wake", headers=OPERATOR)
    assert missing.status_code == 404
    assert missing.json()["detail"]["error_type"] == "no_agent"


def test_the_hub_agent_reads_the_instruments_and_the_history(lasting):
    client = TestClient(
        build_hub_app(
            lasting.hub, lasting.auth, agents=lasting.agents, history=lasting.history
        )
    )
    lasting.hub.add("Hydra", "http://127.0.0.1:9")
    lasting.persistent.make("Hub", "Oversee the lab.", "pat")
    lasting.persistent.wake("Hub", None, "pat")
    seen = _started(lasting)
    assert seen["hub_url"] == HUB_URL
    agent = {"Authorization": f"Bearer {seen['token']}"}
    (row,) = client.get("/hub/agent-instruments", headers=agent).json()["instruments"]
    assert row["name"] == "Hydra"
    # How it is, never how it is reached.
    assert "url" not in row and "ssh" not in row and "tunnel" not in row
    events = client.get("/hub/agent-history?limit=5", headers=agent).json()["events"]
    assert any(e["what"] == "Made the persistent agent Hub" for e in events)
    assert client.get("/hub/agent-instruments", headers=OPERATOR).status_code == 401
    assert client.get("/hub/agent-history").status_code == 401


def test_the_shipped_hub_agent_playbook_reads_the_hub_and_nothing_else():
    from fibsem.ai.agent import harness, playbooks

    checkout = harness.find_checkout(None)
    hub = playbooks.load(hub_agents.HUB_PLAYBOOK, checkout, harness.EFFORTS)
    assert hub.instrument == "none" and hub.mcp == ["hub"]


def test_a_start_with_no_instrument_runs_plain_unless_it_asks_for_the_hub_agent(
    lasting,
):
    lasting.agents.start(None, "fibsem-agent", "One", "watch", "pat")
    args = _started(lasting)["args"]
    assert args[args.index("--playbook") + 1] == hub_agents.PLAYBOOK


def test_the_watch_says_a_sent_line_as_from_its_sender_and_it_wakes_the_agent():
    from fibsem.ai.agent import watch as watch_mod
    from fibsem.ai.agent.wake_lines import ALWAYS

    lines = []
    event = {
        "seq": 1,
        "kind": "note",
        "actor": "script",
        "payload": {"text": "morning summary", "to": "agent", "sender": "the schedule"},
    }
    watch_mod._print_events([event], 0, lines.append)
    (line,) = lines
    assert line.kind == watch_mod.SENT and line.kind in ALWAYS
    assert line.startswith("FROM the schedule: morning summary")
    assert "not the operator's word" in line and not line.message_ids
    # The same note with no sender is nobody's message: no line.
    lines.clear()
    del event["payload"]["sender"]
    watch_mod._print_events([event], 0, lines.append)
    assert lines == []


def test_hub_events_wake_an_agent_made_to_hear_them_but_never_its_own(lasting):
    lasting.persistent.make("Hub", "Oversee the lab.", "pat", events=True)
    lasting.persistent.make("Quiet", "Something else.", "pat")
    assert lasting.persistent.get("Hub")["events"] is True
    lasting.persistent.heard("Hydra-2's gateway isn't answering. 5 min.")
    run = _started(lasting)
    assert "Hydra-2's gateway isn't answering" in _goal(run)
    assert "(from the Hub's events)" in _goal(run)
    own = lasting.persistent.get("Hub")["session_id"]
    lasting.persistent.heard("The agent is waiting on you.", own)
    host = lasting.agents.servers.get(own).state.host
    assert [
        e for e in host.buffer.events_since(0)["events"] if e["kind"] == "note"
    ] == []
    assert len(lasting.runs()) == 1
    assert lasting.persistent.get("Quiet")["state"] is None


def test_an_agent_asks_another_a_question_and_reads_its_answer(lasting):
    app = build_hub_app(lasting.hub, lasting.auth, agents=lasting.agents)
    asking = Asking(
        lasting.agents,
        lasting.persistent.tell,
        lasting.history,
        lasting.persistent.name_of,
        clock=lambda: lasting.clock["now"],
    )
    app.include_router(build_ask_router(asking, lasting.agents.caller))
    client = TestClient(app)
    lasting.persistent.make("Hub", "Oversee the lab.", "pat")
    hub = lasting.persistent.wake("Hub", None, "pat")["session_id"]
    asker = {"Authorization": f"Bearer {_started(lasting)['token']}"}
    other = lasting.agents.start(None, "", "Read the papers", "watch", "sam")
    other_id = other["session_id"]
    plain = {"Authorization": f"Bearer {_started(lasting, 2)['token']}"}
    url = f"/hub/agent-sessions/{other_id}"

    # Questions only.
    told = client.post(f"{url}/ask", json={"question": "Stop now."}, headers=asker)
    assert told.json()["detail"]["error_type"] == "not_a_question"
    asked = client.post(f"{url}/ask", json={"question": "How far?"}, headers=asker)
    assert asked.status_code == 200
    host = lasting.agents.servers.get(other_id).state.host
    (line,) = [e for e in host.buffer.events_since(0)["events"] if e["kind"] == NOTE]
    assert line["payload"]["sender"] == "the agent Hub"
    assert line["payload"]["text"].startswith("How far?")
    assert line["actor"] == "script"
    assert client.get(f"{url}/answer", headers=asker).json()["answers"] == []
    host.record(
        NOTE,
        note_record("Halfway.", to="operator", reply_to=line["payload"]["id"]),
        actor=ActorKind.agent.value,
    )
    assert client.get(f"{url}/answer", headers=asker).json()["answers"] == ["Halfway."]
    # One question to the same agent every 30 min.
    again = client.post(f"{url}/ask", json={"question": "And now?"}, headers=asker)
    assert again.status_code == 429
    lasting.clock["now"] += ASK_EVERY_S
    assert (
        client.post(f"{url}/ask", json={"question": "And now?"}, headers=asker)
    ).status_code == 200
    # Not its own session; not a session that isn't here; not without hub.
    assert (
        client.post(
            f"/hub/agent-sessions/{hub}/ask", json={"question": "Me?"}, headers=asker
        )
    ).status_code == 422
    assert (
        client.post(
            "/hub/agent-sessions/nope/ask", json={"question": "You?"}, headers=asker
        )
    ).status_code == 409
    assert (
        client.post(
            f"/hub/agent-sessions/{hub}/ask", json={"question": "Hi?"}, headers=plain
        )
    ).status_code == 403


def test_a_running_agent_is_kept_as_it_runs_and_carries_on_as_itself(lasting):
    plain = lasting.agents.start(None, "", "Read the papers", "watch", "sam", 3)
    session_id = plain["session_id"]
    _started(lasting)
    kept = lasting.persistent.make("Reader", "", "pat", session_id=session_id)
    assert kept["session_id"] == session_id and kept["state"] == "running"
    assert kept["goal"] == "Read the papers" and kept["playbook"] == "plain"
    assert kept["budget_usd"] == 3
    host = lasting.agents.servers.get(session_id).state.host
    (told,) = [e for e in host.buffer.events_since(0)["events"] if e["kind"] == NOTE]
    assert "You are now kept as Reader" in told["payload"]["text"]
    # Its fresh session runs its own playbook, with no Hub reads in its brief.
    lasting.agents.end(session_id, "pat")
    lasting.clock["now"] += 25 * 3600
    assert lasting.persistent.wake("Reader", "a new paper", "sam")["how"] == "fresh"
    run = _started(lasting, 2)
    assert run["args"][run["args"].index("--playbook") + 1] == "plain"
    assert "hub tools" not in _goal(run) and "Read the papers" in _goal(run)


def test_only_a_running_agent_with_no_instrument_is_kept(lasting):
    with pytest.raises(GatewayRefused) as refused:
        lasting.persistent.make("Ghost", "", "pat", session_id="nope")
    assert refused.value.error_type == "not_running"


def test_the_hubs_events_are_turned_on_and_off(lasting):
    client = TestClient(build_hub_app(lasting.hub, lasting.auth, agents=lasting.agents))
    client.app.include_router(build_persistent_router(lasting.persistent, lasting.auth))
    lasting.persistent.make("Hub", "Oversee the lab.", "pat")
    on = client.put("/hub/persistent/Hub", json={"events": True}, headers=OPERATOR)
    assert on.status_code == 200 and on.json()["events"] is True
    off = client.put("/hub/persistent/Hub", json={"events": False}, headers=OPERATOR)
    assert off.json()["events"] is False
