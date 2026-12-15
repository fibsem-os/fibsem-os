"""An agent with no instrument on the hub computer: its start, its own Agent
Server under the Hub, the limit, its end and resume, and being ended when the
Hub restarted."""

import json
import sys
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from fibsem.ai.agent.manager import (
    MANAGED,
    RECORD,
    AgentSessionManager,
    find_folder,
    folder_name,
    read_json,
    write_json,
)
from fibsem.gateway.gateway import GatewayRefused
from fibsem.hub import agent_settings
from fibsem.hub import agents as hub_agents
from fibsem.hub import sessions as hub_sessions
from fibsem.hub.agent_servers import AT
from fibsem.hub.agents import HubAgents
from fibsem.hub.history import HubHistory
from fibsem.hub.hub import Hub
from fibsem.hub.server import build_hub_app, hub_auth

OPERATOR = {"Authorization": "Bearer operator-token"}
HUB_URL = "http://127.0.0.1:8020"

# Stands in for fibsem-agent: writes its session's record (whole, as the real
# one does), says what it was started with (its arguments, its token), and runs
# until its stop file, or ends idle at its idle file, or to restart at its
# restart file. As the real one, it
# clears a stop left by an earlier run: else a resumed one stops at once.
AGENT = """
import glob, json, os, sys, time
from fibsem.util.process import process_started
args = sys.argv[1:]
flag = "--session-id" if "--session-id" in args else "--resume"
session_id = args[args.index(flag) + 1]
folder = glob.glob(os.path.join(os.environ["FIBSEM_AGENT_SESSIONS"], "*-" + session_id))[0]
def keep(record):
    path = os.path.join(folder, "session.json")
    with open(path + ".tmp", "w") as out:
        json.dump(record, out)
    os.replace(path + ".tmp", path)
stop = os.path.join(folder, "stop")
if os.path.exists(stop):
    os.remove(stop)
record = {"session_id": session_id, "goal": "Read the papers", "playbook": "plain",
          "runs": [{"pid": os.getpid(), "pid_started": process_started(os.getpid())}]}
keep(record)
with open(os.environ["SEEN"], "a") as out:
    out.write(json.dumps({"args": args, "token": os.environ.get("FIBSEM_HOST_TOKEN"),
                          "key": os.environ.get("ANTHROPIC_API_KEY")}) + "\\n")
idle = os.path.join(folder, "idle")
restart = os.path.join(folder, "restart")
while not any(os.path.exists(f) for f in (stop, idle, restart)):
    time.sleep(0.02)
if os.path.exists(restart):
    record["runs"][-1].update(ended=time.time(), exit_code=0, restart=True,
                              reason="restarted to be given more")
elif os.path.exists(idle):
    os.remove(idle)
    record["runs"][-1].update(ended=time.time(), exit_code=0, idle=True,
                              reason="it waited on a person for 120 min")
else:
    record["runs"][-1].update(ended=time.time(), exit_code=0, reason="stopped")
keep(record)
"""


def _wait(until, what, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not until():
        assert time.monotonic() < deadline, f"never: {what}"
        time.sleep(0.02)


@pytest.fixture
def made(tmp_path, monkeypatch):
    script = tmp_path / "agent.py"
    script.write_text(AGENT)
    seen = tmp_path / "seen.jsonl"
    monkeypatch.setenv("SEEN", str(seen))
    token_file = tmp_path / "operator-token.json"
    token_file.write_text('{"token": "operator-token"}')
    auth = hub_auth(token_file, tmp_path / "paired.json")
    history = HubHistory(tmp_path / "history.jsonl")
    root = tmp_path / "sessions"
    hub = Hub(file=tmp_path / "hub.yaml", tokens=tmp_path / "hub")

    def build():
        return HubAgents(
            hub,
            root=root,
            api_key=lambda: "key",
            history=history,
            auth=auth,
            url=lambda: HUB_URL,
            launch=lambda asked: agent_settings.launch(hub, asked),
            manager=AgentSessionManager(
                root=root,
                command=[sys.executable, str(script)],
                end_wait_s=10.0,
                env_for=lambda session_id: made.agents._env(session_id),
            ),
        )

    def runs():
        if not seen.is_file():
            return []
        return [json.loads(line) for line in seen.read_text().splitlines()]

    made = SimpleNamespace(
        auth=auth, history=history, hub=hub, root=root, build=build, runs=runs
    )
    made.agents = build()
    yield made
    made.agents.stop()


def _client(made):
    return TestClient(build_hub_app(made.hub, made.auth, agents=made.agents))


def _go(made, goal, who="pat", budget=None):
    """Start an agent with no instrument."""
    return made.agents.start(None, "", goal, "watch", who, budget)


def _running(made):
    rows = made.agents.state()["agents"]
    return [row["session_id"] for row in rows if row["state"] != "ended"]


def _started(made, n=1):
    _wait(lambda: len(made.runs()) >= n, "the agent started")
    return made.runs()[n - 1]


def test_start_runs_a_plain_agent_against_its_own_agent_server(made):
    row = _go(made, "Read the papers", budget=20)
    assert row["state"] == "running" and row["who"] == "pat"
    assert row["goal"] == "Read the papers" and row["budget_usd"] == 20
    run = _started(made)
    args = run["args"]
    assert args[args.index("--playbook") + 1] == "plain"
    assert args[args.index("--host") + 1] == f"{HUB_URL}{AT}/{row['session_id']}"
    assert args[args.index("--max-budget-usd") + 1] == "20"
    assert args[args.index("--goal") + 1] == "Read the papers"
    # No instrument: no server address, no level.
    assert "--url" not in args
    # A folder of its own, for what it writes and what a person attaches.
    assert args.count("--files") == 1 and "--code" not in args
    assert run["key"] == "key" and run["token"]
    said = [e["what"] for e in made.history.read(10)["events"]]
    assert "Started an agent on this hub computer with no instrument" in said


def test_the_agents_token_is_never_written_down_or_answered(made):
    row = _go(made, None)
    token = _started(made)["token"]
    assert token not in json.dumps(row) + json.dumps(made.agents.state())
    for path in made.root.rglob("*"):
        if path.is_file():
            assert token not in path.read_text(errors="replace"), path


def test_each_session_has_its_own_agent_server_under_the_hub(made):
    client = _client(made)
    one = _go(made, "One")["session_id"]
    two = _go(made, "Two")["session_id"]
    tokens = {
        run["args"][run["args"].index("--session-id") + 1]: run["token"]
        for run in (_started(made, 1), _started(made, 2))
    }
    mine = {"Authorization": f"Bearer {tokens[one]}"}
    answer = client.get(f"{AT}/{one}/capabilities", headers=mine)
    assert answer.status_code == 200
    assert answer.json()["host"] == "agent" and answer.json()["instrument"] is None
    # The Hub's operator reads it too; nobody else, and never another
    # session's agent.
    assert client.get(f"{AT}/{one}/capabilities", headers=OPERATOR).status_code == 200
    assert client.get(f"{AT}/{one}/capabilities").status_code == 401
    _, laptop = made.auth.pairing.tokens.add("laptop", role="operator")
    paired = {"Authorization": f"Bearer {laptop}"}
    assert client.get(f"{AT}/{one}/capabilities", headers=paired).status_code == 200
    assert client.get(f"{AT}/{two}/capabilities", headers=mine).status_code == 401
    # Its plan and transcript go in the session's own folder on this hub computer.
    files = made.agents.servers.get(one).state.host.files.folder(one)
    assert files == made.agents._manager.folder(one) / "agent"
    missing = client.get(f"{AT}/no-such-session/capabilities", headers=OPERATOR)
    assert missing.status_code == 404
    assert missing.json()["detail"]["error_type"] == "no_session"


def test_a_message_from_the_hubs_page_reaches_the_sessions_agent(made):
    client = _client(made)
    one = _go(made, "One")["session_id"]
    two = _go(made, "Two")["session_id"]
    agent = {"Authorization": f"Bearer {_started(made, 1)['token']}"}
    _started(made, 2)
    sent = client.post(
        f"{AT}/{one}/app/agent/messages",
        json={"text": "Start with 2024"},
        headers=OPERATOR,
    )
    assert sent.status_code == 201
    events = client.get(f"{AT}/{one}/app/events?since=0", headers=agent).json()
    assert "Start with 2024" in json.dumps(events)
    other = client.get(f"{AT}/{two}/app/events?since=0", headers=OPERATOR).json()
    assert "Start with 2024" not in json.dumps(other)
    # Its chat is kept in the session's own folder on this hub computer.
    folder = made.agents._manager.folder(one)
    _wait(
        lambda: "Start with 2024" in (folder / "host" / "events.jsonl").read_text(),
        "the record was written",
    )


def test_no_more_run_at_once_than_the_limit(made):
    made.agents.set_limit(2)
    first = _go(made, "One")
    _go(made, "Two")
    with pytest.raises(GatewayRefused) as refused:
        _go(made, "Three")
    assert refused.value.error_type == "too_many" and "limit is 2" in str(refused.value)
    _started(made, 2)
    made.agents.end(first["session_id"], "pat")
    assert _go(made, "Three")["state"] == "running"


def test_no_api_key_refuses(made):
    made.agents._api_key = lambda: None
    with pytest.raises(GatewayRefused) as refused:
        _go(made, "One")
    assert refused.value.error_type == "no_api_key"
    assert made.agents.state()["agents"] == []


def test_a_goal_too_long_is_refused(made):
    with pytest.raises(GatewayRefused) as refused:
        _go(made, "x" * 5000)
    assert refused.value.error_type == "goal_too_long"


def test_end_stops_the_agent_and_its_page_still_reads(made):
    client = _client(made)
    row = _go(made, "One")
    token = _started(made)["token"]
    session_id = row["session_id"]
    ended = made.agents.end(session_id, "pat")
    assert ended["state"] == "ended" and ended["why"] == "ended by pat"
    assert _running(made) == []
    # The token it had opens nothing now; the operator still reads the page.
    old = {"Authorization": f"Bearer {token}"}
    assert client.get(f"{AT}/{session_id}/capabilities", headers=old).status_code == 401
    assert (
        client.get(f"{AT}/{session_id}/capabilities", headers=OPERATOR).status_code
        == 200
    )
    with pytest.raises(GatewayRefused) as refused:
        made.agents.end(session_id, "pat")
    assert refused.value.error_type == "no_agent"


def test_an_ended_sessions_server_is_let_go_and_its_page_opens_from_its_folder(made):
    client = _client(made)
    session_id = _go(made, "One")["session_id"]
    _started(made)
    said = {"text": "Start with 2024"}
    client.post(f"{AT}/{session_id}/app/agent/messages", json=said, headers=OPERATOR)
    made.agents.end(session_id, "pat")
    # Nothing of an ended session is kept in memory.
    servers = made.agents.servers
    assert session_id not in servers._running and session_id not in servers._reading
    recent = f"{AT}/{session_id}/app/agent/recent"
    assert "Start with 2024" in client.get(recent, headers=OPERATOR).text
    # A Hub started later opens it the same way.
    made.agents.stop()
    made.agents = made.build()
    later = _client(made)
    assert made.agents.state()["agents"] == []
    assert "Start with 2024" in later.get(recent, headers=OPERATOR).text


def test_only_a_few_ended_sessions_servers_stay_open(made, monkeypatch):
    from fibsem.hub import agent_servers

    monkeypatch.setattr(agent_servers, "READING_MAX", 1)
    made.agents.set_limit(2)
    one = _go(made, "One")["session_id"]
    two = _go(made, "Two")["session_id"]
    _started(made, 2)
    made.agents.end(one, "pat")
    made.agents.end(two, "pat")
    servers = made.agents.servers
    assert servers.get(one) is not None and servers.get(two) is not None
    assert list(servers._reading) == [two]


def test_an_instruments_session_has_no_agent_server_here(made):
    folder = made.root / folder_name("s-1", 1)
    write_json(folder / MANAGED, {"microscope": "Scope 1", "about": {}})
    write_json(folder / RECORD, {"session_id": "s-1"})
    assert made.agents.servers.get("s-1") is None
    missing = _client(made).get(f"{AT}/s-1/capabilities", headers=OPERATOR)
    assert missing.status_code == 404


def test_the_record_says_the_session_has_no_instrument(made):
    session_id = _go(made, "One")["session_id"]
    _started(made)
    managed = read_json(made.agents._manager.folder(session_id) / MANAGED)
    assert managed["about"]["instrument"] is None
    assert hub_agents.instrument_of(managed) is None
    # An instrument's, written before the record named it.
    assert hub_agents.instrument_of({"microscope": "Scope 1"}) == "Scope 1"


def test_sessions_kept_apart_before_are_moved_into_the_one_folder(tmp_path):
    old, root = tmp_path / "free-sessions", tmp_path / "sessions"
    name = folder_name("s-9", 1)
    write_json(old / name / MANAGED, {"microscope": "s-9", "about": {"who": "pat"}})
    write_json(old / name / RECORD, {"session_id": "s-9", "goal": "Read"})
    hub_agents._move_old_sessions(root, old)
    managed = read_json(root / name / MANAGED)
    assert managed["about"] == {"who": "pat", "instrument": None}
    assert hub_agents.instrument_of(managed) is None
    assert not old.exists()
    # Nothing to move the next time.
    hub_agents._move_old_sessions(root, old)


def test_an_agent_that_ends_by_itself_is_noticed(made):
    row = _go(made, "One")
    _started(made)
    folder = made.agents._manager.folder(row["session_id"])
    (folder / "stop").touch()
    _wait(
        lambda: made.agents.poll() or _running(made) == [],
        "the agent's end was noticed",
    )
    assert made.agents.state()["agents"][0]["state"] == "ended"


def test_an_agent_that_ended_idle_starts_again_when_a_person_writes(made):
    client = _client(made)
    session_id = _go(made, "One", budget=7)["session_id"]
    _started(made)
    folder = made.agents._manager.folder(session_id)
    (folder / "idle").touch()
    _wait(lambda: made.agents.poll() or _running(made) == [], "it ended idle")
    row = made.agents.state()["agents"][0]
    assert row["idle"] and "waited on a person" in row["why"]
    # It holds no place under the limit while it is ended.
    made.agents.set_limit(1)
    other = _go(made, "Two")["session_id"]
    _started(made, 2)
    made.agents.end(other, "pat")
    # Its page still reads, and a message there starts it again.
    sent = client.post(
        f"{AT}/{session_id}/app/agent/messages",
        json={"text": "Carry on with 2025"},
        headers=OPERATOR,
    )
    assert sent.status_code == 201
    made.agents.poll()
    run = _started(made, 3)
    assert run["args"][run["args"].index("--resume") + 1] == session_id
    assert run["args"][run["args"].index("--max-budget-usd") + 1] == "7"
    assert session_id in _running(made)
    # The message waits on its record, after what the agent was last given.
    _wait(
        lambda: "Carry on with 2025" in (folder / "host" / "events.jsonl").read_text(),
        "the message was kept",
    )


def test_a_message_to_an_agent_a_person_ended_starts_nothing(made):
    client = _client(made)
    session_id = _go(made, "One")["session_id"]
    _started(made)
    made.agents.end(session_id, "pat")
    client.post(
        f"{AT}/{session_id}/app/agent/messages",
        json={"text": "Hello?"},
        headers=OPERATOR,
    )
    made.agents.poll()
    time.sleep(0.2)
    assert len(made.runs()) == 1 and _running(made) == []


def test_a_message_that_cant_start_it_again_says_why(made):
    client = _client(made)
    session_id = _go(made, "One")["session_id"]
    _started(made)
    (made.agents._manager.folder(session_id) / "idle").touch()
    _wait(lambda: made.agents.poll() or _running(made) == [], "it ended idle")
    made.agents.set_limit(0)
    client.post(
        f"{AT}/{session_id}/app/agent/messages",
        json={"text": "Carry on"},
        headers=OPERATOR,
    )
    made.agents.poll()
    row = made.agents.state()["agents"][0]
    assert row["state"] == "ended" and "didn't start it again" in row["why"]
    said = [event["what"] for event in made.history.read()["events"]]
    assert any("didn't start" in what for what in said)


def _papers(made, tmp_path):
    papers = tmp_path / "papers"
    papers.mkdir()
    agent_settings.save(made.hub, {"offered": True, "data_folders": [str(papers)]})
    return str(papers)


def test_a_folder_added_while_it_runs_starts_it_again_with_it(made, tmp_path):
    papers = _papers(made, tmp_path)
    client = _client(made)
    session_id = _go(made, "Read the papers", budget=7)["session_id"]
    _started(made)
    at = f"/hub/agents/{session_id}/folders"
    row = client.post(at, json={"folder": papers}, headers=OPERATOR).json()
    assert row["adding_folder"] == papers and row["state"] == "running"
    # It ends once only a person can wake it, and starts again at once.
    _wait(lambda: made.agents.poll() or len(made.runs()) >= 2, "it started again")
    run = made.runs()[1]
    assert run["args"][run["args"].index("--resume") + 1] == session_id
    assert run["args"][run["args"].index("--read") + 1] == papers
    assert run["args"][run["args"].index("--max-budget-usd") + 1] == "7"
    row = made.agents._row(session_id)
    assert row["state"] == "running" and "adding_folder" not in row
    assert row["settings"]["folders"] == [{"path": papers, "write": False}]
    # And it is told.
    agent = {"Authorization": f"Bearer {run['token']}"}
    events = client.get(f"{AT}/{session_id}/app/events?since=0", headers=agent)
    assert f"You were started again with {papers}" in events.text
    # A folder it has, or one the Hub doesn't list, is refused.
    again = client.post(at, json={"folder": papers}, headers=OPERATOR)
    assert again.json()["detail"]["error_type"] == "already_given"
    other = client.post(at, json={"folder": str(tmp_path)}, headers=OPERATOR)
    assert other.json()["detail"]["error_type"] == "folder_not_listed"


def test_the_folder_an_agent_asks_for_is_shown_given_or_turned_down(made, tmp_path):
    papers = _papers(made, tmp_path)
    client = _client(made)
    session_id = _go(made, "Read the papers")["session_id"]
    _started(made)
    session = hub_agents.find_folder(session_id, made.root)
    write_json(session / hub_agents.FOLDER_ASK, {"path": papers, "why": "the PDFs"})
    row = made.agents._row(session_id)
    assert row["asks_folder"]["path"] == papers
    turned = client.delete(
        f"/hub/agents/{session_id}/folder-request", headers=OPERATOR
    ).json()
    assert "asks_folder" not in turned
    assert not (session / hub_agents.FOLDER_ASK).exists()
    agent = {"Authorization": f"Bearer {_started(made)['token']}"}
    events = client.get(f"{AT}/{session_id}/app/events?since=0", headers=agent)
    assert f"did not give you {papers}" in events.text
    # Given: the ask goes once it starts again with the folder.
    write_json(session / hub_agents.FOLDER_ASK, {"path": papers, "why": "the PDFs"})
    made.agents.add_folder(session_id, papers, "pat")
    _wait(lambda: made.agents.poll() or len(made.runs()) >= 2, "it started again")
    assert not (session / hub_agents.FOLDER_ASK).exists()


def test_only_a_running_agent_with_no_instrument_is_given_a_folder(made, tmp_path):
    papers = _papers(made, tmp_path)
    session_id = _go(made, "One")["session_id"]
    _started(made)
    made.agents.end(session_id, "pat")
    with pytest.raises(GatewayRefused) as refused:
        made.agents.add_folder(session_id, papers, "pat")
    assert refused.value.error_type == "no_agent"


def test_resume_carries_the_session_on_with_a_new_token(made):
    client = _client(made)
    session_id = _go(made, "One")["session_id"]
    first = _started(made)["token"]
    client.post(
        f"{AT}/{session_id}/app/agent/messages",
        json={"text": "Before"},
        headers=OPERATOR,
    )
    made.agents.end(session_id, "pat")
    row = made.agents.resume(session_id, "watch", "sam", 5)
    assert row["state"] == "running" and row["resumed"] and row["who"] == "sam"
    run = _started(made, 2)
    assert run["args"][run["args"].index("--resume") + 1] == session_id
    assert run["token"] and run["token"] != first
    assert len(list(made.root.glob(f"*-{session_id}"))) == 1
    # What was said before is still on its page.
    chat = client.get(f"{AT}/{session_id}/app/agent/recent", headers=OPERATOR)
    assert "Before" in chat.text
    with pytest.raises(GatewayRefused) as refused:
        made.agents.resume(session_id, "watch", "sam")
    assert refused.value.error_type == "agent_running"
    with pytest.raises(GatewayRefused) as refused:
        made.agents.resume("no-such-session", "watch", "sam")
    assert refused.value.error_type == "no_session"


def test_a_start_carries_what_it_was_given_and_a_resume_is_checked_again(made):
    given = (["--files", "--read", "/data/papers"], {"folder": "/data/papers"})
    row = made.agents.start(None, "", "Read the papers", "watch", "pat", given=given)
    session_id = row["session_id"]
    args = _started(made)["args"]
    assert args[args.index("--read") + 1] == "/data/papers" and "--files" in args
    listed = hub_sessions.hub_pc_sessions(made.root, 10)
    assert listed[0]["settings"] == {"folder": "/data/papers"}
    made.agents.end(session_id, "pat")
    asked = []

    def launch(settings):
        asked.append(settings)
        return ["--files", "--read", "/data/papers"], {"folder": "/data/papers"}

    made.agents.resume(session_id, "watch", "pat", launch=launch)
    # Checked from the session's record, as the settings are now.
    assert asked == [{"folder": "/data/papers"}]
    args = _started(made, 2)["args"]
    assert args[args.index("--read") + 1] == "/data/papers"
    made.agents.end(session_id, "pat")

    def refuses(settings):
        raise GatewayRefused(403, "folder_not_listed", "Not listed any more.")

    with pytest.raises(GatewayRefused) as refused:
        made.agents.resume(session_id, "watch", "pat", launch=refuses)
    assert refused.value.error_type == "folder_not_listed"
    assert len(made.runs()) == 2


def test_an_agent_left_by_an_earlier_hub_is_ended_not_started_again(made):
    session_id = _go(made, "One")["session_id"]
    _started(made)
    # The Hub is gone without ending its agents; the next one ends it.
    old = made.agents
    old._held.clear()
    made.agents = made.build()
    assert _running(made) == []
    made.agents.poll()
    assert len(made.runs()) == 1
    old._manager.agent(session_id).process.wait(10)
    managed = json.loads(next(made.root.glob(f"*{session_id}/{MANAGED}")).read_text())
    assert managed["ended"] == "the Hub was restarted"
    said = [e["what"] for e in made.history.read(10)["events"]]
    assert (
        "Ended an agent with no instrument left from before the Hub restarted" in said
    )
    # Its session is all there: Resume carries it on.
    made.agents.resume(session_id, "watch", "pat")
    assert _started(made, 2)["args"].count("--resume") == 1
    old.stop()


def test_stopping_the_hub_ends_its_agents(made):
    _go(made, "One")
    _go(made, "Two")
    _started(made, 2)
    made.agents.stop()
    assert _running(made) == []
    assert made.agents.servers._running == {}
    for record in made.root.glob(f"*/{RECORD}"):
        assert "ended" in json.loads(record.read_text())["runs"][-1]


def test_the_routes_start_list_resume_and_end_as_the_operator(made):
    client = _client(made)
    body = {"goal": "Read the papers", "budget_usd": "20"}
    assert client.post("/hub/agents/start", json=body).status_code == 401
    started = client.post("/hub/agents/start", json=body, headers=OPERATOR)
    assert started.status_code == 200 and started.json()["budget_usd"] == 20
    token = _started(made)["token"]
    assert token not in started.text
    session_id = started.json()["session_id"]
    listed = client.get("/hub/agents", headers=OPERATOR).json()
    assert listed["limit"] == 5 and listed["at_this_pc"] is True
    assert [a["session_id"] for a in listed["agents"]] == [session_id]
    assert listed["agents"][0]["instrument"] is None and listed["agents"][0]["page"]
    assert token not in json.dumps(listed)
    ended = client.post(f"/hub/agents/{session_id}/end", headers=OPERATOR)
    assert ended.json()["state"] == "ended"
    again = client.post(f"/hub/agents/{session_id}/end", headers=OPERATOR)
    assert again.status_code == 409
    resumed = client.post(
        "/hub/agents/resume", json={"session_id": session_id}, headers=OPERATOR
    )
    assert resumed.status_code == 200 and resumed.json()["resumed"] is True


def test_the_sessions_list_names_them_with_no_instrument(made):
    session_id = _go(made, "Read the papers")["session_id"]
    _started(made)
    listed = hub_sessions.list_sessions(made.hub, made.root)
    (row,) = listed["sessions"]
    assert row["session_id"] == session_id and row["instrument"] is None
    assert row["runs_on"] == "hub" and row["who"] == "pat"
    assert row["goal"] == "Read the papers"


def test_the_limit_is_changed_only_at_this_pc_and_kept_in_the_hubs_file(made):
    from fibsem.server.pairing import OPERATOR as OPERATOR_ROLE

    client = _client(made)
    assert client.get("/hub/agents", headers=OPERATOR).json()["limit"] == 5
    saved = client.put("/hub/agents/limit", json={"limit": 2}, headers=OPERATOR)
    assert saved.json() == {"limit": 2}
    assert client.get("/hub/agents", headers=OPERATOR).json()["limit"] == 2
    for bad in (-1, 21, "3", True, None):
        refused = client.put("/hub/agents/limit", json={"limit": bad}, headers=OPERATOR)
        assert refused.status_code == 422, bad
    # A browser paired with the Hub reads it and may not change it.
    _, paired = made.auth.pairing.tokens.add("laptop", role=OPERATOR_ROLE)
    browser = {"Authorization": f"Bearer {paired}"}
    shown = client.get("/hub/agents", headers=browser).json()
    assert shown["limit"] == 2 and shown["at_this_pc"] is False
    refused = client.put("/hub/agents/limit", json={"limit": 9}, headers=browser)
    assert refused.status_code == 403
    assert refused.json()["detail"]["error_type"] == "at_this_pc_only"
    # Kept with the Hub's list, which a change to the list leaves alone.
    made.hub.add("Scope 1", url="https://scope-1:8010")
    again = Hub(file=made.hub._file, tokens=made.root.parent / "hub")
    assert again.settings() == {"agents_with_no_instrument": 2}
    assert [i.name for i in again.instruments()] == ["Scope 1"]


def test_settings_once_in_user_preferences_are_carried_into_the_hubs_file(made):
    from fibsem.hub.main import move_old_settings

    preferences = made.root.parent / "user-preferences.yaml"
    preferences.write_text("install:\n  hub:\n    free_agents: 3\n")
    move_old_settings(made.hub, preferences)
    assert made.agents.limit() == 3
    # What the Hub's file has is never written over.
    made.agents.set_limit(7)
    move_old_settings(made.hub, preferences)
    assert made.agents.limit() == 7
    move_old_settings(made.hub, made.root.parent / "no-such-file.yaml")


def test_the_shipped_plain_playbook_has_no_instrument_and_no_servers():
    from fibsem.ai.agent import harness, playbooks

    checkout = harness.find_checkout(None)
    plain = playbooks.load(hub_agents.PLAYBOOK, checkout, harness.EFFORTS)
    assert plain.instrument == "none" and plain.mcp == []
    # Its one skill is how to use the Hub, where it runs.
    assert plain.skills == ["using-the-hub"]
    assert harness.mcp_names(plain, {}, host=True) == []
    # Never offered for an instrument's agent: its row says it has none.
    rows = {row["name"]: row for row in harness._playbook_rows(checkout)}
    assert rows["plain"]["instrument"] == "none"
    assert rows["fibsem-agent"]["instrument"] == "fibsem"


def test_an_agent_with_no_instrument_always_has_its_own_folder(made):
    # Code mode has its folder already.
    row = made.agents.start(None, "", "Run it", "watch", "pat", given=(["--code"], {}))
    args = _started(made)["args"]
    assert "--code" in args and "--files" not in args
    made.agents.end(row["session_id"], "pat")
    # A session carried on keeps how it ran: with its work folder, or with none.
    folder = find_folder(row["session_id"], made.root)
    made.agents.resume(row["session_id"], "watch", "pat")
    assert "--files" not in _started(made, 2)["args"]
    made.agents.end(row["session_id"], "pat")
    (folder / "work").mkdir()
    made.agents.resume(row["session_id"], "watch", "pat")
    assert "--files" in _started(made, 3)["args"]


def test_an_agent_that_asked_a_person_and_stopped_says_so(made):
    """The sidebar's amber dot: the agent's newest message waits for an
    answer, and the person has written nothing since."""
    from fibsem.workflows.actions import NOTE

    session_id = _go(made, "Ask me one question")["session_id"]
    host = made.agents.servers.get(session_id).state.host

    def waits():
        rows = made.agents.state()["agents"]
        return next(row["waits"] for row in rows if row["session_id"] == session_id)

    assert waits() is False
    host.add_message("Working on it.")
    assert waits() is False
    host.add_message("Which folder?", waits=True)
    assert waits() is True
    # The person answers: it no longer waits.
    host.record(NOTE, {"text": "work-dir", "to": "agent", "id": "m1"}, actor="operator")
    assert waits() is False
    host.add_message("And which file?", waits=True)
    made.agents.end(session_id, "pat")
    assert waits() is False


def test_the_history_is_read_without_the_kinds_left_out(tmp_path):
    history = HubHistory(tmp_path / "history.jsonl")
    history.write("agent", "Started an agent", "operator")
    history.write("setup", "Saved the connector notes", "operator")
    history.write("agent", "ended", "the Hub")
    found = history.read(1, without=["agent"])
    assert [e["what"] for e in found["events"]] == ["Saved the connector notes"]
    assert found["more"] is False
    assert len(history.read(10)["events"]) == 3
