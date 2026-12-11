"""An instrument's agent on the hub computer keeps its chat, plan and record
here, on an Agent Server the Hub holds for its session, which follows the
instrument through its gateway. A session from before keeps them at the
instrument."""

from types import SimpleNamespace

import pytest

from fibsem.ai.agent.manager import MANAGED, RECORD, write_json
from fibsem.gateway.gateway import GatewayRefused
from fibsem.hub.agent_servers import AT
from fibsem.hub.agents import HUB, RECORD_AT, HubAgents
from fibsem.hub.hub import Hub
from fibsem.hub.server import hub_auth
from tests.hub.test_hub_agents import URL, FakeManager, FakeSlot

HUB_URL = "http://127.0.0.1:8020"


@pytest.fixture
def made(tmp_path, monkeypatch):
    # The relay would reach for the instrument: what it is given is checked.
    monkeypatch.setattr("fibsem.server.agent.host._Relay.start", lambda self: None)
    slot, manager, now = FakeSlot(), FakeManager(), [1000.0]
    hub = Hub(
        file=tmp_path / "hub.yaml",
        tokens=tmp_path / "hub",
        fetch=lambda *a: (200, {}),
        pair=lambda url, code, name: ("hub-token", "hub"),
        send=slot.send,
    )
    hub.add("Scope 1", url=URL)
    hub.pair("Scope 1", "123456")
    token_file = tmp_path / "operator-token.json"
    token_file.write_text('{"token": "operator-token"}')
    auth = hub_auth(token_file, tmp_path / "paired.json")
    root = tmp_path / "sessions"

    def build():
        return HubAgents(
            hub,
            root=root,
            api_key=lambda: "key",
            manager=manager,
            clock=lambda: now[0],
            auth=auth,
            url=lambda: HUB_URL,
        )

    made = SimpleNamespace(
        hub=hub, slot=slot, manager=manager, root=root, build=build, now=now
    )
    made.agents = build()
    yield made
    made.agents.stop()


def _start(made):
    return made.agents.start("Scope 1", "fibsem-agent", "Mill", "suggest", "pat")


def _routes(made):
    return [route for route, _ in made.slot.calls]


def test_the_agent_keeps_its_record_on_the_hub_and_acts_through_the_gateway(made):
    row = _start(made)
    session_id = row["session_id"]
    _, _, args, env = made.manager.started[0]
    assert args[:6] == [
        "--playbook",
        "fibsem-agent",
        "--url",
        URL,
        "--host",
        f"{HUB_URL}{AT}/{session_id}",
    ]
    # The slot's token acts on the instrument; the server's keeps the record.
    assert env["FIBSEM_SERVER_TOKEN"] == "agent-token"
    assert env["FIBSEM_VIA_HUB"] == "1"
    host_token = env["FIBSEM_HOST_TOKEN"]
    assert host_token and host_token != "agent-token"
    server = made.agents.servers.get(session_id)
    assert server.state.auth.token == host_token
    link = server.state.host.instrument
    # The instrument is followed with the token its gateway gave this Hub.
    assert (link.url, link.token, link.name) == (URL, "hub-token", "Scope 1")
    assert link.address() == URL
    assert row[RECORD_AT] == HUB
    # The gateway's page says where its chat is.
    assert made.slot.calls[0][1][RECORD_AT] == HUB


def test_its_server_is_let_go_when_it_ends(made):
    session_id = _start(made)["session_id"]
    made.agents.end(session_id, "pat")
    assert made.agents.servers._running == {}
    assert "/gateway/agent/slot/release" in _routes(made)


def test_a_new_token_after_the_link_was_away_keeps_its_server(made):
    session_id = _start(made)["session_id"]
    before = made.agents.servers.get(session_id)
    host_token = made.manager.started[0][3]["FIBSEM_HOST_TOKEN"]
    made.slot.refuse["renew"] = "lost_slot"
    made.now[0] += 11
    made.agents.poll()
    made.agents.poll()
    agent = made.manager.agents["Scope 1"]
    assert agent.env["FIBSEM_SERVER_TOKEN"] == "new-token"
    assert agent.env["FIBSEM_HOST_TOKEN"] == host_token
    assert made.agents.servers.get(session_id) is before


def _ended_session(made, tmp_path, about):
    """An ended session of Scope 1 in its folder, started with *about*."""
    session_id = "0f5e7c1e-0000-4000-8000-000000000001"
    folder = tmp_path / "ended"
    folder.mkdir()
    write_json(folder / MANAGED, {"about": {"instrument": "Scope 1", **about}})
    write_json(folder / RECORD, {"session_id": session_id, "playbook": "fibsem-agent"})
    made.manager.folder = lambda wanted: folder if wanted == session_id else None
    return session_id


def test_a_session_from_before_is_carried_on_at_the_instrument(made, tmp_path):
    session_id = _ended_session(made, tmp_path, {})
    row = made.agents.resume(session_id, "suggest", "pat")
    _, _, args, env = made.manager.resumed[0]
    assert "--host" not in args and "FIBSEM_HOST_TOKEN" not in env
    assert RECORD_AT not in row
    assert made.agents.servers._running == {}


def test_a_session_that_kept_its_record_here_carries_on_here(made, tmp_path):
    session_id = _ended_session(made, tmp_path, {RECORD_AT: HUB})
    row = made.agents.resume(session_id, "suggest", "pat")
    _, _, args, env = made.manager.resumed[0]
    assert args[args.index("--host") + 1] == f"{HUB_URL}{AT}/{session_id}"
    assert env["FIBSEM_HOST_TOKEN"]
    assert row[RECORD_AT] == HUB


def test_an_agent_that_kept_its_record_here_is_ended_when_the_hub_restarts(
    made, tmp_path
):
    session_id = _start(made)["session_id"]
    folder = tmp_path / "folder"
    folder.mkdir()
    write_json(folder / MANAGED, {"about": {RECORD_AT: HUB}})
    made.manager.agents["Scope 1"].folder = folder
    made.manager.agents["Scope 1"].session_id = session_id
    made.slot.calls.clear()
    again = made.build()
    assert made.manager.agents["Scope 1"].state == "ended"
    assert "/gateway/agent/slot/release" in _routes(made)
    assert again.state()["agents"] == []


def test_one_from_before_is_taken_back_when_the_hub_restarts(made, tmp_path):
    session_id = _start(made)["session_id"]
    folder = tmp_path / "folder"
    folder.mkdir()
    write_json(folder / MANAGED, {"about": {"instrument": "Scope 1"}})
    made.manager.agents["Scope 1"].folder = folder
    made.manager.agents["Scope 1"].session_id = session_id
    again = made.build()
    assert made.manager.agents["Scope 1"].state == "running"
    assert again.state()["agents"][0]["session_id"] == session_id


def test_it_starts_while_its_gateway_does_not_answer_and_waits_for_the_slot(made):
    made.slot.down = True
    row = _start(made)
    assert row["state"] == "away" and row["why"] == "waiting for the instrument"
    _, _, args, env = made.manager.started[0]
    # It reads, plans and talks on the Hub; nothing acts on the instrument yet.
    assert "FIBSEM_SERVER_TOKEN" not in env and env["FIBSEM_HOST_TOKEN"]
    assert args[args.index("--url") + 1] == URL
    made.slot.down = False
    made.now[0] += 4
    made.agents.poll()
    route, body = made.slot.calls[-1]
    assert route == "/gateway/agent/slot" and body["level"] == "suggest"
    assert "rejoin" not in body
    # Given: it carries on with the slot's token.
    assert made.manager.parked == ["Scope 1"]
    assert made.manager.agents["Scope 1"].env["FIBSEM_SERVER_TOKEN"] == "agent-token"
    row = made.agents._row(row["session_id"])
    assert row["state"] == "running" and row["why"] is None


def test_a_gateway_that_refuses_the_waiting_agent_ends_it(made):
    made.slot.down = True
    _start(made)
    made.slot.down = False
    made.slot.refuse["slot"] = "agent_running"
    made.now[0] += 4
    made.agents.poll()
    assert made.manager.agents["Scope 1"].state == "ended"


def test_without_its_record_here_it_does_not_start_while_the_gateway_is_away(made):
    made.agents.servers = None
    made.slot.down = True
    with pytest.raises(GatewayRefused) as refused:
        _start(made)
    assert refused.value.status == 503
    assert made.manager.started == []
