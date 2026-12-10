"""An agent on the hub PC: asking an instrument's gateway for its slot,
keeping it, joining again after the connection was away, and the endings."""

import time
from types import SimpleNamespace

import pytest

from fibsem.ai.agent.manager import RESTARTS_USED_UP
from fibsem.gateway.gateway import GatewayRefused
from fibsem.hub.agents import HubAgents
from fibsem.hub.hub import Hub, Instrument, crosses_in_clear

URL = "https://scope-1:8010"


def _one(agents, name="Scope 1"):
    """The row of the agent for instrument *name*."""
    return next(row for row in agents.state()["agents"] if row["instrument"] == name)


class FakeSlot:
    """The gateway's side of the slot routes, as agreed."""

    def __init__(self):
        self.calls = []
        self.down = False
        self.refuse = {}
        self.holder = None

    def send(self, url, method, route, token, body, timeout):
        self.calls.append((route, dict(body or {})))
        if self.down:
            raise OSError("connection refused")
        name = route.rsplit("/", 1)[-1]
        if name in self.refuse:
            reason = self.refuse[name]
            detail = {"error_type": reason, "message": f"Refused: {reason}."}
            return 409, {"detail": detail}
        if name == "slot":
            self.holder = body["session_id"]
            token = "new-token" if body.get("rejoin") else "agent-token"
            return 200, {"token": token, "lease_s": 30, "grace_s": 120}
        if name == "release":
            self.holder = None
        return 200, {"lease_s": 30, "state": "running"}


class FakeManager:
    def __init__(self):
        self.agents = {}
        self.started = []
        self.parked = []
        self.resumed = []
        self.fail = False
        self.stuck = False

    def start(self, name, session_id, args, goal=None, env=None, about=None):
        if self.fail:
            raise OSError("no such program")
        self.started.append((name, session_id, args, env))
        self.agents[name] = SimpleNamespace(state="running", ended=None)

    def end(self, name, why="ended by the operator"):
        if name in self.agents:
            self.agents[name].state = "ended"
            self.agents[name].ended = why

    def park(self, name):
        self.parked.append(name)
        if self.agents[name].state == "ended":
            return self.agents[name]
        # The real manager ends an agent that doesn't stop when asked.
        self.agents[name].state = "ended" if self.stuck else "waiting"
        return self.agents[name]

    def resume(self, name, session_id, args, env=None, about=None):
        if self.fail:
            raise OSError("no such program")
        self.resumed.append((name, session_id, args, env))
        self.agents[name] = SimpleNamespace(state="running", ended=None, env=env)

    def unpark(self, name):
        # The real manager resumes it on its next poll, with its env.
        self.agents[name].state = "running"

    def agent(self, name):
        return self.agents.get(name)

    def poll(self):
        pass


@pytest.fixture
def made(tmp_path):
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
    agents = HubAgents(
        hub,
        root=tmp_path / "sessions",
        api_key=lambda: "key",
        clock=lambda: now[0],
        manager=manager,
    )
    return SimpleNamespace(
        hub=hub, agents=agents, slot=slot, manager=manager, now=now, tmp=tmp_path
    )


def _start(made, **more):
    return made.agents.start(
        "Scope 1", "fibsem-agent", "Mill", "suggest", "pat", **more
    )


def _routes(made):
    return [route for route, _ in made.slot.calls]


def test_start_takes_the_slot_and_gives_the_agent_the_gateways_token(made):
    state = _start(made)
    assert state["state"] == "running" and state["level"] == "suggest"
    route, body = made.slot.calls[0]
    assert route == "/gateway/agent/slot"
    assert body["session_id"] == state["session_id"] and body["level"] == "suggest"
    name, session_id, args, env = made.manager.started[0]
    assert args[:4] == ["--playbook", "fibsem-agent", "--url", URL]
    assert env == {
        "FIBSEM_SERVER_TOKEN": "agent-token",
        "FIBSEM_VIA_HUB": "1",
        "ANTHROPIC_API_KEY": "key",
    }


def test_a_start_gives_the_agent_what_it_was_given_beyond_its_folder(made):
    _start(made, given=(["--code", "--allow-site", "pypi.org"], {"code": True}))
    args = made.manager.started[0][2]
    assert args[-3:] == ["--code", "--allow-site", "pypi.org"]


def test_the_token_is_never_written_down(made):
    _start(made)
    for path in made.tmp.rglob("*"):
        if path.is_file():
            assert "agent-token" not in path.read_text(errors="replace")
    assert "agent-token" not in str(made.agents.state())


def test_plain_http_to_another_pc_is_refused_before_anything_is_asked(made):
    made.hub.add("Scope 2", url="http://scope-2:8010")
    with pytest.raises(GatewayRefused) as refused:
        made.agents.start("Scope 2", "fibsem-agent", None, "watch", "pat")
    assert refused.value.error_type == "plain_http"
    assert made.slot.calls == []


def test_what_crosses_in_clear():
    assert crosses_in_clear(Instrument("a", url="http://scope-1:8010"))
    assert not crosses_in_clear(Instrument("a", url="https://scope-1:8010"))
    assert not crosses_in_clear(Instrument("a", url="http://127.0.0.1:8010"))
    assert not crosses_in_clear(Instrument("a", url="http://localhost:8010"))
    assert not crosses_in_clear(Instrument("a", ssh="user@scope-1"))


def test_no_api_key_refuses(made):
    agents = HubAgents(made.hub, manager=made.manager)
    with pytest.raises(GatewayRefused) as refused:
        agents.start("Scope 1", "fibsem-agent", None, "watch", "pat")
    assert refused.value.error_type == "no_api_key" and made.slot.calls == []


def test_the_gateways_refusal_is_passed_on_and_nothing_starts(made):
    made.slot.refuse["slot"] = "other_holder"
    with pytest.raises(GatewayRefused) as refused:
        _start(made)
    assert refused.value.error_type == "other_holder"
    assert made.manager.started == [] and made.agents.state()["agents"] == []


def test_an_agent_that_does_not_start_gives_the_slot_back(made):
    made.manager.fail = True
    with pytest.raises(GatewayRefused) as refused:
        _start(made)
    assert refused.value.error_type == "agent_not_started"
    assert _routes(made)[-1] == "/gateway/agent/slot/release"
    assert made.slot.holder is None


def test_one_agent_for_an_instrument(made):
    _start(made)
    with pytest.raises(GatewayRefused) as refused:
        _start(made)
    assert refused.value.error_type == "agent_running"


def test_the_slot_is_renewed_at_a_third_of_its_lease(made):
    _start(made)
    made.now[0] += 9
    made.agents.poll()
    assert _routes(made) == ["/gateway/agent/slot"]
    made.now[0] += 2
    made.agents.poll()
    assert _routes(made)[-1] == "/gateway/agent/slot/renew"


def test_a_connection_that_is_away_keeps_the_agent_and_tries_again(made):
    _start(made)
    made.slot.down = True
    made.now[0] += 11
    made.agents.poll()
    assert _one(made.agents)["state"] == "away"
    assert made.manager.agents["Scope 1"].state == "running"
    made.slot.down = False
    made.now[0] += 4
    made.agents.poll()
    assert _one(made.agents)["state"] == "running"


def test_the_same_session_joins_again_after_the_slot_was_freed(made):
    state = _start(made)
    made.slot.refuse["renew"] = "lost_slot"
    made.now[0] += 11
    made.agents.poll()
    assert _one(made.agents)["state"] == "away"
    made.agents.poll()
    route, body = made.slot.calls[-1]
    assert route == "/gateway/agent/slot"
    assert body == {
        "session_id": state["session_id"],
        "rejoin": True,
        "token": "agent-token",
    }
    assert _one(made.agents)["state"] == "running"
    # The gateway made a new token: the agent is stopped and carries on
    # with it.
    assert made.manager.parked == ["Scope 1"]
    agent = made.manager.agents["Scope 1"]
    assert agent.state == "running"
    assert agent.env["FIBSEM_SERVER_TOKEN"] == "new-token"


def _join_again(made):
    made.slot.refuse["renew"] = "lost_slot"
    made.now[0] += 11
    made.agents.poll()
    made.agents.poll()


def test_an_agent_that_does_not_stop_is_started_again_on_its_session(made):
    state = _start(made)
    made.manager.stuck = True
    _join_again(made)
    [(name, session_id, args, env)] = made.manager.resumed
    assert (name, session_id) == ("Scope 1", state["session_id"])
    assert args[:2] == ["--playbook", "fibsem-agent"] and args[-1] == "--carry-on"
    assert env["FIBSEM_SERVER_TOKEN"] == "new-token"
    assert _one(made.agents)["state"] == "running"
    assert "/gateway/agent/slot/release" not in _routes(made)
    # The next poll keeps the slot: the session was not ended.
    made.slot.refuse.pop("renew")
    made.now[0] += 11
    made.agents.poll()
    assert _one(made.agents)["state"] == "running"


def test_an_agent_that_can_not_be_started_again_ends_and_frees_the_slot(made):
    _start(made)
    made.manager.stuck = made.manager.fail = True
    _join_again(made)
    state = _one(made.agents)
    assert state["state"] == "ended" and "carry on" in state["why"]
    assert "/gateway/agent/slot/release" in _routes(made)


@pytest.mark.parametrize(
    "reason", ["level_changed", "stopped", "ended", "other_holder"]
)
def test_a_refusal_to_join_again_ends_the_agent(made, reason):
    _start(made)
    made.slot.refuse["renew"] = "lost_slot"
    made.now[0] += 11
    made.agents.poll()
    made.slot.refuse["slot"] = reason
    made.agents.poll()
    state = _one(made.agents)
    assert state["state"] == "ended" and reason in state["why"]
    assert made.manager.agents["Scope 1"].state == "ended"
    # The slot is someone else's now: never released by this hub.
    assert "/gateway/agent/slot/release" not in _routes(made)


def test_a_refusal_to_renew_ends_the_agent(made):
    _start(made)
    made.slot.refuse["renew"] = "stopped"
    made.now[0] += 11
    made.agents.poll()
    assert _one(made.agents)["state"] == "ended"


def _tries(made, polls, step=1.0):
    """The times of the renewals asked in *polls* polls, *step* s apart."""
    at = []
    for _ in range(polls):
        made.now[0] += step
        before = len(made.slot.calls)
        made.agents.poll()
        if len(made.slot.calls) > before:
            at.append(made.now[0])
    return at


def test_a_connection_that_stays_away_is_tried_less_and_less_often(made):
    _start(made)
    made.slot.down = True
    made.now[0] += 11
    made.agents.poll()
    tries = _tries(made, 400)
    gaps = [round(b - a) for a, b in zip(tries, tries[1:])]
    assert gaps[:6] == [6, 12, 24, 48, 60, 60]
    # Back: the next drop starts again from the shortest wait.
    made.slot.down = False
    _tries(made, 61)
    assert _one(made.agents)["state"] == "running"
    made.slot.down = True
    tries = _tries(made, 30)
    gaps = [round(b - a) for a, b in zip(tries, tries[1:])]
    assert gaps[:2] == [3, 6]


def test_the_slot_is_asked_for_at_once_when_the_gateway_answers_again(made):
    _start(made)
    made.slot.down = True
    made.now[0] += 11
    made.agents.poll()
    _tries(made, 100)
    # Deep in the wait: the next try is up to a minute away.
    read = made.hub._read
    read["Scope 1"] = SimpleNamespace(reachable=False)
    made.agents.poll()
    made.slot.down = False
    read["Scope 1"] = SimpleNamespace(reachable=True)
    assert _tries(made, 1)
    assert _one(made.agents)["state"] == "running"


def _ends_while_away(made, why=RESTARTS_USED_UP):
    made.slot.down = True
    made.now[0] += 11
    made.agents.poll()
    made.manager.agents["Scope 1"].state = "ended"
    made.manager.agents["Scope 1"].ended = why
    made.agents.poll()


def test_an_agent_that_stops_while_the_link_is_down_carries_on_once_it_is_back(made):
    state = _start(made)
    _ends_while_away(made)
    assert _one(made.agents)["state"] == "away"
    assert made.manager.resumed == []
    made.slot.down = False
    _tries(made, 10)
    [(name, session_id, args, env)] = made.manager.resumed
    assert (name, session_id) == ("Scope 1", state["session_id"])
    assert args[-1] == "--carry-on"
    assert env["FIBSEM_SERVER_TOKEN"] == "agent-token"
    assert _one(made.agents)["state"] == "running"
    assert "/gateway/agent/slot/release" not in _routes(made)


def test_it_carries_on_with_the_new_token_when_the_slot_was_freed_meanwhile(made):
    _start(made)
    _ends_while_away(made)
    made.slot.down = False
    made.slot.refuse["renew"] = "lost_slot"
    _tries(made, 10)
    [(_, _, args, env)] = made.manager.resumed
    assert args[-1] == "--carry-on"
    assert env["FIBSEM_SERVER_TOKEN"] == "new-token"
    assert _one(made.agents)["state"] == "running"


def test_an_agent_out_of_budget_while_the_link_is_down_ends_and_says_so(made):
    _start(made)
    _ends_while_away(made, why="its budget is spent")
    row = _one(made.agents)
    assert row["state"] == "ended" and row["why"] == "its budget is spent"
    assert row["asked"] is False
    assert made.manager.resumed == []


def test_an_agent_that_ends_by_itself_gives_the_slot_back(made):
    _start(made)
    made.manager.agents["Scope 1"].state = "ended"
    made.manager.agents["Scope 1"].ended = "finished"
    made.agents.poll()
    assert _one(made.agents)["why"] == "finished"
    assert made.slot.holder is None


def test_end_stops_the_agent_and_gives_the_slot_back(made):
    session_id = _start(made)["session_id"]
    state = made.agents.end(session_id, "pat")
    assert state["state"] == "ended" and state["why"] == "ended by pat"
    assert state["asked"] is True
    assert made.manager.agents["Scope 1"].state == "ended"
    assert made.slot.holder is None
    with pytest.raises(GatewayRefused):
        made.agents.end(session_id, "pat")


def test_the_routes_start_show_and_end_as_the_signed_in_operator(made, tmp_path):
    from fastapi.testclient import TestClient

    from fibsem.hub.server import build_hub_app, hub_auth

    token_file = tmp_path / "operator-token.json"
    token_file.write_text('{"token": "operator-token"}')
    app = build_hub_app(
        made.hub, hub_auth(token_file, tmp_path / "paired.json"), agents=made.agents
    )
    client = TestClient(app)
    body = {
        "instrument": "Scope 1",
        "playbook": "fibsem-agent",
        "goal": "Mill",
        "level": "suggest",
    }
    assert client.post("/hub/agents/start", json=body).status_code == 401
    signed = {"Authorization": "Bearer operator-token"}
    started = client.post("/hub/agents/start", json=body, headers=signed)
    assert started.status_code == 200 and started.json()["state"] == "running"
    assert "token" not in started.text
    (row,) = client.get("/hub/agents", headers=signed).json()["agents"]
    assert row["instrument"] == "Scope 1" and row["level"] == "suggest"
    end = f"/hub/agents/{row['session_id']}/end"
    ended = client.post(end, headers=signed)
    assert ended.json()["state"] == "ended"
    again = client.post(end, headers=signed)
    assert again.status_code == 409
    assert again.json()["detail"]["error_type"] == "no_agent"


def test_stopping_the_hub_ends_its_agents_and_gives_the_slots_back(made):
    _start(made)
    made.agents.stop()
    assert made.manager.agents["Scope 1"].state == "ended"
    # The record says the Hub stopped it, not a person.
    assert made.manager.agents["Scope 1"].ended == "the Hub was stopped"
    assert made.slot.holder is None


def test_the_hubs_key_is_set_only_with_the_installs_own_token(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from fibsem import keystore
    from fibsem.hub.server import build_hub_app, hub_auth
    from fibsem.server.pairing import OPERATOR

    kept = {}
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(keystore, "stored_secret", lambda name: kept.get(name))
    monkeypatch.setattr(keystore, "set_secret", kept.__setitem__)
    monkeypatch.setattr(keystore, "delete_secret", lambda name: kept.pop(name, None))
    monkeypatch.setattr(keystore, "store_name", lambda: "test store")
    token_file = tmp_path / "operator-token.json"
    token_file.write_text('{"token": "operator-token"}')
    auth = hub_auth(token_file, tmp_path / "paired.json")
    _, paired = auth.pairing.tokens.add("laptop", role=OPERATOR)
    hub = Hub(file=tmp_path / "hub.yaml", tokens=tmp_path / "hub")
    client = TestClient(build_hub_app(hub, auth))
    here = {"Authorization": "Bearer operator-token"}
    away = {"Authorization": f"Bearer {paired}"}
    route = "/hub/secrets/ANTHROPIC_API_KEY"

    rows = client.get("/hub/secrets", headers=here).json()
    assert [row["name"] for row in rows] == ["ANTHROPIC_API_KEY"]
    assert rows[0]["set"] is False and rows[0]["can_set"] is True
    assert client.get("/hub/secrets", headers=away).json()[0]["can_set"] is False
    assert client.put(route, json={"value": "sk-1"}, headers=away).status_code == 403
    assert client.put(route, json={"value": "sk-1"}).status_code == 401

    saved = client.put(route, json={"value": "sk-1"}, headers=here)
    assert saved.status_code == 200 and saved.json()["set"] is True
    assert "sk-1" not in saved.text
    assert "sk-1" not in client.get("/hub/secrets", headers=here).text
    other = client.put(
        "/hub/secrets/FIBSEM_SLACK_TOKEN", json={"value": "x"}, headers=here
    )
    assert other.status_code == 404
    assert client.delete(route, headers=here).json()["set"] is False


def _second_instrument(made):
    made.hub.add("Scope 2", url="https://scope-2:8010")
    made.hub.pair("Scope 2", "123456")
    return made.agents.start("Scope 2", "fibsem-agent", None, "watch", "pat")


def _renewals(made, name):
    host = "scope-1" if name == "Scope 1" else "scope-2"
    return [route for url, route in made.asked if host in url and "renew" in route]


@pytest.fixture
def two(made):
    """Two instruments with an agent each; Scope 1's gateway can be held so
    that it doesn't answer until let go."""
    import threading

    made.asked, made.hold, made.reached = [], threading.Event(), threading.Event()
    made.hold.set()
    send = made.slot.send

    def slow(url, method, route, token, body, timeout):
        made.asked.append((url, route))
        if "scope-1" in url and not made.hold.is_set():
            made.reached.set()
            made.hold.wait(10)
        return send(url, method, route, token, body, timeout)

    made.hub._send = slow
    _start(made)
    _second_instrument(made)
    yield made
    made.hold.set()
    made.agents.stop()


def test_a_gateway_that_does_not_answer_never_holds_another_instruments_renewal(two):
    two.hold.clear()
    two.now[0] += 11
    two.agents.poll(wait=False)
    assert two.reached.wait(5)
    # Scope 1's renewal still waits on its gateway; Scope 2 is renewed.
    two.agents.poll(wait=False)
    deadline = time.monotonic() + 5
    while not _renewals(two, "Scope 2") and time.monotonic() < deadline:
        time.sleep(0.01)
    assert len(_renewals(two, "Scope 2")) == 1
    # One round of an instrument at a time: nothing piles up behind the wait.
    two.agents.poll(wait=False)
    assert len(_renewals(two, "Scope 1")) == 1
    two.hold.set()
    two.agents.poll()
    assert _one(two.agents)["state"] == "running"


def test_the_agents_are_listed_while_a_gateway_answers_a_start(two):
    import threading

    two.agents.end(_one(two.agents)["session_id"], "pat")
    two.hold.clear()
    two.reached.clear()
    started = []
    starting = threading.Thread(target=lambda: started.append(_start(two)))
    starting.start()
    assert two.reached.wait(5)
    listed = []
    listing = threading.Thread(target=lambda: listed.append(two.agents.state()))
    listing.start()
    listing.join(2)
    assert listed, "the list waited on Scope 1's gateway"
    # The same instrument is not started twice meanwhile.
    with pytest.raises(GatewayRefused) as refused:
        _start(two)
    assert refused.value.error_type == "agent_running"
    two.hold.set()
    starting.join(5)
    assert started and started[0]["state"] == "running"


def test_a_start_the_gateway_refuses_leaves_the_instrument_free(made):
    made.slot.refuse["slot"] = "busy"
    with pytest.raises(GatewayRefused):
        _start(made)
    made.slot.refuse.clear()
    assert _start(made)["state"] == "running"


def test_a_keeping_that_fails_is_logged_once_and_when_it_is_over(made, caplog):
    _start(made)
    fails = [True]
    agent = made.manager.agent

    def broken(name):
        if fails[0]:
            raise RuntimeError("the record can't be read")
        return agent(name)

    made.manager.agent = broken
    with caplog.at_level("INFO", logger="fibsem.hub.agents"):
        for _ in range(3):
            made.agents.poll()
        said = [r for r in caplog.records if "fails" in r.getMessage()]
        assert len(said) == 1 and said[0].levelname == "WARNING"
        assert "the record can't be read" in said[0].getMessage()
        fails[0] = False
        made.agents.poll()
        assert any("works again" in r.getMessage() for r in caplog.records)
    assert _one(made.agents)["state"] == "running"


def test_the_ended_agents_with_no_instrument_shown_are_capped(made):
    from fibsem.hub.agents import ENDED_MAX, _Held

    _start(made)
    made.agents.end(_one(made.agents)["session_id"], "pat")
    for n in range(ENDED_MAX + 5):
        key = f"s-{n:03d}"
        made.agents._held[key] = _Held(key, None, 0.0, 0.0, 0.0, {"started": key})
        made.agents._finish(key, "it ended")
    rows = made.agents.state()["agents"]
    plain = [row["session_id"] for row in rows if row["instrument"] is None]
    assert len(plain) == ENDED_MAX
    assert "s-000" not in plain and f"s-{ENDED_MAX + 4:03d}" in plain
    # An instrument's last agent is always shown.
    assert _one(made.agents)["state"] == "ended"
