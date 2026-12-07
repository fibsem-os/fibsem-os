"""Who may do what at the gateway's routes: the operator, a hub with and
without "may start and stop apps", and nobody; pairing a hub with its grant;
connecting the host's microscope; and the desktop launch's handshake with the
gateway."""

import json

import pytest
from fastapi.testclient import TestClient

from fibsem.gateway import main as gateway_main
from fibsem.gateway.gateway import (
    OFF,
    RUNNING,
    GatewayRefused,
    GatewayState,
)
from fibsem.gateway.host import HostMicroscope
from fibsem.gateway.server import GatewayAuth, build_gateway_app
from fibsem.server.pairing import HUB, SWITCH_MODES, PairedTokens
from fibsem.tools import desktop_launch
from fibsem.tools.apps import AUTOLAMELLA

OPERATOR_TOKEN = "operator-token"


class FakeGateway:
    """Records what the routes ask for."""

    def __init__(self):
        self.calls = []
        self.refuse = None
        self.access = []

    def record_access(self, who, via, result):
        self.access.append((who, via, result))

    def state(self):
        return GatewayState(mode=OFF, version="test")

    def history(self, limit=50):
        from fibsem.gateway.gateway import History

        self.calls.append(("history", limit))
        return History()

    def _do(self, *call):
        self.calls.append(call)
        if self.refuse is not None:
            raise self.refuse
        return GatewayState(mode=call[0], version="test", who=call[1])

    def start_app(
        self,
        who,
        via,
        app=None,
        window=True,
        experiment=None,
        last=False,
        force=False,
        connect=None,
        configuration=None,
        create=False,
        settings=None,
    ):
        self.create, self.settings = create, settings
        return self._do(
            RUNNING,
            who,
            via,
            app,
            window,
            experiment,
            last,
            force,
            connect,
            configuration,
        )

    def stop(self, who, via, force=False, window=False):
        return self._do(OFF, who, via, force, window)

    def claim(self, pid, app, who, via):
        return self._do(RUNNING, who, via, pid, app)


@pytest.fixture
def setup(tmp_path):
    token_file = tmp_path / "operator-token.json"
    token_file.write_text(json.dumps({"token": OPERATOR_TOKEN}))
    auth = GatewayAuth.from_disk(token_file, tmp_path / "gateway-paired.json")
    gateway = FakeGateway()
    client = TestClient(build_gateway_app(gateway, auth))
    return client, gateway, auth


def _as(token):
    return {"Authorization": f"Bearer {token}"}


def _pair_hub(client, grants):
    opened = client.post(
        "/pairing", json={"role": HUB, "grants": grants}, headers=_as(OPERATOR_TOKEN)
    ).json()
    paired = client.post("/pair", json={"code": opened["code"], "name": "mac-mini"})
    assert paired.status_code == 200
    return paired.json()


def test_the_web_app_is_served(setup):
    # Every page path gets index.html; assets are served with their type.
    client, _, _ = setup
    for path in ("/ui", "/ui/", "/ui/microscope", "/ui/events"):
        answer = client.get(path)
        assert answer.status_code == 200
        assert "/ui/assets/index.js" in answer.text
    script = client.get("/ui/assets/index.js")
    assert script.status_code == 200
    assert "javascript" in script.headers["content-type"]
    assert client.get("/ui/assets/missing.js").status_code == 404
    outside = client.get("/ui/assets/..%2F..%2Fserver.py")
    assert "def build_server" not in outside.text


def test_the_history_takes_how_many_to_read(setup):
    client, gateway, _ = setup
    assert (
        client.get("/gateway/history", headers=_as(OPERATOR_TOKEN)).status_code == 200
    )
    assert (
        client.get("/gateway/history?limit=200", headers=_as(OPERATOR_TOKEN)).json()[
            "more"
        ]
        is False
    )
    assert gateway.calls[-2:] == [("history", 50), ("history", 200)]
    assert (
        client.get("/gateway/history?limit=0", headers=_as(OPERATOR_TOKEN)).status_code
        == 422
    )


def test_the_operator_starts_and_forces(setup):
    client, gateway, _ = setup
    r = client.post(
        "/gateway/start",
        json={"app": "autolamella", "window": False, "last": True, "force": True},
        headers={**_as(OPERATOR_TOKEN), "Sec-Fetch-Site": "same-origin"},
    )
    assert r.status_code == 200
    assert gateway.calls == [
        (
            RUNNING,
            "operator",
            "page",
            "autolamella",
            False,
            None,
            True,
            True,
            None,
            None,
        )
    ]


def test_a_start_can_name_the_configuration_to_connect(setup):
    client, gateway, _ = setup
    client.post(
        "/gateway/start",
        json={"app": "autolamella", "connect": True, "configuration": "arctis"},
        headers=_as(OPERATOR_TOKEN),
    )
    assert gateway.calls[0][-2:] == (True, "arctis")


def test_a_start_can_make_a_new_experiment(setup):
    client, gateway, _ = setup
    r = client.post(
        "/gateway/start",
        json={"app": "autolamella", "experiment": "/data/grid-4", "create": True},
        headers=_as(OPERATOR_TOKEN),
    )
    assert r.status_code == 200
    assert gateway.calls[0][5] == "/data/grid-4" and gateway.create


def test_a_start_shows_the_window_unless_asked_not_to(setup):
    client, gateway, _ = setup
    client.post(
        "/gateway/start", json={"app": "autolamella"}, headers=_as(OPERATOR_TOKEN)
    )
    assert gateway.calls[0][4] is True


def test_nobody_unpaired_reads_or_starts(setup):
    client, gateway, _ = setup
    assert client.get("/gateway").status_code == 401
    assert client.get("/gateway", headers=_as("guess")).status_code == 401
    assert client.post("/gateway/stop", json={}).status_code == 401
    assert gateway.calls == []


def test_a_hub_without_the_grant_only_reads(setup):
    client, gateway, _ = setup
    hub = _pair_hub(client, [])
    assert hub["role"] == HUB and hub["grants"] == []
    assert client.get("/gateway", headers=_as(hub["token"])).status_code == 200
    r = client.post("/gateway/stop", json={}, headers=_as(hub["token"]))
    assert (r.status_code, r.json()["detail"]["error_type"]) == (403, "no_grant")
    assert gateway.calls == []


def test_a_hub_with_the_grant_starts_but_never_forces(setup):
    client, gateway, _ = setup
    hub = _pair_hub(client, [SWITCH_MODES])
    r = client.post("/gateway/stop", json={}, headers=_as(hub["token"]))
    assert r.status_code == 200 and r.json()["who"] == "mac-mini"
    assert gateway.calls == [(OFF, "mac-mini", "hub", False, False)], "no window"
    r = client.post("/gateway/stop", json={"force": True}, headers=_as(hub["token"]))
    assert r.json()["detail"]["error_type"] == "operator_only"
    assert (
        client.post(
            "/gateway/claim",
            json={"pid": 1, "app": "autolamella"},
            headers=_as(hub["token"]),
        ).status_code
        == 403
    )
    # A hub can't open pairing or change its own grants.
    assert client.get("/pairing", headers=_as(hub["token"])).status_code == 401


def test_the_operator_takes_the_grant_back(setup):
    client, gateway, auth = setup
    hub = _pair_hub(client, [SWITCH_MODES])
    listing = client.patch(
        f"/pairing/computers/{hub['id']}",
        json={"grants": []},
        headers=_as(OPERATOR_TOKEN),
    ).json()
    assert [c["grants"] for c in listing["computers"]] == [[]]
    assert (
        client.post("/gateway/stop", json={}, headers=_as(hub["token"])).status_code
        == 403
    )
    bad = client.patch(
        f"/pairing/computers/{hub['id']}",
        json={"grants": ["vent"]},
        headers=_as(OPERATOR_TOKEN),
    )
    assert bad.status_code == 422


def test_an_app_server_pairs_no_hubs(setup):
    from fibsem.server.pairing import Pairing

    pairing = Pairing(PairedTokens(None))
    with pytest.raises(ValueError):
        pairing.open(HUB)


def test_the_operators_stop_may_close_a_window(setup):
    client, gateway, _ = setup
    r = client.post("/gateway/stop", json={}, headers=_as(OPERATOR_TOKEN))
    assert r.status_code == 200
    # Without a browser's mark it is a program with the operator token.
    assert gateway.calls == [(OFF, "operator", "program", False, True)]


def test_a_refusal_keeps_its_status(setup):
    client, gateway, _ = setup
    gateway.refuse = GatewayRefused(409, "run_in_progress", "A workflow is running.")
    r = client.post("/gateway/stop", json={}, headers=_as(OPERATOR_TOKEN))
    assert r.status_code == 409
    assert r.json()["detail"] == {
        "error_type": "run_in_progress",
        "message": "A workflow is running.",
    }


def test_grants_survive_a_restart_and_old_files_load(tmp_path):
    path = tmp_path / "paired.json"
    tokens = PairedTokens(path)
    computer, _ = tokens.add("mac-mini", HUB, grants=(SWITCH_MODES,))
    assert PairedTokens(path).computers()[0].grants == (SWITCH_MODES,)
    rows = json.loads(path.read_text())
    del rows["computers"][0]["grants"]
    path.write_text(json.dumps(rows))
    assert PairedTokens(path).computers()[0].grants == ()


class FakeCalls:
    def __init__(self, state):
        self.state = state
        self.calls = []

    def __call__(self, method, route, body=None, timeout=3.0):
        self.calls.append((method, route, body))
        if isinstance(self.state, Exception):
            raise self.state
        return self.state if route == "/gateway" else {}


@pytest.fixture
def handshake(monkeypatch):
    def use(state, take_over=True):
        calls = FakeCalls(state)
        monkeypatch.setattr(gateway_main, "call", calls)
        monkeypatch.setattr(desktop_launch, "_take_over", lambda app, state: take_over)
        monkeypatch.delenv("FIBSEM_GATEWAY", raising=False)
        return calls

    return use


def _routes(calls):
    return [(method, route) for method, route, _ in calls.calls]


def test_with_no_gateway_a_launch_opens_as_today(handshake):
    calls = handshake(None)
    assert desktop_launch.gateway_allows("autolamella", AUTOLAMELLA)
    assert _routes(calls) == [("GET", "/gateway")]


def test_a_gateway_that_doesnt_answer_changes_nothing(handshake):
    handshake(OSError("refused"))
    assert desktop_launch.gateway_allows("autolamella", AUTOLAMELLA)


def test_with_the_gateway_off_a_launch_claims_the_app(handshake):
    calls = handshake({"mode": OFF})
    assert desktop_launch.gateway_allows("autolamella", AUTOLAMELLA)
    assert _routes(calls)[-1] == ("POST", "/gateway/claim")
    assert calls.calls[-1][2]["app"] == "autolamella"


def test_a_remote_run_is_taken_over_or_left(handshake):
    calls = handshake(
        {"mode": RUNNING, "window": False, "experiment": "exp", "who": "mac-mini"},
        take_over=False,
    )
    assert not desktop_launch.gateway_allows("autolamella", AUTOLAMELLA)
    assert _routes(calls) == [("GET", "/gateway")]
    calls = handshake({"mode": RUNNING, "window": False}, take_over=True)
    assert desktop_launch.gateway_allows("autolamella", AUTOLAMELLA)
    assert _routes(calls) == [
        ("GET", "/gateway"),
        ("POST", "/gateway/stop"),
        ("POST", "/gateway/claim"),
    ]
    assert calls.calls[1][2] == {"force": True, "via": "desktop launch"}


def test_a_window_the_gateway_opened_doesnt_ask(handshake, monkeypatch):
    calls = handshake({"mode": RUNNING, "window": True})
    monkeypatch.setenv("FIBSEM_GATEWAY", "1")
    assert desktop_launch.gateway_allows("autolamella", AUTOLAMELLA)
    assert calls.calls == []


def test_a_second_launch_beside_an_open_window_opens_as_today(handshake):
    calls = handshake({"mode": RUNNING, "window": True})
    assert desktop_launch.gateway_allows("autolamella", AUTOLAMELLA)
    assert _routes(calls) == [("GET", "/gateway")]


class FakeHost:
    """The host's connection routes, as `HostMicroscope` calls them."""

    def __init__(self, up=True):
        self.up = up
        self.calls = []

    def discovery(self):
        return {"url": "http://127.0.0.1:8001", "pid": 1} if self.up else None

    def __call__(self, url, method, route, body=None):
        self.calls.append((url, method, route, body))
        if route == "/microscope/disconnect":
            raise GatewayRefused(409, "run_on", "A run is on.")
        return {"connected": route == "/microscope/connection"}


@pytest.fixture
def host_setup(tmp_path):
    token_file = tmp_path / "operator-token.json"
    token_file.write_text(json.dumps({"token": OPERATOR_TOKEN}))
    auth = GatewayAuth.from_disk(token_file, tmp_path / "gateway-paired.json")
    host = FakeHost()
    microscope = HostMicroscope(
        discovery=host.discovery, call=host, token=lambda: OPERATOR_TOKEN
    )
    client = TestClient(build_gateway_app(FakeGateway(), auth, microscope=microscope))
    return client, host


def test_the_page_connects_the_hosts_microscope_through_its_routes(host_setup):
    client, host = host_setup
    r = client.get("/gateway/microscope/connection", headers=_as(OPERATOR_TOKEN))
    assert r.json() == {"connected": True}
    r = client.post(
        "/gateway/microscope/connect",
        json={"configuration": "arctis"},
        headers=_as(OPERATOR_TOKEN),
    )
    assert r.status_code == 202
    r = client.post("/gateway/microscope/disconnect", headers=_as(OPERATOR_TOKEN))
    assert (r.status_code, r.json()["detail"]["error_type"]) == (409, "run_on")
    assert [call[1:] for call in host.calls] == [
        ("GET", "/microscope/connection", None),
        ("POST", "/microscope/connect", {"configuration": "arctis"}),
        ("POST", "/microscope/disconnect", {}),
    ]


def test_connecting_needs_the_app_running_and_the_grant(host_setup):
    client, host = host_setup
    reader = _pair_hub(client, [])
    assert (
        client.get(
            "/gateway/microscope/connection", headers=_as(reader["token"])
        ).status_code
        == 200
    )
    r = client.post("/gateway/microscope/connect", headers=_as(reader["token"]))
    assert r.json()["detail"]["error_type"] == "no_grant"
    host.up = False
    r = client.post("/gateway/microscope/connect", headers=_as(OPERATOR_TOKEN))
    assert (r.status_code, r.json()["detail"]["error_type"]) == (409, "no_app")


def test_the_operator_opens_the_apps_agent_page_signed_in(host_setup):
    # The page is the gateway's own (its calls pass through to the app); the
    # token rides in the fragment.
    client, host = host_setup
    r = client.get("/gateway/app/agent-page", headers=_as(OPERATOR_TOKEN))
    assert r.json() == {"url": f"/ui/agent#token={OPERATOR_TOKEN}"}
    switcher = _pair_hub(client, [SWITCH_MODES])
    r = client.get("/gateway/app/agent-page", headers=_as(switcher["token"]))
    assert (r.status_code, r.json()["detail"]["error_type"]) == (403, "operator_only")
    host.up = False
    r = client.get("/gateway/app/agent-page", headers=_as(OPERATOR_TOKEN))
    assert (r.status_code, r.json()["detail"]["error_type"]) == (409, "no_app")


def test_install_writes_a_startup_shortcut_running_pythonw_minimised(tmp_path):
    command = gateway_main.shortcut_command(
        tmp_path / "fibsemOS Gateway.lnk", ["--manufacturer", "Thermo"]
    )
    assert command[:2] == ["powershell", "-NoProfile"]
    script = command[-1]
    assert "pythonw" in script
    assert "-m fibsem.gateway run --minimised --manufacturer Thermo" in script
    assert str(tmp_path / "fibsemOS Gateway.lnk") in script


def test_the_app_server_and_the_gateway_share_one_paired_file(tmp_path):
    # Two processes, two stores, one file: neither loses the other's pairings.
    path = tmp_path / "paired.json"
    app_server, gateway = PairedTokens(path), PairedTokens(path)
    _, browser = app_server.add("Firefox on Windows")
    _, hub = gateway.add("mac-mini", HUB, grants=(SWITCH_MODES,))
    assert app_server.match(hub).role == HUB
    assert gateway.match(browser).name == "Firefox on Windows"
    assert {c.name for c in PairedTokens(path).computers()} == {
        "Firefox on Windows",
        "mac-mini",
    }
    app_server.remove(app_server.match(hub).id)
    assert gateway.match(hub) is None


class FakeAgent:
    """Records what the agent routes ask for."""

    def __init__(self):
        self.calls = []
        self.refuse = None

    def state(self):
        from fibsem.gateway.agent import AgentState

        return AgentState(microscope="arctis-pc")

    def in_use(self):
        return None

    def own_running(self):
        return None

    def playbooks(self):
        return [{"name": "default"}]

    def configuration(self, name):
        if self.refuse is not None:
            raise self.refuse
        return {"playbook": {"name": name}}

    def start(self, playbook, goal, level, who, via, budget_usd=None, replace=False):
        self.calls.append(
            ("start", playbook, goal, level, who, via, budget_usd, replace)
        )
        return self.state()

    def resume(self, session_id, level, who, via, budget_usd=None, replace=False):
        self.calls.append(("resume", session_id, level, who, via, budget_usd, replace))
        return self.state()

    def end(self, who, via, stop_app=False, force=False, window=False):
        self.calls.append(("end", who, via, stop_app, force, window))
        return self.state()


@pytest.fixture
def with_agent(setup, tmp_path):
    _, gateway, auth = setup
    agent = FakeAgent()
    return TestClient(build_gateway_app(gateway, auth, agent)), agent


def test_the_operator_starts_and_ends_the_agent(with_agent):
    client, agent = with_agent
    r = client.post(
        "/gateway/agent/start",
        json={"playbook": "overnight", "goal": " Mill 01 ", "level": "assist"},
        headers=_as(OPERATOR_TOKEN),
    )
    assert r.status_code == 200 and r.json()["microscope"] == "arctis-pc"
    r = client.post(
        "/gateway/agent/end", json={"stop_app": True}, headers=_as(OPERATOR_TOKEN)
    )
    assert r.status_code == 200
    assert agent.calls == [
        ("start", "overnight", "Mill 01", "assist", "operator", "program", None, False),
        ("end", "operator", "program", True, False, True),
    ]


def test_a_start_with_no_playbook_takes_the_default_and_checks_the_budget(with_agent):
    client, agent = with_agent
    for budget in ("lots", -1):
        r = client.post(
            "/gateway/agent/start",
            json={"budget_usd": budget},
            headers=_as(OPERATOR_TOKEN),
        )
        assert r.json()["detail"]["error_type"] == "bad_budget"
    client.post(
        "/gateway/agent/start",
        json={"budget_usd": "7.5", "replace": True},
        headers=_as(OPERATOR_TOKEN),
    )
    assert agent.calls == [
        ("start", "fibsem-agent", None, "watch", "operator", "program", 7.5, True)
    ]


def test_the_operator_resumes_a_session(with_agent):
    client, agent = with_agent
    r = client.post("/gateway/agent/resume", json={}, headers=_as(OPERATOR_TOKEN))
    assert r.json()["detail"]["error_type"] == "no_session"
    r = client.post(
        "/gateway/agent/resume",
        json={"session_id": "abc", "budget_usd": "lots"},
        headers=_as(OPERATOR_TOKEN),
    )
    assert r.json()["detail"]["error_type"] == "bad_budget"
    r = client.post(
        "/gateway/agent/resume",
        json={"session_id": "abc", "level": "assist", "budget_usd": 3},
        headers=_as(OPERATOR_TOKEN),
    )
    assert r.status_code == 200
    assert agent.calls == [
        ("resume", "abc", "assist", "operator", "program", 3.0, False)
    ]


def test_a_hub_needs_the_grant_to_resume_the_agent(with_agent):
    client, agent = with_agent
    reader = _pair_hub(client, [])
    r = client.post(
        "/gateway/agent/resume",
        json={"session_id": "abc"},
        headers=_as(reader["token"]),
    )
    assert r.status_code == 403
    assert agent.calls == []


def test_a_hub_needs_the_grant_to_start_the_agent(with_agent):
    client, agent = with_agent
    reader = _pair_hub(client, [])
    assert client.get("/gateway/agent", headers=_as(reader["token"])).status_code == 200
    r = client.post("/gateway/agent/start", json={}, headers=_as(reader["token"]))
    assert r.status_code == 403
    switcher = _pair_hub(client, [SWITCH_MODES])
    r = client.post("/gateway/agent/end", json={}, headers=_as(switcher["token"]))
    assert r.status_code == 200
    assert agent.calls == [("end", "mac-mini", "hub", False, False, False)]
    r = client.post(
        "/gateway/agent/end", json={"force": True}, headers=_as(switcher["token"])
    )
    assert r.json()["detail"]["error_type"] == "operator_only"


def test_the_playbooks_routes(with_agent):
    client, agent = with_agent
    assert client.get("/gateway/agent/playbooks").status_code == 401
    r = client.get("/gateway/agent/playbooks", headers=_as(OPERATOR_TOKEN))
    assert r.json() == [{"name": "default"}]
    r = client.get("/gateway/agent/playbooks/default", headers=_as(OPERATOR_TOKEN))
    assert r.json() == {"playbook": {"name": "default"}}
    agent.refuse = GatewayRefused(422, "bad_playbook", "No playbook 'x'")
    r = client.get("/gateway/agent/playbooks/x", headers=_as(OPERATOR_TOKEN))
    assert (r.status_code, r.json()["detail"]["error_type"]) == (422, "bad_playbook")


def test_without_an_agent_there_are_no_agent_routes(setup):
    client, _, _ = setup
    assert client.get("/gateway/agent", headers=_as(OPERATOR_TOKEN)).status_code == 404


def test_only_the_operator_stops_or_restarts_the_gateway(tmp_path):
    token_file = tmp_path / "operator-token.json"
    token_file.write_text(json.dumps({"token": OPERATOR_TOKEN}))
    auth = GatewayAuth.from_disk(token_file, tmp_path / "gateway-paired.json")
    quits = []
    client = TestClient(build_gateway_app(FakeGateway(), auth, on_quit=quits.append))
    hub = _pair_hub(client, [SWITCH_MODES])
    r = client.post("/gateway/quit", json={}, headers=_as(hub["token"]))
    assert r.status_code == 403 and quits == []
    assert client.post(
        "/gateway/quit", json={}, headers=_as(OPERATOR_TOKEN)
    ).json() == {
        "stopping": True,
        "restart": False,
    }
    client.post("/gateway/quit", json={"restart": True}, headers=_as(OPERATOR_TOKEN))
    assert quits == [False, True]


def test_without_a_quit_the_gateway_has_no_quit_route(setup):
    client, _, _ = setup
    r = client.post("/gateway/quit", json={}, headers=_as(OPERATOR_TOKEN))
    assert r.status_code in (404, 405)


def test_show_brings_the_window_forward_for_the_operator_only(tmp_path):
    from fastapi.testclient import TestClient

    from fibsem.gateway.gateway import Gateway
    from fibsem.gateway.server import GatewayAuth, build_gateway_app

    auth = GatewayAuth.from_disk(tmp_path / "token.json", tmp_path / "paired.json")
    asked = []
    app = build_gateway_app(
        Gateway(home=tmp_path, discovery=lambda: None),
        auth,
        on_show=lambda: asked.append(1) or True,
    )
    client = TestClient(app)
    r = client.post("/gateway/show", headers={"Authorization": f"Bearer {auth.token}"})
    assert r.json() == {"shown": True} and asked == [1]
    assert client.post("/gateway/show").status_code in (401, 403)
    bare = TestClient(build_gateway_app(Gateway(home=tmp_path), auth))
    r = bare.post("/gateway/show", headers={"Authorization": f"Bearer {auth.token}"})
    assert r.json() == {"shown": False}


@pytest.fixture
def with_defaults(tmp_path):
    token_file = tmp_path / "operator-token.json"
    token_file.write_text(json.dumps({"token": OPERATOR_TOKEN}))
    auth = GatewayAuth.from_disk(token_file, tmp_path / "gateway-paired.json")
    path = tmp_path / "gateway-defaults.json"
    app = build_gateway_app(FakeGateway(), auth, defaults_file=path)
    return TestClient(app), path


def test_the_operator_saves_the_pages_defaults(with_defaults):
    client, path = with_defaults
    first = client.get("/gateway/defaults", headers=_as(OPERATOR_TOKEN)).json()
    assert first["configuration"] is None and first["connect"] is True
    assert first["level"] is None and first["budget_usd"] is None
    saved = {
        "configuration": "arctis.yaml",
        "connect": False,
        "app": "autolamella",
        "window": False,
        "playbook": "autolamella-lead",
        "level": "drive",
        "budget_usd": "20",
    }
    r = client.put("/gateway/defaults", json=saved, headers=_as(OPERATOR_TOKEN))
    assert r.status_code == 200 and r.json()["budget_usd"] == 20.0
    read = client.get("/gateway/defaults", headers=_as(OPERATOR_TOKEN)).json()
    assert {k: read[k] for k in saved} == {**saved, "budget_usd": 20.0}
    assert read["apps"]["autolamella"]["playbook"] == "autolamella-lead"
    assert json.loads(path.read_text())["level"] == "drive"


def test_each_app_keeps_its_own_defaults(with_defaults):
    """An app for another instrument keeps its playbook and settings apart."""
    client, _ = with_defaults
    put = lambda body: client.put(
        "/gateway/defaults", json=body, headers=_as(OPERATOR_TOKEN)
    )
    assert (
        put({"app": "autolamella", "playbook": "autolamella-lead"}).status_code == 200
    )
    r = put(
        {
            "app": "other",
            "playbook": "other-playbook",
            "window": False,
            "settings": {"url": "http://127.0.0.1:9000"},
        }
    )
    assert r.status_code == 200, r.text
    read = client.get("/gateway/defaults", headers=_as(OPERATOR_TOKEN)).json()
    assert read["app"] == "other"
    assert read["apps"]["autolamella"]["playbook"] == "autolamella-lead"
    assert read["apps"]["other"]["settings"] == {"url": "http://127.0.0.1:9000"}


def test_defaults_refuse_what_the_page_could_not_use(with_defaults):
    client, path = with_defaults
    for body, kind in (
        ({"level": "off"}, "bad_level"),
        ({"budget_usd": "-1"}, "bad_budget"),
        ({"budget_usd": "lots"}, "bad_budget"),
        ({"colour": "blue"}, "bad_defaults"),
    ):
        r = client.put("/gateway/defaults", json=body, headers=_as(OPERATOR_TOKEN))
        assert (r.status_code, r.json()["detail"]["error_type"]) == (422, kind)
    assert not path.exists()


def test_only_the_operator_saves_defaults(with_defaults):
    client, path = with_defaults
    hub = _pair_hub(client, [SWITCH_MODES])
    assert client.get("/gateway/defaults", headers=_as(hub["token"])).status_code == 200
    r = client.put("/gateway/defaults", json={}, headers=_as(hub["token"]))
    assert r.status_code == 403 and not path.exists()


def test_a_broken_defaults_file_reads_as_none_saved(with_defaults):
    client, path = with_defaults
    path.write_text("{not json")
    r = client.get("/gateway/defaults", headers=_as(OPERATOR_TOKEN))
    assert r.status_code == 200 and r.json()["app"] is None


def test_secrets_say_where_a_key_is_never_what(with_defaults, monkeypatch):
    from fibsem import keystore

    client, _ = with_defaults
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-not-a-real-key")
    monkeypatch.delenv("FIBSEM_SLACK_TOKEN", raising=False)
    monkeypatch.setattr(keystore, "stored_secret", lambda name: None)
    r = client.get("/gateway/secrets", headers=_as(OPERATOR_TOKEN))
    assert "sk-not-a-real-key" not in r.text
    rows = {row["name"]: row for row in r.json()}
    assert rows["ANTHROPIC_API_KEY"]["set"] is True
    assert rows["ANTHROPIC_API_KEY"]["source"] == "environment"
    assert rows["FIBSEM_SLACK_TOKEN"]["about"] == keystore.KEYS["FIBSEM_SLACK_TOKEN"]
    assert (
        rows["FIBSEM_SLACK_TOKEN"]["set"],
        rows["FIBSEM_SLACK_TOKEN"]["source"],
    ) == (
        False,
        None,
    )
    assert rows["FIBSEM_SLACK_TOKEN"]["can_set"] is True
    assert client.get("/gateway/secrets").status_code == 401


def test_the_agent_page_opens_with_no_app_while_the_agent_host_runs():
    from fibsem.gateway.gateway import GatewayRefused

    microscope = HostMicroscope(
        discovery=lambda: None,
        token=lambda: "op",
        agent_host=lambda: {"url": "http://127.0.0.1:8030", "pid": 5},
    )
    assert microscope.agent_page() == "/ui/agent#token=op"
    with pytest.raises(GatewayRefused):
        HostMicroscope(discovery=lambda: None, token=lambda: "op").agent_page()


# -- keys set on the page: write-only, at this PC only --------------------------


class _Store:
    def __init__(self):
        self.kept = {}

    def get_password(self, service, name):
        return self.kept.get((service, name))

    def set_password(self, service, name, value):
        self.kept[(service, name)] = value

    def delete_password(self, service, name):
        del self.kept[(service, name)]


@pytest.fixture
def keys(with_defaults, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from fibsem import keystore

    store = _Store()
    monkeypatch.setattr(keystore, "_store", lambda: store)
    monkeypatch.setattr(keystore, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setenv("FIBSEM_HOME", str(tmp_path / "home"))
    for name in ("ANTHROPIC_API_KEY", "FIBSEM_SLACK_TOKEN", "NOTEBOOK_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / "home" / "agent").mkdir(parents=True)
    (tmp_path / "home" / "agent" / "mcp.yaml").write_text(
        "notebook:\n  url: https://notebook.example/mcp\n"
        "  token: NOTEBOOK_TOKEN\n  tools: [search]\n",
        encoding="utf-8",
    )
    client, _ = with_defaults
    return client, store


def test_the_operator_at_this_pc_sets_a_key_never_reading_it_back(keys):
    from fibsem import keystore

    client, store = keys
    r = client.put(
        "/gateway/secrets/NOTEBOOK_TOKEN",
        json={"value": " tok-not-real \n"},
        headers=_as(OPERATOR_TOKEN),
    )
    assert r.status_code == 200, r.text
    assert "tok-not-real" not in r.text
    assert r.json()["set"] is True
    assert store.kept[(keystore.SERVICE, "NOTEBOOK_TOKEN")] == "tok-not-real"
    assert keystore.pinned("NOTEBOOK_TOKEN") == ["https://notebook.example"]
    rows = client.get("/gateway/secrets", headers=_as(OPERATOR_TOKEN))
    assert "tok-not-real" not in rows.text
    notebook = {row["name"]: row for row in rows.json()}["NOTEBOOK_TOKEN"]
    assert notebook["connectors"] == ["notebook"]
    assert notebook["sent_to"] == ["https://notebook.example"]
    r = client.delete("/gateway/secrets/NOTEBOOK_TOKEN", headers=_as(OPERATOR_TOKEN))
    assert r.status_code == 200 and r.json()["set"] is False
    assert store.kept == {}


def test_keys_refuse_other_names_and_the_pairing_tokens(keys):
    client, store = keys
    for name, error in (
        ("SOME_OTHER_KEY", "bad_key_name"),
        ("FIBSEM_OPERATOR_TOKEN", "bad_key_name"),
    ):
        r = client.put(
            f"/gateway/secrets/{name}", json={"value": "x"}, headers=_as(OPERATOR_TOKEN)
        )
        assert (r.status_code, r.json()["detail"]["error_type"]) == (422, error)
    r = client.put(
        "/gateway/secrets/ANTHROPIC_API_KEY",
        json={"value": "a\nb"},
        headers=_as(OPERATOR_TOKEN),
    )
    assert r.status_code == 422
    assert store.kept == {}


def test_only_the_operator_at_this_pc_sets_keys(keys):
    client, store = keys
    hub = _pair_hub(client, [])
    opened = client.post(
        "/pairing", json={"role": "operator"}, headers=_as(OPERATOR_TOKEN)
    ).json()
    # A computer paired as operator, named as this PC's operator is.
    paired = client.post("/pair", json={"code": opened["code"], "name": "operator"})
    assert paired.status_code == 200, paired.text
    for token in (hub["token"], paired.json()["token"]):
        r = client.put(
            "/gateway/secrets/ANTHROPIC_API_KEY",
            json={"value": "sk-x"},
            headers=_as(token),
        )
        assert r.status_code == 403, r.text
        assert (
            client.delete(
                "/gateway/secrets/ANTHROPIC_API_KEY", headers=_as(token)
            ).status_code
            == 403
        )
    rows = client.get("/gateway/secrets", headers=_as(paired.json()["token"])).json()
    assert {row["can_set"] for row in rows} == {False}
    assert store.kept == {}


# -- connectors (mcp.yaml) on the page ------------------------------------------


def _paired_operator(client):
    opened = client.post(
        "/pairing", json={"role": "operator"}, headers=_as(OPERATOR_TOKEN)
    ).json()
    paired = client.post("/pair", json={"code": opened["code"], "name": "laptop"})
    return paired.json()["token"]


def test_an_operator_edits_a_url_connector_checked_as_the_agent_reads_it(
    keys, tmp_path
):
    import yaml

    client, _ = keys
    file = tmp_path / "home" / "agent" / "mcp.yaml"
    listed = client.get("/gateway/connectors", headers=_as(OPERATOR_TOKEN)).json()
    assert [row["name"] for row in listed["connectors"]] == ["notebook"]
    assert listed["connectors"][0]["problem"] is None
    laptop = _paired_operator(client)
    entry = {"url": "https://notebook.example/mcp", "level": "watch", "tools": "all"}
    r = client.put(
        "/gateway/connectors/notebook", json={"entry": entry}, headers=_as(laptop)
    )
    assert r.status_code == 200, r.text
    assert yaml.safe_load(file.read_text())["notebook"] == entry
    assert (file.parent / "mcp.yaml.bak").is_file()
    # A connector that wouldn't load isn't saved.
    r = client.put(
        "/gateway/connectors/notebook",
        json={"entry": {"url": "ftp://x", "tools": "all"}},
        headers=_as(laptop),
    )
    assert (r.status_code, r.json()["detail"]["error_type"]) == (422, "bad_connector")
    assert yaml.safe_load(file.read_text())["notebook"] == entry
    hub = _pair_hub(client, [])
    assert (
        client.get("/gateway/connectors", headers=_as(hub["token"])).status_code == 403
    )


def test_a_command_connector_is_changed_only_at_this_pc_once_confirmed(keys, tmp_path):
    import yaml

    client, _ = keys
    file = tmp_path / "home" / "agent" / "mcp.yaml"
    entry = {"command": ["python", "tool.py"], "tools": ["run"]}
    laptop = _paired_operator(client)
    r = client.put(
        "/gateway/connectors/tool", json={"entry": entry}, headers=_as(laptop)
    )
    assert (r.status_code, r.json()["detail"]["error_type"]) == (403, "at_this_pc_only")
    r = client.put(
        "/gateway/connectors/tool", json={"entry": entry}, headers=_as(OPERATOR_TOKEN)
    )
    assert (r.status_code, r.json()["detail"]["error_type"]) == (428, "confirm_command")
    assert "python tool.py" in r.json()["detail"]["message"]
    assert "tool" not in yaml.safe_load(file.read_text())
    r = client.put(
        "/gateway/connectors/tool",
        json={"entry": entry, "confirm": "python tool.py"},
        headers=_as(OPERATOR_TOKEN),
    )
    assert r.status_code == 200, r.text
    assert yaml.safe_load(file.read_text())["tool"] == entry
    # The same command again needs no confirm; removing it is this PC's too.
    entry["tools"] = ["run", "stop"]
    r = client.put(
        "/gateway/connectors/tool", json={"entry": entry}, headers=_as(OPERATOR_TOKEN)
    )
    assert r.status_code == 200
    assert (
        client.delete("/gateway/connectors/tool", headers=_as(laptop)).status_code
        == 403
    )
    assert (
        client.post("/gateway/connectors/tool/test", headers=_as(laptop)).status_code
        == 403
    )
    r = client.delete("/gateway/connectors/tool", headers=_as(OPERATOR_TOKEN))
    assert r.status_code == 200 and "tool" not in yaml.safe_load(file.read_text())


# -- this PC ---------------------------------------------------------------------


def test_this_pc_settings_and_who_may_change_them(keys, tmp_path, monkeypatch):
    from fibsem import config

    kept = {"prefs": config.UserPreferences()}
    monkeypatch.setattr(config, "load_user_preferences", lambda: kept["prefs"])
    monkeypatch.setattr(
        config, "save_user_preferences", lambda p: kept.__setitem__("prefs", p)
    )
    client, _ = keys
    shown = client.get("/gateway/this-pc", headers=_as(OPERATOR_TOKEN)).json()
    assert shown == {
        "microscope": True,
        "allow_local_agents": False,
        "port": 8010,
        "update_check": False,
        "hub_remote": "drive",
        "at_this_pc": True,
    }
    laptop = _paired_operator(client)
    r = client.put(
        "/gateway/this-pc",
        json={"port": 8020, "microscope": False},
        headers=_as(laptop),
    )
    assert r.status_code == 200, r.text
    assert kept["prefs"].install.gateway.port == 8020
    assert kept["prefs"].install.app_server.microscope is False
    assert r.json()["at_this_pc"] is False
    # Agents without a click: the operator at this PC only.
    r = client.put(
        "/gateway/this-pc", json={"allow_local_agents": True}, headers=_as(laptop)
    )
    assert (r.status_code, r.json()["detail"]["error_type"]) == (403, "at_this_pc_only")
    r = client.put(
        "/gateway/this-pc",
        json={"allow_local_agents": True},
        headers=_as(OPERATOR_TOKEN),
    )
    assert r.status_code == 200
    assert kept["prefs"].install.app_server.allow_local_agents is True
    for bad in ({"port": 80}, {"port": "8010"}, {"other": 1}, {"microscope": 1}, {}):
        r = client.put("/gateway/this-pc", json=bad, headers=_as(OPERATOR_TOKEN))
        assert r.status_code == 422, bad
    hub = _pair_hub(client, [])
    assert client.get("/gateway/this-pc", headers=_as(hub["token"])).status_code == 403


def test_library_changes_through_the_gateway_go_in_history():
    from types import SimpleNamespace

    from fibsem.gateway.server import _record_library

    kept = []
    gateway = SimpleNamespace(record_access=lambda *a: kept.append(a))
    auth = SimpleNamespace(
        operator=lambda token: "operator" if token == "op" else None,
        hub=lambda token: SimpleNamespace(name="lab-hub") if token == "hub" else None,
    )

    def record(method, path, status, token, via="page"):
        _record_library(gateway, auth, method, path, status, token, via)

    record("PUT", "/app/library/playbooks/autolamella", 200, "op")
    record("PUT", "/app/library/skills/milling", 200, "op", "program")
    record("DELETE", "/app/library/agents/checker", 200, "hub", "program")
    # Reads, refusals and other routes are not changes.
    record("GET", "/app/library/playbooks/autolamella", 200, "op")
    record("PUT", "/app/library/playbooks/x", 403, "op")
    record("PUT", "/app/agent/level", 200, "op")
    assert kept == [
        ("operator", "page", "saved playbook autolamella"),
        ("operator", "program", "saved skill milling"),
        ("lab-hub", "hub", "removed subagent checker"),
    ]


def test_history_says_whether_the_operator_used_the_page_or_a_program():
    from fibsem.gateway.gateway import asked_from

    assert asked_from({"sec-fetch-site": "same-origin"}) == "page"
    for headers in ({}, {"sec-fetch-site": "cross-site"}, {"sec-fetch-site": "none"}):
        assert asked_from(headers) == "program"


def test_a_connector_that_fails_its_test_says_the_error_under_the_group(
    keys, monkeypatch
):
    """The MCP client fails inside a task group: the page said only
    "ExceptionGroup"."""
    from fibsem.ai.agent import extra_mcp

    class Group(Exception):
        def __init__(self, *errors):
            super().__init__("unhandled errors in a TaskGroup")
            self.exceptions = errors

    class HTTPStatusError(Exception):
        pass

    async def refused(server, secrets):
        raise Group(Group(HTTPStatusError("Client error '401 Unauthorized'")))

    from fibsem.gateway import settings

    monkeypatch.setenv("NOTEBOOK_TOKEN", "not-a-real-token")
    monkeypatch.setattr(extra_mcp, "_tools_of", refused)
    monkeypatch.setattr(
        settings, "_status", lambda url, token: "401" if token else "400"
    )
    client, _ = keys
    r = client.post("/gateway/connectors/notebook/test", headers=_as(OPERATOR_TOKEN))
    assert r.status_code == 502, r.text
    said = r.json()["detail"]["message"]
    assert "HTTPStatusError: Client error '401 Unauthorized'" in said
    assert "answers 401 with the token and 400 without it" in said
    assert "not-a-real-token" not in said


def test_the_test_asks_the_address_itself_with_and_without_the_token():
    """The notebook answered 400 with an empty body; the MCP client
    keeps no status, so the Test asks the address for it."""
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from fibsem.gateway import settings

    seen = []

    class Notebook(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(self.headers.get("Authorization"))
            self.rfile.read(int(self.headers["Content-Length"]))
            if self.headers.get("Authorization") == "Bearer good":
                code, body = 200, b"{}"
            elif self.headers.get("Authorization"):
                code, body = 400, b"echo Bearer bad"
            else:
                code, body = 401, b""
            self.send_response(code)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Notebook)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/mcp"
        assert settings._answers(url, "bad") == (
            "The address answers 400 (echo Bearer …) with the token and "
            "401 (empty) without it."
        )
        assert settings._answers(url, "") == "The address answers 401 (empty)."
        assert settings._status(url, "good") == "200"
        assert seen == ["Bearer bad", None, None, "Bearer good"]
    finally:
        server.shutdown()
        server.server_close()
