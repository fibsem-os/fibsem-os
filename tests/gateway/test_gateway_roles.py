"""What this computer is for, and the parts of the gateway it runs."""

import json

import pytest
from fastapi.testclient import TestClient

from fibsem import config
from fibsem.gateway import device_server, roles
from fibsem.gateway import main as gateway_main
from fibsem.gateway.server import GatewayAuth, build_gateway_app
from tests.gateway.test_gateway_routes import OPERATOR_TOKEN, FakeGateway, _as


@pytest.fixture
def preferences(monkeypatch, tmp_path):
    kept = config.UserPreferences()
    monkeypatch.setattr(config, "load_user_preferences", lambda: kept)
    monkeypatch.setattr(config, "update_user_preferences", lambda change: change(kept))
    monkeypatch.setattr(device_server, "CONFIG_FILE", tmp_path / "device-server.yaml")
    return kept


@pytest.fixture
def client(preferences, tmp_path):
    token_file = tmp_path / "operator-token.json"
    token_file.write_text(json.dumps({"token": OPERATOR_TOKEN}))
    auth = GatewayAuth.from_disk(token_file, tmp_path / "gateway-paired.json")
    gateway = FakeGateway()
    return TestClient(build_gateway_app(gateway, auth)), gateway


def test_until_a_role_is_picked_every_part_runs_as_before(preferences):
    assert roles.parts() == dict.fromkeys(roles.PARTS, True)
    state = roles.state(lambda: [])
    assert state["role"] is None and state["suggested"] == "microscope"


def test_a_computer_with_devices_and_no_configuration_is_offered_device(
    preferences,
):
    device_server.CONFIG_FILE.write_text("hardware: {devices: []}\n")
    assert roles.suggested(lambda: []) == "device"
    assert roles.suggested(lambda: [{"name": "arctis"}]) == "microscope"


@pytest.mark.parametrize(
    "role, on",
    [
        ("microscope", {"app", "agent", "device_computers"}),
        ("device", {"devices"}),
        ("hub", set()),
    ],
)
def test_a_role_sets_its_parts(preferences, role, on):
    assert {k for k, v in roles.choose(role).items() if v} == on
    assert preferences.install.gateway.role == role


def test_a_microscope_computer_keeps_its_own_device_server(preferences):
    device_server.CONFIG_FILE.write_text("hardware: {devices: []}\n")
    assert roles.choose("microscope")["devices"] is True


def test_bad_roles_and_parts_are_refused(preferences):
    for bad in ("laptop", None, 3):
        with pytest.raises(roles.RoleRefused):
            roles.choose(bad)
    for bad in ({}, {"window": True}, {"app": "yes"}, []):
        with pytest.raises(roles.RoleRefused):
            roles.set_parts(bad)
    assert roles.parts() == dict.fromkeys(roles.PARTS, True)


def test_the_operator_at_this_computer_picks_the_role_and_parts(client):
    page, gateway = client
    r = page.put("/gateway/role", json={"role": "device"}, headers=_as(OPERATOR_TOKEN))
    assert r.status_code == 200, r.text
    assert r.json()["role"] == "device" and r.json()["parts"]["app"] is False
    r = page.put("/gateway/parts", json={"agent": True}, headers=_as(OPERATOR_TOKEN))
    assert r.json()["parts"]["agent"] is True
    assert [a[2] for a in gateway.access] == [
        "chose the role device",
        "turned agent on",
    ]


def test_a_part_that_is_off_refuses_its_starts(client, preferences):
    page, _ = client
    roles.set_parts({"app": False, "agent": False})
    r = page.post(
        "/gateway/start", json={"app": "autolamella"}, headers=_as(OPERATOR_TOKEN)
    )
    assert r.status_code == 409 and r.json()["detail"]["error_type"] == "part_off"


def test_only_the_operator_at_this_computer_changes_them(client):
    page, _ = client
    opened = page.post(
        "/pairing", json={"role": "operator"}, headers=_as(OPERATOR_TOKEN)
    ).json()
    paired = page.post("/pair", json={"code": opened["code"], "name": "laptop"}).json()
    for route, body in (
        ("/gateway/role", {"role": "hub"}),
        ("/gateway/parts", {"app": False}),
    ):
        r = page.put(route, json=body, headers=_as(paired["token"]))
        assert r.status_code == 403
        assert r.json()["detail"]["error_type"] == "at_this_pc_only"
    assert (
        page.post("/gateway/hub/open", headers=_as(paired["token"])).status_code == 403
    )
    assert roles.parts()["app"] is True


class Part:
    def __init__(self):
        self.calls = []

    def ensure(self):
        self.calls.append("ensure")

    def turn_off(self):
        self.calls.append("off")

    def pause(self):
        self.calls.append("pause")

    def listed(self):
        return [{"kind": "here"}]

    def state(self):
        return [{"kind": "remote"}]


def test_only_the_parts_that_are_on_are_started(preferences):
    agent, devices, others = Part(), Part(), Part()
    gateway_main._run_parts(agent, devices, others)
    assert (agent.calls, devices.calls, others.calls) == (
        ["ensure"],
        ["ensure"],
        ["ensure"],
    )
    roles.choose("device")
    gateway_main._run_parts(agent, devices, others)
    assert agent.calls == ["ensure"]
    assert devices.calls[-1] == "ensure" and others.calls[-1] == "pause"
    assert gateway_main._device_servers(devices, others) == [{"kind": "here"}]
    roles.choose("hub")
    gateway_main._run_parts(agent, devices, others)
    assert devices.calls[-1] == "off"
    assert gateway_main._device_servers(devices, others) == []


def test_watching_other_computers_pauses_and_comes_back(tmp_path):
    from tests.gateway.test_gateway_device_servers import CONFIG, _watcher

    path = tmp_path / "sem.yaml"
    path.write_text(CONFIG)
    servers, _ = _watcher(path)
    servers._every_s = 0.01
    servers.pause()  # never watched: nothing to stop
    servers.ensure()
    first = servers._thread
    servers.check()
    assert servers.state()
    servers.pause()
    assert servers.state() == [] and servers._thread is None
    assert "*" in servers._tunnels.closed
    assert not first.is_alive()
    servers.ensure()
    assert servers._thread is not None and servers._thread is not first
    servers.close()


def test_a_device_server_turned_off_starts_again_once_back_on(tmp_path):
    started = []
    process = device_server.DeviceServerProcess(
        "python", config=tmp_path / "device-server.yaml", home=tmp_path
    )
    process.start = lambda: started.append(1)
    process._settings = lambda: {}
    process.ensure()
    process.ensure()
    assert started == [1]
    process.turn_off()
    process.ensure()
    assert started == [1, 1]
