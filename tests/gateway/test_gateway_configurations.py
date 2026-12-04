"""The gateway's Configurations window: the list (rename, duplicate, make
default, take off, add a file), and one file's microscope, device computers
and devices, saved by changing only the lines that change."""

import json

import pytest
from fastapi.testclient import TestClient

import fibsem.config as cfg
from fibsem.gateway import configurations
from fibsem.gateway.device_servers import EntryRefused
from fibsem.gateway.server import GatewayAuth, build_gateway_app
from tests.gateway.test_gateway_device_servers import CONFIG
from tests.gateway.test_gateway_routes import (
    OPERATOR_TOKEN,
    FakeGateway,
    _as,
    _pair_hub,
)

COMMENTED = """\
version: 2
info:
    name: sem                          # a descriptive name
    ip_address: 192.168.0.1            # the microscope computer
    manufacturer: Thermo               # its maker
hardware:
    devices:
      - name: stage
        enabled:      true             # the stage
      - name: ion
        type: beam
        enabled:      true             # the ion column
      - name: fm
        enabled:      true             # the METEOR
        driver:       remote           # served from its own computer
        address:      127.0.0.1
        port:         8765
defaults:
    apply_on_connect: false
"""


def _body(described, **devices):
    """The window's save body for *described*, with *devices* changed."""
    rows = []
    for device in described["devices"]:
        rows.append(dict(device, **devices.get(device["name"], {})))
    return {
        "microscope": described["microscope"],
        "computers": described["computers"],
        "devices": rows,
    }


@pytest.fixture
def sem(tmp_path):
    path = tmp_path / "sem.yaml"
    path.write_text(CONFIG)
    return path


def test_a_configuration_is_described_for_the_window(sem):
    sem.write_text(
        CONFIG.replace("- name: spare\n", "- name: spare\n      type: stage\n")
    )
    described = configurations.describe(sem)
    assert described["editable"] is None
    assert described["microscope"]["manufacturer"] == "Demo"
    assert described["microscope"]["simulator"] is True
    # A switched-off device keeps its computer, so a save doesn't drop it.
    assert {c["key"]: c["serves"] for c in described["computers"]} == {
        "127.0.0.1:8765": ["fm"],
        "192.168.0.30:8766": ["afm"],
        "192.168.0.40:8767": ["spare"],
    }
    tunnel = described["computers"][0]["tunnel"]
    assert tunnel == "meteor@meteor-pc"
    devices = {d["name"]: d for d in described["devices"]}
    assert devices["spare"]["on"] is False
    assert devices["electron"]["served_from"] is None
    assert devices["afm"]["served_from"] == "192.168.0.30:8766"


def test_saving_what_was_read_writes_nothing(sem):
    configurations.save(sem, _body(configurations.describe(sem)))
    assert sem.read_text() == CONFIG
    assert not sem.with_name("sem.yaml.bak").exists()


def test_a_save_changes_only_its_lines_and_keeps_comments(tmp_path):
    path = tmp_path / "sem.yaml"
    path.write_text(COMMENTED)
    described = configurations.describe(path)
    # "Thermo" is read as the drivers spell it, and not rewritten for it.
    assert described["microscope"]["manufacturer"] == "ThermoFisher"
    body = _body(described, ion={"on": False})
    body["microscope"]["ip_address"] = "10.0.0.5"
    configurations.save(path, body)
    lines = path.read_text().splitlines()
    assert "    ip_address: 10.0.0.5               # the microscope computer" in lines
    assert "    manufacturer: Thermo               # its maker" in lines
    assert "        enabled:      false            # the ion column" in lines
    assert path.with_name("sem.yaml.bak").read_text() == COMMENTED
    changed = [a for a, b in zip(COMMENTED.splitlines(), lines) if a != b]
    assert len(changed) == 2


def test_an_older_remote_entry_is_rewritten_when_its_computer_changes(tmp_path):
    path = tmp_path / "sem.yaml"
    path.write_text(COMMENTED)
    body = _body(configurations.describe(path))
    body["computers"][0]["tunnel"] = "meteor@meteor-pc"
    configurations.save(path, body)
    text = path.read_text()
    assert "driver:" not in text and "address:      127.0.0.1" not in text
    fm = {d["name"]: d for d in configurations.describe(path)["devices"]}["fm"]
    assert fm["served_from"] == "127.0.0.1:8765" and fm["on"] is True
    assert configurations.describe(path)["computers"][0]["tunnel"] == "meteor@meteor-pc"


def test_a_new_computer_and_device_are_added(sem):
    body = _body(configurations.describe(sem), electron={"served_from": None})
    body["computers"].append(
        {"key": "new-1", "address": "192.168.6.30", "port": 8768, "tunnel": None}
    )
    body["devices"].append(
        {"name": "probe", "type": "manipulator", "on": True, "served_from": "new-1"}
    )
    configurations.save(sem, body)
    described = configurations.describe(sem)
    probe = {d["name"]: d for d in described["devices"]}["probe"]
    assert probe == {
        "name": "probe",
        "type": "manipulator",
        "on": True,
        "served_from": "192.168.6.30:8768",
    }
    assert sem.read_text().startswith(CONFIG.rstrip("\n").rsplit("\n", 4)[0])


def test_a_device_moved_back_to_the_microscope_loses_its_remote(sem):
    configurations.save(
        sem, _body(configurations.describe(sem), afm={"served_from": None})
    )
    text = sem.read_text()
    assert "192.168.0.30" not in text and "- name: afm" in text


@pytest.mark.parametrize(
    "change, words",
    [
        ({"microscope": {"ip_address": "not an address!"}}, "host name"),
        ({"computers": [{"key": "x", "address": "pc", "port": "nine"}]}, "number"),
        (
            {
                "computers": [
                    {
                        "key": "x",
                        "address": "pc",
                        "port": 8,
                        "tunnel": "-oProxyCommand=x",
                    }
                ]
            },
            "user@host",
        ),
        (
            {"devices": [{"name": "fm", "type": "fm", "on": True, "served_from": "y"}]},
            "not listed",
        ),
        ({"devices": [{"name": "new", "type": "toaster", "on": True}]}, "kind"),
        (
            {"devices": [{"name": "fm", "type": "fm"}, {"name": "fm", "type": "fm"}]},
            "Two",
        ),
    ],
)
def test_a_bad_save_is_refused_and_writes_nothing(sem, change, words):
    with pytest.raises(EntryRefused, match=words):
        configurations.save(sem, change)
    assert sem.read_text() == CONFIG


def test_test_connections_tries_each_place_its_own_way():
    tried = []

    def tcp(address, port, timeout):
        tried.append(("tcp", address, port))
        return True, "answered in 1 ms"

    def health(url, timeout):
        tried.append(("health", url))
        return False, "didn't answer"

    def ssh(destination, timeout):
        tried.append(("ssh", destination))
        return True, "ssh answered"

    answer = configurations.test(
        {
            "microscope": {"ip_address": "10.0.0.5", "manufacturer": "Thermo"},
            "computers": [
                {"key": "a", "address": "192.168.6.30", "port": 8768},
                {
                    "key": "b",
                    "address": "127.0.0.1",
                    "port": 8765,
                    "tunnel": "u@meteor",
                },
                {
                    "key": "c",
                    "address": "127.0.0.1",
                    "port": 8770,
                    "tunnel": "u@watched",
                },
            ],
        },
        watched=lambda key: {"status": "running"} if key == "127.0.0.1:8770" else None,
        tcp=tcp,
        health=health,
        ssh=ssh,
    )
    assert answer["microscope"] == {"ok": True, "detail": "answered in 1 ms"}
    assert answer["computers"]["a"]["ok"] is False
    assert answer["computers"]["b"]["ok"] is True
    assert answer["computers"]["c"] == {
        "ok": True,
        "detail": "answers through its tunnel",
    }
    assert sorted(tried) == [
        ("health", "http://192.168.6.30:8768"),
        ("ssh", "u@meteor"),
        ("tcp", "10.0.0.5", 7520),
    ]


def test_a_simulator_has_nothing_to_reach():
    answer = configurations.test(
        {"microscope": {"manufacturer": "Demo"}},
        tcp=lambda *a: pytest.fail("a simulator is not reached"),
    )
    assert answer["microscope"]["ok"] is True


@pytest.fixture
def listed(tmp_path, monkeypatch):
    """The configurations list in *tmp_path*, with two files."""
    first, second = tmp_path / "first.yaml", tmp_path / "second.yaml"
    first.write_text(CONFIG)
    second.write_text(CONFIG)
    configurations_ = {"first": {"path": str(first)}, "second": {"path": str(second)}}
    monkeypatch.setattr(cfg, "USER_CONFIGURATIONS", configurations_)
    monkeypatch.setattr(
        cfg,
        "USER_CONFIGURATIONS_YAML",
        {"configurations": configurations_, "default": "first"},
    )
    monkeypatch.setattr(
        cfg, "USER_CONFIGURATIONS_PATH", str(tmp_path / "user-configurations.yaml")
    )
    return tmp_path


def _names():
    return {c["name"]: c["default"] for c in cfg.saved_configurations()}


def test_the_list_is_renamed_copied_defaulted_and_trimmed(listed):
    cfg.rename_configuration("first", "sem")
    assert _names() == {"sem": True, "second": False}
    copy = cfg.duplicate_configuration("second", "second copy")
    assert copy == str(listed / "second-copy.yaml")
    assert (listed / "second-copy.yaml").read_text() == CONFIG
    with pytest.raises(ValueError, match="already exists"):
        cfg.duplicate_configuration("second", "second-copy")
    cfg.make_default_configuration("second")
    with pytest.raises(ValueError, match="default"):
        cfg.remove_configuration("second")
    cfg.remove_configuration("sem")
    assert "sem" not in _names()
    assert (listed / "first.yaml").exists()


def test_the_list_is_read_fresh_before_each_edit(listed):
    # Another process listed one since this one imported fibsem.config.
    (listed / "user-configurations.yaml").write_text(
        json.dumps(
            {
                "configurations": {
                    "first": {"path": str(listed / "first.yaml")},
                    "theirs": {"path": str(listed / "second.yaml")},
                },
                "default": "first",
            }
        )
    )
    cfg.rename_configuration("first", "mine")
    assert _names() == {"mine": True, "theirs": False}


def test_a_file_is_added_once_and_a_stranger_refused(listed):
    other = listed / "other.yaml"
    other.write_text(CONFIG)
    assert cfg.add_configuration_file(str(other)) == "other"
    assert cfg.add_configuration_file(str(other)) == "other"
    note = listed / "notes.yaml"
    note.write_text("shopping: [milk]\n")
    with pytest.raises(ValueError, match="no microscope configuration"):
        cfg.add_configuration_file(str(note))
    with pytest.raises(ValueError, match="no configuration file"):
        cfg.add_configuration_file(str(listed / "missing.yaml"))


class _Gateway(FakeGateway):
    def refresh_facts(self):
        return {}


@pytest.fixture
def routes(tmp_path, listed):
    token_file = tmp_path / "operator-token.json"
    token_file.write_text(json.dumps({"token": OPERATOR_TOKEN}))
    auth = GatewayAuth.from_disk(token_file, tmp_path / "gateway-paired.json")
    gateway = _Gateway()
    return TestClient(build_gateway_app(gateway, auth)), gateway


def test_the_window_reads_saves_and_lists_through_the_routes(routes, listed):
    client, gateway = routes
    me = _as(OPERATOR_TOKEN)
    described = client.get("/gateway/configurations/first", headers=me).json()
    body = _body(described, afm={"on": False})
    saved = client.put("/gateway/configurations/first", json=body, headers=me)
    assert saved.status_code == 200
    afm = {d["name"]: d for d in saved.json()["devices"]}["afm"]
    assert afm["on"] is False
    renamed = client.post(
        "/gateway/configurations/first/rename", json={"to": "sem"}, headers=me
    )
    assert renamed.status_code == 200
    assert _names() == {"sem": True, "second": False}
    refused = client.delete("/gateway/configurations/sem", headers=me)
    assert (
        refused.status_code == 422 and "default" in refused.json()["detail"]["message"]
    )
    assert client.get("/gateway/configurations/gone", headers=me).status_code == 404
    assert len(gateway.access) == 2


def test_a_hub_can_neither_read_nor_edit_a_configuration(routes, listed):
    client, _ = routes
    hub = _as(_pair_hub(client, [])["token"])
    assert client.get("/gateway/configurations/first", headers=hub).status_code == 403
    assert (
        client.put("/gateway/configurations/first", json={}, headers=hub).status_code
        == 403
    )
    assert (
        client.post("/gateway/configurations/first/default", headers=hub).status_code
        == 403
    )
    assert (listed / "first.yaml").read_text() == CONFIG
