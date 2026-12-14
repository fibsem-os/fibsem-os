"""A browser paired with ``agent-hub pair --admin`` changes the agents' setup
as the Hub's own page does: what an agent may be given, how many run, the
library, the keys and the connectors at an address. Never a connector that runs
a program here, and only this computer's own token pairs one."""

import pytest
from fastapi.testclient import TestClient

from fibsem.hub import main as hub_main
from fibsem.hub.history import HubHistory
from fibsem.hub.hub import Hub
from fibsem.hub.server import ADMIN, build_hub_app, hub_auth
from fibsem.server.pairing import OPERATOR


@pytest.fixture
def page(tmp_path):
    token_file = tmp_path / "operator-token.json"
    token_file.write_text('{"token": "operator-token"}')
    auth = hub_auth(token_file, tmp_path / "paired.json")
    hub = Hub(file=tmp_path / "hub.yaml", tokens=tmp_path / "hub")
    history = HubHistory(tmp_path / "history.jsonl")
    client = TestClient(build_hub_app(hub, auth, history=history))
    _, paired = auth.pairing.tokens.add("laptop", role=OPERATOR)
    here = {"Authorization": "Bearer operator-token"}
    away = {"Authorization": f"Bearer {paired}"}
    return client, here, away, history


def _paired_admin(client, here, name="admin laptop"):
    opened = client.post("/pairing", json={"grants": [ADMIN]}, headers=here)
    assert opened.status_code == 200 and opened.json()["grants"] == [ADMIN]
    answer = client.post("/pair", json={"code": opened.json()["code"], "name": name})
    assert answer.status_code == 200 and answer.json()["grants"] == [ADMIN]
    return {"Authorization": f"Bearer {answer.json()['token']}"}


def test_an_admin_browser_changes_the_agents_setup(page):
    client, here, away, history = page
    admin = _paired_admin(client, here)

    assert client.get("/hub/agent-settings", headers=admin).json()["at_this_pc"]
    assert not client.get("/hub/agent-settings", headers=away).json()["at_this_pc"]
    saved = client.put(
        "/hub/agent-settings", json={"allowed_sites": ["pypi.org"]}, headers=admin
    )
    assert saved.status_code == 200, saved.text
    assert saved.json()["allowed_sites"] == ["pypi.org"]

    route = "/app/library/skills/admin-test-skill"
    assert client.post(route, headers=away).status_code == 403
    assert client.post(route, headers=admin).status_code == 200
    assert client.delete(route, headers=admin).status_code == 200

    lines = history.read()["events"]
    assert [line["who"] for line in lines[:3]] == ["admin laptop"] * 3


@pytest.fixture
def keys(monkeypatch):
    from fibsem import keystore

    kept = {}
    monkeypatch.delenv("NOTEBOOK_TOKEN", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(keystore, "stored_secret", lambda name: kept.get(name))
    monkeypatch.setattr(keystore, "set_secret", kept.__setitem__)
    monkeypatch.setattr(keystore, "delete_secret", lambda name: kept.pop(name, None))
    monkeypatch.setattr(keystore, "store_name", lambda: "test store")
    return kept


def test_an_admin_browser_sets_keys_and_connectors_at_an_address(page, keys):
    client, here, away, _ = page
    admin = _paired_admin(client, here)
    entry = {
        "url": "https://notebook.example/mcp",
        "token": "NOTEBOOK_TOKEN",
        "level": "watch",
        "tools": "all",
    }
    route = "/hub/connectors/hub-notebook"
    assert client.put(route, json={"entry": entry}, headers=away).status_code == 403
    saved = client.put(route, json={"entry": entry}, headers=admin)
    assert saved.status_code == 200, saved.text

    rows = client.get("/hub/secrets", headers=admin).json()
    assert all(row["can_set"] for row in rows)
    assert not any(
        row["can_set"] for row in client.get("/hub/secrets", headers=away).json()
    )
    key = "/hub/secrets/NOTEBOOK_TOKEN"
    assert client.put(key, json={"value": "nb-1"}, headers=away).status_code == 403
    assert client.put(key, json={"value": "nb-1"}, headers=admin).status_code == 200
    assert keys["NOTEBOOK_TOKEN"] == "nb-1"
    api = "/hub/secrets/ANTHROPIC_API_KEY"
    assert client.put(api, json={"value": "sk-1"}, headers=admin).status_code == 200
    assert client.delete(route, headers=admin).status_code == 200


def test_an_admin_browser_never_adds_or_removes_a_program_here(page, keys):
    client, here, _, _ = page
    admin = _paired_admin(client, here)
    # Its page still shows programs as changed only at this computer.
    assert client.get("/hub/connectors", headers=admin).json()["at_this_pc"] is False
    entry = {"command": ["python", "-m", "server"], "level": "watch", "tools": "all"}
    route = "/hub/connectors/local-tool"
    refused = client.put(
        route, json={"entry": entry, "confirm": "python -m server"}, headers=admin
    )
    assert refused.status_code == 403, refused.text
    made = client.put(
        route, json={"entry": entry, "confirm": "python -m server"}, headers=here
    )
    assert made.status_code == 200, made.text
    assert client.delete(route, headers=admin).status_code == 403
    assert client.delete(route, headers=here).status_code == 200


def test_only_this_computers_token_pairs_an_admin_browser(page):
    client, here, away, _ = page
    refused = client.post("/pairing", json={"grants": [ADMIN]}, headers=away)
    assert refused.status_code == 403
    assert refused.json()["detail"]["error_type"] == "at_this_pc_only"
    # A paired browser can't give itself the grant either.
    (laptop,) = client.get("/pairing", headers=here).json()["computers"]
    route = f"/pairing/computers/{laptop['id']}"
    assert (
        client.patch(route, json={"grants": [ADMIN]}, headers=away).status_code == 403
    )
    # Nor can an admin browser make another one.
    admin = _paired_admin(client, here)
    assert (
        client.post("/pairing", json={"grants": [ADMIN]}, headers=admin).status_code
        == 403
    )
    # A gateway's grant means nothing here.
    other = client.post("/pairing", json={"grants": ["switch_modes"]}, headers=here)
    assert other.status_code == 422
    # Anyone signed in may take it away, as they may unpair.
    computers = client.get("/pairing", headers=here).json()["computers"]
    (made,) = [c for c in computers if c["grants"] == [ADMIN]]
    route = f"/pairing/computers/{made['id']}"
    assert client.patch(route, json={"grants": []}, headers=away).status_code == 200
    assert (
        client.get("/hub/agent-settings", headers=admin).json()["at_this_pc"] is False
    )


def test_agent_hub_pair_admin_asks_for_the_grant(monkeypatch, capsys):
    asked = []

    def ask(route, method="GET", body=None):
        asked.append((route, method, body))
        return {"code": "1234"}

    monkeypatch.setattr(hub_main, "_ask", ask)
    assert hub_main.main(["pair", "--admin"]) == 0
    assert asked == [("/pairing", "POST", {"role": "operator", "grants": [ADMIN]})]
    assert "admin browser: 1234" in capsys.readouterr().out
    asked.clear()
    assert hub_main.main(["pair"]) == 0
    assert asked == [("/pairing", "POST", {"role": "operator", "grants": []})]
