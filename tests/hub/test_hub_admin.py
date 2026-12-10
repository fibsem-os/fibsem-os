"""A browser paired with ``agent-hub pair --admin`` changes the agents' setup
as the Hub's own page does: what an agent may be given, how many run, and the
library. Never the keys or the connectors, and only this computer's own token
pairs one."""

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


def test_an_admin_browser_never_sets_keys_or_connectors(page):
    client, here, away, _ = page
    admin = _paired_admin(client, here)
    assert client.get("/hub/connectors", headers=admin).json()["at_this_pc"] is False
    connector = client.put(
        "/hub/connectors/nb",
        json={"entry": {"url": "https://x.example"}},
        headers=admin,
    )
    assert connector.status_code == 403
    key = client.put(
        "/hub/secrets/ANTHROPIC_API_KEY", json={"value": "sk"}, headers=admin
    )
    assert key.status_code == 403
    rows = client.get("/hub/secrets", headers=admin).json()
    assert not any(row["can_set"] for row in rows)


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
