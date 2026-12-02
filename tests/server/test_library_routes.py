"""``/app/library`` on the Agent Server, its one server: the shipped
playbooks, skills and subagents beside the lab's own; only the operator edits,
an edit to a shipped one saving the lab's copy, and removes the lab's."""

import pytest
from fastapi.testclient import TestClient

from fibsem.ai.agent import library, sources
from fibsem.server import AuthConfig
from fibsem.server.access.levels import AgentLevel
from fibsem.server.agent.host import build_agent_host

AGENT, OPERATOR = "agent-token", "operator-token"
OPERATOR_HEADERS = {"Authorization": f"Bearer {OPERATOR}"}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("FIBSEM_HOME", str(tmp_path / "state"))
    auth = AuthConfig(token=AGENT, operator_token=OPERATOR, level=AgentLevel.WATCH)
    app = build_agent_host(auth, tmp_path / "host")
    client = TestClient(app, raise_server_exceptions=False)
    client.headers["Authorization"] = f"Bearer {AGENT}"
    yield client
    app.state.host.close()


def test_the_app_server_doesn_t_serve_it(client):
    from fibsem.applications.autolamella.server import AutoLamellaAppContext
    from fibsem.server import build_server
    from tests.run_state import stub_session

    app = build_server(
        None,
        app_context=AutoLamellaAppContext(stub_session()),
        auth=AuthConfig(token=AGENT, operator_token=OPERATOR),
        serve_microscope=False,
    )
    answer = TestClient(app).get("/app/library/playbooks", headers=OPERATOR_HEADERS)
    assert answer.status_code == 404


def _error(response):
    return response.status_code, response.json()["detail"]["error_type"]


def test_the_shipped_ones_are_listed_and_only_the_agents_skills(client):
    shipped = client.get("/app/library/playbooks").json()["items"]
    assert "fibsem-agent" in [p["name"] for p in shipped]
    assert all(p["shipped"] and not p["lab"] for p in shipped)
    assert all(p["description"] for p in shipped)
    assert _error(client.get("/app/library/profiles")) == (422, "invalid")
    rows = client.get("/app/library/skills").json()["items"]
    # front matter Claude Code reads, with a colon in a value, still describes
    assert all(s["description"] for s in rows)
    skills = [s["name"] for s in rows]
    assert "autolamella-lead" in skills
    # the checkout's skills for developers aren't the agent's
    assert "review-changes" not in skills
    playbooks = client.get("/app/library/playbooks").json()["items"]
    assert "autolamella-correlative" in [p["name"] for p in playbooks]
    assert _error(client.get("/app/library/hooks")) == (422, "invalid")


def test_an_edit_to_a_shipped_one_saves_the_labs_copy(client):
    shipped = client.get("/app/library/playbooks/autolamella")
    assert shipped.json()["source"] == "shipped"
    # the agent can read but not edit
    assert (
        client.put(
            "/app/library/playbooks/autolamella", json={"text": "description: x\n"}
        ).status_code
        == 403
    )
    saved = client.put(
        "/app/library/playbooks/autolamella",
        json={"text": "description: Ours.\nskills: [autolamella]\n"},
        headers=OPERATOR_HEADERS,
    )
    assert saved.status_code == 200, saved.text
    assert (saved.json()["source"], saved.json()["lab"]) == ("lab", True)
    assert str(sources.lab_folder("playbooks")) in saved.json()["path"]
    listed = client.get("/app/library/playbooks").json()["items"]
    row = next(p for p in listed if p["name"] == "autolamella")
    assert (row["description"], row["lab"], row["shipped"]) == ("Ours.", True, True)
    # the shipped one still reads as shipped
    assert (
        "Ours."
        not in client.get("/app/library/playbooks/autolamella?source=shipped").json()[
            "text"
        ]
    )

    removed = client.delete(
        "/app/library/playbooks/autolamella", headers=OPERATOR_HEADERS
    )
    assert removed.json() == {
        "name": "autolamella",
        "description": None,
        "lab": False,
        "shipped": True,
    }
    assert client.get("/app/library/playbooks/autolamella").json()["source"] == (
        "shipped"
    )


def test_a_file_that_would_not_load_is_refused_and_the_old_one_kept(client):
    before = client.get("/app/library/playbooks/fibsem-agent").json()["text"]
    for text in (
        "budget: 5\n",
        "session:\n  mode: everything\n",
        "session:\n  effort: huge\n",
        "skills: [no-such-skill]\n",
    ):
        refused = client.put(
            "/app/library/playbooks/fibsem-agent",
            json={"text": text},
            headers=OPERATOR_HEADERS,
        )
        assert _error(refused) == (422, "invalid"), text
    after = client.get("/app/library/playbooks/fibsem-agent").json()
    # refused, nothing was copied: the shipped one is still the one used
    assert (after["text"], after["source"]) == (before, "shipped")

    refused = client.put(
        "/app/library/playbooks/autolamella",
        json={"text": "extends: no-such-playbook\n"},
        headers=OPERATOR_HEADERS,
    )
    assert _error(refused) == (422, "invalid")
    assert library.read("playbooks", "autolamella").source == "shipped"


def test_a_skill_is_copied_as_its_folder_and_needs_front_matter(client):
    refused = client.put(
        "/app/library/skills/screen-grids",
        json={"text": "No front matter."},
        headers=OPERATOR_HEADERS,
    )
    assert _error(refused) == (422, "invalid")
    assert not (sources.lab_folder("skills") / "screen-grids").exists()
    saved = client.put(
        "/app/library/skills/screen-grids",
        json={"text": "---\nname: screen-grids\ndescription: Ours.\n---\n\nBody.\n"},
        headers=OPERATOR_HEADERS,
    )
    assert saved.json()["text"].endswith("Body.\n")
    assert (sources.lab_folder("skills") / "screen-grids" / "SKILL.md").is_file()
    # the shipped base skill's own text saves as it is
    text = library.read("skills", "fibsem-agent").text
    resaved = client.put(
        "/app/library/skills/fibsem-agent",
        json={"text": text},
        headers=OPERATOR_HEADERS,
    )
    assert resaved.status_code == 200, resaved.text
    assert client.delete(
        "/app/library/skills/screen-grids", headers=OPERATOR_HEADERS
    ).json()["shipped"]
    assert not (sources.lab_folder("skills") / "screen-grids").exists()


def test_names_are_checked(client):
    for name in ("../etc", "a/b", "x.", ""):
        with pytest.raises(library.LibraryError):
            library.read("skills", name)
    assert _error(client.get("/app/library/skills/x.")) == (422, "invalid")
    # nothing shipped and nothing of the lab's by that name
    assert _error(
        client.put(
            "/app/library/playbooks/nothing",
            json={"text": "description: x\n"},
            headers=OPERATOR_HEADERS,
        )
    ) == (404, "not_found")
    assert _error(
        client.delete("/app/library/playbooks/fibsem-agent", headers=OPERATOR_HEADERS)
    ) == (404, "not_found")


def test_the_forms_choices(client):
    options = client.get("/app/library/options").json()
    assert options["levels"] == ["watch", "assist", "drive"]
    # Each built-in hook with the instrument kind whose tools it fires on; an
    # app's hooks are its playbook's own.
    hooks = {o["when"]: o for o in options["reminders"]}
    assert hooks["before_milling"] == {
        "when": "before_milling",
        "label": "Before milling",
        "instrument": "fibsem",
    }
    assert hooks["hardware_error"]["instrument"] == ""
    assert "setup_placement" not in hooks
    assert "autolamella-lead" in options["skills"]
    assert "autolamella" in options["playbooks"]
    # A playbook's instrument kind, from what it extends: the form offers its reminders.
    autolamella = client.get("/app/library/playbooks/autolamella").json()
    assert autolamella["instrument"] == "fibsem"
    own = {h["when"]: h for h in autolamella["hooks"]}
    assert own["setup_placement"]["label"] == "Placing a lamella at Setup"
    # A playbook that extends it has its hooks too.
    correlative = client.get("/app/library/playbooks/autolamella-correlative").json()
    assert "polishing_pass" in [h["when"] for h in correlative["hooks"]]
    assert client.get("/app/library/playbooks/fibsem-experiment").json()["hooks"] == []


def test_a_form_saves_settings_and_keeps_what_it_doesnt_show(client):
    shipped = client.get("/app/library/playbooks/fibsem-agent").json()
    data = dict(shipped["data"])
    assert data["session"]["mode"] == "files"
    # left empty: left out; an unknown setting dropped
    data["session"] = {**data["session"], "level": "assist", "max_turns": 60}
    data["session"].update(model="", colour="blue")
    saved = client.put(
        "/app/library/playbooks/fibsem-agent",
        json={"data": data},
        headers=OPERATOR_HEADERS,
    )
    assert saved.status_code == 200, saved.text
    got = saved.json()
    assert got["source"] == "lab"
    session = got["data"]["session"]
    assert session["level"] == "assist" and session["max_turns"] == 60
    assert "model" not in session and "colour" not in session
    # the rules and reminders as they were, in the documented order
    assert got["data"]["rules"] == shipped["data"]["rules"]
    assert got["data"]["reminders"] == shipped["data"]["reminders"]
    assert got["text"].index("description:") < got["text"].index("session:")
    assert got["text"].index("session:") < got["text"].index("rules:")

    refused = client.put(
        "/app/library/playbooks/autolamella",
        json={"data": {"reminders": {"nowhen": "x"}}},
        headers=OPERATOR_HEADERS,
    )
    assert _error(refused) == (422, "invalid")


def test_the_operator_makes_a_new_one(client):
    assert client.post("/app/library/playbooks/ours").status_code == 403
    for kind in ("playbooks", "skills"):
        made = client.post(f"/app/library/{kind}/ours", headers=OPERATOR_HEADERS)
        assert made.status_code == 200, made.text
        assert made.json()["source"] == "lab"
        listed = client.get(f"/app/library/{kind}").json()["items"]
        row = next(i for i in listed if i["name"] == "ours")
        assert (row["lab"], row["shipped"]) == (True, False)
        assert row["description"]
        again = client.post(f"/app/library/{kind}/ours", headers=OPERATOR_HEADERS)
        assert _error(again) == (409, "exists")
    # a name fibsemOS already ships is edited, not made again
    taken = client.post("/app/library/playbooks/autolamella", headers=OPERATOR_HEADERS)
    assert _error(taken) == (409, "exists")
    # the new playbook loads as one
    assert library.read("playbooks", "ours").data == {
        "description": "What this playbook is for.",
        "extends": "fibsem-agent",
    }


def test_subagents_are_edited_through_their_settings(client):
    rows = client.get("/app/library/agents").json()["items"]
    assert "autolamella-verifier" in [r["name"] for r in rows]
    options = client.get("/app/library/options").json()
    assert "autolamella-verifier" in options["agents"]
    assert "mcp__fibsem__app_get_status" in options["tools"]
    shipped = client.get("/app/library/agents/autolamella-verifier").json()
    assert shipped["data"]["description"] and shipped["data"]["prompt"]
    assert isinstance(shipped["data"]["tools"], list)
    # a tool fibsemOS doesn't have is refused, with the reason
    data = dict(shipped["data"], tools=["mcp__fibsem__vent_now"])
    refused = client.put(
        "/app/library/agents/autolamella-verifier",
        json={"data": data},
        headers=OPERATOR_HEADERS,
    )
    assert _error(refused) == (422, "invalid")
    assert "vent_now" in refused.json()["detail"]["message"]
    # an edit to a shipped one saves the lab's copy
    data = dict(shipped["data"], model="opus")
    saved = client.put(
        "/app/library/agents/autolamella-verifier",
        json={"data": data},
        headers=OPERATOR_HEADERS,
    )
    assert saved.status_code == 200, saved.text
    assert saved.json()["source"] == "lab"
    assert saved.json()["data"]["model"] == "opus"
    assert saved.json()["data"]["prompt"] == shipped["data"]["prompt"]
    assert (sources.lab_folder("agents") / "autolamella-verifier.md").is_file()
    # a new one starts from a file that passes its checks
    made = client.post("/app/library/agents/my-checker", headers=OPERATOR_HEADERS)
    assert made.status_code == 200, made.text
    assert made.json()["data"]["tools"] == ["mcp__fibsem__app_get_status"]


def test_a_playbook_says_where_each_session_setting_comes_from(client):
    found = client.get("/app/library/playbooks/autolamella").json()["session"]
    assert found["max_budget_usd"] == {"value": 500, "source": "fibsem-agent"}
    saved = client.put(
        "/app/library/playbooks/autolamella",
        json={"text": "extends: fibsem-agent\nsession:\n  max_turns: 9\n"},
        headers=OPERATOR_HEADERS,
    ).json()["session"]
    assert saved["max_turns"] == {"value": 9, "source": "autolamella"}
    assert saved["mode"] == {"value": "files", "source": "fibsem-agent"}
    assert client.get("/app/library/skills/fibsem-agent").json()["session"] is None
