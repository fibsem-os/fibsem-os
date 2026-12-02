"""``/app/knowledge`` on the gateway, in front of an App Server, and the
knowledge tools: the agent and the operator write, only the operator removes,
nothing answers the agent at Off, and a Hub only reads."""

import asyncio
import json

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from fibsem import knowledge
from fibsem.applications.autolamella.server import AutoLamellaAppContext
from fibsem.applications.autolamella.structures import Experiment
from fibsem.client import tools
from fibsem.gateway.passthrough import PassThrough
from fibsem.gateway.server import GatewayAuth, build_gateway_app
from fibsem.server import AuthConfig, build_server
from fibsem.server.access.levels import AgentLevel
from fibsem.server.pairing import HUB, PairedTokens, Pairing
from fibsem.server.pairing import OPERATOR as OPERATOR_ROLE
from tests.run_state import stub_session

AGENT, OPERATOR = "agent-token", "operator-token"


@pytest.fixture
def server(tmp_path, monkeypatch):
    """The gateway in front of an App Server over an open experiment holding
    one large figure, its knowledge base under a state root of its own."""
    monkeypatch.setenv("FIBSEM_HOME", str(tmp_path / "state"))
    host = stub_session()
    host.experiment = Experiment(path=tmp_path, name="Grid-03")
    folder = tmp_path / "Grid-03"
    folder.mkdir()
    Image.fromarray(np.zeros((1200, 2400, 3), np.uint8)).save(folder / "figure.png")
    auth = AuthConfig(token=AGENT, operator_token=OPERATOR, level=AgentLevel.WATCH)
    app = build_server(
        None,
        app_context=AutoLamellaAppContext(host),
        auth=auth,
        serve_microscope=False,
    )
    passthrough = PassThrough(
        lambda: "http://app",
        transport=httpx.ASGITransport(app=app),
        secret=lambda: None,
    )
    gateway_auth = GatewayAuth(
        token=OPERATOR,
        pairing=Pairing(
            PairedTokens(tmp_path / "paired.json"), roles=(OPERATOR_ROLE, HUB)
        ),
    )
    gateway = build_gateway_app(object(), gateway_auth, passthrough=passthrough)
    client = TestClient(gateway, raise_server_exceptions=False)
    client.gateway_auth = gateway_auth
    client.headers["Authorization"] = f"Bearer {AGENT}"
    return client, host, auth


def _as_operator():
    return {"Authorization": f"Bearer {OPERATOR}"}


def _error(response):
    return response.status_code, response.json()["detail"]["error_type"]


def test_the_agent_writes_an_entry_and_reads_it_back(server):
    client, _, _ = server
    written = client.post(
        "/app/knowledge",
        json={"section": "instrument", "title": "10 pA worn", "text": "Use 30 pA."},
    )
    assert written.status_code == 200, written.text
    entry = written.json()["entry"]
    assert (entry["by"], entry["status"], entry["lasts"], entry["edited"]) == (
        "agent",
        "to review",
        "ongoing",
        False,
    )
    # the experiment is kept by name, as a tag; nothing in the entry points into it
    assert entry["tags"] == {"session": "Grid-03"}
    assert "Grid-03" not in entry["path"]

    index = client.get("/app/knowledge").json()
    assert [row["title"] for row in index["entries"]] == ["10 pA worn"]
    assert index["entries"][0]["by"] == "agent"
    read = client.get(f"/app/knowledge/instrument/{entry['id']}").json()
    assert read["entry"]["text"] == "Use 30 pA." and read["pictures"] is None


def test_the_operator_s_write_says_so_and_an_edit_is_marked(server):
    client, _, _ = server
    entry = client.post(
        "/app/knowledge",
        json={"section": "sample", "sample": "yeast", "title": "Fast", "text": "1.4x"},
    ).json()["entry"]
    edited = client.post(
        "/app/knowledge",
        headers=_as_operator(),
        json={
            "section": "sample",
            "sample": "yeast",
            "id": entry["id"],
            "title": "Mills fast",
            "text": "About 1.4x the estimate.",
        },
    ).json()["entry"]
    assert (edited["title"], edited["by"]) == ("Mills fast", "agent")
    assert edited["edited"] is True and edited["edited_by"] == "operator"
    assert edited["status"] == "kept"

    own = client.post(
        "/app/knowledge",
        headers=_as_operator(),
        json={"section": "instrument", "title": "Stage drifts", "text": "x"},
    ).json()["entry"]
    assert own["by"] == "operator" and own["edited"] is False
    assert own["status"] == "kept"


def test_only_the_operator_keeps_or_resolves_an_entry(server):
    client, _, _ = server
    entry = client.post(
        "/app/knowledge",
        json={
            "section": "instrument",
            "title": "10 pA aperture down",
            "text": "Use 30 pA.",
            "lasts": "until fixed",
            "remind": "The 10 pA aperture is down: use 30 pA.",
        },
    ).json()["entry"]
    assert entry["remind"] == "The 10 pA aperture is down: use 30 pA."
    path = f"/app/knowledge/instrument/{entry['id']}"
    assert _error(client.post(f"{path}/keep")) == (403, "operator_only")
    assert _error(client.post(f"{path}/resolve")) == (403, "operator_only")
    kept = client.post(f"{path}/keep", headers=_as_operator()).json()["entry"]
    assert kept["status"] == "kept"
    listed = client.get("/app/knowledge", params={"status": "kept"}).json()
    assert [row["id"] for row in listed["entries"]] == [entry["id"]]
    resolved = client.post(f"{path}/resolve", headers=_as_operator()).json()["entry"]
    assert resolved["resolved"]
    assert client.get("/app/knowledge").json()["entries"] == []
    every = client.get("/app/knowledge", params={"resolved": True}).json()
    assert every["entries"][0]["resolved"] is True


def test_an_entry_keeps_where_it_came_from_as_ids_and_names(server, tmp_path):
    client, _, auth = server
    (tmp_path / "Grid-03" / "experiment.yaml").write_text(
        "_id: exp-1234\nname: Grid-03\n"
    )
    auth.agent_session = {"session_id": "agent-5678"}
    entry = client.post(
        "/app/knowledge",
        json={
            "section": "instrument",
            "title": "Curtains",
            "text": "x",
            "item": "Lamella-02",
            "images": ["figure.png"],
        },
    ).json()["entry"]
    assert entry["source"] == {
        "experiment_id": "exp-1234",
        "agent_session": "agent-5678",
        "item": "Lamella-02",
        "images": {"figure.png": "figure.png"},
    }
    assert str(tmp_path / "Grid-03") not in json.dumps(entry["source"])


def test_a_playbook_entry_is_filed_under_its_playbook(server):
    client, _, _ = server
    entry = client.post(
        "/app/knowledge",
        json={
            "section": "playbook",
            "playbook": "autolamella-correlative",
            "sample": "HeLa GFP",
            "title": "Spot burn before FM",
            "text": "x",
        },
    ).json()["entry"]
    assert entry["tags"] == {
        "sample": "hela-gfp",
        "playbook": "autolamella-correlative",
        "session": "Grid-03",
    }
    index = client.get("/app/knowledge", params={"sample": "hela-gfp"}).json()
    assert index["playbooks"] == ["autolamella-correlative"]
    assert [row["id"] for row in index["entries"]] == [entry["id"]]
    got = client.get(
        f"/app/knowledge/playbook/{entry['id']}",
        params={"playbook": "autolamella-correlative"},
    )
    assert got.status_code == 200


def test_only_the_operator_removes_an_entry(server):
    client, _, _ = server
    entry = client.post(
        "/app/knowledge", json={"section": "instrument", "title": "Old", "text": "x"}
    ).json()["entry"]
    path = f"/app/knowledge/instrument/{entry['id']}"
    assert _error(client.delete(path)) == (403, "operator_only")
    removed = client.delete(path, headers=_as_operator())
    assert removed.status_code == 200
    assert removed.json()["entry"]["title"] == "Old"
    assert client.get("/app/knowledge").json()["entries"] == []
    assert _error(client.delete(path, headers=_as_operator())) == (404, "not_found")


def test_at_off_the_agent_is_refused_and_the_operator_is_not(server):
    client, _, auth = server
    auth.set_level(AgentLevel.OFF)
    body = {"section": "instrument", "title": "x", "text": "x"}
    assert _error(client.get("/app/knowledge")) == (403, "agent_off")
    assert _error(client.post("/app/knowledge", json=body)) == (403, "agent_off")
    operator = client.post("/app/knowledge", json=body, headers=_as_operator())
    assert operator.status_code == 200


def test_images_are_copied_in_from_the_experiment_downsized(server):
    client, _, _ = server
    entry = client.post(
        "/app/knowledge",
        json={
            "section": "instrument",
            "title": "Wide spot",
            "text": "x",
            "images": ["figure.png"],
        },
    ).json()["entry"]
    assert entry["images"] == ["figure.png"]
    picture = client.get(f"/app/knowledge/instrument/{entry['id']}/images/figure.png")
    assert picture.headers["content-type"] == "image/png"
    with Image.open(knowledge.image("instrument", entry["id"], "figure.png")) as kept:
        assert kept.size == (1024, 512)
    shown = client.get(
        f"/app/knowledge/instrument/{entry['id']}", params={"pictures": True}
    ).json()["pictures"]
    assert shown[0]["name"] == "figure.png"
    assert shown[0]["preview"]["width"] == 768


@pytest.mark.parametrize(
    "images, status, error_type",
    [
        (["../outside.png"], 403, "not_allowed"),
        (["missing.png"], 404, "not_found"),
    ],
)
def test_an_image_outside_the_experiment_is_refused(server, images, status, error_type):
    client, _, _ = server
    body = {"section": "instrument", "title": "x", "text": "x", "images": images}
    assert _error(client.post("/app/knowledge", json=body)) == (status, error_type)
    assert client.get("/app/knowledge").json()["entries"] == []


def test_with_no_experiment_open_it_works_but_images_are_refused(server):
    client, host, _ = server
    host.experiment = None
    body = {"section": "instrument", "title": "x", "text": "x"}
    assert client.post("/app/knowledge", json=body).json()["entry"]["tags"] == {}
    with_image = dict(body, images=["figure.png"])
    assert _error(client.post("/app/knowledge", json=with_image)) == (
        409,
        "no_experiment",
    )
    summary = {"section": "experiment", "title": "x", "text": "x"}
    assert _error(client.post("/app/knowledge", json=summary)) == (422, "invalid")


def test_an_experiment_entry_is_the_open_experiment_s_record(server):
    client, _, _ = server
    entry = client.post(
        "/app/knowledge",
        json={"section": "experiment", "title": "Grid-03, 27 Oct", "text": "3 of 7."},
    ).json()["entry"]
    assert entry["id"] == "Grid-03" and entry["lasts"] == "record"


def test_the_lab_s_own_folders_are_made_with_the_server(server, tmp_path):
    for kind in ("playbooks", "skills", "agents"):
        assert (tmp_path / "state" / "knowledge" / kind).is_dir()


def test_the_tools_call_their_routes(server):
    client, _, _ = server
    written = tools.send(
        client,
        "knowledge_write",
        {
            "section": "sample",
            "sample": "yeast",
            "title": "Mills fast",
            "text": "1.4x",
            "images": ["figure.png"],
        },
    )
    assert written.status_code == 200, written.text
    entry = written.json()["entry"]
    listed = tools.send(client, "knowledge_list", {"section": "sample"}).json()
    assert [row["id"] for row in listed["entries"]] == [entry["id"]]
    assert listed["samples"] == ["yeast"]
    got = tools.send(
        client,
        "knowledge_get",
        {"section": "sample", "id": entry["id"], "sample": "yeast"},
    ).json()
    assert got["entry"]["text"] == "1.4x"
    assert "image_b64_jpeg" in got["pictures"][0]["preview"]


def test_knowledge_get_answers_its_images_as_pictures(server):
    pytest.importorskip("mcp")
    from fibsem.ai.agent.mcp.server import build_mcp_server

    client, _, _ = server
    entry = client.post(
        "/app/knowledge",
        json={
            "section": "instrument",
            "title": "Spot",
            "text": "x",
            "images": ["figure.png"],
        },
    ).json()["entry"]
    mcp_server = build_mcp_server(client, client.get("/capabilities").json())
    result = asyncio.run(
        mcp_server.call_tool(
            "knowledge_get", {"section": "instrument", "id": entry["id"]}
        )
    )
    if isinstance(result, tuple):
        result = result[0]
    contents = list(getattr(result, "content", result))
    kinds = [getattr(c, "type", None) for c in contents]
    assert kinds == ["text", "image"]
    answer = json.loads(contents[0].text)
    assert answer["pictures"][0] == {
        "name": "figure.png",
        "preview": {"width": 768, "height": 384, "image_index": 0},
    }


def test_an_entry_is_tagged_with_the_open_experiment_s_sample(server):
    client, host, _ = server
    host.experiment.sample = "yeast"
    entry = client.post(
        "/app/knowledge",
        json={"section": "sample", "title": "Thin ice", "text": "Mill slower."},
    ).json()["entry"]
    assert entry["tags"]["sample"] == "yeast"
    named = client.post(
        "/app/knowledge",
        json={"section": "sample", "title": "x", "text": "y", "sample": "hela"},
    ).json()["entry"]
    assert named["tags"]["sample"] == "hela"


def test_a_hub_reads_knowledge_but_does_not_write(server):
    client, _, _ = server
    _, hub = client.gateway_auth.pairing.tokens.add("hub-pc", HUB)
    as_hub = {"Authorization": f"Bearer {hub}"}
    assert client.get("/app/knowledge", headers=as_hub).status_code == 200
    written = client.post(
        "/app/knowledge",
        headers=as_hub,
        json={"section": "instrument", "title": "t", "text": "x"},
    )
    assert _error(written) == (403, "not_from_a_hub")


def test_with_no_app_the_operator_still_reads_and_writes(tmp_path, monkeypatch):
    monkeypatch.setenv("FIBSEM_HOME", str(tmp_path / "state"))
    gateway_auth = GatewayAuth(
        token=OPERATOR,
        pairing=Pairing(
            PairedTokens(tmp_path / "paired.json"), roles=(OPERATOR_ROLE, HUB)
        ),
    )
    nothing = PassThrough(lambda: None, host=lambda: None)
    client = TestClient(build_gateway_app(object(), gateway_auth, passthrough=nothing))

    written = client.post(
        "/app/knowledge",
        headers=_as_operator(),
        json={"section": "instrument", "title": "10 pA worn", "text": "Use 30 pA."},
    )
    assert written.status_code == 200, written.text
    # No app: no experiment or microscope to tag it with.
    assert written.json()["entry"]["tags"] == {}
    assert (
        len(client.get("/app/knowledge", headers=_as_operator()).json()["entries"]) == 1
    )
    # Nobody can judge an agent's token: refused, not let through.
    refused = client.get("/app/knowledge", headers={"Authorization": f"Bearer {AGENT}"})
    assert _error(refused) == (503, "no_app")


def _over(tmp_path, upstream, host, transport=None):
    gateway_auth = GatewayAuth(
        token=OPERATOR,
        pairing=Pairing(
            PairedTokens(tmp_path / "paired.json"), roles=(OPERATOR_ROLE, HUB)
        ),
    )
    passthrough = PassThrough(
        lambda: upstream,
        transport=transport,
        secret=lambda: None,
        host=lambda: host,
        host_secret=lambda: None,
    )
    client = TestClient(
        build_gateway_app(object(), gateway_auth, passthrough=passthrough)
    )
    return client, gateway_auth


def _servers(seen, agent_ok=True, context=None):
    """Stand-in servers: /capabilities takes AGENT only; /app/context answers
    *context* (or hangs up)."""

    def answer(request):
        seen.append((request.url.host, request.url.path))
        if request.url.path == "/capabilities":
            ok = agent_ok and request.headers.get("authorization") == f"Bearer {AGENT}"
            if ok:
                return httpx.Response(200, json={"level": "watch"})
            return httpx.Response(
                401, json={"detail": {"error_type": "unauthorized", "message": "no"}}
            )
        if context is None:
            raise httpx.ConnectError("gone")
        return httpx.Response(200, json=context)

    return httpx.MockTransport(answer)


@pytest.mark.parametrize("method", ["GET", "POST"])
def test_a_token_its_server_doesn_t_take_is_refused(tmp_path, monkeypatch, method):
    monkeypatch.setenv("FIBSEM_HOME", str(tmp_path / "state"))
    seen = []
    client, _ = _over(tmp_path, "http://app", None, _servers(seen))
    body = {"section": "instrument", "title": "t", "text": "x"}
    answer = client.request(
        method,
        "/app/knowledge",
        headers={"Authorization": "Bearer stranger"},
        json=body if method == "POST" else None,
    )
    assert _error(answer) == (401, "unauthorized")
    assert seen == [("app", "/capabilities")]


def test_with_no_app_the_agent_server_decides(tmp_path, monkeypatch):
    monkeypatch.setenv("FIBSEM_HOME", str(tmp_path / "state"))
    seen = []
    client, _ = _over(tmp_path, None, "http://host", _servers(seen))
    answer = client.get("/app/knowledge", headers={"Authorization": f"Bearer {AGENT}"})
    assert answer.status_code == 200, answer.text
    assert seen == [("host", "/capabilities")]


def test_a_server_that_can_t_be_reached_refuses_the_agent(tmp_path, monkeypatch):
    monkeypatch.setenv("FIBSEM_HOME", str(tmp_path / "state"))

    def gone(request):
        raise httpx.ConnectError("refused")

    client, _ = _over(tmp_path, "http://app", None, httpx.MockTransport(gone))
    answer = client.get("/app/knowledge", headers={"Authorization": f"Bearer {AGENT}"})
    assert _error(answer) == (502, "no_app")


def test_a_peer_gateway_s_token_is_refused(tmp_path, monkeypatch):
    from fibsem.gateway.peers import GATEWAY

    monkeypatch.setenv("FIBSEM_HOME", str(tmp_path / "state"))
    seen = []
    client, gateway_auth = _over(tmp_path, "http://app", None, _servers(seen))
    gateway_auth.pairing.roles = (OPERATOR_ROLE, HUB, GATEWAY)
    _, peer = gateway_auth.pairing.tokens.add("sem-pc", GATEWAY)
    answer = client.get("/app/knowledge", headers={"Authorization": f"Bearer {peer}"})
    assert _error(answer) == (401, "unauthorized")


def test_a_write_while_the_app_doesn_t_answer_is_refused_not_untagged(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("FIBSEM_HOME", str(tmp_path / "state"))
    seen = []
    client, _ = _over(tmp_path, "http://app", None, _servers(seen, context=None))
    written = client.post(
        "/app/knowledge",
        headers=_as_operator(),
        json={"section": "instrument", "title": "t", "text": "x"},
    )
    assert _error(written) == (503, "app_not_answering")
    assert client.get("/app/knowledge", headers=_as_operator()).json()["entries"] == []
