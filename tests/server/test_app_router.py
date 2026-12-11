"""The app router end to end: a real AutoLamellaAppContext over a real experiment,
mounted into the server, reached over HTTP and through MCP tools."""

import asyncio
import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from psygnal.containers import EventedDict

from fibsem.applications.autolamella.server import AutoLamellaAppContext
from fibsem.applications.autolamella.structures import (
    AutoLamellaTaskProtocol,
    Experiment,
)
from fibsem.imaging.marks import without_time
from fibsem.server import AuthConfig, build_server
from fibsem.server.app_context import AppContext
from fibsem.server.files import list_folder
from fibsem.structures.settings import MicroscopeState
from fibsem.workflows.actions import ACTION
from tests.protocols import add_planned, planned
from tests.run_state import run_working_on, stub_session

TOKEN = "test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


@pytest.fixture
def host(tmp_path, microscope):
    host = stub_session()
    exp = Experiment(path=tmp_path / "exp", name="router-exp")
    exp.task_protocol = AutoLamellaTaskProtocol()
    (tmp_path / "exp").mkdir(parents=True, exist_ok=True)
    exp.add_new_lamella(MicroscopeState(), EventedDict())
    host.experiment = exp
    host.microscope = microscope
    return host


@pytest.fixture
def event_buffer():
    from fibsem.workflows.events import EventBuffer

    return EventBuffer()


@pytest.fixture
def client(microscope, host, event_buffer):
    app = build_server(
        microscope,
        app_context=AutoLamellaAppContext(host, event_buffer=event_buffer),
        auth=AuthConfig(token=TOKEN),
    )
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client


def test_capabilities_reports_the_app_router(client):
    body = client.get("/capabilities", headers=AUTH).json()
    assert body["routers"] == {
        "microscope": True,
        "services": True,
        "app": True,
        "analysis": True,
        "files": True,
    }
    assert body["parts"] == [
        "items",
        "poses",
        "grids",
        "milling_stages",
        "lamellae",
        "replay",
        "simple_mode",
    ]
    assert body["app_name"] == "AutoLamella"


def test_a_refusal_names_the_app_the_operator_works_in(client):
    """The agent is told where the operator acts: the app's own name."""
    from fibsem.server.access.levels import AgentLevel

    client.app.state.auth.set_level(AgentLevel.ASSIST)
    asked = client.post("/app/workflow/stop", headers=AUTH, json={"reason": "x"})
    assert asked.status_code == 403
    assert "in AutoLamella." in asked.json()["detail"]["message"]


class _CoreOnly(AppContext):
    """An app context with no optional parts."""

    def __init__(self):
        super().__init__(session=None)

    def status(self):
        return {"core": True}


def test_a_part_the_context_lacks_is_not_served(microscope):
    app = build_server(
        microscope, app_context=_CoreOnly(), auth=AuthConfig(token=TOKEN)
    )
    with TestClient(app, raise_server_exceptions=False) as core:
        assert core.get("/capabilities", headers=AUTH).json()["parts"] == []
        assert core.get("/app/workflow/status", headers=AUTH).json() == {"core": True}
        assert core.get("/app/experiment/grids", headers=AUTH).status_code == 404
        assert (
            core.post("/app/experiment/items/a/poses/milling", headers=AUTH).status_code
            == 404
        )


def test_without_app_context_the_routes_do_not_exist(microscope):
    app = build_server(microscope, auth=AuthConfig(token=TOKEN))
    with TestClient(app, raise_server_exceptions=False) as bare:
        assert bare.get("/capabilities", headers=AUTH).json()["routers"]["app"] is False
        assert bare.get("/app/workflow/status", headers=AUTH).status_code == 404


def test_app_routes_require_a_token(client):
    assert client.get("/app/workflow/status").status_code == 401


def test_status_and_queue_over_http(client):
    status = client.get("/app/workflow/status", headers=AUTH).json()
    assert status["experiment"]["name"] == "router-exp"
    assert status["workflow"]["running"] is False
    queue = client.get("/app/workflow/queue", headers=AUTH).json()
    assert queue["items"] == [] and queue["version"] is None  # no run yet


def test_an_items_history_comes_through_the_tabs_filter(client, host):
    from fibsem.workflows.status import TaskState, TaskStatus

    lamella = host.experiment.positions[0]
    lamella.task_history.append(
        TaskState(name="Setup", task_id="a", status=TaskStatus.Completed)
    )
    lamella.task_history.append(
        TaskState(name="Rough", task_id="b", status=TaskStatus.Failed)
    )
    url = f"/app/experiment/items/{lamella.name}/history"
    body = client.get(url, headers=AUTH).json()
    assert body["tasks"] == ["Setup", "Rough"] and body["total"] == 2
    assert [r["task_name"] for r in body["runs"]] == ["Setup", "Rough"]
    assert body["filter"]["order"] == "oldest"
    newest = client.get(url, headers=AUTH, params={"order": "newest"}).json()
    assert [r["task_name"] for r in newest["runs"]] == ["Rough", "Setup"]
    failed = client.get(url, headers=AUTH, params={"status": "failed"}).json()
    assert [r["status"] for r in failed["runs"]] == ["Failed"]
    assert failed["total"] == 2
    unknown = client.get(url, headers=AUTH, params={"show": "pictures"})
    assert unknown.status_code == 422


def test_the_mcp_servers_history_tool_sends_its_filter(client, host):
    """A read's arguments go as its query: the filter reaches the route
    (where the tool answered every run whatever it asked)."""
    pytest.importorskip("mcp")
    from fibsem.ai.agent.mcp.server import build_mcp_server
    from fibsem.workflows.status import TaskState, TaskStatus

    lamella = host.experiment.positions[0]
    lamella.task_history.append(
        TaskState(name="Setup", task_id="a", status=TaskStatus.Completed)
    )
    lamella.task_history.append(
        TaskState(name="Rough", task_id="b", status=TaskStatus.Failed)
    )
    client.headers["Authorization"] = f"Bearer {TOKEN}"
    mcp_server = build_mcp_server(client, client.get("/capabilities").json())

    def history(**filters):
        result = asyncio.run(
            mcp_server.call_tool(
                "item_get_history", {"item_name": lamella.name, **filters}
            )
        )
        if isinstance(result, tuple):
            result = result[0]
        text = "".join(
            getattr(c, "text", "") for c in getattr(result, "content", result)
        )
        return json.loads(text)

    newest = history(order="newest", status="failed")
    assert newest["filter"]["order"] == "newest"
    assert [r["task_name"] for r in newest["runs"]] == ["Rough"]
    assert newest["total"] == 2


def test_task_outputs_round_trip(client, host):
    name = host.experiment.positions[0].name
    payload = client.get(f"/app/experiment/items/{name}/outputs", headers=AUTH).json()
    assert payload["item_name"] == name
    missing = client.get("/app/experiment/items/nope/outputs", headers=AUTH)
    assert missing.status_code == 404
    assert missing.json()["detail"]["item_names"] == [name]


def test_output_images_serve_jpeg_and_refuse_unknown_names(client, host):
    import numpy as np
    import tifffile

    from fibsem.workflows.status import TaskState

    lamella = host.experiment.positions[0]
    os.makedirs(lamella.path, exist_ok=True)
    fname = "ref_Rough Milling_final_res_01_ib.tif"
    tifffile.imwrite(
        os.path.join(lamella.path, fname),
        (np.random.rand(64, 96) * 65535).astype(np.uint16),
    )
    lamella.task_history.append(
        TaskState(name="Rough Milling", outputs={"final_fib": [fname]})
    )

    served = client.get(
        f"/app/experiment/items/{lamella.name}/outputs/{fname}", headers=AUTH
    )
    assert served.status_code == 200
    assert served.headers["content-type"] == "image/jpeg"
    assert served.content[:2] == b"\xff\xd8"  # JPEG magic

    # An unlisted name is refused with the valid ones — never resolved as a path.
    refused = client.get(
        f"/app/experiment/items/{lamella.name}/outputs/../../etc/passwd", headers=AUTH
    )
    assert refused.status_code in (404, 422)
    unknown = client.get(
        f"/app/experiment/items/{lamella.name}/outputs/nope.tif", headers=AUTH
    )
    assert unknown.status_code == 404
    assert unknown.json()["detail"]["filenames"] == [fname]


def test_an_item_s_output_image_takes_a_saved_image_by_its_path(client, host):
    """A drawn picture in a task's run folder, by its path from the item's
    folder or from the experiment's: the lead gave the second in a
    rehearsal and got a bare 404 from the route."""
    from urllib.parse import quote

    import numpy as np
    import tifffile

    lamella = host.experiment.positions[0]
    run = os.path.join(
        lamella.path, "Setup Lamella Position", "20261124-154049", "drawn"
    )
    os.makedirs(run, exist_ok=True)
    tifffile.imwrite(
        os.path.join(run, "ref_final_ib-Rough Milling.tif"),
        (np.random.rand(64, 96) * 65535).astype(np.uint16),
    )
    in_item = (
        "Setup Lamella Position/20261124-154049/drawn/ref_final_ib-Rough Milling.tif"
    )
    in_experiment = f"{lamella.name}/{in_item}"
    for sent in (in_item, in_experiment, quote(in_experiment, safe="")):
        served = client.get(
            f"/app/experiment/items/{lamella.name}/outputs/{sent}", headers=AUTH
        )
        assert served.status_code == 200, (sent, served.text)
        assert served.content[:2] == b"\xff\xd8"


def test_every_listed_output_is_served_and_only_completed_runs_count(client, host):
    # Start images are listed by get_task_outputs, so they are
    # served too; a cancelled run is listed with its status, not as completed.
    import numpy as np
    import tifffile

    from fibsem.workflows.status import TaskState, TaskStatus

    lamella = host.experiment.positions[0]
    os.makedirs(lamella.path, exist_ok=True)
    start = "ref_Rough Milling_start_ib.tif"
    tifffile.imwrite(
        os.path.join(lamella.path, start),
        (np.random.rand(64, 96) * 65535).astype(np.uint16),
    )
    lamella.task_history.append(
        TaskState(
            name="Rough Milling",
            status=TaskStatus.Completed,
            outputs={"start_fib": [start]},
        )
    )
    lamella.task_history.append(
        TaskState(name="Polishing", status=TaskStatus.Cancelled)
    )

    listed = client.get(
        f"/app/experiment/items/{lamella.name}/outputs", headers=AUTH
    ).json()
    assert listed["completed_tasks"] == ["Rough Milling"]
    assert [(t["name"], t["status"]) for t in listed["tasks"]] == [
        ("Rough Milling", "Completed"),
        ("Polishing", "Cancelled"),
    ]
    assert listed["tasks"][0]["files"] == {"start_fib": [start]}
    served = client.get(
        f"/app/experiment/items/{lamella.name}/outputs/{start}", headers=AUTH
    )
    assert served.status_code == 200
    assert served.headers["content-type"] == "image/jpeg"


def test_task_history_is_in_time_order(client, host):
    from datetime import datetime

    from fibsem.workflows.status import TaskState

    host.experiment.add_new_lamella(MicroscopeState(), EventedDict())
    first, second = host.experiment.positions[:2]
    t0 = datetime(2026, 10, 12, 9).timestamp()
    # The second item ran first: listing by item would put it last.
    first.task_history.append(TaskState(name="Polishing", start_timestamp=t0 + 60))
    second.task_history.append(TaskState(name="Rough Milling", start_timestamp=t0))

    items = client.get("/app/experiment/task_history", headers=AUTH).json()["items"]
    assert [i["task_name"] for i in items] == ["Rough Milling", "Polishing"]


def test_mcp_server_returns_a_saved_output_as_image_content(client, host):
    """The Observer's saved-image gap: the JPEG route reaches the
    agent as MCP image content, with the basename's spaces encoded."""
    pytest.importorskip("mcp")
    import numpy as np
    import tifffile

    from fibsem.ai.agent.mcp.server import build_mcp_server
    from fibsem.workflows.status import TaskState

    lamella = host.experiment.positions[0]
    os.makedirs(lamella.path, exist_ok=True)
    fname = "ref_Rough Milling_final_res_01_ib.tif"
    tifffile.imwrite(
        os.path.join(lamella.path, fname),
        (np.random.rand(64, 96) * 65535).astype(np.uint16),
    )
    lamella.task_history.append(
        TaskState(name="Rough Milling", outputs={"final_fib": [fname]})
    )

    client.headers["Authorization"] = f"Bearer {TOKEN}"
    mcp_server = build_mcp_server(client, client.get("/capabilities").json())

    def call(filename):
        result = asyncio.run(
            mcp_server.call_tool(
                "item_get_output_image",
                {"item_name": lamella.name, "filename": filename},
            )
        )
        if isinstance(result, tuple):
            result = result[0]
        return list(getattr(result, "content", result))

    contents = call(fname)
    image = next(c for c in contents if getattr(c, "type", None) == "image")
    assert image.mime_type == "image/jpeg"
    assert fname in "".join(getattr(c, "text", "") for c in contents)

    from mcp.server.mcpserver.exceptions import ToolError

    # A refusal is an error to the MCP client, its text the server's answer.
    with pytest.raises(ToolError) as refused:
        call("nope.tif")
    assert "refused (404)" in str(refused.value)
    assert fname in str(refused.value)  # the valid names come with the refusal


def test_task_config_reads_over_http(client, host):
    from fibsem.applications.autolamella.workflows.tasks.rough import (
        MillRoughTaskConfig,
    )

    config = MillRoughTaskConfig(task_name="Rough Milling")
    host.experiment.task_protocol.task_config["Rough Milling"] = config
    item = host.experiment.positions[0]
    item.task_config["Rough Milling"] = config

    doc = client.get(
        "/app/experiment/protocol/task_config/Rough Milling", headers=AUTH
    ).json()
    assert doc["level"] == "protocol"
    assert "version" in doc and "config" in doc

    item_doc = client.get(
        f"/app/experiment/items/{item.name}/task_config/Rough Milling", headers=AUTH
    ).json()
    assert item_doc["level"] == "item"
    assert item_doc["version"] == doc["version"]

    unknown = client.get("/app/experiment/protocol/task_config/Nope", headers=AUTH)
    assert unknown.status_code == 404
    assert "task_names" in unknown.json()["detail"]


def test_summaries_and_protocol_over_http(client):
    for path in (
        "/app/experiment",
        "/app/experiment/task_history",
        "/app/experiment/protocol",
    ):
        assert client.get(path, headers=AUTH).status_code == 200, path
    summary = client.get("/app/workflow/summary", headers=AUTH)
    assert summary.status_code == 404  # no run yet


def test_mcp_server_grows_the_app_tools_from_capabilities(client):
    pytest.importorskip("mcp")
    from fibsem.ai.agent.mcp.server import build_mcp_server
    from fibsem.api.catalog import CATALOG

    client.headers["Authorization"] = f"Bearer {TOKEN}"
    capabilities = client.get("/capabilities").json()
    mcp_server = build_mcp_server(client, capabilities)
    listed = asyncio.run(mcp_server.list_tools())
    names = {t.name for t in getattr(listed, "tools", listed)}
    # Every app tool registers whatever the level; the server's 403 is the
    # gate, so the read-only server still lists proposal_decide.
    assert {t.name for t in CATALOG if t.router == "app"} <= names
    assert "Needs the agent at Drive" in next(
        t.description
        for t in getattr(listed, "tools", listed)
        if t.name == "proposal_decide"
    )

    result = asyncio.run(mcp_server.call_tool("app_get_status", {}))
    if isinstance(result, tuple):
        result = result[0]
    contents = list(getattr(result, "content", result))
    text = "".join(getattr(c, "text", "") for c in contents)
    assert "router-exp" in text


def test_tools_answer_their_route_s_json(client, host):
    """A tool calls its route through `fibsem.client.tools`: its text is the
    route's JSON as sent, a read's arguments are its query, and a refusal reads
    as before."""
    pytest.importorskip("mcp")
    from mcp.server.mcpserver.exceptions import ToolError

    from fibsem.ai.agent.mcp.server import build_mcp_server

    client.headers["Authorization"] = f"Bearer {TOKEN}"
    mcp_server = build_mcp_server(client, client.get("/capabilities").json())

    def answer(tool, **arguments):
        result = asyncio.run(mcp_server.call_tool(tool, arguments))
        if isinstance(result, tuple):
            result = result[0]
        return json.loads(list(getattr(result, "content", result))[0].text)

    assert answer("item_list") == client.get("/app/experiment").json()
    name = host.experiment.positions[0].name
    history = answer("item_get_history", item_name=name, order="newest")
    assert history["filter"]["order"] == "newest"

    with pytest.raises(ToolError) as refused:
        answer("item_get_output_image", item_name=name, filename="nope.tif")
    detail = client.get(f"/app/experiment/items/{name}/outputs/nope.tif").json()
    detail = detail["detail"]
    assert f"refused (404): {json.dumps(detail)}" in str(refused.value)

    # A microscope tool goes the same way.
    voltage = answer("device_get_parameter", device="electron", parameter="voltage")
    assert voltage == client.get("/microscope/devices/electron/voltage").json()
    with pytest.raises(ToolError) as refused:
        answer("device_get_parameter", device="nobody", parameter="voltage")
    detail = client.get("/microscope/devices/nobody/voltage").json()["detail"]
    assert f"refused (404): {json.dumps(detail)}" in str(refused.value)


def test_events_long_poll_over_http(client, event_buffer):
    empty = client.get("/app/events?since=0&timeout=0", headers=AUTH).json()
    assert empty["available"] is True
    assert empty["events"] == []

    event_buffer.append("milling_progress", {"stage_name": "Rough Mill 01"})
    body = client.get("/app/events?since=0", headers=AUTH).json()
    assert body["latest_seq"] == 1
    assert body["events"][0]["kind"] == "milling_progress"

    caught_up = client.get("/app/events?since=1&timeout=0", headers=AUTH).json()
    assert caught_up["events"] == []


def test_events_say_what_they_are_when_asked(client, event_buffer):
    event_buffer.append("task_failed", {"task_name": "Polishing", "error": "boom"})
    plain = client.get("/app/events?since=0", headers=AUTH).json()["events"][-1]
    assert "text" not in plain
    said = client.get("/app/events?since=0&text=true", headers=AUTH).json()
    record = said["events"][-1]
    assert record["group"] == "workflow"
    assert record["text"]["label"] == "failed"
    assert record["text"]["error"] == "boom"


def test_events_unavailable_without_a_buffer(microscope, host):
    host._idle_buffer = None  # a session with no stream at all
    app = build_server(
        microscope,
        app_context=AutoLamellaAppContext(host),
        auth=AuthConfig(token=TOKEN),
    )
    with TestClient(app, raise_server_exceptions=False) as bare:
        body = bare.get("/app/events", headers=AUTH).json()
    assert body["available"] is False


def test_event_history_reads_the_record_before_the_live_buffer(
    client, host, event_buffer
):
    import json
    from pathlib import Path

    from fibsem.workflows.events.recording import EVENTS_FILENAME

    event_buffer.append("task_started", {"task_name": "Polishing"})
    held = event_buffer.events_since(0)["events"][0]
    # The file has the night: an earlier session, this session's records from
    # before the buffer's oldest, the one the buffer still holds, and progress.
    lines = [
        {"session": "night", "seq": 1, "kind": "task_started"},
        {"session": "night", "seq": 2, "kind": "milling_progress"},
        {"session": held.get("session"), "seq": 0, "kind": "agent_note"},
        {**held},
    ]
    path = Path(host.experiment.path) / EVENTS_FILENAME
    path.write_text("".join(json.dumps(r) + "\n" for r in lines), encoding="utf-8")

    body = client.get("/app/events/history", headers=AUTH).json()
    assert [(e["session"], e["seq"]) for e in body["events"]] == [
        ("night", 1),
        (held.get("session"), 0),
    ]
    assert body["start"] == 0

    page = client.get("/app/events/history?limit=1", headers=AUTH).json()
    assert [e["seq"] for e in page["events"]] == [0]
    earlier = client.get(
        f"/app/events/history?limit=1&before={page['start']}", headers=AUTH
    ).json()
    assert [e["seq"] for e in earlier["events"]] == [1]


def test_the_history_in_words_is_refused_with_no_experiment(client, host):
    host.experiment = None
    for query in ("", "?text=true"):
        refused = client.get(f"/app/events/history{query}", headers=AUTH)
        assert refused.status_code == 409, refused.text
        assert refused.json()["detail"]["error_type"] == "no_experiment"


def test_events_after_an_id_reach_back_past_a_restart(client, host, event_buffer):
    import json
    from pathlib import Path

    from fibsem.workflows.events.recording import EVENTS_FILENAME

    event_buffer.append("task_started", {"task_name": "Polishing"})
    event_buffer.append("task_completed", {"task_name": "Polishing"})
    now = event_buffer.events_since(0)["events"]

    # In this stream, an id is its seq.
    body = client.get(f"/app/events?after={now[0]['id']}", headers=AUTH).json()
    assert [e["id"] for e in body["events"]] == [now[1]["id"]]
    assert body["resumed"] is True

    # The app before this one: its record is in the file, and the buffer has
    # what came after.
    night = [
        {"id": "night-1", "session": "night", "seq": 1, "kind": "task_started"},
        {"id": "night-2", "session": "night", "seq": 2, "kind": "milling_progress"},
        {"id": "night-3", "session": "night", "seq": 3, "kind": "task_failed"},
    ]
    path = Path(host.experiment.path) / EVENTS_FILENAME
    path.write_text(
        "".join(json.dumps(r) + "\n" for r in night + now), encoding="utf-8"
    )
    body = client.get("/app/events?after=night-1", headers=AUTH).json()
    # Progress left out, and the buffer's own records once, from the buffer.
    assert [e["id"] for e in body["events"]] == ["night-3"] + [e["id"] for e in now]
    assert body["resumed"] is True
    assert body["latest_seq"] == now[-1]["seq"]

    # An id nobody has: everything held, and a gap.
    body = client.get("/app/events?after=gone-9", headers=AUTH).json()
    assert [e["id"] for e in body["events"]] == [e["id"] for e in now]
    assert body["resumed"] is False


def test_task_schedule_verb_sets_clears_and_refuses(microscope, host, event_buffer):
    from fibsem.applications.autolamella.workflows.tasks.rough import (
        MillRoughTaskConfig,
    )
    from fibsem.structures.attention import Attention

    # A real workflow entry to schedule.
    protocol = host.experiment.task_protocol
    protocol.task_config["Rough Milling"] = MillRoughTaskConfig(
        task_name="Rough Milling"
    )
    add_planned(
        protocol,
        planned(name="Rough Milling", attention=Attention.supervised, required=True),
    )

    armed = build_server(
        microscope,
        app_context=AutoLamellaAppContext(host, event_buffer=event_buffer),
        auth=AuthConfig.generate(level="drive", token=TOKEN),
    )
    with TestClient(armed, raise_server_exceptions=False) as client:
        when = "2026-09-04T06:00:00"
        resp = client.post(
            "/app/workflow/schedule",
            headers=AUTH,
            json={"task_name": "Rough Milling", "scheduled_at": when},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["applied"] is True and body["saved"] is True
        assert body["scheduled_at"] == when
        # The live protocol shows it, and protocol.yaml has it.
        shown = client.get("/app/experiment/protocol", headers=AUTH).json()["tasks"]
        assert (
            next(t for t in shown if t["name"] == "Rough Milling")["scheduled_at"]
            == when
        )
        events = client.get("/app/events?since=0", headers=AUTH).json()["events"]
        assert [e for e in events if e["kind"] == "workflow_changed"]

        cleared = client.post(
            "/app/workflow/schedule",
            headers=AUTH,
            json={"task_name": "Rough Milling", "scheduled_at": None},
        )
        assert cleared.json()["scheduled_at"] is None

        bad = client.post(
            "/app/workflow/schedule",
            headers=AUTH,
            json={"task_name": "Rough Milling", "scheduled_at": "6am tomorrow"},
        )
        assert bad.status_code == 422
        assert bad.json()["detail"]["error_type"] == "invalid_value"

        unknown = client.post(
            "/app/workflow/schedule",
            headers=AUTH,
            json={"task_name": "Nope", "scheduled_at": when},
        )
        assert unknown.status_code == 404
        assert "Rough Milling" in unknown.json()["detail"]["task_names"]


def test_workflow_options_verb_sets_and_refuses(microscope, host, event_buffer):
    armed = build_server(
        microscope,
        app_context=AutoLamellaAppContext(host, event_buffer=event_buffer),
        auth=AuthConfig.generate(level="drive", token=TOKEN),
    )
    with TestClient(armed, raise_server_exceptions=False) as client:
        resp = client.post(
            "/app/workflow/options", headers=AUTH, json={"show_run_summary": False}
        )
        assert resp.status_code == 200
        assert resp.json()["applied"] is True
        shown = client.get("/app/experiment/protocol", headers=AUTH).json()["options"]
        assert shown["show_run_summary"] is False
        events = client.get("/app/events?since=0", headers=AUTH).json()["events"]
        assert any(
            e["kind"] == "workflow_changed"
            and e["payload"].get("field") == "show_run_summary"
            for e in events
        )

        bad = client.post(
            "/app/workflow/options", headers=AUTH, json={"show_run_summary": "no"}
        )
        assert bad.status_code == 422


def test_workflow_options_need_the_configure_scope(client):
    resp = client.post(
        "/app/workflow/options", headers=AUTH, json={"show_run_summary": False}
    )
    assert resp.status_code == 403


def test_task_schedule_needs_the_configure_scope(client):
    resp = client.post(
        "/app/workflow/schedule",
        headers=AUTH,
        json={"task_name": "X", "scheduled_at": None},
    )
    assert resp.status_code in (403, 404)  # unarmed configure scope
    assert resp.status_code == 403


def test_agent_notes_land_on_the_record(microscope, host, event_buffer):
    armed = build_server(
        microscope,
        app_context=AutoLamellaAppContext(host, event_buffer=event_buffer),
        auth=AuthConfig.generate(level="drive", token=TOKEN),
    )
    with TestClient(armed, raise_server_exceptions=False) as client:
        item = host.experiment.positions[0].name
        ok = client.post(
            "/app/experiment/notes",
            headers=AUTH,
            json={"text": "curtaining on the face, accepted anyway", "item_name": item},
        )
        assert ok.status_code == 200 and ok.json()["recorded"] is True
        events = client.get("/app/events?since=0", headers=AUTH).json()["events"]
        note = [e for e in events if e["kind"] == "note"][-1]
        assert note["payload"]["item_name"] == item
        assert note["payload"]["item_id"] == host.experiment.positions[0].id

        unknown = client.post(
            "/app/experiment/notes",
            headers=AUTH,
            json={"text": "x", "item_name": "nope"},
        )
        assert unknown.status_code == 404
        empty = client.post("/app/experiment/notes", headers=AUTH, json={"text": "   "})
        assert empty.status_code == 422

        # Its message to the operator, or its answer to theirs.
        told = client.post(
            "/app/experiment/messages",
            headers=AUTH,
            json={"text": "the ion column reports a hardware error", "item_name": item},
        )
        assert told.status_code == 200 and told.json()["recorded"] is True
        events = client.get("/app/events?since=0", headers=AUTH).json()["events"]
        message = [e for e in events if e["kind"] == "note"][-1]["payload"]
        assert message["to"] == "operator" and message["id"] == told.json()["id"]
        assert message["item_name"] == item and "reply_to" not in message
        reply = client.post(
            "/app/experiment/messages",
            headers=AUTH,
            json={"text": "skipping 03", "reply_to": "ab12"},
        )
        assert reply.status_code == 200
        events = client.get("/app/events?since=0", headers=AUTH).json()["events"]
        assert [e for e in events if e["kind"] == "note"][-1]["payload"][
            "reply_to"
        ] == "ab12"
        bad = client.post(
            "/app/experiment/messages", headers=AUTH, json={"text": "x", "reply_to": 3}
        )
        assert bad.status_code == 422
        # A message the agent stops on until the operator answers says so;
        # the others don't carry the mark.
        waits = client.post(
            "/app/experiment/messages",
            headers=AUTH,
            json={"text": "Go ahead with Grid-01?", "waits": True},
        )
        assert waits.status_code == 200
        events = client.get("/app/events?since=0", headers=AUTH).json()["events"]
        assert [e for e in events if e["kind"] == "note"][-1]["payload"][
            "waits"
        ] is True
        assert "waits" not in message
        # A note tells nobody: it is for the record.
        assert "to" not in note["payload"]
        # Each is on the record once, as itself: not again as an action.
        recorded = []
        microscope.session.record_signal.connect(
            lambda kind, payload: recorded.append(kind)
        )
        for route in ("/app/experiment/notes", "/app/experiment/messages"):
            client.post(route, headers=AUTH, json={"text": "x"})
        assert ACTION not in recorded


def test_agent_notes_need_only_the_read_scope(client):
    # A watching agent notes what it sees; a note changes nothing.
    resp = client.post("/app/experiment/notes", headers=AUTH, json={"text": "x"})
    assert resp.status_code == 200
    resp = client.post("/app/experiment/messages", headers=AUTH, json={"text": "x"})
    assert resp.status_code == 200


# --- grids: the screening read model -------------------------------


@pytest.fixture
def grid_with_overview(host, microscope):
    """A grid whose history recorded a real Demo SEM overview, one lamella
    linked to it posed at the overview's centre and one posed far outside."""
    from fibsem.structures.settings import (
        BeamType,
        FibsemStagePosition,
        ImageSettings,
        MicroscopeState,
    )
    from fibsem.workflows.grids import GridRecord
    from fibsem.workflows.status import TaskState, TaskStatus

    experiment = host.experiment
    grid = experiment.add_grid(GridRecord(name="grid-aspen"))
    outdir = experiment.grid_path(grid) / "overview_sem"
    outdir.mkdir(parents=True)
    image = microscope.imaging.acquire(
        image_settings=ImageSettings(
            resolution=(128, 128), hfw=200e-6, beam_type=BeamType.ELECTRON
        )
    )
    image.save(str(outdir / "overview.tif"))
    grid.task_history.append(
        TaskState(
            name="overview_sem",
            status=TaskStatus.Completed,
            outputs={"overview_sem": ["overview_sem/overview.tif"]},
        )
    )
    centre = image.metadata.microscope_state.stage_position
    inside = experiment.positions[0]
    inside.grid_id = grid.id
    inside.milling_pose = MicroscopeState(stage_position=centre)
    experiment.add_new_lamella(MicroscopeState(), EventedDict())
    outside = experiment.positions[-1]
    outside.grid_id = grid.id
    outside.milling_pose = MicroscopeState(
        stage_position=FibsemStagePosition(
            x=centre.x + 5e-3, y=centre.y, z=centre.z, r=centre.r, t=centre.t
        )
    )
    return grid


def test_grids_list_and_detail_over_http(client, host, grid_with_overview):
    listed = client.get("/app/experiment/grids", headers=AUTH).json()
    (summary,) = listed["items"]
    assert summary["name"] == "grid-aspen"
    assert summary["quality"] == "UNASSESSED"
    assert summary["completed_tasks"] == ["overview_sem"]
    assert summary["last_completed_task"] == "overview_sem"
    assert summary["num_items"] == 2
    assert summary["overviews"] == {"overview_sem": "overview.tif"}
    # the path the files and planes routes take, for the image viewer
    path = summary["overview_paths"]["overview_sem"]
    assert path.endswith("/overview_sem/overview.tif")
    read = client.get(f"/app/experiment/files/{path}?width=64", headers=AUTH)
    assert read.json()["summary"]["shape"]

    detail = client.get("/app/experiment/grids/grid-aspen", headers=AUTH).json()
    assert detail["tasks"] == [
        {
            "name": "overview_sem",
            "status": "Completed",
            "files": {"overview_sem": ["overview.tif"]},
        }
    ]
    assert sorted(detail["items"]) == sorted(p.name for p in host.experiment.positions)

    missing = client.get("/app/experiment/grids/nope", headers=AUTH)
    assert missing.status_code == 404
    assert missing.json()["detail"]["grid_names"] == ["grid-aspen"]


def test_grid_overview_serves_jpeg_and_refuses_unlisted_names(
    client, grid_with_overview
):
    served = client.get(
        "/app/experiment/grids/grid-aspen/outputs/overview.tif", headers=AUTH
    )
    assert served.status_code == 200
    assert served.headers["content-type"] == "image/jpeg"
    assert served.content[:2] == b"\xff\xd8"

    unknown = client.get(
        "/app/experiment/grids/grid-aspen/outputs/nope.tif", headers=AUTH
    )
    assert unknown.status_code == 404
    assert unknown.json()["detail"]["filenames"] == ["overview.tif"]

    no_grid = client.get(
        "/app/experiment/grids/nope/outputs/overview.tif", headers=AUTH
    )
    assert no_grid.status_code == 404
    assert no_grid.json()["detail"]["grid_names"] == ["grid-aspen"]


def test_mcp_server_returns_a_grid_overview_as_image_content(
    client, grid_with_overview
):
    pytest.importorskip("mcp")
    from fibsem.ai.agent.mcp.server import build_mcp_server

    client.headers["Authorization"] = f"Bearer {TOKEN}"
    mcp_server = build_mcp_server(client, client.get("/capabilities").json())

    def call(filename):
        result = asyncio.run(
            mcp_server.call_tool(
                "grid_get_output_image",
                {"grid_name": "grid-aspen", "filename": filename},
            )
        )
        if isinstance(result, tuple):
            result = result[0]
        return list(getattr(result, "content", result))

    contents = call("overview.tif")
    image = next(c for c in contents if getattr(c, "type", None) == "image")
    assert image.mime_type == "image/jpeg"
    # The image's metadata block rides along, so its scale needs no second call.
    meta = json.loads(
        next(c.text for c in contents if getattr(c, "type", None) == "text")
    )
    assert meta["metadata"]["beam_type"] == "ELECTRON"
    assert meta["metadata"]["pixel_size"] == pytest.approx(200e-6 / 128)
    from mcp.server.mcpserver.exceptions import ToolError

    with pytest.raises(ToolError) as refused:
        call("nope.tif")
    assert "refused (404)" in str(refused.value)
    assert "overview.tif" in str(refused.value)


def test_a_saved_beam_image_carries_its_metadata_block(client, grid_with_overview):
    from fibsem.server.app_routes import IMAGE_METADATA_HEADER

    served = client.get(
        "/app/experiment/grids/grid-aspen/outputs/overview.tif", headers=AUTH
    )
    block = json.loads(served.headers[IMAGE_METADATA_HEADER])
    assert block["beam_type"] == "ELECTRON"
    assert block["hfw"] == pytest.approx(200e-6)
    assert block["pixel_size"] == pytest.approx(200e-6 / 128)
    # 128 px wide renders 1:1, so a preview pixel is a source pixel.
    assert block["preview_pixelsize"] == pytest.approx(block["pixel_size"])
    assert set(block["stage_position"]) >= {"x", "y", "z", "r_deg", "t_deg"}
    assert block["beam"]["voltage"] is not None
    assert block["path"].endswith("overview.tif")


def test_a_plain_tiff_has_no_metadata_header(client, host):
    import numpy as np
    import tifffile

    from fibsem.server.app_routes import IMAGE_METADATA_HEADER
    from fibsem.workflows.status import TaskState

    lamella = host.experiment.positions[0]
    os.makedirs(lamella.path, exist_ok=True)
    tifffile.imwrite(
        os.path.join(lamella.path, "plain.tif"), np.zeros((8, 8), np.uint8)
    )
    lamella.task_history.append(
        TaskState(name="Rough Milling", outputs={"final_fib": ["plain.tif"]})
    )
    served = client.get(
        f"/app/experiment/items/{lamella.name}/outputs/plain.tif", headers=AUTH
    )
    assert served.status_code == 200
    assert IMAGE_METADATA_HEADER not in served.headers


def test_image_metadata_reads_files_inside_the_experiment_only(
    client, host, grid_with_overview, tmp_path
):
    import numpy as np
    import tifffile

    path = str(
        host.experiment.grid_path(grid_with_overview) / "overview_sem" / "overview.tif"
    )
    url = "/app/experiment/images/metadata"
    full = client.get(url, params={"path": path}, headers=AUTH)
    assert full.status_code == 200
    body = full.json()
    assert body["path"] == path
    assert body["metadata"]["image"]["beam_type"] == "ELECTRON"
    assert "microscope_state" in body["metadata"]

    outside = tmp_path / "elsewhere.tif"
    tifffile.imwrite(str(outside), np.zeros((8, 8), np.uint8))
    refused = client.get(url, params={"path": str(outside)}, headers=AUTH)
    assert refused.status_code == 403
    assert refused.json()["detail"]["error_type"] == "not_allowed"
    escape = os.path.join(str(host.experiment.path), "..", "elsewhere.tif")
    assert client.get(url, params={"path": escape}, headers=AUTH).status_code == 403

    missing = os.path.join(str(host.experiment.path), "nope.tif")
    assert client.get(url, params={"path": missing}, headers=AUTH).status_code == 404


def test_image_metadata_refuses_a_fluorescence_stack_plainly(client, host):
    """A stack has no beam metadata: refused as the caller's, naming where its
    channels and planes come from, never a server error."""
    from tests.fixtures.fm_stacks import planes_stack

    path = str(Path(host.experiment.path) / "stack.ome.tiff")
    planes_stack(path)
    resp = client.get(
        "/app/experiment/images/metadata", params={"path": path}, headers=AUTH
    )
    assert resp.status_code == 422, resp.text
    detail = resp.json()["detail"]
    assert detail["error_type"] == "invalid"
    assert "experiment_read_file" in detail["message"]


def test_grid_markers_place_items_in_source_pixels(client, host, grid_with_overview):
    body = client.get(
        "/app/experiment/grids/grid-aspen/outputs/overview.tif/markers", headers=AUTH
    ).json()
    assert body["linked"] is True
    assert body["image"]["width"] == 128 and body["image"]["height"] == 128
    assert body["image"]["hfw"] == pytest.approx(200e-6)
    assert body["image"]["pixel_size"] == pytest.approx(200e-6 / 128)
    assert body["unplaced"] == []
    by_name = {m["item_name"]: m for m in body["markers"]}
    inside, outside = host.experiment.positions
    # the item posed where the overview was taken sits at the image centre
    assert by_name[inside.name]["x"] == pytest.approx(64.0)
    assert by_name[inside.name]["y"] == pytest.approx(64.0)
    assert by_name[inside.name]["inside"] is True
    assert by_name[inside.name]["is_failure"] is False
    assert by_name[inside.name]["last_completed_task"] is None
    # 5 mm to the right at 1.5625 um/px is well past the 128 px edge
    assert by_name[outside.name]["inside"] is False
    assert by_name[outside.name]["x"] > 128


def test_grid_markers_take_a_saved_image_by_its_path(client, host, grid_with_overview):
    """A path with folders, encoded as the MCP server sends it (%2F), reaches the
    route rather than a bare 404."""
    from urllib.parse import quote

    path = os.path.relpath(
        host.experiment.grid_path(grid_with_overview) / "overview_sem" / "overview.tif",
        str(host.experiment.path),
    ).replace(os.sep, "/")
    assert "/" in path
    response = client.get(
        f"/app/experiment/grids/grid-aspen/outputs/{quote(path, safe='')}/markers",
        headers=AUTH,
    )
    assert response.status_code == 200
    assert response.json()["image"]["width"] == 128


def test_grid_output_image_takes_a_saved_image_by_its_path(
    client, host, grid_with_overview
):
    """The image itself by its path in the experiment, slashes encoded or
    not: a worker gave it so in the rehearsal and got a bare 404."""
    from urllib.parse import quote

    path = os.path.relpath(
        host.experiment.grid_path(grid_with_overview) / "overview_sem" / "overview.tif",
        str(host.experiment.path),
    ).replace(os.sep, "/")
    for sent in (path, quote(path, safe="")):
        served = client.get(
            f"/app/experiment/grids/grid-aspen/outputs/{sent}", headers=AUTH
        )
        assert served.status_code == 200, served.text
        assert served.content[:2] == b"\xff\xd8"


def test_grid_markers_report_unplaceable_items(client, host, grid_with_overview):
    from fibsem.structures.settings import MicroscopeState

    host.experiment.add_new_lamella(MicroscopeState(), EventedDict())
    poseless = host.experiment.positions[-1]
    poseless.grid_id = grid_with_overview.id
    poseless.milling_pose = MicroscopeState()
    body = client.get(
        "/app/experiment/grids/grid-aspen/outputs/overview.tif/markers", headers=AUTH
    ).json()
    # a default MicroscopeState carries a position with no r: unplaceable, with
    # the reprojection's own reason rather than a silent drop
    (unplaced,) = body["unplaced"]
    assert unplaced["item_name"] == poseless.name
    assert "r coordinate" in unplaced["reason"]
    assert len(body["markers"]) == 2

    unknown = client.get(
        "/app/experiment/grids/grid-aspen/outputs/nope.tif/markers", headers=AUTH
    )
    assert unknown.status_code == 404
    assert unknown.json()["detail"]["filenames"] == ["overview.tif"]


def test_grid_workflow_plan_is_the_preflight_without_hardware(client, host):
    from fibsem.workflows.grid.imaging import (
        BeamOverviewGridTaskConfig,
    )
    from fibsem.workflows.grid.manager import (
        LOAD_ENTRY_NAME,
    )
    from fibsem.workflows.grids import GridRecord

    experiment = host.experiment
    experiment.grid_protocol.add(BeamOverviewGridTaskConfig(task_name="overview_sem"))
    experiment.grid_protocol.add(BeamOverviewGridTaskConfig(task_name="overview_fib"))
    experiment.add_grid(GridRecord(name="grid-aspen"))
    experiment.add_grid(GridRecord(name="grid-birch"))

    body = client.post(
        "/app/workflow/grids/plan",
        headers=AUTH,
        json={
            "task_names": ["overview_fib", "overview_sem"],
            "grid_names": ["grid-birch"],
        },
    ).json()
    assert body["steps"] == [
        {"grid": "grid-birch", "step": LOAD_ENTRY_NAME},
        {"grid": "grid-birch", "step": "overview_fib"},
        {"grid": "grid-birch", "step": "overview_sem"},
    ]

    every = client.post(
        "/app/workflow/grids/plan", headers=AUTH, json={"task_names": ["overview_sem"]}
    ).json()
    assert every["grid_names"] == ["grid-aspen", "grid-birch"]
    assert len(every["steps"]) == 4

    screen = client.post(
        "/app/workflow/grids/plan",
        headers=AUTH,
        json={"task_names": ["overview_sem"], "screen_all": True},
    ).json()
    assert screen["screen_all"] is True
    assert "inventory" in screen["note"]

    bad_task = client.post(
        "/app/workflow/grids/plan", headers=AUTH, json={"task_names": ["nope"]}
    )
    assert bad_task.status_code == 404
    assert bad_task.json()["detail"]["task_names"] == ["overview_sem", "overview_fib"]
    bad_grid = client.post(
        "/app/workflow/grids/plan",
        headers=AUTH,
        json={"task_names": ["overview_sem"], "grid_names": ["grid-oak"]},
    )
    assert bad_grid.status_code == 404
    assert bad_grid.json()["detail"]["grid_names"] == ["grid-aspen", "grid-birch"]
    malformed = client.post("/app/workflow/grids/plan", headers=AUTH, json={})
    assert malformed.status_code == 422


def test_render_markers_draws_the_items_on_any_beam_image(
    client, host, grid_with_overview
):
    """Any beam image in the experiment with the items on it, as the overview
    plot dialog draws them: saved beside the image for the agent to cite as
    evidence, with a preview in the answer. A grid name draws that grid's
    items; without one, every item. A poseless item is left off, not a
    failure."""
    import base64
    import os
    import shutil

    from fibsem.structures.settings import MicroscopeState

    host.experiment.add_new_lamella(MicroscopeState(), EventedDict())
    poseless = host.experiment.positions[-1]
    poseless.grid_id = grid_with_overview.id
    poseless.milling_pose = MicroscopeState()
    overview = host.experiment.grid_path(grid_with_overview) / "overview_sem"
    url = "/app/experiment/images/markers"
    resp = client.post(
        url,
        headers=AUTH,
        json={"path": str(overview / "overview.tif"), "grid_name": "grid-aspen"},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["path"] == str(overview / "markers" / "overview.png")
    assert os.path.getsize(body["path"]) > 0
    assert base64.b64decode(body["plot"]["image_b64_jpeg"])[:2] == b"\xff\xd8"
    assert len(body["items"]) == 3 and body["linked"] is True
    boxed = client.post(
        url,
        headers=AUTH,
        json={"path": str(overview / "overview.tif"), "fov": True, "current": True},
    )
    assert boxed.status_code == 200, boxed.text
    flag = client.post(
        url, headers=AUTH, json={"path": str(overview / "overview.tif"), "fov": 1}
    )
    assert flag.status_code == 422

    # One of the agent's own overviews, on no grid's record.
    own = os.path.join(str(host.experiment.path), "overviews", "mine.tif")
    os.makedirs(os.path.dirname(own), exist_ok=True)
    shutil.copy(overview / "overview.tif", own)
    mine = client.post(url, headers=AUTH, json={"path": own})
    assert mine.status_code == 200, mine.text
    assert mine.json()["path"].endswith(
        os.path.join("overviews", "markers", "mine.png")
    )
    assert len(mine.json()["items"]) == len(host.experiment.positions)
    assert "linked" not in mine.json()

    assert client.post(url, headers=AUTH, json={}).status_code == 422
    missing = client.post(url, headers=AUTH, json={"path": own + ".nope"})
    assert missing.status_code == 404
    unknown = client.post(url, headers=AUTH, json={"path": own, "grid_name": "x"})
    assert unknown.status_code == 404


def test_draw_image_saves_the_marks_drawn_beside_the_image(
    client, host, grid_with_overview
):
    """Marks drawn on a saved image, saved as drawn/<image>.png for the agent
    to look at and cite: measured lines labelled with their length and each
    place with its stage position, from the image's own metadata."""
    import base64

    overview = host.experiment.grid_path(grid_with_overview) / "overview_sem"
    path = str(overview / "overview.tif")
    url = "/app/experiment/images/drawn"
    marks = {
        "points": [{"x": 64, "y": 64, "shape": "target", "label": "site"}],
        "circles": [{"x": 30, "y": 30, "radius": 10}],
        "lines": [{"x1": 10, "y1": 100, "x2": 110, "y2": 100, "measure": True}],
    }
    resp = client.post(
        url, headers=AUTH, json={"path": path, "marks": marks, "crosshair": True}
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert without_time(body["path"]) == str(overview / "drawn" / "overview.png")
    assert os.path.getsize(body["path"]) > 0
    assert base64.b64decode(body["plot"]["image_b64_jpeg"])[:2] == b"\xff\xd8"
    # 100 px of a 200 um field 128 px wide.
    assert body["marks"]["lines"][0]["label"] == "156 \u00b5m"
    assert set(body["marks"]["points"][0]["stage"]) == {"x", "y"}

    # No marks: the image with its bars, as the export draws it.
    plain = client.post(url, headers=AUTH, json={"path": path})
    assert plain.status_code == 200 and plain.json()["marks"] is None

    bad = client.post(url, headers=AUTH, json={"path": path, "marks": {"arrows": []}})
    assert bad.status_code == 422 and "circles" in bad.json()["detail"]["message"]
    flag = client.post(url, headers=AUTH, json={"path": path, "crosshair": "yes"})
    assert flag.status_code == 422
    assert client.post(url, headers=AUTH, json={}).status_code == 422
    assert (
        client.post(url, headers=AUTH, json={"path": path + ".nope"}).status_code == 404
    )


def test_draw_image_shows_a_stack_s_plane(client, host):
    """On a fluorescence stack the agent draws one plane, the one asked or the
    one its marks are on, saved by its plane; the pair puts two planes of one
    stack side by side."""
    from tests.fixtures.fm_stacks import planes_stack

    path = str(Path(host.experiment.path) / "stack.ome.tiff")
    planes_stack(path)
    url = "/app/experiment/images/drawn"
    poi = {"points": [{"x": 80, "y": 20, "z": 2, "label": "POI"}]}
    resp = client.post(url, headers=AUTH, json={"path": path, "marks": poi})
    assert resp.status_code == 200, resp.text
    assert (
        without_time(resp.json()["path"])
        .replace(os.sep, "/")
        .endswith("drawn/stack-plane-3.png")
    )
    assert resp.json()["marks"]["points"][0]["z"] == 2
    asked = client.post(url, headers=AUTH, json={"path": path, "plane": 0})
    assert (
        without_time(asked.json()["path"])
        .replace(os.sep, "/")
        .endswith("drawn/stack-plane-1.png")
    )
    flat = client.post(url, headers=AUTH, json={"path": path})
    assert (
        without_time(flat.json()["path"])
        .replace(os.sep, "/")
        .endswith("drawn/stack.png")
    )
    for body in ({"plane": -1}, {"plane": "2"}, {"plane": 3}):
        refused = client.post(url, headers=AUTH, json={"path": path, **body})
        assert refused.status_code == 422, body
    too_deep = {"points": [{"x": 1, "y": 1, "z": 3}]}
    refused = client.post(url, headers=AUTH, json={"path": path, "marks": too_deep})
    assert refused.status_code == 422 and "0 to 2" in refused.text

    pair = client.post(
        "/app/experiment/images/pair",
        headers=AUTH,
        json={
            "before": path,
            "after": path,
            "marks": poi,
            "before_plane": 2,
            "after_plane": 0,
        },
    )
    assert pair.status_code == 200, pair.text
    assert (
        without_time(pair.json()["path"])
        .replace(os.sep, "/")
        .endswith("drawn/stack-plane-3-stack-plane-1.png")
    )


def test_draw_pair_puts_two_images_side_by_side_at_one_scale(
    client, host, grid_with_overview, microscope
):
    from PIL import Image

    from fibsem.structures.settings import BeamType, ImageSettings

    overview = host.experiment.grid_path(grid_with_overview) / "overview_sem"
    # Half the field of the overview: drawn half as wide.
    after = microscope.imaging.acquire(
        image_settings=ImageSettings(
            resolution=(128, 128), hfw=100e-6, beam_type=BeamType.ELECTRON
        )
    )
    after.save(str(overview / "after.tif"))
    resp = client.post(
        "/app/experiment/images/pair",
        headers=AUTH,
        json={
            "before": str(overview / "overview.tif"),
            "after": str(overview / "after.tif"),
            "marks": {"areas": [{"x": 40, "y": 40, "width": 20, "height": 20}]},
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert without_time(body["path"]) == str(overview / "drawn" / "overview-after.png")
    with Image.open(body["path"]) as saved:
        width = saved.size[0]
    # Each at most its source's width: the overview 128 px, the after 128 px
    # scaled to half the overview's 128 (one scale), plus the gap.
    assert width == 128 + 8 + 64


def test_draw_answers_each_layer_s_look_and_stats_and_draws_a_region(
    client, host, grid_with_overview
):
    """The agent sees how a picture was drawn and what its pixels hold, sets
    limits from those numbers and draws again; a box draws one region."""
    from PIL import Image

    overview = host.experiment.grid_path(grid_with_overview) / "overview_sem"
    path = str(overview / "overview.tif")
    url = "/app/experiment/images/drawn"
    resp = client.post(url, headers=AUTH, json={"path": path})
    assert resp.status_code == 200, resp.text
    ((name, stats),) = resp.json()["layers"].items()
    assert name == "SEM" and stats["auto"]
    assert (
        stats["min"] <= stats["p1"] <= stats["median"] <= stats["p99"] <= stats["max"]
    )

    clim = [stats["p1"], stats["median"]]
    looked = client.post(
        url,
        headers=AUTH,
        json={"path": path, "looks": {"SEM": {"clim": clim, "gamma": 0.8}}},
    ).json()["layers"]["SEM"]
    assert looked["look"]["clim"] == clim and not looked["auto"]
    assert looked["clipped_high"] >= 49

    boxed = client.post(
        url, headers=AUTH, json={"path": path, "box": [32, 32, 64, 64]}
    ).json()
    assert without_time(boxed["path"]).endswith("overview-box-32-32-64-64.png")
    with Image.open(boxed["path"]) as saved:
        assert saved.size[0] == 64

    for body in (
        {"looks": {"FIB": {}}},
        {"looks": {"SEM": {"clim": [5, 1]}}},
        {"looks": {"SEM": {"brightness": 1}}},
        {"box": [0, 0, 0, 10]},
        {"box": [500, 500, 10, 10]},
    ):
        refused = client.post(url, headers=AUTH, json={"path": path, **body})
        assert refused.status_code == 422, body


def test_a_pair_draws_after_with_before_s_limits(client, host):
    """A fade between two stacks shows as a fade: after is drawn with before's
    auto limits unless share_looks is off."""
    from tests.fixtures.fm_stacks import planes_stack

    first = str(Path(host.experiment.path) / "first.ome.tiff")
    second = str(Path(host.experiment.path) / "second.ome.tiff")
    planes_stack(first)
    planes_stack(second)
    url = "/app/experiment/images/pair"
    body = {"before": first, "after": second}
    shared = client.post(url, headers=AUTH, json=body).json()
    before, after = shared["before_layers"]["GFP"], shared["after_layers"]["GFP"]
    assert after["look"]["clim"] == before["look"]["clim"]
    alone = client.post(url, headers=AUTH, json={**body, "share_looks": False})
    assert alone.status_code == 200 and alone.json()["after_layers"]["GFP"]["auto"]


def test_analysis_measures_a_stack_s_points_profile_and_quality(client, host):
    from tests.fixtures.fm_stacks import planes_stack

    path = str(Path(host.experiment.path) / "stack.ome.tiff")
    planes_stack(path)
    # Plane z holds a 16 px bright block centred on (z * 32 + 16, 48).
    resp = client.post(
        "/app/experiment/analysis/intensity",
        headers=AUTH,
        json={"path": path, "points": [[16, 48], [48, 48]], "radius_px": 6},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["measurement"] == "intensity" and os.path.isfile(body["path"])
    assert [p["best_plane"] for p in body["result"]["points"]] == [0, 1]

    profile = client.post(
        "/app/experiment/analysis/profile",
        headers=AUTH,
        json={"path": path, "start": [16, 30], "end": [16, 70], "plane": 0},
    )
    assert profile.status_code == 200, profile.text
    result = profile.json()["result"]
    assert result["fwhm_px"] == pytest.approx(16, abs=1.5)
    assert result["fwhm_m"] == pytest.approx(result["fwhm_px"] * 1e-7)
    assert without_time(profile.json()["path"]).endswith(
        "stack-profile-16-30-16-70.png"
    )
    assert "values" not in result and "distance_px" not in result
    resampled = client.post(
        "/app/experiment/analysis/profile",
        headers=AUTH,
        json={"path": path, "start": [16, 30], "end": [16, 70], "points": 9},
    )
    assert resampled.status_code == 200, resampled.text
    assert len(resampled.json()["result"]["values"]) == 9

    quality = client.get(
        "/app/experiment/analysis/quality", headers=AUTH, params={"path": path}
    )
    assert quality.status_code == 200, quality.text
    assert len(quality.json()["result"]["plane_sharpness"]) == 3
    assert quality.json()["result"]["saturated"] == 0
    assert quality.json()["path"] is None

    histogram = client.post(
        "/app/experiment/analysis/histogram",
        headers=AUTH,
        json={"path": path, "plane": 0, "bins": 32, "box": [0, 0, 64, 64]},
    )
    assert histogram.status_code == 200, histogram.text
    assert len(histogram.json()["result"]["counts"]) == 32
    assert os.path.isfile(histogram.json()["path"])
    spectrum = client.post(
        "/app/experiment/analysis/spectrum", headers=AUTH, json={"path": path}
    )
    assert spectrum.status_code == 200, spectrum.text
    assert spectrum.json()["result"]["pixel_size"] == pytest.approx(1e-7)
    assert "radial_power" not in spectrum.json()["result"]

    for url, bad in (
        ("intensity", {"path": path, "points": [[500, 1]]}),
        ("intensity", {"path": path, "points": "16,48"}),
        ("intensity", {"path": path, "points": [[16, 48]], "channel": "RFP"}),
        ("profile", {"path": path, "start": [1, 1]}),
        ("profile", {"path": path, "start": [1, 1], "end": [9, 9], "plane": 7}),
        ("profile", {"path": path, "start": [1, 1], "end": [9, 9], "points": 1}),
        ("histogram", {"path": path, "bins": 1}),
        ("histogram", {"path": path, "box": [500, 500, 4, 4]}),
        ("spectrum", {"path": path, "box": [0, 0, 8, 8]}),
        ("spectrum", {"path": path, "points": 1}),
    ):
        refused = client.post(f"/app/experiment/analysis/{url}", headers=AUTH, json=bad)
        assert refused.status_code == 422, bad


def test_analysis_measures_coincidence_from_two_picked_points(client, host):
    from tests.test_coincidence_target import PIXEL_SIZE, SHAPE, _fib, _pair, make_scene

    folder = Path(host.experiment.path)
    scene = make_scene()
    sem, fib = _pair(scene, _fib(scene, 6e-6))
    sem.save(str(folder / "site-sem.tif"))
    fib.save(str(folder / "site-fib.tif"))
    h, w = SHAPE
    body = {
        "sem_path": str(folder / "site-sem.tif"),
        "sem_point": [w / 2, h / 2],
        "fib_path": str(folder / "site-fib.tif"),
        "fib_point": [w / 2, h / 2 - 6e-6 / PIXEL_SIZE],
    }
    resp = client.post("/app/experiment/analysis/coincidence", headers=AUTH, json=body)
    assert resp.status_code == 200, resp.text
    answer = resp.json()
    assert answer["result"]["vertical_move"]["dy"] == pytest.approx(6e-6, rel=1e-3)
    assert without_time(answer["path"]).endswith("site-sem-site-fib-coincidence.png")

    pairs = {
        "sem_path": body["sem_path"],
        "fib_path": body["fib_path"],
        "pairs": [
            {"sem": body["sem_point"], "fib": body["fib_point"], "label": "cell"},
            {"sem": [w / 2 + 40, h / 2], "fib": [w / 2 + 40, body["fib_point"][1]]},
        ],
    }
    resp = client.post("/app/experiment/analysis/coincidence", headers=AUTH, json=pairs)
    assert resp.status_code == 200, resp.text
    assert resp.json()["result"]["vertical_move"]["from_pairs"] == ["cell", "2"]
    for bad in (
        {**pairs, "sem_point": body["sem_point"], "fib_point": body["fib_point"]},
        {"sem_path": body["sem_path"], "fib_path": body["fib_path"]},
        {**pairs, "pairs": pairs["pairs"] * 6},
    ):
        refused = client.post(
            "/app/experiment/analysis/coincidence", headers=AUTH, json=bad
        )
        assert refused.status_code == 422, refused.text

    swapped = {**body, "sem_path": body["fib_path"], "fib_path": body["sem_path"]}
    refused = client.post(
        "/app/experiment/analysis/coincidence", headers=AUTH, json=swapped
    )
    assert refused.status_code == 422, refused.text
    assert "ELECTRON" in refused.text


def _milling_item(host):
    """The first item with the shipped protocol's milling tasks."""
    import copy

    import fibsem.applications.autolamella as autolamella

    protocol = AutoLamellaTaskProtocol.load(
        os.path.join(
            os.path.dirname(autolamella.__file__), "protocol", "task-protocol.yaml"
        )
    )
    item = host.experiment.positions[0]
    for name, config in protocol.task_config.items():
        item.task_config[name] = copy.deepcopy(config)
    return item


def test_item_draw_milling_draws_a_task_with_its_related_tasks_behind(
    client, host, microscope
):
    from fibsem.structures.settings import BeamType, ImageSettings

    item = _milling_item(host)
    url = f"/app/experiment/items/{item.name}/milling/drawn"
    # No FIB image of the item yet: say to pass one.
    none = client.post(url, headers=AUTH, json={"task_names": ["Rough Milling"]})
    assert none.status_code == 404 and "image_path" in none.json()["detail"]["message"]

    image = microscope.imaging.acquire(
        image_settings=ImageSettings(
            resolution=(384, 256), hfw=150e-6, beam_type=BeamType.ION
        )
    )
    path = os.path.join(str(item.path), "ref_ion_ib.tif")
    image.save(path)
    resp = client.post(
        url,
        headers=AUTH,
        json={
            "task_names": ["Rough Milling"],
            "image_path": path,
            "scan_direction": True,
            "alignment_area": True,
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert without_time(body["path"]) == os.path.join(
        str(item.path), "drawn", "ref_ion_ib-Rough Milling.png"
    )
    assert os.path.getsize(body["path"]) > 0
    assert body["stages"] == ["Rough Mill 01", "Rough Mill 02", "Stress Relief Feature"]
    # Fiducial and polishing, as the lamella editor shows them behind.
    assert sorted(body["background"]) == ["Fiducial 01", "Polishing Mill 01"]

    alone = client.post(
        url,
        headers=AUTH,
        json={"task_names": "Polishing", "image_path": path, "background": "none"},
    ).json()
    assert alone["stages"] == ["Polishing Mill 01"] and alone["background"] == []

    unknown = client.post(
        url, headers=AUTH, json={"task_names": ["Nope"], "image_path": path}
    )
    assert unknown.status_code == 404
    assert "Rough Milling" in unknown.json()["detail"]["task_names"]
    assert client.post(url, headers=AUTH, json={}).status_code == 422
    bad = client.post(
        url,
        headers=AUTH,
        json={"task_names": ["Polishing"], "image_path": path, "background": "x"},
    )
    assert bad.status_code == 422


def test_the_lamella_editor_s_related_tasks_are_the_lamella_s(host):
    item = _milling_item(host)
    related = [stage.name for stage in item.related_milling_stages("Polishing")]
    assert related == [
        "Fiducial 01",
        "Rough Mill 01",
        "Rough Mill 02",
        "Stress Relief Feature",
    ]
    # Setup places the lamella, so it shows all of its milling
    setup = [s.name for s in item.related_milling_stages("Setup Lamella Position")]
    polishing = [
        s.name
        for m in item.task_config["Polishing"].milling.values()
        for s in m.enabled_stages
    ]
    assert setup == related + polishing


def test_fm_overview_previews_in_colour_and_places_markers(
    client, host, grid_with_overview
):
    """A fluorescence overview is an OME-TIFF stack: the preview composites it
    channel-by-colour (a grey max-projection loses the channels), and markers
    go through the FM canvas's own reprojection, which reads the stage
    position and hardware geometry the mosaic recorded."""
    import numpy as np
    from PIL import Image

    from fibsem.fm.structures import (
        FluorescenceChannelMetadata,
        FluorescenceImage,
        FluorescenceImageMetadata,
    )
    from fibsem.structures.settings import FibsemStagePosition
    from fibsem.structures.system import FibsemHardwareGeometry
    from fibsem.workflows.status import TaskState, TaskStatus

    experiment = host.experiment
    grid = grid_with_overview
    centre = FibsemStagePosition(x=1e-3, y=-2e-3, z=0.0, r=0.0, t=0.0)
    outdir = experiment.grid_path(grid) / "overview_fm"
    outdir.mkdir(parents=True)
    # Two channels, red and green, in separate corners: the composite must
    # carry both hues, which a single-plane grey projection cannot.
    data = np.zeros((2, 3, 64, 64), dtype=np.uint16)
    data[0, :, :32, :32] = 4000
    data[1, :, 32:, 32:] = 4000
    channels = [
        FluorescenceChannelMetadata(
            name=f"Channel-{i:02d}",
            excitation_wavelength=488.0,
            power=0.5,
            exposure_time=0.1,
            gain=1.0,
            offset=0.0,
            color=colour,
        )
        for i, colour in enumerate(("red", "green"))
    ]
    metadata = FluorescenceImageMetadata(
        acquisition_datetime="2026-01-01T00:00:00",
        pixel_size_x=1e-7,
        pixel_size_y=1e-7,
        resolution=(64, 64),
        channels=channels,
        z_positions=[-1e-6, 0.0, 1e-6],
        stage_position=centre,
        geometry=FibsemHardwareGeometry(
            column_tilt=0,
            fib_column_tilt=52,
            shuttle_pre_tilt=0,
            rotation_reference=0,
            rotation_180=0,
            fm_is_pose=True,
            mirrors_back_view=True,
            camera_tilt=180.0,
        ),
    )
    # The linked items sit at the beam overview's centre (the stage origin);
    # put one at this mosaic's centre instead so it lands mid-image.
    experiment.positions[0].milling_pose.stage_position = centre
    FluorescenceImage(data=data, metadata=metadata).save(
        str(outdir / "overview.ome.tiff")
    )
    grid.task_history.append(
        TaskState(
            name="overview_fm",
            status=TaskStatus.Completed,
            outputs={"overview_fm": ["overview_fm/overview.ome.tiff"]},
        )
    )

    served = client.get(
        "/app/experiment/grids/grid-aspen/outputs/overview.ome.tiff", headers=AUTH
    )
    assert served.status_code == 200
    import io

    rgb = np.asarray(Image.open(io.BytesIO(served.content)).convert("RGB")).astype(int)
    top_left, bottom_right = rgb[8, 8], rgb[56, 56]
    assert top_left[0] > 150 and top_left[1] < 80  # red corner
    assert bottom_right[1] > 150 and bottom_right[0] < 80  # green corner
    # what the legend needs: the channels as drawn, and the z planes
    from fibsem.server.app_routes import IMAGE_METADATA_HEADER

    fm = json.loads(served.headers[IMAGE_METADATA_HEADER])["fm"]
    assert [c["name"] for c in fm["channels"]] == [c.name for c in metadata.channels]
    assert fm["z_planes"] == data.shape[-3]

    markers = client.get(
        "/app/experiment/grids/grid-aspen/outputs/overview.ome.tiff/markers",
        headers=AUTH,
    ).json()
    assert markers["image"]["beam_type"] == "FM"
    assert markers["image"]["width"] == 64 and markers["image"]["pixel_size"] == 1e-7
    assert markers["unplaced"] == []
    by_name = {m["item_name"]: m for m in markers["markers"]}
    at_centre = by_name[experiment.positions[0].name]
    assert at_centre["x"] == pytest.approx(32.0) and at_centre["y"] == pytest.approx(
        32.0
    )
    assert at_centre["inside"] is True
    assert by_name[experiment.positions[1].name]["inside"] is False
    # The inverse: the mosaic's centre pixel is the stage position it was taken at.
    converted = client.get(
        "/app/experiment/grids/grid-aspen/outputs/overview.ome.tiff/stage_position",
        params={"x": 32, "y": 32},
        headers=AUTH,
    ).json()["stage_position"]
    assert (converted["x"], converted["y"]) == pytest.approx((centre.x, centre.y))

    # The agent's markers picture draws on the max projection.
    drawn = client.post(
        "/app/experiment/images/markers",
        headers=AUTH,
        json={"path": str(outdir / "overview.ome.tiff"), "grid_name": "grid-aspen"},
    )
    assert drawn.status_code == 200, drawn.text
    assert drawn.json()["path"] == str(outdir / "markers" / "overview.png")
    assert os.path.getsize(drawn.json()["path"]) > 0
    assert len(drawn.json()["items"]) == 2

    listed = client.get("/app/experiment/grids", headers=AUTH).json()["items"][0][
        "overviews"
    ]
    assert listed == {
        "overview_sem": "overview.tif",
        "overview_fm": "overview.ome.tiff",
    }


def test_unlinked_items_fall_back_only_on_a_single_grid_experiment(
    client, host, grid_with_overview
):
    from fibsem.workflows.grids import GridRecord

    experiment = host.experiment
    for lamella in experiment.positions:
        lamella.grid_id = None
    # One grid recorded: every posed item is shown, flagged as unlinked.
    body = client.get(
        "/app/experiment/grids/grid-aspen/outputs/overview.tif/markers", headers=AUTH
    ).json()
    assert body["linked"] is False
    assert len(body["markers"]) == 2

    # A second grid: the same items would paint both grids, so neither gets them.
    experiment.add_grid(GridRecord(name="grid-birch"))
    body = client.get(
        "/app/experiment/grids/grid-aspen/outputs/overview.tif/markers", headers=AUTH
    ).json()
    assert body["linked"] is False
    assert body["markers"] == [] and body["unplaced"] == []
    assert "several grids" in body["reason"]


# -- lamella positions: the Lamella tab's buttons, for an agent at Drive ----------


@pytest.fixture
def driver(microscope, host, event_buffer):
    app = build_server(
        microscope,
        app_context=AutoLamellaAppContext(host, event_buffer=event_buffer),
        auth=AuthConfig.generate(level="drive", token=TOKEN),
    )
    with TestClient(app, raise_server_exceptions=False) as client:
        client.headers["Authorization"] = f"Bearer {TOKEN}"
        yield client


def test_an_item_is_added_where_the_stage_is(driver, host, microscope):
    from fibsem.structures.settings import FibsemStagePosition

    microscope.stage.move_absolute(FibsemStagePosition(x=1e-4, y=-2e-4))
    before = len(host.experiment.positions)
    resp = driver.post("/app/experiment/items", json={"name": "site-a"})
    assert resp.status_code == 200, resp.text
    item = resp.json()["item"]
    assert item["item_name"] == "site-a"
    assert len(host.experiment.positions) == before + 1
    lamella = host.experiment.get_lamella_by_name("site-a")
    assert lamella.milling_pose.stage_position.x == pytest.approx(1e-4)
    assert lamella.milling_angle is not None
    # Saved, as a click saves.
    from fibsem.applications.autolamella.structures import Experiment

    saved = Experiment.load(os.path.join(host.experiment.path, "experiment.yaml"))
    assert "site-a" in [p.name for p in saved.positions]

    taken = driver.post("/app/experiment/items", json={"name": "site-a"})
    assert taken.status_code == 422


def test_an_item_is_added_on_an_overview_the_agent_saved(
    driver, host, grid_with_overview
):
    """Headless round 12 H1: an overview from beam_acquire_overview is in no
    task's outputs, so item_add on it failed after approval."""
    import shutil

    from fibsem.workflows.outputs import saved_file

    experiment = host.experiment
    source = experiment.grid_path(grid_with_overview) / "overview_sem/overview.tif"
    shutil.copy(source, os.path.join(experiment.path, "grid01-overview.tif"))
    base = "/app/experiment/grids/grid-aspen/outputs/grid01-overview.tif"
    assert driver.get(base).status_code == 200
    assert driver.get(f"{base}/markers").json()["markers"] is not None
    resp = driver.post(
        "/app/experiment/items",
        json={
            "name": "on-saved",
            "overview": {
                "grid_name": "grid-aspen",
                "filename": "grid01-overview.tif",
                "px": [40.0, 90.0],
            },
        },
    )
    assert resp.status_code == 200, resp.text
    # Nothing outside the experiment folder.
    assert saved_file(experiment, experiment.path, "../outside.tif") is None


def test_an_item_is_added_under_an_overview_point(driver, host, grid_with_overview):
    # The marker for the new item lands back on the pixel it was added at: the
    # conversion is the markers' inverse.
    point = [40.0, 90.0]
    converted = driver.get(
        "/app/experiment/grids/grid-aspen/outputs/overview.tif/stage_position",
        params={"x": point[0], "y": point[1]},
    )
    assert converted.status_code == 200, converted.text
    assert converted.json()["grid_id"] == grid_with_overview.id
    by_fraction = driver.get(
        "/app/experiment/grids/grid-aspen/outputs/overview.tif/stage_position",
        params={"fx": point[0] / 128, "fy": point[1] / 128},
    ).json()
    assert by_fraction["stage_position"] == pytest.approx(
        converted.json()["stage_position"]
    )

    resp = driver.post(
        "/app/experiment/items",
        json={
            "name": "picked",
            "overview": {
                "grid_name": "grid-aspen",
                "filename": "overview.tif",
                "px": point,
            },
        },
    )
    assert resp.status_code == 200, resp.text
    assert host.experiment.get_lamella_by_name("picked").grid_id == (
        grid_with_overview.id
    )
    markers = driver.get(
        "/app/experiment/grids/grid-aspen/outputs/overview.tif/markers"
    ).json()
    marker = next(m for m in markers["markers"] if m["item_name"] == "picked")
    assert (marker["x"], marker["y"]) == pytest.approx(point, abs=0.5)

    outside = driver.get(
        "/app/experiment/grids/grid-aspen/outputs/overview.tif/stage_position",
        params={"x": 500, "y": 10},
    )
    assert outside.status_code == 422
    unknown = driver.get(
        "/app/experiment/grids/grid-aspen/outputs/nope.tif/stage_position",
        params={"x": 1, "y": 1},
    )
    assert unknown.status_code == 404
    assert unknown.json()["detail"]["filenames"] == ["overview.tif"]


def test_a_pose_is_set_from_the_stage_and_moved_back_to(driver, host, microscope):
    from fibsem.structures.settings import FibsemStagePosition

    name = host.experiment.positions[0].name
    microscope.stage.move_absolute(FibsemStagePosition(x=3e-4, y=1e-4))
    resp = driver.post(f"/app/experiment/items/{name}/poses/MILLING")
    assert resp.status_code == 200, resp.text
    lamella = host.experiment.get_lamella_by_name(name)
    assert lamella.milling_pose.stage_position.x == pytest.approx(3e-4)
    assert lamella.milling_angle is not None

    microscope.stage.move_absolute(FibsemStagePosition(x=0.0, y=0.0))
    moved = driver.post(
        f"/app/experiment/items/{name}/move_to", json={"pose": "MILLING"}
    )
    assert moved.status_code == 200, moved.text
    assert microscope.stage.position.get_value().x == pytest.approx(3e-4)
    assert moved.json()["stage_position"]["x"] == pytest.approx(3e-4)

    no_pose = driver.post(
        f"/app/experiment/items/{name}/move_to", json={"pose": "NOPE"}
    )
    assert no_pose.status_code == 404
    assert "MILLING" in no_pose.json()["detail"]["pose_names"]
    unknown = driver.post("/app/experiment/items/nope/poses/MILLING")
    assert unknown.status_code == 404
    assert name in unknown.json()["detail"]["item_names"]


def test_an_item_is_moved_to_a_point_and_the_stage_stays(driver, host, microscope):
    """Moving a lamella on an overview: its poses move, the stage doesn't."""
    from fibsem.applications.autolamella.structures import Experiment
    from fibsem.structures.settings import FibsemStagePosition

    name = host.experiment.positions[0].name
    microscope.stage.move_absolute(FibsemStagePosition(x=0.0, y=0.0))
    resp = driver.post(
        f"/app/experiment/items/{name}/position",
        json={"stage_position": {"x": 2e-4, "y": -1e-4, "z": 0, "r": 0, "t": 0}},
    )
    assert resp.status_code == 200, resp.text
    lamella = host.experiment.get_lamella_by_name(name)
    assert lamella.milling_pose.stage_position.x == pytest.approx(2e-4)
    assert lamella.milling_pose.stage_position.y == pytest.approx(-1e-4)
    assert microscope.stage.position.get_value().x == pytest.approx(0.0)
    saved = Experiment.load(os.path.join(host.experiment.path, "experiment.yaml"))
    moved = next(p for p in saved.positions if p.name == name)
    assert moved.milling_pose.stage_position.x == pytest.approx(2e-4)

    nowhere = driver.post(f"/app/experiment/items/{name}/position", json={})
    assert nowhere.status_code == 422
    there = {"stage_position": {"x": 0, "y": 0, "z": 0, "r": 0, "t": 0}}
    with run_working_on(host.runner, name):
        refused = driver.post(f"/app/experiment/items/{name}/position", json=there)
        assert refused.status_code == 409
        assert f"working on {name}" in refused.json()["detail"]["message"]
    with run_working_on(host.runner, "another"):
        moved = driver.post(f"/app/experiment/items/{name}/position", json=there)
        assert moved.status_code == 200, moved.text


def test_an_item_s_objective_position_is_applied_to_all(driver, host):
    """Apply to All Lamella: one lamella's stored objective position on every
    lamella with a fluorescence pose."""
    from fibsem.structures.settings import MicroscopeState

    host.experiment.add_new_lamella(MicroscopeState(), EventedDict(), name="second")
    positions = host.experiment.positions
    for lamella in positions[:2]:
        lamella.fluorescence_pose = MicroscopeState()
    with_pose = [p for p in positions if p.fluorescence_pose is not None]
    source = with_pose[0]
    source.fluorescence_pose.objective_position = 1.25e-3
    route = f"/app/experiment/items/{source.name}/objective_position/apply_to_all"
    resp = driver.post(route)
    assert resp.status_code == 200, resp.text
    assert resp.json()["items"] == len(with_pose)
    assert all(
        p.fluorescence_pose.objective_position == pytest.approx(1.25e-3)
        for p in with_pose
    )

    # The lamella a run is on is left as it is.
    busy = with_pose[-1]
    busy.fluorescence_pose.objective_position = 2e-3
    source.fluorescence_pose.objective_position = 1.5e-3
    with run_working_on(host.runner, busy.name):
        resp = driver.post(route)
    assert resp.json()["skipped"] == [busy.name]
    assert busy.fluorescence_pose.objective_position == pytest.approx(2e-3)


def test_a_pose_is_not_set_from_the_stage_while_a_run_is_on(driver, host):
    """The run moves the stage, so the pose would be wherever it left it."""
    name = host.experiment.positions[0].name
    before = host.experiment.get_lamella_by_name(name).milling_pose
    host.runner.is_running = True
    try:
        refused = driver.post(f"/app/experiment/items/{name}/poses/MILLING")
        assert refused.status_code == 409
        assert refused.json()["detail"]["error_type"] == "task_running"
    finally:
        host.runner.is_running = False
    assert host.experiment.get_lamella_by_name(name).milling_pose is before


def test_an_item_is_removed_but_not_the_one_a_run_is_on(driver, host):
    host.experiment.add_new_lamella(MicroscopeState(), EventedDict(), name="spare")
    with run_working_on(host.runner, "spare"):
        refused = driver.delete("/app/experiment/items/spare")
        assert refused.status_code == 409
        assert refused.json()["detail"]["error_type"] == "task_running"
    with run_working_on(host.runner, host.experiment.positions[0].name):
        removed = driver.delete("/app/experiment/items/spare")
    assert removed.status_code == 200
    assert host.experiment.get_lamella_by_name("spare") is None


def test_several_items_are_added_with_their_descriptions_in_one_call(driver, host):
    at = {"x": 1e-4, "y": 0, "z": 0, "r": 0, "t": 0}
    resp = driver.post(
        "/app/experiment/items",
        json={
            "sites": [
                {"name": "b-1", "stage_position": at, "description": "square B3"},
                {"name": "b-2", "stage_position": {**at, "y": 1e-4}},
            ]
        },
    )
    assert resp.status_code == 200, resp.text
    assert [i["item_name"] for i in resp.json()["added"]] == ["b-1", "b-2"]
    assert host.experiment.get_lamella_by_name("b-1").description == "square B3"
    assert resp.json()["added"][0]["description"] == "square B3"


def test_a_refused_site_stops_the_rest_and_names_those_added(driver, host):
    at = {"x": 1e-4, "y": 0, "z": 0, "r": 0, "t": 0}
    host.experiment.add_new_lamella(MicroscopeState(), EventedDict(), name="taken")
    sites = [
        {"name": "c-1", "stage_position": at},
        {"name": "taken", "stage_position": at},
        {"name": "c-3", "stage_position": at},
    ]
    refused = driver.post("/app/experiment/items", json={"sites": sites})
    assert refused.status_code == 422
    detail = refused.json()["detail"]
    assert detail["message"].startswith("Site 2:")
    assert detail["added"] == ["c-1"]
    assert host.experiment.get_lamella_by_name("c-3") is None
    # Never where the stage is, and never beside one item's own fields.
    here = driver.post("/app/experiment/items", json={"sites": [{"name": "x"}]})
    assert here.status_code == 422
    both = driver.post("/app/experiment/items", json={"name": "y", "sites": [sites[2]]})
    assert both.status_code == 422
    assert host.experiment.get_lamella_by_name("c-3") is None


def test_several_items_are_removed_until_one_is_refused(driver, host):
    for name in ("d-1", "d-2", "d-3"):
        host.experiment.add_new_lamella(MicroscopeState(), EventedDict(), name=name)
    with run_working_on(host.runner, "d-2"):
        refused = driver.post(
            "/app/experiment/items/remove", json={"item_names": ["d-1", "d-2", "d-3"]}
        )
    assert refused.status_code == 409
    assert refused.json()["detail"]["removed"] == ["d-1"]
    removed = driver.post(
        "/app/experiment/items/remove", json={"item_names": ["d-2", "d-3"]}
    )
    assert removed.status_code == 200, removed.text
    assert removed.json()["removed"] == ["d-2", "d-3"]
    assert [host.experiment.get_lamella_by_name(n) for n in ("d-1", "d-2", "d-3")] == [
        None,
        None,
        None,
    ]


def test_an_item_is_not_added_where_the_stage_is_while_a_run_is_on(driver, host):
    """The run has moved the stage, so "here" is wherever it left it; a given
    stage_position is still taken."""
    host.runner.is_running = True
    try:
        refused = driver.post("/app/experiment/items", json={"name": "here"})
        assert refused.status_code == 409
        assert "stage_position" in refused.json()["detail"]["message"]
        given = driver.post(
            "/app/experiment/items",
            json={
                "name": "given",
                "stage_position": {"x": 1e-4, "y": 0, "z": 0, "r": 0, "t": 0},
            },
        )
        assert given.status_code == 200, given.text
    finally:
        host.runner.is_running = False
    assert host.experiment.get_lamella_by_name("here") is None


def test_position_edits_need_drive(client, host):
    name = host.experiment.positions[0].name
    assert (
        client.post("/app/experiment/items", headers=AUTH, json={}).status_code == 403
    )
    assert (
        client.delete(f"/app/experiment/items/{name}", headers=AUTH).status_code == 403
    )
    assert (
        client.post(
            f"/app/experiment/items/{name}/move_to",
            headers=AUTH,
            json={"pose": "MILLING"},
        ).status_code
        == 403
    )


# --- the experiment's files (D3) ----------------------------------------------

OVERVIEW = "grids/grid-aspen/overview_sem/overview.tif"


def test_experiment_files_list_one_folder_at_watch(client, host, grid_with_overview):
    (Path(host.experiment.path) / "notes.md").write_bytes(b"# notes\n")
    top = client.get("/app/experiment/files", headers=AUTH)
    assert top.status_code == 200
    entries = {e["name"]: e for e in top.json()["entries"]}
    assert entries["grids"]["kind"] == "folder"
    assert entries["grids"]["images"] == 1  # the overview, three folders down
    notes = entries["notes.md"]
    assert (notes["kind"], notes["size"], notes["path"]) == ("text", 8, "notes.md")
    assert notes["modified"]
    assert "images" not in notes
    below = client.get(
        "/app/experiment/files",
        params={"dir": "grids/grid-aspen/overview_sem"},
        headers=AUTH,
    ).json()
    assert below["dir"] == "grids/grid-aspen/overview_sem"
    assert [(e["path"], e["kind"]) for e in below["entries"]] == [(OVERVIEW, "image")]
    file = client.get("/app/experiment/files", params={"dir": OVERVIEW}, headers=AUTH)
    assert file.status_code == 422


def test_experiment_files_list_numbered_folders_in_number_order(tmp_path):
    for name in ("100-nice-bream", "10-funky-pony", "9-cool-badger", "Notes", "a.md"):
        (tmp_path / name).mkdir() if "." not in name else (tmp_path / name).touch()
    names = [e["name"] for e in list_folder(str(tmp_path))["entries"]]
    assert names == [
        "9-cool-badger",
        "10-funky-pony",
        "100-nice-bream",
        "Notes",
        "a.md",
    ]


def test_experiment_files_read_text_and_image_previews(
    client, host, grid_with_overview
):
    (Path(host.experiment.path) / "notes.md").write_bytes(b"# notes\n")
    text = client.get("/app/experiment/files/notes.md", headers=AUTH).json()
    assert text["text"] == "# notes\n"
    assert text["truncated"] is False

    image = client.get(f"/app/experiment/files/{OVERVIEW}", headers=AUTH).json()
    assert image["summary"]["kind"] == "image"
    assert image["summary"]["beam_type"] == "ELECTRON"
    assert image["summary"]["pixel_size"] == pytest.approx(200e-6 / 128)
    preview = image["preview"]
    assert (preview["width"], preview["full_width"]) == (128, 128)
    assert preview["image_b64_jpeg"]
    assert preview["preview_pixelsize"] == pytest.approx(200e-6 / 128)
    # A thumbnail: the preview at most this wide.
    small = client.get(
        f"/app/experiment/files/{OVERVIEW}", params={"width": 64}, headers=AUTH
    ).json()["preview"]
    assert (small["width"], small["full_width"]) == (64, 128)
    # An absolute path inside the experiment, as an image answer gives it, too.
    absolute = os.path.join(str(host.experiment.path), OVERVIEW)
    served = client.get("/app/experiment/files/" + absolute, headers=AUTH)
    assert served.json()["path"] == os.path.realpath(absolute)


def test_an_image_read_is_kept_by_the_browser_until_the_file_changes(
    client, host, grid_with_overview
):
    url = f"/app/experiment/files/{OVERVIEW}"
    first = client.get(url, params={"width": 64}, headers=AUTH)
    tag = first.headers["ETag"]
    assert first.headers["Cache-Control"] == "no-cache"

    again = client.get(
        url, params={"width": 64}, headers={**AUTH, "If-None-Match": tag}
    )
    assert again.status_code == 304
    other = client.get(
        url, params={"width": 96}, headers={**AUTH, "If-None-Match": tag}
    )
    assert other.status_code == 200 and other.headers["ETag"] != tag

    path = Path(host.experiment.path) / OVERVIEW
    os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 10**9))
    changed = client.get(
        url, params={"width": 64}, headers={**AUTH, "If-None-Match": tag}
    )
    assert changed.status_code == 200 and changed.json()["preview"]["image_b64_jpeg"]
    listing = client.get(
        "/app/experiment/files/" + os.path.dirname(OVERVIEW), headers=AUTH
    )
    assert "ETag" not in listing.headers


def test_an_images_raw_planes_for_the_web_viewer(client, host, grid_with_overview):
    import numpy as np

    from fibsem.structures.image import FibsemImage

    url = f"/app/experiment/planes/{OVERVIEW}"
    answer = client.get(url, headers=AUTH)
    assert answer.status_code == 200
    header = json.loads(answer.headers["X-Planes"])
    # the client undoes the gzip, as a browser does
    values = np.frombuffer(answer.content, dtype=header["dtype"])
    image = FibsemImage.load(os.path.join(str(host.experiment.path), OVERVIEW))
    np.testing.assert_array_equal(values.reshape(header["shape"])[0, 0], image.data)
    again = client.get(url, headers={**AUTH, "If-None-Match": answer.headers["ETag"]})
    assert again.status_code == 304
    refused = client.get(url, params={"factor": 3}, headers=AUTH)
    assert refused.status_code == 422
    # zoomed in: the region on screen, at full size
    region = client.get(url, params={"box": "32,16,20,10"}, headers=AUTH)
    header = json.loads(region.headers["X-Planes"])
    assert header["shape"] == [1, 1, 10, 20] and header["box"] == [32, 16, 20, 10]
    values = np.frombuffer(region.content, dtype=header["dtype"]).reshape(10, 20)
    np.testing.assert_array_equal(values, image.data[16:26, 32:52])
    for box in ("1,2", "a,b,c,d", "120,0,20,10"):
        bad = client.get(url, params={"box": box}, headers=AUTH)
        assert bad.status_code == 422, box


def test_experiment_files_crop_at_native_resolution(client, grid_with_overview):
    url = f"/app/experiment/files/{OVERVIEW}"
    box = client.get(url, params={"box": "32,16,20,10"}, headers=AUTH).json()
    preview = box["preview"]
    assert preview["region"] == {"x": 32, "y": 16, "width": 20, "height": 10}
    assert (preview["width"], preview["height"]) == (20, 10)
    # Native resolution: a preview pixel is a source pixel; the field is the region's.
    assert preview["preview_pixelsize"] == pytest.approx(200e-6 / 128)
    assert preview["hfw"] == pytest.approx(20 * 200e-6 / 128)
    assert box["summary"]["shape"] == [128, 128]

    fraction = client.get(
        url, params={"fraction": "0.5,0.25,0.25,0.5"}, headers=AUTH
    ).json()
    assert fraction["preview"]["region"] == {
        "x": 64,
        "y": 32,
        "width": 32,
        "height": 64,
    }

    for params in (
        {"box": "500,500,10,10"},  # misses the image
        {"fraction": "0.5,0.5,2,1"},  # not a fraction
        {"box": "1,2,3"},
        {"box": "a,b,c,d"},
        {"box": "0,0,8,8", "fraction": "0,0,0.5,0.5"},
    ):
        refused = client.get(url, params=params, headers=AUTH)
        assert refused.status_code == 422, params


def test_overview_cells_name_its_tiles_and_crop_by_name(
    client, host, grid_with_overview
):
    """A tiled overview shown cut into its tiles, lettered and numbered, each
    with its box and centre stage position; cells cropped by name; and a point
    or marks read off a crop's picture converted to the image's pixels."""
    import base64

    overview = host.experiment.grid_path(grid_with_overview) / "overview_sem"
    (overview / "overview").mkdir()
    tiles = [{"row": r, "col": c} for r in range(2) for c in range(3)]
    (overview / "overview" / "overview-metadata.json").write_text(
        json.dumps({"settings": {"overlap": 0.0}, "tiles": tiles})
    )
    url = f"/app/experiment/files/{OVERVIEW}"
    shown = client.get(url, params={"cells": "true"}, headers=AUTH).json()["preview"]
    cells = shown["cells"]
    assert (cells["kind"], cells["columns"], cells["rows"]) == ("tiles", 3, 2)
    items = {item["name"]: item for item in cells["items"]}
    assert list(items) == ["A1", "B1", "C1", "A2", "B2", "C2"]
    assert items["B2"]["box"] == [43, 64, 42, 64]
    assert set(items["B2"]["stage"]) == {"x", "y"}
    assert base64.b64decode(shown["image_b64_jpeg"])[:2] == b"\xff\xd8"

    crops = client.get(url, params={"cells": "c1,B2"}, headers=AUTH).json()["crops"]
    assert [crop["name"] for crop in crops] == ["C1", "B2"]
    assert crops[1]["preview"]["region"] == {
        "x": 43,
        "y": 64,
        "width": 42,
        "height": 64,
    }
    assert crops[1]["preview"]["width"] == 42
    assert crops[1]["stage"] == items["B2"]["stage"]
    for params in (
        {"cells": "D1"},
        {"cells": ",".join(["A1"] * 9)},
        {"cells": "true", "box": "0,0,8,8"},
        {"cells": "A1", "box": "0,0,8,8"},
    ):
        refused = client.get(url, params=params, headers=AUTH)
        assert refused.status_code == 422, params

    path = str(overview / "overview.tif")

    def stage(**params):
        resp = client.get(
            "/app/experiment/images/stage_position",
            params={"path": path, **params},
            headers=AUTH,
        )
        assert resp.status_code == 200, resp.text
        return resp.json()["stage_position"]

    assert stage(x=5, y=6, crop="B2") == stage(x=48, y=70)
    assert stage(fx=0.5, fy=0.5, crop="10,10,20,40") == stage(x=20, y=30)
    bad = client.get(
        "/app/experiment/images/stage_position",
        params={"path": path, "x": 1, "y": 1, "crop": "Z1"},
        headers=AUTH,
    )
    assert bad.status_code == 422

    drawn = client.post(
        "/app/experiment/images/drawn",
        headers=AUTH,
        json={"path": path, "marks": {"crop": "B2", "points": [{"x": 5, "y": 6}]}},
    ).json()
    point = drawn["marks"]["points"][0]
    assert (point["x"], point["y"]) == (48, 70)

    jpeg = client.get(
        f"/app/experiment/grids/{grid_with_overview.name}/outputs/overview.tif",
        params={"cells": "true"},
        headers=AUTH,
    )
    assert jpeg.status_code == 200 and jpeg.content[:2] == b"\xff\xd8"
    metadata = json.loads(jpeg.headers["X-Image-Metadata"])
    assert len(metadata["cells"]["items"]) == 6


def test_the_agent_reads_image_answers_with_experiment_relative_paths(
    client, host, grid_with_overview
):
    """Through the MCP server an image tool names its file relative to the open
    experiment, once, and a crop of cells says what its crops share once
    (`agent_view`); the route still answers the whole path."""
    pytest.importorskip("mcp")
    from fibsem.ai.agent.mcp.server import build_mcp_server

    client.headers["Authorization"] = f"Bearer {TOKEN}"
    mcp_server = build_mcp_server(client, client.get("/capabilities").json())
    overview = host.experiment.grid_path(grid_with_overview) / "overview_sem"
    relative = os.path.relpath(overview / "overview.tif", host.experiment.path)
    relative = relative.replace(os.sep, "/")

    def answer(tool, arguments):
        result = asyncio.run(mcp_server.call_tool(tool, arguments))
        if isinstance(result, tuple):
            result = result[0]
        contents = list(getattr(result, "content", result))
        return json.loads(next(c.text for c in contents if c.type == "text"))

    read = answer("experiment_read_file", {"path": relative})
    assert read["path"] == relative and "path" not in read["summary"]
    crops = answer("analysis_crop_image", {"path": relative, "cells": ["A1", "B1"]})
    assert [c["name"] for c in crops["crops"]] == ["A1", "B1"]
    assert crops["crops"][1]["preview"]["region"]["x"] > 0
    assert crops["crop_preview"]["preview_pixelsize"] > 0
    drawn = answer(
        "analysis_draw_image",
        {"path": relative, "marks": {"points": [{"x": 64, "y": 64, "label": "a"}]}},
    )
    assert drawn["path"].startswith(os.path.dirname(relative) + "/drawn/")
    assert drawn["marks"]["points"][0].keys() == {"label", "stage"}
    grid = answer(
        "grid_get_output_image",
        {"grid_name": grid_with_overview.name, "filename": "overview.tif"},
    )
    assert grid["metadata"]["path"] == relative
    route = client.get(f"/app/experiment/files/{relative}", headers=AUTH).json()
    assert os.path.isabs(route["path"])


def test_experiment_files_stay_inside_the_experiment(client, host, tmp_path):
    outside = tmp_path / "elsewhere.md"
    outside.write_text("secret")
    (Path(host.experiment.path) / "link.md").symlink_to(outside)
    (Path(host.experiment.path) / "notes.md").write_bytes(b"# notes\n")
    for path in ("..%2Felsewhere.md", "link.md", str(outside)):
        refused = client.get(f"/app/experiment/files/{path}", headers=AUTH)
        assert refused.status_code == 403, path
        assert refused.json()["detail"]["error_type"] == "not_allowed"
    escape = client.get("/app/experiment/files", params={"dir": ".."}, headers=AUTH)
    assert escape.status_code == 403
    assert client.get("/app/experiment/files/nope.md", headers=AUTH).status_code == 404
    # Only an image crops.
    text = client.get(
        "/app/experiment/files/notes.md", params={"box": "0,0,1,1"}, headers=AUTH
    )
    assert text.status_code == 422


def test_experiment_files_need_an_open_experiment(client, host):
    host.experiment = None
    for url in ("/app/experiment/files", "/app/experiment/files/notes.md"):
        refused = client.get(url, headers=AUTH)
        assert refused.status_code == 409
        assert refused.json()["detail"]["error_type"] == "no_experiment"


def test_mcp_server_reads_experiment_files_as_tools_and_resources(
    client, host, grid_with_overview
):
    pytest.importorskip("mcp")
    from fibsem.ai.agent.mcp.server import build_mcp_server

    (Path(host.experiment.path) / "notes.md").write_bytes(b"# notes\n")
    client.headers["Authorization"] = f"Bearer {TOKEN}"
    mcp_server = build_mcp_server(client, client.get("/capabilities").json())

    result = asyncio.run(
        mcp_server.call_tool(
            "analysis_crop_image", {"path": OVERVIEW, "box": [0, 0, 16, 16]}
        )
    )
    if isinstance(result, tuple):
        result = result[0]
    contents = list(getattr(result, "content", result))
    image = next(c for c in contents if getattr(c, "type", None) == "image")
    assert image.mime_type == "image/jpeg"
    answer = json.loads(contents[0].text)
    assert answer["preview"]["region"]["width"] == 16
    assert answer["preview"]["image_index"] == 0

    # resources/list: the experiment's top level only, not every file below it.
    listed = {str(r.uri) for r in asyncio.run(mcp_server.list_resources())}
    assert {"experiment://grids", "experiment://notes.md"} <= listed
    assert not any(OVERVIEW in uri for uri in listed)
    templates = asyncio.run(mcp_server.list_resource_templates())
    assert [t.uri_template for t in templates] == ["experiment://{+path}"]

    text = list(asyncio.run(mcp_server.read_resource("experiment://notes.md")))
    assert json.loads(text[0].content)["text"] == "# notes\n"
    read = list(asyncio.run(mcp_server.read_resource(f"experiment://{OVERVIEW}")))
    assert [c.mime_type for c in read] == ["application/json", "image/jpeg"]
    assert read[1].content[:2] == b"\xff\xd8"
    assert json.loads(read[0].content)["summary"]["beam_type"] == "ELECTRON"
    folder = list(asyncio.run(mcp_server.read_resource("experiment://grids")))
    assert [e["name"] for e in json.loads(folder[0].content)["entries"]] == [
        "grid-aspen"
    ]


def test_thickness_reads_a_saved_fib_image_over_http_and_mcp(client, host):
    """The band measured off a saved FIB image in the experiment,
    around the item's POI, by the route and by the Watch tool, with the
    result's plot."""
    pytest.importorskip("mcp")
    from fibsem.ai.agent.mcp.server import build_mcp_server
    from fibsem.structures.settings import BeamType
    from fibsem.workflows.status import TaskState
    from tests.test_lamella_thickness import band_image

    lamella = host.experiment.positions[0]
    os.makedirs(lamella.path, exist_ok=True)
    fname = "ref_Polishing_final_high_res_ib.tif"
    image = band_image(235, angle_deg=0.6)
    image.metadata.microscope_state = MicroscopeState()  # a saved image has one
    image.metadata.image_settings.beam_type = BeamType.ION
    image.save(os.path.join(lamella.path, fname))
    sem = "ref_Polishing_final_high_res_eb.tif"
    image.metadata.image_settings.beam_type = BeamType.ELECTRON
    image.save(os.path.join(lamella.path, sem))
    lamella.task_history.append(
        TaskState(name="Polishing", outputs={"final_fib": [fname], "final_sem": [sem]})
    )
    route = f"/app/experiment/items/{lamella.name}/thickness"
    image_path = os.path.join(lamella.name, fname)

    answer = client.post(route, json={"path": image_path}, headers=AUTH).json()
    assert answer["thickness_nm"]["mean"] == pytest.approx(235, abs=10)
    assert answer["angle_deg"] == pytest.approx(0.6, abs=0.05)
    # This item has no trench patterns, so the window is the default.
    assert answer["window_um"] == [10.0, 4.0]
    assert answer["window_from"] == "default"
    assert answer["plot"]["image_b64_jpeg"]
    # Saved beside the image, as an autofocus run is.
    saved = answer["saved_to"]
    assert saved == os.path.join(lamella.path, "thickness", fname[: -len(".tif")])
    assert sorted(os.listdir(saved)) == ["data.json", "plot.png", "window.tif"]

    assert answer["warnings"] == []
    narrow = client.post(
        route, json={"path": image_path, "width_um": "5"}, headers=AUTH
    ).json()
    assert narrow["continuity"]["columns"] == 512
    assert narrow["window_from"] == "given"

    # Any FIB image in the experiment, not only a recorded output: the
    # agent's own check image (refused mid-task).
    own = os.path.join(lamella.path, "polish-checks", "check_01_ib.tif")
    os.makedirs(os.path.dirname(own))
    image.metadata.image_settings.beam_type = BeamType.ION
    image.save(own)
    checked = client.post(route, json={"path": own}, headers=AUTH).json()
    assert checked["thickness_nm"]["mean"] == pytest.approx(235, abs=10)
    assert checked["saved_to"] == os.path.join(
        os.path.dirname(own), "thickness", "check_01_ib"
    )

    unknown = client.post(route, json={"path": "nope.tif"}, headers=AUTH)
    assert unknown.status_code == 404
    outside = client.post(route, json={"path": "/etc/hostname"}, headers=AUTH)
    assert outside.status_code == 403
    refused = client.post(
        route, json={"path": os.path.join(lamella.name, sem)}, headers=AUTH
    )
    assert refused.status_code == 422
    assert client.post(route, json={}, headers=AUTH).status_code == 422
    bad = client.post(
        route, json={"path": image_path, "height_um": "tall"}, headers=AUTH
    )
    assert bad.status_code == 422

    client.headers["Authorization"] = f"Bearer {TOKEN}"
    mcp_server = build_mcp_server(client, client.get("/capabilities").json())
    result = asyncio.run(
        mcp_server.call_tool(
            "item_measure_thickness", {"item_name": lamella.name, "path": image_path}
        )
    )
    if isinstance(result, tuple):
        result = result[0]
    contents = list(getattr(result, "content", result))
    assert any(getattr(c, "type", None) == "image" for c in contents)
    text = json.loads(contents[0].text)
    assert text["thickness_nm"]["mean"] == pytest.approx(235, abs=10)
    assert text["plot"]["image_index"] == 0


def test_thickness_is_read_around_a_given_centre(client, host):
    """An image taken off the item's POI: the agent centres the window on the
    band it sees, and the answer says it did."""
    from fibsem.structures.settings import BeamType
    from tests.test_lamella_thickness import FINE, HEIGHT, WIDTH, band_image

    lamella = host.experiment.positions[0]
    os.makedirs(lamella.path, exist_ok=True)
    image = band_image(235, offset_px=100)
    image.metadata.microscope_state = MicroscopeState()  # a saved image has one
    image.metadata.image_settings.beam_type = BeamType.ION
    image.save(os.path.join(lamella.path, "off_centre_ib.tif"))
    route = f"/app/experiment/items/{lamella.name}/thickness"
    path = os.path.join(lamella.name, "off_centre_ib.tif")

    at_poi = client.post(route, json={"path": path}, headers=AUTH).json()
    assert at_poi["centre_from"] in ("poi", "image_centre")
    assert at_poi["centre_offset_nm"] == pytest.approx(100 * FINE * 1e9, abs=15)

    centre = [WIDTH / 2, HEIGHT / 2 - 100]
    given = client.post(
        route, json={"path": path, "centre": centre}, headers=AUTH
    ).json()
    assert given["centre_from"] == "given"
    assert given["poi"]["y"] == pytest.approx(100 * FINE, rel=0.02)
    assert given["centre_offset_nm"] == pytest.approx(0, abs=15)
    assert given["thickness_nm"]["mean"] == pytest.approx(235, abs=10)

    bad = client.post(route, json={"path": path, "centre": [1]}, headers=AUTH)
    assert bad.status_code == 422


def test_the_thickness_window_comes_from_the_trench_patterns():
    """Along: nine tenths of the narrowest trench pattern; across: the widest
    gap (the rough slab) and half a micron into each trench."""
    from types import SimpleNamespace

    from fibsem.applications.autolamella.structures import Lamella
    from fibsem.milling.patterning.patterns.trench import TrenchPattern

    def task(sync, *patterns):
        stages = [SimpleNamespace(pattern=p) for p in patterns]
        return SimpleNamespace(
            sync_to_poi=sync, milling={"mill": SimpleNamespace(stages=stages)}
        )

    rough = TrenchPattern(width=12e-6, spacing=2e-6)
    polish = TrenchPattern(width=10e-6, spacing=0.25e-6)
    lamella = SimpleNamespace(
        task_config={
            "Rough Milling": task(True, rough),
            "Polishing": task(True, polish),
            "Elsewhere": task(False, TrenchPattern(width=1e-6, spacing=9e-6)),
        }
    )
    width, height = Lamella.trench_window(lamella)
    assert width == pytest.approx(9e-6)
    assert height == pytest.approx(3e-6)
    assert Lamella.trench_window(SimpleNamespace(task_config={})) is None


def test_a_fluorescence_stack_reads_one_plane_in_some_channels(client, host):
    """The files route shows a stack's max projection, or plane z in the named
    channels; its fm block says how sharp each plane is. The agent's read tool
    sends the same arguments."""
    import numpy as np

    from fibsem.fm.structures import (
        FluorescenceChannelMetadata,
        FluorescenceImage,
        FluorescenceImageMetadata,
    )

    data = np.zeros((2, 5, 32, 32), dtype=np.uint16)
    data[0, 1, 8:12, 8:12] = 4000
    data[1, 3, 20:24, 20:24] = 4000
    channels = [
        FluorescenceChannelMetadata(
            name=name,
            excitation_wavelength=488.0,
            power=0.5,
            exposure_time=0.1,
            gain=1.0,
            offset=0.0,
            color=colour,
        )
        for name, colour in (("GFP", "green"), ("Reflection", "gray"))
    ]
    metadata = FluorescenceImageMetadata(
        acquisition_datetime="2026-01-01T00:00:00",
        pixel_size_x=1e-7,
        pixel_size_y=1e-7,
        resolution=(32, 32),
        channels=channels,
        z_positions=[i * 5e-7 for i in range(5)],
    )
    path = Path(host.experiment.path) / "stack.ome.tiff"
    FluorescenceImage(data=data, metadata=metadata).save(str(path))
    (Path(host.experiment.path) / "notes.md").write_bytes(b"# notes\n")
    url = "/app/experiment/files/stack.ome.tiff"

    whole = client.get(url, headers=AUTH).json()
    assert whole["summary"]["preview_of"] == {"z": None, "channels": None}
    gfp, reflection = whole["summary"]["fm"]["channels"]
    assert gfp["sharpest_plane"] == 1 and reflection["sharpest_plane"] == 3
    assert len(gfp["sharpness"]) == 5

    one = client.get(url, params={"z": 3, "channels": "Reflection"}, headers=AUTH)
    assert one.status_code == 200, one.text
    assert one.json()["summary"]["preview_of"] == {"z": 3, "channels": ["Reflection"]}
    assert one.json()["preview"]["image_b64_jpeg"] != whole["preview"]["image_b64_jpeg"]

    for params, says in (
        ({"z": 5}, "plane 5 is outside"),
        ({"channels": "DAPI"}, "no channel DAPI"),
    ):
        refused = client.get(url, params=params, headers=AUTH)
        assert refused.status_code == 422 and says in refused.text
    for other in ("notes.md",):
        refused = client.get(
            f"/app/experiment/files/{other}", params={"z": 0}, headers=AUTH
        )
        assert refused.status_code == 422

    from fibsem.client.tools import route

    _, _, query = route(
        "experiment_read_file", {"path": "stack.ome.tiff", "z": 3, "channels": "GFP"}
    )
    assert query == {"z": 3, "channels": "GFP"}
