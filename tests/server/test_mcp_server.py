"""End-to-end MCP server tests: MCP tool calls through the real server app.

The TestClient is an httpx.Client, so the MCP server's HTTP layer runs unchanged
against the in-process ASGI app — full stack minus the socket."""

import asyncio
import json
import math
import os

import pytest

pytest.importorskip("mcp")

from fastapi.testclient import TestClient  # noqa: E402

from fibsem import utils  # noqa: E402
from fibsem.ai.agent.mcp.server import build_mcp_server  # noqa: E402
from fibsem.api.catalog import CATALOG  # noqa: E402
from fibsem.server import AuthConfig, build_server  # noqa: E402
from fibsem.server.access.levels import AgentLevel  # noqa: E402

TOKEN = "test-token"


def _make_client(level):
    os.environ.setdefault("FIBSEM_SIM_NO_DELAY", "1")
    microscope, _ = utils.setup_session(manufacturer="Demo", ip_address="localhost")
    app = build_server(microscope, auth=AuthConfig.generate(level=level, token=TOKEN))
    client = TestClient(app, raise_server_exceptions=False)
    client.headers["Authorization"] = f"Bearer {TOKEN}"
    return client


def _capabilities(client):
    return client.get("/capabilities").json()


@pytest.fixture(scope="module")
def armed_mcp_server():
    client = _make_client("drive")
    return build_mcp_server(client, _capabilities(client))


def _tool_names(mcp_server):
    listed = asyncio.run(mcp_server.list_tools())
    return {t.name for t in getattr(listed, "tools", listed)}


def test_armed_mcp_server_registers_the_full_microscope_catalog(armed_mcp_server):
    # No app_context on this server, so app tools must not register even armed.
    expected = {
        t.name for t in CATALOG if t.router in ("microscope", "base", "services")
    }
    assert _tool_names(armed_mcp_server) == expected


def test_each_tool_takes_the_arguments_its_catalog_entry_names():
    """The catalog's params and optional are each tool's arguments: a request
    is checked against them at filing, so they must be the
    MCP server's own, required and optional alike."""
    client = _make_client("drive")
    listed = asyncio.run(build_mcp_server(client, None).list_tools())
    schemas = {
        t.name: getattr(t, "input_schema", None) or t.inputSchema
        for t in getattr(listed, "tools", listed)
    }
    for spec in CATALOG:
        schema = schemas[spec.name]
        # An acting tool also takes the evidence it cites.
        evidence = {"evidence"} if spec.takes_evidence else set()
        assert set(schema.get("properties", {})) == set(spec.params) | evidence, (
            spec.name
        )
        assert set(schema.get("required", [])) == (
            set(spec.params) - set(spec.optional)
        ), spec.name


def test_each_argument_carries_its_catalog_description():
    """The catalog's words for an argument reach the client in the input
    schema, where an agent reads them, not only in the catalog."""
    client = _make_client("drive")
    listed = asyncio.run(build_mcp_server(client, None).list_tools())
    schemas = {
        t.name: getattr(t, "input_schema", None) or t.inputSchema
        for t in getattr(listed, "tools", listed)
    }
    for spec in CATALOG:
        properties = schemas[spec.name].get("properties", {})
        for name, argument in spec.arguments.items():
            assert properties[name].get("description") == argument.doc, (
                spec.name,
                name,
            )


def test_each_tool_takes_the_types_and_defaults_its_catalog_entry_declares():
    """The catalog declares each argument's type and default once
    (`ToolSpec.signature`): a tool the MCP server writes by hand takes exactly
    those, as one made from its entry does."""
    from mcp.server.mcpserver.utilities.func_metadata import func_metadata

    client = _make_client("drive")
    listed = asyncio.run(build_mcp_server(client, None).list_tools())
    schemas = {
        t.name: getattr(t, "input_schema", None) or t.inputSchema
        for t in getattr(listed, "tools", listed)
    }
    for spec in CATALOG:
        properties = dict(schemas[spec.name]["properties"])
        properties.pop("evidence", None)

        def declared():
            pass

        declared.__name__ = spec.name
        declared.__signature__ = spec.signature
        expected = func_metadata(declared).arg_model.model_json_schema()
        for name, schema in properties.items():
            # Titles are left out: mcp 2.4 drops the ones pydantic derives
            # from field names, so whether they appear depends on its version.
            schema = {
                k: v for k, v in schema.items() if k not in ("description", "title")
            }
            wanted = {
                k: v for k, v in expected["properties"][name].items() if k != "title"
            }
            assert schema == wanted, (spec.name, name)


def test_hardware_tools_are_offered_at_watch():
    """Tools don't follow the level: the server's 403 is the gate,
    so hardware tools are offered at Watch too, and refused there."""
    os.environ.setdefault("FIBSEM_SIM_NO_DELAY", "1")
    microscope, _ = utils.setup_session(manufacturer="Demo", ip_address="localhost")
    auth = AuthConfig(token=TOKEN)
    auth.set_level(AgentLevel.WATCH)
    client = TestClient(
        build_server(microscope, auth=auth), raise_server_exceptions=False
    )
    client.headers["Authorization"] = f"Bearer {TOKEN}"
    mcp_server = build_mcp_server(client, _capabilities(client))
    assert "stage_move_relative" in _tool_names(mcp_server)
    assert "level" in _refused(mcp_server, "stage_move_relative", {"dx": 1e-6})


def test_each_description_names_the_level_it_needs(armed_mcp_server):
    listed = asyncio.run(armed_mcp_server.list_tools())
    described = {t.name: t.description for t in getattr(listed, "tools", listed)}
    # A Watch tool works at every level, so its description names none.
    position = next(t for t in CATALOG if t.name == "stage_get_position")
    assert described["stage_get_position"] == position.description
    assert "started itself it can stop at Assist or Drive" in described["milling_stop"]
    assert "Needs the agent at Drive" in described["stage_move_relative"]
    assert "request_create" in described["stage_move_relative"]
    assert "(409)" in described["stage_move_relative"]


def test_each_tool_has_a_title_and_says_whether_it_changes_anything(armed_mcp_server):
    listed = asyncio.run(armed_mcp_server.list_tools())
    tools = {t.name: t for t in getattr(listed, "tools", listed)}
    move = tools["stage_move_absolute"]
    assert move.title == "Stage: Move absolute"
    assert move.annotations.read_only_hint is False
    assert move.annotations.destructive_hint is True
    position = tools["stage_get_position"]
    assert position.title == "Stage: Get position"
    assert position.annotations.read_only_hint is True
    assert tools["fm_acquire_image"].title == "FM: Acquire image"
    assert tools["device_set_parameter"].annotations.idempotent_hint is True
    assert move.annotations.idempotent_hint is False
    assert all(t.annotations.open_world_hint is False for t in tools.values())


def test_read_tool_round_trip(armed_mcp_server):
    result = asyncio.run(armed_mcp_server.call_tool("stage_get_position", {}))
    text = "".join(getattr(c, "text", "") for c in _contents(result))
    assert '"position"' in text


def test_the_listings_answer_names_and_the_describe_tools_the_rest(armed_mcp_server):
    """device_list and service_list answer each one's names, with what the
    agent may never use; device_describe and service_describe one in full,
    an argument schema only for the command asked about."""
    devices = _call_json(armed_mcp_server, "device_list", {})
    stage = devices["stage"]
    assert "position" in stage["parameters"] and "move_relative" in stage["commands"]
    assert "move_absolute" in stage["agent_false"]["commands"]
    assert "move_relative" not in stage["agent_false"]["commands"]
    services = _call_json(armed_mcp_server, "service_list", {})
    assert "run_stage" in services["milling"]["commands"]
    assert "check_stages" in services["milling"]["queries"]
    assert "start" in services["milling"]["agent_false"]["commands"]

    described = _call_json(armed_mcp_server, "device_describe", {"device": "stage"})
    assert described["parameters"]["position"]["limits"]["x"]["max"] > 0
    assert described["commands"]["move_absolute"]["agent"] is False
    assert all("arguments" not in c for c in described["commands"].values())
    one = _call_json(
        armed_mcp_server,
        "device_describe",
        {"device": "stage", "command": "move_relative"},
    )
    assert "properties" in one["commands"]["move_relative"]["arguments"]
    assert "arguments" not in one["commands"]["move_absolute"]
    service = _call_json(armed_mcp_server, "service_describe", {"service": "milling"})
    assert service["commands"]["run_stage"]["long"] is True
    assert "arguments" not in service["commands"]["run_stage"]
    assert "has no command or query 'nope'" in _refused(
        armed_mcp_server, "service_describe", {"service": "milling", "command": "nope"}
    )


def test_saved_positions_answer_their_names_until_asked_for_one(armed_mcp_server):
    for name in ("north", "south"):
        _call_json(armed_mcp_server, "stage_save_position", {"name": name})
    try:
        named = _call_json(armed_mcp_server, "stage_get_saved_positions", {})
        assert set(named) == {"count", "names"}
        assert named["names"][-2:] == ["north", "south"]
        assert named["count"] == len(named["names"])
        full = _call_json(
            armed_mcp_server, "stage_get_saved_positions", {"names": ["south"]}
        )
        assert [p["name"] for p in full["saved_positions"]] == ["south"]
        assert "x" in full["saved_positions"][0]
        assert "No saved position named 'east'" in _refused(
            armed_mcp_server, "stage_get_saved_positions", {"names": ["east"]}
        )
    finally:
        for name in ("north", "south"):
            _call_json(armed_mcp_server, "stage_remove_saved_position", {"name": name})


def test_grid_get_counts_a_run_s_tiles_unless_asked_for_its_files():
    spec = next(t for t in CATALOG if t.name == "grid_get")
    tiles = [f"tile_{r}_{c}_ib.tif" for r in range(4) for c in range(4)]
    answer = {
        "name": "grid-01",
        "quality": "GOOD",
        "overview_paths": {"FIB": "grid-01/overview.tif"},
        "tasks": [
            {
                "name": "FIB Overview",
                "status": "Completed",
                "files": {"overview": ["overview.tif"], "overview_tiles": tiles},
            }
        ],
    }
    shaped = spec.shape(answer, {})
    files = shaped["tasks"][0]["files"]
    assert files["overview"] == ["overview.tif"]
    assert files["overview_tiles"] == {
        "count": 16,
        "first": "tile_0_0_ib.tif",
        "last": "tile_3_3_ib.tif",
    }
    assert shaped["overview_paths"] == answer["overview_paths"]
    assert spec.shape(answer, {"files": True}) == answer


def test_move_tool_round_trip(armed_mcp_server):
    result = asyncio.run(
        armed_mcp_server.call_tool("stage_move_relative", {"dx": 1e-6})
    )
    text = "".join(getattr(c, "text", "") for c in _contents(result))
    assert '"position"' in text


def test_set_parameter_takes_a_number_sent_as_text(armed_mcp_server):
    """The value's schema names no type, so a client may send 120e-6 as text."""
    result = asyncio.run(
        armed_mcp_server.call_tool(
            "device_set_parameter",
            {"device": "electron", "parameter": "hfw", "value": "120e-6"},
        )
    )
    text = "".join(getattr(c, "text", "") for c in _contents(result))
    assert json.loads(text)["value"] == pytest.approx(120e-6)


def test_set_service_parameter_sets_the_milling_angle(armed_mcp_server):
    def milling_angle():
        result = asyncio.run(
            armed_mcp_server.call_tool(
                "service_get_parameter",
                {"service": "stage_movement", "parameter": "milling_angle"},
            )
        )
        return json.loads("".join(getattr(c, "text", "") for c in _contents(result)))

    before = milling_angle()["value"]
    try:
        result = asyncio.run(
            armed_mcp_server.call_tool(
                "service_set_parameter",
                {
                    "service": "stage_movement",
                    "parameter": "milling_angle",
                    "value": 21,
                },
            )
        )
        text = "".join(getattr(c, "text", "") for c in _contents(result))
        assert json.loads(text)["value"] == pytest.approx(21.0)
        assert milling_angle()["value"] == pytest.approx(21.0)
    finally:
        asyncio.run(
            armed_mcp_server.call_tool(
                "service_set_parameter",
                {
                    "service": "stage_movement",
                    "parameter": "milling_angle",
                    "value": before,
                },
            )
        )


def test_vertical_move_works_from_either_view(armed_mcp_server):
    """Coincidence from either beam: with the feature centred in the FIB, the
    offset is measured in the SEM view (beam_type ELECTRON)."""
    for arguments in (
        {"dy": 2e-6},
        {"dy": 2e-6, "beam_type": "ELECTRON", "relaxation": 0.8},
    ):
        before = _call_json(armed_mcp_server, "stage_get_position", {})["position"]
        after = _call_json(armed_mcp_server, "stage_vertical_move", arguments)[
            "position"
        ]
        assert after["z"] != pytest.approx(before["z"]), arguments


def test_stable_move_tool_round_trip(armed_mcp_server):
    before = asyncio.run(armed_mcp_server.call_tool("stage_get_position", {}))
    before = json.loads("".join(getattr(c, "text", "") for c in _contents(before)))
    result = asyncio.run(
        armed_mcp_server.call_tool(
            "stage_stable_move", {"dx": 5e-6, "dy": 0.0, "beam_type": "ELECTRON"}
        )
    )
    after = json.loads("".join(getattr(c, "text", "") for c in _contents(result)))
    assert after["position"]["x"] != pytest.approx(before["position"]["x"])


def test_fm_stable_move_tool_reaches_the_service(armed_mcp_server):
    # The demo has no FM: the service's own refusal comes back, so the tool reached it.
    text = _refused(armed_mcp_server, "stage_fm_stable_move", {"dx": 5e-6, "dy": 0.0})
    assert "Fluorescence microscope is not available" in text


def test_spot_burn_estimate_tool_round_trip(armed_mcp_server):
    settings = {
        "coordinates": [{"x": 0.2, "y": 0.2}, {"x": 0.8, "y": 0.8}],
        "exposure_time": 5.0,
    }
    answer = _call_json(
        armed_mcp_server, "milling_estimate_spot_burn", {"settings": settings}
    )
    assert answer["seconds"] == pytest.approx(10.0)


def test_image_tool_returns_image_content(armed_mcp_server):
    result = asyncio.run(
        armed_mcp_server.call_tool("beam_acquire_image", {"beam_type": "ION"})
    )
    contents = _contents(result)
    types = {getattr(c, "type", None) for c in contents}
    assert "image" in types
    image = next(c for c in contents if getattr(c, "type", None) == "image")
    assert getattr(image, "mime_type", None) == "image/jpeg"


def _refused(mcp_server, tool, arguments):
    """The text of a tool's refusal, which the MCP server flags an error: the MCP
    client gets is_error with this text, not a result to read as an answer."""
    from mcp.server.mcpserver.exceptions import ToolError

    with pytest.raises(ToolError) as refused:
        asyncio.run(mcp_server.call_tool(tool, arguments))
    return str(refused.value)


def test_a_hardware_refusal_is_an_error_with_the_server_s_text():
    # Registered tools + a server at Watch = the server refuses (403). The agent
    # gets it flagged an error, with the server's structured refusal as its text.
    read_client = _make_client("watch")
    armed_shape = {"routers": {"microscope": True, "app": False}, "level": "drive"}
    mcp_server = build_mcp_server(read_client, armed_shape)
    text = _refused(mcp_server, "stage_move_relative", {"dx": 1e-6})
    assert "refused (403): " in text
    assert "level" in text


class _Refused:
    status_code = 401
    text = ""

    def json(self):
        return {"detail": {"error_type": "unauthorized", "message": "No token."}}


def test_a_401_to_an_agent_a_hub_runs_says_to_wait_for_the_hub(monkeypatch):
    from fibsem.ai.agent.mcp.server import LAPSED_VIA_HUB, _refusal
    from fibsem.client.transport import VIA_HUB_ENV

    monkeypatch.delenv(VIA_HUB_ENV, raising=False)
    assert LAPSED_VIA_HUB not in _refusal(_Refused())
    monkeypatch.setenv(VIA_HUB_ENV, "1")
    text = _refusal(_Refused())
    assert text.startswith("refused (401): ") and text.endswith(LAPSED_VIA_HUB)


def test_service_query_tool_round_trip(armed_mcp_server):
    """A service query was reachable over raw HTTP only."""
    here = asyncio.run(armed_mcp_server.call_tool("stage_get_position", {}))
    position = json.loads("".join(getattr(c, "text", "") for c in _contents(here)))
    result = asyncio.run(
        armed_mcp_server.call_tool(
            "service_call_query",
            {
                "service": "stage_movement",
                "query": "project_stable_move",
                "kwargs": {
                    "dx": 0.0,
                    "dy": 0.0,
                    "beam_type": 1,
                    "base_position": position["position"],
                },
            },
        )
    )
    answer = json.loads("".join(getattr(c, "text", "") for c in _contents(result)))
    assert answer["result"]["x"] == pytest.approx(position["position"]["x"])


def _call_json(mcp_server, tool, arguments):
    result = asyncio.run(mcp_server.call_tool(tool, arguments))
    return json.loads("".join(getattr(c, "text", "") for c in _contents(result)))


def test_the_milling_angle_tools_speak_degrees(armed_mcp_server):
    """The tools and the stage movement command all speak degrees.
    Moving to 15 deg must read back as ~15 deg, not ~859."""
    moved = _call_json(
        armed_mcp_server, "stage_move_to_milling_angle", {"milling_angle_deg": 15.0}
    )
    assert moved == {"success": True}
    angle = _call_json(armed_mcp_server, "stage_get_current_milling_angle", {})
    assert angle["milling_angle_deg"] == pytest.approx(15.0, abs=0.5)
    orientation = _call_json(armed_mcp_server, "stage_get_orientation", {})
    assert orientation == {"orientation": "MILLING"}


def test_the_geometry_is_one_read(armed_mcp_server):
    geometry = _call_json(armed_mcp_server, "stage_get_geometry", {})["geometry"]
    assert set(geometry["views"]) == {"ELECTRON", "ION"}
    assert geometry["milling_angle"]["stored_deg"] is not None
    assert "FIB" in geometry["orientations"]


def test_the_milling_angle_move_takes_a_rotation_in_degrees(armed_mcp_server):
    moved = _call_json(
        armed_mcp_server,
        "stage_move_to_milling_angle",
        {"milling_angle_deg": 15.0, "rotation_deg": 10.0},
    )
    assert moved == {"success": True}
    position = _call_json(armed_mcp_server, "stage_get_position", {})["position"]
    assert math.degrees(position["r"]) == pytest.approx(10.0, abs=0.1)


def _contents(result):
    # FastMCP.call_tool returns a content sequence; newer versions may return
    # (contents, structured). Normalize.
    if isinstance(result, tuple):
        result = result[0]
    return list(getattr(result, "content", result))


@pytest.mark.parametrize("device", ["electron", "chamber_camera"])
def test_a_command_that_images_answers_the_agent_an_image(armed_mcp_server, device):
    """A beam's image or a camera frame from call_command comes back as a
    summary and an image the agent can look at, not bytes it can't read."""
    result = asyncio.run(
        armed_mcp_server.call_tool(
            "device_call_command", {"device": device, "command": "acquire"}
        )
    )
    contents = _contents(result)
    assert any(getattr(c, "type", None) == "image" for c in contents)
    text = "".join(getattr(c, "text", "") for c in contents)
    answer = json.loads(text)
    assert answer["result"]["summary"]["shape"]
    assert answer["result"]["preview"]["image_index"] == 0


def test_the_milling_state_is_answered_by_name(armed_mcp_server):
    """The tool says IDLE, RUNNING, ...; the wire carries the enum's number."""
    from fibsem.ai.agent.mcp.server import _MILLING_STATES
    from fibsem.structures.settings import MillingState

    assert _MILLING_STATES == tuple(state.name for state in MillingState)
    assert [MillingState[name].value for name in _MILLING_STATES] == list(
        range(len(_MILLING_STATES))
    )
    result = asyncio.run(armed_mcp_server.call_tool("milling_get_state", {}))
    text = "".join(getattr(c, "text", "") for c in _contents(result))
    assert json.loads(text) == {"state": "IDLE"}


def test_the_milling_angle_move_keeps_the_current_rotation(armed_mcp_server):
    """With no rotation_deg the stage tilts and stays turned where it is; it
    used to swing back to the rotation reference."""
    _call_json(
        armed_mcp_server,
        "stage_move_to_milling_angle",
        {"milling_angle_deg": 15.0, "rotation_deg": 10.0},
    )
    moved = _call_json(
        armed_mcp_server, "stage_move_to_milling_angle", {"milling_angle_deg": 18.0}
    )
    assert moved == {"success": True}
    position = _call_json(armed_mcp_server, "stage_get_position", {})["position"]
    assert math.degrees(position["r"]) == pytest.approx(10.0, abs=0.1)


def test_a_tool_taking_a_name_passes_it_on(armed_mcp_server):
    """An overview's file name is `name`; it reached the route's arguments
    rather than clashing with the tool's own name (a TypeError every call)."""
    text = _refused(
        armed_mcp_server,
        "beam_acquire_overview",
        {"settings": {}, "path": "/tmp/elsewhere", "name": "ov"},
    )
    assert "not_allowed" in text  # the server's answer: it got as far as the route


def test_a_server_error_is_flagged_and_says_failed():
    """A 5xx may have done part of its work (a move that failed partway has
    moved), so it is an error that says "failed", not a "refused" answer."""
    import httpx
    from mcp.server.mcpserver.exceptions import ToolError

    def answer(request):
        return httpx.Response(500, json={"detail": "the stage stopped"})

    client = httpx.Client(transport=httpx.MockTransport(answer), base_url="http://x")
    shape = {"routers": {"microscope": True, "app": False}, "level": "drive"}
    mcp_server = build_mcp_server(client, shape)
    with pytest.raises(ToolError, match=r"failed \(500\).*the stage stopped"):
        asyncio.run(mcp_server.call_tool("stage_move_relative", {"dx": 1e-6}))


def test_an_unexpected_error_reaches_the_agent_with_its_message():
    """A tool that raises (here, the connection dropping) tells the agent what
    went wrong, not only "Error executing tool"."""
    import httpx
    from mcp.server.mcpserver.exceptions import ToolError

    def answer(request):
        raise httpx.ConnectError("the server went away")

    client = httpx.Client(transport=httpx.MockTransport(answer), base_url="http://x")
    shape = {"routers": {"microscope": True, "app": False}, "level": "drive"}
    mcp_server = build_mcp_server(client, shape)
    with pytest.raises(ToolError, match="ConnectError: the server went away"):
        asyncio.run(mcp_server.call_tool("stage_get_position", {}))


def test_an_acting_tool_names_itself_to_the_server():
    """The server describes the agent's call as a request's card does,
    from the tool and arguments the MCP server names; a read names nothing."""
    client = _make_client("drive")
    mcp_server = build_mcp_server(client, _capabilities(client))
    microscope = client.app.state.served.current
    recorded = []

    def record(kind, payload):
        recorded.append((kind, payload))

    microscope.session.record_signal.connect(record)
    try:
        asyncio.run(mcp_server.call_tool("stage_get_position", {}))
        asyncio.run(mcp_server.call_tool("stage_move_relative", {"dx": 2e-6}))
    finally:
        microscope.session.record_signal.disconnect(record)
    calls = [p for kind, p in recorded if kind == "action"]
    assert len(calls) == 1
    assert calls[0]["tool"] == "stage_move_relative"
    assert calls[0]["what"] == "Stage · Move 2 µm in x"
    assert calls[0]["level"] == "drive" and calls[0]["ok"]


def test_a_name_with_a_slash_reaches_its_route_whole():
    """An item named `Lamella 01/2` is one path parameter: the MCP server
    percent-encodes it once, in `_route`, so the server sees the whole name
    and not a longer path. Every app tool with a path parameter goes that way."""
    import httpx

    seen = []

    def answer(request):
        seen.append(request.url.raw_path.decode())  # as sent, before decoding
        return httpx.Response(200, json={"name": "Lamella 01/2"})

    client = httpx.Client(transport=httpx.MockTransport(answer), base_url="http://x")
    shape = {"routers": {"microscope": True, "app": True}, "level": "drive"}
    mcp_server = build_mcp_server(client, shape)
    asyncio.run(mcp_server.call_tool("item_get", {"item_name": "Lamella 01/2"}))
    asyncio.run(
        mcp_server.call_tool(
            "item_update",
            {"item_name": "Lamella 01/2", "patch": {}, "version": "v"},
        )
    )
    assert seen == [
        "/app/experiment/items/Lamella%2001%2F2",
        "/app/experiment/items/Lamella%2001%2F2",
    ]


def test_a_list_argument_takes_one_string_or_the_list_as_json():
    """The model sometimes gives a list as one string, or writes the list out
    as JSON text: either reads as the list, and the schema stays an array."""
    from mcp.server.mcpserver.utilities.func_metadata import func_metadata

    spec = next(s for s in CATALOG if s.name == "knowledge_write")

    def declared():
        pass

    declared.__name__ = spec.name
    declared.__signature__ = spec.signature
    model = func_metadata(declared).arg_model
    assert model.model_json_schema()["properties"]["images"]["anyOf"][0]["type"] == (
        "array"
    )
    for given, read in (
        ("a.png", ["a.png"]),
        ('["a.png", "b.png"]', ["a.png", "b.png"]),
        (["a.png"], ["a.png"]),
        (None, None),
    ):
        found = model.model_validate(
            {"section": "instrument", "title": "t", "text": "x", "images": given}
        )
        assert found.images == read, given
