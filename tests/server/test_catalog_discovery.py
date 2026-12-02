"""Contract tests: the tool catalog maps onto real routes, and the discovery
file round-trips."""

import json
import os
import re

import pytest

from fibsem import utils
from fibsem.api.catalog import (
    CATALOG,
    GROUP_TITLES,
    NOT_TOOLS,
    route_call,
)
from fibsem.api.discovery import (
    read_discovery_file,
    remove_discovery_file,
    write_discovery_file,
)
from fibsem.server import AuthConfig, build_server
from fibsem.server.agent.part import agent_part
from fibsem.server.pairing_routes import build_pairing_router


@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("FIBSEM_SIM_NO_DELAY", "1")
    microscope, _ = utils.setup_session(manufacturer="Demo", ip_address="localhost")
    # Mounted with a real (empty-host) AutoLamellaAppContext so the contract test can
    # prove the app-router catalog entries dispatch too.
    from fibsem.applications.autolamella.server import AutoLamellaAppContext
    from fibsem.applications.session import AppSession
    from fibsem.gateway.server import routes_beside_the_app

    auth = AuthConfig(token="t")
    app = build_server(
        microscope,
        app_context=AutoLamellaAppContext(AppSession()),
        auth=auth,
        agent=agent_part(),
    )
    # The catalog lists pairing's routes too, which the gateway serves.
    app.include_router(build_pairing_router(auth))
    # What the gateway and the Agent Server serve on the same port.
    for router in routes_beside_the_app():
        app.include_router(router)
    return app


def test_every_catalog_entry_is_a_real_route(app):
    # Dispatch a real request per entry instead of introspecting app.routes:
    # route-object metadata shapes vary across FastAPI/Starlette versions (the
    # introspection form of this test passed locally and failed on CI's newer
    # FastAPI), but dispatch is version-proof. Any status except 404/405 proves
    # the (method, path) pair exists — 401 is the expected answer, since no
    # token is sent.
    from fastapi.testclient import TestClient

    client = TestClient(app, raise_server_exceptions=False)
    missing = [
        (t.name, t.method, t.path, resp.status_code)
        for t in CATALOG
        for resp in [client.request(t.method, t.path)]
        if resp.status_code in (404, 405)
    ]
    assert missing == []


def _route_key(method: str, path: str) -> str:
    return f"{method.upper()} {re.sub(r'{[^}]+}', '{}', path)}"


def test_every_route_is_a_tool_or_says_why_not(app):
    """The reverse of the test above: a route added without a tool fails here
    until someone decides, and NOT_TOOLS says why each one isn't a tool. The
    OpenAPI schema is FastAPI's own listing, the same across versions."""
    tools = {_route_key(t.method, t.path) for t in CATALOG}
    not_tools = {_route_key(*key.split(" ", 1)) for key in NOT_TOOLS}
    routes = {
        _route_key(method, path)
        for path, operations in app.openapi()["paths"].items()
        for method in operations
    }
    assert sorted(routes - tools - not_tools) == []
    # An entry that is a tool now, or names no route, is stale.
    assert sorted(not_tools & tools) == []
    assert sorted(not_tools - routes) == []
    assert all(reason.strip() for reason in NOT_TOOLS.values())


def test_each_app_tool_names_the_part_its_route_is_served_by(app):
    tags = {
        _route_key(method, path): operation.get("tags", [])
        for path, operations in app.openapi()["paths"].items()
        for method, operation in operations.items()
    }
    wrong = {
        t.name: (t.part, tags[_route_key(t.method, t.path)])
        for t in CATALOG
        if t.router == "app"
        and [t.part] * bool(t.part) != tags[_route_key(t.method, t.path)]
    }
    assert wrong == {}


def test_tools_of_a_part_the_app_lacks_are_not_offered():
    from fibsem.api.catalog import tools_for_capabilities

    routers = {"microscope": True, "services": True, "app": True}
    every = {t.name for t in tools_for_capabilities({"routers": routers})}
    core = {t.name for t in tools_for_capabilities({"routers": routers, "parts": []})}
    grids = {
        t.name for t in tools_for_capabilities({"routers": routers, "parts": ["grids"]})
    }
    assert "grid_list" in every and "grid_list" in grids and "grid_list" not in core
    assert "item_get" in every and "item_get" not in grids
    assert "app_get_status" in core


def test_tools_are_offered_for_the_instrument_kinds_devices():
    from fibsem.ai.agent import instruments, sources
    from fibsem.api.catalog import Devices, tools_for_capabilities

    root = sources.find_root()
    capabilities = {"routers": {"services": True, "app": True}}

    def offered(devices):
        return {t.name for t in tools_for_capabilities(capabilities, devices)}

    every = offered(None)
    # A FIB/SEM session is offered what it always was.
    assert offered(instruments.devices("fibsem", root)) == every
    # A standalone cryo-FM: the tools for any instrument, and those on its devices.
    cryo = offered(instruments.devices("cryo-fm", root))
    assert {"stage_get_position", "fm_save_focus_position"} <= cryo
    assert not {"milling_run_stage", "beam_acquire_image", "grid_load"} & cryo
    assert not {"stage_move_relative", "beam_turn_on", "microscope_get_state"} & cryo
    for generic in (
        "device_list",
        "device_describe",
        "device_call_command",
        "service_call_command",
    ):
        assert generic in cryo
    assert {"app_get_status", "knowledge_get", "plan_get"} <= cryo
    # Any kind with a stage gets the stage's tool; with nothing, the generic ones.
    assert "stage_get_position" in offered(Devices(devices=frozenset({"stage"})))
    assert "stage_get_position" not in offered(Devices())
    # A service's tools come with the service.
    milling = offered(Devices(services=frozenset({"milling"})))
    assert "milling_run_stage" in milling and "beam_acquire_image" not in milling


def test_what_each_tool_needs_is_its_route_or_its_own():
    from fibsem.api.catalog import CATALOG, needs

    by_name = {t.name: needs(t) for t in CATALOG}
    assert by_name["stage_get_position"] == {"device:stage"}
    assert by_name["milling_run_stage"] == {"service:milling"}
    assert by_name["microscope_get_state"] == {"microscope"}
    assert by_name["beam_turn_on"] == {"microscope"}
    assert by_name["device_call_command"] == set()
    assert by_name["knowledge_get"] == set()


# A named service tool is its group and its route's command or query
# (``fm_acquire_overview`` -> ``imaging.fm_acquire_overview``,
# ``beam_acquire_overview`` -> ``imaging.acquire_overview``), a read with ``get_``
# before the query's name. These keep an older name, each for a reason.
NAMED_OTHERWISE = {
    # The beams' own command names, which the imaging service passes through.
    "beam_acquire_image": "acquire",
    "beam_auto_contrast": "autocontrast",
    # The service's raw move holds move_absolute (blocked for the agent);
    # renaming it would change every caller's move without a word.
    "stage_move_absolute": "safe_absolute_stage_movement",
    "stage_get_orientation": "stage_orientation",
    # The sample handling service's names are what the grid workflows and
    # scripts call; the tools say what they do in the grid group's words.
    "grid_load": "ensure_loaded",
    "grid_move_to": "move_to_grid",
    # The spot burn service's bare run and estimate, said in the milling group.
    "milling_run_spot_burn": "run",
    "milling_estimate_spot_burn": "estimate",
}


def test_each_service_tool_is_named_for_its_route():
    mismatched = {}
    for tool in CATALOG:
        match = re.match(
            r"/microscope/services/\w+/(commands|queries)/(\w+)$", tool.path
        )
        if match is None:
            continue
        kind, route = match.groups()
        rest = tool.name.split("_", 1)[1]
        if route in (tool.name, rest) or (kind == "queries" and rest == f"get_{route}"):
            continue
        mismatched[tool.name] = route
    assert mismatched == NAMED_OTHERWISE


def test_catalog_names_unique_and_levels_valid():
    names = [t.name for t in CATALOG]
    assert len(names) == len(set(names))
    assert set(t.level for t in CATALOG) <= {"watch", "assist", "drive"}
    # A stop needs Drive, so at Assist it goes in a
    # request; the agent's own mill it stops at any level, which the note says.
    by_name = {t.name: t for t in CATALOG}
    assert by_name["milling_stop"].level == "drive"
    assert "Assist or Drive, never at Watch" in by_name["milling_stop"].level_note
    assert by_name["workflow_stop"].level == "drive"
    # Only what drives the microscope takes control of it.
    assert all(t.level == "drive" for t in CATALOG if t.hardware)


# Two values per kind of argument, as a tool's call would take them.
_PAIRS = (
    ("ION", "ELECTRON"),
    ("sweep", "instrument"),
    (1, 2),
    (True, False),
    ("a", "b"),
    ({"x": 1}, {"x": 2}),
    ([{"x": 1}], [{"x": 2}]),
)
# The required arguments' shapes, where a number won't do.
_SHAPES = {
    "kwargs": {},
    "channels": [{}],
    "parameters": {},
    "settings": {},
    "image_settings": {},
    "stage": {},
    "config": {},
    "stages": [],
    "actions": [],
    "patch": {},
}


def _routed(spec, arguments):
    try:
        return route_call(spec, arguments)
    except ValueError:
        return None


@pytest.mark.parametrize("spec", [t for t in CATALOG if t.call], ids=lambda t: t.name)
def test_every_argument_a_tool_names_reaches_its_route(spec):
    """A tool that documents an argument and drops it in its call does something
    other than the agent asked, silently (the overviews' centre_position)."""
    path_params = set(re.findall(r"{(\w+)}", spec.path))
    base = {
        p: "x" if p in path_params else _SHAPES.get(p, 1)
        for p in spec.params
        if p not in spec.optional
    }
    assert _routed(spec, base) is not None, spec.name
    dropped = [
        p
        for p in spec.params
        if not any(
            (one := _routed(spec, dict(base, **{p: a})))
            and (other := _routed(spec, dict(base, **{p: b})))
            and one != other
            for a, b in _PAIRS
        )
    ]
    assert dropped == []


# Group first, then verb (plans: mcp-tool-naming): sorted, a group reads as one
# block. A new tool joins a group in the catalog, or the group is added on purpose.
GROUPS = tuple(GROUP_TITLES)


def test_a_write_that_only_adds_is_not_destructive():
    by_name = {t.name: t for t in CATALOG}
    assert by_name["item_update"].destructive
    assert by_name["workflow_stop"].destructive
    assert not by_name["item_add"].destructive
    assert not by_name["request_create"].destructive
    assert not by_name["stage_get_position"].destructive


def test_every_tool_name_starts_with_its_group():
    stray = [t.name for t in CATALOG if t.name.split("_", 1)[0] not in GROUPS]
    assert stray == []
    # Every <group>_get(name) has a <group>_list giving the names it takes.
    names = {t.name for t in CATALOG}
    for group in ("protocol", "grid", "item", "request"):
        assert f"{group}_list" in names


def test_discovery_round_trip(tmp_path):
    auth = AuthConfig.generate(level="drive", token="secret")
    path = tmp_path / "agent-server.json"
    write_discovery_file("0.0.0.0", 8001, auth, path=path)
    data = read_discovery_file(path)
    assert data is not None
    assert data["url"] == "http://127.0.0.1:8001"  # 0.0.0.0 is not connectable
    # Only the connect token: an agent on this PC asks to be allowed.
    assert data["connect_token"] == auth.connect_token
    assert "secret" not in path.read_text()
    assert "level" not in data  # live in /capabilities, never stale here
    if os.name != "nt":
        assert (path.stat().st_mode & 0o777) == 0o600
    remove_discovery_file(path)
    assert read_discovery_file(path) is None


def test_discovery_rejects_stale_or_malformed(tmp_path):
    path = tmp_path / "agent-server.json"
    path.write_text("not json")
    assert read_discovery_file(path) is None
    path.write_text(json.dumps({"url": "http://x", "token": "t"}))  # no pid
    assert read_discovery_file(path) is None
    assert read_discovery_file(tmp_path / "absent.json") is None


def test_discovery_finds_the_current_name_then_the_legacy_one(tmp_path, monkeypatch):
    # The App Server rename: the server writes app-server.json, and a
    # client still finds a server that wrote agent-server.json, for one release.
    from fibsem.api import discovery

    current = tmp_path / "app-server.json"
    legacy = tmp_path / "agent-server.json"
    monkeypatch.setattr(discovery, "DISCOVERY_FILE", current)
    monkeypatch.setattr(discovery, "LEGACY_DISCOVERY_FILE", legacy)
    assert discovery.read_discovery_file() is None

    old = AuthConfig(token="t", connect_token="old")
    write_discovery_file("127.0.0.1", 8001, old, path=legacy)
    assert discovery.read_discovery_file()["connect_token"] == "old"

    new = AuthConfig(token="t", connect_token="new")
    write_discovery_file("127.0.0.1", 8002, new, path=current)
    assert discovery.read_discovery_file()["connect_token"] == "new"

    # Writing and removing with no path touch only the current name.
    remove_discovery_file()
    assert not current.exists() and legacy.exists()
    write_discovery_file(
        "127.0.0.1", 8003, AuthConfig(token="t", connect_token="again")
    )
    assert current.exists()
    assert discovery.read_discovery_file()["connect_token"] == "again"


def test_every_tool_an_agent_asks_for_says_its_action():
    """An approval shows what each action does, written by the server:
    a tool above Watch says its own line, or calls a service command that says
    one. device_call_command and service_call_command say the command's."""
    from fibsem.services.core import command_line

    commands = re.compile(r"/microscope/services/(\w+)/commands/(\w+)")
    by_name = ("device_call_command", "service_call_command")
    silent = []
    for spec in CATALOG:
        if spec.level == "watch" or spec.line is not None or spec.name in by_name:
            continue
        found = commands.fullmatch(spec.path)
        if found is None or command_line(*found.groups()) is None:
            silent.append(spec.name)
    assert silent == []


def test_each_service_s_command_lines_are_found_by_its_name():
    from fibsem.microscope import FibsemMicroscope
    from fibsem.services import core

    assert set(core._CLASSES) == set(FibsemMicroscope._SERVICE_ATTRIBUTES)
    assert core.command_line("milling", "prepare") is not None
    assert core.command_line("milling", "draw") is None
    assert core.command_line("no_such_service", "run") is None


def test_fm_auto_focus_takes_the_channel_name_into_its_settings():
    spec = next(t for t in CATALOG if t.name == "fm_auto_focus")
    passes = [{"search_range": 20e-6, "step_size": 2e-6}]
    _, _, body = route_call(
        spec, {"channel_name": "GFP", "settings": {"passes": passes}}
    )
    assert body["kwargs"]["settings"] == {"passes": passes, "channel_name": "GFP"}
    _, _, body = route_call(spec, {})
    assert body["kwargs"]["settings"] is None


def test_the_instrument_autofocus_refuses_the_sweep_arguments():
    spec = next(t for t in CATALOG if t.name == "beam_auto_focus")
    with pytest.raises(ValueError, match="are for method sweep"):
        route_call(spec, {"method": "instrument", "path": "experiment"})


def _refused_for_level(response) -> bool:
    if response.status_code != 403:
        return False
    body = response.json()
    detail = body.get("detail", body)
    return detail.get("error_type") in ("level", "ask_first")


@pytest.mark.parametrize("level", ["watch", "assist"])
def test_each_tool_s_level_is_its_route_s_gate(app, level):
    # A tool's level is what its description tells the agent and what decides
    # whether it goes in a request. Below it the route refuses for the level;
    # at it the route answers something else (a 404 or 422 for these empty
    # calls). Drive tools are only ever called below Drive, so nothing runs.
    from fastapi.testclient import TestClient

    from fibsem.server.access.levels import AgentLevel

    rank = {"watch": 0, "assist": 1, "drive": 2}
    auth = app.state.auth
    before = auth.level
    auth.set_level(AgentLevel(level))
    try:
        client = TestClient(app, raise_server_exceptions=False)
        headers = {"Authorization": "Bearer t"}
        wrong = [
            (t.name, t.level, resp.status_code)
            for t in CATALOG
            for resp in [client.request(t.method, t.path, headers=headers)]
            if _refused_for_level(resp) != (rank[t.level] > rank[level])
        ]
    finally:
        auth.set_level(before)
    assert wrong == []
