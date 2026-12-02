"""The agent level: Off refuses the agent everything, Watch reads and
notes, Drive acts on the session and, with the devices service on, on the
microscope. The dashboard's token ignores the level."""

import json

import pytest
from fastapi.testclient import TestClient
from psygnal.containers import EventedDict

from fibsem.acting import AGENT as AGENT_ACTOR
from fibsem.acting import (
    WORKFLOW,
    current_actor,
)
from fibsem.applications.autolamella.server import AutoLamellaAppContext
from fibsem.applications.autolamella.structures import (
    AutoLamellaTaskProtocol,
    Experiment,
)
from fibsem.server import AuthConfig, build_server
from fibsem.server.access.levels import AgentLevel
from fibsem.server.agent.part import agent_part
from fibsem.structures.settings import MicroscopeState
from tests.run_state import stub_session

AGENT = {"Authorization": "Bearer agent"}
STOP_MILLING = "/microscope/services/milling/commands/stop"
# Every agent stop carries a reason.
WHY = {"reason": "the trench is through the lamella"}
MOVE_RELATIVE = "/microscope/services/stage_movement/commands/move_relative"
# A one-micron stage nudge, in the route's body shape.
_NUDGE = {
    "kwargs": {
        "delta": {
            "name": None,
            "x": 1e-6,
            "y": 0.0,
            "z": 0.0,
            "r": 0.0,
            "t": 0.0,
            "coordinate_system": "RAW",
        }
    }
}
OPERATOR = {"Authorization": "Bearer operator"}


@pytest.fixture
def auth():
    auth = AuthConfig(token="agent", operator_token="operator")
    auth.set_level(AgentLevel.WATCH)
    return auth


@pytest.fixture
def client(tmp_path, microscope, auth):
    host = stub_session()
    exp = Experiment(path=tmp_path / "exp", name="level-exp")
    exp.task_protocol = AutoLamellaTaskProtocol()
    (tmp_path / "exp").mkdir(parents=True, exist_ok=True)
    exp.add_new_lamella(MicroscopeState(), EventedDict())
    host.experiment = exp
    host.microscope = microscope
    app = build_server(
        microscope,
        app_context=AutoLamellaAppContext(host),
        auth=auth,
        agent=agent_part(),
    )
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client


@pytest.fixture
def milling_now(monkeypatch, microscope):
    """A mill in progress, so a stop has something to stop."""
    monkeypatch.setattr(microscope.milling, "_running", True)


def _error(response) -> str:
    return response.json()["detail"]["error_type"]


def test_watch_reads_and_notes_but_acts_on_nothing(client):
    capabilities = client.get("/capabilities", headers=AGENT).json()
    assert capabilities["level"] == "watch"
    assert client.get("/app/workflow/status", headers=AGENT).status_code == 200
    note = client.post("/app/experiment/notes", headers=AGENT, json={"text": "seen"})
    assert note.status_code == 200

    for path in ("/app/workflow/stop", STOP_MILLING, "/app/workflow/decide"):
        response = client.post(path, headers=AGENT, json={})
        assert response.status_code == 403, path
        assert _error(response) == "level"
        assert response.json()["detail"]["level"] == "watch"


def test_drive_acts_on_the_session_and_the_hardware(client, auth, milling_now):
    auth.set_level(AgentLevel.DRIVE)
    capabilities = client.get("/capabilities", headers=AGENT).json()
    assert capabilities["level"] == "drive"
    assert "scopes" not in capabilities
    assert client.post("/app/workflow/stop", headers=AGENT, json=WHY).status_code == 200
    assert client.post(STOP_MILLING, headers=AGENT, json=WHY).status_code == 200
    moved = client.post(MOVE_RELATIVE, headers=AGENT, json=_NUDGE)
    assert moved.status_code == 200, moved.text


def test_drive_reads_the_chamber_but_cannot_vent_or_pump_it(client, auth):
    # Drive arms the hardware, but pumping and venting are the operator's.
    auth.set_level(AgentLevel.DRIVE)
    for command in ("vent", "pump"):
        resp = client.post(
            f"/microscope/devices/chamber/commands/{command}", headers=AGENT, json={}
        )
        assert resp.status_code == 403, command
        assert _error(resp) == "not_allowed"
    for parameter in ("state", "pressure"):
        read = client.get(f"/microscope/devices/chamber/{parameter}", headers=AGENT)
        assert read.status_code == 200, parameter


@pytest.mark.parametrize("level", [AgentLevel.WATCH, AgentLevel.ASSIST])
def test_what_is_never_allowed_says_so_below_drive(client, auth, level):
    """Not "ask first" for a request that is then refused: the
    blocklist answers before the level, at every level."""
    auth.set_level(level)
    vent = client.post(
        "/microscope/devices/chamber/commands/vent", headers=AGENT, json={}
    )
    assert vent.status_code == 403
    assert _error(vent) == "not_allowed"
    assert "may not run chamber.vent, at any level" in vent.json()["detail"]["message"]
    off = client.put(
        "/microscope/devices/electron/on", headers=AGENT, json={"value": False}
    )
    assert _error(off) == "not_allowed"
    assert "may not set electron.on" in off.json()["detail"]["message"]
    # What the blocklist allows is still the level's.
    moved = client.post(MOVE_RELATIVE, headers=AGENT, json=_NUDGE)
    assert _error(moved) == ("level" if level is AgentLevel.WATCH else "ask_first")
    on = client.post("/microscope/devices/ion/commands/turn_on", headers=AGENT, json={})
    assert _error(on) == ("level" if level is AgentLevel.WATCH else "ask_first")


def test_watch_refuses_a_hardware_command_naming_the_level(client, auth):
    moved = client.post(MOVE_RELATIVE, headers=AGENT, json=_NUDGE)
    assert moved.status_code == 403
    assert _error(moved) == "level"
    assert moved.json()["detail"]["level"] == "watch"


def test_at_drive_a_run_in_control_refuses_a_hardware_command(
    client, auth, microscope, milling_now
):
    auth.set_level(AgentLevel.DRIVE)
    with microscope.control.take(WORKFLOW, "a lamella run"):
        moved = client.post(MOVE_RELATIVE, headers=AGENT, json=_NUDGE)
        # Stopping never takes control, so the run never refuses it.
        assert client.post(STOP_MILLING, headers=AGENT, json=WHY).status_code == 200
    assert moved.status_code == 409
    assert _error(moved) == "microscope_busy"
    assert moved.json()["detail"]["in_control"]["by"] == WORKFLOW


def test_with_the_microscope_off_drive_has_no_hardware_routes(microscope, auth):
    auth.set_level(AgentLevel.DRIVE)
    app = build_server(microscope, auth=auth, serve_microscope=False)
    with TestClient(app, raise_server_exceptions=False) as client:
        moved = client.post(MOVE_RELATIVE, headers=AGENT, json=_NUDGE)
    assert moved.status_code == 404


def test_stop_agent_takes_hardware_with_the_rest(client, auth):
    auth.set_level(AgentLevel.DRIVE)
    auth.stop_agent()
    assert not auth.reaches(AgentLevel.DRIVE)
    moved = client.post(MOVE_RELATIVE, headers=AGENT, json=_NUDGE)
    assert moved.status_code == 403


def test_off_refuses_the_agent_everything_but_not_the_operator(client, auth):
    auth.set_level(AgentLevel.OFF)
    for method, path in (
        ("GET", "/capabilities"),
        ("GET", "/app/workflow/status"),
        ("GET", "/microscope/devices/stage/position"),
        ("POST", "/app/experiment/notes"),
    ):
        response = client.request(method, path, headers=AGENT, json={"text": "x"})
        assert response.status_code == 403, path
        assert _error(response) == "agent_off"
    # The agent is still heard from: the operator can see it is knocking.
    assert auth.seconds_since_seen() is not None

    assert client.get("/app/workflow/status", headers=OPERATOR).status_code == 200
    assert client.get("/capabilities", headers=OPERATOR).status_code == 200


def test_back_from_off_to_watch(client, auth):
    auth.set_level(AgentLevel.OFF)
    auth.set_level(AgentLevel.WATCH)
    assert client.get("/app/workflow/status", headers=AGENT).status_code == 200


def test_each_level_reaches_itself_and_those_below():
    auth = AuthConfig.generate()
    assert auth.level is AgentLevel.WATCH
    reach = {
        AgentLevel.OFF: (),
        AgentLevel.WATCH: (AgentLevel.WATCH,),
        AgentLevel.ASSIST: (AgentLevel.WATCH, AgentLevel.ASSIST),
        AgentLevel.DRIVE: (AgentLevel.WATCH, AgentLevel.ASSIST, AgentLevel.DRIVE),
    }
    for level, reached in reach.items():
        auth.set_level(level)
        for needed in (AgentLevel.WATCH, AgentLevel.ASSIST, AgentLevel.DRIVE):
            assert auth.reaches(needed) is (needed in reached), (level, needed)


def test_assist_asks_first_to_stop_what_is_not_its_own(client, auth):
    """A wrong stop isn't free: at Assist the agent asks
    the operator to stop the workflow or someone else's mill, as it asks to act."""
    auth.set_level(AgentLevel.ASSIST)
    for path in (STOP_MILLING, "/app/workflow/stop"):
        refused = client.post(path, headers=AGENT, json=WHY)
        assert refused.status_code == 403, path
        assert _error(refused) == "ask_first"
    moved = client.post(MOVE_RELATIVE, headers=AGENT, json=_NUDGE)
    assert moved.status_code == 403
    assert _error(moved) == "ask_first"


def test_the_agent_stops_its_own_action_at_assist_and_drive(
    client, auth, microscope, milling_now
):
    """While the agent's own command holds control (its mill, say), it can stop
    it at the levels it acts at; Watch never stops. The
    workflow is never its own."""
    with microscope.control.take(AGENT_ACTOR, "milling run"):
        auth.set_level(AgentLevel.WATCH)
        refused = client.post(STOP_MILLING, headers=AGENT, json=WHY)
        assert refused.status_code == 403
        assert _error(refused) == "level"
        auth.set_level(AgentLevel.ASSIST)
        assert client.post(STOP_MILLING, headers=AGENT, json=WHY).status_code == 200
        refused = client.post("/app/workflow/stop", headers=AGENT, json=WHY)
    assert refused.status_code == 403
    auth.set_level(AgentLevel.WATCH)
    with microscope.control.take(WORKFLOW, "a lamella run"):
        refused = client.post(STOP_MILLING, headers=AGENT, json=WHY)
    assert refused.status_code == 403
    assert _error(refused) == "level"


@pytest.mark.parametrize("command", ["pause", "resume"])
def test_a_pause_or_resume_goes_by_the_stop_rule(
    client, auth, microscope, monkeypatch, command
):
    """The running mill holds control, so a pause that took control would be
    refused by the very mill it pauses: like a stop, it takes none. The agent's
    own mill at Assist; anyone else's at Drive; never at Watch."""
    calls = []
    monkeypatch.setattr(microscope.milling, f"_{command}", lambda: calls.append(1))
    path = f"/microscope/services/milling/commands/{command}"
    with microscope.control.take(WORKFLOW, "a lamella run"):
        auth.set_level(AgentLevel.WATCH)
        assert _error(client.post(path, headers=AGENT, json={})) == "level"
        auth.set_level(AgentLevel.ASSIST)
        assert _error(client.post(path, headers=AGENT, json={})) == "ask_first"
        auth.set_level(AgentLevel.DRIVE)
        assert client.post(path, headers=AGENT, json={}).status_code == 200
    with microscope.control.take(AGENT_ACTOR, "milling run"):
        auth.set_level(AgentLevel.ASSIST)
        assert client.post(path, headers=AGENT, json={}).status_code == 200
    assert len(calls) == 2


def test_a_stop_needs_a_reason_and_records_it(client, auth, microscope, milling_now):
    auth.set_level(AgentLevel.DRIVE)
    for path in (STOP_MILLING, "/app/workflow/stop"):
        for body in (None, {}, {"reason": "  "}):
            refused = client.post(path, headers=AGENT, json=body)
            assert refused.status_code == 422, (path, body)
            assert _error(refused) == "missing_reason"
    recorded = []
    microscope.session.record_signal.connect(
        lambda kind, payload: recorded.append((kind, payload))
    )
    assert client.post(STOP_MILLING, headers=AGENT, json=WHY).status_code == 200
    assert client.post("/app/workflow/stop", headers=AGENT, json=WHY).status_code == 200
    actions = [payload for kind, payload in recorded if kind == "action"]
    assert actions == [
        {
            "what": "Stop the mill",
            "ok": True,
            "reason": WHY["reason"],
            "stops": "milling stop",
            "target": "the mill",
            "own": False,
            "level": "drive",
        },
        {
            "what": "Stop the run",
            "ok": True,
            "reason": WHY["reason"],
            "stops": "workflow",
            "target": "the run",
            "own": False,
            "level": "drive",
        },
    ]


def test_a_stop_with_nothing_milling_is_refused_and_not_recorded(
    client, auth, microscope
):
    """A stop that stops nothing says so, rather than answering ok and putting a
    stop on the record."""
    auth.set_level(AgentLevel.DRIVE)
    recorded = []
    microscope.session.record_signal.connect(
        lambda kind, payload: recorded.append((kind, payload))
    )
    refused = client.post(STOP_MILLING, headers=AGENT, json=WHY)
    assert refused.status_code == 409
    assert _error(refused) == "NothingToStop"
    assert [p for kind, p in recorded if kind == "action" and p.get("stops")] == []


def test_a_refused_action_is_recorded_and_a_refused_read_is_not(
    client, auth, microscope
):
    recorded = []

    def record(kind, payload):
        recorded.append((kind, payload, current_actor()))

    microscope.session.record_signal.connect(record)
    try:
        auth.set_level(AgentLevel.ASSIST)
        refused = client.post(MOVE_RELATIVE, headers=AGENT, json=_NUDGE)
        assert _error(refused) == "ask_first"
        auth.set_level(AgentLevel.DRIVE)
        vent = client.post(
            "/microscope/devices/chamber/commands/vent", headers=AGENT, json={}
        )
        assert _error(vent) == "not_allowed"
        auth.set_level(AgentLevel.OFF)
        assert client.get("/app/workflow/status", headers=AGENT).status_code == 403
        # Not the agent: no token.
        assert client.post(MOVE_RELATIVE, json=_NUDGE).status_code == 401
    finally:
        microscope.session.record_signal.disconnect(record)
    refusals = [(p, actor) for kind, p, actor in recorded if kind == "action"]
    assert refusals == [
        (
            {
                "what": "move relative",
                "ok": False,
                "refused": True,
                "route": f"POST {MOVE_RELATIVE}",
                "error_type": "ask_first",
                "level": "assist",
            },
            AGENT_ACTOR,
        ),
        (
            {
                "what": "chamber vent",
                "ok": False,
                "refused": True,
                "route": "POST /microscope/devices/chamber/commands/vent",
                "error_type": "not_allowed",
                "level": "drive",
            },
            AGENT_ACTOR,
        ),
    ]


def test_stop_agent_drops_to_watch_and_says_so(client, auth):
    auth.set_level(AgentLevel.DRIVE)
    auth.stop_agent()
    assert auth.level is AgentLevel.WATCH
    # It still sees, so it can report what happened.
    assert client.get("/app/workflow/status", headers=AGENT).status_code == 200
    refused = client.post("/app/workflow/stop", headers=AGENT, json=WHY)
    assert refused.status_code == 403
    assert _error(refused) == "agent_stopped"

    # Raising the level again is the operator's say-so: no longer "stopped".
    auth.set_level(AgentLevel.DRIVE)
    assert client.post("/app/workflow/stop", headers=AGENT, json=WHY).status_code == 200
    auth.set_level(AgentLevel.WATCH)
    refused = client.post("/app/workflow/stop", headers=AGENT, json=WHY)
    assert _error(refused) == "level"


def test_a_direct_call_is_described_and_recorded(client, auth, microscope):
    """The agent's call reads as a request's card says it, on the Now
    line (control) and on the record (``agent_called``), with its level; an
    unnamed one (plain HTTP) by its route."""
    auth.set_level(AgentLevel.DRIVE)
    recorded, actions = [], []

    def record(kind, payload):
        recorded.append((kind, payload))

    def control(in_control):
        if in_control is not None:
            actions.append(in_control.action)

    named = {
        **AGENT,
        "X-Agent-Tool": "stage_move_relative",
        "X-Agent-Arguments": '{"dx": 1e-06}',
    }
    microscope.session.record_signal.connect(record)
    microscope.control.changed.connect(control)
    try:
        assert client.post(MOVE_RELATIVE, headers=named, json=_NUDGE).status_code == 200
        assert client.post(MOVE_RELATIVE, headers=AGENT, json=_NUDGE).status_code == 200
        # A read is not on the record, nor a query posted (describing a request
        # filled Recent with these).
        assert client.get("/app/workflow/status", headers=AGENT).status_code == 200
        query = "/microscope/services/stage_movement/queries/geometry"
        assert client.post(query, headers=AGENT, json={"kwargs": {}}).status_code < 500
        # Nor the experiment image routes: drawing the items on an image is a
        # read the agent cites.
        markers = "/app/experiment/images/markers"
        assert client.post(markers, headers=AGENT, json={}).status_code < 500
    finally:
        microscope.session.record_signal.disconnect(record)
        microscope.control.changed.disconnect(control)
    # Read from where the stage is: ", from x ...".
    assert actions[0].startswith("Stage · Move 1 µm in x, from x ")
    assert actions[1] == "move relative"
    calls = [p for kind, p in recorded if kind == "action"]
    assert calls[0].pop("what") == actions[0]
    # How long each took, in milliseconds.
    assert all(isinstance(c.pop("duration_ms"), int) for c in calls)
    assert calls == [
        {
            "ok": True,
            "route": f"POST {MOVE_RELATIVE}",
            "status": 200,
            "level": "drive",
            "tool": "stage_move_relative",
            "arguments": {"dx": 1e-06},
        },
        {
            "what": "move relative",
            "route": f"POST {MOVE_RELATIVE}",
            "status": 200,
            "ok": True,
            "level": "drive",
        },
    ]


def test_a_refused_request_at_watch_says_what_was_tried(client, auth, microscope):
    """Recent read "Tried to requests"."""
    recorded = []

    def record(kind, payload):
        recorded.append((kind, payload))

    microscope.session.record_signal.connect(record)
    try:
        refused = client.post(
            "/app/agent/requests",
            headers=AGENT,
            json={"actions": [], "reason": "x"},
        )
    finally:
        microscope.session.record_signal.disconnect(record)
    assert refused.status_code == 403
    refusal = next(p for kind, p in recorded if kind == "action")
    assert (refusal["what"], refusal["refused"]) == ("file a request", True)


def test_a_direct_call_reads_the_state_it_changes(client, auth, microscope):
    """A direct set read "Set hfw to 0.0003" in
    Recent, where its request's card says the field of view, old -> new."""
    auth.set_level(AgentLevel.DRIVE)
    before = client.get("/microscope/devices/ion/hfw", headers=AGENT).json()["value"]
    recorded = []

    def record(kind, payload):
        recorded.append((kind, payload))

    arguments = {"device": "ion", "parameter": "hfw", "value": before * 2}
    named = {
        **AGENT,
        "X-Agent-Tool": "device_set_parameter",
        "X-Agent-Arguments": json.dumps(arguments),
    }
    microscope.session.record_signal.connect(record)
    try:
        answer = client.put(
            "/microscope/devices/ion/hfw", headers=named, json={"value": before * 2}
        )
    finally:
        microscope.session.record_signal.disconnect(record)
    assert answer.status_code == 200, answer.text
    (call,) = [p for kind, p in recorded if kind == "action"]
    assert call["what"].startswith("Ion · Set ")
    assert "→" in call["what"] and "hfw" not in call["what"]


def test_a_run_start_that_started_nothing_is_recorded_as_failed(
    client, auth, microscope, monkeypatch
):
    """Headless round 12 H2: a refused start is recorded as failed, with why,
    not "done"."""
    from fibsem.api.responses import refused

    why = "Cannot run: 01 is on Grid-01, which is not on the stage."
    monkeypatch.setattr(
        AutoLamellaAppContext,
        "start_workflow",
        lambda self, task_names, item_names=None: refused("invalid", why),
    )
    auth.set_level(AgentLevel.DRIVE)
    recorded = []

    def record(kind, payload):
        recorded.append((kind, payload))

    microscope.session.record_signal.connect(record)
    try:
        answer = client.post(
            "/app/workflow/start", headers=AGENT, json={"task_names": ["Setup"]}
        )
    finally:
        microscope.session.record_signal.disconnect(record)
    assert answer.status_code == 422
    call = next(p for kind, p in recorded if kind == "action")
    assert (call["ok"], call["error_type"], call["message"]) == (False, "invalid", why)


def test_a_call_names_its_id_its_agent_and_how_long_it_took(client, auth, microscope):
    """The agent's id for a call and how long it took reach its record; a
    named read is recorded only when it goes wrong."""
    auth.set_level(AgentLevel.DRIVE)
    recorded = []

    def record(kind, payload):
        recorded.append((kind, payload))

    named = {**AGENT, "X-Agent-Tool": "stage_move_relative", "X-Agent-Call": "tu_1"}
    read = {**AGENT, "X-Agent-Tool": "item_get", "X-Agent-Call": "tu_2"}
    named_by = {"call_id": "tu_1", "agent": "autolamella-verifier", "agent_id": "a1"}
    named_ok = client.post("/app/agent/calls", headers=AGENT, json=named_by)
    assert named_ok.status_code == 200
    bad = {"call_id": "tu 1\n", "agent": "lead"}
    assert client.post("/app/agent/calls", headers=AGENT, json=bad).status_code == 422
    microscope.session.record_signal.connect(record)
    try:
        assert client.post(MOVE_RELATIVE, headers=named, json=_NUDGE).status_code == 200
        assert client.get("/app/workflow/status", headers=read).status_code == 200
        missing = client.get("/app/experiment/lamella/nope", headers=read)
        assert missing.status_code >= 400
    finally:
        microscope.session.record_signal.disconnect(record)
    calls = [p for kind, p in recorded if kind == "action"]
    assert [c.get("call_id") for c in calls] == ["tu_1", "tu_2"]
    # The harness named the first call's agent; the second's it didn't.
    assert calls[0]["agent"] == {"name": "autolamella-verifier", "id": "a1"}
    assert "agent" not in calls[1]
    assert all(isinstance(c["duration_ms"], int) for c in calls)
    assert calls[1]["ok"] is False and calls[1]["route"].startswith("GET ")
