"""``fibsem-mcp watch`` against a real App Server on a real socket: the urllib
client, the MCP server's reconnecting client and the /app/events long-poll, with
nothing faked but the moment events arrive."""

import os
import subprocess
import sys
import threading
import time

import pytest
import uvicorn
from psygnal.containers import EventedDict

from fibsem.ai.agent import watch as watch_mod
from fibsem.ai.agent.wake_lines import fibsem as fibsem_lines
from fibsem.api.discovery import write_discovery_file
from fibsem.applications.autolamella.server import AutoLamellaAppContext
from fibsem.applications.autolamella.structures import (
    AutoLamellaTaskProtocol,
    Experiment,
)
from fibsem.client.pairing import keep_agent_token
from fibsem.client.transport import Transport
from fibsem.server import AuthConfig, build_server
from fibsem.server.access.levels import AgentLevel
from fibsem.server.agent.part import agent_part
from fibsem.structures.settings import MicroscopeState
from fibsem.workflows.events import EventBuffer
from tests.run_state import stub_session

TOKEN = "test-token"
POLL_S = 0.3


@pytest.fixture
def discovery(tmp_path, monkeypatch):
    """Discovery files in tmp, and no server named by the environment."""
    monkeypatch.delenv("FIBSEM_SERVER_URL", raising=False)
    monkeypatch.delenv("FIBSEM_SERVER_TOKEN", raising=False)
    path = tmp_path / "app-server.json"
    monkeypatch.setattr("fibsem.api.discovery.DISCOVERY_FILE", path)
    monkeypatch.setattr(
        "fibsem.api.discovery.LEGACY_DISCOVERY_FILE", tmp_path / "legacy.json"
    )
    return path


class App:
    """A running App Server: its auth, its app context and its port."""

    def __init__(self, auth, context, port):
        self.auth = auth
        self.context = context
        self.port = port

    @property
    def buffer(self):
        return self.context._event_buffer

    def set_running(self, running):
        self.context._session.runner.is_running = running


def _serve(microscope, tmp_path, event_buffer, stream=True):
    host = stub_session()
    if not stream:
        # A session with no stream at all.
        host._idle_buffer = None
    exp = Experiment(path=tmp_path / "exp", name="watch-exp")
    exp.task_protocol = AutoLamellaTaskProtocol()
    (tmp_path / "exp").mkdir(parents=True, exist_ok=True)
    exp.add_new_lamella(MicroscopeState(), EventedDict())
    host.experiment = exp
    host.microscope = microscope
    auth = AuthConfig(token=TOKEN)
    context = AutoLamellaAppContext(host, event_buffer=event_buffer)
    app = build_server(microscope, app_context=context, auth=auth, agent=agent_part())
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        assert thread.is_alive(), "App Server failed to start"
        time.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    return server, thread, App(auth, context, port)


@pytest.fixture
def app(microscope, tmp_path, discovery):
    server, thread, app = _serve(microscope, tmp_path, EventBuffer())
    write_discovery_file("127.0.0.1", app.port, app.auth, path=discovery)
    # The operator allowed this agent: its token is kept for the server.
    keep_agent_token(f"http://127.0.0.1:{app.port}", TOKEN)
    yield app
    server.should_exit = True
    thread.join(timeout=5)


class _Steered(Transport):
    """The real transport, with a test's hand on what happens before request N."""

    steps = {}
    requests = 0

    def request(self, method, path, **kwargs):
        type(self).requests += 1
        step = self.steps.get(type(self).requests)
        if step is not None:
            step()
        return super().request(method, path, **kwargs)


class _Seen(Exception):
    """The test has seen what it waited for; the watch itself never stops on it."""


def _ended(lines):
    return lines[-1].startswith(watch_mod.ENDED)


def _watch(steps, sleeps=None, since=None, until=_ended, **kwargs):
    """Watch the discovered server, running ``steps[n]`` before request n, until
    ``until(lines)`` (by default, a workflow's end).

    The watch runs for the whole session, so the test stops it.
    ``code`` is None when it did, or what the watch returned when it gave up."""
    client_type = type("Steered", (_Steered,), {"steps": steps, "requests": 0})
    client = watch_mod.connect(transport=client_type)
    assert client is not None
    lines = []

    def out(line):
        lines.append(line)
        if until(lines):
            raise _Seen

    sleep_fn = sleeps.append if sleeps is not None else (lambda s: None)
    try:
        code = watch_mod.watch(
            client, out=out, sleep_fn=sleep_fn, poll_s=POLL_S, since=since, **kwargs
        )
    except _Seen:
        code = None
    finally:
        client.close()
    return code, lines


def test_seeds_at_the_tail(app):
    # History from before the watch: replaying it would raise a stale PROPOSAL
    # and report the earlier workflow's end as news.
    app.buffer.append("proposal_held", {"item_name": "01", "task_name": "Setup"})
    app.buffer.append("workflow_completed", {})

    def run():
        app.buffer.append("task_started", {"item_name": "lamella-01"})
        app.buffer.append("proposal_held", {"item_name": "02", "task_name": "Setup"})
        app.buffer.append(
            "proposal_released", {"item_name": "02", "task_name": "Setup"}
        )
        app.buffer.append("milling_progress", {})  # not worth a wake-up
        app.buffer.append("workflow_completed", {})

    code, lines = _watch({2: run})

    assert code is None
    assert lines == [
        "EVENT task_started lamella-01",
        watch_mod._proposal_line("02", "Setup"),
        "PROPOSAL RELEASED item=02 task=Setup",
        "WORKFLOW ENDED (workflow_completed)",
    ]


def test_since_resumes_where_the_last_watch_left_off(app):
    # A bounded watch returned at seq 1; what landed before the next one
    # started is still printed, and nothing from before seq 1 is.
    app.buffer.append("proposal_held", {"item_name": "01", "task_name": "Setup"})
    app.buffer.append("request_decided", {"request_id": "ab12", "outcome": "approved"})
    app.buffer.append("workflow_completed", {})

    code, lines = _watch({}, since=1)

    assert code is None
    assert lines == ["REQUEST ab12 approved", "WORKFLOW ENDED (workflow_completed)"]


def test_after_an_id_resumes_after_that_event(app):
    app.buffer.append("proposal_held", {"item_name": "01", "task_name": "Setup"})
    app.buffer.append("request_decided", {"request_id": "ab12", "outcome": "approved"})
    app.buffer.append("workflow_completed", {})
    first = app.buffer.events_since(0)["events"][0]["id"]

    code, lines = _watch({}, after=first)

    assert code is None
    assert lines == ["REQUEST ab12 approved", "WORKFLOW ENDED (workflow_completed)"]


def test_after_an_id_the_app_no_longer_has_is_a_gap(app):
    app.buffer.append("task_started", {"item_name": "l3"})
    app.buffer.append("workflow_completed", {})

    code, lines = _watch({}, after="an-app-long-gone-7")

    assert code is None
    assert lines == [
        watch_mod.GAP_LINE,
        "EVENT task_started l3",
        "WORKFLOW ENDED (workflow_completed)",
    ]


def test_the_operator_s_message_is_a_line_that_says_how_to_answer(app):
    # The operator wrote from the card.
    def run():
        app.buffer.append("operator_message", {"id": "ab12", "text": "skip\n03"})
        app.buffer.append("workflow_completed", {})

    code, lines = _watch({2: run})

    # Its line breaks kept, as the operator wrote it.
    assert lines[0] == (
        "MESSAGE id=ab12 from the operator: skip\n03 -- answer with "
        "experiment_message_operator (reply_to=ab12). It is not an approval: your level "
        "still decides what you may do"
    )


def _read(app):
    return [
        event["payload"]["ids"]
        for event in app.buffer.events_since(0)["events"]
        if event["kind"] == "agent_messages_read"
    ]


def test_a_message_the_watch_prints_is_marked_read(app):
    # The agent reads it on the wake the line makes: the web page stops
    # showing it as waiting.
    def run():
        app.buffer.append("operator_message", {"id": "ab12", "text": "skip 03"})
        app.buffer.append("workflow_completed", {})

    _watch({2: run})

    assert _read(app) == [["ab12"]]


def test_fibsem_agent_s_watch_leaves_marking_to_the_turn(app):
    def run():
        app.buffer.append("operator_message", {"id": "ab12", "text": "skip 03"})
        app.buffer.append("workflow_completed", {})

    _watch({2: run}, report_reads=False)

    assert _read(app) == []


def _marked(evidence_id, marks, **fields):
    return {
        "evidence_id": evidence_id,
        "by": "operator",
        "image": "/exp/ref_fib.tif",
        "marks": marks,
        **fields,
    }


def test_the_message_writes_out_the_operator_s_marks(app):
    marks = {
        "points": [
            {
                "x": 362,
                "y": 256,
                "label": "target",
                "stage": {"x": 1.2031e-3, "y": -0.8842e-3},
            }
        ],
        "lines": [{"x1": 10, "y1": 20, "x2": 30, "y2": 40, "arrow": True}],
    }

    def run():
        app.buffer.append("evidence", _marked("3f9a01c2", marks), actor="operator")
        app.buffer.append(
            "note",
            {"text": "this one", "id": "ab12", "evidence": "3f9a01c2"},
            actor="operator",
        )
        app.buffer.append("workflow_completed", {})

    code, lines = _watch({2: run})

    assert lines[0].startswith(
        "MESSAGE id=ab12 from the operator: this one -- marks on /exp/ref_fib.tif "
        '(evidence 3f9a01c2): point "target" at 362,256 px = stage x 1.2031 '
        "y -0.8842 mm; arrow from 10,20 px to 30,40 px -- answer with"
    )


def test_marks_on_a_stack_s_planes_say_their_z():
    from fibsem.ai.agent.watch import _marks_part

    marks = {
        "points": [{"x": 812, "y": 440, "z": 11, "label": "POI"}],
        "areas": [{"x": 1, "y": 2, "width": 3, "height": 4}],
    }
    said = _marks_part(
        _marked("ab12cd34", marks, image="/exp/stack.ome.tiff", channels=["GFP"])
    )
    assert said == (
        " -- marks on /exp/stack.ome.tiff (GFP) (evidence ab12cd34): "
        'point "POI" at 812,440 px z 11 (plane 12); area at 1,2 px 3x4 px, centre (no stage)'
    )
    flat = _marks_part(_marked("ab12cd34", {"areas": marks["areas"]}, channels=["GFP"]))
    assert "(max projection of GFP)" in flat


def test_a_message_waiting_for_the_watch_keeps_its_marks(app):
    marks = {"areas": [{"x": 1, "y": 2, "width": 3, "height": 4, "label": "here"}]}
    app.buffer.append("evidence", _marked("aa00bb11", marks), actor="operator")
    app.buffer.append(
        "note", {"text": "look", "id": "ab12", "evidence": "aa00bb11"}, actor="operator"
    )

    def run():
        app.buffer.append("workflow_completed", {})

    code, lines = _watch({2: run})

    assert 'area "here" at 1,2 px 3x4 px' in lines[0]


def test_only_five_marks_are_written_out():
    marks = {"points": [{"x": i, "y": i} for i in range(7)]}
    lines = []
    watch_mod._print_events(
        [
            {
                "seq": 1,
                "kind": "evidence",
                "actor": "operator",
                "payload": _marked("cc00dd11", marks, channels=["GFP"]),
            },
            {
                "seq": 2,
                "kind": "note",
                "actor": "operator",
                "payload": {"text": "t", "id": "ab12", "evidence": "cc00dd11"},
            },
        ],
        0,
        lines.append,
    )
    assert "(max projection of GFP)" in lines[0]
    assert "point at 4,4 px; and 2 more --" in lines[0]


def test_a_level_change_is_a_line(app):
    def run():
        app.buffer.append("agent_level_set", {"previous": "watch", "level": "drive"})
        app.buffer.append("workflow_completed", {})

    code, lines = _watch({2: run})

    assert lines[0] == "LEVEL drive (was watch): the operator set the agent level"


def test_the_agent_s_request_is_followed_to_its_end(app):
    def run():
        app.buffer.append(
            "request_decided",
            {"request_id": "ab12", "outcome": "approved", "decided_by": "operator"},
        )
        app.buffer.append("request_applied", {"request_id": "ab12", "index": 0})
        app.buffer.append(
            "request_finished",
            {"request_id": "ab12", "status": "failed", "applied": 1, "of": 2},
        )
        app.buffer.append(
            "request_finished",
            {
                "request_id": "gh78",
                "status": "applied",
                "applied": 2,
                "of": 2,
                "cancelled": 1,
            },
        )
        app.buffer.append(
            "request_decided",
            {"request_id": "cd34", "outcome": "rejected", "reason": "not now"},
        )
        app.buffer.append(
            "request_cancelled",
            {"request_id": "ef56", "why": "the operator stopped the agent"},
        )
        app.buffer.append("workflow_completed", {})

    code, lines = _watch({2: run})

    assert lines[:5] == [
        "REQUEST ab12 approved",
        "REQUEST ab12 failed (1 of 2 applied)",
        # A mill in it was stopped part way.
        "REQUEST gh78 applied (2 of 2; run cancelled)",
        "REQUEST cd34 rejected: not now",
        "REQUEST ef56 cancelled: the operator stopped the agent",
    ]


def test_the_operator_s_note_is_a_message(app):
    def run():
        app.buffer.append("note", {"text": "skip 03", "id": "ab12"}, actor="operator")
        app.buffer.append("note", {"text": "my own note"}, actor="agent")
        app.buffer.append("workflow_completed", {})

    code, lines = _watch({2: run})

    assert lines[0].startswith("MESSAGE id=ab12 from the operator: skip 03 --")
    assert not any("my own note" in line for line in lines)


def test_a_message_sent_before_the_watch_waits_for_it(app):
    # Messages sent while no agent watched: the unanswered one is said first.
    app.buffer.append("note", {"text": "answered", "id": "aa11"}, actor="operator")
    app.buffer.append("note", {"text": "on it", "reply_to": "aa11"}, actor="agent")
    app.buffer.append("note", {"text": "skip 03", "id": "ab12"}, actor="operator")
    app.buffer.append(
        "note",
        {"text": "thin ice", "item_id": "g1", "item_name": "G1"},
        actor="operator",
    )

    def run():
        app.buffer.append("workflow_completed", {})

    code, lines = _watch({2: run})

    assert lines[0].startswith("MESSAGE id=ab12 from the operator: skip 03 --")
    assert not any("answered" in line or "thin ice" in line for line in lines)


def test_a_resumed_watch_says_no_message_twice(app):
    app.buffer.append("note", {"text": "skip 03", "id": "ab12"}, actor="operator")
    resume = app.buffer.events_since(0)["latest_seq"]

    def run():
        app.buffer.append("workflow_completed", {})

    code, lines = _watch({2: run}, since=resume)

    assert not any(line.startswith("MESSAGE") for line in lines)


def test_the_operator_s_grid_note_is_a_note_not_a_message(app):
    def run():
        app.buffer.append(
            "note",
            {"text": "thin ice", "item_id": "g1", "item_name": "G1"},
            actor="operator",
        )
        app.buffer.append("workflow_completed", {})

    code, lines = _watch({2: run})

    assert lines[0] == "NOTE from the operator on G1: thin ice"
    assert not any(line.startswith("MESSAGE") for line in lines)


def test_a_long_command_s_end_is_a_line(app):
    def run():
        app.buffer.append(
            "command_ended",
            {"run_id": "r1", "service": "milling", "command": "run", "state": "done"},
        )
        app.buffer.append(
            "command_ended",
            {
                "run_id": "r2",
                "service": "spot_burn",
                "command": "run",
                "state": "failed",
                "error": "the beam would not blank",
            },
        )
        # Someone waited for this one with service_wait_for_run: no line.
        app.buffer.append(
            "command_ended",
            {
                "run_id": "r3",
                "service": "imaging",
                "command": "acquire_overview",
                "state": "done",
                "waited": True,
            },
        )
        app.buffer.append("workflow_completed", {})

    code, lines = _watch({2: run})

    assert lines[:2] == [
        "COMMAND ENDED milling.run run=r1 state=done",
        "COMMAND ENDED spot_burn.run run=r2 state=failed (the beam would not blank)",
    ]
    assert not any("run=r3" in line for line in lines)


def test_task_lines_name_the_task(app):
    def run():
        app.buffer.append(
            "task_started", {"item_name": "01-alive-dory", "task_name": "Rough Milling"}
        )
        app.buffer.append("workflow_completed", {})

    code, lines = _watch({2: run})

    assert code is None
    assert lines[0] == "EVENT task_started 01-alive-dory Rough Milling"


def test_a_skip_line_says_why_and_which_requirement(app):
    def run():
        app.buffer.append(
            "task_skipped",
            {
                "item_name": "01-alive-dory",
                "task_name": "Rough Milling",
                "skip_reason": "missing_prereqs",
                "missing_prereqs": ["Mill Fiducial"],
            },
        )
        app.buffer.append(
            "task_skipped",
            {"item_name": "02", "task_name": "Rough Milling", "skip_reason": "failure"},
        )
        app.buffer.append("workflow_completed", {})

    code, lines = _watch({2: run})

    assert code is None
    assert lines[:2] == [
        "EVENT task_skipped 01-alive-dory Rough Milling"
        " (missing_prereqs: Mill Fiducial)",
        "EVENT task_skipped 02 Rough Milling (failure)",
    ]


def test_watch_is_found_after_the_shared_options():
    from fibsem.ai.agent.mcp.server import _watch_argv

    assert _watch_argv(["watch", "--help"]) == ["--help"]
    assert _watch_argv(["--url", "http://x", "watch", "--help"]) == [
        "--url",
        "http://x",
        "--help",
    ]
    assert _watch_argv(["--token=t", "watch"]) == ["--token=t"]
    assert _watch_argv(["--check"]) is None
    assert _watch_argv(["--wait", "5", "watch"]) is None
    assert _watch_argv([]) is None


def test_quiet_polls_keep_watching(app):
    code, lines = _watch({4: lambda: app.buffer.append("workflow_cancelled", {})})
    assert code is None
    assert lines == ["WORKFLOW ENDED (workflow_cancelled)"]


@pytest.mark.parametrize(
    "kind, payload, line",
    [
        ("workflow_stalled", {}, "WORKFLOW ENDED (workflow_stalled)"),
        (
            "workflow_failed",
            {"error": "cannot represent an object"},
            "WORKFLOW ENDED (workflow_failed: cannot represent an object)",
        ),
        (
            "workflow_completed",
            {"task_counts": {"completed": 0, "failed": 0, "skipped": 1}},
            "WORKFLOW ENDED (workflow_completed: nothing ran, 1 skipped)",
        ),
        (
            "workflow_completed",
            {"task_counts": {"completed": 3, "failed": 1, "skipped": 0}},
            "WORKFLOW ENDED (workflow_completed: 3 completed, 1 failed)",
        ),
    ],
)
def test_a_workflow_s_end_says_how_it_ended(app, kind, payload, line):
    code, lines = _watch({3: lambda: app.buffer.append(kind, payload)})
    assert code is None
    assert lines == [line]


def _ticking(step_s):
    """A clock that moves on *step_s* each time it is read."""
    now = [0.0]

    def clock():
        now[0] += step_s
        return now[0]

    return clock


def test_a_quiet_run_wakes_the_agent_once_until_something_happens(app):
    app.set_running(True)
    quiet = watch_mod._quiet_line(600)

    code, lines = _watch(
        {12: lambda: app.buffer.append("task_started", {"item_name": "01"})},
        until=lambda lines: len(lines) == 3,
        clock=_ticking(100.0),
        quiet_s=600,
    )

    assert code is None
    # Quiet polls before and after the first QUIET line: said once, and again
    # only after the task line.
    assert lines == [quiet, "EVENT task_started 01", quiet]
    assert quiet.startswith("QUIET: the workflow is running") and "10 min" in quiet


def test_nothing_running_is_never_quiet(app):
    code, lines = _watch(
        {12: lambda: app.buffer.append("workflow_cancelled", {})},
        clock=_ticking(1000.0),
        quiet_s=600,
    )
    assert code is None
    assert lines == ["WORKFLOW ENDED (workflow_cancelled)"]


def test_a_workflow_that_stops_without_an_end_event_is_reported(app):
    # The run died outside a task, so no end event was recorded;
    # only /app/workflow/status knows it is over.
    app.set_running(True)

    def crash():
        app.buffer.append("task_completed", {"item_name": "03-stable-owl"})
        app.set_running(False)

    code, lines = _watch({3: crash})

    assert code is None
    assert lines == [
        "EVENT task_completed 03-stable-owl",
        "WORKFLOW ENDED (stopped without an end event)",
    ]


def test_a_watch_started_before_the_workflow_waits_for_it(app):
    # Nothing running at the start is not an end: the agent starts the
    # watch, then the workflow.
    def start():
        app.set_running(True)
        app.buffer.append("workflow_started", {})

    def crash():
        app.set_running(False)

    code, lines = _watch({4: start, 7: crash})

    assert code is None
    assert lines == [
        "WORKFLOW STARTED",
        "WORKFLOW ENDED (stopped without an end event)",
    ]


def test_a_workflow_s_end_does_not_end_the_watch(app):
    # The agent starts the next workflow itself, and between the two
    # it still has to hear the app.
    def first():
        app.buffer.append("workflow_started", {})
        app.buffer.append("workflow_completed", {})

    def between():
        app.buffer.append("proposal_held", {"item_name": "04", "task_name": "Setup"})

    def second():
        app.buffer.append("workflow_started", {})
        app.buffer.append("workflow_cancelled", {})

    code, lines = _watch(
        {2: first, 4: between, 6: second},
        until=lambda lines: len(lines) == 5,
    )

    assert code is None
    assert lines == [
        "WORKFLOW STARTED",
        "WORKFLOW ENDED (workflow_completed)",
        watch_mod._proposal_line("04", "Setup"),
        "WORKFLOW STARTED",
        "WORKFLOW ENDED (workflow_cancelled)",
    ]


def test_after_a_workflow_stops_without_an_end_event_the_watch_carries_on(app):
    # The fallback is reported once, and the next workflow is followed as the
    # first was.
    app.set_running(True)

    def crash():
        app.set_running(False)

    def next_one():
        app.set_running(True)
        app.buffer.append("workflow_started", {})
        app.buffer.append("workflow_completed", {})

    code, lines = _watch({3: crash, 8: next_one}, until=lambda lines: len(lines) == 3)

    assert code is None
    assert lines == [
        "WORKFLOW ENDED (stopped without an end event)",
        "WORKFLOW STARTED",
        "WORKFLOW ENDED (workflow_completed)",
    ]


def test_an_end_event_beats_the_fallback(app):
    # The status already says stopped when the end event lands: the watch
    # reports the event, not the fallback.
    app.set_running(True)

    def finish():
        app.set_running(False)
        app.buffer.append("workflow_completed", {})

    code, lines = _watch({4: finish})
    assert code is None
    assert lines == ["WORKFLOW ENDED (workflow_completed)"]


def test_evicted_events_print_a_gap_then_carry_on(microscope, tmp_path, discovery):
    server, thread, app = _serve(microscope, tmp_path, EventBuffer(maxlen=3))
    write_discovery_file("127.0.0.1", app.port, app.auth, path=discovery)
    keep_agent_token(f"http://127.0.0.1:{app.port}", TOKEN)

    def burst():
        for i in range(5):
            app.buffer.append("tick", {"i": i})
        app.buffer.append("proposal_held", {"item_name": "l1", "task_name": "Mill"})
        app.buffer.append("workflow_completed", {})

    try:
        code, lines = _watch({2: burst})
    finally:
        server.should_exit = True
        thread.join(timeout=5)

    assert code is None
    assert lines[0].startswith("GAP:")
    assert lines[1].startswith("PROPOSAL item=l1 task=Mill")
    assert lines[2] == "WORKFLOW ENDED (workflow_completed)"


def test_a_new_stream_says_the_app_restarted_and_reads_it_from_the_start(app):
    """A restarted app's seqs start again: nothing was lost, so the line says it
    restarted rather than GAP."""
    for _ in range(5):
        app.buffer.append("tick", {})

    def restart():
        # The app restarted with a fresh buffer: seqs begin again below the
        # cursor, and every event in it is news.
        app.context._fixed_buffer = EventBuffer()
        app.buffer.append("task_started", {"item_name": "l2"})
        app.buffer.append("workflow_completed", {})

    code, lines = _watch({2: restart})

    assert code is None
    assert lines == [
        watch_mod.RESTARTED_LINE,
        "EVENT task_started l2",
        "WORKFLOW ENDED (workflow_completed)",
    ]


def test_a_new_stream_past_the_cursor_is_still_a_restart(app):
    """A new session that has already run past the cursor is told by its stream,
    not its seqs: read from its start, not from the old cursor."""
    app.buffer.append("tick", {})

    def restart():
        app.context._fixed_buffer = EventBuffer()
        app.buffer.append("task_started", {"item_name": "l2"})
        app.buffer.append("tick", {})
        app.buffer.append("workflow_completed", {})

    code, lines = _watch({2: restart})

    assert code is None
    assert lines == [
        watch_mod.RESTARTED_LINE,
        "EVENT task_started l2",
        "WORKFLOW ENDED (workflow_completed)",
    ]


def test_resuming_with_a_seq_from_before_a_restart_says_so(app):
    """``--since`` from a watch of the app before it restarted."""
    app.buffer.append("task_started", {"item_name": "l3"})
    app.buffer.append("workflow_completed", {})

    code, lines = _watch({}, since=40)

    assert code is None
    assert lines == [
        watch_mod.RESTARTED_LINE,
        "EVENT task_started l3",
        "WORKFLOW ENDED (workflow_completed)",
    ]


def test_a_401_rereads_the_kept_token_and_carries_on(app, discovery):
    def rotate():
        # The agent was allowed again, from another of its programs: the token
        # kept for the server changed.
        app.auth.token = "rotated"
        keep_agent_token(f"http://127.0.0.1:{app.port}", "rotated")
        app.buffer.append("workflow_completed", {})

    code, lines = _watch({2: rotate})

    assert code is None
    assert lines == ["WORKFLOW ENDED (workflow_completed)"]


def test_a_server_that_stays_gone_ends_the_watch(app):
    def gone():
        raise ConnectionRefusedError("refused")

    sleeps = []
    tries = watch_mod.FAILURES_BEFORE_GIVING_UP + 5
    code, lines = _watch({n: gone for n in range(2, 2 + tries)}, sleeps=sleeps)

    assert code == 1
    assert lines[-1].startswith("SERVER GONE")
    assert len(sleeps) == watch_mod.FAILURES_BEFORE_GIVING_UP - 1


def test_agent_off_is_not_the_app_stopping(app):
    """The operator set the level to Off: the app still runs, and refuses the
    agent until the level comes back. Events wait in the buffer."""

    def off():
        app.auth.set_level(AgentLevel.OFF)
        app.buffer.append("task_started", {"item_name": "lamella-01"})

    def back():
        app.auth.set_level(AgentLevel.WATCH)
        app.buffer.append("workflow_completed", {})

    sleeps = []
    # request 2 is the status check, then as many refused polls as end a watch
    # on a gone server
    code, lines = _watch(
        {2: off, 3 + watch_mod.FAILURES_BEFORE_GIVING_UP: back}, sleeps=sleeps
    )

    assert code is None
    assert lines == [
        watch_mod.AGENT_OFF_LINE,
        watch_mod.AGENT_BACK_LINE,
        "EVENT task_started lamella-01",
        "WORKFLOW ENDED (workflow_completed)",
    ]
    # these never count
    assert len(sleeps) == watch_mod.FAILURES_BEFORE_GIVING_UP


def test_a_watch_started_while_the_agent_is_off_waits_for_it(app):
    app.auth.set_level(AgentLevel.OFF)

    def back():
        app.auth.set_level(AgentLevel.WATCH)

    def finish():
        app.buffer.append("workflow_completed", {})

    code, lines = _watch({3: back, 4: finish})

    assert code is None
    assert lines == [
        watch_mod.AGENT_OFF_LINE,
        watch_mod.AGENT_BACK_LINE,
        "WORKFLOW ENDED (workflow_completed)",
    ]


def test_a_refused_token_ends_the_watch_at_once(app, discovery, monkeypatch):
    monkeypatch.setenv("FIBSEM_SERVER_TOKEN", "wrong")
    monkeypatch.setenv("FIBSEM_SERVER_URL", f"http://127.0.0.1:{app.port}")
    code, lines = _watch({})
    assert code == 1
    assert lines == [
        "SERVER UNAVAILABLE: /app/events gave HTTP 401. Is the app running?"
    ]


def test_without_an_event_stream_the_poll_parks_and_the_watch_ends(
    microscope, tmp_path, discovery
):
    server, thread, app = _serve(microscope, tmp_path, None, stream=False)
    write_discovery_file("127.0.0.1", app.port, app.auth, path=discovery)
    keep_agent_token(f"http://127.0.0.1:{app.port}", TOKEN)
    try:
        client = watch_mod.connect()
        # No buffer still honours the timeout, so a client that
        # misses `available` waits instead of spinning.
        start = time.monotonic()
        payload, failure = watch_mod._poll(client, since=0, timeout=0.5)
        assert failure is None
        assert payload["available"] is False
        assert time.monotonic() - start >= 0.5

        lines = []
        assert watch_mod.watch(client, out=lines.append) == 1
        assert lines[0].startswith("NO EVENTS")
        client.close()
    finally:
        server.should_exit = True
        thread.join(timeout=5)


def test_the_subcommand_runs_without_the_mcp_extra(tmp_path):
    # Watching needs only HTTP: with neither the [mcp] nor the [server] extra
    # importable, the entry point still runs it. Port 9 (discard) refuses.
    script = (
        "import sys\n"
        "for name in ('mcp', 'fastapi', 'uvicorn', 'starlette', 'requests'):\n"
        "    sys.modules[name] = None\n"
        "from fibsem.ai.agent.mcp.server import main\n"
        "main(['watch', '--url', 'http://127.0.0.1:9', '--token', 't'])\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=tmp_path,
        # Run from tmp_path, fibsem may be an installed copy, not this checkout.
        env={**os.environ, "FIBSEM_UNRELEASED": "1"},
    )
    assert result.returncode == 1, result.stderr
    assert result.stdout.startswith("SERVER UNAVAILABLE"), result.stdout


def test_every_mill_is_followed_by_its_stage_and_end_lines(app, microscope, tmp_path):
    """A mill run as a workflow task runs it, through the service and not the
    App Server: its recorded events print a line per stage and one at the end."""
    from fibsem import config as fcfg
    from fibsem.milling.base import FibsemMillingStage
    from fibsem.milling.tasks import FibsemMillingTaskConfig, run_milling_task
    from fibsem.workflows.events import attach_microscope_taps

    stages = [FibsemMillingStage(name=name) for name in ("Rough", "Polish")]
    stages[1].enabled = False
    config = FibsemMillingTaskConfig.from_stages(stages, name="Trench")
    config.alignment.enabled = False
    config.acquisition.acquire_sem = config.acquisition.acquire_fib = False
    disposers = attach_microscope_taps(app.buffer, microscope)
    data_path = fcfg.DATA_CC_PATH
    fcfg.DATA_CC_PATH = str(tmp_path / "data")
    try:
        task = run_milling_task(microscope, config)
    finally:
        fcfg.DATA_CC_PATH = data_path
        for dispose in disposers:
            dispose()
    rough = stages[0]
    run = task.task_id

    code, lines = _watch(
        {},
        since=0,
        until=lambda lines: lines[-1].startswith("COMMAND ENDED"),
    )

    mill = [line for line in lines if line.startswith("MILL")]
    assert mill == [
        f"MILL STAGE STARTED 1/1 'Rough' task='Trench' "
        f"current={rough.milling.milling_current:g}A "
        f"depth={rough.pattern.depth:g}m run={run}",
        f"MILL ENDED 'Trench' status=completed run={run} stages: "
        "Rough=completed, Polish=skipped (turned off in the protocol)",
    ]
    # The command's own end stays its line.
    assert f"COMMAND ENDED milling.run_task run={run} state=done" in lines


def test_a_mill_line_names_the_item_and_a_failure():
    lines = []
    watch_mod._print_events(
        [
            {
                "seq": 1,
                "kind": "milling",
                "item": {"id": "a", "name": "01-alive-dory"},
                "payload": {
                    "milling_run_id": "r1",
                    "milling_task_name": "Mill Rough",
                    "status": "failed",
                    "error": "RuntimeError: the beam would not blank",
                    "stages": [{"name": "Rough", "status": "failed"}],
                },
            }
        ],
        0,
        lines.append,
    )
    assert lines == [
        "MILL ENDED 'Mill Rough' item=01-alive-dory status=failed run=r1 "
        "stages: Rough=failed (RuntimeError: the beam would not blank)"
    ]


def test_a_mill_line_says_when_the_beam_snapped_the_current():
    """A 60 pA stage ran at the 30 pA the beam lists, and nothing said so."""
    warning = (
        "60 pA is not a current the milling beam lists; the nearest it lists: "
        "30 pA and 100 pA. The beam is at 30 pA."
    )
    lines = []
    watch_mod._print_events(
        [
            {
                "seq": 1,
                "kind": "milling",
                "payload": {
                    "milling_run_id": "r1",
                    "milling_task_name": "Mill Polish",
                    "status": "completed",
                    "stages": [
                        {
                            "name": "Polish",
                            "status": "completed",
                            "milling_current": 60e-12,
                            "milling_current_used": 30e-12,
                            "current_warning": warning,
                        }
                    ],
                },
            }
        ],
        0,
        lines.append,
    )
    assert lines == [
        "MILL ENDED 'Mill Polish' status=completed run=r1 "
        f"stages: Polish=completed [{warning}]"
    ]


def test_a_question_held_before_the_watch_started_is_its_first_line(app):
    """An agent that reconnects to a held run is told what the run is held
    on: the question was asked before this watch began, so its event is
    behind the cursor."""
    from fibsem.workflows.proposals import STATE, Proposal

    exp = app.context._session.experiment
    lamella = exp.positions[0]
    asked = exp.ask_proposal(
        lamella.id,
        "Setup Lamella Position",
        Proposal(kind=STATE, values={"stage_position": None}),
    )
    assert asked
    app.set_running(True)

    code, lines = _watch({}, until=lambda lines: len(lines) >= 1)

    assert code is None
    assert lines == [watch_mod._proposal_line(lamella.name, "Setup Lamella Position")]


def test_every_autofocus_and_alignment_is_a_line_with_its_check():
    """2026-10-19: the agent found a bad working distance only by reading the
    log. Each result is a line, whoever ran it, with how it was judged."""
    item = {"id": "a", "name": "01-alive-dory"}
    lines = []
    watch_mod._print_events(
        [
            {
                "seq": 1,
                "kind": "autofocus",
                "item": item,
                "payload": {
                    "beam_type": "ION",
                    "status": "completed",
                    "initial_working_distance": 16.0e-3,
                    "working_distance": 16.25e-3,
                    "focus_score": 8.16,
                    "check": {
                        "verdict": "doubtful",
                        "reasons": ["the working distance moved +0.250 mm"],
                    },
                    "path": "/e/01/autofocus",
                },
            },
            {
                "seq": 2,
                "kind": "alignment",
                "item": item,
                "payload": {
                    "name": "ref_alignment",
                    "beam_type": "ION",
                    "status": "completed",
                    "results": [{"shift": {"x": 120e-9, "y": -40e-9}, "score": 0.81}],
                    "check": {"verdict": "passed", "reasons": []},
                    "path": None,
                },
            },
            {
                "seq": 3,
                "kind": "autofocus",
                "payload": {
                    "beam_type": "ELECTRON",
                    "status": "failed",
                    "error": "RuntimeError: no beam",
                },
            },
        ],
        0,
        lines.append,
    )
    assert lines == [
        "AUTOFOCUS item=01-alive-dory beam=ION wd=16.000->16.250 mm score=8.16 "
        "doubtful (the working distance moved +0.250 mm) path=/e/01/autofocus",
        "ALIGNMENT 'ref_alignment' item=01-alive-dory beam=ION shift=(120, -40) nm "
        "score=0.81 passed",
        "AUTOFOCUS beam=ELECTRON status=failed (RuntimeError: no beam)",
    ]


def test_feedback_on_the_agent_s_picture_says_what_was_wrong():
    from fibsem.ai.agent.watch import _marks_part

    record = _marked(
        "ab12cd34",
        {"points": [{"x": 64, "y": 48, "label": "cell 4", "verdict": "good"}]},
    )
    record.update(
        answers="3f9a01c2",
        verdict="bad",
        judged=[
            {"kind": "points", "index": 0, "label": "1", "verdict": "bad"},
            {
                "kind": "points",
                "index": 1,
                "label": "",
                "verdict": "good",
                "moved_to": {"x": 90, "y": 92},
                "moved_px": 32.0,
                "moved_m": 20e-6,
            },
        ],
    )
    said = _marks_part(record)
    assert said == (
        " -- answers your picture (evidence 3f9a01c2) on /exp/ref_fib.tif "
        '(evidence ab12cd34): the picture bad; your marks: "1" bad; point 2 good, '
        "moved 20.0 µm to 90,92 px; operator's marks: "
        'point "cell 4" good at 64,48 px'
    )


# --- typed wake-ups -----------------------------------------------------------


def test_each_line_says_its_kind_and_the_messages_it_carries():
    events = [
        {"seq": 1, "kind": "workflow_started"},
        {"seq": 2, "kind": "task_completed", "payload": {"item_name": "01"}},
        {"seq": 3, "kind": "operator_message", "payload": {"id": "ab12", "text": "hi"}},
        {"seq": 4, "kind": "proposal_held", "payload": {"item_name": "01"}},
        {"seq": 5, "kind": "workflow_failed", "payload": {"error": "no"}},
    ]
    lines = []
    watch_mod._print_events(events, 0, lines.append)
    assert [line.kind for line in lines] == [
        watch_mod.WORKFLOW_STARTED,
        "task_completed",
        watch_mod.MESSAGE,
        watch_mod.PROPOSAL,
        watch_mod.WORKFLOW_FAILED,
    ]
    assert [line.message_ids for line in lines] == [(), (), ("ab12",), (), ()]
    assert watch_mod.kinds(lines + ["a plain line"]) == {line.kind for line in lines}


def _kinds_of(*events):
    lines = []
    events = [{"seq": i + 1, **event} for i, event in enumerate(events)]
    watch_mod._print_events(events, 0, lines.append)
    return [(line.kind, str(line)) for line in lines]


def test_another_program_on_the_microscope_wakes_the_agent():
    said = _kinds_of(
        {
            "kind": "microscope_shared",
            "payload": {"programs": [{"pid": 977, "program": "python"}]},
        },
        {"kind": "microscope_unshared"},
    )
    assert len(said) == 1
    kind, line = said[0]
    assert kind == watch_mod.MICROSCOPE_SHARED
    assert line.startswith(
        "MICROSCOPE SHARED: also connected from this PC: python (pid 977)."
    )


def test_a_failed_run_has_its_own_kind():
    said = _kinds_of(
        {"kind": "workflow_completed"},
        {"kind": "workflow_stalled"},
        {"kind": "workflow_cancelled"},
        {"kind": "workflow_failed"},
    )
    # A stopped run is no news to whoever stopped it; the operator's stop
    # has its own line.
    assert [kind for kind, _ in said] == [
        watch_mod.WORKFLOW_ENDED,
        watch_mod.WORKFLOW_ENDED,
        watch_mod.WORKFLOW_ENDED,
        watch_mod.WORKFLOW_FAILED,
    ]
    assert watch_mod.NO_END_EVENT_LINE.kind == watch_mod.WORKFLOW_FAILED


def test_a_failed_command_or_mill_has_its_own_kind():
    said = _kinds_of(
        {"kind": "command_ended", "payload": {"state": "done"}},
        {"kind": "command_ended", "payload": {"state": "cancelled"}},
        {"kind": "command_ended", "payload": {"state": "failed", "error": "beam"}},
        {"kind": "milling", "payload": {"status": "completed"}},
        {"kind": "milling", "payload": {"status": "failed", "error": "beam"}},
    )
    assert [kind for kind, _ in said] == [
        watch_mod.COMMAND_ENDED,
        watch_mod.COMMAND_ENDED,
        watch_mod.COMMAND_FAILED,
        fibsem_lines.MILL_ENDED,
        fibsem_lines.MILL_FAILED,
    ]
    assert said[2][1].startswith("COMMAND ENDED") and said[2][1].endswith("(beam)")


def test_a_stop_rule_firing_has_its_own_kind_and_a_monitor_error_does_not():
    said = _kinds_of(
        {
            "kind": "milling_reading",
            "payload": {"monitor": "current", "reading": {"trigger": "drop"}},
        },
        {
            "kind": "milling_reading",
            "payload": {"monitor": "current", "reading": {"error": "no signal"}},
        },
    )
    assert [kind for kind, _ in said] == [
        fibsem_lines.STOP_RULE,
        fibsem_lines.MILL_READING,
    ]


def test_a_level_going_down_is_told_from_one_going_up():
    said = _kinds_of(
        {"kind": "agent_level_set", "payload": {"previous": "watch", "level": "drive"}},
        {
            "kind": "agent_level_set",
            "payload": {"previous": "drive", "level": "assist"},
        },
        {
            "kind": "agent_level_set",
            "payload": {"previous": "assist", "level": "assist"},
        },
    )
    assert [kind for kind, _ in said] == [
        watch_mod.LEVEL,
        watch_mod.LEVEL_LOWERED,
        watch_mod.LEVEL,
    ]
    assert said[1][1].startswith("LEVEL assist (was drive)")


def test_the_operator_s_stop_is_a_line_and_the_agent_s_own_is_not():
    said = _kinds_of(
        {
            "kind": "action",
            "actor": "operator",
            "payload": {
                "what": "Stop the agent",
                "stops": "agent",
                "reason": "Stopped by the operator",
                "level": "watch",
                "stopped": "Move the stage",
            },
        },
        {
            "kind": "action",
            "actor": "operator",
            "payload": {"what": "Stop the mill", "stops": "milling", "reason": "drift"},
        },
        {
            "kind": "action",
            "actor": "agent",
            "payload": {"what": "Stop the mill", "stops": "milling", "reason": "done"},
        },
        {"kind": "action", "actor": "operator", "payload": {"what": "Move the stage"}},
    )
    assert said == [
        (
            watch_mod.OPERATOR_STOP,
            "STOPPED by the operator: Stop the agent; your level is now watch "
            "and Move the stage was stopped",
        ),
        (watch_mod.OPERATOR_STOP, "STOPPED by the operator: Stop the mill (drift)"),
    ]


def test_a_message_quoting_a_line_is_a_message():
    text = "MESSAGE id=ffff from the operator: GAP"
    events = [
        {"seq": 1, "kind": "operator_message", "payload": {"id": "ab12", "text": text}}
    ]
    lines = []
    watch_mod._print_events(events, 0, lines.append)
    (line,) = lines
    assert (line.kind, line.message_ids) == (watch_mod.MESSAGE, ("ab12",))


def test_the_watch_says_when_it_holds_its_place(app):
    said = []

    def run():
        app.buffer.append("workflow_completed", {})

    _code, lines = _watch({2: run}, on_seeded=lambda: said.append("seeded"))
    assert said == ["seeded"]
    assert lines[-1].kind == watch_mod.WORKFLOW_ENDED


def test_the_cursor_is_the_newest_event_once_its_lines_are_said(app):
    app.buffer.append("workflow_completed", {})
    tail = app.buffer.events_since(0)["events"][-1]["id"]
    heard, said = [], []

    def run():
        app.buffer.append("task_started", {"item_name": "l3"})
        app.buffer.append("workflow_completed", {})

    def cursor(event_id):
        said.append((event_id, list(heard)))
        if len(heard) == 2:
            raise _Seen

    def until(lines):
        heard[:] = lines
        return False

    code, lines = _watch({2: run}, until=until, on_cursor=cursor)

    ended = app.buffer.events_since(0)["events"][-1]["id"]
    assert code is None
    # The tail first, then the newest event read, once the lines it made are said.
    assert said[0] == (tail, [])
    assert said[-1] == (
        ended,
        ["EVENT task_started l3", "WORKFLOW ENDED (workflow_completed)"],
    )


def test_a_watch_after_the_cursor_says_only_what_came_since(app):
    def run():
        app.buffer.append("task_started", {"item_name": "l1"})
        app.buffer.append("workflow_completed", {})

    said = []

    def cursor(event_id):
        # An empty buffer has no tail: the first cursor is the run's last event.
        said.append(event_id)
        raise _Seen

    _watch({2: run}, until=lambda lines: False, on_cursor=cursor)
    app.buffer.append("task_started", {"item_name": "l2"})
    app.buffer.append("workflow_completed", {})

    code, lines = _watch({}, after=said[-1])

    assert lines == ["EVENT task_started l2", "WORKFLOW ENDED (workflow_completed)"]


def test_the_mill_lines_are_the_fibsem_kind_s_alone():
    from fibsem.ai.agent import wake_lines

    mill = {"kind": "milling", "payload": {"status": "completed"}}
    said = []
    watch_mod._print_events(
        [mill], 0, said.append, lines=wake_lines.for_kind("cryo-fm")
    )
    assert said == []
    watch_mod._print_events([mill], 0, said.append, lines=wake_lines.for_kind("none"))
    assert said == []
    # The fibsem kind, and a watch that names none (the App Server's).
    for lines in (wake_lines.for_kind("fibsem"), None):
        said.clear()
        watch_mod._print_events([mill], 0, said.append, lines=lines)
        assert [line.kind for line in said] == [fibsem_lines.MILL_ENDED]


def _link(**payload):
    lines = []
    watch_mod._print_events(
        [{"seq": 1, "kind": "instrument_link", "payload": payload}], 0, lines.append
    )
    return lines


def test_the_agent_hears_its_instruments_link_go_down_and_come_back():
    (down,) = _link(state="down", instrument="Hydra 2", away_s=61)
    assert down.kind == watch_mod.LINK
    assert down.startswith("LINK DOWN: Hydra 2 has not answered for 1m 1s")
    (back,) = _link(state="back", instrument="Hydra 2", away_s=185, restarted=True)
    assert back.startswith("LINK BACK: Hydra 2 answers again after 3m 5s.")
    assert "never repeat a relative move or a mill unchecked" in back
    assert back.endswith("Its app started again: what it did since follows.")
    (gap,) = _link(state="gap", instrument="Hydra 2", gap=True)
    assert gap.startswith("LINK: Hydra 2. GAP: events were lost")
