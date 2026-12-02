"""Quiet reads of the event record: ``/app/events`` filters, its one-line form,
one event by id, and the transcript nudge that never reaches a file."""

import json
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from fibsem.applications.autolamella.server import AutoLamellaAppContext
from fibsem.server import AuthConfig, build_server
from fibsem.workflows.events import EventBuffer
from fibsem.workflows.events.query import EventFilter, FilterRefused, select
from fibsem.workflows.events.recording import EventFileWriter, read_event
from tests.server.test_app_router import AUTH, TOKEN, host  # noqa: F401 - fixture


@pytest.fixture
def event_buffer():
    return EventBuffer()


@pytest.fixture
def client(microscope, host, event_buffer):  # noqa: F811 - host is the fixture
    app = build_server(
        microscope,
        app_context=AutoLamellaAppContext(host, event_buffer=event_buffer),
        auth=AuthConfig(token=TOKEN),
    )
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client


def _get(client, **params):
    response = client.get("/app/events", params=params, headers=AUTH)
    assert response.status_code == 200, response.text
    return response.json()


def _a_run(buffer):
    buffer.append("task_started", {"task_name": "Mill", "item_name": "01-a"})
    buffer.append("stage_position_changed", {"position": {"x": 0.0}})
    buffer.append("note", {"text": "looks fine"}, actor="agent")
    buffer.append("fib_acquisition", {"shape": [10, 10]})
    buffer.append("proposal_asked", {"proposal_id": "p1"}, actor="task")
    buffer.append("task_completed", {"task_name": "Mill", "item_name": "02-b"})


def test_a_filter_keeps_what_was_asked_for():
    records = [
        {"kind": "task_started", "actor": "task", "payload": {"item_name": "01-a"}},
        {"kind": "fib_acquisition", "actor": "task", "payload": {}},
        {"kind": "note", "actor": "agent", "payload": {}},
        {"kind": "proposal_asked", "actor": "task", "item": {"name": "02-b"}},
    ]
    quiet = EventFilter.of(include_live=False, exclude_actor="agent")
    assert [r["kind"] for r in select(records, quiet)[0]] == [
        "task_started",
        "proposal_asked",
    ]
    by_group = EventFilter.of(groups=["proposals"])
    assert [r["kind"] for r in select(records, by_group)[0]] == ["proposal_asked"]
    # A live kind asked for by name comes through though live is left out.
    named = EventFilter.of(kinds=["fib_acquisition"], include_live=False)
    assert [r["kind"] for r in select(records, named)[0]] == ["fib_acquisition"]
    # An item by the payload's name or the stamped one.
    assert len(select(records, EventFilter.of(item="01-a"))[0]) == 1
    assert len(select(records, EventFilter.of(item="02-b"))[0]) == 1
    # The newest, and how many the limit left out.
    kept, cut = select(records, EventFilter(), limit=1)
    assert kept == records[-1:] and cut == 3
    with pytest.raises(FilterRefused):
        EventFilter.of(groups=["nonsense"])


def test_the_route_filters_and_answers_lines(client, event_buffer):
    _a_run(event_buffer)
    everything = _get(client)
    assert len(everything["events"]) == 6
    quiet = _get(client, include_live="false", exclude_actor="agent")
    assert [e["kind"] for e in quiet["events"]] == [
        "task_started",
        "proposal_asked",
        "task_completed",
    ]
    # The cursor still moves past what was left out.
    assert quiet["latest_seq"] == 6
    lines = _get(client, include_live="false", format="lines", limit=2)
    assert lines["events"] == [] and lines["cut"] == 2
    assert len(lines["lines"]) == 2
    assert lines["lines"][-1].startswith(f"{event_buffer.stream}-6 ")
    item = _get(client, item="02-b")
    assert [e["kind"] for e in item["events"]] == ["task_completed"]


def test_a_bad_filter_is_refused(client):
    for params in ({"groups": "nonsense"}, {"format": "xml"}, {"limit": 0}):
        response = client.get("/app/events", params=params, headers=AUTH)
        assert response.status_code == 422, params


def test_a_filtered_poll_waits_for_what_it_wants(client, event_buffer):
    """A frame doesn't answer a poll that left live progress out: it waits on
    for the task's end."""

    def later():
        time.sleep(0.2)
        event_buffer.append("fib_acquisition", {"shape": [1, 1]})
        time.sleep(0.2)
        event_buffer.append("task_completed", {"task_name": "Mill"})

    threading.Thread(target=later, daemon=True).start()
    started = time.monotonic()
    body = _get(client, since=0, timeout=5, include_live="false")
    assert [e["kind"] for e in body["events"]] == ["task_completed"]
    assert body["latest_seq"] == 2
    assert time.monotonic() - started < 4


def test_a_filtered_poll_with_nothing_wanted_ends_at_its_timeout(client, event_buffer):
    event_buffer.append("fib_acquisition", {"shape": [1, 1]})
    started = time.monotonic()
    body = _get(client, since=0, timeout=0.5, include_live="false")
    assert body["events"] == [] and body["latest_seq"] == 1
    assert 0.4 < time.monotonic() - started < 3


def test_one_event_by_id_held_or_from_the_file(client, event_buffer, host):  # noqa: F811
    _a_run(event_buffer)
    wanted = f"{event_buffer.stream}-5"
    got = client.get(f"/app/events/record/{wanted}", headers=AUTH)
    assert got.status_code == 200
    assert got.json()["event"]["kind"] == "proposal_asked"
    # Not held any more: read from the experiment's record.
    record = {"id": "old-3", "seq": 3, "kind": "note", "payload": {"id": "old-3x"}}
    path = Path(host.experiment.path) / "events.jsonl"
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    old = client.get("/app/events/record/old-3", headers=AUTH)
    assert old.status_code == 200 and old.json()["event"]["seq"] == 3
    missing = client.get("/app/events/record/nope-1", headers=AUTH)
    assert missing.status_code == 404


def test_read_event_skips_a_payload_that_has_the_same_id(tmp_path):
    path = tmp_path / "events.jsonl"
    lines = [
        {"id": "s-1", "kind": "note", "payload": {"reply_to": {"id": "s-2"}}},
        {"id": "s-2", "kind": "note", "payload": {}},
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in lines), encoding="utf-8")
    assert read_event([path], "s-2") == lines[1]
    assert read_event([path], "s-3") is None


def test_the_transcript_nudge_keeps_only_its_newest_and_no_file_gets_it(tmp_path):
    buffer = EventBuffer()
    writer = EventFileWriter()
    path = tmp_path / "events.jsonl"
    writer.set_path(path)
    buffer.subscribe(writer.write)
    buffer.append("task_started", {"task_name": "Mill"})
    for kept in range(5):
        buffer.append("agent_transcript", {"session_id": "s1", "kept": kept})
    buffer.append("task_completed", {"task_name": "Mill"})
    writer.close()
    held = buffer.events_since(0)["events"]
    assert [e["kind"] for e in held] == [
        "task_started",
        "agent_transcript",
        "task_completed",
    ]
    assert held[1]["payload"]["kept"] == 4
    # A reader past the last nudge still sees there was news.
    assert buffer.events_since(5)["events"][0]["kind"] == "agent_transcript"
    written = [json.loads(line)["kind"] for line in path.read_text().splitlines()]
    assert written == ["task_started", "task_completed"]


def test_a_full_buffer_drops_live_progress_first():
    buffer = EventBuffer(maxlen=4)
    buffer.append("proposal_asked", {"proposal_id": "p1"})
    for n in range(5):
        buffer.append("fib_acquisition", {"n": n})
    buffer.append("stage_position_changed", {"position": {"x": 0.0}})
    held = buffer.events_since(0)["events"]
    # The proposal stays, and the newest of each live kind.
    assert [e["kind"] for e in held] == [
        "proposal_asked",
        "fib_acquisition",
        "fib_acquisition",
        "stage_position_changed",
    ]
    assert [e["payload"].get("n") for e in held[1:3]] == [3, 4]
    # Then the last of each live kind, before any of the record.
    for n in range(3):
        buffer.append("note", {"text": str(n)})
    kinds = [e["kind"] for e in buffer.events_since(0)["events"]]
    assert kinds == ["proposal_asked", "note", "note", "note"]
    # With nothing live left, the oldest goes.
    buffer.append("note", {"text": "3"})
    assert buffer.events_since(0)["events"][0]["kind"] == "note"


def _a_proposal(item, task, pid):
    names = {"item_name": item, "task_name": task}
    asked = {"item": {"name": item}, "task": task, "proposal_id": pid}
    return [
        {"kind": "proposal_held", "payload": names},
        {"kind": "proposal_asked", "payload": asked},
        {"kind": "proposal_released", "payload": names},
        {"kind": "proposal_decided", "payload": asked},
    ]


def test_folded_a_proposal_reads_as_asked_and_decided():
    records = _a_proposal("01-a", "Setup", "p1") + _a_proposal("02-b", "Setup", "p2")
    folded = select(records, EventFilter.of(fold=True))[0]
    assert [r["kind"] for r in folded] == [
        "proposal_asked",
        "proposal_decided",
    ] * 2
    # A hold still waiting, and a release with no decision, stay.
    waiting = _a_proposal("03-c", "Setup", "p3")
    alone = [waiting[0], waiting[2]]
    assert select(alone, EventFilter.of(fold=True))[0] == alone
    # Unfolded, all four.
    assert len(select(records, EventFilter())[0]) == 8


def test_the_route_folds_when_asked(client, event_buffer):
    for record in _a_proposal("01-a", "Setup", "p1"):
        event_buffer.append(record["kind"], record["payload"], actor="task")
    assert len(_get(client)["events"]) == 4
    folded = _get(client, fold="true")
    assert [e["kind"] for e in folded["events"]] == [
        "proposal_asked",
        "proposal_decided",
    ]
