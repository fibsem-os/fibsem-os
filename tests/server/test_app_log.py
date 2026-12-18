"""The session log over the App Server: windows, levels, caps, and the
route and tool that serve it."""

import asyncio
import json
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

from fibsem.server import log_tail
from tests.run_state import stub_session

T0 = datetime(2026, 10, 12, 9, 0, 0)


def _line(time, level, message, exc=None):
    """One line of the JSON log (`fibsem.util.log_fields`)."""
    line = {
        "ts": time.isoformat(timespec="milliseconds") + "+11:00",
        "level": level,
        "logger": "root",
        "func": "run",
        "line": 10,
        "msg": message,
    }
    if exc:
        line["exc"] = exc
    return json.dumps(line) + "\n"


def _write_log(path, lines):
    path.write_bytes("".join(lines).encode("utf-8"))
    return path


def _a_long_log(path, count=20000):
    """One record a second from T0; every 1000th an ERROR with a traceback."""
    lines = []
    for i in range(count):
        time = T0 + timedelta(seconds=i)
        if i % 1000 == 999:
            trace = (
                f'Traceback (most recent call last):\n  File "x.py", line {i}, in run'
            )
            lines.append(_line(time, "ERROR", f"failed {i}", exc=trace))
        else:
            lines.append(_line(time, "INFO", f"step {i} " + "x" * 80))
    return _write_log(path, lines)


def test_the_tail_is_the_latest_records(tmp_path):
    log = _a_long_log(tmp_path / "logfile.jsonl")
    out = log_tail.read_json_log(log, lines=3)
    assert out["records"][-1]["time"] == (T0 + timedelta(seconds=19999)).isoformat()
    assert len(out["records"]) == 3
    assert out["truncated"] is True


def test_the_tail_reads_only_the_end_of_a_long_log(tmp_path, monkeypatch):
    monkeypatch.setattr(log_tail, "TAIL_BYTES", 50_000)
    log = _a_long_log(tmp_path / "logfile.jsonl")
    out = log_tail.read_json_log(log, lines=2000)
    # about 250 records fit in 50 kB; the read says where it started
    assert 150 < len(out["records"]) < 400
    assert out["read_from"] == out["records"][0]["time"]
    assert out["truncated"] is False


def test_older_until_pages_back_through_the_whole_log(tmp_path, monkeypatch):
    monkeypatch.setattr(log_tail, "TAIL_BYTES", 50_000)
    log = _a_long_log(tmp_path / "logfile.jsonl", count=3000)
    seen, until, reads = set(), None, 0
    while True:
        out = log_tail.read_json_log(log, until=until, lines=400)
        seen.update(r["time"] for r in out["records"])
        reads += 1
        if "older_until" not in out:
            break
        assert out["older_until"] == out["records"][0]["time"]
        until = datetime.fromisoformat(out["older_until"])
    # every record, a page at a time, the first page the tail
    assert len(seen) == 3000
    assert 8 <= reads <= 20


def test_a_read_from_the_start_of_the_file_has_no_older_page(tmp_path):
    log = _a_long_log(tmp_path / "logfile.jsonl", count=50)
    assert "older_until" not in log_tail.read_json_log(log)
    since = T0 + timedelta(seconds=10)
    # within an asked window, a cut answer pages back toward its start
    out = log_tail.read_json_log(log, since=since, lines=5)
    assert out["older_until"] == out["records"][0]["time"]


def test_a_window_deep_in_the_file(tmp_path):
    log = _a_long_log(tmp_path / "logfile.jsonl")
    since, until = T0 + timedelta(seconds=5000), T0 + timedelta(seconds=5009)
    out = log_tail.read_json_log(log, since=since, until=until, lines=2000)
    times = [r["time"] for r in out["records"]]
    assert times[0] == since.isoformat()
    assert times[-1] == until.isoformat()
    assert len(times) == 10


def test_level_keeps_errors_with_their_tracebacks(tmp_path):
    log = _a_long_log(tmp_path / "logfile.jsonl")
    out = log_tail.read_json_log(
        log,
        since=T0 + timedelta(seconds=2990),
        until=T0 + timedelta(seconds=3010),
        level="WARNING",
    )
    assert len(out["records"]) == 1
    record = out["records"][0]
    assert record["level"] == "ERROR"
    assert record["text"].splitlines() == [
        "root — run:10 — failed 2999",
        "Traceback (most recent call last):",
        '  File "x.py", line 2999, in run',
    ]


def test_the_answer_is_capped_in_bytes(tmp_path, monkeypatch):
    monkeypatch.setattr(log_tail, "MAX_TEXT_BYTES", 2000)
    monkeypatch.setattr(log_tail, "MAX_RECORD_CHARS", 500)
    log = _write_log(
        tmp_path / "logfile.jsonl",
        [_line(T0 + timedelta(seconds=i), "INFO", "y" * 1000) for i in range(10)],
    )
    out = log_tail.read_json_log(log, lines=10)
    assert out["truncated"] is True
    assert sum(len(r["text"]) for r in out["records"]) <= 2000
    assert out["records"][-1]["text"].endswith("…[cut]")
    # the latest are kept
    assert out["records"][-1]["time"] == (T0 + timedelta(seconds=9)).isoformat()


def _write_events(folder, records):
    with open(folder / "events.jsonl", "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")


def _event(kind, seconds, task_id="run-1"):
    time = T0 + timedelta(seconds=seconds)
    return {"t": time.isoformat() + "+10:00", "kind": kind, "task": {"id": task_id}}


def test_a_runs_window_comes_from_the_event_record(tmp_path):
    _write_events(
        tmp_path,
        [
            _event("task_started", 10),
            _event("task_started", 12, task_id="other"),
            _event("task_failed", 40),
        ],
    )
    start, end = log_tail.run_window(tmp_path, "run-1")
    # wall clock: the offset is dropped, not converted
    assert start == T0 + timedelta(seconds=10) - log_tail.RUN_MARGIN
    assert end == T0 + timedelta(seconds=40) + log_tail.RUN_MARGIN
    assert log_tail.run_window(tmp_path, "missing") is None


def test_a_run_still_going_has_an_open_end(tmp_path):
    _write_events(tmp_path, [_event("task_started", 10)])
    assert log_tail.run_window(tmp_path, "run-1")[1] is None


# --- over HTTP and MCP ---------------------------------------------------------

TOKEN = "test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


@pytest.fixture
def host(tmp_path):
    host = stub_session()
    # the log route reads only the experiment's folder
    host.experiment = SimpleNamespace(path=tmp_path)
    _a_long_log(tmp_path / "logfile.jsonl", count=3000)
    _write_events(tmp_path, [_event("task_started", 2995), _event("task_failed", 2999)])
    return host


@pytest.fixture
def client(microscope, host):
    from fastapi.testclient import TestClient

    from fibsem.applications.autolamella.server import AutoLamellaAppContext
    from fibsem.server import AuthConfig, build_server

    app = build_server(
        microscope,
        app_context=AutoLamellaAppContext(host),
        auth=AuthConfig(token=TOKEN),
    )
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client


def test_a_failed_runs_errors_over_http(client):
    body = client.get(
        "/app/log", params={"task_id": "run-1", "level": "warning"}, headers=AUTH
    ).json()
    assert [r["text"].splitlines()[0][-11:] for r in body["records"]] == ["failed 2999"]
    assert body["since"] == (T0 + timedelta(seconds=2990)).isoformat()


def test_a_runs_log_defaults_to_info(client, host):
    # At DEBUG a run's window is mostly noise, and the cap keeps
    # its end. Given a level, the agent gets what it asked for.
    log = host.experiment.path / "logfile.jsonl"
    with open(log, "a", encoding="utf-8") as f:
        f.write(_line(T0 + timedelta(seconds=2996), "DEBUG", "noise"))
    get = lambda **q: client.get("/app/log", params=q, headers=AUTH).json()  # noqa: E731

    body = get(task_id="run-1")
    assert body["level"] == "INFO"
    assert not [r for r in body["records"] if r["level"] == "DEBUG"]
    debug = get(task_id="run-1", level="debug")
    assert debug["level"] == "DEBUG"
    assert [r for r in debug["records"] if r["level"] == "DEBUG"]


def test_refusals_over_http(client):
    get = lambda **q: client.get("/app/log", params=q, headers=AUTH)  # noqa: E731
    assert get(task_id="missing").status_code == 404
    assert get(level="LOUD").json()["detail"]["levels"][0] == "DEBUG"
    assert get(since="yesterday").status_code == 422
    assert get(task_id="run-1", since=T0.isoformat()).status_code == 422
    assert client.get("/app/log").status_code == 401


def test_no_experiment_is_refused(client, host):
    host.experiment = None
    answer = client.get("/app/log", headers=AUTH)
    assert answer.status_code == 409
    assert answer.json()["detail"]["error_type"] == "no_experiment"


def test_the_tool_passes_the_window(client):
    pytest.importorskip("mcp")
    from fibsem.ai.agent.mcp.server import build_mcp_server

    client.headers["Authorization"] = f"Bearer {TOKEN}"
    mcp_server = build_mcp_server(client, client.get("/capabilities").json())
    since = (T0 + timedelta(seconds=100)).isoformat() + "+10:00"
    result = asyncio.run(
        mcp_server.call_tool("app_get_log", {"since": since, "lines": 2})
    )
    if isinstance(result, tuple):
        result = result[0]
    text = "".join(c.text for c in getattr(result, "content", result))
    body = json.loads(text)
    assert body["since"] == (T0 + timedelta(seconds=100)).isoformat()
    assert len(body["records"]) == 2


# ── the JSON log: lines kept by who or what caused them ───────────────────────


def _json_line(seconds, msg, level="INFO", logger="fibsem.somewhere", **fields):
    time = T0 + timedelta(seconds=seconds)
    line = {
        "ts": time.isoformat(timespec="milliseconds") + "+11:00",
        "level": level,
        "logger": logger,
        "func": "run",
        "line": 10,
        "msg": msg,
        **fields,
    }
    return json.dumps(line) + "\n"


def _write_json_log(path):
    worker = {"name": "fibsem-worker", "id": "w1"}
    lamella = {"id": "L1", "name": "01-lamella"}
    lines = [
        _json_line(0, "connected"),
        _json_line(1, "moving", actor="agent", call_id="tu_1", agent=worker),
        _json_line(
            2,
            "pattern drawn",
            logger="fibsem.milling.base",
            actor="task",
            item=lamella,
            task={"id": "T1", "name": "Mill Rough"},
        ),
        _json_line(3, "half a line", level="INFO")[:30] + "\n",  # cut short
        _json_line(
            4,
            "Milling failed",
            level="ERROR",
            logger="fibsem.milling",
            actor="agent",
            call_id="tu_2",
            agent={"name": "autolamella-verifier"},
            exc="Traceback ...\nRuntimeError: Beam Blanked",
        ),
        _json_line(5, "not milling", logger="fibsem.millingtools"),
    ]
    path.write_text("".join(lines), encoding="utf-8")
    return path


def _msgs(out):
    return [r["text"].split(" — ")[-1].splitlines()[0] for r in out["records"]]


@pytest.mark.parametrize(
    "keep, expected",
    [
        (log_tail.LogFilter(call_id="tu_1"), ["moving"]),
        (log_tail.LogFilter(agent="fibsem-worker"), ["moving"]),
        (log_tail.LogFilter(agent="w1"), ["moving"]),
        (log_tail.LogFilter(actor="agent"), ["moving", "Milling failed"]),
        (log_tail.LogFilter(actor="none"), ["connected", "not milling"]),
        (log_tail.LogFilter(item="01-lamella"), ["pattern drawn"]),
        (log_tail.LogFilter(item="L1"), ["pattern drawn"]),
        # A module and those under it; not one that only starts the same.
        (
            log_tail.LogFilter(logger="fibsem.milling"),
            ["pattern drawn", "Milling failed"],
        ),
        # The traceback is searched too, in any case.
        (log_tail.LogFilter(match="beam blanked"), ["Milling failed"]),
        (log_tail.LogFilter(actor="agent", match="moving"), ["moving"]),
    ],
)
def test_the_json_log_keeps_the_lines_asked_for(tmp_path, keep, expected):
    log = _write_json_log(tmp_path / "logfile.jsonl")
    assert _msgs(log_tail.read_json_log(log, keep=keep)) == expected


def test_a_json_record_reads_as_text_and_says_who(tmp_path):
    log = _write_json_log(tmp_path / "logfile.jsonl")
    (record,) = log_tail.read_json_log(log, keep=log_tail.LogFilter(call_id="tu_2"))[
        "records"
    ]
    assert record["text"].splitlines()[0] == "fibsem.milling — run:10 — Milling failed"
    assert record["text"].splitlines()[-1] == "RuntimeError: Beam Blanked"
    # The instrument's wall clock: the offset is dropped.
    assert record["time"] == (T0 + timedelta(seconds=4)).isoformat()
    assert (record["call_id"], record["actor"], record["agent"]) == (
        "tu_2",
        "agent",
        "autolamella-verifier",
    )


def test_a_json_window_and_level(tmp_path):
    log = _write_json_log(tmp_path / "logfile.jsonl")
    out = log_tail.read_json_log(
        log,
        since=T0 + timedelta(seconds=1),
        until=T0 + timedelta(seconds=4),
        level="ERROR",
        keep=log_tail.LogFilter(actor="agent"),
    )
    assert _msgs(out) == ["Milling failed"]


def test_a_json_window_deep_in_a_long_file(tmp_path):
    lines = [
        _json_line(i, f"step {i} " + "x" * 80, actor="agent", call_id=f"tu_{i}")
        for i in range(20000)
    ]
    log = tmp_path / "logfile.jsonl"
    log.write_text("".join(lines), encoding="utf-8")
    out = log_tail.read_json_log(
        log,
        since=T0 + timedelta(seconds=15000),
        until=T0 + timedelta(seconds=15002),
        keep=log_tail.LogFilter(actor="agent"),
    )
    assert [r["call_id"] for r in out["records"]] == [
        "tu_15000",
        "tu_15001",
        "tu_15002",
    ]
    # Bisected: it did not read from the start.
    assert out["read_from"] > (T0 + timedelta(seconds=14000)).isoformat()


def test_filters_over_http_read_the_json_log(client, host):
    _write_json_log(host.experiment.path / "logfile.jsonl")
    get = lambda **q: client.get("/app/log", params=q, headers=AUTH)  # noqa: E731

    body = get(call_id="tu_2").json()
    assert [r["agent"] for r in body["records"]] == ["autolamella-verifier"]
    # A line nobody marked carries no empty fields.
    plain = get(lines=1).json()["records"][0]
    assert set(plain) == {"time", "level", "text"}
    # A run's window narrows a filter too.
    assert get(task_id="run-1", match="milling").json()["records"] == []


def test_an_experiment_with_no_log_has_no_records(client, host):
    (host.experiment.path / "logfile.jsonl").unlink()
    for params in ({}, {"agent": "fibsem-worker"}):
        answer = client.get("/app/log", params=params, headers=AUTH)
        assert answer.status_code == 200
        assert answer.json()["records"] == []
