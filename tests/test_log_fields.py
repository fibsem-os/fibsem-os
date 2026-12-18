"""The JSON logs: the fields each line carries, where they come from, and the
lines read as text."""

import json
import logging
import subprocess
import sys

import pytest

from fibsem import utils
from fibsem.acting import AGENT, acting, tagged
from fibsem.util import app_log, log_fields


@pytest.fixture
def clean(monkeypatch):
    monkeypatch.setattr(log_fields, "_static", {})
    monkeypatch.setattr(log_fields, "_providers", {})
    root = logging.getLogger()
    before, level = list(root.handlers), root.level
    yield
    for handler in list(root.handlers):
        if handler not in before:
            root.removeHandler(handler)
            handler.close()
    root.handlers[:] = before
    root.setLevel(level)


def _lines(path):
    for handler in logging.getLogger().handlers:
        handler.flush()
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def _record(message="hello", exc_info=None):
    return logging.LogRecord(
        "fibsem.somewhere", logging.INFO, __file__, 10, message, (), exc_info
    )


def test_a_line_names_the_actor_and_call_it_was_written_for(clean):
    with acting(AGENT), tagged("toolu_1"):
        inside = log_fields.fields_of(_record())
    outside = log_fields.fields_of(_record())

    assert inside["actor"] == "agent"
    assert inside["call_id"] == "toolu_1"
    assert "actor" not in outside and "call_id" not in outside
    assert outside["msg"] == "hello"
    assert outside["logger"] == "fibsem.somewhere"
    assert outside["pid"] and "host" in outside and outside["ts"].count(":") >= 2


def test_set_fields_are_on_every_line_and_none_removes_one(clean):
    log_fields.set_fields(program="fibsem-test", session="s1")
    assert log_fields.fields_of(_record())["program"] == "fibsem-test"

    log_fields.set_fields(session=None)
    assert "session" not in log_fields.fields_of(_record())


def test_a_provider_adds_its_fields_and_one_that_fails_costs_nothing(clean):
    def broken():
        raise RuntimeError("no")

    log_fields.provide("broken", broken)
    log_fields.provide("item", lambda: {"item": {"id": "1", "name": "Lamella-01"}})
    log_fields.provide("nothing", lambda: None)

    fields = log_fields.fields_of(_record())

    assert fields["item"] == {"id": "1", "name": "Lamella-01"}
    assert fields["msg"] == "hello"


def test_withdraw_leaves_a_newer_provider_in_place(clean):
    def old():
        return {"where": "old"}

    def new():
        return {"where": "new"}

    log_fields.provide("where", old)
    log_fields.provide("where", new)
    log_fields.withdraw("where", old)
    assert log_fields.fields_of(_record())["where"] == "new"

    log_fields.withdraw("where", new)
    assert "where" not in log_fields.fields_of(_record())


def test_a_traceback_goes_under_exc(clean):
    try:
        raise ValueError("bad")
    except ValueError:
        record = _record("failed", sys.exc_info())

    line = json.loads(log_fields.JsonFormatter().format(record))

    assert "ValueError: bad" in line["exc"]
    assert line["msg"] == "failed"


def test_the_experiment_log_is_json_and_reads_as_text(clean, tmp_path, monkeypatch):
    monkeypatch.setattr(app_log, "_handler", None)
    logfile = utils.configure_logging(path=tmp_path)
    with acting(AGENT), tagged("toolu_2"):
        logging.getLogger("fibsem.somewhere").info("moved the stage")

    (line,) = [
        line for line in _lines(tmp_path / "logfile.jsonl") if "stage" in line["msg"]
    ]
    text = list(log_fields.text_lines(logfile))

    assert line["msg"] == "moved the stage" and line["call_id"] == "toolu_2"
    assert logfile.endswith("logfile.jsonl")
    assert not (tmp_path / "logfile.log").exists()
    assert any(
        " — INFO — fibsem.somewhere — " in t and t.endswith(" — moved the stage")
        for t in text
    )


def test_a_line_reads_as_text_with_its_traceback_and_a_cut_line_as_it_is(
    tmp_path, capsys
):
    path = tmp_path / "logfile.jsonl"
    whole = {
        "ts": "2026-12-15T10:00:00.000+11:00",
        "level": "ERROR",
        "logger": "fibsem.milling",
        "func": "run",
        "line": 12,
        "msg": "milling failed",
        "exc": "Traceback ...\nValueError: bad",
    }
    path.write_text(json.dumps(whole) + '\n{"ts": "2026-12', encoding="utf-8")

    assert log_fields.main([str(path)]) == 0

    assert capsys.readouterr().out.splitlines() == [
        "2026-12-15T10:00:00.000+11:00 — ERROR — fibsem.milling — run:12 — milling failed",
        "Traceback ...",
        "ValueError: bad",
        '{"ts": "2026-12',
    ]


def test_the_program_log_is_named_by_program(clean, tmp_path, monkeypatch):
    monkeypatch.setattr(app_log.cfg, "LOG_PATH", str(tmp_path))
    monkeypatch.setattr(app_log, "_handler", None)
    path = app_log.start("fibsem-test")
    logging.getLogger("fibsem.somewhere").info("connecting")

    (line,) = [line for line in _lines(path) if line["msg"] == "connecting"]
    assert path.name == "fibsem-test.jsonl"
    assert line["program"] == "fibsem-test"


def test_a_large_file_is_kept_as_the_older_one(tmp_path):
    path = tmp_path / "logfile.jsonl"
    path.write_text('{"msg": "last run"}\n', encoding="utf-8")

    log_fields.roll_over(path, max_bytes=5)

    assert not path.exists()
    assert "last run" in (tmp_path / "logfile.1.jsonl").read_text("utf-8")


def test_a_closed_log_stays_closed_unless_it_reopens(tmp_path):
    # A thread part way through sending a record to a handler as it is closed
    # must not open its file again: nothing would close it.
    shut = log_fields.json_handler(tmp_path / "shut.log")
    shut.close()
    shut.handle(_record())
    assert shut.stream is None
    assert not (tmp_path / "shut.jsonl").exists()

    # The program log's is put back after a close, and writes again.
    kept = log_fields.json_handler(tmp_path / "kept.log", reopens=True)
    kept.close()
    kept.handle(_record())
    assert kept.stream is not None
    kept.close()
    assert (tmp_path / "kept.jsonl").read_text().strip()


def test_core_logging_knows_nothing_of_the_agent_or_the_server():
    code = (
        "import sys, fibsem.util.log_fields; "
        "print(sorted(m for m in sys.modules "
        "if m.startswith(('fibsem.server', 'fibsem.ai', 'fibsem.workflows'))))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "[]"


def test_the_app_server_names_the_agent_that_made_the_call():
    from fibsem.server.access.calls import agent_fields, name_agent

    name_agent("toolu_3", {"name": "fibsem-worker", "id": "a1"})

    with tagged("toolu_3"):
        assert agent_fields() == {"agent": {"name": "fibsem-worker", "id": "a1"}}
    with tagged("toolu_unnamed"):
        assert agent_fields() is None
    assert agent_fields() is None
