"""One walk finds the eval server's files without reading a repeat's or a
case's own folder; a server request walks each folder once; a file is read
again once it changes."""

import json
import os
import time

from fastapi.testclient import TestClient

from fibsem.ai.evals.core import scan, serve


def _touch(path, text="{}"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def test_a_walk_finds_each_kind_and_stops_at_cases_and_repeats(tmp_path):
    case = _touch(tmp_path / "cases" / "a" / "case.yaml", "id: a\n")
    _touch(tmp_path / "cases" / "a" / "experiment" / "case.yaml")
    run = _touch(tmp_path / "runs" / "one" / "run.json")
    result = _touch(tmp_path / "runs" / "one" / "a" / "r1" / "result.json")
    _touch(tmp_path / "runs" / "one" / "a" / "r1" / "session" / "result.json")
    matrix = _touch(tmp_path / "runs" / "old" / "matrix.json")

    found = scan.walk(tmp_path)

    assert found.cases == (case,)
    assert found.runs == (run,)
    assert found.results == (result,)
    assert found.matrices == (matrix,)


def test_outside_a_request_every_look_walks_again(tmp_path):
    assert scan.found(tmp_path).cases == ()
    case = _touch(tmp_path / "a" / "case.yaml")
    assert scan.found(tmp_path).cases == (case,)


def test_a_request_walks_once_and_a_walk_is_kept_while_fresh(tmp_path):
    token = scan.request(fresh=60)
    try:
        assert scan.found(tmp_path).cases == ()
        _touch(tmp_path / "a" / "case.yaml")
        assert scan.found(tmp_path).cases == ()
    finally:
        scan.done(token)
    token = scan.request(fresh=60)
    try:
        # the next request uses the kept walk, until this server forgets it
        assert scan.found(tmp_path).cases == ()
        scan.forget()
        assert len(scan.found(tmp_path).cases) == 1
    finally:
        scan.done(token)


def test_a_read_is_kept_until_the_file_changes(tmp_path):
    path = _touch(tmp_path / "result.json", json.dumps({"a": 1}))
    old = time.time() - 60
    os.utime(path, (old, old))
    first = scan.read_json(path)
    assert scan.read_json(path) is first

    path.write_text(json.dumps({"a": 2}))
    assert scan.read_json(path) == {"a": 2}


def test_a_file_just_written_is_read_every_time(tmp_path):
    # the same size twice within the file system's time stamp step
    path = _touch(tmp_path / "case.yaml", "key: 1\n")
    assert scan.read_yaml(path) == {"key": 1}
    path.write_text("key: 2\n")
    assert scan.read_yaml(path) == {"key": 2}


def test_a_picture_is_drawn_once_for_one_name():
    drawn = []

    def draw():
        drawn.append(1)
        return b"png"

    name = ("test picture", time.monotonic())
    assert scan.picture(name, draw) == b"png"
    assert scan.picture(name, draw) == b"png"
    assert len(drawn) == 1


def test_a_case_added_shows_on_the_next_page_after_a_change(tmp_path):
    cases = tmp_path / "cases"
    _touch(cases / "a" / "case.yaml", "id: a\ntask: t\nformat: 0\n")
    client = TestClient(serve.build_app(None, cases, fresh=60))
    assert [c["id"] for c in client.get("/evals/cases").json()["cases"]] == ["a"]

    _touch(cases / "b" / "case.yaml", "id: b\ntask: t\nformat: 0\n")
    # kept while fresh, then walked again after any change made from a page
    assert len(client.get("/evals/cases").json()["cases"]) == 1
    gone = {"path": str(tmp_path / "gone")}
    assert client.post("/evals/folders/remove", json=gone).status_code == 409
    assert [c["id"] for c in client.get("/evals/cases").json()["cases"]] == ["a", "b"]
