"""A run's review: the run's cases by setup, a case's repeats, and a
repeat's trace and full log read from its transcript."""

import json

from fastapi import FastAPI
from fastapi.testclient import TestClient

from fibsem.ai.evals.core import runlog, runview
from tests.evals.test_runlog import _case, _result

PIXEL = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk"
    "YPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
)


def _transcript(folder):
    lines = [
        {
            "type": "assistant",
            "timestamp": "2026-12-07T10:00:00+00:00",
            "message": {"content": [{"type": "text", "text": "Looking."}]},
        },
        {
            "type": "assistant",
            "timestamp": "2026-12-07T10:00:05+00:00",
            "message": {
                "content": [
                    {
                        "type": "tool_use",
                        "id": "t1",
                        "name": "mcp__fibsem__experiment_read_file",
                        "input": {"path": "p1.tif"},
                    }
                ]
            },
        },
        {
            "type": "user",
            "timestamp": "2026-12-07T10:00:06+00:00",
            "message": {
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "t1",
                        "content": [
                            {"type": "text", "text": "p1"},
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/png",
                                    "data": PIXEL,
                                },
                            },
                        ],
                    }
                ]
            },
        },
        {
            "type": "assistant",
            "isSidechain": True,
            "timestamp": "2026-12-07T10:00:09+00:00",
            "message": {
                "content": [
                    {"type": "tool_use", "id": "t2", "name": "grid_get", "input": {}}
                ]
            },
        },
        {
            "type": "user",
            "timestamp": "2026-12-07T10:00:10+00:00",
            "message": {
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "t2",
                        "is_error": True,
                        "content": "no grid",
                    }
                ]
            },
        },
    ]
    path = folder / "session" / "transcript.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text("\n".join(json.dumps(line) for line in lines) + "\nnot json\n")
    return path


def _client(tmp_path):
    case = _case(tmp_path)
    out = tmp_path / "runs" / "first"
    runlog.start(out, "run", "First try", [], [case], 2)
    _result(out, case, "opus", repeat=1)
    _result(out, case, "sonnet", repeat=2)
    app = FastAPI()
    app.include_router(
        runview.runs_router(runview.Runs(tmp_path / "runs", tmp_path / "cases"))
    )
    return TestClient(app), out


def test_a_run_lists_each_case_by_setup_and_is_found_by_id_or_folder(tmp_path):
    client, out = _client(tmp_path)
    run_id = runlog.run_id(out)
    by_id = client.get(f"/evals/results/{run_id}").json()
    assert by_id == client.get("/evals/results/first").json()
    assert (by_id["id"], by_id["label"]) == (run_id, "First try")
    assert len(by_id["setups"]) == 2
    (row,) = by_id["cases"]
    assert row["id"] == "polish"
    assert row["cells"] == [["pass"], ["pass"]]
    assert client.get("/evals/results/nothing").status_code == 404


def test_a_case_shows_every_repeat_and_draws_its_figure(tmp_path):
    client, _ = _client(tmp_path)
    detail = client.get("/evals/results/first/cases/polish").json()
    assert [r["repeat"] for r in detail["repeats"]] == [1, 2]
    assert {r["result"] for r in detail["repeats"]} == {"pass"}
    assert not any(r["key_changed"] for r in detail["repeats"])
    png = client.get("/evals/results/first/cases/polish/figures/0.png")
    assert png.status_code == 200
    assert png.content.startswith(b"\x89PNG")


def test_a_case_figure_can_show_one_repeat(tmp_path):
    client, _ = _client(tmp_path)
    figure = "/evals/results/first/cases/polish/figures/0.png"
    one = client.get(f"{figure}?only=1")
    assert one.status_code == 200 and one.content.startswith(b"\x89PNG")
    assert one.content != client.get(figure).content
    assert client.get(f"{figure}?only=5").status_code == 404


def test_tokens_kept_by_kind_are_shown_in_all():
    assert runview._tokens({"tokens": {"input": 2, "output": 3, "cache_read": 5}}) == 10
    assert runview._tokens({"tokens": 7}) == 7
    assert runview._tokens({}) is None


def test_full_log_follows_calls_to_their_results_and_images(tmp_path):
    entries = list(runview.full_log(_transcript(tmp_path)))
    assert [(e["kind"], e["at"]) for e in entries] == [
        ("said", 0.0),
        ("call", 5.0),
        ("refused", 9.0),
    ]
    call = entries[1]
    assert call["text"] == 'experiment_read_file(path="p1.tif")'
    assert (call["detail"], call["images"]) == ("p1", [0])
    assert entries[2]["side"] and entries[2]["detail"] == "no grid"
    assert list(runview.full_log(tmp_path / "missing.jsonl")) == []


def test_a_repeat_trace_and_log_stay_inside_the_run(tmp_path):
    client, out = _client(tmp_path)
    _transcript(out / "polish" / "r1")
    path = "polish/r1"
    trace = client.get(f"/evals/results/first/repeat/trace?path={path}").json()
    assert trace["has_log"] and trace["said"] == "Looking."
    log = client.get(f"/evals/results/first/repeat/log?path={path}").json()
    assert all("_images" not in e for e in log["entries"])
    image = client.get(f"/evals/results/first/repeat/log/images/0?path={path}")
    assert image.headers["content-type"] == "image/png"
    outside = client.get("/evals/results/first/repeat/trace?path=../../cases")
    assert outside.status_code in (400, 404)


def test_a_polishing_case_has_a_board_of_its_passes_and_stops(tmp_path):
    client, _ = _client(tmp_path)
    board = client.get("/evals/results/first/cases/polish").json()["board"]
    assert [p["name"] for p in board["passes"]] == ["p1", "p2", "p3"]
    assert (board["stop"], board["span"]) == (["p3"], ["p3"])
    assert board["stopped"] == ["p3", "p3"]
    # the case has no images: none is served, nor any outside its passes
    for path in ("passes/0/fib.png", "passes/9/fib.png", "passes/0/key.png"):
        got = client.get(f"/evals/results/first/cases/polish/{path}")
        assert got.status_code == 404
