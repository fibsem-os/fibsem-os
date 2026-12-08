import json

import pytest

from fibsem.ai.evals.core import matrix

from .test_runner import STOP_AT_P3, case, config, home  # noqa: F401 (fixtures)


@pytest.fixture
def polish_case(case):
    return case


def session(out, cell, repeat):
    folder = out / cell / "polish" / f"r{repeat}" / "session" / "session.json"
    return json.loads(folder.read_text())


@pytest.mark.slow
def test_every_cell_runs_repeat_by_repeat(home, polish_case, tmp_path, monkeypatch):
    monkeypatch.setenv("EVAL_FAKE_ANSWER", json.dumps(STOP_AT_P3))
    out = tmp_path / "matrix"
    grid = matrix.cells(
        ["opus", "sonnet"], ["base", "code"], ["fibsem-agent", "autolamella"]
    )
    assert len(grid) == 8 and grid[0].name == "opus-base-fibsem-agent"
    matrix.start(out, grid, {"commit": "abc", "skills": "s", "knowledge": "k"})
    started = []
    done = matrix.run_matrix(
        [polish_case],
        out,
        grid,
        config(tmp_path, timeout_s=20, repeats=2),
        on_start=lambda cell, c, r: started.append((cell.name, c.id, r)),
    )
    # Repeat 1 of every cell before any repeat 2, and each heard of as it starts.
    assert [r["repeat"] for r in done] == [1] * 8 + [2] * 8
    assert started[0] == ("opus-base-fibsem-agent", "polish", 1) and len(started) == 16
    first = session(out, "sonnet-code-autolamella", 1)
    assert (first["model"], first["code"], first["playbook"]) == (
        "sonnet",
        True,
        "autolamella",
    )
    assert session(out, "opus-base-fibsem-agent", 2)["playbook"] == "fibsem-agent"
    text = matrix.matrix_markdown(out)
    print(text)
    assert "16 runs, $4.00 in all. Commit abc" in text
    assert "| opus code, autolamella " in text
    # results rows are grouped: real or sim, then static or live
    row = next(line for line in text.splitlines() if "Real static: polish" in line)
    assert row.count("2/2 ($0.25)") == 8
    # The fake agent reads no skill ...
    rows = [line for line in text.splitlines() if line.startswith("| polish ")]
    assert rows[0].count("0/2 ") == 8
    # ... and runs no code.
    assert rows[1].count("0/2 (0)") == 8


def test_a_matrix_continues_only_on_the_same_code(tmp_path):
    grid = matrix.cells(["opus"], ["base"], ["base"])
    version = {"commit": "abc", "skills": "s", "knowledge": "k"}
    matrix.start(tmp_path, grid, version)
    matrix.start(tmp_path, grid, version)  # the same: carries on
    with pytest.raises(matrix.MatrixError, match="skills"):
        matrix.start(tmp_path, grid, {**version, "skills": "t"})


def test_a_cell_runs_its_playbook_and_variant(tmp_path):
    cell = matrix.Cell("opus", "code", "autolamella")
    run = cell.config(config(tmp_path), tmp_path)
    assert (run.playbook, run.variant) == ("autolamella", "code")


def test_the_plan_shows_the_matrix_and_what_is_kept(polish_case, tmp_path):
    grid = matrix.cells(["opus", "sonnet"], ["base", "code"], ["fibsem-agent"])
    kept = tmp_path / "opus-base-fibsem-agent" / "polish" / "r1"
    kept.mkdir(parents=True)
    (kept / "result.json").write_text("{}")
    text = matrix.plan_text([polish_case], tmp_path, grid, config(tmp_path, repeats=2))
    assert "1 cases x 2 repeats per cell, playbook: fibsem-agent" in text
    assert "| Model  | base            | code   |" in text
    assert "| opus   | 2 runs (1 kept) | 2 runs |" in text
    assert "| sonnet | 2 runs          | 2 runs |" in text
    assert "8 runs: 1 kept, 7 to run" in text


def test_a_matrix_runs_one_playbook_unless_asked():
    from fibsem.ai.evals.__main__ import _parser

    args = _parser().parse_args(["matrix", "cases", "--out", "x"])
    assert args.playbooks == "fibsem-agent"


def test_cell_names_split_back_into_their_parts():
    assert matrix._split("opus-no-verifier-autolamella-correlative") == (
        "opus",
        "no-verifier",
        "autolamella-correlative",
    )
    assert matrix._labels(["opus-code-fibsem-agent", "sonnet-base-fibsem-agent"]) == [
        "opus code",
        "sonnet base",
    ]
