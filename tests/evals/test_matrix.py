import json

import pytest

from fibsem.ai.evals.core import matrix
from fibsem.ai.evals.core.runner import CASE_PLAYBOOK

from .test_runner import STOP_AT_P3, case, config, home  # noqa: F401 (fixtures)


@pytest.fixture
def polish_case(case):
    case.data["playbook"] = "autolamella"
    return case


def session(out, cell, repeat):
    folder = out / cell / "polish" / f"r{repeat}" / "session" / "session.json"
    return json.loads(folder.read_text())


@pytest.mark.slow
def test_every_cell_runs_repeat_by_repeat(home, polish_case, tmp_path, monkeypatch):
    monkeypatch.setenv("EVAL_FAKE_ANSWER", json.dumps(STOP_AT_P3))
    out = tmp_path / "matrix"
    grid = matrix.cells(["opus", "sonnet"], ["base", "code"], ["base", "case"])
    assert len(grid) == 8 and grid[0].name == "opus-base-base"
    matrix.start(out, grid, {"commit": "abc", "skills": "s", "knowledge": "k"})
    done = matrix.run_matrix(
        [polish_case], out, grid, config(tmp_path, timeout_s=20, repeats=2)
    )
    # Repeat 1 of every cell before any repeat 2.
    assert [r["repeat"] for r in done] == [1] * 8 + [2] * 8
    first = session(out, "sonnet-code-case", 1)
    assert (first["model"], first["code"], first["playbook"]) == (
        "sonnet",
        True,
        "autolamella",
    )
    assert session(out, "opus-base-base", 2)["playbook"] == "fibsem-agent"
    text = matrix.matrix_markdown(out)
    assert "Commit abc" in text and "| opus-code-case |" in text
    # results rows are grouped: real or sim, then static or live
    assert "| Real static: polish | " + " | ".join(["2/2 ($0.25)"] * 8) + " |" in text
    # The fake agent reads no skill.
    assert "| polish | " + " | ".join(["0/2"] * 8) + " |" in text
    # ... and runs no code.
    assert "| polish | " + " | ".join(["0/2 (0)"] * 8) + " |" in text


def test_a_matrix_continues_only_on_the_same_code(tmp_path):
    grid = matrix.cells(["opus"], ["base"], ["base"])
    version = {"commit": "abc", "skills": "s", "knowledge": "k"}
    matrix.start(tmp_path, grid, version)
    matrix.start(tmp_path, grid, version)  # the same: carries on
    with pytest.raises(matrix.MatrixError, match="skills"):
        matrix.start(tmp_path, grid, {**version, "skills": "t"})


def test_the_case_playbook_cell_runs_each_cases_own(polish_case, tmp_path):
    cell = matrix.Cell("opus", "base", CASE_PLAYBOOK)
    assert cell.config(config(tmp_path), tmp_path).playbook == CASE_PLAYBOOK
    assert (
        matrix.Cell("opus", "code", "base").config(config(tmp_path), tmp_path).variant
        == "code"
    )
