import json

import pytest

from fibsem.ai.agent import playbooks
from fibsem.ai.evals.core import ablations, matrix

from .test_runner import STOP_AT_P3, case, config, home  # noqa: F401 (fixtures)


@pytest.fixture
def polish_case(case):
    return case


def _ablation(tmp_path, name, **change):
    folder = tmp_path / "ablations"
    folder.mkdir(exist_ok=True)
    path = folder / f"{name}{ablations.SUFFIX}"
    path.write_text(json.dumps({"playbook": "autolamella", **change}))
    return ablations.load(path)


def session(out, cell, repeat):
    folder = out / cell / "polish" / f"r{repeat}" / "session" / "session.json"
    return json.loads(folder.read_text())


@pytest.mark.slow
def test_every_cell_runs_repeat_by_repeat(home, polish_case, tmp_path, monkeypatch):
    monkeypatch.setenv("EVAL_FAKE_ANSWER", json.dumps(STOP_AT_P3))
    out = tmp_path / "matrix"
    grid = matrix.cells(
        ["opus", "sonnet"],
        ablations=[
            _ablation(tmp_path, "full"),
            _ablation(tmp_path, "code", set={"session": {"mode": "code"}}),
        ],
    ) + matrix.cells(["opus", "sonnet"], ["fibsem-agent"])
    assert len(grid) == 6 and grid[0].name == "opus-full"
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
    assert [r["repeat"] for r in done] == [1] * 6 + [2] * 6
    assert started[0] == ("opus-full", "polish", 1) and len(started) == 12
    first = session(out, "sonnet-code", 1)
    assert (first["model"], first["code"], first["playbook"]) == (
        "sonnet",
        True,
        "autolamella",
    )
    assert session(out, "opus-fibsem-agent", 2)["playbook"] == "fibsem-agent"
    # each run keeps its ablation's file and the playbook it ran on
    kept = out / "sonnet-code" / "polish" / "r1" / ablations.KEPT
    assert (kept / "code.ablation.yaml").is_file() and (kept / ablations.FLAT).is_file()
    text = matrix.matrix_markdown(out)
    print(text)
    assert "12 runs, $3.00 in all. Commit abc" in text
    assert "| opus code " in text and "| sonnet fibsem-agent " in text
    # results rows are grouped: real or sim, then static or live
    row = next(line for line in text.splitlines() if "Real static: polish" in line)
    assert row.count("2/2 ($0.25)") == 6
    # The fake agent reads no skill ...
    rows = [line for line in text.splitlines() if line.startswith("| polish ")]
    assert rows[0].count("0/2 ") == 6
    # ... and runs no code.
    assert rows[1].count("0/2 (0)") == 6


def test_a_matrix_continues_only_on_the_same_code(tmp_path):
    out = tmp_path / "out"
    grid = matrix.cells(["opus"], ablations=[_ablation(tmp_path, "full")])
    version = {"commit": "abc", "skills": "s", "knowledge": "k"}
    matrix.start(out, grid, version)
    matrix.start(out, grid, version)  # the same: carries on
    with pytest.raises(matrix.MatrixError, match="skills"):
        matrix.start(out, grid, {**version, "skills": "t"})
    # an ablation file changed since the matrix started doesn't compare either
    edited = _ablation(tmp_path, "full", description="now different")
    with pytest.raises(matrix.MatrixError, match="ablation file"):
        matrix.start(out, matrix.cells(["opus"], ablations=[edited]), version)


def test_a_cell_runs_its_ablation_on_its_playbook(tmp_path):
    code = _ablation(tmp_path, "code", set={"session": {"mode": "code"}})
    (cell,) = matrix.cells(["opus"], ablations=[code])
    run = cell.config(config(tmp_path), tmp_path)
    assert (cell.name, run.playbook, run.ablation) == ("opus-code", "autolamella", code)


def test_the_plan_shows_the_matrix_and_what_is_kept(polish_case, tmp_path):
    grid = matrix.cells(
        ["opus", "sonnet"],
        ablations=[
            _ablation(tmp_path, "full"),
            _ablation(tmp_path, "code", set={"session": {"mode": "code"}}),
        ],
    )
    kept = tmp_path / "opus-full" / "polish" / "r1"
    kept.mkdir(parents=True)
    (kept / "result.json").write_text("{}")
    text = matrix.plan_text([polish_case], tmp_path, grid, config(tmp_path, repeats=2))
    assert "1 cases x 2 repeats per cell, playbook: autolamella" in text
    assert "| Model  | full            | code   |" in text
    assert "| opus   | 2 runs (1 kept) | 2 runs |" in text
    assert "| sonnet | 2 runs          | 2 runs |" in text
    assert "8 runs: 1 kept, 7 to run" in text


def test_a_matrix_runs_one_playbook_unless_asked():
    from fibsem.ai.evals.__main__ import _parser

    args = _parser().parse_args(["matrix", "cases", "--out", "x"])
    assert (args.playbooks, args.ablations) == (None, None)
    (cell,) = matrix.cells(["opus"], [playbooks.DEFAULT])
    assert cell.name == "opus-fibsem-agent"
