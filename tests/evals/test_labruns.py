"""Lab runs: a real run's numbers from its experiment and its review list."""

import json
from datetime import datetime, timedelta, timezone

import pytest

from fibsem.ai.evals.core import labruns
from fibsem.applications.autolamella.structures import (
    AutoLamellaTaskProtocol,
    Experiment,
)
from fibsem.structures.settings import MicroscopeState
from fibsem.workflows.grids import GridRecord
from fibsem.workflows.status import TaskState

T0 = datetime(2026, 12, 9, 9, 0, tzinfo=timezone.utc)


def _run(task_type, start_min, minutes, name=""):
    start = T0 + timedelta(minutes=start_min)
    return TaskState(
        name=name or task_type.title(),
        task_type=task_type,
        start_timestamp=start,
        end_timestamp=start + timedelta(minutes=minutes),
    )


@pytest.fixture
def experiment_dir(tmp_path):
    exp = Experiment(path=tmp_path, name="hydra-1")
    (tmp_path / "hydra-1").mkdir()
    exp.task_protocol = AutoLamellaTaskProtocol()
    exp.metadata["sample"] = "RPE"
    grid = GridRecord(name="Grid-01")
    grid.task_history.append(_run("SCREEN_GRID", 0, 20))
    exp.add_grid(grid)
    for n, (name, history) in enumerate(
        [
            ("site-01", [(labruns.SETUP, 20, 5), ("MILL_ROUGH", 30, 10)]),
            ("site-02", [(labruns.SETUP, 40, 5), ("MILL_ROUGH", 50, 20)]),
            ("site-03", [(labruns.SETUP, 70, 10)]),
            ("never", []),
        ]
    ):
        exp.add_new_lamella(
            microscope_state=MicroscopeState(),
            task_config=exp.task_protocol.task_config,
            name=name,
            grid_id=grid.id,
        )
        for task_type, start, minutes in history:
            exp.positions[-1].task_history.append(_run(task_type, start, minutes))
    exp.save()
    return tmp_path / "hydra-1"


def _site(exp_dir, name):
    exp = Experiment.load(exp_dir / "experiment.yaml")
    return next(s for s in exp.positions if s.name == name)


def _session(tmp_path, exp_dir):
    one, two = _site(exp_dir, "site-01"), _site(exp_dir, "site-02")
    lines = [
        {
            "op": "add",
            "id": "a",
            "score": "site-outcome",
            "item_id": one.id,
            "about": "site-01",
            "title": "site-01 good",
            "text": "",
        },
        {"op": "answer", "id": "a", "answer": {"choice": "Accept"}},
        {
            "op": "add",
            "id": "b",
            "score": "site-outcome",
            "item_id": two.id,
            "about": "site-02",
            "title": "site-02",
            "text": "Looks good to me.",
        },
        {"op": "answer", "id": "b", "answer": {"choice": "Accept"}},
        {"op": "answer", "id": "b", "answer": {"choice": "Reject", "note": "broke"}},
        {
            "op": "add",
            "id": "c",
            "score": "target",
            "item_id": one.id,
            "about": "site-01",
            "title": "Target",
        },
        {"op": "answer", "id": "c", "answer": {"choice": "Accept"}},
    ]
    session = tmp_path / "session" / "agent"
    session.mkdir(parents=True)
    (session / "review-abc.jsonl").write_text(
        "".join(json.dumps(line) + "\n" for line in lines)
    )
    return session.parent


def test_agent_run_counts_sites_time_and_agreement(tmp_path, experiment_dir):
    folder = labruns.import_run(
        experiment_dir, tmp_path / "lab", session=_session(tmp_path, experiment_dir)
    )
    run = json.loads((folder / labruns.RUN).read_text())
    assert folder.name == "2026-12-09-hydra-1"
    assert (run["ran_by"], run["sample"], run["grids"]) == ("agent", "RPE", 1)
    # "never" had no Setup, so three sites tried; a later answer corrects a grade.
    assert (run["tried"], run["good"], run["graded"]) == (3, 1, 2)
    assert run["yield"] == pytest.approx(1 / 3, abs=1e-3)
    assert run["total_s"] == (20 + 15 + 25 + 10) * 60
    assert run["per_good_site_s"] == run["total_s"]
    assert run["screening_per_grid_s"] == 20 * 60
    # Agent said good on both graded sites; one was failed.
    assert run["agreement"] == {"agreed": 1, "of": 2}
    assert run["decisions"] == {"passed": 1, "of": 1}
    assert [s["outcome"] for s in run["sites"]] == ["good", "failed", "ungraded"]
    assert (folder / labruns.REVIEW).read_text().count("\n") == 7


def test_grades_file_scores_a_run_with_no_agent(tmp_path, experiment_dir):
    grades = tmp_path / "grades.yaml"
    grades.write_text('site-01: good\nSite-02: "failed: too thick"\nsite-03: good\n')
    run = json.loads(
        (
            labruns.import_run(experiment_dir, tmp_path / "lab", grades=grades)
            / labruns.RUN
        ).read_text()
    )
    assert (run["ran_by"], run["good"], run["graded"]) == ("AutoLamella", 2, 3)
    assert run["sites"][1]["why"] == "too thick"
    assert run["agreement"] == {"agreed": 0, "of": 0}
    assert [r["folder"] for r in labruns.list_runs(tmp_path / "lab")] == [
        "2026-12-09-hydra-1"
    ]


@pytest.mark.parametrize(
    "text", ["nowhere: good\n", "site-01: maybe\n"], ids=["unknown", "bad-grade"]
)
def test_grades_file_refuses_unknown_sites_and_grades(tmp_path, experiment_dir, text):
    grades = tmp_path / "grades.yaml"
    grades.write_text(text)
    with pytest.raises(labruns.LabRunError):
        labruns.import_run(experiment_dir, tmp_path / "lab", grades=grades)
