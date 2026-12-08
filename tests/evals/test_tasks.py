"""Every eval task is one object in one module: each fills every part the
evals need, so a new task can't be half added."""

import inspect
from pathlib import Path

import pytest

from fibsem.ai.evals import tasks
from fibsem.ai.evals.tasks import EvalTask

NAMES = tasks.names()


def test_the_tasks_are_found():
    assert {"grid-selection", "milling-polishing", "milling-rough"} <= set(NAMES)


@pytest.mark.parametrize("name", NAMES)
def test_a_task_fills_its_parts(name):
    task = tasks.get(name)
    assert isinstance(task, EvalTask) and task.name == name
    assert task.title and task.skill
    assert isinstance(task.answer_shape, dict) and task.answer_shape
    for part in ("score", "check_key", "summary", "draw"):
        assert callable(getattr(task, part)), part
    # A summary of an empty score says nothing rather than failing.
    assert task.summary({}) == ""


@pytest.mark.parametrize("name", NAMES)
def test_a_point_task_both_reads_and_sets_its_point(name):
    task = tasks.get(name)
    assert (task.key_point is None) == (task.set_point is None)
    if task.key_point:
        key = {}
        task.set_point(key, 12.5, 7.0)
        assert task.key_point(key) == (12.5, 7.0)


def test_each_sim_generator_is_named_once_and_has_a_writer():
    sims = [sim for task in tasks.all_tasks().values() for sim in task.sims]
    assert len({sim.name for sim in sims}) == len(sims)
    for sim in sims:
        module = __import__(sim.module, fromlist=["write_case"])
        assert "seed" in inspect.signature(module.write_case).parameters


def test_every_task_in_every_folder_is_found():
    folders = Path(tasks.__file__).parent
    modules = [p for p in folders.glob("*/task*.py")]
    assert len(NAMES) == len(modules) == 14


def test_each_scripted_baseline_resolves_to_a_function():
    from fibsem.ai.evals.sim.scripted import agents

    found = agents()
    assert set(found) == {
        name for name, task in tasks.all_tasks().items() if task.scripted
    }
    assert all(callable(run) for run in found.values())
    assert {n for n in NAMES if n.endswith("-live")} == set(found)


# Measured by an eval, not yet a review item on a run.
NOT_REVIEWED_YET = {"milling-rough"}
# A review item a person answers after the run, with no eval: the lamella's
# end result, not a decision the agent makes.
NOT_MEASURED = {"site-outcome"}


def test_the_evals_and_the_review_list_name_the_same_parts():
    """Each eval task is named for the part of a run's score it measures
    (its live twin with -live after), and each part a run is scored on has
    an eval."""
    from fibsem.ai.agent import playbooks
    from fibsem.ai.agent.sources import find_root

    root = find_root()
    parts = {
        kind.name: kind
        for name in ("autolamella", "autolamella-correlative")
        for kind in playbooks.load(name, root).scores
    }
    measured = {name.removesuffix("-live") for name in NAMES}
    assert measured - NOT_REVIEWED_YET == set(parts) - NOT_MEASURED
    for name in NAMES:
        score = name.split("-")[0]
        assert score in {"grid", "site", "milling"}, name
