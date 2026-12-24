"""Running the queue, from real runs on Demo: the order work runs in, what is
skipped or waits and why, edits made while the run goes, and what the run says
about each item as it goes.

Progress is measured against the live queue, not the task x lamella lists of
the launch: a task or a lamella added mid-run runs, is counted, and is reported
at its place. Same plan as ``test_how_a_task_ends``: Trench, then Undercut,
which requires Trench, and Polishing, which nothing requires; all reference-
image tasks, so a run is quick, and a lamella with no milling pose fails.
"""

import time

import pytest

from fibsem.hooks import HookEvent
from fibsem.workflows.quality import Verdict
from fibsem.workflows.status import TaskStatus
from tests.autolamella.test_how_a_task_ends import (
    POLISHING,
    TRENCH,
    UNDERCUT,
    Run,
    _experiment,
)

L1, L2 = "L1", "L2"


def _two(microscope, tmp_path, **more):
    return _experiment(microscope, tmp_path, {L1: {}, L2: {}, **more})


def _reports_are_in_the_live_queue(run):
    reports = [r for r in run.reports if r is not None]
    assert reports
    for report in reports:
        assert 1 <= report.queue_position <= report.queue_total


def test_a_run_goes_task_by_task_and_reports_its_place(microscope, tmp_path):
    run = Run(microscope, _two(microscope, tmp_path))

    run([TRENCH, UNDERCUT])

    assert run.started() == [(L1, TRENCH), (L2, TRENCH), (L1, UNDERCUT), (L2, UNDERCUT)]
    _reports_are_in_the_live_queue(run)
    report = next(r for r in run.reports if r and r.queue_position == 3)
    assert (report.item_name, report.task_name, report.queue_total) == (L1, UNDERCUT, 4)
    # The report carries a copy of the queue, not the queue itself.
    report.queue_items[0].status = TaskStatus.Failed
    assert run.manager.queue.items[0].status is not TaskStatus.Failed
    [end] = run.of("workflow_completed")
    assert end.task_counts == {"completed": 4, "failed": 0, "skipped": 0}


def _add_a_task(run):
    run.manager.queue.add(L1, UNDERCUT)


def _add_a_lamella(run):
    run.manager.queue.add("L99", TRENCH)


def _move_the_last_to_the_front(run):
    run.manager.queue.move_to_front(run.manager.queue.pending[-1].id)


def _remove_the_last(run):
    run.manager.queue.remove(run.manager.queue.pending[-1].id)


EDITS = {
    "add-a-task": (_add_a_task, lambda started: started[-1] == (L1, UNDERCUT)),
    "add-a-lamella": (_add_a_lamella, lambda started: ("L99", TRENCH) in started),
    "move-to-front": (
        _move_the_last_to_the_front,
        lambda started: started[1] == (L2, POLISHING),
    ),
    "remove": (
        _remove_the_last,
        lambda started: (L2, POLISHING) not in started and len(started) == 3,
    ),
}


@pytest.mark.parametrize("name", EDITS)
def test_an_edit_made_while_the_run_goes_is_the_run_s(microscope, tmp_path, name):
    """Made after the first task ends, as the window's queue panel would, on a
    run of two tasks neither of which waits for the other."""
    experiment = _two(microscope, tmp_path, L99={})
    run = Run(microscope, experiment)
    edit, holds = EDITS[name]
    done = []

    def once(_):
        if not done:
            done.append(edit(run))

    run.on(HookEvent.TASK_COMPLETED, once)

    run([TRENCH, POLISHING], [L1, L2])

    assert holds(run.started()), run.started()
    assert not run.of("task_skipped")
    _reports_are_in_the_live_queue(run)


def test_a_run_skips_an_abandoned_lamella_and_counts_how_its_tasks_ended(
    microscope, tmp_path
):
    experiment = _two(
        microscope, tmp_path, L3={"verdict": Verdict.FAILED}, L4={"pose": False}
    )
    run = Run(microscope, experiment)

    run([TRENCH])

    [skipped] = run.of("task_skipped")
    assert (skipped.item_name, skipped.skip_reason) == ("L3", "failure")
    assert skipped.missing_prereqs is None
    [failed] = [r for r in run.reports if r and r.status is TaskStatus.Failed]
    assert failed.item_name == "L4" and "has no MILLING pose" in failed.error_message
    assert failed.task_duration is not None
    [end] = run.of("workflow_completed")
    assert end.task_counts == {"completed": 2, "failed": 1, "skipped": 1}


@pytest.mark.parametrize(
    "history",
    [
        pytest.param([(TRENCH, TaskStatus.Cancelled)], id="never-completed"),
        # The latest run of a requirement is the answer.
        pytest.param(
            [(TRENCH, TaskStatus.Completed), (TRENCH, TaskStatus.Failed)],
            id="rerun-failed",
        ),
    ],
)
def test_a_task_whose_requirement_has_not_succeeded_is_skipped_naming_it(
    microscope, tmp_path, history
):
    experiment = _experiment(microscope, tmp_path, {L1: {"history": history}})
    run = Run(microscope, experiment)

    run([UNDERCUT])

    assert run.started() == []
    [skipped] = run.of("task_skipped")
    assert (skipped.skip_reason, skipped.missing_prereqs) == (
        "missing_prereqs",
        [TRENCH],
    )
    [end] = run.of("workflow_completed")
    assert end.task_counts == {"completed": 0, "failed": 0, "skipped": 1}


def test_a_requirement_still_in_the_queue_is_waited_for(microscope, tmp_path):
    """Undercut is selected before Trench: it waits, then runs."""
    run = Run(microscope, _experiment(microscope, tmp_path, {L1: {}}))

    run([UNDERCUT, TRENCH])

    assert run.started() == [(L1, TRENCH), (L1, UNDERCUT)]
    assert all(i.status is TaskStatus.Completed for i in run.manager.queue.items)


def test_a_queued_rerun_of_a_requirement_outranks_its_old_success(microscope, tmp_path):
    """Undercut waits for Trench's rerun, and is skipped when the rerun fails,
    whatever the earlier Trench did."""
    experiment = _experiment(
        microscope, tmp_path, {L1: {"done": [TRENCH], "pose": False}}
    )
    run = Run(microscope, experiment)

    run([UNDERCUT, TRENCH])

    assert run.started() == [(L1, TRENCH)]
    [skipped] = run.of("task_skipped")
    assert (skipped.task_name, skipped.skip_reason) == (UNDERCUT, "missing_prereqs")


def test_work_that_can_never_run_ends_the_run_at_once(microscope, tmp_path):
    """Waiting on something no longer queued is a plan bug: said as one, and
    nothing is retired. The scan is made to defer, since no plan the queue
    accepts produces this today."""
    run = Run(microscope, _experiment(microscope, tmp_path, {L1: {}}))
    manager = run.manager
    manager._is_deferred = lambda item: True
    manager.deferred_items = lambda: [(manager.queue.pending[0], "prereq_pending")]
    started = time.monotonic()

    run([UNDERCUT])

    assert run.started() == []
    assert time.monotonic() - started < 2.0
    assert manager.stalled is True
    assert manager.stall_reason == "1 task(s) cannot run: L1/Undercut"
    assert manager.queue.has_pending_pair(L1, UNDERCUT), "nothing was retired"
