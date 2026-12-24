"""How a task ends, and what a run says about it, from real runs on Demo.

One plan throughout: Trench, then Undercut, which requires Trench; both are
reference-image tasks, so a run is quick. A lamella with no milling pose fails
its Trench for real (the task cannot move there), and one marked defective is
abandoned. Each test runs the task manager and reads what it said: the hook
events, the status reports and the lamellae's task history. Nothing is stubbed.
"""

from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Optional

import pytest
from psygnal.containers import EventedDict

from fibsem.applications.autolamella.structures import Experiment, Lamella
from fibsem.applications.autolamella.task_outputs import final_reference_images
from fibsem.applications.autolamella.workflows.tasks.manager import TaskManager
from fibsem.hooks import FunctionHook, HookContext, HookEvent, HookManager
from fibsem.workflows.item import MILLING_POSE
from fibsem.workflows.quality import Verdict
from fibsem.workflows.status import TaskState, TaskStatus, WorkflowStatusUpdate
from tests.protocols import planned, task_protocol

TRENCH, UNDERCUT, POLISHING = "Trench", "Undercut", "Polishing"


class Run:
    """A task manager over *experiment* and everything it said."""

    def __init__(self, microscope, experiment: Experiment) -> None:
        self.events: List[HookContext] = []
        self.reports: List[WorkflowStatusUpdate] = []
        hooks = HookManager()
        hooks.register(
            FunctionHook(
                name="heard", events=list(HookEvent), callback=self.events.append
            )
        )
        self.manager = TaskManager(
            microscope=microscope, experiment=experiment, hook_manager=hooks
        )
        self.manager.status.connect(lambda payload: self.reports.append(payload.report))

    def __call__(self, tasks: List[str], names: Optional[List[str]] = None) -> "Run":
        self.events.clear()
        self.reports.clear()
        self.manager.run(task_names=tasks, required_lamella=names)
        return self

    def kinds(self) -> List[str]:
        return [c.event for c in self.events]

    def of(self, kind: str) -> List[HookContext]:
        return [c for c in self.events if c.event == kind]

    def started(self) -> List[tuple]:
        return [(c.item_name, c.task_name) for c in self.of("task_started")]

    def on(self, event: HookEvent, callback) -> None:
        """Call *callback* with each *event* the run fires, as a hook would."""
        self.manager.hook_manager.register(
            FunctionHook(name=f"on-{event.value}", events=[event], callback=callback)
        )


def _experiment(
    microscope, tmp_path: Path, lamellae: Dict[str, dict], required: bool = True
) -> Experiment:
    """An experiment on the Trench/Undercut plan, and Polishing, which nothing
    requires, with *lamellae*: name -> options ``done`` (tasks already
    completed), ``history`` ((task, status) pairs), ``pose`` (False: none) and
    ``verdict``."""
    exp = Experiment(path=tmp_path, name="ends")
    exp.task_protocol = task_protocol(
        planned(name=TRENCH, required=required),
        planned(name=UNDERCUT, required=required, requires=[TRENCH]),
        planned(name=POLISHING, required=False),
    )
    configs = EventedDict(deepcopy(dict(exp.task_protocol.task_config)))
    for name, options in lamellae.items():
        exp.add_new_lamella(microscope.get_state(), configs, name=name)
        lamella = exp.positions[-1]
        if not options.get("pose", True):
            lamella.poses.pop(MILLING_POSE)
        history = [(t, TaskStatus.Completed) for t in options.get("done", [])]
        for task, status in history + list(options.get("history", [])):
            lamella.task_history.append(TaskState(name=task, status=status))
        if "verdict" in options:
            lamella.defect.verdict = options["verdict"]
    return exp


def _lamella(exp: Experiment, name: str) -> Lamella:
    lamella = exp.get_lamella_by_name(name)
    assert lamella is not None
    return lamella


def test_a_run_with_a_good_a_failing_and_an_abandoned_lamella(microscope, tmp_path):
    exp = _experiment(
        microscope,
        tmp_path,
        {
            "good": {},
            "no-pose": {"pose": False},
            "abandoned": {"verdict": Verdict.FAILED},
        },
    )
    run = Run(microscope, exp)(
        [TRENCH, UNDERCUT], ["good", "no-pose", "abandoned", "ghost"]
    )
    good, failing, abandoned = (
        _lamella(exp, n) for n in ("good", "no-pose", "abandoned")
    )

    # Every event says which experiment it belongs to.
    assert run.kinds()[0] == "workflow_started"
    assert {(c.experiment_id, c.experiment_name) for c in run.events} == {
        (exp.id, "ends")
    }

    # The good lamella finished both tasks and was announced once, when the last landed.
    assert good.completed_tasks == [TRENCH, UNDERCUT]
    # A reference-image task's whole product is its final set: both beams, both
    # resolutions, on disk, where the review panel looks.
    trench = good.task_history[0]
    assert set(trench.outputs) == {"final_sem", "final_fib"}
    found = final_reference_images(good, trench)
    assert len(found) == 4 and all(Path(f).is_file() for f in found)
    [done] = run.of("item_completed")
    assert (done.item_name, done.item_id, done.task_name) == ("good", good.id, UNDERCUT)

    # The failed Trench is on the record, but it is not a completed task, and it
    # does not open the gate to Undercut.
    [failed] = run.of("task_failed")
    assert failed.item_name == "no-pose"
    assert failed.task_id == failing.task_history[-1].task_id
    assert failed.task_state.status is TaskStatus.Failed
    assert [t.status for t in failing.task_history] == [TaskStatus.Failed]
    assert failing.completed_tasks == []
    assert not failing.has_completed_task(TRENCH)
    assert failing.last_completed_task is None
    assert not exp.task_protocol.workflow_config.is_completed(failing)

    skipped = {(c.item_name, c.task_name): c for c in run.of("task_skipped")}
    assert skipped[("no-pose", UNDERCUT)].missing_prereqs == [TRENCH]
    # The abandoned lamella is skipped by id; a name not in the experiment has none.
    assert skipped[("abandoned", TRENCH)].item_id == abandoned.id
    assert skipped[("ghost", TRENCH)].item_id == ""

    # The queue counts down to nothing, out of a total that never moves.
    remaining = [c.tasks_remaining for c in run.events if c.tasks_remaining is not None]
    assert remaining == sorted(remaining, reverse=True) and remaining[-1] == 0
    assert len({c.tasks_total for c in run.events if c.tasks_total}) == 1

    # One lamella is still outstanding, so the experiment is not complete.
    assert "experiment_completed" not in run.kinds()
    assert run.kinds()[-1] == "workflow_completed"

    # The status reports name the item the way the hook events do.
    assert {"good", "no-pose"} <= {r.item_name for r in run.reports if r is not None}


def test_the_last_lamella_finishing_completes_the_experiment_once(microscope, tmp_path):
    exp = _experiment(
        microscope,
        tmp_path,
        {
            "done": {"done": [TRENCH, UNDERCUT]},
            "half": {"done": [TRENCH]},
            # An abandoned lamella does not hold the experiment open.
            "abandoned": {"verdict": Verdict.FAILED},
        },
    )
    run = Run(microscope, exp)

    run([UNDERCUT], ["half"])
    assert [c.item_name for c in run.of("item_completed")] == ["half"]
    [finished] = run.of("experiment_completed")
    assert (finished.item_name, finished.item_id) == ("ends", exp.id)

    # Re-running finished work announces nothing again.
    run([TRENCH], ["done", "half"])
    assert not run.of("item_completed") and not run.of("experiment_completed")


@pytest.mark.parametrize(
    "lamellae",
    [
        pytest.param({}, id="empty"),
        pytest.param(
            {"a": {"verdict": Verdict.FAILED}, "b": {"verdict": Verdict.FAILED}},
            id="everything-abandoned",
        ),
        pytest.param(
            {
                "done": {"done": [TRENCH, UNDERCUT]},
                "rework": {"verdict": Verdict.REWORK},
            },
            id="one-sent-for-rework",
        ),
    ],
)
def test_an_experiment_with_nothing_delivered_is_not_complete(
    microscope, tmp_path, lamellae
):
    """all([]) is True; nothing delivered must not read as success, and rework is
    not abandonment: that lamella is coming back."""
    exp = _experiment(microscope, tmp_path, lamellae)

    run = Run(microscope, exp)([TRENCH], names=[])

    assert run.kinds() == ["workflow_started", "workflow_completed"]


def test_a_workflow_requiring_nothing_completes_nothing(microscope, tmp_path):
    """is_completed() is vacuously True against no required tasks."""
    exp = _experiment(microscope, tmp_path, {"lam": {}}, required=False)

    run = Run(microscope, exp)([TRENCH])

    assert _lamella(exp, "lam").completed_tasks == [TRENCH]
    assert not run.of("item_completed") and not run.of("experiment_completed")


def test_a_cancelled_run_does_not_complete_the_experiment(microscope, tmp_path):
    exp = _experiment(microscope, tmp_path, {"lam": {"done": [TRENCH]}})
    run = Run(microscope, exp)
    run.manager.stop()

    run([UNDERCUT])

    assert "experiment_completed" not in run.kinds()
    assert run.kinds()[-1] == "workflow_cancelled"
