"""The undercut aligns by reference image at each angle, on the Demo microscope.

No model: before the first undercut at an angle the ion beam takes that angle's
reference in the lamella's folder, and every run aligns to it, so a rerun lands
where the first run milled. The lamella's own ``ref_alignment`` is left alone.
"""

import os
from pathlib import Path

import pytest
from psygnal.containers import EventedDict

from fibsem.applications.autolamella.structures import Experiment
from fibsem.applications.autolamella.workflows.tasks.manager import TaskManager
from fibsem.applications.autolamella.workflows.tasks.undercut import (
    MillUndercutTask,
    MillUndercutTaskConfig,
)
from fibsem.structures.attention import Attention
from fibsem.workflows.proposals import MILLING
from fibsem.workflows.status import TaskStatus
from tests.fixtures.microscopes import demo_microscope
from tests.protocols import planned, task_protocol

UNDERCUT = "Mill Undercut"
REFERENCES = ("ref_undercut_01_ib.tif", "ref_undercut_02_ib.tif")

microscope = demo_microscope("microscope-configuration.yaml", scope="function")


def _experiment(tmp_path: Path, microscope) -> Experiment:
    exp = Experiment(path=tmp_path, name="undercut-exp")
    exp.task_protocol = task_protocol(
        planned(name=UNDERCUT, required=True, attention=Attention.automated)
    )
    os.makedirs(exp.path, exist_ok=True)
    exp.add_new_lamella(
        microscope.get_state(),
        # the default config: two angles, one milling stage each
        EventedDict({UNDERCUT: MillUndercutTaskConfig(task_name=UNDERCUT)}),
    )
    lamella = exp.positions[0]
    lamella.path.mkdir(parents=True, exist_ok=True)
    lamella.milling_pose = microscope.get_state()
    return exp


def _run(microscope, exp) -> None:
    lamella = exp.positions[0]
    MillUndercutTask(
        microscope=microscope,
        config=lamella.task_config[UNDERCUT],
        lamella=lamella,
        task_manager=TaskManager(microscope=microscope, experiment=exp),
    ).run()


def _alignments(microscope, exp) -> list:
    """Run the task and return the alignments it recorded."""
    recorded = []

    def keep(kind, payload):
        # the task's own, not the milling's alignment under Milling/
        if kind == "alignment" and "Milling" not in Path(payload["path"] or "").parts:
            recorded.append(payload)

    microscope.session.record_signal.connect(keep)
    try:
        _run(microscope, exp)
    finally:
        microscope.session.record_signal.disconnect(keep)
    return recorded


def test_the_task_asks_only_for_the_milling():
    assert MillUndercutTask.asks == (MILLING,)


def test_the_first_run_takes_the_angle_reference_and_a_rerun_aligns_to_it(
    microscope, tmp_path
):
    exp = _experiment(tmp_path, microscope)
    lamella = exp.positions[0]
    references = [lamella.path / name for name in REFERENCES]

    first_alignments = _alignments(microscope, exp)

    assert all(r.exists() for r in references), "an ion reference per angle"
    assert not (lamella.path / "ref_alignment_ib.tif").exists(), (
        "the lamella's own alignment reference is not the task's to write"
    )
    assert lamella.task_state.status is TaskStatus.Completed
    first = [r.stat().st_mtime_ns for r in references]

    again = _alignments(microscope, exp)

    for alignments in (first_alignments, again):
        assert len(alignments) == 2, "every run aligns at each angle"
        assert all(a.get("status") != "skipped" for a in alignments)
    assert [r.stat().st_mtime_ns for r in references] == first, (
        "a rerun keeps the first references"
    )
    assert lamella.task_state.status is TaskStatus.Completed


def test_one_angle_per_milling_stage_or_the_task_fails(microscope, tmp_path):
    exp = _experiment(tmp_path, microscope)
    lamella = exp.positions[0]
    lamella.task_config[UNDERCUT].milling_angles = [25]

    with pytest.raises(ValueError, match="does not match"):
        _run(microscope, exp)
