"""What a run leaves on its images and in its experiment folder, from real runs
on Demo.

Which experiment, item and task produced an image is a property of the run, not
of the GUI or the folder the file sits in: a headless run registers the
experiment, stamps each image with its own copy of the record, and clears the
item and task on every path out of a task, so the next image is not claimed by
work that has ended. Registering also keeps one copy of the configuration the
session ran with in the experiment folder.
"""

import os
from pathlib import Path

import pytest
from psygnal.containers import EventedDict

from fibsem import utils
from fibsem.applications.autolamella.structures import (
    AutoLamellaTaskConfig,
    AutoLamellaTaskProtocol,
    Experiment,
    Lamella,
)
from fibsem.applications.autolamella.workflows.tasks.base import AutoLamellaTask
from fibsem.codec import encode
from fibsem.structures.image import FibsemImage
from fibsem.structures.settings import BeamType
from fibsem.structures.system import (
    CONFIGURATION_VERSION,
    FibsemExperimentRef,
    SystemSettings,
)
from tests.fixtures.microscopes import demo_microscope
from tests.protocols import planned, task_protocol
from tests.run_state import run_lamellae

microscope = demo_microscope(scope="function")

REFERENCE = "Reference"


@pytest.fixture
def experiment(microscope, tmp_path: Path) -> Experiment:
    """A saved experiment with one lamella and one reference-image task."""
    exp = Experiment(path=tmp_path, name="records")
    exp.task_protocol = task_protocol(planned(name=REFERENCE))
    os.makedirs(exp.path, exist_ok=True)
    exp.add_new_lamella(
        microscope.get_state(), EventedDict(dict(exp.task_protocol.task_config))
    )
    exp.save()
    return exp


def _stamped(microscope) -> FibsemExperimentRef:
    """What an image acquired right now would carry."""
    return microscope.imaging.acquire(BeamType.ELECTRON).metadata.experiment


def _images(lamella: Lamella, task_index: int):
    entry = lamella.task_history[task_index]
    paths = [Path(lamella.path) / p for paths in entry.outputs.values() for p in paths]
    assert paths, "the task saved its reference set"
    return entry, [FibsemImage.load(str(p)).metadata.experiment for p in paths]


def test_a_headless_run_registers_stamps_and_clears(microscope, experiment):
    folder = Path(experiment.path)
    # Loading an experiment, as the load dialog's preview does, adopts nothing.
    Experiment.load(folder / "experiment.yaml")
    assert microscope.experiment.id is None

    run_lamellae(microscope, experiment, [REFERENCE])

    # The run registered the experiment on the microscope, without a GUI.
    assert (microscope.experiment.id, microscope.experiment.name) == (
        experiment.id,
        "records",
    )
    assert microscope.system.info.application == "autolamella"

    # Every saved image names its experiment, item and task: read from the files,
    # after the microscope's own record was cleared, so each kept its own copy.
    lamella = experiment.positions[0]
    entry, stamps = _images(lamella, 0)
    for stamp in stamps:
        assert (stamp.id, stamp.item_id, stamp.item_name) == (
            experiment.id,
            lamella.id,
            lamella.name,
        )
        assert (stamp.task_id, stamp.task_name) == (entry.task_id, REFERENCE)
        assert FibsemExperimentRef.from_dict(stamp.to_dict()) == stamp

    # Out of the task, an image keeps the experiment but claims no item.
    after = _stamped(microscope)
    assert (after.id, after.item_id, after.task_id) == (experiment.id, None, None)

    # The configuration the session ran with is in the experiment folder.
    copy = utils.load_yaml(str(folder / "configuration.yaml"))
    assert copy["version"] == CONFIGURATION_VERSION
    back = SystemSettings.from_dict(copy)
    assert encode(back.to_dict()) == encode(microscope.system.to_dict())
    assert back.stage == microscope.system.stage
    written = (folder / "configuration.yaml").stat().st_mtime_ns

    # A second run: new images carry the new task run, the old ones are unchanged,
    # and an unchanged configuration is not written again.
    run_lamellae(microscope, experiment, [REFERENCE])
    second, stamps = _images(lamella, 1)
    assert {s.task_id for s in stamps} == {second.task_id} != {entry.task_id}
    assert {s.task_id for s in _images(lamella, 0)[1]} == {entry.task_id}
    assert (folder / "configuration.yaml").stat().st_mtime_ns == written

    # A recalibrated holder: the copy is the latest session's, still one file.
    microscope.system.stage.shuttle_pre_tilt = 12.0
    experiment.register_metadata(microscope)
    configs = [p.name for p in folder.iterdir() if p.name.startswith("configuration")]
    assert configs == ["configuration.yaml"]
    now = utils.load_yaml(str(folder / "configuration.yaml"))
    assert SystemSettings.from_dict(now).stage.shuttle_pre_tilt == 12.0


class _FailsAfterAnImage(AutoLamellaTask):
    """A task that acquires one image, then raises."""

    class Config(AutoLamellaTaskConfig):
        task_type = "fails-after-an-image"
        display_name = "Fails after an image"

    def _run(self) -> None:
        self.seen = _stamped(self.microscope)
        raise RuntimeError("the task went wrong")


def test_a_failing_task_stamps_its_images_and_then_clears(microscope, tmp_path):
    """Images from a failed task are the ones worth having; the next image, an
    operator looking at what went wrong, must not claim the failed task."""
    microscope.experiment = FibsemExperimentRef(id="exp-1", name="an-experiment")
    lamella = Lamella(path=str(tmp_path), petname="grand-dodo", number=1)
    task = _FailsAfterAnImage(
        microscope=microscope,
        lamella=lamella,
        config=_FailsAfterAnImage.Config(task_name="Fails"),
    )

    with pytest.raises(RuntimeError, match="went wrong"):
        task.run()

    assert (task.seen.item_name, task.seen.task_id) == (lamella.name, task.task_id)
    after = _stamped(microscope)
    assert (after.id, after.item_id, after.task_id) == ("exp-1", None, None)


def test_an_unsaved_experiment_is_not_written_to(microscope, tmp_path):
    experiment = Experiment(path=tmp_path / "unsaved", name="unsaved")
    experiment.task_protocol = AutoLamellaTaskProtocol()

    experiment.register_metadata(microscope)

    assert microscope.experiment.id == experiment.id
    assert not os.path.exists(experiment.path)


def test_a_configuration_copy_that_cannot_be_written_does_not_fail_registration(
    microscope, experiment
):
    (Path(experiment.path) / "configuration.yaml").mkdir()  # can't be written

    experiment.register_metadata(microscope)

    assert experiment.session is not None
    assert microscope.experiment.id == experiment.id


def test_an_image_from_before_items_has_none():
    legacy = {"id": "exp-1", "name": "an-experiment", "date": 1700000000.0}

    ref = FibsemExperimentRef.from_dict(legacy)

    assert ref.id == "exp-1"
    assert (ref.item_id, ref.item_name, ref.task_id, ref.task_name) == (None,) * 4
