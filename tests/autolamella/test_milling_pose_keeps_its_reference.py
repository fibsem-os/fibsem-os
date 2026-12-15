"""A milling pose that moves takes its alignment reference again where it now
is, keeping the old one, so later tasks align to the new position; one that
did not move keeps its reference. Polishing saves a move made during it."""

import os
from copy import deepcopy

import numpy as np
import pytest
from psygnal.containers import EventedDict

from fibsem import acquire
from fibsem.applications.autolamella import poses
from fibsem.applications.autolamella.poses import (
    PREVIOUS_REFERENCE_FILENAME,
    retake_alignment_reference,
    set_lamella_pose,
)
from fibsem.applications.autolamella.structures import (
    AutoLamellaTaskProtocol,
    Experiment,
)
from fibsem.applications.autolamella.workflows.tasks.polishing import (
    MillPolishingTask,
    MillPolishingTaskConfig,
)
from fibsem.structures.image import FibsemImage
from fibsem.structures.settings import BeamType, FibsemRectangle, ImageSettings
from fibsem.workflows.task import (
    ALIGNMENT_REFERENCE_IMAGE_FILENAME,
    ALIGNMENT_REFERENCE_NAME,
)
from tests.fixtures.microscopes import demo_microscope

POLISHING = "Polishing"

microscope = demo_microscope("microscope-configuration.yaml", scope="function")


@pytest.fixture
def lamella(microscope, tmp_path):
    experiment = Experiment(path=tmp_path, name="pose-exp")
    experiment.task_protocol = AutoLamellaTaskProtocol()
    os.makedirs(experiment.path, exist_ok=True)
    config = MillPolishingTaskConfig(task_name=POLISHING)
    experiment.add_new_lamella(microscope.get_state(), EventedDict({POLISHING: config}))
    lamella = experiment.positions[0]
    lamella.path.mkdir(parents=True, exist_ok=True)
    lamella.alignment_area = FibsemRectangle(0.25, 0.25, 0.5, 0.5)
    return lamella


def _take_reference(microscope, lamella) -> FibsemImage:
    settings = ImageSettings(
        resolution=(768, 512),
        dwell_time=1e-6,
        hfw=80e-6,
        beam_type=BeamType.ION,
        save=True,
        path=str(lamella.path),
        filename=ALIGNMENT_REFERENCE_NAME,
        reduced_area=lamella.alignment_area,
    )
    return acquire.acquire_image(microscope, settings)


def _reference(lamella, name=ALIGNMENT_REFERENCE_IMAGE_FILENAME) -> str:
    return os.path.join(str(lamella.path), name)


def _move_stage(microscope, dx: float) -> None:
    position = microscope.stage.position.get_value()
    position.x += dx
    microscope.stage.move_absolute(position)


def test_a_moved_pose_retakes_its_reference_and_keeps_the_old_one(microscope, lamella):
    old = _take_reference(microscope, lamella)
    _move_stage(microscope, 5e-6)

    set_lamella_pose(None, microscope, lamella, "MILLING", microscope.get_state())

    previous = FibsemImage.load(_reference(lamella, PREVIOUS_REFERENCE_FILENAME))
    new = FibsemImage.load(_reference(lamella))
    assert np.array_equal(previous.data, old.data)
    assert new.metadata.image_settings.hfw == pytest.approx(80e-6)
    assert new.metadata.image_settings.beam_type is BeamType.ION
    assert new.metadata.stage_position.x == pytest.approx(
        lamella.milling_pose.stage_position.x
    )


def test_a_pose_set_where_it_was_keeps_its_reference(microscope, lamella):
    _take_reference(microscope, lamella)

    set_lamella_pose(None, microscope, lamella, "MILLING", microscope.get_state())

    assert not os.path.exists(_reference(lamella, PREVIOUS_REFERENCE_FILENAME))


def test_nothing_is_taken_before_setup_took_the_first(microscope, lamella):
    _move_stage(microscope, 5e-6)

    set_lamella_pose(None, microscope, lamella, "MILLING", microscope.get_state())

    assert not os.path.exists(_reference(lamella))


def test_away_from_the_pose_the_reference_is_kept(microscope, lamella):
    _take_reference(microscope, lamella)
    _move_stage(microscope, 20e-6)

    assert retake_alignment_reference(microscope, lamella) is False
    assert not os.path.exists(_reference(lamella, PREVIOUS_REFERENCE_FILENAME))


def test_a_failed_acquisition_puts_the_old_reference_back(
    microscope, lamella, monkeypatch
):
    old = _take_reference(microscope, lamella)
    _move_stage(microscope, 5e-6)

    def fail(*args, **kwargs):
        raise RuntimeError("no beam")

    monkeypatch.setattr(acquire, "acquire_image", fail)
    set_lamella_pose(None, microscope, lamella, "MILLING", microscope.get_state())

    assert np.array_equal(FibsemImage.load(_reference(lamella)).data, old.data)
    assert not os.path.exists(_reference(lamella, PREVIOUS_REFERENCE_FILENAME))


def _polishing(microscope, lamella) -> MillPolishingTask:
    return MillPolishingTask(
        microscope=microscope,
        config=lamella.task_config[POLISHING],
        lamella=lamella,
        task_manager=None,
    )


def test_polishing_saves_a_move_made_during_it(microscope, lamella):
    _take_reference(microscope, lamella)
    beams = deepcopy(lamella.milling_pose.ion_beam)
    arrived = microscope.stage.position.get_value()
    _move_stage(microscope, 4e-6)

    _polishing(microscope, lamella)._keep_moves_made_during_the_task(arrived)

    assert lamella.milling_pose.stage_position.x == pytest.approx(arrived.x + 4e-6)
    assert lamella.milling_pose.ion_beam == beams, "only the stage position"
    assert os.path.exists(_reference(lamella, PREVIOUS_REFERENCE_FILENAME))


def test_polishing_with_no_move_leaves_the_pose(microscope, lamella, monkeypatch):
    called = []
    monkeypatch.setattr(poses, "retake_alignment_reference", called.append)
    before = deepcopy(lamella.milling_pose.stage_position)
    arrived = microscope.stage.position.get_value()

    _polishing(microscope, lamella)._keep_moves_made_during_the_task(arrived)

    assert lamella.milling_pose.stage_position == before
    assert called == []
