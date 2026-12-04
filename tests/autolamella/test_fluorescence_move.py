"""The fluorescence task images from the lamella's fluorescence pose, or not at all."""

from unittest.mock import MagicMock

import pytest

from fibsem.applications.autolamella.workflows.tasks.acquire_fluorescence import (
    AcquireFluorescenceImageTask,
)
from fibsem.structures.settings import FibsemStagePosition, MicroscopeState
from fibsem.structures.system import DeviceImagingState


def _task(fluorescence_pose, state=DeviceImagingState.READY, orientation=None):
    task = AcquireFluorescenceImageTask.__new__(AcquireFluorescenceImageTask)
    task.lamella = MagicMock(
        fluorescence_pose=fluorescence_pose,
        stage_position=FibsemStagePosition(x=2e-3, y=0, z=0, r=1.9, t=0.3),
    )
    task.lamella.name = "01-lamella"
    task.config = MagicMock(orientation=orientation)
    task.microscope = MagicMock()
    task.microscope.stage_movement.device_imaging_state.return_value = state
    task._stop_event = None
    task.log_status_message = MagicMock()
    return task


def _fm_pose():
    return MicroscopeState(
        stage_position=FibsemStagePosition(x=51e-3, y=0, z=0, r=1.9, t=0.35)
    )


def test_the_stage_goes_to_the_fluorescence_pose():
    pose = _fm_pose()
    task = _task(pose)
    task._move_to_stage_position()
    task.microscope.stage_movement.safe_absolute_stage_movement.assert_called_once_with(
        pose.stage_position
    )


@pytest.mark.parametrize("pose", [None, MicroscopeState(stage_position=None)])
def test_no_fluorescence_position_is_refused_and_nothing_moves(pose):
    task = _task(pose)
    with pytest.raises(ValueError, match="no stage position"):
        task._move_to_stage_position()
    task.microscope.stage_movement.safe_absolute_stage_movement.assert_not_called()


def test_a_pose_the_fm_cannot_see_from_is_refused_not_moved_to_the_beams():
    task = _task(_fm_pose(), state=DeviceImagingState.NEEDS_TRAVEL)
    with pytest.raises(ValueError, match="needs_travel"):
        task._move_to_stage_position()
    stage = task.microscope.stage_movement
    stage.safe_absolute_stage_movement.assert_not_called()
    stage.target_position.assert_not_called()
