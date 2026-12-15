######## POLISHING TASK DEFINITIONS ########

import logging
from copy import deepcopy
from dataclasses import dataclass
from typing import ClassVar, Type

from fibsem.applications.autolamella.poses import set_lamella_pose, stage_moved
from fibsem.applications.autolamella.protocol.constants import MILL_POLISHING_KEY
from fibsem.applications.autolamella.structures import AutoLamellaTaskConfig
from fibsem.applications.autolamella.workflows._default_milling_config import (
    DEFAULT_MILLING_CONFIG,
)
from fibsem.applications.autolamella.workflows.tasks.base import (
    AutoLamellaTask,
)
from fibsem.structures.params import Display, param
from fibsem.structures.settings import FibsemStagePosition
from fibsem.workflows.proposals import MILLING
from fibsem.workflows.task import ALIGNMENT_REFERENCE_IMAGE_FILENAME

logger = logging.getLogger(__name__)


@dataclass
class MillPolishingTaskConfig(AutoLamellaTaskConfig):
    """Configuration for the MillPolishingTask."""

    sync_to_poi: bool = param(
        True,
        doc="Link the milling pattern positions to the point of interest. Pattern positions will update when the POI is updated.",
        display=Display("Link to Point of Interest"),
    )
    task_type: ClassVar[str] = "MILL_POLISHING"

    @property
    def opens_with_reference_alignment(self) -> bool:
        """_run aligns against the stored reference before milling."""
        return True

    display_name: ClassVar[str] = "Polishing"

    def __post_init__(self):
        if self.milling == {}:
            self.milling = deepcopy(
                {MILL_POLISHING_KEY: DEFAULT_MILLING_CONFIG[MILL_POLISHING_KEY]}
            )


class MillPolishingTask(AutoLamellaTask):
    """Task to mill the polishing trench for a lamella."""

    # Work at the microscope with the tools, then Continue: the milling
    # session. What needs a person present when the task is supervised.
    asks = (MILLING,)

    config: MillPolishingTaskConfig
    config_cls: ClassVar[Type[MillPolishingTaskConfig]] = MillPolishingTaskConfig

    def _run(self) -> None:
        """Run the task to mill the polishing trenches for a lamella."""
        # bookkeeping
        image_settings = self.config.imaging

        self._move_to_pose()
        arrived = self.microscope.stage.position.get_value()

        # beam_shift alignment
        self._align_reference_image(ALIGNMENT_REFERENCE_IMAGE_FILENAME)

        self._acquire_reference_image(
            image_settings,
            field_of_view=self.config.milling[MILL_POLISHING_KEY].field_of_view,
        )

        # mill polishing
        self.log_status_message("MILL_LAMELLA", "Milling Polishing Lamella...")
        milling_task_config = self.config.milling[MILL_POLISHING_KEY]
        milling_task_config.alignment.rect = self.lamella.alignment_area

        msg = f"Mill the polishing for {self.lamella.name}."
        milling_task_config = self.update_milling_config_ui(
            milling_task_config, msg=msg
        )
        self.config.milling[MILL_POLISHING_KEY] = deepcopy(milling_task_config)

        self._acquire_set_of_reference_images(image_settings)
        self._keep_moves_made_during_the_task(arrived)

    def _keep_moves_made_during_the_task(self, arrived: FibsemStagePosition) -> None:
        """Save where the stage is now as the milling pose when someone moved
        it during the task, centring the lamella or correcting coincidence by
        hand, so the next polish starts there and aligns to a reference taken
        there. Only the stage position: the pose's beam settings are kept."""
        here = self.microscope.stage.position.get_value()
        if not stage_moved(arrived, here) or self.lamella.milling_pose is None:
            return
        state = deepcopy(self.lamella.milling_pose)
        state.stage_position = here
        set_lamella_pose(None, self.microscope, self.lamella, "MILLING", state)
        logger.info(
            f"{self.lamella.name}: the stage moved during {self.task_name}; "
            f"saved {here.pretty} as its milling pose."
        )
