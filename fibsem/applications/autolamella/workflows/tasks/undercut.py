######## UNDERCUT TASK DEFINITIONS ########

from copy import deepcopy
from dataclasses import dataclass
from typing import ClassVar, List, Literal, Optional, Type

from fibsem import acquire, constants
from fibsem.applications.autolamella.protocol.constants import UNDERCUT_KEY
from fibsem.applications.autolamella.structures import AutoLamellaTaskConfig
from fibsem.applications.autolamella.workflows._default_milling_config import (
    DEFAULT_MILLING_CONFIG,
)
from fibsem.applications.autolamella.workflows.tasks.base import AutoLamellaTask
from fibsem.milling.tasks import FibsemMillingTaskConfig
from fibsem.structures.params import param
from fibsem.structures.settings import BeamType, ImageSettings
from fibsem.workflows.proposals import MILLING


@dataclass
class MillUndercutTaskConfig(AutoLamellaTaskConfig):
    """Configuration for the MillUndercutTask."""

    orientation: Optional[Literal["SEM", "FIB", "MILLING"]] = param(
        "SEM",
        choices=("SEM", "FIB", "MILLING", None),
        doc="The orientation to perform undercut milling in",
    )
    milling_angles: List[float] = param(
        unit=constants.DEGREE_SYMBOL,
        doc="The angles to mill the undercuts at",
        default_factory=lambda: [25, 20],
    )
    task_type: ClassVar[str] = "MILL_UNDERCUT"
    display_name: ClassVar[str] = "Undercut Milling"

    def __post_init__(self):
        if self.milling == {}:
            self.milling = deepcopy(
                {UNDERCUT_KEY: DEFAULT_MILLING_CONFIG[UNDERCUT_KEY]}
            )


class MillUndercutTask(AutoLamellaTask):
    """Task to mill the undercut for a lamella.

    At each undercut angle the ion beam aligns to a reference image taken at
    that angle before the first undercut, then the pattern is milled where the
    config puts it; a supervised run shows it to the operator first.
    """

    # Work at the microscope with the tools, then Continue: the milling
    # session. What needs a person present when the task is supervised.
    asks = (MILLING,)

    config: MillUndercutTaskConfig
    config_cls: ClassVar[Type[MillUndercutTaskConfig]] = MillUndercutTaskConfig

    def _run(self) -> None:
        image_settings = self.config.imaging

        self.log_status_message("MOVE_TO_UNDERCUT", "Moving to Undercut Position...")
        undercut_position = self._get_stage_position_for_orientation(
            self.lamella.stage_position, self.config.orientation
        )
        self.microscope.stage_movement.safe_absolute_stage_movement(undercut_position)

        milling_task_config = self.config.milling[UNDERCUT_KEY]
        undercut_milling_angles = self.config.milling_angles  # deg

        if len(milling_task_config.stages) != len(undercut_milling_angles):
            raise ValueError(
                f"Number of undercut milling angles ({len(undercut_milling_angles)}) "
                f"does not match number of undercut milling stages ({len(milling_task_config.stages)})"
            )

        for i, undercut_milling_angle in enumerate(undercut_milling_angles):
            nid = f"{i + 1:02d}"

            self.log_status_message(
                f"TILT_UNDERCUT_{nid}", f"Tilting to Undercut Position {nid}..."
            )
            self.microscope.stage_movement.move_to_milling_angle(undercut_milling_angle)

            self.log_status_message(
                f"ALIGN_UNDERCUT_{nid}", f"Aligning Undercut Position {nid}..."
            )
            self._align_to_angle_reference(image_settings, nid, milling_task_config)

            self.log_status_message(f"MILL_UNDERCUT_{nid}")
            msg = f"Mill the Undercut for {self.lamella.name}."
            milling_task_config = self.update_milling_config_ui(
                milling_task_config, msg=msg
            )

        self.config.milling[UNDERCUT_KEY] = deepcopy(milling_task_config)

        self._acquire_set_of_reference_images(
            image_settings, filename=f"ref_{self.task_name}_undercut"
        )

    def _align_to_angle_reference(
        self,
        image_settings: ImageSettings,
        nid: str,
        milling_task_config: FibsemMillingTaskConfig,
    ) -> None:
        """Beam-shift align to this angle's ion reference, taking it first when
        the lamella has none: a rerun then lands where the first run milled.
        Its own file, so the lamella's ``ref_alignment`` is left alone."""
        name = f"ref_undercut_{nid}"
        if not (self.path / f"{name}_ib.tif").exists():
            settings = deepcopy(image_settings)
            settings.beam_type = BeamType.ION
            settings.reduced_area = None
            settings.save = True
            settings.hfw = milling_task_config.field_of_view
            settings.path = str(self.path)
            settings.filename = name
            settings.resolution = self._alignment_resolution(BeamType.ION)
            settings.dwell_time = 1e-6
            settings.autocontrast = True
            acquire.acquire_image(self.microscope, settings)
        self._align_reference_image(f"{name}_ib.tif")
        self._acquire_reference_image(
            image_settings,
            filename=f"ref_{self.task_name}_milling_{nid}",
            field_of_view=milling_task_config.field_of_view,
        )
