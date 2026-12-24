######## TASK BASE DEFINITIONS ########


from copy import deepcopy
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    ClassVar,
    List,
    Optional,
    TypeVar,
)

from fibsem.applications.autolamella.structures import (
    AutoLamellaTaskConfig,
    Lamella,
)
from fibsem.fm.structures import ChannelSettings
from fibsem.microscope import FibsemMicroscope
from fibsem.workflows.interaction import (
    INSTRUCTION_TIMEOUT_S,
    SetFluorescenceChannels,
    _abort_requested,
    ask,
)
from fibsem.workflows.site_task import SiteTask

if TYPE_CHECKING:
    from fibsem.applications.autolamella.workflows.tasks.manager import TaskManager

TAutoLamellaTaskConfig = TypeVar(
    "TAutoLamellaTaskConfig", bound="AutoLamellaTaskConfig"
)


class AutoLamellaTask(SiteTask):
    """Base class for AutoLamella tasks: a task on a lamella."""

    config_cls: ClassVar[AutoLamellaTaskConfig]
    config: AutoLamellaTaskConfig

    def __init__(
        self,
        microscope: FibsemMicroscope,
        config: AutoLamellaTaskConfig,
        lamella: Lamella,
        task_manager: Optional["TaskManager"] = None,
    ):
        super().__init__(microscope, config, lamella, task_manager=task_manager)

    @property
    def lamella(self) -> Lamella:
        """The lamella this task runs on: its item."""
        return self.item

    @lamella.setter
    def lamella(self, lamella: Lamella) -> None:
        self.item = lamella

    @property
    def path(self) -> Path:
        """The lamella's folder, which it knows without an experiment."""
        return Path(self.lamella.path)

    def _update_fluorescence_pose(self) -> None:
        """Refresh the lamella's recorded fluorescence pose from the current microscope state.

        The configured objective (focus) position is preserved: get_microscope_state()
        does not capture the objective position, so overwriting the pose here (and
        re-reading the live objective position) would wipe the user's configured
        focus.
        """
        configured_objective_position = (
            self.lamella.fluorescence_pose.objective_position
            if self.lamella.fluorescence_pose is not None
            else None
        )
        self.lamella.fluorescence_pose = self.microscope.get_state()
        self.lamella.fluorescence_pose.objective_position = (
            configured_objective_position
        )
        self.lamella.fluorescence_pose_set_at_fm = True

    def set_fluorescence_channels_ui(
        self, channel_settings: List[ChannelSettings]
    ) -> None:
        """Set the fluorescence channel settings in the fluorescence widget."""
        if self.responder is None:
            return

        ask(
            self.responder,
            SetFluorescenceChannels(channels=deepcopy(channel_settings)),
            abort=lambda: _abort_requested(self.task_manager),
            timeout=INSTRUCTION_TIMEOUT_S,
        )
