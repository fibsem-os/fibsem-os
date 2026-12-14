"""What the App Server's and the Device Server's routes answer, as codec structures.

A route declares its class as ``response_model``, so ``/openapi.json`` describes
it, and returns ``answer(value)``: what ``fibsem.codec.encode`` writes, the one
encoder for files and the wire. A field typed ``Any`` is a value the device or
service declares itself (``type_path`` names its type).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, Generic, List, Optional, TypeVar

from fibsem.analysis.answers import (  # noqa: F401 - route models, by name too
    ImageDrawn,
    ImageMeasured,
    ImagePairDrawn,
    ImageShift,
    PixelPoint,
    SavedImageMetadata,
    SavedImagePixels,
    SavedImagePosition,
    Thickness,
)
from fibsem.api.report import ReportedSession
from fibsem.codec import encode, saved
from fibsem.config import NotificationPreferences
from fibsem.control import InControl
from fibsem.geometry.stage_places import StageMapPlaces
from fibsem.inference.answers import (  # noqa: F401 - route models, by name too
    ImageSegmented,
    ImageSites,
    ModelList,
    ModelsUnloaded,
)
from fibsem.knowledge import Entry as KnowledgeEntryFile
from fibsem.knowledge import Row as KnowledgeRow
from fibsem.structures.params import Limits
from fibsem.structures.settings import (
    FibsemRectangle,
    FibsemStagePosition,
    MicroscopeState,
    Point,
)
from fibsem.structures.sites import SiteCandidate
from fibsem.workflows.outputs import RunFiles, StackSlice
from fibsem.workflows.progress_line import ProgressLine

if TYPE_CHECKING:
    from fastapi.responses import JSONResponse


def answer(value: Any, type_: Any = None, status_code: int = 200) -> JSONResponse:
    """*value* as a route's JSON answer, written as *type_* when that isn't its
    own class (a dict of descriptions)."""
    # Here, not at the top: the window imports these classes without the server.
    from fastapi.responses import JSONResponse

    return JSONResponse(encode(value, type_), status_code=status_code)


def answer_class(returns: Any, answer_types: Dict[type, type]) -> Any:
    """The class an app answers for *returns*: its own subclass of a base class
    it maps (*answer_types*, `AppContext.answer_types`), and a generic answer
    of one (`ItemEdit`) with the app's classes in it."""
    if returns in answer_types:
        return answer_types[returns]
    parameters = getattr(returns, "__parameters__", ())
    if parameters:
        return returns[
            tuple(answer_types.get(p.__bound__, p.__bound__) for p in parameters)
        ]
    return returns


# The HTTP status each kind of refusal answers.
REFUSAL_STATUS = {
    "not_found": 404,
    "invalid": 422,
    "invalid_value": 422,
    "missing_field": 422,
    "task_running": 409,
    "not_pending": 409,
    "not_running": 409,
    "already_queued": 409,
    "stale_config": 409,
    "invalid_patch": 422,
    "stale_proposal": 409,
    "fixed": 409,
    "refused": 409,
    "no_experiment": 409,
    "not_allowed": 403,
}


@dataclass
class Refusal:
    """Why a route did nothing, answered as an HTTP error: ``error_type`` picks
    the status (`REFUSAL_STATUS`), and the names there are ride along
    (``item_names``, ``task_names``, ...)."""

    error_type: str
    message: str
    names: Dict[str, Any] = field(default_factory=dict)

    @property
    def status(self) -> int:
        return REFUSAL_STATUS.get(self.error_type, 422)

    @property
    def detail(self) -> Dict[str, Any]:
        return {"error_type": self.error_type, "message": self.message, **self.names}


def refused(error_type: str, message: str, **names: Any) -> Refusal:
    return Refusal(error_type, message, names)


def no_experiment() -> Refusal:
    return Refusal("no_experiment", "No experiment is loaded.")


def stale_config() -> Refusal:
    return Refusal(
        "stale_config",
        "The config changed since your read; re-read "
        "it and write the patch against the current version.",
    )


def invalid_patch(message: str, path: Optional[str] = None) -> Refusal:
    """A patch that can't be applied, and the dotted *path* at fault."""
    return Refusal("invalid_patch", message, {"path": path})


def refusal_of(result: Any, error_type: str = "not_found"):
    """An engine edit's answer as its refusal; *result* itself when it applied.
    The engine says ``stale``, ``invalid_patch`` (with its ``path``), or
    ``applied: False`` with an ``error``; a refusal that names no type is
    *error_type*, and the names there are ride along."""
    if isinstance(result, Refusal):
        return result
    if result.get("stale"):
        return stale_config()
    if result.get("invalid_patch"):
        return invalid_patch(result["invalid_patch"], result.get("path"))
    if result.get("applied") or not result.get("error"):
        return result
    names = {k: v for k, v in result.items() if k.endswith(("_names", "_paths"))}
    return refused(result.get("error_type") or error_type, result["error"], **names)


@dataclass
class Status:
    status: str = "ok"


# --- The microscope as a whole ---


@dataclass
class Fitted:
    """What the instrument answered is fitted, at connect."""

    manipulator: bool = False


@dataclass
class MicroscopeInfo:
    manufacturer: str
    model: str
    serial_number: str
    software_version: str
    fitted: Fitted
    # The system configuration, in its file's shape.
    system: Dict[str, Any] = field(default_factory=dict)
    # The FM camera's tilt from the electron column in degrees, and whether the
    # configuration states it ("file") or it is worked out ("derived"); None
    # without an FM.
    fm_camera_tilt: Optional[Dict[str, Any]] = None


@dataclass
class StateAnswer:
    microscope_state: MicroscopeState


@dataclass
class ControlView:
    in_control: Optional[InControl]
    yours: bool


@dataclass
class LeaseTaken:
    lease: str
    idle_s: float


@dataclass
class Released:
    released: bool


@dataclass
class LendEnded:
    ended: bool


# --- Devices and services ---


@dataclass
class ParameterDescription:
    type: str
    unit: Optional[str]
    limits: Optional[Limits]
    choices: Optional[List[Any]]
    settable: bool
    # The value's type as its path, so a client reads it as that type.
    type_path: Optional[str] = None
    display: Optional[Dict[str, Any]] = None
    native_max: Optional[float] = None
    native_unit: Optional[str] = None
    # [band centre nm, maximum] pairs, for a light with one source per band.
    native_max_by_band: Optional[List[List[float]]] = None
    # Whether the agent may set it; None where the server has no blocklist.
    agent: Optional[bool] = None
    # Why it can't be set now, when it can at other times.
    reason: str = ""


@dataclass
class QueryDescription:
    signature: str
    # JSON Schema of the arguments (`fibsem.schema`).
    arguments: Dict[str, Any]
    returns: Optional[str]
    available: bool
    # Why it is not available now, when it says.
    reason: str = ""


@dataclass
class CommandDescription(QueryDescription):
    agent: Optional[bool] = None
    # Answered at once with a run on the App Server.
    long: bool = False
    # A safety action (`command`'s ``safety``): it runs during a Safety Halt,
    # and takes no control of the microscope.
    safety: bool = False
    # Its button pinned on the Agent page ("Close valves"); empty for none.
    label: str = ""


@saved(keys={"class_": "class"})
@dataclass
class DeviceDescription:
    name: str
    class_: str
    driver: Optional[str]
    type: Optional[str]
    parameters: Dict[str, ParameterDescription]
    commands: Dict[str, CommandDescription]
    queries: Dict[str, QueryDescription]
    facts: Dict[str, Any]


@dataclass
class ValueAnswer:
    value: Any


@dataclass
class Values:
    values: Dict[str, Any]
    # The parameters this backend lacks.
    unavailable: List[str]


@dataclass
class MetadataAnswer:
    limits: Optional[Limits]
    choices: Optional[List[Any]]
    settable: bool
    native_max: Optional[float]
    native_unit: Optional[str]
    reason: str = ""
    native_max_by_band: Optional[List[List[float]]] = None


@dataclass
class ResultAnswer:
    result: Any


@dataclass
class RunAnswer:
    """A long command's run (`fibsem.devices.runs.Run`)."""

    run_id: str
    service: str
    command: str
    started_at: str
    state: str
    ended_at: Optional[str] = None
    result: Any = None
    # How it failed: error_type and message, as a refusal says them, and the
    # status that refusal answers (409 for a grid not in the inventory).
    error: Optional[Dict[str, Any]] = None
    status_code: Optional[int] = None


@dataclass
class RunEnvelope:
    run: RunAnswer


# --- The microscope connection (the operator's) ---


@dataclass
class ConnectedConfiguration:
    """The configuration connected: a microscope's, or only devices' (``instrument``
    ``devices``, with no manufacturer)."""

    name: Optional[str] = None
    path: Optional[str] = None
    manufacturer: Optional[str] = None
    model: Optional[str] = None
    address: Optional[str] = None
    instrument: str = "fibsem"
    devices: List[str] = field(default_factory=list)


@dataclass
class ConfigurationOption:
    name: str
    default: bool = False


@dataclass
class ConnectionView:
    """Whether a microscope is connected, what a connect is doing now
    (``connecting``) or why the last one failed (``error``), and the
    configurations it can connect with."""

    connected: bool
    connecting: Optional[str] = None
    error: Optional[str] = None
    configuration: Optional[ConnectedConfiguration] = None
    configurations: List[ConfigurationOption] = field(default_factory=list)
    # The last connect started here, as a long command's run.
    run: Optional[RunAnswer] = None


@dataclass
class DeviceHealth:
    ok: bool
    detail: Optional[str] = None


@dataclass
class Health:
    ok: bool
    devices: Dict[str, DeviceHealth]
    # The program answering, its fibsem version and the version of its routes
    # (`fibsem.server.devices.DEVICE_API_VERSION`); absent from an older server.
    program: Optional[str] = None
    version: Optional[str] = None
    api_version: Optional[str] = None
    # A Device Server's Safety Halt (its reason), and what was stopped when contact
    # with the App Server was last lost (`fibsem.server.device_contact`); None
    # when neither, and absent from a server without the link.
    halted: Optional[str] = None
    lost_contact: Optional[str] = None
    # The name of the computer it serves from: its file's ``info.name``, else
    # the computer's own name; absent from an older server.
    computer: Optional[str] = None


@dataclass
class CallRunning:
    """A call on a device running now (`fibsem.devices.heard`)."""

    call: str
    since: float
    # A long command (a mill), which may run for minutes.
    long: bool = False


@dataclass
class LastHeard:
    """When a device was last heard from, from the calls a run made to it: the
    last that came back, the last that failed in the driver or the hardware
    (refusals don't count), and those running now."""

    last_ok: Optional[float] = None
    last_error: Optional[str] = None
    last_error_call: Optional[str] = None
    last_error_at: Optional[float] = None
    running: List[CallRunning] = field(default_factory=list)


@dataclass
class InstrumentHealth:
    """The App Server's ``/microscope/health``: the connection, the Safety
    Halt's reason while one is set, and when each device and service was last
    heard from. Read from what the server holds, never from the hardware."""

    connected: bool
    connecting: Optional[str] = None
    error: Optional[str] = None
    halted: Optional[str] = None
    devices: Dict[str, LastHeard] = field(default_factory=dict)
    services: Dict[str, LastHeard] = field(default_factory=dict)


# --- The app's experiment and workflow (/app) ---
#
# A read with nothing to read is refused (`Refusal`): 409 ``no_experiment`` with
# no experiment open, 404 ``not_found`` for a name that isn't there, with the
# names there are.


@dataclass
class ExperimentRef:
    name: str
    path: str
    num_items: int
    # The sample, from the experiment's metadata ("" when nobody has named it).
    sample: str = ""
    # The experiment's own id, which a rename or a move does not change.
    id: str = ""


@dataclass
class Asking:
    """A proposal a task is stopped on."""

    item_id: str
    item_name: str
    task_name: str
    proposal_id: str


@dataclass
class RunFailed:
    """The run's last failed task, or why it stalled: kept until the next run."""

    what: str
    message: str
    at: Optional[str] = None
    # how many of the run's tasks failed
    count: int = 1


@dataclass
class RunEnded:
    """How the last run ended: completed, cancelled, stalled or failed, and
    why when it fell short. Kept until the next run starts."""

    ended: str
    why: str = ""


@dataclass
class WorkflowState:
    running: bool
    # idle, starting, running, waiting (between tasks), held (until someone
    # answers) or stopping (a stop was asked; the task is unwinding)
    phase: str = "idle"
    current_task: Optional[str] = None
    current_item: Optional[str] = None
    # when the current task started, for its clock
    task_started: Optional[str] = None
    # the task's place in the live queue, 1-based, of queue_total
    queue_position: Optional[int] = None
    queue_total: Optional[int] = None
    queue_version: Optional[int] = None
    iteration: Optional[int] = None
    # what the task or the run is doing now: "Aligning", "Loading grid G2..."
    step: Optional[str] = None
    # what releases a held run, and since when
    waiting_on: Optional[str] = None
    waiting_since: Optional[str] = None
    failed: Optional[RunFailed] = None
    asking: List[Asking] = field(default_factory=list)
    # how the last run ended, once it has, until the next starts
    last_run: Optional[RunEnded] = None


@dataclass
class AppStatus:
    microscope_connected: bool
    experiment: Optional[ExperimentRef]
    workflow: WorkflowState
    # measurable progress on the microscope: milling, tiles, a spot burn, FM
    progress: Optional[ProgressLine] = None
    # who holds the microscope, doing what, when it is not the run
    in_control: Optional[InControl] = None


@dataclass
class QueueEntry:
    id: str
    item_name: str
    task_name: str
    status: str


@dataclass
class Queue:
    version: Optional[int] = None
    items: List[QueueEntry] = field(default_factory=list)


@dataclass
class SummaryRow:
    """One item of the experiment, as every app's summary has it. An app adds
    its own facts in a subclass."""

    experiment_name: str
    item_name: str
    item_id: str
    is_failure: bool
    last_completed_task: Optional[str] = None
    last_completed_at: Optional[str] = None


@dataclass
class ExperimentSummary:
    items: List[SummaryRow] = field(default_factory=list)


@dataclass
class HistoryRow:
    """One run of a task on an item, oldest first."""

    item_name: str
    item_id: str
    task_name: str
    task_id: str
    task_type: str
    task_status: str
    task_status_message: str
    iteration: Optional[int] = None
    start_timestamp: Optional[str] = None
    end_timestamp: Optional[str] = None
    completed_at: Optional[str] = None
    duration: Optional[float] = None


@dataclass
class TaskHistory:
    items: List[HistoryRow] = field(default_factory=list)


@dataclass
class ItemRead:
    """A read of one item."""

    item_name: str


@dataclass
class ItemDetail(ItemRead):
    """An item's durable facts. An app adds its own in a subclass."""

    id: Optional[str] = None
    description: Optional[str] = None
    # metres, in the milling coordinate system (+y up, origin centre)
    poi: Optional[Point] = None
    # fractions of the FIB frame, origin top-left
    alignment_area: Optional[FibsemRectangle] = None
    # where each pose puts the stage, None for a pose with no position
    poses: Dict[str, Optional[FibsemStagePosition]] = field(default_factory=dict)
    # the item document's version: patches echo it
    version: Optional[str] = None


@dataclass
class TaskOutputs(ItemRead):
    completed_tasks: List[str] = field(default_factory=list)
    # each run in order, with its existing files by role (basenames)
    tasks: List[RunFiles] = field(default_factory=list)


@dataclass
class ItemStack(ItemRead):
    """The images an item's runs recorded under one role, as a stack."""

    role: Optional[str] = None
    slices: List[StackSlice] = field(default_factory=list)


@dataclass
class PixelSize:
    x: Optional[float] = None
    y: Optional[float] = None


@dataclass
class ImagePayload:
    """A JPEG preview with the scale facts to map coordinates onto it."""

    image_b64_jpeg: str
    # the preview's size
    width: int
    height: int
    # the source image's size
    full_width: Optional[int] = None
    full_height: Optional[int] = None
    beam_type: Optional[str] = None
    hfw: Optional[float] = None
    # metres per source pixel, and per preview pixel
    pixelsize: Optional[PixelSize] = None
    preview_pixelsize: Optional[float] = None
    acquired_at: Optional[str] = None
    # what the bar under the image says, and its scalebar
    # (`fibsem.server.image_payloads.image_info`); only where an answer adds it
    info: Optional[Dict[str, Any]] = None


@dataclass
class DisplayImages:
    sem: Optional[ImagePayload] = None
    fib: Optional[ImagePayload] = None
    # the FM's latest frame, in its channel's colour; fm_available is False on a
    # microscope without an FM
    fm: Optional[ImagePayload] = None
    fm_available: bool = False
    # each imaging device's latest image, by the device's name: the beams',
    # and those of an instrument with no FIB/SEM
    devices: Dict[str, ImagePayload] = field(default_factory=dict)


@dataclass
class FileEntry:
    name: str
    path: str
    kind: str
    size: Optional[int]
    modified: str
    # for a folder, where the images are under it
    images: Optional[int] = None


@dataclass
class FolderListing:
    root: str
    dir: str
    entries: List[FileEntry]


@dataclass
class RunSummary:
    # the last run's outcome table, a row per item; its columns are the run's
    items: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class ProtocolTask:
    """A task's plan entry (``TaskPlan``); its config is looked up by name."""

    name: str
    attention: Optional[str] = None
    requires: List[str] = field(default_factory=list)
    required: Optional[bool] = None
    scheduled_at: Optional[str] = None


@dataclass
class ProtocolView:
    """The workflow's tasks in order. An app adds its own in a subclass."""

    name: Optional[str] = None
    tasks: List[ProtocolTask] = field(default_factory=list)


@dataclass
class LogRecord:
    time: str
    level: str
    # one line, or a record's lines with what was logged under it
    text: Optional[str] = None
    lines: Optional[List[str]] = None
    # From the JSON log, when it was read: the agent's call that caused the
    # line, who acted, the agent's name, and the item and task running.
    call_id: Optional[str] = None
    actor: Optional[str] = None
    agent: Optional[str] = None
    item: Optional[str] = None
    task: Optional[str] = None


@dataclass
class LogRead:
    records: List[LogRecord] = field(default_factory=list)
    since: Optional[str] = None
    until: Optional[str] = None
    level: Optional[str] = None
    truncated: Optional[bool] = None
    read_from: Optional[str] = None


@dataclass
class TaskConfigRead:
    """A task's config document, at the protocol's level or an item's, with the
    version a patch echoes."""

    task_name: Optional[str] = None
    item_name: Optional[str] = None
    level: Optional[str] = None
    version: Optional[str] = None
    config: Optional[Dict[str, Any]] = None


@dataclass
class ItemHistory:
    item_name: str
    # the filter shown (`history_rows.HistoryFilter`), the tasks run, and
    # how many runs before it filtered
    filter: Optional[Dict[str, Any]] = None
    tasks: List[str] = field(default_factory=list)
    total: Optional[int] = None
    # each run shown (`history_rows.run_record`), files relative to the experiment
    runs: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class GridSummary:
    name: str
    id: str
    description: str
    quality: str
    status: str
    is_failure: bool
    current_task: Optional[str] = None
    completed_tasks: List[str] = field(default_factory=list)
    last_completed_task: Optional[str] = None
    num_items: int = 0
    # each overview role's latest file (a basename)
    overviews: Dict[str, str] = field(default_factory=dict)
    # the same files' paths in the experiment, as the files routes take them
    overview_paths: Dict[str, str] = field(default_factory=dict)


@dataclass
class Grids:
    items: List[GridSummary] = field(default_factory=list)


@dataclass
class GridDetail(GridSummary):
    """A grid's summary, every task run with its files, and its items."""

    tasks: List[RunFiles] = field(default_factory=list)
    items: List[str] = field(default_factory=list)


@dataclass
class OverviewStagePosition:
    grid_name: str
    grid_id: str
    filename: str
    stage_position: FibsemStagePosition


@dataclass
class GridMarker:
    item_name: str
    # source-image pixels, origin top-left, +y down
    x: float
    y: float
    inside: bool
    is_completed: bool
    is_failure: bool
    last_completed_task: Optional[str] = None


@dataclass
class Unplaced:
    item_name: str
    reason: str


@dataclass
class SiteMarker:
    name: str
    x: float
    y: float
    inside: bool
    state: Optional[str] = None
    score: Optional[float] = None
    item_name: Optional[str] = None


@dataclass
class GridMarkers:
    grid_name: Optional[str] = None
    filename: Optional[str] = None
    # the overview's scale block (`fibsem.api.images.image_metadata`)
    image: Optional[Dict[str, Any]] = None
    convention: Optional[str] = None
    markers: List[GridMarker] = field(default_factory=list)
    unplaced: List[Unplaced] = field(default_factory=list)
    linked: Optional[bool] = None
    reason: Optional[str] = None
    # the grid's candidate sites (sites.yaml) that could be placed
    sites: List[SiteMarker] = field(default_factory=list)


# --- Replay: what an experiment recorded, step by step ---


@dataclass
class ReplayRow:
    """One recorded action, in time order."""

    index: int
    time: str
    kind: str
    summary: str
    item: Optional[str] = None
    item_type: Optional[str] = None
    task: Optional[str] = None
    step: Optional[str] = None
    # "task", "agent" or "operator"; None when the record doesn't say
    actor: Optional[str] = None
    duration: Optional[float] = None


@dataclass
class ReplayTimeline:
    # the file it was read from: events.jsonl, or the log
    source: Optional[str] = None
    start: Optional[str] = None
    end: Optional[str] = None
    counts: Dict[str, int] = field(default_factory=dict)
    events: List[ReplayRow] = field(default_factory=list)


@dataclass
class ReplayMillingStage:
    name: str
    # the stage being milled at this moment
    current: bool = False
    # pattern outlines, each a list of [x, y]; a ring of more than two points
    # closes on itself
    outlines: List[List[List[float]]] = field(default_factory=list)


@dataclass
class ReplayImage:
    """An image shown at a moment of the replay, with what is drawn over it.
    Overlay coordinates are fractions of the image, origin top-left, +y down."""

    # relative to the experiment folder, for /app/experiment/files
    path: str
    time: str
    item: Optional[str] = None
    # acquisitions since this one that weren't saved
    unsaved_since: int = 0
    milling: List[ReplayMillingStage] = field(default_factory=list)
    spots: List[List[float]] = field(default_factory=list)
    # a question's or decision's values: points [x, y], areas [left, top, w, h]
    proposed: List[List[float]] = field(default_factory=list)
    decided: List[List[float]] = field(default_factory=list)
    areas_proposed: List[List[float]] = field(default_factory=list)
    areas_decided: List[List[float]] = field(default_factory=list)


@dataclass
class ReplayStage:
    """Where the stage was at a recorded action, as the stage card draws it:
    angles in degrees, the map in metres (``StageMapPlaces``)."""

    # "SEM", "FIB", "MILLING", "FM" or None between orientations
    orientation: Optional[str] = None
    # the slot whose grid the stage was over
    grid: Optional[str] = None
    milling_angle: Optional[float] = None
    # the side view: the stage's tilt, the shuttle's pre-tilt and the ion column's
    stage_tilt: Optional[float] = None
    pre_tilt: float = 0.0
    column_tilt: float = 0.0
    # turned a half turn from the rotation reference, so the side view is drawn mirrored
    mirrored: bool = False
    # an FM objective under the stage (an Arctis), and whether it was inserted
    objective_below: bool = False
    objective_inserted: bool = False
    map: Optional[StageMapPlaces] = None


@dataclass
class ReplayView:
    """The instrument at one recorded action."""

    index: int = 0
    event: Optional[ReplayRow] = None
    sem: Optional[ReplayImage] = None
    fib: Optional[ReplayImage] = None
    # a fluorescence stack's path, for /app/experiment/files
    fm: Optional[str] = None
    stage_position: Optional[Dict[str, Any]] = None
    stage: Optional[ReplayStage] = None


@dataclass
class ProtocolFile:
    name: str
    path: str
    default: bool


@dataclass
class ProtocolFiles:
    folder: Optional[str]
    protocols: List[ProtocolFile] = field(default_factory=list)


@dataclass
class ExperimentEntry:
    name: str
    path: str
    # its folder under the experiments folder, as loads and reads take it
    relative_path: Optional[str]
    app: Optional[str]
    created_at: Optional[str]
    num_items: int
    available: bool
    instrument_model: Optional[str] = None
    instrument_serial: Optional[str] = None
    operator: Optional[str] = None
    software_version: Optional[str] = None


@dataclass
class RecentExperiments:
    items: List[ExperimentEntry]


@dataclass
class SavedExperiments:
    folder: str
    items: List[ExperimentEntry]


@dataclass
class ExportFieldRow:
    """One value an export's bar can show (`fibsem.imaging.export.ExportField`)."""

    key: str
    name: str
    # printed before the value; empty for one that reads as itself
    label: str
    value: str
    # what the label stands for
    title: str


@dataclass
class ExportChannel:
    name: str
    color: str  # #rrggbb


@dataclass
class ImageExportForm:
    """What the image export offers for one image: its starting options
    (`ExportOptions`) and every value its bar can show."""

    path: str
    kind: str
    width: int
    height: int
    pixel_size: Optional[float]
    adjustable: bool
    auto_contrast: List[float]
    options: Dict[str, Any]
    default_provenance: List[str]
    fields: List[ExportFieldRow]
    provenance: List[ExportFieldRow]
    channels: List[ExportChannel]
    scalebar_locations: List[str]
    formats: List[str]


@dataclass
class AnimationFrameRow:
    """One frame of an item's animation: a task, the beams it can draw, its
    files in the experiment."""

    index: int
    title: str
    beams: List[str]
    paths: List[str]
    fluorescence: List[str]


@dataclass
class AnimationFrames:
    item_name: str
    frames: List[AnimationFrameRow]
    # `AnimationOptions` as a new animation starts
    options: Dict[str, Any]
    beams: List[str]
    magnifications: List[str]
    formats: List[str]


@dataclass
class FileRead:
    """One file of an experiment as its kind reads: a folder as its listing,
    text as text, an image as a preview, anything else as its entry."""

    path: Optional[str] = None
    name: Optional[str] = None
    kind: Optional[str] = None
    size: Optional[int] = None
    modified: Optional[str] = None
    images: Optional[int] = None
    # a folder
    root: Optional[str] = None
    dir: Optional[str] = None
    entries: Optional[List[FileEntry]] = None
    # text
    text: Optional[str] = None
    truncated: Optional[bool] = None
    # an image: its metadata and its preview (`fibsem.server.files.read`)
    summary: Optional[Dict[str, Any]] = None
    preview: Optional[Dict[str, Any]] = None
    # cells cropped by name: each its name, centre stage position and preview
    crops: Optional[List[Dict[str, Any]]] = None


@dataclass
class Proposals:
    # each pending proposal (`Proposal.to_dict`) with its item, task, ids and
    # the reference image its values sit on
    proposals: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class Events:
    available: bool
    # each event record (`fibsem.workflows.events`)
    events: List[Dict[str, Any]] = field(default_factory=list)
    latest_seq: Optional[int] = None
    stream: Optional[str] = None
    oldest_available: Optional[int] = None
    # asked with `after`: whether every event after that one is here
    resumed: Optional[bool] = None
    # asked with format=lines: each event as one line, in place of events
    lines: Optional[List[str]] = None
    # asked with a limit: how many more events matched that it left out
    cut: Optional[int] = None


@dataclass
class OneEvent:
    # the event record in full (`fibsem.workflows.events`)
    event: Dict[str, Any]


@dataclass
class EventHistory:
    events: List[Dict[str, Any]] = field(default_factory=list)
    # the offset to pass back as before for the page before this one
    start: Optional[int] = None


@dataclass
class MarkersDrawn:
    image: str
    path: str
    items: List[str]
    plot: Dict[str, str]
    grid_name: Optional[str] = None
    linked: Optional[bool] = None
    reason: Optional[str] = None


@dataclass
class ItemMillingDrawn:
    item_name: str
    task_names: List[str]
    # The ion image drawn on, and the picture saved beside it.
    image: str
    path: str
    # The stages drawn in colour, and those drawn behind them.
    stages: List[str]
    background: List[str]
    plot: Dict[str, str]


@dataclass
class MillingOnOverview:
    # The overview drawn on and the picture saved, relative to the experiment.
    image: str
    path: str
    grid_name: Optional[str]
    task_names: List[str]
    # Per item: what its patterns were placed from (its FIB image, or its
    # milling pose), the kinds drawn, its footprint's box on the sample
    # surface and its nearest neighbour.
    items: List[Dict[str, Any]]
    # The two items whose footprints come nearest; None with one item.
    closest: Optional[Dict[str, Any]]
    unplaced: List[Dict[str, str]]
    caveats: List[str]
    plot: Dict[str, str]


@dataclass
class PlanStep:
    grid: str
    step: str


@dataclass
class GridPlan:
    screen_all: Optional[bool] = None
    task_names: Optional[List[str]] = None
    grid_names: Optional[List[str]] = None
    note: Optional[str] = None
    steps: List[PlanStep] = field(default_factory=list)
    # seconds of work, and each task's count and seconds
    estimate: Optional[Dict[str, Any]] = None


@dataclass
class RunStep:
    item: str
    task: str


@dataclass
class RunEstimateView:
    """A lamella run's steps in queue order and its estimate, or for an
    addition to the running queue what it adds and delays."""

    add: Optional[bool] = None
    run_next: Optional[bool] = None
    steps: List[RunStep] = field(default_factory=list)
    already_queued: List[str] = field(default_factory=list)
    # work and hold seconds, expected finish, and each task's count and seconds
    estimate: Optional[Dict[str, Any]] = None
    # work and delay seconds, finish before and after, hold seconds
    addition: Optional[Dict[str, Any]] = None


@dataclass
class KnowledgeIndex:
    """The knowledge base's index, newest first, and the samples and playbooks
    it has entries for."""

    entries: List[KnowledgeRow] = field(default_factory=list)
    samples: List[str] = field(default_factory=list)
    playbooks: List[str] = field(default_factory=list)


@dataclass
class KnowledgePicture:
    """One image an entry cites, by name; asked for, its preview."""

    name: str
    preview: Optional[Dict[str, Any]] = None


@dataclass
class KnowledgeEntry:
    """One knowledge entry, and its images as pictures when asked for."""

    entry: KnowledgeEntryFile
    pictures: Optional[List[KnowledgePicture]] = None


@dataclass
class KnowledgeRemoved:
    """The entry the operator removed, as it was."""

    removed: bool
    entry: KnowledgeEntryFile


@dataclass
class Item:
    """One playbook, skill or subagent in the list."""

    name: str
    description: Optional[str] = None
    # The lab has its own; it is the one used.
    lab: bool = False
    # fibsemOS ships one by that name.
    shipped: bool = False


@dataclass
class LibraryIndex:
    """The playbooks, skills or subagents (*kind*): the shipped and the lab's own."""

    kind: str
    items: List[Item] = field(default_factory=list)


@dataclass
class TaggedNotes:
    """The newest notes of each tag asked for, from the whole record
    (`fibsem.server.notes`): each ``{tag, id, timestamp, text}``, with
    ``item_name`` and ``evidence`` when it named them; by tag as asked,
    newest first. ``missing``: the tags with no note on the record."""

    notes: List[Dict[str, Any]] = field(default_factory=list)
    missing: List[str] = field(default_factory=list)


@dataclass
class Recorded:
    """A note, a message or evidence put on the record; for a message, its
    ``id``; for evidence, its record (`fibsem.ai.agent.evidence.save`)."""

    recorded: bool
    evidence_id: Optional[str] = None
    image: Optional[str] = None
    uploaded: Optional[bool] = None
    id: Optional[str] = None
    source: Optional[str] = None
    marks: Optional[Any] = None
    item_name: Optional[str] = None
    created_at: Optional[str] = None
    by: Optional[str] = None
    channels: Optional[List[str]] = None


# --- Edits to the experiment and the run ---
#
# An edit answers ``applied`` and, when it changed a file, ``saved``. A
# refusal is an HTTP error (`Refusal`).


@dataclass
class Edit:
    applied: bool = False
    saved: Optional[bool] = None
    save_error: Optional[str] = None


@dataclass
class Decided(Edit):
    synced_tasks: Optional[List[str]] = None


@dataclass
class RunStarted:
    started: bool
    grid_names: Optional[List[str]] = None
    screen_all: Optional[bool] = None
    # a grid run's steps in order
    plan: Optional[List[PlanStep]] = None


@dataclass
class SimpleLamella:
    """A lamella in simple mode: how far it got, whether it was approved or
    left out, its settings, and how each step's list shows it (a chip's word,
    tone and line)."""

    name: str
    id: str
    stage: str
    approved: bool
    skipped: bool
    customised: bool
    settings: Optional[Dict[str, Any]]
    placement: Dict[str, Any]
    mill: Dict[str, Any]
    polish: Dict[str, Any]
    review: Dict[str, Any]


@dataclass
class SimpleState:
    """The protocol's lamella settings and its tasks by step, and each lamella."""

    protocol: str
    supported: bool
    settings: Optional[Dict[str, Any]]
    phases: Dict[str, List[str]]
    running: bool
    lamellae: List[SimpleLamella]


@dataclass
class SimpleSite:
    """A lamella's settings, and where its stages and handles sit on its last FIB
    image, in that image's pixels (None with no image)."""

    settings: Dict[str, Any]
    image: Optional[str]
    outlines: Optional[Dict[str, Any]]


@dataclass
class SimpleCorrelation:
    """What a lamella's correlation starts from: its FIB image and FM stack
    (paths in the experiment), and its last run's points and RMS error."""

    fib: Optional[str]
    fm: Optional[str]
    run: Optional[str]
    fib_points: List[List[float]]
    fm_points: List[List[float]]
    poi_points: List[List[float]]
    rms_error_px: Optional[float]


@dataclass
class Requeued:
    queued: bool
    item_id: Optional[str] = None
    item_name: Optional[str] = None
    task_name: Optional[str] = None
    queue_version: Optional[int] = None


@dataclass
class QueueEdited(Edit):
    changed: Optional[bool] = None
    item_id: Optional[str] = None
    item_name: Optional[str] = None
    task_name: Optional[str] = None
    action: Optional[str] = None
    queue_version: Optional[int] = None


@dataclass
class QueuedGridStep:
    item_id: str
    grid_name: str
    step: str


@dataclass
class GridTasksQueued:
    queued: bool
    added: List[QueuedGridStep] = field(default_factory=list)
    queue_version: Optional[int] = None


@dataclass
class Stopped:
    """A stop; ``stopped`` false with ``reason`` when nothing was running,
    which a stop does not refuse."""

    stopped: bool
    reason: Optional[str] = None
    item_name: Optional[str] = None
    task_name: Optional[str] = None


@dataclass
class TaskEdit(Edit):
    """An edit to the workflow's tasks: the task, and the tasks in order."""

    task_name: Optional[str] = None
    task_names: Optional[List[str]] = None
    supervise: Optional[bool] = None
    scheduled_at: Optional[str] = None
    task_type: Optional[str] = None
    requires: Optional[List[str]] = None
    required: Optional[bool] = None


@dataclass
class OptionsSet(Edit):
    turn_beams_off: Optional[bool] = None
    show_run_summary: Optional[bool] = None
    return_to_safe_position: Optional[bool] = None


@dataclass
class LamellaDefaultsSet(Edit):
    lamella_defaults: Optional[Dict[str, Any]] = None


@dataclass
class ProtocolSaved:
    saved: bool
    name: str
    path: str


@dataclass
class Change:
    path: str
    old: Any = None
    new: Any = None


@dataclass
class ConfigEdit(Edit):
    """A patch to a task config, or its milling stages reordered, against
    the version read: each value changed, and the new version."""

    task_name: Optional[str] = None
    item_name: Optional[str] = None
    changes: List[Change] = field(default_factory=list)
    version: Optional[str] = None
    # the items' configs that followed a protocol edit
    synced_tasks: Optional[List[str]] = None
    milling_key: Optional[str] = None
    order: Optional[List[str]] = None
    task_names: Optional[List[str]] = None
    # a correlation's run, under the item's folder
    run_path: Optional[str] = None


@dataclass
class GridSites(Edit):
    grid_name: Optional[str] = None
    path: Optional[str] = None
    # set: the names added and updated
    added: Optional[List[str]] = None
    updated: Optional[List[str]] = None
    # get: the sites, best first
    sites: Optional[List[SiteCandidate]] = None
    total: Optional[int] = None
    by_state: Optional[Dict[str, int]] = None


@dataclass
class GridEdit(Edit):
    grid_name: Optional[str] = None
    # a rename's old name
    was: Optional[str] = None
    added: Optional[List[str]] = None
    grid_names: Optional[List[str]] = None
    # the verdict and its reason (`QualityRecord.to_dict`)
    quality: Optional[Dict[str, Any]] = None
    note: Optional[str] = None
    items_without_grid: Optional[List[str]] = None
    # the lamellae an assignment put on the grid that were not on it
    assigned: Optional[List[str]] = None


# An app's own item detail, experiment summary and protocol view
# (`AppContext.answer_type`).
D = TypeVar("D", bound=ItemDetail)
S = TypeVar("S", bound=ExperimentSummary)
P = TypeVar("P", bound=ProtocolView)


@dataclass
class ItemEdit(Edit, Generic[D]):
    """An edit to one item; ``item`` is its detail after, when it answers it."""

    item_name: Optional[str] = None
    item: Optional[D] = None
    # several added or removed in one call, in order
    added: Optional[List[D]] = None
    removed: Optional[List[str]] = None
    pose: Optional[str] = None
    stage_position: Optional[FibsemStagePosition] = None
    fluorescence_pose_followed: Optional[bool] = None
    # the objective's position, metres
    objective_position: Optional[float] = None
    # the items it was applied to, and those it skipped
    items: Optional[int] = None
    skipped: Optional[List[str]] = None
    # a patch: the fields it set, or each value it changed and the version after
    fields: Optional[List[str]] = None
    changes: Optional[List[Change]] = None
    version: Optional[str] = None
    synced_tasks: Optional[List[str]] = None


@dataclass
class ExperimentOpened(Generic[S]):
    applied: bool
    experiment: Optional[S] = None


@dataclass
class ProtocolLoaded(Generic[P]):
    applied: bool
    protocol: Optional[P] = None


# --- The agent: its requests, and the operator's card (/app/agent) ---


@dataclass
class ActionView:
    """One tool call of a request, and the operator's lines for it."""

    tool: str
    arguments: Dict[str, Any]
    method: str
    path: str
    what: str = ""
    change: str = ""
    # every value, for "Show details": {columns, rows}
    details: Optional[Dict[str, Any]] = None


@dataclass
class AgentRequestView:
    request_id: str
    status: str
    reason: str
    actions: List[ActionView]
    created_at: float
    decided_by: Optional[str] = None
    decided_at: Optional[float] = None
    reject_reason: str = ""
    cancel_reason: str = ""
    # one per action run: tool, status_code, ok, and the route's answer
    results: List[Dict[str, Any]] = field(default_factory=list)
    # the beam image the card draws the actions' values on
    image: Optional[str] = None
    # what the agent judged from (`fibsem.ai.agent.evidence`, its record)
    evidence: Optional[Dict[str, Any]] = None


@dataclass
class RequestList:
    requests: List[AgentRequestView]


@dataclass
class LevelOption:
    level: str
    name: str
    word: str
    tip: str


@dataclass
class PictureInfo:
    caption: str
    image: bool
    version: int


@dataclass
class Waiting:
    """The decision a run waits on, and who can make it."""

    proposal: str
    who: str
    # The agent decides it now (Drive, listening): nothing for the operator to do.
    agent_reviewing: bool = False


@dataclass
class AgentView:
    """The agent as the chip and card show it."""

    experiment: Optional[str]
    level: Optional[str]
    stopped: bool
    last_heard_s: Optional[float]
    client: Optional[str]
    # its model, mode and start, as the Agent page's session line shows them
    session: Optional[str]
    request: Optional[AgentRequestView]
    now: Optional[str]
    waiting: Optional[Waiting]
    pictures: Dict[str, PictureInfo]
    levels: List[LevelOption]
    # what it said it can do, as [name, value] rows
    facts: List[List[str]] = field(default_factory=list)
    # whether it has spent most of its budget: the card and the side panel warn
    budget_low: bool = False
    # the chip's word: what it asks for, suggests or is applying, or its level
    chip: str = ""


@dataclass
class ToolRow:
    name: str
    description: str
    # the level its route needs: "watch" | "assist" | "drive"
    level: str
    # one of AgentCustomisation.categories; group is the title of its name's
    # first word (GROUP_TITLES)
    category: str
    group: str
    # commands or changes the microscope
    hardware: bool


@dataclass
class SkillRow:
    name: str
    description: str


@dataclass
class BlockRow:
    device: str
    blocked: str
    why: str


@dataclass
class AgentCustomisation:
    """What the agent runs with, as the operator's Customisation dialog shows it."""

    tools: List[ToolRow]
    categories: List[str]
    skills: List[SkillRow]
    specialists: List[SkillRow]
    never: List[BlockRow]


@dataclass
class ConnectText:
    # None when the MCP server isn't installed
    text: Optional[str]


# What a row is: the operator's message, the agent's message or note, or an action.
YOU, MESSAGE, NOTE, ACTION = "you", "message", "note", "action"


@dataclass
class RecentRow:
    """One thing the agent did: when (HH:MM), what, and how it ended."""

    when: str
    text: str
    outcome: str
    tone: str
    # The level it was done at, "assist" or "drive"; "" when not known.
    level: str = ""
    # The evidence it cites (its record), or None.
    evidence: Optional[Dict[str, Any]] = None
    # Why it failed, or was refused, declined or rejected; "" otherwise.
    why: str = ""
    # YOU, MESSAGE or NOTE for the conversation, else ACTION.
    kind: str = ACTION
    # When, as the record has it (ISO with its offset): the web page places
    # the agent's transcript between the rows by it. An operator's message
    # the agent read later is placed where it read it.
    at: str = ""
    # An operator's message: its id, and when the agent read it ("" not yet).
    message_id: str = ""
    read: str = ""
    # A side question (the operator's ``/btw`` message, marked ``aside``) or
    # the agent's answer to one: the page shows these in its side chat, not
    # in the conversation.
    aside: bool = False
    # The agent's message that waits for the operator's answer: it has
    # stopped until they reply.
    waits: bool = False

    @property
    def conversation(self) -> bool:
        return self.kind != ACTION


@dataclass
class RecentRows:
    rows: List[RecentRow]
    # Earlier rows are on the record: the page's Show earlier asks for more.
    more: bool = False


@dataclass
class Picture:
    image_b64_png: str
    caption: str
    version: int


@dataclass
class EvidenceView:
    preview: Optional[Dict[str, Any]]
    marks: Optional[Any]
    path: str
    # Who marked it: agent or operator.
    by: str = "agent"
    # The fluorescence channels shown, for marks on a stack's projection.
    channels: Optional[List[str]] = None
    # The stack's plane shown (0 the first), when the marks are on one.
    plane: Optional[int] = None
    # The experiment image to mark in reply: this one, or the one a drawn
    # picture or an upload was drawn on. None when there is none to mark.
    source: Optional[str] = None
    # The marks drawn on *source* (its pixels), when it is not this image:
    # the picks to say good or bad of. None when unknown.
    source_marks: Optional[Any] = None
    # Feedback: the evidence id of the picture this answers, the verdict on
    # it (good or bad), and on each of its marks.
    answers: Optional[str] = None
    verdict: Optional[str] = None
    judged: Optional[List[Dict[str, Any]]] = None
    # What the operator last said of this whole picture, good or bad.
    said: Optional[str] = None


@dataclass
class NotificationEvent:
    """One event that can be ticked to post to Slack: its name in the
    settings, and what Settings calls it."""

    name: str
    label: str


@dataclass
class NotificationSettings:
    """This instrument's Slack notifications, whether the bot token is set
    (it is never served), and the events that can be ticked."""

    settings: NotificationPreferences
    token_set: bool
    # Where the token is read from: an environment variable on this computer.
    token_from: str
    events: List[NotificationEvent] = field(default_factory=list)


@dataclass
class RunningApp:
    """What the gateway asks a running app for, to build what this computer serves
    (the bug report, a knowledge entry): ids and names, and the open
    experiment's folder on this computer."""

    # the environment, with the microscope's part
    system: Dict[str, str]
    # the open experiment's folder, and its sample
    experiment: Optional[str] = None
    sample: Optional[str] = None
    # the connected microscope's configured name and serial number
    instrument: Optional[str] = None
    instrument_serial: Optional[str] = None
    # the agent session the app is serving
    agent_session: Optional[str] = None


@dataclass
class Notified:
    """What became of the agent's notification (``notify_operator``): sent,
    and the channel it went to; or not sent, and why. A notification that
    wasn't sent was still put on the record, and the Agent page shows it."""

    sent: bool
    to: str = ""
    why: str = ""


@dataclass
class NotificationTest:
    # The ID Slack answered for the channel, now kept in the settings.
    channel_id: str


@dataclass
class MessageSent:
    id: str
    # The image the operator marked, kept as evidence, when the message has one.
    evidence_id: Optional[str] = None


@dataclass
class MessageInterrupted:
    id: str


@dataclass
class LevelSet:
    level: str


@dataclass
class AgentStopped:
    # What the agent was doing on the microscope that the Stop ended, if anything.
    stopped: Optional[str]
    level: Optional[str]


@dataclass
class RequestDecided:
    id: str
    approved: bool


@dataclass
class AgentSession:
    # what the agent reported of its session, None before it has
    session: Optional[ReportedSession] = None


@dataclass
class AgentPlaybookFile:
    """GET /app/agent/playbook-file: the running session's playbook as its
    file is now. ``hash`` is None when the file is gone or doesn't load;
    ``edited``, that it differs from the copy the session runs."""

    name: Optional[str] = None
    hash: Optional[str] = None
    edited: bool = False
