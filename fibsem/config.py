import copy
import dataclasses
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import yaml

import fibsem.util.numpy_yaml  # noqa: F401  numpy scalars dump as numbers
from fibsem import paths, shipped_copies, state_move
from fibsem.codec.saved_format import read_summary, saved_app, summary_of
from fibsem.util import fast_yaml
from fibsem.util.files import read_whole, write_atomic
from fibsem.util.timestamps import to_datetime

logger = logging.getLogger(__name__)

# Documentation for a human reading a file, not a parsing switch: from_dict detects
# additive changes from field presence, and recovers `system_info` and
# `hardware_geometry` from a v5-and-earlier `system` blob. The fields added since v8,
# each absent in earlier files: `workflow` (the item and task an image was acquired
# for), `hardware_geometry.poses` (rebuilt by `FibsemHardwareGeometry.declared_poses`
# when absent), `hardware_geometry.stage_frame`, `acquisition_datetime` (read older
# times through `fibsem.util.timestamps.acquisition_datetime_of`) and `roles` (the
# device in each role the acquiring beam filled).
METADATA_VERSION = "v12"
# What an unversioned file is. Absent means written before versioning existed, i.e.
# older than v1, not "current".
UNVERSIONED_METADATA = "v0"


REFERENCE_HFW_MEDIUM = 400e-6
REFERENCE_HFW_HIGH = 150e-6
REFERENCE_HFW_SUPER = 80e-6

# The resolution the overview widgets default to; the driver snaps it to one its beam
# lists. A beam's own resolutions are its `resolution` choices
# (`fibsem.devices.beam.STANDARD_RESOLUTIONS` for a driver that reports none).
DEFAULT_STANDARD_RESOLUTION_LIST = [1536, 1024]

# The field of view drawn around each marked position, in metres: the Overview and
# Positions canvases, the grid report and the markers picture. A fixed size rather
# than the current imaging settings: the box says how much sample a lamella occupies,
# which does not change when somebody adjusts the HFW for the next overview -- and a
# box that resized itself under a settings change would look like the positions had
# moved. 100 um at the standard resolution's aspect, so it is the frame a normal
# image is.
POSITION_FOV_WIDTH = 100e-6
POSITION_FOV_HEIGHT = POSITION_FOV_WIDTH * (
    DEFAULT_STANDARD_RESOLUTION_LIST[1] / DEFAULT_STANDARD_RESOLUTION_LIST[0]
)


# Shipped files are read from the package; everything written goes under the state
# root (`fibsem.paths`). An older release's files are brought over on the first start.
PACKAGE_PATH = str(paths.PACKAGE_DIR)
SHIPPED_CONFIG_PATH = os.path.join(PACKAGE_PATH, "config")
STATE_PATH = str(paths.state_root())
CONFIG_PATH = os.path.join(STATE_PATH, "config")
LOG_PATH = os.path.join(STATE_PATH, "log")
EXPERIMENTS_PATH = os.path.join(STATE_PATH, "experiments")
DATA_PATH = os.path.join(LOG_PATH, "data")
DATA_ML_PATH: str = os.path.join(DATA_PATH, "ml")
DATA_CC_PATH: str = os.path.join(DATA_PATH, "crosscorrelation")

state_move.move_package_state(
    paths.PACKAGE_DIR,
    paths.state_root(),
    scripts_from=Path.home() / ".autolamella" / "scripts",
)

# Saved positions are session state (`fibsem.saved_positions`); these two files are
# where they lived before, read once to import them and never written.
POSITION_PATH = os.path.join(CONFIG_PATH, "saved-positions.yaml")
LEGACY_POSITIONS_PATH = os.path.join(CONFIG_PATH, "positions.yaml")
USER_PREFERENCES_PATH = os.path.join(CONFIG_PATH, "user-preferences.yaml")
MICROSCOPE_CONFIGURATION_PATH = os.path.join(
    SHIPPED_CONFIG_PATH, "microscope-configuration.yaml"
)
# The shipped configurations, copied here; the copy is what loads.
HOME_MICROSCOPE_CONFIG_PATH = os.path.join(CONFIG_PATH, "microscope")
# fluorescence settings persistence
FM_RECENT_CHANNELS_PATH = os.path.join(
    CONFIG_PATH, "fm-recent-channels.yaml"
)  # recently-used channels
SAMPLE_HOLDER_CONFIGURATION_PATH = os.path.join(CONFIG_PATH, "sample-holder.yaml")
# Which grid is in which holder slot right now. Kept apart from the calibration
# above because it changes every session while the calibration changes once per
# holder; on an autoloader the hardware keeps this itself and the file is unused.
SAMPLE_HOLDER_OCCUPANCY_PATH = os.path.join(CONFIG_PATH, "sample-holder-occupancy.yaml")

# Alignment reference image filename
REFERENCE_FILENAME = "alignment_reference"


try:
    for _directory in (CONFIG_PATH, DATA_ML_PATH, DATA_CC_PATH, EXPERIMENTS_PATH):
        os.makedirs(_directory, exist_ok=True)
except OSError as e:
    raise RuntimeError(
        f"fibsemOS cannot write to its settings folder {STATE_PATH} ({e}). "
        f"Set {paths.STATE_ROOT_ENV} to a folder this account can write."
    ) from e


try:
    shipped_copies.copy_shipped(SHIPPED_CONFIG_PATH, HOME_MICROSCOPE_CONFIG_PATH)
except Exception:
    logging.getLogger(__name__).exception(
        "Could not copy the shipped configurations into the settings folder."
    )


def home_configuration(path: Optional[str]) -> Optional[str]:
    """A shipped configuration's copy in the settings folder when there is
    one, else *path*."""
    return shipped_copies.home_copy(
        path, SHIPPED_CONFIG_PATH, HOME_MICROSCOPE_CONFIG_PATH
    )


DEFAULT_IP_ADDRESS = "192.168.0.1"


DEFAULT_USER_CONFIGURATION_YAML: dict = {
    "configurations": {"default-configuration": {"path": None}},
    "default": "default-configuration",
}
USER_CONFIGURATIONS_PATH = os.path.join(CONFIG_PATH, "user-configurations.yaml")
if os.path.exists(USER_CONFIGURATIONS_PATH):
    USER_CONFIGURATIONS_YAML = yaml.safe_load(read_whole(USER_CONFIGURATIONS_PATH))
else:
    USER_CONFIGURATIONS_YAML = DEFAULT_USER_CONFIGURATION_YAML
USER_CONFIGURATIONS = USER_CONFIGURATIONS_YAML["configurations"]
DEFAULT_CONFIGURATION_NAME = USER_CONFIGURATIONS_YAML["default"]
DEFAULT_CONFIGURATION_PATH = USER_CONFIGURATIONS[DEFAULT_CONFIGURATION_NAME]["path"]


if DEFAULT_CONFIGURATION_PATH is None:
    USER_CONFIGURATIONS[DEFAULT_CONFIGURATION_NAME]["path"] = (
        MICROSCOPE_CONFIGURATION_PATH
    )
    DEFAULT_CONFIGURATION_PATH = MICROSCOPE_CONFIGURATION_PATH

if not os.path.exists(DEFAULT_CONFIGURATION_PATH):
    DEFAULT_CONFIGURATION_NAME = "default-configuration"
    USER_CONFIGURATIONS[DEFAULT_CONFIGURATION_NAME]["path"] = (
        MICROSCOPE_CONFIGURATION_PATH
    )
    DEFAULT_CONFIGURATION_PATH = MICROSCOPE_CONFIGURATION_PATH

DEFAULT_CONFIGURATION_PATH = home_configuration(DEFAULT_CONFIGURATION_PATH)
USER_CONFIGURATIONS[DEFAULT_CONFIGURATION_NAME]["path"] = DEFAULT_CONFIGURATION_PATH


def saved_configurations() -> List[Dict[str, Any]]:
    """The registered configurations as ``{name, path, default}``, read from
    the file now: another process (the app) may have registered one since this
    one imported the module. Entries without a path are left out."""
    data: Dict[str, Any] = {}
    if os.path.exists(USER_CONFIGURATIONS_PATH):
        data = yaml.safe_load(read_whole(USER_CONFIGURATIONS_PATH)) or {}
    configurations = dict(data.get("configurations") or USER_CONFIGURATIONS)
    default = data.get("default")
    entry = configurations.get(default) or {}
    if not entry.get("path") or not os.path.exists(entry["path"]):
        # As at import: a default with no usable file is the built-in one.
        default = DEFAULT_CONFIGURATION_NAME
        configurations[default] = {"path": DEFAULT_CONFIGURATION_PATH}
    return [
        {
            "name": name,
            "path": home_configuration(entry["path"]),
            "default": name == default,
        }
        for name, entry in configurations.items()
        if (entry or {}).get("path")
    ]


def _is_same_path(path: Optional[str], other: Optional[str]) -> bool:
    """Compare two configuration paths, either of which may be unset."""
    if path is None or other is None:
        return False
    return os.path.normpath(path) == os.path.normpath(other)


def add_configuration(configuration_name: str, path: str):
    """Add a new configuration to the user configurations file."""
    if configuration_name in USER_CONFIGURATIONS:
        raise ValueError(f"Configuration name '{configuration_name}' already exists.")

    USER_CONFIGURATIONS[configuration_name] = {"path": path}
    USER_CONFIGURATIONS_YAML["configurations"] = USER_CONFIGURATIONS
    write_atomic(USER_CONFIGURATIONS_PATH, yaml.dump(USER_CONFIGURATIONS_YAML))


def register_configuration(path: str, configuration_name: Optional[str] = None) -> str:
    """Register a configuration file, and return the name it was registered under.

    Registering is the only thing that makes a configuration selectable, so unlike
    add_configuration this never refuses: a name already taken by a different file
    is given a numeric suffix instead of raising.
    """
    if configuration_name is None:
        configuration_name = os.path.splitext(os.path.basename(path))[0]

    name, index = configuration_name, 2
    while name in USER_CONFIGURATIONS:
        if _is_same_path(USER_CONFIGURATIONS[name].get("path"), path):
            return name  # already registered
        name = f"{configuration_name} ({index})"
        index += 1

    add_configuration(configuration_name=name, path=path)
    return name


def set_default_configuration(configuration_name: str):
    """Set the default configuration in the user configurations file."""
    if configuration_name not in USER_CONFIGURATIONS:
        raise ValueError(f"Configuration name '{configuration_name}' does not exist.")

    USER_CONFIGURATIONS_YAML["default"] = configuration_name
    write_atomic(USER_CONFIGURATIONS_PATH, yaml.dump(USER_CONFIGURATIONS_YAML))


def _edit_user_configurations(change: Callable[[Dict[str, Any], str], str]) -> None:
    """Apply *change* to the configurations list as the file holds it now, and
    write it: another process (the app, the gateway) may have changed it since
    this one imported the module. *change* gets the ``{name: {path}}`` dict and
    the default's name, edits the dict in place and returns the default's name.
    This process's own copy follows."""
    data: Dict[str, Any] = {}
    if os.path.exists(USER_CONFIGURATIONS_PATH):
        data = yaml.safe_load(read_whole(USER_CONFIGURATIONS_PATH)) or {}
    configurations = dict(data.get("configurations") or USER_CONFIGURATIONS)
    default = str(data.get("default") or USER_CONFIGURATIONS_YAML.get("default") or "")
    default = change(configurations, default)
    write_atomic(
        USER_CONFIGURATIONS_PATH,
        yaml.dump({"configurations": configurations, "default": default}),
    )
    USER_CONFIGURATIONS.clear()
    USER_CONFIGURATIONS.update(configurations)
    USER_CONFIGURATIONS_YAML["configurations"] = USER_CONFIGURATIONS
    USER_CONFIGURATIONS_YAML["default"] = default


def _check_new_name(configurations: Dict[str, Any], name: str) -> str:
    name = (name or "").strip()
    if not name or len(name) > 64 or any(c in name for c in "\n\r\t"):
        raise ValueError("A configuration's name is 1 to 64 characters on one line.")
    if name in configurations:
        raise ValueError(f"A configuration named '{name}' is already listed.")
    return name


def _listed(configurations: Dict[str, Any], name: str) -> Dict[str, Any]:
    entry = configurations.get(name)
    if not entry or not entry.get("path"):
        raise ValueError(f"No configuration named '{name}' is listed.")
    return entry


def rename_configuration(name: str, new_name: str) -> None:
    """List *name* as *new_name*: the file and its path stay as they are."""

    def change(configurations: Dict[str, Any], default: str) -> str:
        _listed(configurations, name)
        new = _check_new_name(configurations, new_name)
        renamed = {
            (new if key == name else key): value
            for key, value in configurations.items()
        }
        configurations.clear()
        configurations.update(renamed)
        return new if default == name else default

    _edit_user_configurations(change)


def make_default_configuration(name: str) -> None:
    """Make *name* the configuration a start connects when none is picked."""

    def change(configurations: Dict[str, Any], default: str) -> str:
        _listed(configurations, name)
        return name

    _edit_user_configurations(change)


def remove_configuration(name: str) -> None:
    """Take *name* off the list. Its file stays on disk; the default can't
    be removed until another is the default."""

    def change(configurations: Dict[str, Any], default: str) -> str:
        _listed(configurations, name)
        if name == default:
            raise ValueError(
                f"'{name}' is the default: make another one the default first."
            )
        del configurations[name]
        return default

    _edit_user_configurations(change)


def duplicate_configuration(name: str, new_name: str) -> str:
    """Copy *name*'s file beside it as ``<new_name>.yaml`` and list the copy
    as *new_name*. Returns the copy's path; an existing file is never
    overwritten."""
    copied: List[str] = []

    def change(configurations: Dict[str, Any], default: str) -> str:
        entry = _listed(configurations, name)
        new = _check_new_name(configurations, new_name)
        source = home_configuration(entry["path"]) or entry["path"]
        stem = "".join(c if c.isalnum() or c in "-_" else "-" for c in new)
        target = os.path.join(os.path.dirname(source), f"{stem}.yaml")
        if os.path.exists(target):
            raise ValueError(f"{target} already exists: pick another name.")
        write_atomic(target, read_whole(source))
        configurations[new] = {"path": target}
        copied.append(target)
        return default

    _edit_user_configurations(change)
    return copied[0]


def add_configuration_file(path: str, name: Optional[str] = None) -> str:
    """List the configuration file at *path* (under *name*, else its file
    name), and return the name it is listed under. A path already listed
    keeps its name."""
    path = os.path.abspath(os.path.expanduser((path or "").strip()))
    if not path.endswith((".yaml", ".yml")) or not os.path.isfile(path):
        raise ValueError(f"{path} is no configuration file (.yaml) on this computer.")
    try:
        settings = yaml.safe_load(read_whole(path))
    except (OSError, yaml.YAMLError) as error:
        raise ValueError(f"{path} can't be read: {error}") from None
    if not isinstance(settings, dict) or not ({"info", "hardware"} & set(settings)):
        raise ValueError(f"{path} is no microscope configuration.")
    listed: List[str] = []

    def change(configurations: Dict[str, Any], default: str) -> str:
        for key, entry in configurations.items():
            if _is_same_path((entry or {}).get("path"), path):
                listed.append(key)
                return default
        wanted = (name or "").strip() or os.path.splitext(os.path.basename(path))[0]
        new, index = wanted, 2
        while new in configurations:
            new = f"{wanted} ({index})"
            index += 1
        configurations[_check_new_name(configurations, new)] = {"path": path}
        listed.append(new)
        return default

    _edit_user_configurations(change)
    return listed[0]


# machine learning
HUGGINFACE_REPO = "patrickcleeve/autolamella"
DEFAULT_CHECKPOINT = "autolamella-mega-20240107.pt"


# ---------------------------------------------------------------------------
# User Preferences
# ---------------------------------------------------------------------------

# The lamella strip's three arrangements, densest last. Strings rather than an Enum
# because they are persisted straight into the yaml preferences file: safe_dump raises
# RepresenterError on an Enum, and save_user_preferences swallows that in a bare
# `except Exception: logging.warning` -- so the failure would reach the user as "my
# preferences do not save", with nothing pointing at the cause.
#
# Here rather than beside the widget that draws them so the preferences dialog can offer
# the choice without fibsem.ui importing AutoLamella.
# Named for density rather than for what they draw, and ordered roomiest first, the
# way Discord and Gmail order theirs. "Cozy" is the roomy one everywhere it appears in
# a UI, so it cannot be the name of the tightest layout here -- someone reaching for it
# expecting breathing room would get the densest thing on offer.
#
# The stored value is the label lowercased, deliberately: a preferences file that says
# `compact` and a dialog that says "Standard" are a support conversation waiting to
# happen.
MODE_COZY = "cozy"  # large thumbnail tile
MODE_STANDARD = "standard"  # small thumbnail beside the name
MODE_COMPACT = "compact"  # one line, no thumbnail
CARD_MODES = (MODE_COZY, MODE_STANDARD, MODE_COMPACT)
_CARD_MODE_LABELS = {
    MODE_COZY: "Cozy",
    MODE_STANDARD: "Standard",
    MODE_COMPACT: "Compact",
}


def card_mode_label(mode: str) -> str:
    """Human-readable name for a card mode, for the preferences dialog."""
    return _CARD_MODE_LABELS.get(mode, mode)


@dataclass
class SharedPreferences:
    """What both apps follow: the Qt window, and the server for the web app."""

    # Which fields the bar under each view shows, by view kind ("SEM", "FIB", "FM"),
    # in order. Only a kind someone has customised has an entry: an absent
    # kind takes the bar's defaults, so a later change to those defaults still reaches
    # everyone who never chose -- which a stored default would not, since every save
    # writes every key.
    info_bar_fields: Dict[str, List[str]] = field(default_factory=dict)
    default_experiment_directory: str = ""
    default_protocol_path: str = ""
    # Pre-filled into a new experiment's metadata.
    user: str = ""
    project: str = ""
    organisation: str = ""
    # Where installed models are read from (`fibsem.inference.library`): one
    # subfolder per model, its model.json beside its weights. Empty: models
    # under the state folder.
    models_folder: str = ""


@dataclass
class QtPreferences:
    """What only the Qt window reads."""

    sound_enabled: bool = False
    # No `toasts_enabled` here: toasts are how the application talks, not a nicety
    # sitting beside sound. It was a preference defaulting to False, which meant 165
    # call sites emitted feedback that reached nowhere at all. Removed rather than
    # flipped; older files still carry the key and `_sub_from_dict` drops it.
    border_enabled: bool = True
    # Only errors, warnings and a run's end pop up as toasts; the rest go to the
    # notification bell. Not named `toasts_enabled`: older files still carry that
    # key as false.
    toast_problems_only: bool = False
    dev_mode: bool = False
    # How the lamella strip draws each card: "cozy" (large thumbnail), "standard"
    # (small thumbnail beside the name) or "compact" (no thumbnail, one line).
    #
    # A plain string rather than an Enum on purpose: preferences are written with
    # yaml.safe_dump, which raises RepresenterError on an Enum -- and the write is
    # wrapped in a bare `except Exception: logging.warning`, so the failure would
    # surface as "my preferences do not save" with nothing pointing at the cause.
    lamella_card_mode: str = MODE_COZY
    # Retake images after the operator moves the stage from the Qt stage controls.
    acquire_sem_after_stage_movement: bool = True
    acquire_fib_after_stage_movement: bool = True
    # Pre-filled into Help -> Report an Issue.
    contact_email: str = ""
    # Show and enter FM light power in mW rather than % of full power, where the
    # light reports its full power in watts.
    fm_power_in_mw: bool = False


# Maximum number of recent experiments to remember for quick-select
MAX_RECENT_EXPERIMENTS = 10
# Their section in the per-account session state.
RECENT_EXPERIMENTS = "recent_experiments"
# The task protocol files last chosen, kept the same way.
MAX_RECENT_PROTOCOLS = 10
RECENT_PROTOCOLS = "recent_protocols"


@dataclass
class AppServerPreferences:
    """The App Server: the HTTP API inside AutoLamella that the agent, the
    dashboard and ``FibsemClient`` reach.

    Off by default and fail-closed (CONTRIBUTING's network rule): a missing or
    unreadable section reads as these defaults, so the server stays off. When on,
    it starts with the app, before any microscope connects, listens on localhost
    only and requires a token. Monitoring -- every read of the session -- is always served while
    it runs. What the agent may do is its level, which is never stored here: it
    resets to Watch at every launch.
    """

    enabled: bool = False
    # Whether a new session serves the microscope: every route under
    # /microscope, local devices or a Device Server's, reads included. The
    # agent's level still gates each call.
    microscope: bool = True
    # Allow an agent on this computer that asks to connect without the operator's
    # click (fibsem.server.connections). Off by default.
    allow_local_agents: bool = False


@dataclass
class GatewayPreferences:
    """The gateway (``fibsem-gateway``): this computer's one way in for agents,
    browsers and other computers."""

    # The port it listens on, localhost only. Its shortcut and scheduled task
    # start it here; ``fibsem-gateway run --port`` overrides it for one run.
    # Agents on this computer find it by gateway.json, whatever the port; a second
    # computer's SSH forward names it.
    port: int = 8010
    # What a paired Hub may do to this computer's agent from its own Agent page
    # (fibsem.gateway.hub_remote): "off" for reads only; else it may message,
    # answer and stop the agent, and raise its level as far as this one
    # ("watch", "assist" or "drive"). Lowering is never limited.
    hub_remote: str = "drive"
    # What this computer is for (fibsem.gateway.roles): "microscope",
    # "device" or "hub"; empty until someone at this computer picks one.
    role: str = ""
    # The gateway's parts, which a role sets and the operator at this
    # computer may change. A part that is off isn't started and its section
    # is hidden. All on is how a gateway ran before roles.
    app: bool = True
    agent: bool = True
    devices: bool = True
    device_computers: bool = True


@dataclass
class LivenessPreferences:
    """When a part has gone (``fibsem.liveness``): lost after ``lost_min``
    with no answer, stuck after ``stuck_min`` with nothing moving."""

    lost_min: float = 5.0
    stuck_min: float = 20.0


# Retired ``gateway.hub_agent_grace_s`` and its old default: a file that set
# another value, and has no ``liveness`` yet, keeps it as ``lost_min``.
_OLD_GRACE = ("hub_agent_grace_s", 120.0)


def _liveness(d: dict, gateway: dict) -> "LivenessPreferences":
    """The liveness section, made from an older file's Hub grace the first
    time it is read when that was changed from its default."""
    if not d:
        key, default = _OLD_GRACE
        try:
            grace = float(gateway.get(key, default))
        except (TypeError, ValueError):
            grace = default
        if grace != default:
            d = {"lost_min": grace / 60}
    return _sub_from_dict(LivenessPreferences, d)


@dataclass
class NotificationPreferences:
    """Messages to Slack for someone away from this instrument
    (``fibsem.alerts``): what the agent sends with its notify tool, and the
    events ticked in ``events``.

    Off unless enabled and the ``FIBSEM_SLACK_TOKEN`` environment variable is
    set; the token is never stored here. A section that can't be read is these
    defaults, so nothing is sent.
    """

    enabled: bool = False
    # As typed (``#microscope-alerts``), and the ID Slack answered for it,
    # which survives a rename. The ID wins when both are set.
    channel: str = ""
    channel_id: str = ""
    # How long a run waits on an answer before anyone is told.
    wait_minutes: float = 5.0
    # The agent may notify (its notify_operator tool).
    agent: bool = True
    # The events that post, by name (`fibsem.alerts.rules.EVENTS`); none by
    # default. Retired: ``answers``, ``messages``, ``failures`` and
    # ``run_finished``, which an older file's events are made from.
    events: List[str] = field(default_factory=list)
    images: bool = False
    # The web app's address as the reader reaches it, for the Open button;
    # empty sends no button.
    link: str = ""


# The events an older notifications section's switches stood for, each with
# the switch's old default: a file with no ``events`` gets these.
_OLD_NOTIFICATIONS = {
    "failures": (True, ("run_failed", "run_stalled", "agent_action_failed")),
    "run_finished": (False, ("run_finished",)),
    "answers": (True, ("run_waiting",)),
}


def _notifications(d: dict) -> "NotificationPreferences":
    """The notifications section, with an older one's switches turned into
    ``events`` the first time it is read."""
    d = dict(d)
    if d and "events" not in d:
        d["events"] = [
            event
            for key, (default, events) in _OLD_NOTIFICATIONS.items()
            if d.get(key, default)
            for event in events
        ]
    found = _sub_from_dict(NotificationPreferences, d)
    if not isinstance(found.events, list):
        found.events = []
    found.events = [str(e) for e in found.events if isinstance(e, str)]
    return found


@dataclass
class InstallPreferences:
    """About the program on this computer rather than how it looks."""

    # May the application make outbound network calls at start-up? Opt-in: these
    # run on instrument computers, sometimes on institutional networks where an
    # unannounced connection is a compliance question. Skipped entirely for source
    # installs regardless of this setting (see fibsem.update_check.is_enabled).
    update_check_enabled: bool = False
    # Write a JSON-lines file beside each text log (``fibsem.util.log_fields``):
    # the same lines, with who acted, the call and the computer on each. Off for a computer
    # short on disk; the text logs are written either way.
    json_logs: bool = True
    app_server: AppServerPreferences = field(default_factory=AppServerPreferences)
    gateway: GatewayPreferences = field(default_factory=GatewayPreferences)
    notifications: NotificationPreferences = field(
        default_factory=NotificationPreferences
    )
    liveness: LivenessPreferences = field(default_factory=LivenessPreferences)
    # The folder of each driver's vendor library on this computer, by driver name
    # (``fibsem.vendor_libraries``).
    vendor_libraries: Dict[str, str] = field(default_factory=dict)


# Keys an older file kept under its sections (display, movement, experiment,
# reporting, app_server) and where they live now. Anything not listed was retired,
# and a retired name is never reused for a new key: an older file still carries it,
# and every save writes every key. Retired so far: every `features.*` flag
# (sample_holder_widget, bug_report_enabled, scripts_enabled, grid_workflow,
# agent_server_enabled, napari_overview_tab, overview_canvas_tab,
# proposer_reviewer_workflow_enabled, coincidence_milling_enabled, connection_chip),
# `display.toasts_enabled`, `experiment.last_experiment_path`,
# `reporting.crash_reporting_enabled`, `reporting.sentry_dsn`, `app_server.devices`,
# `gateway.hub_agent_grace_s` (now `liveness.lost_min`) and `hooks`.
_OLD_SECTIONS = {
    "display": {
        "sound_enabled": "qt",
        "border_enabled": "qt",
        "toast_problems_only": "qt",
        "dev_mode": "qt",
        "lamella_card_mode": "qt",
        "info_bar_fields": "shared",
    },
    "movement": {
        "acquire_sem_after_stage_movement": "qt",
        "acquire_fib_after_stage_movement": "qt",
    },
    "experiment": {
        "default_experiment_directory": "shared",
        "default_protocol_path": "shared",
        "user": "shared",
        "project": "shared",
        "organisation": "shared",
    },
    "reporting": {
        "contact_email": "qt",
        "update_check_enabled": "install",
    },
}

# What an older file kept that the application remembers rather than the person
# chooses. It moves to the per-account session state (`user_state`) on first load.
_OLD_STATE = {
    ("experiment", "recent_experiments"): "recent_experiments",
    ("display", "guided_setup_dismissed"): "guided_setup_dismissed",
    ("display", "history_filter"): "history_filter",
}


@dataclass
class UserPreferences:
    shared: SharedPreferences = field(default_factory=SharedPreferences)
    qt: QtPreferences = field(default_factory=QtPreferences)
    install: InstallPreferences = field(default_factory=InstallPreferences)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "UserPreferences":
        """Reconstruct from a dict: this shape, the older sectioned one, or the
        oldest flat one."""
        sections: Dict[str, dict] = {"shared": {}, "qt": {}, "install": {}}
        for old, keys in _OLD_SECTIONS.items():
            for key, value in (d.get(old) or {}).items():
                if key in keys:
                    sections[keys[key]][key] = value
        app_server = dict(d.get("app_server") or {})
        # Legacy flat format
        if "acquire_sem_after_stage_movement" in d:
            sections["qt"]["acquire_sem_after_stage_movement"] = d[
                "acquire_sem_after_stage_movement"
            ]
        if "acquire_fib_after_stage_movement" in d:
            sections["qt"]["acquire_fib_after_stage_movement"] = d[
                "acquire_fib_after_stage_movement"
            ]
        if "experiment_directory" in d:
            sections["shared"]["default_experiment_directory"] = d[
                "experiment_directory"
            ]
        # This shape wins over an older one where a file has both.
        for name in sections:
            sections[name].update(d.get(name) or {})
        app_server.update(sections["install"].pop("app_server", None) or {})
        notifications = sections["install"].pop("notifications", None) or {}
        gateway = sections["install"].pop("gateway", None) or {}
        liveness = sections["install"].pop("liveness", None) or {}
        sections["install"].pop("hub", None)  # once here; now in hub.yaml
        install = _sub_from_dict(InstallPreferences, sections["install"])
        install.app_server = _sub_from_dict(AppServerPreferences, app_server)
        install.gateway = _sub_from_dict(GatewayPreferences, gateway)
        install.notifications = _notifications(notifications)
        install.liveness = _liveness(liveness, gateway)
        return cls(
            shared=_sub_from_dict(SharedPreferences, sections["shared"]),
            qt=_sub_from_dict(QtPreferences, sections["qt"]),
            install=install,
        )


def _old_state(d: dict) -> Dict[str, Any]:
    """The remembered values an older preferences file holds, by state section."""
    found: Dict[str, Any] = {}
    for (section, key), name in _OLD_STATE.items():
        value = (d.get(section) or {}).get(key)
        if value:
            found[name] = value
    return found


def _move_old_state(d: dict) -> None:
    """Copy what an older preferences file remembered into the per-account session
    state, where a section is not there yet. The next preferences save drops it
    from the preferences file."""
    found = _old_state(d)
    if not found:
        return
    from fibsem.session_state import user_state

    state = user_state(writable=True)
    held = state.sections()
    for name, value in found.items():
        if name not in held:
            state.save_section(name, value)


def _sub_from_dict(cls, d: dict):
    """Create a dataclass instance from a dict, ignoring unknown keys."""
    if not d:
        return cls()
    known = {f.name for f in dataclasses.fields(cls)}
    return cls(**{k: v for k, v in d.items() if k in known})


# The last file read, keyed by its modification time and size, so a call does not
# re-parse an unchanged file; an edit from outside is still seen on the next call.
_preferences_cache: Optional[tuple] = None


def _file_key(path: str) -> Optional[tuple]:
    try:
        stat = os.stat(path)
    except OSError:
        return None
    return (stat.st_mtime_ns, stat.st_size)


def load_user_preferences() -> UserPreferences:
    """Load persisted user preferences, returning a UserPreferences dataclass.

    Each call returns its own copy, which the caller may change."""
    global _preferences_cache
    key = _file_key(USER_PREFERENCES_PATH)
    if key is None:
        return UserPreferences()
    cached = _preferences_cache
    if cached is not None and cached[0] == (USER_PREFERENCES_PATH, key):
        return copy.deepcopy(cached[1])

    try:
        loaded = yaml.safe_load(read_whole(USER_PREFERENCES_PATH)) or {}
        preferences = UserPreferences.from_dict(loaded)
    except Exception as e:
        logger.warning(
            f"Failed to load user preferences from {USER_PREFERENCES_PATH}: {e}"
        )
        return UserPreferences()
    try:
        _move_old_state(loaded)
    except Exception as e:
        logger.warning(f"Could not move remembered values out of preferences: {e}")
    _preferences_cache = ((USER_PREFERENCES_PATH, key), preferences)
    return copy.deepcopy(preferences)


def save_user_preferences(preferences) -> None:
    """Persist user preferences to disk. Accepts UserPreferences or dict."""
    global _preferences_cache
    _preferences_cache = None
    try:
        os.makedirs(CONFIG_PATH, exist_ok=True)
        if isinstance(preferences, UserPreferences):
            data = preferences.to_dict()
        else:
            data = preferences  # legacy dict callers
        write_atomic(USER_PREFERENCES_PATH, yaml.safe_dump(data))
    except Exception as e:
        logger.warning(
            f"Failed to save user preferences to {USER_PREFERENCES_PATH}: {e}"
        )


def update_user_preferences(
    change: Callable[[UserPreferences], None],
) -> UserPreferences:
    """Apply *change* to the preferences as they are on disk now, save, and return them.

    For a widget that owns one setting. Reading just before writing means it keeps
    whatever another window saved meanwhile, where saving a copy held since start-up
    would put the rest of that copy back over it.
    """
    preferences = load_user_preferences()
    change(preferences)
    save_user_preferences(preferences)
    return preferences


@dataclass
class ExperimentSummary:
    """What an experiment says about itself, read without loading it: for the
    recents list, and for a directory listing of files nobody has opened.

    The instrument and operator come from the ``session`` record and
    are absent from anything written before it, or from an experiment no session
    has adopted. That is a real answer -- nothing is known -- so they stay None
    rather than defaulting to a string that would group with other unknowns.
    """

    path: str  # path to the experiment.yaml file
    name: str
    id: Optional[str] = None  # the experiment's own id; None if unread
    app: Optional[str] = None  # the application that wrote it; None if unread
    created_at: Optional[datetime] = None  # None when the file does not say
    num_items: int = 0
    exists: bool = True
    available: bool = True  # False if the file is missing or could not be read
    instrument_serial: Optional[str] = None
    instrument_model: Optional[str] = None
    operator: Optional[str] = None
    software_version: Optional[str] = None


def peek_experiment(experiment_yaml_path: str) -> ExperimentSummary:
    """Read an experiment.yaml's summary without fully loading it: from the
    summary its save writes beside it (`read_summary`), else the file itself.

    Falls back to the parent directory name if the file is missing or unreadable.
    A file that exists but cannot be parsed is kept (exists=True) but flagged
    as unavailable so the caller can show it as such rather than silently
    pruning it.

    Reads only, and never raises: this runs over directories of files written by
    other versions, and one unparseable experiment must not take out the
    enumeration around it.
    """
    fallback_name = (
        os.path.basename(os.path.dirname(experiment_yaml_path)) or experiment_yaml_path
    )
    if not os.path.exists(experiment_yaml_path):
        return ExperimentSummary(
            path=experiment_yaml_path, name=fallback_name, exists=False, available=False
        )

    try:
        ddict = read_summary(experiment_yaml_path)
        if ddict is None:
            ddict = fast_yaml.safe_load(read_whole(experiment_yaml_path)) or {}
            ddict = summary_of(ddict)
        # `or {}` at each level, not `.get(k, {})`: a key present but null is how
        # an experiment no session has adopted serialises, and that has to read
        # the same as the key being absent entirely.
        session = ddict.get("session") or {}
        system = session.get("system") or {}
        user = session.get("user") or {}
        return ExperimentSummary(
            path=experiment_yaml_path,
            name=ddict.get("name") or fallback_name,
            id=str(ddict["_id"]) if ddict.get("_id") else None,
            app=saved_app(ddict),
            created_at=to_datetime(ddict.get("created_at")),
            num_items=int(ddict.get("num_items") or 0),
            exists=True,
            available=True,
            instrument_serial=system.get("serial_number"),
            instrument_model=system.get("model"),
            operator=user.get("name"),
            software_version=system.get("fibsem_version"),
        )
    except Exception as e:
        logger.warning(
            f"Failed to read experiment info from {experiment_yaml_path}: {e}"
        )
        return ExperimentSummary(
            path=experiment_yaml_path, name=fallback_name, exists=True, available=False
        )


def _recent_state(writable: bool = False):
    from fibsem.session_state import user_state

    return user_state(writable=writable)


def recent_experiment_paths() -> List[str]:
    """The ``experiment.yaml`` paths of the recent experiments, most-recent-first."""
    return [str(p) for p in _recent_state().load_section(RECENT_EXPERIMENTS, []) or []]


def record_recent_experiment(experiment_yaml_path: str) -> None:
    """Record an experiment as recently used, moving it to the front of the list
    and keeping at most ``MAX_RECENT_EXPERIMENTS``.

    Args:
        experiment_yaml_path: Path to the experiment.yaml file.
    """
    if not experiment_yaml_path:
        return

    path = os.path.normpath(str(experiment_yaml_path))
    recent = [p for p in recent_experiment_paths() if os.path.normpath(p) != path]
    recent.insert(0, path)
    _recent_state(writable=True).save_section(
        RECENT_EXPERIMENTS, recent[:MAX_RECENT_EXPERIMENTS]
    )


def get_recent_experiments(
    prune_missing: bool = True, app: Optional[str] = None
) -> List[ExperimentSummary]:
    """Return display info for recent experiments, most-recent-first.

    Args:
        prune_missing: If True, drop paths that no longer exist on disk and
            save the pruned list.
        app: Only the experiments this application wrote (an experiment's
            ``app``; one that can't be read says none and stays): the list is
            one per account, shared by every app. None: all of them.
    """
    infos = [peek_experiment(p) for p in recent_experiment_paths()]

    if prune_missing:
        kept = [info for info in infos if info.exists]
        if len(kept) != len(infos):
            _recent_state(writable=True).save_section(
                RECENT_EXPERIMENTS, [info.path for info in kept]
            )
        infos = kept

    if app is not None:
        infos = [info for info in infos if info.app in (None, app)]
    return infos


def recent_protocol_paths() -> List[str]:
    """The protocol files chosen most recently, most-recent-first, those no
    longer on disk left out."""
    paths = _recent_state().load_section(RECENT_PROTOCOLS, []) or []
    return [str(p) for p in paths if os.path.isfile(str(p))]


def record_recent_protocol(protocol_path: str) -> None:
    """Put a protocol file at the front of the recent protocols, keeping at
    most ``MAX_RECENT_PROTOCOLS``."""
    if not protocol_path:
        return
    path = os.path.normpath(str(protocol_path))
    recent = [p for p in recent_protocol_paths() if os.path.normpath(p) != path]
    recent.insert(0, path)
    _recent_state(writable=True).save_section(
        RECENT_PROTOCOLS, recent[:MAX_RECENT_PROTOCOLS]
    )


def get_last_experiment_file() -> Optional[str]:
    """Path to the ``experiment.yaml`` of the newest recent experiment still on
    disk, or None."""
    for path in recent_experiment_paths():
        if os.path.exists(path):
            return path
    return None
