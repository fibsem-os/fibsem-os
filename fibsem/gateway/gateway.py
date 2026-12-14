"""The gateway's app: **off** (nothing holds the microscope) or **running**,
the app's host with its window at this computer (started here or claimed by a
desktop launch) or without one (`fibsem.gateway.child`).

The host starts with no microscope unless the gateway was given connection
flags; the operator connects one in the window or on a page. Every start and
stop is recorded with who made it and from where. A stop during a workflow is
refused unless the operator forces it, and a host the gateway didn't start (a
hand-run ``fibsem-autolamella-server``) blocks every start until it goes: two
things never hold the microscope at once. Only the operator closes a window,
and a window that asks a question as it closes is left to answer at the computer.
An app still running when the gateway restarts is taken back as it starts.
"""

from __future__ import annotations

import json
import logging
import os
import socket
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple, cast

import fibsem
from fibsem.alerts.rules import MICROSCOPE_NOT_ANSWERING, Alert
from fibsem.alerts.service import post_event
from fibsem.api.discovery import (
    DISCOVERY_DIR,
    GATEWAY_FILE,
    GATEWAY_PORT,
    read_discovery_file,
    read_gateway_file,
    this_process,
)
from fibsem.gateway import child_secrets
from fibsem.gateway.health import (
    NOT_ANSWERING,
    OK,
    SHARED,
    SLOW,
    HealthWatch,
    ServersHealth,
)
from fibsem.tools.apps import App, apps
from fibsem.update_check import Newer, check_newer
from fibsem.util.files import write_atomic
from fibsem.util.process import kill_pid, pid_alive, process_started, same_process

logger = logging.getLogger(__name__)

__all__ = [
    "GATEWAY_FILE",
    "GATEWAY_PORT",
    "MODES",
    "OFF",
    "RUNNING",
    "Gateway",
    "GatewayRefused",
    "GatewayState",
    "read_gateway_file",
    "write_gateway_file",
]

OFF = "off"
RUNNING = "running"
MODES = (OFF, RUNNING)
# What a switch in progress does: a start (a restart included) or a stop.
STARTING = "starting"
STOPPING = "stopping"

# Set on a window the gateway started, so its launch doesn't ask the gateway.
CHILD_ENV = "FIBSEM_GATEWAY"
STOP_WAIT_S = 60.0
POLL_S = 1.0
NEWER_EVERY_S = 24 * 3600.0
HISTORY_SHOWN = 50
# The most starts and stops one read of the history gives.
HISTORY_MAX = 5000
# How often the facts read from disk (recent experiments, the experiments
# folder, configurations, apps) are read again in the background: the page
# gets the last values read and never waits on a slow or missing drive.
FACTS_EVERY_S = 10.0
EXPERIMENT_FILE = "experiment.yaml"
# The app the gateway runs, kept so a new gateway (a restart) takes it back.
RUN_FILE = "gateway-app.json"


class GatewayRefused(Exception):
    """A start or stop the gateway won't make, with the HTTP status the route
    answers."""

    def __init__(self, status: int, error_type: str, message: str):
        super().__init__(message)
        self.status = status
        self.error_type = error_type


# Where an operator's call came from, as History shows it: the gateway's own
# page, which a browser marks as asked from the same site, or any other
# program holding an operator token. A label, not a check: a program can send
# the same mark.
PAGE = "page"
PROGRAM = "program"


def asked_from(headers: Mapping[str, str]) -> str:
    """`PAGE` when a browser says the call came from the gateway's own page,
    else `PROGRAM`."""
    return PAGE if headers.get("sec-fetch-site") == "same-origin" else PROGRAM


@dataclass
class OtherHost:
    """An App Server the gateway didn't start."""

    pid: Optional[int]
    url: str


@dataclass
class LastExit:
    window: bool
    app: Optional[str]
    code: Optional[int]
    at: float
    killed: bool = False
    log: Optional[str] = None


@dataclass
class GatewayApp:
    key: str
    name: str
    headless: bool
    """Whether it can run with no window."""
    opens_experiments: bool = True
    """Whether it opens an experiment as it starts."""
    connects_microscope: bool = True
    """Whether it takes a microscope connection as it starts."""
    has_window: bool = True
    """Whether it has a desktop window; one that hasn't shows its pages."""
    settings: List[Dict[str, str]] = field(default_factory=list)
    """Its own start settings: ``{name, label, default}`` each."""


@dataclass
class RecentExperiment:
    name: str
    folder: str
    app: Optional[str] = None


@dataclass
class GatewayState:
    mode: str
    version: str
    app: Optional[str] = None
    window: bool = False
    """Whether the running app shows its window at this computer."""
    experiment: Optional[str] = None
    pid: Optional[int] = None
    since: Optional[float] = None
    who: Optional[str] = None
    via: Optional[str] = None
    switching: bool = False
    """Whether the gateway is starting or stopping the app now."""
    switch: Optional[str] = None
    """Which: "starting" (a restart too) or "stopping"; None between switches."""
    other_host: Optional[OtherHost] = None
    last_exit: Optional[LastExit] = None
    apps: List[GatewayApp] = field(default_factory=list)
    last_experiment: Optional[str] = None
    recent_experiments: List[RecentExperiment] = field(default_factory=list)
    """The recent experiments on this computer, to load one."""
    experiments_folder: Optional[str] = None
    """Where a new experiment goes."""
    connection: List[str] = field(default_factory=list)
    """The flags the app connects with as it starts; none: the operator connects."""
    configurations: List[GatewayConfiguration] = field(default_factory=list)
    """The microscope configurations saved on this computer, for a start to connect."""
    newer: Optional[Newer] = None
    """A newer release, or commits on main, than the code this gateway runs."""
    app_url: Optional[str] = None
    """The running App Server's address, for the link to the app's pages."""
    health: Optional[ServersHealth] = None
    """How the App Server and its microscope are (`fibsem.gateway.health`)."""
    device_servers: List[Dict[str, Any]] = field(default_factory=list)
    """The Device Servers the microscope reaches, this computer's own first, each with
    how it answered (`fibsem.gateway.device_servers`): what a hub reads."""
    device_servers_file: Optional[str] = None
    """The configuration they are read from, which the page's Add edits."""
    started: Optional[float] = None
    """When this gateway started: a page sees a restart by it changing."""
    role: Optional[Dict[str, Any]] = None
    """``{role, suggested, parts}`` (`fibsem.gateway.roles.state`)."""
    utc_offset_min: Optional[int] = None
    """This computer's clock offset from UTC in minutes, so a page elsewhere
    stamps a new experiment's name with the time here."""


@dataclass
class GatewayConfiguration:
    """A microscope configuration saved on this computer."""

    name: str
    default: bool = False


@dataclass
class Switch:
    """One line of the gateway's history: a start or stop of the app,
    (*kind* ``agent``) an agent the operator allowed or denied or a setting
    changed, or (*kind* ``event``) something the gateway noticed itself."""

    at: float
    to_mode: str
    from_mode: str
    who: str
    via: str
    result: str
    app: Optional[str] = None
    experiment: Optional[str] = None
    window: Optional[bool] = None
    kind: Optional[str] = None


@dataclass
class History:
    switches: List[Switch] = field(default_factory=list)
    # Whether the file holds older starts and stops than these.
    more: bool = False


def _utc_offset_min() -> int:
    """This computer's local time zone offset from UTC now, in minutes."""
    offset = datetime.now().astimezone().utcoffset()
    return round(offset.total_seconds() / 60) if offset is not None else 0


def close_file(pid: Optional[int], home: Path = DISCOVERY_DIR) -> Path:
    """The file that asks the window with *pid* to close
    (`fibsem.tools.desktop_launch.watch_for_close`)."""
    return home / f"gateway-close-{pid}"


def write_gateway_file(
    url: str, connect_token: Optional[str], path: Optional[Path] = None
) -> Path:
    """``{"url", "pid", "connect_token"}``, readable by this computer's user only:
    the connect token lets a program here ask the operator to let it in."""
    path = Path(path or GATEWAY_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"url": url, **this_process()}
    if connect_token is not None:
        payload["connect_token"] = connect_token
    write_atomic(path, json.dumps(payload, indent=2), mode=0o600)
    return path


def saved_configurations() -> List[dict]:
    """``fibsem.config.saved_configurations``: ``{name, path, default}`` each."""
    from fibsem.config import saved_configurations

    return saved_configurations()


def _setting_flags(app: App, settings: Optional[Dict[str, Any]]) -> List[str]:
    """*app*'s own start settings as its flags, ``--<name> <value>``: the given
    value, else its default; an empty one passes nothing. A name it doesn't
    take is refused."""
    given = dict(settings or {})
    known = {setting.name: setting for setting in app.settings}
    unknown = sorted(set(given) - set(known))
    if unknown:
        raise GatewayRefused(
            422,
            "bad_setting",
            f"{app.name} takes no setting {', '.join(unknown)}"
            + (f" (it takes {', '.join(known)})." if known else "."),
        )
    flags: List[str] = []
    for name, setting in known.items():
        value = given.get(name)
        value = setting.default if value is None else str(value).strip()
        if value:
            flags += [f"--{name}", value]
    return flags


def _without_config(flags: List[str]) -> List[str]:
    """*flags* with any ``--config <file>`` (or ``--config=<file>``) left out."""
    kept: List[str] = []
    skip = False
    for flag in flags:
        if skip:
            skip = False
        elif flag == "--config":
            skip = True
        elif not flag.startswith("--config="):
            kept.append(flag)
    return kept


def _check_experiment(experiment: Optional[str], create: bool) -> None:
    """Refuse an experiment folder the app could not open or make."""
    if create and not experiment:
        raise GatewayRefused(422, "no_folder", "Name the new experiment's folder.")
    if not experiment:
        return
    folder = Path(experiment)
    if create:
        if folder.exists():
            raise GatewayRefused(409, "exists", f"{folder} already exists.")
        if not folder.parent.is_dir():
            raise GatewayRefused(
                422, "no_parent", f"There is no folder {folder.parent}."
            )
    elif not (folder / EXPERIMENT_FILE).is_file():
        raise GatewayRefused(422, "no_experiment", f"No experiment in {folder}.")


def last_experiment() -> Optional[str]:
    """The folder of the last experiment opened on this computer, as ``--last`` opens it."""
    from fibsem.config import get_last_experiment_file

    path = get_last_experiment_file()
    return str(Path(path).parent) if path else None


# Each recent experiment's summary, kept until its file changes: parsing an
# experiment.yaml takes up to seconds and the page reads the state often.
_recent_kept: Dict[str, Tuple[Tuple[int, int], "RecentExperiment"]] = {}


def recent_experiments() -> List["RecentExperiment"]:
    """The recent experiments on this computer still on disk, newest first."""
    from fibsem.config import peek_experiment, recent_experiment_paths

    found = []
    for path in recent_experiment_paths():
        try:
            info = os.stat(path)
        except OSError:
            continue
        stamp = (info.st_mtime_ns, info.st_size)
        kept = _recent_kept.get(path)
        if kept is None or kept[0] != stamp:
            s = peek_experiment(path)
            kept = (stamp, RecentExperiment(s.name, str(Path(path).parent), s.app))
            _recent_kept[path] = kept
        found.append(kept[1])
    return found


def experiments_folder() -> str:
    """Where a new experiment goes: the preference, or the default folder."""
    from fibsem.workflows.experiments import default_experiment_directory

    return default_experiment_directory(quiet=True)


def _tail(path: Path, lines: int) -> List[str]:
    """The last *lines* lines of *path*, reading only the end of the file."""
    with open(path, "rb") as f:
        size = f.seek(0, os.SEEK_END)
        want = 512 * lines
        while True:
            start = max(0, size - want)
            f.seek(start)
            found = f.read().decode("utf-8", errors="replace").splitlines()
            if start == 0 or len(found) > lines:
                # the first line read may be cut off part way
                return found[-lines:] if start == 0 else found[1:][-lines:]
            want *= 4


def _python() -> str:
    """The interpreter to run children with: ``python`` beside a ``pythonw``,
    whose children would have no standard streams for their log."""
    exe = Path(sys.executable)
    if exe.stem.lower() == "pythonw":
        console = exe.with_name("python" + exe.suffix)
        if console.exists():
            return str(console)
    return str(exe)


def workflow_running(url: str) -> Optional[str]:
    """What the App Server at *url* is busy with, so stopping it now would
    cut it off: a workflow, milling or imaging still in progress (an agent's
    or the operator's by hand), or someone holding the microscope. None when
    it isn't, or doesn't answer."""
    # Here, not at the top: host.py imports GatewayRefused from this module.
    from fibsem.gateway.host import call_host

    try:
        status = call_host(url, "GET", "/app/workflow/status", timeout=3.0)
    except (GatewayRefused, ValueError):
        return None
    if not isinstance(status, dict):
        return None
    if (status.get("workflow") or {}).get("running"):
        return "A workflow is running"
    progress = status.get("progress")
    if (
        isinstance(progress, dict)
        and progress.get("label")
        and not progress.get("outcome")
    ):
        return f"{progress['label']} is in progress"
    held = status.get("in_control")
    if isinstance(held, dict) and held.get("action"):
        return f"The {held.get('by') or 'agent'} is {held['action']}"
    return None


class Gateway:
    """The app, its process, and the history of starts and stops.

    *connection* is the flags the app connects with as it starts
    (`fibsem.drivers.connection_flags.connection_parser`); without them it starts with
    no microscope. *home* holds the history, logs and stop files."""

    def __init__(
        self,
        connection: Optional[List[str]] = None,
        home: Optional[Path] = None,
        app_registry: Callable[[], Dict[str, App]] = apps,
        last: Callable[[], Optional[str]] = last_experiment,
        recent: Callable[[], List[RecentExperiment]] = recent_experiments,
        new_folder: Callable[[], str] = experiments_folder,
        configurations: Callable[[], List[dict]] = saved_configurations,
        discovery: Callable[[], Optional[dict]] = read_discovery_file,
        running: Callable[[str], Any] = workflow_running,
        python: Optional[str] = None,
        stop_wait_s: float = STOP_WAIT_S,
        newer: Callable[[], Optional[Newer]] = check_newer,
        health: Optional[HealthWatch] = None,
    ):
        self._connection = list(connection or [])
        # The flags the running app was started with (`connection_flags`).
        self._started_connection: Optional[List[str]] = None
        self._home = Path(home) if home is not None else DISCOVERY_DIR
        self._apps = app_registry
        self._last = last
        self._recent = recent
        self._new_folder = new_folder
        self._configurations = configurations
        self._facts: Optional[dict] = None
        self._facts_lock = threading.Lock()
        self._facts_due = threading.Event()
        self._discovery = discovery
        self._running = running
        self._python = python or _python()
        self._stop_wait_s = stop_wait_s
        self._check_newer = newer
        self._newer: Optional[Newer] = None
        self._lock = threading.RLock()
        # The switch in progress (STARTING or STOPPING), else None: the one
        # place it is kept, so replacing the state mid-switch can't drop it.
        self._switch: Optional[str] = None
        self._proc: Optional[subprocess.Popen] = None
        self._claimed: Optional[int] = None
        self._stop_file: Optional[Path] = None
        self._log: Optional[Path] = None
        self._state = GatewayState(mode=OFF, version=fibsem.__version__)
        self._started = time.time()
        self._watcher: Optional[threading.Thread] = None
        # Asked on its own thread from `start`; the state carries its last.
        self.health = health or HealthWatch(self.mode, discovery)
        if isinstance(self.health, HealthWatch):
            self.health.on_change.append(self._health_changed)
        self._closed = threading.Event()
        # Run before the app stops, once the stop is sure (the agent's end).
        self.before_stop: List[Callable[[], None]] = []
        # Called on the watcher's thread after each poll.
        self.watchers: List[Callable[[], Any]] = []
        # The Device Servers for `GatewayState.device_servers`, set by the run.
        self.device_servers: Callable[[], List[Dict[str, Any]]] = list
        # What this computer is for and the parts it runs (fibsem.gateway.roles).
        self.role: Callable[[], Optional[Dict[str, Any]]] = lambda: None
        self.device_servers_file: Callable[[], Optional[str]] = lambda: None

    @property
    def history_file(self) -> Path:
        return self._home / "gateway-history.jsonl"

    # -- reading -----------------------------------------------------------

    def mode(self) -> GatewayState:
        """The state's mode and switch only, cheap to read every second."""
        with self._lock:
            state = replace(self._state)
            state.switch = self._switch
            state.switching = self._switch is not None
        return state

    def state(self) -> GatewayState:
        with self._lock:
            state = replace(self._state)
            state.switch = self._switch
            state.switching = self._switch is not None
        state.other_host = self._other_host()
        state.utc_offset_min = _utc_offset_min()
        facts = self._facts if self._facts is not None else self.refresh_facts()
        state.apps = [
            GatewayApp(
                key=key,
                name=app.name,
                headless=app.serve is not None,
                opens_experiments=app.opens_experiments,
                connects_microscope=app.connects_microscope,
                has_window=app.has_window,
                settings=[
                    {"name": s.name, "label": s.label, "default": s.default}
                    for s in app.settings
                ],
            )
            for key, app in facts["apps"].items()
        ]
        state.last_experiment = facts["last"]
        state.recent_experiments = facts["recent"]
        state.experiments_folder = facts["folder"]
        state.connection = list(self._connection)
        state.configurations = [
            GatewayConfiguration(name=c["name"], default=c["default"])
            for c in facts["configurations"]
        ]
        state.newer = self._newer
        found = self._discovery()
        state.app_url = found["url"] if found else None
        state.health = self.health.state()
        state.device_servers = self.device_servers()
        state.device_servers_file = self.device_servers_file()
        state.started = self._started
        state.role = self.role()
        return state

    def _health_changed(self, piece: str, was: str, now: str, detail: Any) -> None:
        """Say on Slack when the microscope stops answering, and when it
        answers again: from here, as the App Server may be the one stuck.
        Posted on a thread of its own, so the health watch never waits."""
        if piece != "microscope":
            return
        if now == NOT_ANSWERING:
            headline = "The microscope isn't answering"
            lines = [
                str(detail or ""),
                "Nothing the agent or a run asks of it gets an answer.",
            ]
        elif was == NOT_ANSWERING and now in (OK, SLOW, SHARED):
            headline, lines = "The microscope answers again", []
        else:
            return
        alert = Alert(
            f"health|{piece}|{now}|{time.time()}",
            MICROSCOPE_NOT_ANSWERING,
            headline,
            [line for line in lines if line],
            sender=f"fibsemOS: {socket.gethostname()}",
        )
        threading.Thread(
            target=post_event, args=(alert,), name="fibsem-health-post", daemon=True
        ).start()

    def refresh_facts(self) -> dict:
        """Read the facts that come from disk again. One that fails keeps its
        last value."""
        with self._facts_lock:
            facts = dict(self._facts or {})
            for name, read, empty in (
                ("apps", self._apps, {}),
                ("last", self._last, None),
                ("recent", self._recent, []),
                ("folder", self._new_folder, ""),
                ("configurations", self._configurations, []),
            ):
                try:
                    facts[name] = read()
                except Exception:  # noqa: BLE001 - the page shows the last read
                    logger.debug(f"Reading the gateway's {name} failed", exc_info=True)
                    facts.setdefault(name, empty)
            self._facts = facts
            return facts

    def check_newer(self) -> None:
        """Ask whether newer code exists (PyPI, or GitHub for a checkout)."""
        try:
            self._newer = self._check_newer()
        except Exception:  # noqa: BLE001 - offline is normal; never fail
            logger.debug("Update check failed", exc_info=True)

    def history(self, limit: int = HISTORY_SHOWN) -> History:
        """The newest *limit* starts and stops, newest first."""
        limit = max(1, min(int(limit), HISTORY_MAX))
        try:
            lines = _tail(self.history_file, limit + 1)
        except OSError:
            return History()
        more = len(lines) > limit
        switches = []
        for line in reversed(lines[-limit:]):
            try:
                switches.append(Switch(**json.loads(line)))
            except (ValueError, TypeError):
                continue
        return History(switches=switches, more=more)

    def _other_host(self) -> Optional[OtherHost]:
        found = self._discovery()
        if found is None:
            return None
        pid = found.get("pid")
        with self._lock:
            ours = {self._state.pid, self._claimed}
        return None if pid in ours else OtherHost(pid=pid, url=found["url"])

    def _run_going(self):
        """What the app is busy with (`workflow_running`), else None."""
        found = self._discovery()
        return self._running(found["url"]) if found is not None else None

    # -- starting and stopping ---------------------------------------------

    def start_app(
        self,
        who: str,
        via: str,
        app: Optional[str] = None,
        window: bool = True,
        experiment: Optional[str] = None,
        last: bool = False,
        force: bool = False,
        connect: Optional[bool] = None,
        configuration: Optional[str] = None,
        create: bool = False,
        settings: Optional[Dict[str, Any]] = None,
    ) -> GatewayState:
        """Start *app*'s host, with its window at this computer or without, stopping
        the running one first. *experiment* is a folder to open, or with
        *create* a new one to make. *connect* connects *configuration* (the
        default one without) as it starts, or nothing when False; None keeps
        the gateway's own connection flags. *settings* are the app's own
        (`App.settings`), by name. An app passes over what it doesn't take: an
        experiment, a connection, or a window it hasn't (it then runs its
        headless command). Raises `GatewayRefused` when it can't."""
        chosen = self._app(app, window)
        window = window and chosen.has_window
        flags = _setting_flags(chosen, settings)
        if not chosen.opens_experiments:
            experiment, last, create = None, False, False
        _check_experiment(experiment, create)
        connection = (
            self._start_connection(connect, configuration)
            if chosen.connects_microscope
            else []
        )
        with self._take(who, via, RUNNING, app, experiment, window):
            # Everything that can refuse first: a refused start never leaves
            # the running app stopped. (Its own host isn't another's.)
            other = self._other_host()
            if other is not None:
                raise GatewayRefused(
                    409,
                    "held",
                    f"Another App Server (pid {other.pid}) has control of the microscope: "
                    "close it at the computer first.",
                )
            if self._state.mode != OFF:
                was = self._state.app, self._state.experiment, self._state.window
                self._stop_current(force)
                self._record(RUNNING, OFF, who, via, "stopped", *was)
            # _app refused a missing name above.
            self._start(
                cast(str, app),
                chosen,
                window,
                experiment,
                last,
                connection,
                create,
                flags,
            )
            self._record(OFF, RUNNING, who, via, "started", app, experiment, window)
            with self._lock:
                self._state.who, self._state.via = who, via
            self._keep_run()
        return self.state()

    def stop(
        self, who: str, via: str, force: bool = False, window: bool = False
    ) -> GatewayState:
        """Back to off. *window* closes a window too, for the operator only."""
        with self._take(who, via, OFF, None, None):
            if self._state.mode != OFF:
                app, experiment = self._state.app, self._state.experiment
                closing = self._state.window
                self._stop_current(force, close_window=window)
                self._record(
                    RUNNING, OFF, who, via, "stopped", app, experiment, closing
                )
        # Outside the switch: the answer says it is over.
        return self.state()

    def claim(self, pid: int, app: str, who: str, via: str) -> GatewayState:
        """A desktop launch takes the app's place with its own process *pid*."""
        self._app(app, True)
        with self._take(who, via, RUNNING, app, None, True):
            if self._state.mode != OFF:
                raise GatewayRefused(
                    409, "not_off", "The gateway is already running the app."
                )
            with self._lock:
                self._claimed = pid
                self._state = GatewayState(
                    mode=RUNNING,
                    version=self._state.version,
                    app=app,
                    window=True,
                    pid=pid,
                    since=time.time(),
                    who=who,
                    via=via,
                    last_exit=self._state.last_exit,
                )
            self._keep_run()
            self._record(OFF, RUNNING, who, via, "claimed", app, None, True)
        return self.state()

    # -- the app across a restart --------------------------------------------

    @property
    def run_file(self) -> Path:
        return self._home / RUN_FILE

    def _keep_run(self) -> None:
        with self._lock:
            state, stop_file, log = self._state, self._stop_file, self._log
        run = {
            "pid": state.pid,
            # so a later gateway never takes another process with its pid
            "pid_started": process_started(state.pid),
            "app": state.app,
            "window": state.window,
            "experiment": state.experiment,
            "since": state.since,
            "who": state.who,
            "via": state.via,
            "stop_file": str(stop_file) if stop_file else None,
            "log": str(log) if log else None,
        }
        try:
            self.run_file.parent.mkdir(parents=True, exist_ok=True)
            self.run_file.write_text(json.dumps(run))
        except OSError:
            logger.exception("Gateway: the running app not kept")

    def adopt(self) -> GatewayState:
        """Take back the app an earlier gateway here started or claimed, if its
        process still runs: the page, the window and Stop work on it again."""
        try:
            run = json.loads(self.run_file.read_text())
            pid = run["pid"]
        except (OSError, ValueError, TypeError, KeyError):
            return self.state()
        with self._lock:
            if self._state.mode != OFF:
                return self.state()
        if not same_process(pid, run.get("pid_started")):
            self.run_file.unlink(missing_ok=True)
            return self.state()
        found = self._discovery()
        if found is not None and found.get("pid") != pid:
            # Another host holds the microscope: the record is stale.
            self.run_file.unlink(missing_ok=True)
            return self.state()
        with self._lock:
            self._claimed = pid
            self._stop_file = Path(run["stop_file"]) if run.get("stop_file") else None
            self._log = Path(run["log"]) if run.get("log") else None
            self._state = GatewayState(
                mode=RUNNING,
                version=self._state.version,
                app=run.get("app"),
                window=bool(run.get("window")),
                experiment=run.get("experiment"),
                pid=pid,
                since=run.get("since"),
                who=run.get("who"),
                via=run.get("via"),
            )
        logger.info("Gateway took back %s (pid %d)", run.get("app"), pid)
        self._record(
            OFF,
            RUNNING,
            "gateway",
            "gateway",
            "taken back",
            run.get("app"),
            run.get("experiment"),
            bool(run.get("window")),
        )
        return self.state()

    def _app(self, key: Optional[str], window: bool) -> App:
        found = self._apps().get(key or "")
        if found is None:
            raise GatewayRefused(422, "bad_app", f"No app {key!r}.")
        if (not window or not found.has_window) and found.serve is None:
            raise GatewayRefused(
                422, "no_headless", f"{found.name} runs only with its window."
            )
        return found

    def connection_flags(self) -> List[str]:
        """The flags the microscope connects with: the running app's, else
        the gateway's own (``--config <file>``, say); none when neither
        says."""
        with self._lock:
            running = self._state.mode != OFF
        if running and self._started_connection is not None:
            return list(self._started_connection)
        return list(self._connection)

    def _start_connection(
        self, connect: Optional[bool], configuration: Optional[str]
    ) -> List[str]:
        """The connection flags for one start."""
        if connect is None:
            return list(self._connection)
        if not connect:
            return []
        saved = self._configurations()
        found = next(
            (
                c
                for c in saved
                if (c["name"] == configuration if configuration else c["default"])
            ),
            None,
        )
        if found is None:
            raise GatewayRefused(
                422,
                "unknown_configuration",
                f"No configuration {configuration or 'is the default'} on this computer.",
            )
        # The gateway's own flags stand beside the chosen file and outrank it,
        # so a simulator's --manufacturer Demo keeps any configuration on Demo.
        # A device the flag doesn't reach makes the file refused.
        from fibsem.gateway.demo_only import beyond_demo, on_demo

        if on_demo(self._connection):
            why = beyond_demo(str(found["path"]))
            if why is not None:
                raise GatewayRefused(
                    422,
                    "not_simulated",
                    f"{found['name']} can't be used here: this gateway runs only "
                    f"the Demo microscope, and {why}.",
                )
        return [*_without_config(self._connection), "--config", str(found["path"])]

    def _take(self, who, via, mode, app, experiment, window=None):
        gateway = self

        class _Busy:
            def __enter__(self):
                with gateway._lock:
                    if gateway._switch is not None:
                        raise GatewayRefused(
                            409,
                            "busy",
                            "The gateway is already starting or stopping the app.",
                        )
                    gateway._switch = STARTING if mode == RUNNING else STOPPING

            def __exit__(self, kind, error, tb):
                with gateway._lock:
                    gateway._switch = None
                if isinstance(error, GatewayRefused):
                    gateway._record(
                        gateway._state.mode,
                        mode,
                        who,
                        via,
                        f"refused: {error}",
                        app,
                        experiment,
                        window,
                    )
                return False

        return _Busy()

    def _start(
        self,
        key: str,
        app: App,
        window: bool,
        experiment: Optional[str],
        last: bool,
        connection: List[str],
        create: bool = False,
        flags: Optional[List[str]] = None,
    ) -> None:
        self._started_connection = list(connection)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        logs = self._home / "logs" / "gateway"
        logs.mkdir(parents=True, exist_ok=True)
        log = logs / f"{'window' if window else 'headless'}-{key}-{stamp}.log"
        # A new secret for this start, through its environment alone: the App
        # Server it hosts refuses every call without it while the gateway runs.
        secret = child_secrets.make()
        env = child_secrets.environment(secret)
        stop_file = None
        # An app with neither starts with no experiment open, if it can.
        args = [experiment] if experiment else ["--last"] if last else []
        if experiment and create:
            args.append("--create")
        args += flags or []
        if window:
            # An app with a headless command has the host's flags, and hosts
            # whatever the preference; others none.
            host = [*args, *connection, "--host"] if app.serve else []
            command = [self._python, "-m", "fibsem.tools.desktop_launch", key, *host]
            env[CHILD_ENV] = "1"
        else:
            stop_file = self._home / f"gateway-stop-{stamp}"
            stop_file.unlink(missing_ok=True)
            command = [
                self._python,
                "-m",
                "fibsem.gateway.child",
                str(stop_file),
                app.serve,
                *args,
                *(connection or ["--no-connect"] if app.connects_microscope else []),
            ]
        creation = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        with open(log, "w") as out:
            proc = subprocess.Popen(
                command,
                stdout=out,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                env=env,
                creationflags=creation,
            )
        child_secrets.keep(proc.pid, secret)
        logger.info("Gateway started %s (window: %s, pid %d)", key, window, proc.pid)
        with self._lock:
            self._proc, self._stop_file, self._log = proc, stop_file, log
            self._claimed = None
            self._state = GatewayState(
                mode=RUNNING,
                version=self._state.version,
                app=key,
                window=window,
                experiment=experiment or ("last" if last else None),
                pid=proc.pid,
                since=time.time(),
                last_exit=self._state.last_exit,
            )

    def _stop_current(self, force: bool, close_window: bool = False) -> None:
        """Stop the running app's process, or raise `GatewayRefused`."""
        if self._state.window and not close_window:
            raise GatewayRefused(
                409,
                "window_open",
                "The app's window is open: only the operator closes it.",
            )
        why = None if force else self._run_going()
        if why:
            why = why if isinstance(why, str) else "A workflow is running"
            raise GatewayRefused(
                409,
                "run_in_progress",
                f"{why}. Stop it first, or force the stop at the computer.",
            )
        for hook in self.before_stop:
            hook()
        if self._state.window:
            self._close_window()
            return
        with self._lock:
            proc, stop_file, pid = self._proc, self._stop_file, self._claimed
        if proc is None:
            self._ended(None, self._stop_pid(pid, stop_file) if pid else False)
            return
        if stop_file is not None:
            stop_file.touch()
        killed = False
        try:
            proc.wait(self._stop_wait_s)
        except subprocess.TimeoutExpired:
            logger.warning("Gateway: pid %d didn't stop; killing it", proc.pid)
            proc.kill()
            proc.wait()
            killed = True
        self._ended(proc.returncode, killed)

    def _stop_pid(self, pid: int, stop_file: Optional[Path]) -> bool:
        """Stop a process taken back from an earlier gateway, by its stop file,
        else killed. Whether it was killed."""
        if stop_file is not None:
            stop_file.touch()
        end = time.monotonic() + self._stop_wait_s
        while pid_alive(pid) and stop_file is not None:
            if time.monotonic() > end:
                break
            time.sleep(0.2)
        if not pid_alive(pid):
            return False
        logger.warning("Gateway: pid %d didn't stop; killing it", pid)
        kill_pid(pid)
        return True

    def _close_window(self) -> None:
        """Ask the window to close as its own close button does, and wait for
        its process to end. Never killed: it may be asking a question."""
        with self._lock:
            proc, pid = self._proc, self._state.pid
        ask = close_file(pid, self._home)
        ask.touch()
        end = time.monotonic() + self._stop_wait_s

        def gone() -> bool:
            return proc.poll() is not None if proc is not None else not pid_alive(pid)

        try:
            while not gone():
                if time.monotonic() > end:
                    raise GatewayRefused(
                        409,
                        "window_didnt_close",
                        "The window didn't close: it may be asking a question "
                        "at the computer.",
                    )
                time.sleep(0.2)
        finally:
            ask.unlink(missing_ok=True)
        self._ended(proc.returncode if proc is not None else None)

    def _ended(self, code: Optional[int], killed: bool = False) -> None:
        with self._lock:
            state = self._state
            if self._stop_file is not None:
                self._stop_file.unlink(missing_ok=True)
            self._state = GatewayState(
                mode=OFF,
                version=state.version,
                last_exit=LastExit(
                    window=state.window,
                    app=state.app,
                    code=code,
                    at=time.time(),
                    killed=killed,
                    log=str(self._log) if self._log else None,
                ),
            )
            self._proc = self._stop_file = self._log = None
            self._claimed = None
        self.run_file.unlink(missing_ok=True)

    def record_access(self, who: str, via: str, result: str) -> None:
        """An agent let in or turned away (``allowed claude-code on
        mac-mini``), in the history beside the starts and stops."""
        self._write(
            Switch(
                at=time.time(),
                to_mode="",
                from_mode="",
                who=who,
                via=via,
                result=result,
                kind="agent",
            )
        )

    def record_event(self, what: str) -> None:
        """Something the gateway noticed itself (a Device Server came up or
        went down), in the history as *kind* ``event``."""
        self._write(
            Switch(
                at=time.time(),
                to_mode="",
                from_mode="",
                who="gateway",
                via="",
                result=what,
                kind="event",
            )
        )

    def _record(
        self, from_mode, to_mode, who, via, result, app, experiment, window=None
    ) -> None:
        self._write(
            Switch(
                at=time.time(),
                to_mode=to_mode,
                from_mode=from_mode,
                who=who,
                via=via,
                result=result,
                app=app,
                experiment=experiment,
                window=window,
            )
        )
        # the last experiment and the recent ones may have changed
        self._facts_due.set()

    def _write(self, line: Switch) -> None:
        try:
            self.history_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.history_file, "a") as f:
                f.write(json.dumps(asdict(line)) + "\n")
        except OSError:
            logger.exception("Gateway history not written")

    # -- watching ----------------------------------------------------------

    def poll(self) -> None:
        """Notice a process that ended on its own: back to off, with its exit."""
        with self._lock:
            if self._switch is not None:
                return
            mode, proc, claimed = self._state.mode, self._proc, self._claimed
            window = self._state.window
        if mode == OFF:
            return
        if proc is not None:
            code = proc.poll()
            if code is None:
                return
        elif claimed is not None and pid_alive(claimed):
            return
        else:
            code = None
        with self._lock:
            app, experiment = self._state.app, self._state.experiment
        self._ended(code)
        result = "closed" if window else f"exited ({code})"
        self._record(
            RUNNING, OFF, "gateway", "gateway", result, app, experiment, window
        )

    def start(self) -> None:
        """Take back a running app, then watch its process on a daemon thread."""
        self.adopt()

        def loop():
            while not self._closed.wait(POLL_S):
                for watch in [self.poll, *self.watchers]:
                    try:
                        watch()
                    except Exception:  # noqa: BLE001 - the watcher never dies
                        logger.exception("Gateway watcher failed")

        def newer():
            while True:
                self.check_newer()
                if self._closed.wait(NEWER_EVERY_S):
                    return

        def facts():
            while not self._closed.is_set():
                self._facts_due.clear()
                self.refresh_facts()
                self._facts_due.wait(FACTS_EVERY_S)

        self._watcher = threading.Thread(target=loop, name="gateway", daemon=True)
        self._watcher.start()
        threading.Thread(target=facts, name="gateway-facts", daemon=True).start()
        threading.Thread(target=newer, name="gateway-newer", daemon=True).start()
        self.health.start()

    def close(self) -> None:
        """Stop watching. The app keeps running; a new gateway takes it back."""
        self._closed.set()
        self._facts_due.set()
        self.health.close()
