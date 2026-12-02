"""The running application, without Qt.

An :class:`AppSession` holds what a session of an application is: the
microscope it is connected to (connected and disconnected here, whoever asks),
the experiment it has open, the event stream of that connection, whoever
carries out the run's instructions in a window, where an edit to the
experiment runs, the run controller, and the App Server over them when one is
hosted. A window attaches to it as one client and reads and writes these
through it; the App Server is another, so nothing here may need a widget.
"""

from __future__ import annotations

import logging
import os
import threading
from concurrent.futures import Future
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from psygnal import Signal

from fibsem import config as cfg
from fibsem import utils
from fibsem.acting import AGENT, OPERATOR, ActorKind
from fibsem.ai.agent import files as agent_files
from fibsem.ai.agent.session import AgentControl
from fibsem.alerts import Alerts
from fibsem.devices.runs import Runs
from fibsem.imaging.latest import LatestImages
from fibsem.imaging.overview_session import OverviewSession
from fibsem.instrument import CONNECTED_MESSAGE, DeviceInstrument, configured_kind

# All five, so the module's old name (in workflows) still offers them until 0.8.
from fibsem.workflows.changed import (  # noqa: F401
    CONFIG,
    EXPERIMENT,
    GRID_RECORDS,
    MICROSCOPE,
    PROTOCOL,
)
from fibsem.workflows.events import EventBuffer
from fibsem.workflows.events.recording import EventRecorder
from fibsem.workflows.runner import WorkflowRunner

logger = logging.getLogger(__name__)

EditExecutor = Callable[[Callable[[], Any]], "Future[Any]"]

# Where a session's plain experiments go, one folder per session that needed one.
SESSIONS_PATH = os.path.join(cfg.LOG_PATH, "sessions")

# The last step `AppSession.connect` reports: connected, past cancelling, and the
# window's tabs are built next (on the GUI thread, which is busy until they are).
CONNECTED_STEP = "Connected. Opening the microscope's tabs…"


class LockedExecutor:
    """Runs each edit in the calling thread, one at a time: where an edit runs
    when no window owns the experiment."""

    def __init__(self) -> None:
        self._lock = threading.RLock()

    def __call__(self, call: Callable[[], Any]) -> "Future[Any]":
        outcome: "Future[Any]" = Future()
        with self._lock:
            try:
                outcome.set_result(call())
            except Exception as exc:  # noqa: BLE001 - the requester owns the failure
                outcome.set_exception(exc)
        return outcome


class AppSession:
    """The microscope, the open experiment and the connection's event stream.

    ``changed`` fires with ``MICROSCOPE`` when another microscope (or none) is
    connected, with ``EXPERIMENT`` when an experiment is opened
    (:meth:`adopt`), and with ``PROTOCOL``, ``GRID_RECORDS`` or ``CONFIG`` (and
    what the edit was) when the open experiment is edited from elsewhere, on
    the thread that changed it.
    """

    changed = Signal(str, object)

    def __init__(
        self,
        responder: Optional[Any] = None,
        executor: Optional[EditExecutor] = None,
    ) -> None:
        self._microscope: Optional[Any] = None
        # The devices a ``devices`` configuration connected, with no microscope
        # (a `DeviceInstrument`); None otherwise.
        self._devices: Optional[Any] = None
        # The connected microscope's settings (its configuration and image
        # settings), None while disconnected.
        self.settings: Optional[Any] = None
        # The configuration file the microscope was connected with.
        self.configuration_path: Optional[str] = None
        # What a connect is doing now ("Turning the beams on…"), and why the
        # last one failed; a connect from the App Server runs as a run here.
        self.connecting: Optional[str] = None
        self.connect_error: Optional[str] = None
        self.connect_runs = Runs(_Connecting())
        self._connect_lock = threading.Lock()
        self._experiment: Optional[Any] = None
        # Where what is done is recorded while no application's experiment is
        # open: a plain FibsemExperiment, made the first time the agent may act.
        self.plain_experiment: Optional[Any] = None
        # Whoever carries out the run's instructions (show these images, clear
        # the milling editor): the window's QtResponder, or none headless.
        self.responder = responder
        # The connection's event stream: made when a microscope
        # connects, whatever else runs, and recorded to events.jsonl in the
        # experiment's directory. None only while disconnected.
        self.recorder: Optional[EventRecorder] = None
        # The agent session running now (`set_agent_session`), for each
        # recorder made while it runs.
        self.agent_session_id: Optional[str] = None
        self._agent_record: Optional[Callable[[], Optional[Path]]] = None
        # The stream while there is no recorder: the agent's messages and
        # calls before a microscope connects.
        self._idle_buffer = EventBuffer()
        # Where an edit to the experiment runs: the window's GUI thread, whose
        # widgets listen to the experiment, or here under a lock.
        self.executor: EditExecutor = executor or LockedExecutor()
        # The latest image of each beam, as the window shows it, and of each
        # device that sends images: what the App Server serves and a
        # question's marker is placed on.
        self.images = LatestImages()
        # Each overview of the connected microscope, by kind.
        self._overviews: Dict[str, OverviewSession] = {}
        # Where every run starts, whoever asks.
        self.runner = WorkflowRunner(self)
        # The App Server over this session, while one is hosted.
        self.app_server: Optional[Any] = None
        # What outlives a restart of it: the agent's token and level
        # (``AuthConfig``), made when it first starts, and whether it serves
        # the microscope, None until the client first says.
        self.agent_auth: Optional[Any] = None
        self.serve_microscope: Optional[bool] = None
        # The App Server's port and discovery file, when not the defaults:
        # for another host beside this PC's own (an eval run).
        self.app_server_port: Optional[int] = None
        self.app_server_discovery: Optional[str] = None
        # The window hosts it whatever the preference, until the operator
        # turns it off in Tools → App Server (``--host``: the gateway's starts).
        self.host_app_server = False
        # Where an agent creates and finds experiments this session; None is
        # the app's default (fibsem-autolamella-server --experiments sets it).
        self.experiments_folder: Optional[str] = None
        # The agent as the operator meets it: its level, its requests and the
        # operator's messages.
        self.agent = AgentControl(self)
        # What the App Server serves for the agent (`agent_part`).
        self._agent_part: Optional[Any] = None
        # Slack messages for someone away from the instrument, while the App
        # Server is hosted (its web app is where they are answered).
        self.alerts: Optional[Alerts] = None
        # The surfaces attached to decide a run's proposals (a window: the
        # operator), while they are attached.
        self._deciders: List[ActorKind] = []
        self._analysis_services: Optional[Dict[str, Any]] = None
        # The correlation (``CorrelationSession``), made under the lock the
        # first time any thread asks for it.
        self._correlation: Optional[Any] = None
        self._correlation_lock = threading.Lock()

    def overview(self, kind: str) -> OverviewSession:
        """The connected microscope's beam (``"beam"``) or fluorescence
        (``"fm"``) overview: what its tab shows and does. Made on first use and
        kept until the microscope changes. Raises ValueError with no microscope,
        or for an FM overview on one with no FM."""
        if self.microscope is None:
            raise ValueError("No microscope is connected.")
        overview = self._overviews.get(kind)
        if overview is None or overview.microscope is not self.microscope:
            overview = OverviewSession(self.microscope, kind)
            self._overviews[kind] = overview
        return overview

    @property
    def analysis_services(self) -> Dict[str, Any]:
        """The analysis services (`fibsem.services.analysis`), made on first
        use and kept for the session: the App Server serves these and the
        widgets use the same ones, so a loaded model outlives a restart of it."""
        if self._analysis_services is None:
            from fibsem.services.analysis import analysis_services

            self._analysis_services = analysis_services()
        return self._analysis_services

    def attach_decider(self, who: ActorKind) -> Callable[[], None]:
        """``who`` is here to decide a run's proposals, until the returned
        detach is called: the window attaches the operator."""
        self._deciders.append(who)

        def detach() -> None:
            try:
                self._deciders.remove(who)
            except ValueError:
                pass

        return detach

    def deciders(self) -> Tuple[ActorKind, ...]:
        """Who can decide a proposal now: each attached surface, and the agent
        while the App Server serves it at Drive and it is listening (heard in
        the last ``AGENT_LISTENING_S``). Empty means nobody: a supervised
        proposal still waits, for someone to come back."""
        from fibsem.server.access.levels import AGENT_LISTENING_S, AgentLevel

        who = list(dict.fromkeys(self._deciders))
        host = self.app_server
        if (
            host is not None
            and host.running
            and self.agent_auth is not None
            and self.agent_auth.level is AgentLevel.DRIVE
            and AGENT not in who
        ):
            seen = self.agent.seconds_since_seen()
            if seen is not None and seen < AGENT_LISTENING_S:
                who.append(AGENT)
        return tuple(who)

    @property
    def microscope(self) -> Optional[Any]:
        """The connected FIB/SEM microscope, or None (also while only devices are)."""
        return self._microscope

    @property
    def instrument(self) -> Optional[Any]:
        """Whatever is connected: the microscope, or the devices a ``devices``
        configuration built (`fibsem.instrument.DeviceInstrument`), or None."""
        return self._microscope if self._microscope is not None else self._devices

    @microscope.setter
    def microscope(self, microscope: Optional[Any]) -> None:
        if microscope is self._microscope:
            return
        self._microscope = microscope
        self.images.follow(microscope)
        self.changed.emit(MICROSCOPE)

    def connect(
        self,
        configuration_path: Optional[str] = None,
        progress: Optional[Callable[[str], None]] = None,
        cancel: Optional[threading.Event] = None,
        **options: Any,
    ) -> Any:
        """Connect the instrument *configuration_path* names (the default
        configuration when None), record its events, and say so on
        ``changed``: a microscope, or with ``info.instrument: devices`` only the
        devices the file lists, remote ones included. Runs on the calling
        thread; *progress* hears each step, and setting *cancel* stops it
        between steps (`utils.ConnectCancelled`). *options* go to
        `utils.setup_session` (``manufacturer``, ``ip_address``, ``debug``).
        Raises ValueError while something is connected or another connect is
        under way, and whatever connecting raised."""
        if not self._connect_lock.acquire(blocking=False):
            raise ValueError("A connect is already under way.")
        try:
            if self.instrument is not None:
                raise ValueError(f"{CONNECTED_MESSAGE}; disconnect it first.")
            self.connect_error = None

            def step(line: str) -> None:
                self.connecting = line
                if progress is not None:
                    progress(line)

            step("Connecting…")
            try:
                devices = devices_configuration(configuration_path)
                if devices is not None:
                    return self._connect_devices(
                        devices, configuration_path, step, cancel
                    )
                microscope, settings = utils.setup_session(
                    config_path=configuration_path,
                    progress=step,
                    cancel=cancel,
                    **options,
                )
            except Exception as error:
                self.connect_error = str(error) or type(error).__name__
                raise
            finally:
                self.connecting = None
            if progress is not None:
                utils._report(progress, CONNECTED_STEP)
            # Heard once everything here is the new microscope's.
            with self.changed.paused():
                self.settings = settings
                self.configuration_path = getattr(
                    microscope, "configuration_path", None
                ) or (str(configuration_path) if configuration_path else None)
                self.microscope = microscope
                self.start_recording()
            return microscope
        finally:
            self._connect_lock.release()

    def connect_unless_cancelled(self, *args: Any, **kwargs: Any) -> Any:
        """`connect`, returning None when it was cancelled rather than raising:
        a cancel is the operator's choice, not a failure to log."""
        try:
            return self.connect(*args, **kwargs)
        except utils.ConnectCancelled:
            logger.info("Connecting was cancelled.")
            return None

    def _connect_devices(
        self,
        settings: Dict[str, Any],
        configuration_path: Optional[str],
        step: Callable[[str], None],
        cancel: Optional[threading.Event] = None,
    ) -> Any:
        """Build the devices a ``devices`` configuration lists and keep them as
        what is connected. Called by `connect`, under its lock."""
        from fibsem.server.devices import device_instrument

        step("Connecting the devices…")
        instrument = device_instrument(settings, allow_remote=True)
        utils.stop_if_cancelled(cancel, instrument)
        step(CONNECTED_STEP)
        with self.changed.paused():
            self.settings = None
            self.configuration_path = str(
                configuration_path or cfg.DEFAULT_CONFIGURATION_PATH
            )
            self._devices = instrument
            self.images.follow(instrument)
            self.changed.emit(MICROSCOPE)
            self.start_recording()
        return instrument

    def disconnect(self) -> Optional[str]:
        """Let the microscope (or the devices) go and stop recording their
        events; the App Server stays up. Refused (RuntimeError) while a run is
        on. Returns why the client did not close cleanly, or None: the session
        lets go of it either way."""
        instrument = self.instrument
        if instrument is None:
            return None
        if self.runner.is_running:
            raise RuntimeError("A run is on: stop it before disconnecting.")
        error = None
        try:
            instrument.disconnect()
        except Exception as e:  # noqa: BLE001 - a failed teardown still ends it
            logger.error(f"Could not cleanly disconnect: {e}")
            error = str(e)
        with self.changed.paused():
            self.stop_recording()
            self.settings = None
            self.configuration_path = None
            if instrument is self._devices:
                self._devices = None
                self.images.follow(None)
                self.changed.emit(MICROSCOPE)
            else:
                self.microscope = None
        return error

    @property
    def connection(self) -> Dict[str, Any]:
        """Whether anything is connected, with which configuration (and what
        kind of instrument), what a connect is doing or why the last failed,
        and the configurations it can connect with."""
        microscope = self.microscope
        instrument = self.instrument
        info = (
            getattr(getattr(self.settings, "system", None), "info", None)
            if microscope is not None
            else None
        )
        path = self.configuration_path
        name = next(
            (
                known
                for known, entry in cfg.USER_CONFIGURATIONS.items()
                if path and entry.get("path") == path
            ),
            None,
        )
        run = self.connect_runs.latest
        return {
            "connected": instrument is not None,
            "connecting": self.connecting,
            "error": self.connect_error or _unreachable(instrument),
            "configuration": None
            if instrument is None
            else {
                "name": name,
                "path": path,
                "manufacturer": getattr(info, "manufacturer", None),
                "model": getattr(info, "model", None),
                "address": getattr(info, "ip_address", None),
                "instrument": instrument.kind,
                "devices": sorted(instrument.devices),
            },
            "configurations": [
                {"name": known, "default": known == cfg.DEFAULT_CONFIGURATION_NAME}
                for known, entry in cfg.USER_CONFIGURATIONS.items()
                if entry.get("path")
            ],
            "run": run.to_dict() if run is not None else None,
        }

    @property
    def experiment(self) -> Optional[Any]:
        return self._experiment

    @experiment.setter
    def experiment(self, experiment: Optional[Any]) -> None:
        """The open experiment, edited where the session edits it
        (``ProposalDecisions.edit_executor``)."""
        self._experiment = experiment
        if experiment is not None:
            experiment.edit_executor = self.run_edit

    @property
    def correlation(self) -> Any:
        """The session's correlation (``CorrelationSession``), made when first
        asked for, so nothing here imports the correlation package until then.
        A new experiment starts a new one (see :meth:`adopt`)."""
        with self._correlation_lock:
            if self._correlation is None:
                from fibsem.correlation.session import CorrelationSession

                self._correlation = CorrelationSession()
            return self._correlation

    def run_edit(self, call: Callable[[], Any]) -> "Future[Any]":
        """Run ``call()`` where the experiment is edited; any thread. Resolves
        to its result, or its exception."""
        return self.executor(call)

    def adopt(self, experiment: Any) -> None:
        """Open ``experiment``: the session's, the one its events are recorded
        to and the one the process logs to from now on. The correlation belongs
        to the experiment it was made in, so the next one asked for is a fresh
        one."""
        with self._correlation_lock:
            self._correlation = None
        if self.recorder is not None:
            self.recorder.set_experiment(experiment.path, experiment)
        self.experiment = experiment
        experiment.configure_logging()
        logger.info(f"Logging to experiment {experiment.name} at {experiment.path}")
        self._log_instrument()
        self.changed.emit(EXPERIMENT)

    def _log_instrument(self) -> None:
        """One line naming the connected microscope and its versions, so the
        experiment's log says what it ran against."""
        info = getattr(getattr(self.microscope, "system", None), "info", None)
        if info is None:
            return
        try:
            versions = ", ".join(f"{k} {v}" for k, v in info.versions().items())
            logger.info(
                f"Microscope: {info.manufacturer} {info.model}, serial "
                f"{info.serial_number}; {versions or 'versions unknown'}"
            )
        except Exception:  # noqa: BLE001 - a log line must not stop adoption
            logger.debug("Could not log the microscope's versions.", exc_info=True)

    def recording_experiment(self) -> Any:
        """The experiment what is done now is recorded to: the open one, or else
        the session's plain one, made under the log folder the first time it is
        needed. Raises OSError when it cannot be made."""
        if self.experiment is not None:
            return self.experiment
        if self.plain_experiment is None:
            from fibsem.workflows.experiment import FibsemExperiment

            name = datetime.now().strftime("session-%Y-%m-%d-%H-%M-%S")
            self.plain_experiment = FibsemExperiment.create(SESSIONS_PATH, name)
            if self.recorder is not None:
                self.recorder.set_experiment(
                    self.plain_experiment.path, self.plain_experiment, plain=True
                )
        return self.plain_experiment

    @property
    def event_buffer(self) -> EventBuffer:
        """The session's event stream: the recorder's while a microscope is
        connected, else the session's own. A reader tells them apart by the
        buffer's ``stream``."""
        recorder = self.recorder
        return recorder.buffer if recorder is not None else self._idle_buffer

    def record_event(self, kind: str, payload: Dict[str, Any]) -> None:
        """Put an event on the session's record, as whoever marked this
        thread."""
        self.event_buffer.append(kind, payload)

    def start_recording(self) -> None:
        """Record events for what is connected (the microscope, or the devices).

        Keeps the stream it has for the same one: a client may ask again
        whenever it refreshes. Another gets a new stream, and nothing
        connected none. Never raises: the recording is a record of the
        connection, and failing to keep one must not stop the connection being
        used.
        """
        instrument = self.instrument
        recorder = self.recorder
        if recorder is not None and recorder.microscope is instrument:
            return
        self.stop_recording()
        if instrument is None:
            return
        recorded = self.experiment or self.plain_experiment
        try:
            self.recorder = EventRecorder(
                instrument,
                experiment_path=recorded.path if recorded else None,
                # tasks and the agent mark their own calls; the rest are the
                # operator's
                default_actor=OPERATOR,
                experiment=recorded,
                plain=self.experiment is None,
            )
            self.recorder.set_agent_session(self.agent_session_id, self._agent_record)
        except Exception:
            logger.exception("event stream failed to start; continuing without it")
            self.recorder = None

    def set_agent_session(self, session_id: Optional[str]) -> None:
        """The agent session running now (None for none): its conversation is
        recorded to its own folder (`EventRecorder.set_agent_session`)."""
        self.agent_session_id = session_id
        self._agent_record = (
            (lambda: agent_files.session_record_file(session_id))
            if session_id
            else None
        )
        if self.recorder is not None:
            self.recorder.set_agent_session(session_id, self._agent_record)

    def record_files(self, experiment_path: Optional[str]) -> List[Path]:
        """The files the chat and notes are read from: the agent session's own
        record, then the experiment's at *experiment_path*
        (`fibsem.ai.agent.files.record_files`)."""
        return agent_files.record_files(self.agent_session_id, experiment_path)

    def stop_recording(self) -> None:
        """Close the event stream, whose writer thread would otherwise run
        until the process ends."""
        if self.recorder is not None:
            self.recorder.close()
            self.recorder = None

    @property
    def agent_part(self) -> Any:
        """What the App Server serves for the agent, handed to it when it
        starts (`fibsem.server.agent_part.AgentPart`). Made on first use, so
        a session that never hosts a server never loads the server's code."""
        if self._agent_part is None:
            from fibsem.server.agent.part import agent_part

            self._agent_part = agent_part()
        return self._agent_part

    def start_app_server(self, app_context: Callable[[], Any]) -> bool:
        """Host the App Server over this session, or keep the one running.

        ``app_context`` builds the application's ``/app`` view over the
        session. Never raises (see ``fibsem.server.hosting``).
        """
        from fibsem.server import hosting

        if self.app_server is None:
            where = {}
            if self.app_server_port is not None:
                where["port"] = self.app_server_port
            if self.app_server_discovery is not None:
                where["discovery_path"] = self.app_server_discovery
            self.app_server = hosting.AppServerHost(
                self,
                app_context,
                serve_microscope=self.serve_microscope is not False,
                **where,
            )
        started = self.app_server.start()
        if started:
            self.agent.keep_pictures()
            if self.alerts is None:
                self.alerts = Alerts(self, link=f"{self.app_server.connect_url}/ui")
                self.alerts.start()
        return started

    def stop_app_server(self) -> None:
        self.agent.stop_pictures()
        if self.alerts is not None:
            self.alerts.stop()
            self.alerts = None
        if self.app_server is not None:
            self.app_server.stop()

    def set_serve_microscope(self, serve: bool) -> bool:
        """Serve the microscope, or stop serving it. The routes are fixed when
        the server starts, so a running one is dropped; returns whether it was
        running, for the client to start it again."""
        self.serve_microscope = bool(serve)
        host = self.app_server
        if host is None or host.serve_microscope == self.serve_microscope:
            return False
        was_running = host.running
        host.stop()
        self.app_server = None
        return was_running


class _Connecting:
    """What the session's connect runs are on (`Runs`): the connection."""

    name = "connection"
    session = None


def devices_configuration(path: Optional[str]) -> Optional[Dict[str, Any]]:
    """The settings of *path* (the default configuration when None) when it
    connects only devices (``info.instrument: devices``), else None: also for a
    file that can't be read, which connecting then reports as before."""
    from fibsem.server.devices import read_server_settings

    try:
        settings = read_server_settings(str(path or cfg.DEFAULT_CONFIGURATION_PATH))
    except (OSError, ValueError):
        return None
    if not isinstance(settings, dict):
        return None
    return settings if configured_kind(settings) == DeviceInstrument.kind else None


def _unreachable(instrument: Any) -> Optional[str]:
    """Why a connected instrument on another computer can't be used now (its
    App Server stopped answering), else None. It comes back by itself."""
    if instrument is None or getattr(instrument, "reachable", True):
        return None
    where = getattr(instrument, "url", "the other computer")
    return f"The App Server at {where} is not answering; calls fail until it is back."
