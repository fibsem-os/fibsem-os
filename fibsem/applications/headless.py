"""One process per microscope that starts an app's session and
its App Server, connects the microscope, and either serves until Ctrl-C or
opens the app's window on the same session. The part every app's command
shares (``fibsem-volume``, ``fibsem-autolamella-server``, and the window
commands, which hand in the window). Each app opens its own experiment."""

import argparse
import logging
import signal
import threading
from typing import Any, Callable, Optional

from fibsem.applications.session import AppSession
from fibsem.drivers.connection_flags import connection_parser, names_a_microscope
from fibsem.server.agent.setup import setup_text

logger = logging.getLogger(__name__)

__all__ = [
    "announce_host",
    "connect",
    "connection_parser",
    "names_a_microscope",
    "open_session",
    "serve_until_stopped",
]


def connect(session: AppSession, args: argparse.Namespace) -> Any:
    """Connect *session* to the microscope the connection flags name
    (`connection_parser`)."""
    return session.connect(
        args.config_path,
        manufacturer=args.manufacturer,
        ip_address=args.ip_address,
        debug=args.debug,
    )


def open_session(
    args: argparse.Namespace, experiment=None, windowed: bool = False
) -> AppSession:
    """A session connected as *args* say, with *experiment* open (when given).
    Headless it connects unless ``--no-connect`` (the default configuration
    without a flag); *windowed*, only when a flag names a microscope
    (otherwise the window's Connect does)."""
    session = AppSession()
    waits = windowed or args.no_connect
    if not waits or names_a_microscope(args):
        connect(session, args)
    if experiment is not None:
        session.adopt(experiment)
    return session


def announce_code(code: str) -> None:
    """A code a browser asked for, shown only in this terminal."""
    print(f"A browser asked to pair. Pairing code: {code} (5 minutes).", flush=True)


def announce_host(session) -> None:
    """What an app's host prints once serving: the experiment, the chat page
    and how to set up an agent."""
    host = session.app_server
    experiment = session.experiment
    what = experiment.name if experiment is not None else "no experiment"
    print(f"The App Server is serving {what} at {host.url} (agent at Watch).")
    # The plain address, never the token: scrollback and service logs keep it.
    # The pages, pairing and agents' asks are the gateway's.
    print(f"Chat and level controls: {host.connect_url}/ui/agent (on the gateway)")
    print(
        setup_text(host.connect_url)
        or "fibsem-mcp is not installed beside this Python.",
        flush=True,
    )


def serve_until_stopped(
    session,
    serve: Callable[[Any], bool],
    prog: str,
    stop: Optional[threading.Event] = None,
    announce: Callable[[Any], None] = announce_host,
) -> int:
    """``serve(session)``, ``announce(session)`` where to reach it, then wait
    for Ctrl-C (or *stop*, or a terminate signal: a service stop, a Windows
    close) and stop the run, the server and the recording. The exit code."""
    if not serve(session):
        print("error: the host did not start serving; see the log.")
        return 1
    host = session.app_server
    pairing = host.auth.pairing
    if pairing is not None:
        # Seeing this terminal is the proof: the code shows only here.
        pairing.announce = announce_code
    announce(session)
    stop = stop or threading.Event()
    _stop_on_terminate(stop)
    try:
        # in short waits: Ctrl-C does not break a bare wait on Windows
        while not stop.wait(0.5):
            pass
    except KeyboardInterrupt:
        pass
    logger.info(f"{prog}: stopping")
    session.runner.stop()
    session.runner.join(30)
    session.stop_app_server()
    session.stop_recording()
    return 0


def _stop_on_terminate(stop: threading.Event) -> None:
    """Set *stop* on Ctrl-C, SIGTERM and SIGBREAK (a Windows console close).
    SIGINT too: a server started in the background (``&``, over ssh) inherits
    it ignored, so Ctrl-C's default would never reach it. Only the main thread
    can install them."""
    if threading.current_thread() is not threading.main_thread():
        return
    for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        number = getattr(signal, name, None)
        if number is not None:
            signal.signal(number, lambda *_: stop.set())
