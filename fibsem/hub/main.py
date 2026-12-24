"""``agent-hub``: run the hub on this computer, and ask the one that runs.

``agent-hub`` (or ``run``) runs it in a small window (the gateway's, with the
Hub's rows), or until Ctrl-C with ``--no-window`` or where no window can open.
``open`` opens its page in this computer's browser, ``status`` lists the instruments
as the running hub last read them, ``pair`` shows a code that signs a browser
on another computer in (``--admin``: one that may also change the agents'
setup), ``shortcut`` puts an "Agent Hub" shortcut on the
Desktop, and ``stop`` stops it. The shortcut runs ``agent-hub-open``: it starts
the Hub when none runs and brings its window to the front.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence

from fibsem import diagnostics
from fibsem.api.discovery import DISCOVERY_DIR
from fibsem.api.operator_token import read_operator_token
from fibsem.config import USER_PREFERENCES_PATH
from fibsem.gateway.main import pythonw
from fibsem.hub import agent_settings
from fibsem.hub.agents import HubAgents, stored_key
from fibsem.hub.ask import Asking, build_ask_router
from fibsem.hub.history import HubHistory
from fibsem.hub.hub import Hub
from fibsem.hub.marks import Marks
from fibsem.hub.persistent import PersistentAgents, build_persistent_router
from fibsem.hub.server import ADMIN, build_hub_app, hub_auth
from fibsem.hub.simulator import Simulator
from fibsem.hub.slack import HubSlack
from fibsem.server.uvicorn_server import Server
from fibsem.tools.apps import HUB
from fibsem.tools.desktop_shortcut import create_desktop_shortcut
from fibsem.util.files import write_atomic
from fibsem.util.process import pid_alive

logger = logging.getLogger(__name__)

HUB_PORT = 8020
# The running hub's ``{"url", "pid"}``.
RUNNING_FILE = DISCOVERY_DIR / "hub.json"


def read_running(path: Optional[Path] = None) -> Optional[dict]:
    """The running hub's ``{"url", "pid"}``, or None when none runs."""
    try:
        data = json.loads((path or RUNNING_FILE).read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or "url" not in data:
        return None
    return data if pid_alive(data.get("pid")) else None


def _ask(route: str, method: str = "GET", body: Optional[dict] = None):
    """The running hub's answer to *route*, as the operator; None when no hub
    runs here."""
    found = read_running()
    if found is None:
        return None
    request = urllib.request.Request(
        found["url"] + route,
        method=method,
        data=json.dumps(body).encode("utf-8") if body is not None else None,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {read_operator_token()}",
        },
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.loads(response.read().decode("utf-8"))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-hub",
        description="Reach a lab's microscope computers from this one. Run it on a computer "
        "away from the microscopes: each microscope computer runs fibsem-gateway.",
    )
    commands = parser.add_subparsers(dest="command")
    run_ = commands.add_parser("run", help="Run the hub (the default).")
    run_.add_argument("--port", type=int, default=HUB_PORT)
    run_.add_argument(
        "--no-window", action="store_true", help="Run without the Hub's window."
    )
    run_.add_argument(
        "--minimised", action="store_true", help="Start with the window minimised."
    )
    commands.add_parser("open", help="Open the hub's page in this computer's browser.")
    commands.add_parser("status", help="List the instruments as last read.")
    pair_ = commands.add_parser("pair", help="Show a code that signs a browser in.")
    pair_.add_argument(
        "--admin",
        action="store_true",
        help="A browser that may also change the agents' setup, as this computer's page does.",
    )
    commands.add_parser(
        "shortcut", help='Put an "Agent Hub" shortcut on the Desktop that opens it.'
    )
    commands.add_parser("stop", help="Stop the hub.")
    return parser


def _stop_on_signals(stopping: threading.Event) -> None:
    """A Hub told to go (kill, its terminal closed) stops as Ctrl-C stops it:
    its agents are ended and their slots given back, not left running."""
    for name in ("SIGTERM", "SIGHUP"):
        number = getattr(signal, name, None)
        if number is None:
            continue
        try:
            signal.signal(number, lambda *_: stopping.set())
        except (ValueError, OSError):
            # Not the main thread, or not a signal this system lets us take.
            logger.debug("No handler for %s.", name, exc_info=True)


def _persistent(hub, agents, history, slack) -> PersistentAgents:
    """The persistent agents, woken by the Hub's events as its Slack hears them."""
    persistent = PersistentAgents(
        agents, history, launch=lambda asked: agent_settings.launch(hub, asked)
    )
    slack.heard = persistent.heard
    return persistent


def _with_persistent(app, persistent: PersistentAgents, auth, agents, history):
    """*app* with the persistent agents' routes (`build_persistent_router`)
    and the agents' questions to each other (`build_ask_router`)."""
    app.include_router(build_persistent_router(persistent, auth))
    asking = Asking(agents, persistent.tell, history, persistent.name_of)
    app.include_router(build_ask_router(asking, agents.caller))
    return app


def run(port: int, window: bool = True, minimised: bool = False) -> int:
    import uvicorn

    running = read_running()
    if running is not None:
        print(f"A hub already runs here (pid {running['pid']}, {running['url']}).")
        return 1
    # The Hub's own log file, as a gateway has one: what happened to a
    # tunnel or a slot is still there after its terminal is closed.
    diagnostics.install("agent-hub")
    hub = Hub()
    move_old_settings(hub)
    history = HubHistory()
    auth = hub_auth()
    agents = HubAgents(
        hub,
        api_key=stored_key,
        history=history,
        auth=auth,
        url=lambda: f"http://127.0.0.1:{port}",
    )
    slack = _slack(hub, agents, port)
    persistent = _persistent(hub, agents, history, slack)
    simulator = Simulator(hub)
    stopping = threading.Event()
    # The window sets *has_window* once up; the shortcut sets *bring_forward*.
    has_window = threading.Event()
    bring_forward = threading.Event()

    def on_show() -> bool:
        if has_window.is_set():
            bring_forward.set()
        return has_window.is_set()

    server = Server(
        uvicorn.Config(
            _with_persistent(
                build_hub_app(
                    hub,
                    auth,
                    stopping.set,
                    agents,
                    simulator,
                    history,
                    on_show,
                    slack=slack,
                ),
                persistent,
                auth,
                agents,
                history,
            ),
            host="127.0.0.1",
            port=port,
            log_level="warning",
        )
    )
    # uvicorn declares it a method; replaced so a thread can run the server.
    server.install_signal_handlers = lambda: None  # pyright: ignore[reportAttributeAccessIssue]
    thread = threading.Thread(target=server.run, name="hub-http", daemon=True)
    thread.start()
    RUNNING_FILE.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(
        RUNNING_FILE,
        json.dumps({"url": f"http://127.0.0.1:{port}", "pid": os.getpid()}),
    )
    hub.start()
    agents.start_keeping()
    slack.start(lambda: (hub.state(), agents.waiting()))
    _stop_on_signals(stopping)
    print(f"Hub at http://127.0.0.1:{port}. Its page: agent-hub open")
    try:
        if not (
            window
            and _run_window(
                hub,
                auth,
                port,
                agents,
                stopping,
                minimised,
                (has_window, bring_forward),
            )
        ):
            # in short waits: Ctrl-C does not break a bare wait on Windows
            while not stopping.wait(0.5):
                pass
    except KeyboardInterrupt:
        pass
    finally:
        # Before the tunnels close: each slot is given back through one.
        agents.stop()
        slack.stop()
        simulator.stop()
        hub.stop()
        server.should_exit = True
        RUNNING_FILE.unlink(missing_ok=True)
        thread.join(10)
    return 0


# The Hub's settings as user preferences once named them (``install.hub``),
# by what the Hub's own file calls each.
_OLD_SETTINGS = {
    "free_agents": "agents_with_no_instrument",
    "data_folders": "data_folders",
    "allowed_sites": "allowed_sites",
    "offer_agent_settings": "offer_agent_settings",
}


def move_old_settings(hub: Hub, preferences: Optional[Path] = None) -> None:
    """Carry the Hub's settings from user preferences, where they once were,
    into the Hub's own file: once, and only those the file doesn't have."""
    import yaml

    try:
        saved = yaml.safe_load(
            Path(preferences or USER_PREFERENCES_PATH).read_text(encoding="utf-8")
        )
    except (OSError, yaml.YAMLError):
        return
    install = saved.get("install") if isinstance(saved, dict) else None
    old = install.get("hub") if isinstance(install, dict) else None
    if not isinstance(old, dict):
        return
    have = hub.settings()
    moved = {
        new: old[was]
        for was, new in _OLD_SETTINGS.items()
        if was in old and new not in have
    }
    if moved:
        hub.set_settings(**moved)


def _slack(hub: Hub, agents: HubAgents, port: int) -> HubSlack:
    """The Hub's own Slack messages, told of each agent's end and sending
    the notifications of agents with no instrument."""
    marks = Marks(agents.root)
    slack = HubSlack(
        hub,
        agents.root,
        title=lambda session_id: marks.of(session_id).get("title"),
        link=lambda: f"http://127.0.0.1:{port}/ui",
    )
    agents.on_ended = slack.ended_later
    if agents.servers is not None:
        agents.servers.notify = lambda session_id, text: slack.notify(
            session_id, text, agents.about(session_id)
        )
    return slack


def _run_window(hub, auth, port, agents, stopping, minimised, shown) -> bool:
    """The window until it closes (or *stopping*); False when Qt or a display
    isn't there."""
    try:
        from fibsem.hub.ui.window import run_window
    except ImportError:
        return False
    return run_window(hub, auth, port, agents, stopping, minimised, shown)


def start_hub(args: Sequence[str] = ()) -> None:
    """Run the Hub apart from this process, with its window, as
    `fibsem.gateway.main.start_gateway` runs a gateway."""
    flags: Dict[str, Any]
    if sys.platform == "win32":
        python = pythonw()
        flags = {
            "creationflags": subprocess.DETACHED_PROCESS
            | subprocess.CREATE_NEW_PROCESS_GROUP
        }
    else:
        python = Path(sys.executable)
        flags = {"start_new_session": True}
    subprocess.Popen(
        [str(python), "-m", "fibsem.hub", "run", *args],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        cwd=str(Path.home()),
        **flags,
    )


HUB_WAIT_S = 60.0
# How long a Hub just started has to open its window.
WINDOW_WAIT_S = 15.0


def open_hub(
    open_page: Callable[[str], Any] = webbrowser.open,
    ask: Optional[Callable[..., Any]] = None,
    start: Callable[[], None] = start_hub,
    found: Optional[Callable[[], Optional[dict]]] = None,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """The Hub's window in front, the Hub started first when none runs; its
    page in the browser when it runs without a window. What the "Agent Hub"
    desktop shortcut does."""
    ask = ask or _ask
    found = found or read_running
    started = found() is None
    if started:
        start()
        deadline = clock() + HUB_WAIT_S
        while found() is None:
            if clock() > deadline:
                print("The Hub didn't start. Run `agent-hub` in a terminal to see why.")
                return 1
            sleep(1.0)
    deadline = clock() + (WINDOW_WAIT_S if started else 0.0)
    while True:
        try:
            answer = ask("/hub/show", "POST", {})
            if answer and answer.get("shown"):
                return 0
        except (OSError, ValueError):
            pass  # not listening yet
        if clock() >= deadline:
            break
        sleep(1.0)
    running = found()
    if running is None:
        print("The Hub stopped.")
        return 1
    open_page(page_link(running["url"]))
    return 0


def open_hub_command() -> None:
    """``agent-hub-open``: the "Agent Hub" desktop shortcut."""
    sys.exit(open_hub())


def hub_shortcut() -> int:
    """The "Agent Hub" desktop shortcut, running ``agent-hub-open``."""
    try:
        path = create_desktop_shortcut(overwrite=True, app=HUB)
    except (FileNotFoundError, OSError, subprocess.CalledProcessError) as error:
        print(f"The shortcut wasn't made: {error}")
        return 1
    print(f"Shortcut made: {path}")
    return 0


def page_link(url: str) -> str:
    """The hub's page at *url*, signed in as this install's operator: the
    token rides in the fragment, which a browser never sends to a server."""
    return f"{url}/ui/hub#token={read_operator_token() or ''}"


def _open() -> int:
    found = read_running()
    if found is None:
        print("No hub runs here. Start it with: agent-hub")
        return 1
    webbrowser.open(page_link(found["url"]))
    print(f"Opened {found['url']}/ui/hub")
    return 0


def _status() -> int:
    state = _ask("/hub")
    if state is None:
        print("No hub runs here. Start it with: agent-hub")
        return 1
    if not state["instruments"]:
        print("No instruments yet.")
    for row in state["instruments"]:
        if not row["paired"]:
            what = "not paired"
        elif not row["reachable"]:
            what = f"not reachable: {row['why']}" if row["why"] else "not reachable"
        else:
            gateway = row["gateway"] or {}
            what = gateway.get("app") or gateway.get("mode") or "reachable"
        print(f"{row['name']}: {what}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    try:
        if args.command in (None, "run"):
            return run(
                getattr(args, "port", HUB_PORT),
                not getattr(args, "no_window", False),
                getattr(args, "minimised", False),
            )
        if args.command == "shortcut":
            return hub_shortcut()
        if args.command == "open":
            return _open()
        if args.command == "status":
            return _status()
        if args.command == "pair":
            admin = getattr(args, "admin", False)
            answer = _ask(
                "/pairing",
                "POST",
                {"role": "operator", "grants": [ADMIN] if admin else []},
            )
            if answer is None:
                print("No hub runs here. Start it with: agent-hub")
                return 1
            what = " for an admin browser" if admin else ""
            print(f"Pairing code{what}: {answer['code']} (5 minutes).")
            return 0
        if args.command == "stop":
            if _ask("/hub/quit", "POST", {}) is None:
                print("No hub runs here.")
                return 1
            print("The hub is stopping.")
            return 0
    except urllib.error.URLError as error:
        print(f"The hub didn't answer: {error}")
        return 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
