"""``fibsem-gateway``: run the gateway (in a small window, unless ``--no-window``),
install it to start at logon, stop or restart it, open pairing, show whether the app runs, open
its page (`fibsem.gateway.launch`), and put a desktop shortcut for that on the
Desktop.

Microscope connection flags (``--manufacturer``, ``--ip-address``,
``--config``) after ``run`` are passed to the app as it starts, which then
connects at once; without them the operator connects in the window or on the
gateway's page.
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
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from fibsem import diagnostics
from fibsem.api.discovery import (
    gateway_port,
    read_discovery_file,
)
from fibsem.api.operator_token import read_operator_token
from fibsem.gateway import roles
from fibsem.gateway.agent import GatewayAgent
from fibsem.gateway.agent_link import AgentLink
from fibsem.gateway.agent_process import AgentHostProcess
from fibsem.gateway.defaults import read_defaults
from fibsem.gateway.device_server import DeviceServerProcess
from fibsem.gateway.device_servers import DeviceServers, configuration_file
from fibsem.gateway.gateway import (
    GATEWAY_FILE,
    GATEWAY_PORT,
    Gateway,
    GatewayRefused,
    _python,
    read_gateway_file,
    saved_configurations,
    write_gateway_file,
)
from fibsem.gateway.host import HostMicroscope
from fibsem.gateway.hub_remote import HubRemote
from fibsem.gateway.mcp import GatewayMcp
from fibsem.gateway.peers import PeerAsks
from fibsem.server.device_auth import DEVICE_PAIRED_FILE
from fibsem.server.pairing import PairedTokens
from fibsem.unreleased import refuse

logger = logging.getLogger(__name__)

__all__ = ["call", "main", "shortcut_command", "start_gateway", "stop"]

SHORTCUT_NAME = "fibsemOS Gateway"
# Its names before: install and uninstall remove these logon shortcuts too.
FORMER_SHORTCUT_NAMES = ("Agent Gateway",)


def call(method: str, route: str, body: Optional[dict] = None, timeout: float = 3.0):
    """Call the gateway on this computer as the operator: its answer, or None when no
    gateway runs. Raises `urllib.error.HTTPError` for a refusal. Standard
    library only, so a desktop launch stays cheap to import."""
    found = read_gateway_file()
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
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fibsem-gateway",
        description="Start and stop the app on this microscope computer, here or for a hub.",
    )
    commands = parser.add_subparsers(dest="command")
    run = commands.add_parser("run", help="Run the gateway (the default).")
    run.add_argument(
        "--port",
        type=int,
        default=None,
        help="the port to listen on (default: install.gateway.port in the "
        f"preferences, else {GATEWAY_PORT})",
    )
    run.add_argument(
        "--no-window", action="store_true", help="Run without the gateway's window."
    )
    run.add_argument(
        "--minimised", action="store_true", help="Start with the window minimised."
    )
    # the tray is gone: its flags are accepted and ignored
    run.add_argument("--tray", action="store_true", help=argparse.SUPPRESS)
    run.add_argument("--no-tray", action="store_true", help=argparse.SUPPRESS)
    install = commands.add_parser(
        "install", help="Start the gateway at logon (Windows: a Startup shortcut)."
    )
    install.add_argument("connection", nargs=argparse.REMAINDER)
    commands.add_parser("uninstall", help="Stop starting it at logon.")
    pair = commands.add_parser("pair", help="Open pairing and show the code.")
    role = pair.add_mutually_exclusive_group()
    role.add_argument("--hub", action="store_true", help="Pair a hub.")
    role.add_argument(
        "--agent",
        action="store_true",
        help="Pair an agent (fibsem-mcp pair <code> on its computer).",
    )
    pair.add_argument(
        "--may-switch",
        action="store_true",
        help="The hub may start and stop apps.",
    )
    commands.add_parser("stop", help="Stop the gateway, as closing its window does.")
    commands.add_parser("restart", help="Stop the gateway and start it again.")
    commands.add_parser("status", help="Show whether the app runs.")
    commands.add_parser(
        "open",
        help="Open the gateway's page, starting the gateway if it isn't running.",
    )
    commands.add_parser(
        "shortcut",
        help='Put a "fibsemOS Gateway" shortcut on the Desktop that opens it.',
    )
    return parser


def _connection(extra: List[str]) -> List[str]:
    """*extra* checked as connection flags, passed on as given."""
    from fibsem.drivers.connection_flags import connection_parser

    argparse.ArgumentParser(parents=[connection_parser()]).parse_args(extra)
    return extra


def _agent_host(link: AgentLink, busy: Callable[[], bool], gateway: Gateway):
    """The Agent Server the gateway runs. It serves the agent's routes while
    no app runs, so the agent works with no app, and keeps the record of an
    agent the gateway starts, following the app through the gateway, paired as
    a Hub is (*link*). One an earlier gateway left running is replaced while
    no agent is in use (*busy*)."""
    return AgentHostProcess(
        _python(),
        busy=busy,
        said=lambda what: gateway.record_event(what),
        args=tuple(link.args()),
        environment=link.environment,
    )


def _app_url() -> Optional[str]:
    """The App Server running on this computer, whoever started it: the gateway
    passes calls to it, else to the Agent Server (`AgentHostProcess`)."""
    found = read_discovery_file()
    return found.get("url") if found else None


# How long the gateway waits for its port before giving up.
LISTEN_WAIT_S = 15.0


def _listening(server, thread: threading.Thread, wait_s: float = LISTEN_WAIT_S) -> bool:
    """Whether *server* is listening: False when its thread ended first (its
    port is taken) or it didn't start within *wait_s*."""
    deadline = time.monotonic() + wait_s
    while not server.started:
        if not thread.is_alive() or time.monotonic() > deadline:
            return False
        time.sleep(0.02)
    return True


def _gateway_mcp(auth, port: int) -> GatewayMcp:
    """The fibsem MCP at /mcp/fibsem, started on its first call by a caller
    with a token the gateway takes: its own, or any paired computer's."""
    return GatewayMcp(
        _python(),
        f"http://127.0.0.1:{port}",
        is_connect=auth.is_connect,
        knows=lambda token: (
            auth.is_operator(token) or auth.pairing.tokens.match(token) is not None
        ),
    )


def run(port: int, window: bool, connection: List[str], minimised: bool = False) -> int:
    import uvicorn

    from fibsem.gateway.passthrough import PassThrough
    from fibsem.gateway.server import GatewayAuth, build_gateway_app
    from fibsem.server.uvicorn_server import Server

    running = read_gateway_file()
    if running is not None:
        print(f"A gateway already runs here (pid {running['pid']}, {running['url']}).")
        return 1
    gateway = Gateway(connection)
    auth = GatewayAuth.from_disk()
    link = AgentLink(auth.pairing.tokens, f"http://127.0.0.1:{port}")
    agent_host = _agent_host(link, lambda: agent.in_use() is not None, gateway)
    # This computer's devices, when it has a device-server.yaml (a device computer).
    device_server = DeviceServerProcess(_python())
    # The Device Servers the microscope reaches, from the remote entries of
    # the configuration the running app connects with, else of the one the
    # page's Overview shows, else of the Defaults' one; this computer's own first.
    remote_servers = DeviceServers(
        lambda: configuration_file(
            gateway.connection_flags(),
            remote_servers.shown or read_defaults().configuration,
            saved_configurations(),
        ),
        said=lambda what: gateway.record_event(what),
    )
    # A microscope computer's gateway asking to pair with this computer's Device Server.
    peer_asks = PeerAsks(auth.pairing.tokens, lambda: PairedTokens(DEVICE_PAIRED_FILE))
    gateway.device_servers_file = remote_servers.file
    gateway.device_servers = lambda: _device_servers(device_server, remote_servers)
    gateway.role = lambda: roles.state(saved_configurations)
    agent = GatewayAgent(
        gateway,
        auth.pairing.tokens,
        own_url=f"http://127.0.0.1:{port}",
        host=agent_host.found,
        host_leftover=agent_host.leftover,
        replace_host=agent_host.replace,
    )
    microscope = HostMicroscope(agent_host=agent_host.found)
    mcp = _gateway_mcp(auth, port)
    # Set by the quit route; *again* starts a new one.
    stopping = threading.Event()
    again = threading.Event()

    # The window sets *has_window* once up; the shortcut sets *bring_forward*.
    has_window = threading.Event()
    bring_forward = threading.Event()

    def on_show() -> bool:
        if has_window.is_set():
            bring_forward.set()
        return has_window.is_set()

    def on_quit(restart: bool) -> None:
        if restart:
            again.set()
        stopping.set()

    _stop_on_console_close(lambda: on_quit(False))

    server = Server(
        uvicorn.Config(
            build_gateway_app(
                gateway,
                auth,
                agent,
                microscope,
                on_quit,
                on_show,
                passthrough=PassThrough(
                    _app_url,
                    is_connect=auth.is_connect,
                    host=agent_host.url,
                    hub_remote=HubRemote(auth.hub, lambda: auth.token),
                    app_only=link.is_link,
                ),
                device_server=device_server,
                remote_servers=remote_servers,
                peers=peer_asks,
                mcp=mcp,
            ),
            host="127.0.0.1",
            port=port,
            log_level="warning",
        )
    )
    # uvicorn declares it a method; replaced so a thread can run the server.
    server.install_signal_handlers = lambda: None  # pyright: ignore[reportAttributeAccessIssue]

    def serve() -> None:
        try:
            server.run()
        except SystemExit:
            # uvicorn exits when it can't bind; _listening tells the operator.
            logger.debug("the gateway's server ended", exc_info=True)

    thread = threading.Thread(target=serve, name="gateway-http", daemon=True)
    thread.start()
    if not _listening(server, thread):
        # Never a gateway.json for an address another program answers on.
        print(
            f"The gateway could not listen on port {port}: another program uses "
            "it. Stop that program, or start the gateway with --port <another>."
        )
        gateway.close()
        return 1
    write_gateway_file(f"http://127.0.0.1:{port}", auth.connect_token)
    # Started once the gateway listens: it passes the host's calls on.
    gateway.watchers.append(
        lambda: _run_parts(agent_host, device_server, remote_servers)
    )
    gateway.watchers.append(mcp.ensure)
    # Unpairing a microscope computer's gateway in Pairing ends its Device Server pairing.
    gateway.watchers.append(peer_asks.forget_orphans)
    gateway.start()
    print(f"Gateway at http://127.0.0.1:{port}/ui/gateway")
    try:
        if not (
            window
            and _run_window(
                gateway,
                auth,
                port,
                agent,
                stopping,
                minimised,
                microscope,
                (has_window, bring_forward),
                lambda: on_quit(True),
                lambda: _waiting(peer_asks, auth),
            )
        ):
            if window:
                print("No window here (the log says why): use the gateway's page.")
            # in short waits: Ctrl-C does not break a bare wait on Windows
            while not stopping.wait(0.5):
                pass
    except KeyboardInterrupt:
        pass
    finally:
        _close_all(
            again.is_set(),
            agent,
            gateway,
            [agent_host, mcp, device_server, remote_servers],
        )
        server.should_exit = True
        GATEWAY_FILE.unlink(missing_ok=True)
        # the port is free for the next gateway once the server has stopped
        thread.join(10)
    if again.is_set():
        flags = [] if window else ["--no-window"]
        if port != gateway_port():
            flags += ["--port", str(port)]
        start_gateway([*flags, *connection])
    return 0


def _close_all(restarting: bool, agent, gateway: Gateway, parts) -> None:
    """Close what the gateway runs, the tunnels last (*parts*: the agent host,
    MCP, this computer's Device Server, the remote Device Servers' tunnels)."""
    agent_host, mcp, device_server, remote_servers = parts
    # A restart leaves the app running for the next gateway to take back;
    # closed on purpose, an agent left unfinished waits for Resume.
    steps = (
        []
        if restarting
        else [("the agent", agent.left), ("the app", lambda: quit_gateway(gateway))]
    )
    _shut_down(
        [
            *steps,
            ("the gateway", gateway.close),
            ("the agent host", agent_host.close),
            ("MCP", mcp.close),
            ("this computer's Device Server", device_server.close),
            ("the tunnels", remote_servers.close),
        ]
    )


def _shut_down(steps) -> None:
    """Run each (name, step) in turn; one that fails is logged and the rest
    still run, so a failure early on never leaves the tunnels open."""
    for name, step in steps:
        try:
            step()
        except Exception:  # noqa: BLE001 - every later step must still run
            logger.exception(f"Stopping the gateway: closing {name} failed")
        else:
            logger.info(f"Stopping the gateway: closed {name}")


def _stop_on_console_close(stop) -> None:
    """On Windows, run *stop* on Ctrl-Break or the console window's close.

    Both reach Python as SIGBREAK, not KeyboardInterrupt, so the shutdown
    never ran. Windows may end the process before it finishes after a close;
    the ssh tunnels end with it anyway (`ends_with_this_process`)."""
    sigbreak = getattr(signal, "SIGBREAK", None)
    if sigbreak is None:
        return
    try:
        signal.signal(sigbreak, lambda *_: stop())
    except ValueError:  # not the main thread
        logger.debug("The console's close can't be caught here")


def _device_servers(device_server, remote_servers) -> List[Dict[str, Any]]:
    """The Device Servers the page lists: this computer's own, then the ones
    on other computers, each while its part is on."""
    on = roles.parts()
    return [
        *(device_server.listed() if on["devices"] else []),
        *(remote_servers.state() if on["device_computers"] else []),
    ]


def _run_parts(agent_host, device_server, remote_servers) -> None:
    """Start the parts that are on (`fibsem.gateway.roles`), and stop the
    Device Server and the watching of other computers once theirs is off.
    An Agent Server already running is left to end with the gateway."""
    on = roles.parts()
    if on["agent"]:
        agent_host.ensure()
    if on["devices"]:
        device_server.ensure()
    else:
        device_server.turn_off()
    if on["device_computers"]:
        remote_servers.ensure()
    else:
        remote_servers.pause()


def quit_gateway(gateway: Gateway) -> None:
    """Stop an app without its window that isn't running a workflow, so
    nothing is left holding the microscope without a gateway; a window, or
    a running workflow, is left alone."""
    try:
        gateway.stop("operator", "quit")
    except GatewayRefused as refusal:
        logger.warning("Gateway quit: %s", refusal)


def _run_window(
    gateway: Gateway,
    auth,
    port: int,
    agent,
    stopping,
    minimised,
    microscope,
    shown,
    restart,
    waiting,
) -> bool:
    """The window until it closes (or *stopping*); False when Qt or a display
    isn't there."""
    try:
        from fibsem.gateway.ui.window import run_window
    except ImportError:
        return False
    return run_window(
        gateway,
        auth,
        port,
        agent,
        stopping,
        minimised,
        microscope,
        shown,
        restart,
        waiting,
    )


def _waiting(peer_asks: PeerAsks, auth) -> int:
    """How many asks wait for the operator: computers asking to pair, agents
    on this computer asking to connect, and the role question."""
    connections = auth.connections
    return (
        len(peer_asks.asking())
        + (len(connections.asking()) if connections is not None else 0)
        + (0 if roles.state(saved_configurations)["role"] else 1)
    )


def _startup_folder() -> Path:
    return (
        Path(os.environ.get("APPDATA", Path.home()))
        / "Microsoft"
        / "Windows"
        / "Start Menu"
        / "Programs"
        / "Startup"
    )


def pythonw() -> Path:
    """This environment's console-less Python (Windows)."""
    exe = Path(sys.executable)
    return exe.with_name("pythonw" + exe.suffix)


def start_gateway(args: Sequence[str] = ()) -> None:
    """Run the gateway apart from this process, with its window and no
    connection flags unless *args* say."""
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
        [str(python), "-m", "fibsem.gateway", "run", *args],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        cwd=str(Path.home()),
        **flags,
    )


def shortcut_command(path: Path, connection: List[str]) -> List[str]:
    """PowerShell that writes a shortcut at *path* running the gateway with no
    console (``pythonw``) and its window minimised."""
    arguments = subprocess.list2cmdline(
        ["-m", "fibsem.gateway", "run", "--minimised", *connection]
    )

    def quoted(text: str) -> str:
        return "'" + text.replace("'", "''") + "'"

    script = (
        f"$s = (New-Object -ComObject WScript.Shell).CreateShortcut({quoted(str(path))}); "
        f"$s.TargetPath = {quoted(str(pythonw()))}; "
        f"$s.Arguments = {quoted(arguments)}; "
        f"$s.WorkingDirectory = {quoted(str(Path.home()))}; "
        f"$s.Description = {quoted('Runs apps on this microscope computer for a hub')}; "
        "$s.Save()"
    )
    return ["powershell", "-NoProfile", "-NonInteractive", "-Command", script]


def install(connection: List[str]) -> int:
    if sys.platform != "win32":
        command = " ".join(["fibsem-gateway", "run", *connection])
        print(f"Starting at logon is set up on Windows only. Run: {command}")
        return 0
    path = _startup_folder() / f"{SHORTCUT_NAME}.lnk"
    subprocess.run(shortcut_command(path, connection), check=True)
    for name in FORMER_SHORTCUT_NAMES:
        (_startup_folder() / f"{name}.lnk").unlink(missing_ok=True)
    print(f"The gateway starts at logon: {path}")
    return 0


def uninstall() -> int:
    removed = False
    for name in (SHORTCUT_NAME, *FORMER_SHORTCUT_NAMES):
        path = _startup_folder() / f"{name}.lnk"
        if path.exists():
            path.unlink()
            print(f"Removed {path}")
            removed = True
    if not removed:
        print("The gateway isn't set to start at logon.")
    return 0


def gateway_shortcut() -> int:
    """The "fibsemOS Gateway" desktop shortcut, running ``fibsem-gateway-open``."""
    from fibsem.tools.apps import GATEWAY
    from fibsem.tools.desktop_shortcut import create_desktop_shortcut

    try:
        path = create_desktop_shortcut(overwrite=True, app=GATEWAY)
    except (FileNotFoundError, OSError, subprocess.CalledProcessError) as error:
        print(f"The shortcut wasn't made: {error}")
        return 1
    print(f"Shortcut made: {path}")
    return 0


STOP_WAIT_S = 30.0


def stop(
    restart: bool = False,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """``fibsem-gateway stop`` / ``restart``: ask the running gateway to quit
    (and start again), as closing its window does. One that doesn't answer is
    ended by its pid."""
    found = read_gateway_file()
    if found is None:
        if not restart:
            print("No gateway runs here.")
            return 0
        start_gateway()
    else:
        try:
            call("POST", "/gateway/quit", {"restart": restart}, timeout=10.0)
        except (OSError, ValueError) as error:
            print(f"The gateway didn't answer ({error}); ending pid {found['pid']}.")
            _end(found["pid"])
            if restart:
                start_gateway()
    deadline = clock() + STOP_WAIT_S
    while clock() < deadline:
        now = read_gateway_file()
        if now is None and not restart:
            print("The gateway has stopped.")
            return 0
        if restart and now is not None and now["pid"] != (found or {}).get("pid"):
            print(f"The gateway runs again (pid {now['pid']}, {now['url']}).")
            return 0
        sleep(0.5)
    if restart:
        print("The gateway didn't come back: run `fibsem-gateway run` to see why.")
    else:
        print(f"The gateway is still running (pid {(found or {}).get('pid')}).")
    return 1


def _end(pid: int) -> None:
    """End a gateway that didn't answer, and forget it."""
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        pass
    GATEWAY_FILE.unlink(missing_ok=True)


def main(argv: Optional[List[str]] = None) -> int:
    refuse("fibsem-gateway")
    diagnostics.install("fibsem-gateway")
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0].startswith("-") and argv[0] not in ("-h", "--help"):
        argv = ["run", *argv]
    args, extra = _parser().parse_known_args(argv)
    if args.command == "run":
        port = args.port if args.port is not None else gateway_port()
        return run(port, not args.no_window, _connection(extra), args.minimised)
    if extra:
        _parser().error(f"unrecognized arguments: {' '.join(extra)}")
    if args.command == "install":
        return install(_connection(args.connection))
    if args.command == "uninstall":
        return uninstall()
    if args.command == "open":
        from fibsem.gateway.launch import open_gateway

        return open_gateway()
    if args.command == "shortcut":
        return gateway_shortcut()
    if args.command in ("stop", "restart"):
        return stop(restart=args.command == "restart")
    if args.command == "pair":
        body: Dict[str, Any] = {
            "role": "hub" if args.hub else "agent" if args.agent else "operator"
        }
        if args.hub and args.may_switch:
            body["grants"] = ["switch_modes"]
        listing = call("POST", "/pairing", body)
        if listing is None:
            print("No gateway runs here.")
            return 1
        print(f"Pairing code: {listing['code']} (5 minutes, {listing['role']}).")
        return 0
    state = call("GET", "/gateway")
    if state is None:
        print("No gateway runs here.")
        return 1
    print(json.dumps(state, indent=2))
    return 0
