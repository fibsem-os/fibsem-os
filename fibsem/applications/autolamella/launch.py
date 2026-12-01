"""``fibsem-autolamella-server``: the AutoLamella host. It starts the session,
connects the microscope and serves it over the App Server with an experiment
open or none (the agent can create or open one), with no window.
``fibsem-autolamella-ui`` is the same host with the window (it hands in
*window*). The agent level starts at Watch; the operator raises it from the
web app."""

import argparse
import threading
from pathlib import Path
from typing import Callable, List, Optional

import fibsem.config as fibsem_cfg
from fibsem import diagnostics
from fibsem.applications import headless
from fibsem.applications.autolamella import experiment_setup
from fibsem.applications.autolamella.server.context import AutoLamellaAppContext
from fibsem.applications.autolamella.structures import AutoLamellaTaskProtocol
from fibsem.applications.session import AppSession
from fibsem.workflows import protocol_files
from fibsem.workflows.experiment import EXPERIMENT_FILENAME

__all__ = ["main", "serve"]


def serve(session) -> bool:
    """Host the App Server over an AutoLamella *session* with no window.
    Whether it is serving (see ``AppSession.start_app_server``)."""
    return session.start_app_server(lambda: AutoLamellaAppContext(session))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fibsem-autolamella-server",
        description="Serve an AutoLamella experiment over the App Server, "
        "with no window.",
        parents=[headless.connection_parser()],
    )
    parser.add_argument(
        "experiment",
        type=Path,
        nargs="?",
        help="The experiment's folder; none open when left out.",
    )
    parser.add_argument(
        "--last",
        action="store_true",
        help="Open the most recent experiment.",
    )
    parser.add_argument(
        "--create",
        action="store_true",
        help="Make a new experiment at that folder.",
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        help="The new experiment's protocol file; the default protocol when left out.",
    )
    parser.add_argument(
        "--experiments",
        type=Path,
        help="Where the agent creates and finds experiments (default: the "
        "default experiments folder).",
    )
    parser.add_argument(
        "--serve-microscope",
        action="store_true",
        default=None,
        help="Also serve the /microscope routes to the agent (default: the "
        "App Server preference).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="The App Server's port (default 8001): for a second host on this "
        "PC, as an eval run starts.",
    )
    parser.add_argument(
        "--discovery",
        type=Path,
        default=None,
        help="Where the App Server writes its discovery file (default "
        "~/.fibsem/app-server.json): with --port, for a second host.",
    )
    parser.add_argument(
        "--host",
        action="store_true",
        help="With the window: host the App Server whatever the preference "
        "(the gateway's window starts).",
    )
    return parser


def _experiment(args: argparse.Namespace):
    """The experiment to serve (None for none) and why not, when not."""
    folder = args.experiment
    if args.last and (folder is not None or args.create):
        return None, "--last opens the most recent experiment; leave out the folder."
    if args.create:
        if folder is None:
            return None, "--create needs the new experiment's folder."
        if folder.exists():
            return None, f"{folder} exists; leave out --create to open it."
        protocol = args.protocol or experiment_setup.default_protocol_path()
        try:
            task_protocol = AutoLamellaTaskProtocol.load(str(protocol))
        except Exception as exc:  # noqa: BLE001 - a broken file is a data fact
            return None, f"could not load the protocol {protocol}: {exc}"
        return experiment_setup.create_experiment(
            str(folder.parent), folder.name, task_protocol
        ), None
    if args.protocol is not None:
        return None, "--protocol is for --create; an experiment keeps its own."
    if folder is None and not args.last:
        return None, None
    if folder is None:
        last = fibsem_cfg.get_last_experiment_file()
        if last is None:
            return None, "no recent experiment; name one, or leave out --last."
        path = Path(last)
    else:
        path = folder / EXPERIMENT_FILENAME
        if not path.is_file():
            return None, f"no experiment at {folder}; add --create to make one."
    experiment, why = experiment_setup.load_for_adoption(path)
    if experiment is not None:
        protocol_files.record_recent(experiment)
    return experiment, why


def main(
    argv: Optional[List[str]] = None,
    stop: Optional[threading.Event] = None,
    window: Optional[Callable[[AppSession, List[str]], int]] = None,
) -> int:
    """Serve until Ctrl-C (or *stop* is set), then stop the run and the
    server; with *window*, ``window(session, window_args)`` until it closes,
    the flags this parser does not know (``--quickstart``) passed on."""
    diagnostics.install("fibsem-autolamella-server")
    args, window_args = _parser().parse_known_args(argv)
    if window_args and window is None:
        _parser().parse_args(argv)  # says what is unknown, and exits
    if args.experiments is not None and not args.experiments.is_dir():
        print(f"error: {args.experiments} is not a folder.")
        return 1
    experiment, why = _experiment(args)
    if why is not None:
        print(f"error: {why}")
        return 1
    session = headless.open_session(args, experiment, windowed=window is not None)
    if args.experiments is not None:
        session.experiments_folder = str(args.experiments.resolve())
    session.serve_microscope = (
        args.serve_microscope
        if args.serve_microscope is not None
        else fibsem_cfg.load_user_preferences().install.app_server.microscope
    )
    session.app_server_port = args.port
    session.app_server_discovery = (
        str(args.discovery) if args.discovery is not None else None
    )
    if window is not None:
        session.host_app_server = args.host
        return window(session, window_args)
    return headless.serve_until_stopped(
        session, serve, "fibsem-autolamella-server", stop
    )


if __name__ == "__main__":
    raise SystemExit(main())
