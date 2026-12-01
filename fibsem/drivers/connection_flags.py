"""The command-line flags that name the microscope to connect to, shared by
every command that starts an App Server and by the gateway, which checks
them before it passes them on."""

import argparse
from pathlib import Path

__all__ = ["connection_parser", "names_a_microscope"]


def connection_parser() -> argparse.ArgumentParser:
    """The flags that name the microscope a headless command connects to, as a
    parent parser: ``--manufacturer``, ``--ip-address``, ``--config``,
    ``--no-connect``, ``--debug``. A configuration file's manufacturer and
    address stand unless a flag names another; with no file, the default
    configuration's, as the app's own Connect uses (``--manufacturer Demo``
    for the Demo microscope)."""
    from fibsem.drivers import registry

    p = argparse.ArgumentParser(add_help=False)
    p.add_argument(
        "--manufacturer",
        default=None,
        # normalise BEFORE the choices check, so historical spellings
        # (--manufacturer Thermo) keep working while --help shows canonical
        type=registry.normalize_name,
        choices=registry.registered_manufacturers(),
        help="Microscope manufacturer (default: the configuration's)",
    )
    p.add_argument(
        "--ip-address",
        default=None,
        dest="ip_address",
        help="Microscope IP address (default: the configuration's)",
    )
    p.add_argument(
        "--config",
        default=None,
        dest="config_path",
        type=Path,
        metavar="PATH",
        help="Path to microscope config YAML (default: the default configuration)",
    )
    p.add_argument(
        "--no-connect",
        action="store_true",
        dest="no_connect",
        help="Start with no microscope; the operator connects one from the "
        "web app's Microscope page (a flag naming a microscope still connects)",
    )
    p.add_argument("--debug", action="store_true", help="Enable debug logging")
    return p


def names_a_microscope(args: argparse.Namespace) -> bool:
    """Whether a connection flag names the microscope (not only --debug)."""
    return any(
        value is not None
        for value in (args.manufacturer, args.ip_address, args.config_path)
    )
