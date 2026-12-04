"""What an agent started on this hub computer may be given beyond its own folder.

Three things, picked in the start form for an agent with an instrument or
without one:

- **Folder**: one data folder the agent may read, from the folders listed in
  the Hub's settings. It never writes there (what it makes stays in its own
  work folder, in its session) unless the Hub's settings say that folder may
  be written: a choice made per folder at the hub computer, never at a start.
- **Connectors**: which of this hub computer's connectors it may use. Their tokens
  stay in the hub computer's key store and are never shown.
- **Allow Code Execution** (code mode): the agent writes and runs its own code, always in the
  sandbox (`fibsem.ai.agent.code_mode`); there is no unsandboxed choice. Its
  network is off unless **Allow Network Access** is ticked, which gives the sandbox the
  allowed sites and nothing else. The allowed sites are one list in the Hub's
  settings, never a local address.

The two lists, and whether any of this is offered at all
(``offer_agent_settings``, off until the sandbox has been tried on this computer),
are kept with the Hub's other settings in its file (``~/.fibsem/hub.yaml``)
and changed only at the hub computer. Every start is checked against
them here, whatever page asked: a folder outside the list, a site not on it
and a local address are each refused by name.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fibsem import paths
from fibsem.ai.agent import code_mode, extra_mcp
from fibsem.gateway.gateway import GatewayRefused
from fibsem.hub.hub import Hub

__all__ = ["launch", "read", "save"]

LIST_MAX = 50


# What the Hub's file calls each.
FOLDERS = "data_folders"
SITES = "allowed_sites"
# The data folders an agent may also write, each one of FOLDERS.
WRITABLE = "writable_folders"
OFFERED = "offer_agent_settings"


def _list(found: Any) -> List[str]:
    return [str(one) for one in found] if isinstance(found, list) else []


def _same(a: str, b: str) -> bool:
    return code_mode.workdir(a) == code_mode.workdir(b)


def read(hub: Hub) -> Dict[str, Any]:
    """``{offered, data_folders, writable_folders, allowed_sites, connectors,
    code_mode}``: *hub*'s settings, the usable connectors by name, and
    whether this computer has a sandbox for code mode (macOS and Linux)."""
    saved = hub.settings()
    # One listed before it was refused is no longer given.
    folders = [
        folder
        for folder in _list(saved.get(FOLDERS))
        if not _refusal(code_mode.workdir(folder))
    ]
    return {
        "offered": saved.get(OFFERED) is True,
        "data_folders": folders,
        # Only ever a listed folder.
        "writable_folders": [
            folder
            for folder in _list(saved.get(WRITABLE))
            if folder in folders and _own(code_mode.workdir(folder)) is None
        ],
        "allowed_sites": _list(saved.get(SITES)),
        "connectors": sorted(extra_mcp.usable()[0]),
        "code_mode": sys.platform != "win32",
    }


# Never a data folder, nor anything in them: this account's keys, and the
# settings an agent's own permissions are read from.
_NEVER = (".ssh", ".claude")
# The folders of fibsemOS's own that hold data and no token: the only ones in
# it that may be listed, and never written.
_OWN_DATA = (
    "experiments",
    "log",
    "logs",
    "knowledge",
    "agent/sessions",
    "hub/sessions",
)


def _within(folder: Path, top: Path) -> bool:
    return folder == top or folder.is_relative_to(top)


def _own(folder: Path) -> Optional[Path]:
    """fibsemOS's own folder that *folder* is, is in, or holds: its tokens,
    pairings and settings are kept there beside its data."""
    # ~/.fibsem too when FIBSEM_HOME moves the root: it can still hold tokens.
    for top in {(Path.home() / ".fibsem").resolve(), paths.state_root().resolve()}:
        if _within(folder, top) or top.is_relative_to(folder):
            return top
    return None


def _refusal(folder: Path) -> Optional[str]:
    """Why *folder* is never a data folder, or None."""
    home = Path.home().resolve()
    for name in _NEVER:
        if _within(folder, home / name):
            return f"{home / name} holds this account's keys and settings."
    top = _own(folder)
    if top is not None and not any(_within(folder, top / one) for one in _OWN_DATA):
        return (
            f"{top} holds fibsemOS's tokens and settings: list one of its data "
            "folders (experiments, logs, knowledge, agent/sessions, hub/sessions)."
        )
    return None


def _folder(given: Any) -> str:
    """A data folder for the list, as it is kept: its whole path. Raises
    `GatewayRefused`."""
    if not isinstance(given, str) or not given.strip():
        raise GatewayRefused(422, "bad_folder", "A data folder is given by its path.")
    folder = code_mode.workdir(given.strip())
    if not folder.is_dir():
        raise GatewayRefused(
            422, "bad_folder", f"{given} is not a folder on this hub computer."
        )
    home = Path.home().resolve()
    if folder in (home, Path(folder.anchor)) or home.is_relative_to(folder):
        raise GatewayRefused(
            422,
            "bad_folder",
            f"{folder} holds everything of this account: list one data folder.",
        )
    refusal = _refusal(folder)
    if refusal:
        raise GatewayRefused(422, "bad_folder", refusal)
    return str(folder)


def _site(given: Any) -> str:
    """A site for the list, in lower case. Raises `GatewayRefused`: a local
    address by that name."""
    if not isinstance(given, str):
        raise GatewayRefused(422, "bad_site", "A site is a host name.")
    refused = code_mode.site_refusal(given)
    if refused:
        local = "local" in refused or "IP address" in refused or "inside" in refused
        raise GatewayRefused(422, "local_address" if local else "bad_site", refused)
    return given.strip().lower()


def _listed(given: Any, check) -> List[str]:
    if not isinstance(given, list) or len(given) > LIST_MAX:
        raise GatewayRefused(
            422, "bad_value", f"A list of at most {LIST_MAX} is expected."
        )
    found: List[str] = []
    for one in given:
        checked = check(one)
        if checked not in found:
            found.append(checked)
    return found


def save(hub: Hub, body: Any) -> Dict[str, Any]:
    """Change the fields *body* names: ``data_folders``,
    ``writable_folders`` (each one of the data folders), ``allowed_sites``,
    ``offered``. Each list is checked whole. Raises `GatewayRefused`."""
    if not isinstance(body, dict) or not body:
        raise GatewayRefused(422, "no_change", "Nothing to change was given.")
    unknown = sorted(
        set(body) - {"data_folders", "writable_folders", "allowed_sites", "offered"}
    )
    if unknown:
        raise GatewayRefused(422, "unknown_field", f"No such setting: {unknown[0]}.")
    folders = _listed(body["data_folders"], _folder) if "data_folders" in body else None
    sites = _listed(body["allowed_sites"], _site) if "allowed_sites" in body else None
    if "offered" in body and not isinstance(body["offered"], bool):
        raise GatewayRefused(422, "bad_value", "offered is true or false.")

    changed: Dict[str, Any] = {}
    now = read(hub)
    listed = folders if folders is not None else now["data_folders"]
    writable = now["writable_folders"]
    if "writable_folders" in body:
        writable = _listed(body["writable_folders"], _folder)
        for folder in writable:
            if folder not in listed:
                raise GatewayRefused(
                    422,
                    "folder_not_listed",
                    f"{folder} is not one of this Hub's data folders: list it first.",
                )
            if _own(Path(folder)) is not None:
                raise GatewayRefused(
                    422,
                    "read_only_folder",
                    f"{folder} is fibsemOS's own record: an agent reads it and "
                    "never writes there.",
                )
    if folders is not None:
        changed[FOLDERS] = folders
    if folders is not None or "writable_folders" in body:
        # A folder taken off the list is no longer writable either.
        changed[WRITABLE] = [folder for folder in writable if folder in listed]
    if sites is not None:
        changed[SITES] = sites
    if "offered" in body:
        changed[OFFERED] = body["offered"]
    hub.set_settings(**changed)
    return read(hub)


def launch(
    hub: Hub, asked: Optional[Dict[str, Any]]
) -> Tuple[List[str], Dict[str, Any]]:
    """What one start asked for (``{folder, connectors, code, network,
    sites}``), checked against this hub computer's settings as they are now:
    ``fibsem-agent``'s arguments for it, and the same in a few words for the
    session's record (which a resume is checked from again). Raises
    `GatewayRefused`."""
    asked = asked if isinstance(asked, dict) else {}
    folder = str(asked.get("folder") or "").strip()
    connectors = [str(name) for name in asked.get("connectors") or []]
    code = bool(asked.get("code"))
    network = bool(asked.get("network"))
    if not (folder or connectors or code or network):
        return [], {}
    now = read(hub)
    if not now["offered"]:
        raise GatewayRefused(
            403,
            "not_offered",
            "A folder, connectors and code execution are not switched on for agents "
            "on this hub computer. They are switched on in the Hub's Settings, at "
            "the hub computer, once the sandbox has been tried there.",
        )
    args: List[str] = []
    said: Dict[str, Any] = {}
    if code:
        if not now["code_mode"]:
            raise GatewayRefused(
                409,
                "no_sandbox",
                "Code execution needs the sandbox, which Windows doesn't have: the "
                "hub computer must run macOS or Linux.",
            )
        args.append("--code")
        said["code"] = True
    if network:
        if not code:
            raise GatewayRefused(
                422,
                "network_needs_code",
                "Network access is for the code sandbox: tick Allow Code Execution too.",
            )
        allowed = now["allowed_sites"]
        sites = [str(site).strip().lower() for site in asked.get("sites") or allowed]
        for site in sites:
            if site not in allowed:
                raise GatewayRefused(
                    403,
                    "site_not_allowed",
                    f"{site} is not on this Hub's list of allowed sites.",
                )
            refused = code_mode.site_refusal(site)
            if refused:
                raise GatewayRefused(403, "local_address", refused)
        if not sites:
            raise GatewayRefused(
                409,
                "no_sites",
                "No site is allowed yet: list the allowed sites in the Hub's "
                "Settings, at the hub computer.",
            )
        for site in sites:
            args += ["--allow-site", site]
        said["network"], said["sites"] = True, sites
    if folder:
        listed = next((f for f in now["data_folders"] if _same(f, folder)), None)
        if listed is None:
            raise GatewayRefused(
                403,
                "folder_not_listed",
                f"{folder} is not one of this Hub's data folders: an agent "
                "reads only a folder listed in the Hub's Settings.",
            )
        if not Path(listed).is_dir():
            raise GatewayRefused(
                409, "no_folder", f"{listed} is not on this hub computer any more."
            )
        if not code:
            # Its own work folder, which the read folder goes beside.
            args.append("--files")
        if any(_same(listed, one) for one in now["writable_folders"]):
            args += ["--write", listed]
            said["write"] = True
        else:
            args += ["--read", listed]
        said["folder"] = listed
    if connectors:
        for name in connectors:
            if name not in now["connectors"]:
                raise GatewayRefused(
                    409,
                    "no_connector",
                    f"{name} is not a usable connector on this hub computer.",
                )
            args += ["--connector", name]
        said["connectors"] = connectors
    return args, said
