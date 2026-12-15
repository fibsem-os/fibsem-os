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

The two lists, whether a folder and connectors are offered at all
(``offer_agent_settings``) and whether code execution is (``offer_code_execution``,
off until the sandbox has been tried on this computer), are kept with the Hub's other settings in its file (``~/.fibsem/hub.yaml``)
and changed only at the hub computer. Every start is checked against
them here, whatever page asked: a folder outside the list, a site not on it
and a local address are each refused by name.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fibsem.ai.agent import code_mode, extra_mcp
from fibsem.gateway.gateway import GatewayRefused
from fibsem.hub.hub import Hub

__all__ = ["asked_folders", "browse", "launch", "read", "same_folder", "save"]

LIST_MAX = 50


# What the Hub's file calls each.
FOLDERS = "data_folders"
SITES = "allowed_sites"
# The data folders an agent may also write, each one of FOLDERS.
WRITABLE = "writable_folders"
OFFERED = "offer_agent_settings"
OFFERED_CODE = "offer_code_execution"


def _list(found: Any) -> List[str]:
    return [str(one) for one in found] if isinstance(found, list) else []


def same_folder(a: str, b: str) -> bool:
    """Whether paths *a* and *b* name one folder."""
    return code_mode.workdir(a) == code_mode.workdir(b)


_same = same_folder


def read(hub: Hub) -> Dict[str, Any]:
    """``{offered, code_offered, data_folders, writable_folders, allowed_sites,
    connectors, code_mode}``: *hub*'s settings, the usable connectors by name, and
    whether this computer has a sandbox for code mode (macOS and Linux)."""
    saved = hub.settings()
    # One listed before it was refused is no longer given.
    folders = [
        folder
        for folder in _list(saved.get(FOLDERS))
        if not code_mode.folder_refusal(code_mode.workdir(folder))
    ]
    offered = saved.get(OFFERED) is True
    return {
        "offered": offered,
        # A Hub from before the two were apart offered code with the rest.
        "code_offered": saved.get(OFFERED_CODE, offered) is True,
        "data_folders": folders,
        # Only ever a listed folder.
        "writable_folders": [
            folder
            for folder in _list(saved.get(WRITABLE))
            if folder in folders
            and code_mode.own_folder(code_mode.workdir(folder)) is None
        ],
        "allowed_sites": _list(saved.get(SITES)),
        "connectors": sorted(extra_mcp.usable()[0]),
        "code_mode": sys.platform != "win32",
    }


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
    refusal = code_mode.folder_refusal(folder)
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
    ``offered``, ``code_offered``. Each list is checked whole. Raises `GatewayRefused`."""
    if not isinstance(body, dict) or not body:
        raise GatewayRefused(422, "no_change", "Nothing to change was given.")
    unknown = sorted(
        set(body)
        - {
            "data_folders",
            "writable_folders",
            "allowed_sites",
            "offered",
            "code_offered",
        }
    )
    if unknown:
        raise GatewayRefused(422, "unknown_field", f"No such setting: {unknown[0]}.")
    folders = _listed(body["data_folders"], _folder) if "data_folders" in body else None
    sites = _listed(body["allowed_sites"], _site) if "allowed_sites" in body else None
    for name in ("offered", "code_offered"):
        if name in body and not isinstance(body[name], bool):
            raise GatewayRefused(422, "bad_value", f"{name} is true or false.")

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
            if code_mode.own_folder(Path(folder)) is not None:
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
    if "code_offered" in body:
        changed[OFFERED_CODE] = body["code_offered"]
    hub.set_settings(**changed)
    return read(hub)


def _is_offered(now: Dict[str, Any], folders: bool, code: bool) -> None:
    """Refuses a folder or connectors, or code execution, while the Hub's
    Settings (*now*) don't offer them."""
    if folders and not now["offered"]:
        raise GatewayRefused(
            403,
            "not_offered",
            "A folder and connectors are not switched on for agents on this hub "
            "computer. They are switched on in the Hub's Settings, at the hub "
            "computer.",
        )
    if code and not now["code_offered"]:
        raise GatewayRefused(
            403,
            "not_offered",
            "Code execution is not switched on for agents on this hub computer. It "
            "is switched on in the Hub's Settings, at the hub computer, once the "
            "sandbox has been tried there.",
        )


def asked_folders(asked: Dict[str, Any]) -> List[str]:
    """The data folders *asked* names, each once: ``folders``, a list of
    paths or of what a start was given (``{path, write}``), and ``folder``,
    one, as a start before several named it."""
    named = [asked.get("folder")] + list(asked.get("folders") or [])
    found: List[str] = []
    for one in named:
        path = str((one.get("path") if isinstance(one, dict) else one) or "").strip()
        if path and not any(_same(path, other) for other in found):
            found.append(path)
    return found


def _listed_folders(now: Dict[str, Any], folders: List[str]) -> List[Tuple[str, bool]]:
    """Each of *folders* as the Hub lists it, and whether it may be written:
    refused when one isn't listed or is gone."""
    given = []
    for folder in folders:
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
        write = any(_same(listed, one) for one in now["writable_folders"])
        given.append((listed, write))
    return given


def launch(
    hub: Hub, asked: Optional[Dict[str, Any]]
) -> Tuple[List[str], Dict[str, Any]]:
    """What one start asked for (``{folders, connectors, code, network,
    sites}``; ``folder``, one, as a start before several), checked against this hub computer's settings as they are now:
    ``fibsem-agent``'s arguments for it, and the same in a few words for the
    session's record (which a resume is checked from again). Raises
    `GatewayRefused`."""
    asked = asked if isinstance(asked, dict) else {}
    folders = asked_folders(asked)
    connectors = [str(name) for name in asked.get("connectors") or []]
    code = bool(asked.get("code"))
    network = bool(asked.get("network"))
    if not (folders or connectors or code or network):
        return [], {}
    now = read(hub)
    _is_offered(now, bool(folders or connectors), code or network)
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
    if folders:
        if not code:
            # Its own work folder, which the folders it reads go beside.
            args.append("--files")
        for listed, write in _listed_folders(now, folders):
            args += ["--write" if write else "--read", listed]
            said.setdefault("folders", []).append({"path": listed, "write": write})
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


# The folders of fibsemOS's own a picker offers as shortcuts, by what it calls each.
_SHORTCUTS = (
    ("Hub sessions", "hub/sessions"),
    ("Experiments", "experiments"),
    ("Logs", "logs"),
    ("Knowledge", "knowledge"),
)


def _refusal(folder: Path) -> Optional[str]:
    """Why *folder* can't be a data folder, or None (`_folder`'s checks)."""
    try:
        _folder(str(folder))
    except GatewayRefused as refused:
        return str(refused)
    return None


def _closed(folder: Path) -> Optional[str]:
    """Why a picker won't open *folder*, or None: it holds keys or settings
    (`code_mode.folder_refusal`). One that only holds fibsemOS's folder among
    others, such as the home folder, opens."""
    refusal = code_mode.folder_refusal(folder)
    top = code_mode.own_folder(folder)
    if refusal and top is not None and top != folder and top.is_relative_to(folder):
        return None
    return refusal


def browse(path: Optional[str] = None) -> Dict[str, Any]:
    """The folders in *path* (the home folder when not given) for a picker:
    ``{path, parent, refused, folders: [{name, path, closed, refused}],
    shortcuts}``. Names only, never a file. ``closed`` says why a folder isn't
    opened, ``refused`` why it can't be listed as a data folder. Raises
    `GatewayRefused`."""
    home = Path.home().resolve()
    folder = code_mode.workdir(path.strip()) if path and path.strip() else home
    if not folder.is_dir():
        raise GatewayRefused(404, "no_folder", f"{folder} is not a folder here.")
    closed = _closed(folder)
    if closed:
        raise GatewayRefused(403, "closed_folder", closed)
    try:
        children = sorted(
            (child for child in folder.iterdir() if child.is_dir()),
            key=lambda child: child.name.lower(),
        )
    except OSError as error:
        raise GatewayRefused(
            403, "unreadable", f"{folder} can't be read: {error}"
        ) from None
    found = []
    for child in children[:500]:
        real = child.resolve()
        shut = _closed(real)
        found.append(
            {
                "name": child.name,
                "path": str(real),
                "closed": shut,
                "refused": shut or _refusal(real),
            }
        )
    state = code_mode.own_folder(home / ".fibsem") or home / ".fibsem"
    shortcuts = [{"label": "Home", "path": str(home)}]
    shortcuts += [
        {"label": label, "path": str(state / one)}
        for label, one in _SHORTCUTS
        if (state / one).is_dir()
    ]
    shortcuts.append({"label": "Computer", "path": folder.anchor or "/"})
    return {
        "path": str(folder),
        "parent": str(folder.parent) if folder.parent != folder else None,
        "refused": _refusal(folder),
        "folders": found,
        "shortcuts": shortcuts,
    }
