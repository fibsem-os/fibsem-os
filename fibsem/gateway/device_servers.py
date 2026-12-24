"""The Device Servers the microscope reaches, as the microscope computer's gateway watches
them: read from the ``remote:`` entries of the configuration the app connects
with, so there is no second list to keep in step.

For each Device Server the gateway asks its ``/health`` (with the token this
computer was paired with there) and says whether it answers, its version and
api_version, and whether each of its devices answers. An entry that names a
``tunnel: user@host`` is reached through an SSH tunnel the gateway opens and
keeps open (`fibsem.util.tunnels`), as this computer's user with their own SSH key:
the gateway stores no secret and makes no key, and one that is missing shows
ssh's own words. A port that already answers, such as a
tunnel opened by hand, is used as it is.

Nothing here connects the microscope or starts anything on the device computer: it
only watches, in the background, and the answer is in ``GET /gateway``.
"""

from __future__ import annotations

import locale
import logging
import re
import socket
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import yaml

from fibsem.api.discovery import GATEWAY_PORT
from fibsem.client.pairing import device_server_token, pair
from fibsem.codec.upgrades.configuration import upgrade
from fibsem.devices.wire import version_problem
from fibsem.gateway import peers
from fibsem.server.device_pair_ask import ASK_ROUTE
from fibsem.structures.system import (
    CONFIGURED_DEVICES,
    DEVICE_TYPES,
    REMOTE_KEY,
    read_device_entries,
)
from fibsem.util.files import read_whole, write_atomic
from fibsem.util.tunnels import TunnelDown, Tunnels, valid_destination

logger = logging.getLogger(__name__)

__all__ = [
    "DeviceServers",
    "EntryRefused",
    "RemoteDeviceServer",
    "add_entry",
    "configuration_file",
    "listed",
    "remove_entry",
]

# How often each Device Server is asked, and how long one may take.
EVERY_S = 10.0
HEALTH_TIMEOUT_S = 3.0
TUNNEL_KEY = "tunnel"
LOCAL = ("127.0.0.1", "localhost", "::1")

# What the page shows for each.
RUNNING = "running"
NOT_ANSWERING = "not_answering"
NOT_PAIRED = "not_paired"
TUNNEL_DOWN = "tunnel_down"
TOO_OLD_OR_NEW = "version_mismatch"
# What went wrong with a Device Server that was up, as Recent events says it.
STATUS_EVENT = {
    NOT_ANSWERING: "stopped answering",
    NOT_PAIRED: "no longer takes this computer's pairing",
    TUNNEL_DOWN: "is out of reach: its tunnel is down",
    TOO_OLD_OR_NEW: "now runs a version this one can't use",
}
NOT_CHECKED = "not_checked"
# A pairing asked from here, waiting for the operator at the device computer.
ASKING = "asking"
# How long the way a pairing ended stays on its row.
OUTCOME_SHOWN_S = 120.0


@dataclass
class RemoteDeviceServer:
    """One Device Server the configuration names, and how it answered."""

    address: str
    port: int
    # The configuration's devices it serves.
    serves: List[str] = field(default_factory=list)
    # ``user@host`` when the gateway reaches it through an SSH tunnel.
    tunnel: Optional[str] = None
    # Its tunnel: "open" (the gateway's), "by_hand" (its port already
    # answered here) or "down"; and since when it has been up.
    tunnel_state: Optional[str] = None
    tunnel_since: Optional[float] = None
    # Whether the tunnel to its computer's gateway (for pairing, Start, Stop) is open.
    gateway_tunnel: bool = False
    status: str = NOT_CHECKED
    detail: Optional[str] = None
    health: Optional[Dict[str, Any]] = None
    devices: List[Dict[str, Any]] = field(default_factory=list)
    checked: Optional[float] = None
    # Since when it has stood as ``status`` says, as this gateway saw it.
    since: Optional[float] = None
    # Paired: its token is kept here, the one its health is asked with.
    paired: bool = False
    # Its computer's gateway's token is kept here too (paired by Allow, not
    # by a code), so Start and Stop work (`fibsem.gateway.peers`).
    starts: bool = False
    # When the ask waiting now was made, for how long it has left.
    asked_at: Optional[float] = None
    # Pairing now: "asking" while its gateway waits for the operator there,
    # else how the last pairing ended; None when none was asked.
    pairing: Optional[str] = None

    @property
    def key(self) -> str:
        return f"{self.address}:{self.port}"

    @property
    def url(self) -> str:
        return f"http://{self.address}:{self.port}"

    def to_dict(self) -> dict:
        # url is a property, which asdict leaves out; the page builds its
        # Pair, Start and Stop addresses from it.
        return {
            "kind": "remote",
            "name": self.tunnel or self.key,
            "url": self.url,
            **asdict(self),
        }


def configuration_file(
    flags: List[str], chosen: Optional[str], saved: List[dict]
) -> Optional[Path]:
    """The configuration the app connects with: the ``--config`` in its
    *flags*, else the saved one the page chose (*chosen*), else the default
    saved one."""
    if "--config" in flags:
        at = flags.index("--config") + 1
        if at < len(flags):
            return Path(flags[at])
    found = next(
        (c for c in saved if (c["name"] == chosen if chosen else c.get("default"))),
        None,
    )
    if found is None and chosen:
        found = next((c for c in saved if c.get("default")), None)
    return Path(found["path"]) if found else None


def listed(path: Optional[Path]) -> Tuple[List[RemoteDeviceServer], Optional[str]]:
    """The Device Servers *path* names, one per address and port, with the
    devices each serves; and why none could be read, when so."""
    if path is None:
        return [], None
    try:
        with open(path) as f:
            settings = yaml.safe_load(f) or {}
        entries = read_device_entries(upgrade(settings))
    except (OSError, yaml.YAMLError, ValueError, TypeError) as error:
        return [], f"{Path(path).name}: {error}"
    servers: Dict[Tuple[str, int], RemoteDeviceServer] = {}
    for entry in entries.values():
        if entry.enabled is False or not entry.is_remote:
            continue
        try:
            address, port = entry.remote_address()
        except ValueError as error:
            return [], str(error)
        if address is None or port is None:
            continue
        server = servers.setdefault(
            (address, port), RemoteDeviceServer(address=address, port=port)
        )
        server.serves.append(entry.name)
        tunnel = entry.options.get(TUNNEL_KEY)
        if tunnel and not server.tunnel:
            server.tunnel = str(tunnel)
    return list(servers.values()), None


class EntryRefused(ValueError):
    """A Device Server entry that can't be added or removed, with why."""

    def __init__(self, message: str, status: int = 422) -> None:
        super().__init__(message)
        self.status = status


_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")
_HOST = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.-]{0,252}$")


def _settings(text: str, name: str) -> Tuple[dict, list]:
    """The file's settings and its ``hardware.devices`` list. A file in an
    older shape is refused: it is opened and saved once in the app first."""
    try:
        settings = yaml.safe_load(text) or {}
    except yaml.YAMLError as error:
        raise EntryRefused(f"{name} can't be read: {error}") from None
    if not isinstance(settings, dict):
        raise EntryRefused(f"{name} is not a configuration.")
    hardware = settings.get("hardware")
    devices = hardware.get("devices") if isinstance(hardware, dict) else None
    if not isinstance(devices, list):
        raise EntryRefused(
            f"{name} has no list of devices (hardware.devices), or lists them in an "
            "older shape: open and save it in the app once, then add it here."
        )
    return settings, devices


def _entry_named(devices: list, device: str) -> Optional[dict]:
    for item in devices:
        if isinstance(item, dict) and (item.get("name") or item.get("type")) == device:
            return item
    return None


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _quiet(line: str) -> bool:
    """A blank or comment line, which never ends a block."""
    return not line.strip() or line.lstrip().startswith("#")


class _Devices:
    """Where ``hardware.devices`` and its entries are in the file's lines, so
    an edit changes one entry's lines and keeps every other line, comments
    and spacing as they are."""

    def __init__(self, lines: List[str], name: str) -> None:
        self.lines = lines
        hardware = next(
            (
                i
                for i, line in enumerate(lines)
                if re.match(r"^hardware:\s*(#.*)?$", line)
            ),
            None,
        )
        found = None
        if hardware is not None:
            for i in range(hardware + 1, len(lines)):
                if _quiet(lines[i]):
                    continue
                if _indent(lines[i]) == 0:
                    break
                if re.match(r"^\s+devices:\s*(#.*)?$", lines[i]):
                    found = i
                    break
        if found is None:
            raise EntryRefused(
                f"{name} writes its devices in a way this page can't edit: add the "
                "remote: line to the device's entry by hand."
            )
        self.key_indent = _indent(lines[found])
        end = len(lines)
        for i in range(found + 1, len(lines)):
            if (
                not _quiet(lines[i])
                and _indent(lines[i]) <= self.key_indent
                and not (
                    lines[i].lstrip().startswith("- ")
                    and _indent(lines[i]) == self.key_indent
                )
            ):
                end = i
                break
        self.start, self.end = found + 1, end
        dashes = [
            i for i in range(self.start, self.end) if lines[i].lstrip().startswith("- ")
        ]
        self.dash = _indent(lines[dashes[0]]) if dashes else self.key_indent + 2
        self.items = [i for i in dashes if _indent(lines[i]) == self.dash]

    def item(self, at: int) -> Tuple[int, int]:
        """The lines of the entry starting at *at*: to its last line that
        isn't blank or a comment."""
        later = [i for i in self.items if i > at]
        stop = later[0] if later else self.end
        while stop - 1 > at and _quiet(self.lines[stop - 1]):
            stop -= 1
        return at, stop

    def last_line(self) -> int:
        stop = self.end
        while stop - 1 >= self.start and _quiet(self.lines[stop - 1]):
            stop -= 1
        return stop


def _text(value: Any) -> str:
    """*value* as the file writes it and YAML reads back: ``true``/``false``
    for a switch, ``1.0e-11`` (YAML 1.1 reads ``1e-11`` as a string), and a
    list in brackets."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        text = repr(value)
        mantissa, e, exponent = text.partition("e")
        return f"{mantissa}.0e{exponent}" if e and "." not in mantissa else text
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_text(v) for v in value) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{k}: {_text(v)}" for k, v in value.items()) + "}"
    return str(value)


def _value_replaced(line: str, key: str, value: Any) -> str:
    """*line* (``key: old  # comment``) with *value* for old, keeping its
    comment where it was when there is room."""
    found = re.match(
        rf"^(\s*(?:- )?{re.escape(key)}:\s*)(.*?)(?:(\s+)(#.*))?\s*$",
        line.rstrip("\n"),
    )
    if found is None:
        return line
    head, old, gap, comment = found.groups()
    if old.startswith("#"):  # a key whose value runs on below, with a comment
        old, gap, comment = "", " ", old
    text = _text(value)
    if comment is None:
        return f"{head}{text}\n"
    room = len(old) + len(gap) - len(text)
    return f"{head}{text}{' ' * max(1, room)}{comment}\n"


def _nested_end(region: List[str], at: int, indent: int) -> int:
    """The line after the key at *at* and the lines its value runs on to (a
    block map or list under it), so a new value replaces all of them."""
    stop = at + 1
    for i in range(at + 1, len(region)):
        if _quiet(region[i]):
            continue
        deeper = _indent(region[i]) > indent
        listed = _indent(region[i]) == indent and region[i].lstrip().startswith("- ")
        if not (deeper or listed):
            break
        stop = i + 1
    return stop


def _edited(text: str, name: str, device: str, values: Dict[str, Any]) -> str:
    """*text* with *device*'s entry given *values* (None removes a key), the
    entry added when there is none, and dropped when only its name is left.
    Refused when the result isn't exactly that change."""
    settings, devices = _settings(text, name)
    entry = _entry_named(devices, device)
    expected = [dict(item) if isinstance(item, dict) else item for item in devices]
    target = _entry_named(expected, device)
    if target is None:
        target = {"name": device}
        expected.append(target)
    for key, value in values.items():
        if value is None:
            target.pop(key, None)
        else:
            target[key] = value
    if set(target) <= {"name"}:
        expected.remove(target)

    lines = text.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    found = _Devices(lines, name)
    at = None
    if entry is not None:
        index = next(i for i, item in enumerate(devices) if item is entry)
        if index >= len(found.items):
            raise EntryRefused(f"{name}'s entry for {device} can't be found to edit.")
        at = found.items[index]
    keys = " " * (found.dash + 2)
    if at is None:
        new = [f"{' ' * found.dash}- name: {device}\n"] + [
            f"{keys}{key}: {_text(value)}\n"
            for key, value in values.items()
            if value is not None
        ]
        stop = found.last_line()
        lines[stop:stop] = new
    else:
        first, stop = found.item(at)
        if "{" in lines[first]:
            raise EntryRefused(
                f"{name} writes {device}'s entry on one line: edit it by hand."
            )
        region = lines[first:stop]
        for key, value in values.items():
            match = [
                i
                for i, line in enumerate(region)
                if i > 0
                and re.match(rf"^{keys}{key}:", line)
                or i == 0
                and re.match(rf"^\s*- {key}:", line)
            ]
            if match and value is None:
                if match[0] == 0:
                    raise EntryRefused(f"{name}: {device}'s entry starts with {key}.")
                del region[match[0] : _nested_end(region, match[0], len(keys))]
            elif match:
                if match[0] > 0:
                    del region[match[0] + 1 : _nested_end(region, match[0], len(keys))]
                region[match[0]] = _value_replaced(region[match[0]], key, value)
            elif value is not None:
                region.insert(1, f"{keys}{key}: {_text(value)}\n")
        if set(target) <= {"name"} and target not in expected:
            region = []
        lines[first:stop] = region
    result = "".join(lines)
    after, listed_ = _settings(result, name)
    settings["hardware"] = dict(settings["hardware"], devices=expected)
    if after != settings:
        raise EntryRefused(
            f"{name} couldn't be edited safely: change {device}'s entry by hand."
        )
    return result


def _write(path: Path, text: str) -> None:
    """Write *text* to *path*, keeping the file as it was beside it
    (``<name>.bak``) the first time."""
    backup = path.with_name(path.name + ".bak")
    if not backup.exists():
        backup.write_bytes(path.read_bytes())
    write_atomic(path, text, encoding=locale.getpreferredencoding(False))


def _read(path: Path) -> str:
    try:
        return read_whole(path)
    except OSError as error:
        raise EntryRefused(f"{path.name} can't be read: {error}") from None


def add_entry(
    path: Optional[Path],
    device: str,
    address: str,
    port: Any,
    tunnel: Optional[str] = None,
) -> None:
    """Point *device* at the Device Server at *address*:*port* in the
    configuration *path*: its entry gets ``remote:`` (and ``tunnel:``), or a
    new entry is added. Only that entry's lines change: every other line,
    comments included, stays as it is."""
    if path is None:
        raise EntryRefused("No configuration is chosen to add it to.", 409)
    device, address = (device or "").strip(), (address or "").strip()
    tunnel = (tunnel or "").strip() or None
    if not _NAME.match(device):
        raise EntryRefused(
            f"A device is named with letters and digits, not {device!r}."
        )
    if tunnel is not None:
        if not valid_destination(tunnel):
            raise EntryRefused(f"A tunnel is user@host, not {tunnel!r}.")
        address = address or "127.0.0.1"
        if address not in LOCAL:
            raise EntryRefused(
                "Through a tunnel the Device Server is reached on this computer: leave the "
                "address as 127.0.0.1."
            )
    if not _HOST.match(address):
        raise EntryRefused(f"An address is a host name or IP address, not {address!r}.")
    try:
        port = int(port)
    except (TypeError, ValueError):
        raise EntryRefused(f"A port is a number, not {port!r}.") from None
    if not 0 < port < 65536:
        raise EntryRefused(f"A port is 1 to 65535, not {port}.")
    text = _read(path)
    _, devices = _settings(text, path.name)
    if _entry_named(devices, device) is None and not (
        device in CONFIGURED_DEVICES or device in DEVICE_TYPES
    ):
        raise EntryRefused(
            f"{path.name} has no entry for {device!r}, and it is no device type: "
            f"name a device it has, or a type ({', '.join(DEVICE_TYPES)})."
        )
    _write(
        path,
        _edited(
            text,
            path.name,
            device,
            {REMOTE_KEY: f"{address}:{port}", TUNNEL_KEY: tunnel},
        ),
    )


def remove_entry(path: Optional[Path], device: str) -> None:
    """Take *device* off its Device Server in the configuration *path*: its
    ``remote:`` and ``tunnel:`` lines go, and an entry left with nothing but
    its name goes too. Every other line stays as it is."""
    if path is None:
        raise EntryRefused("No configuration is chosen.", 409)
    text = _read(path)
    _, devices = _settings(text, path.name)
    entry = _entry_named(devices, device)
    if entry is None or entry.get(REMOTE_KEY) is None:
        raise EntryRefused(f"{path.name} has no Device Server for {device!r}.", 404)
    _write(path, _edited(text, path.name, device, {REMOTE_KEY: None, TUNNEL_KEY: None}))


def _get(url: str, token: Optional[str]) -> Tuple[int, Any]:
    import httpx

    r = httpx.get(
        f"{url}/health",
        headers={"Authorization": f"Bearer {token}"} if token else {},
        timeout=HEALTH_TIMEOUT_S,
    )
    try:
        body = r.json()
    except ValueError:
        body = None
    return r.status_code, body


def _post(
    url: str, route: str, body: Optional[dict], token: Optional[str], timeout: float
) -> Tuple[int, Any]:
    import httpx

    r = httpx.post(
        f"{url}{route}",
        json=body or {},
        headers={"Authorization": f"Bearer {token}"} if token else {},
        timeout=timeout,
    )
    try:
        answer = r.json()
    except ValueError:
        answer = None
    return r.status_code, answer


class PairRefused(RuntimeError):
    """A pairing or a start that can't be done, with why."""

    def __init__(self, message: str, status: int = 409) -> None:
        super().__init__(message)
        self.status = status


def _accepts(port: int) -> bool:
    import socket

    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return True
    except OSError:
        return False


class DeviceServers:
    """The Device Servers of the configuration the app connects with, asked
    every `EVERY_S` in the background. `state` is what ``GET /gateway`` and
    the page show."""

    def __init__(
        self,
        configuration: Callable[[], Optional[Path]],
        tunnels: Optional[Tunnels] = None,
        get: Callable[[str, Optional[str]], Tuple[int, Any]] = _get,
        token: Callable[[str], Optional[str]] = device_server_token,
        accepts: Callable[[int], bool] = _accepts,
        clock: Callable[[], float] = time.time,
        every_s: float = EVERY_S,
        post: Callable[..., Tuple[int, Any]] = _post,
        name: Callable[[], str] = socket.gethostname,
        pair_lapse_s: float = peers.ASK_LAPSE_S,
        said: Callable[[str], None] = lambda what: None,
        pair_code: Optional[Callable[[str, str], Any]] = None,
    ) -> None:
        self._configuration = configuration
        # Hears what changed (a Device Server came up or went down, a pairing
        # ended), for the gateway's Recent events.
        self._said = said
        # How each Device Server stood when last asked, and since when, by key.
        self._last: Dict[str, Tuple[str, float]] = {}
        self._post = post
        self._name = name
        self._pair_lapse_s = pair_lapse_s
        # How each pairing asked from here stands, and since when, by Device
        # Server.
        self._pairings: Dict[str, Tuple[str, float]] = {}
        # The asks waiting now, each stopped by Cancel.
        self._cancels: Dict[str, threading.Event] = {}
        # Pairing by the code ``--pair`` shows, kept where Allow keeps it.
        self._pair_code = pair_code or (
            lambda code, url: pair(code, url, folder=peers.REMOTE_DIR)
        )
        # The saved configuration the page shows, when it has said one.
        self.shown: Optional[str] = None
        self._tunnels = tunnels if tunnels is not None else Tunnels()
        self._get = get
        self._token = token
        self._accepts = accepts
        self._clock = clock
        self._every_s = every_s
        self._lock = threading.Lock()
        self._servers: List[RemoteDeviceServer] = []
        self._problem: Optional[str] = None
        self._file: Optional[Path] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        # Since when each tunnel has been up, by Device Server.
        self._up_since: Dict[str, float] = {}

    # -- watching --------------------------------------------------------------

    def ensure(self) -> None:
        """Start watching, once (a gateway watcher)."""
        if self._thread is None:
            self._thread = threading.Thread(
                target=self._run, name="gateway-device-servers", daemon=True
            )
            self._thread.start()

    def _run(self) -> None:
        # Its own stop: a pause gives the next watcher a new one.
        stop = self._stop
        while not stop.is_set():
            try:
                self.check()
            except Exception:  # noqa: BLE001 - watching never ends the gateway
                logger.exception("Checking the Device Servers failed")
            stop.wait(self._every_s)

    def close(self) -> None:
        self._stop.set()
        self._tunnels.close_all()

    def pause(self) -> None:
        """Its part is off (`fibsem.gateway.roles`): stop watching and close
        the tunnels; `ensure` watches again once the part is back on."""
        thread = self._thread
        if thread is None:
            return
        self.close()
        thread.join(5.0)
        with self._lock:
            self._servers, self._problem = [], None
        self._last.clear()
        self._thread, self._stop = None, threading.Event()

    def check(self) -> List[RemoteDeviceServer]:
        """Read the configuration again and ask each Device Server now."""
        path = self._configuration()
        servers, problem = listed(path)
        names = {s.key for s in servers}
        for old in self._servers:
            if old.tunnel and old.key not in names:
                self._tunnels.close(old.key)
                self._up_since.pop(old.key, None)
        for server in servers:
            self._ask(server)
            self._tell(server)
        with self._lock:
            self._servers, self._problem, self._file = servers, problem, path
        return servers

    def _tell(self, server: RemoteDeviceServer) -> None:
        """Note since when a Device Server has stood as it does, and say when
        it comes up or goes down: a change from how it stood when last asked,
        not how it stands the first time."""
        last = self._last.get(server.key)
        before = last[0] if last is not None else None
        if before != server.status:
            self._last[server.key] = (server.status, self._clock())
        server.since = self._last[server.key][1]
        if before is None or before == server.status:
            return
        if server.status == RUNNING:
            self._said(f"The Device Server at {server.key} is up")
        elif before == RUNNING:
            words = STATUS_EVENT.get(server.status, server.status)
            self._said(f"The Device Server at {server.key} {words}")

    def _ask(self, server: RemoteDeviceServer) -> None:
        server.checked = self._clock()
        server.paired = peers.paired(server.url)
        server.starts = peers.kept(server.url) is not None
        server.asked_at = self._asked_at(server.key)
        server.pairing = self.pairing(server.key)
        to_gateway = self._tunnels.get(f"{server.key} gateway")
        server.gateway_tunnel = to_gateway is not None and to_gateway.open
        if server.tunnel:
            why = self._through_tunnel(server)
            if why is not None:
                self._up_since.pop(server.key, None)
                server.tunnel_state = "down"
                server.status, server.detail = TUNNEL_DOWN, why
                return
            server.tunnel_since = self._up_since.setdefault(server.key, self._clock())
        token = self._token(server.url)
        try:
            status, body = self._get(server.url, token)
        except Exception as error:  # noqa: BLE001 - not answering is a state
            server.status = NOT_ANSWERING
            server.detail = (
                f"It doesn't answer at {server.key}: {type(error).__name__}."
            )
            return
        if status in (401, 403):
            server.status = NOT_PAIRED
            server.detail = (
                f"This computer is not paired with the Device Server at {server.key}."
            )
            return
        if status not in (200, 503) or not isinstance(body, dict):
            server.status = NOT_ANSWERING
            server.detail = f"It answered {status} at {server.key}."
            return
        server.health = {
            k: body.get(k)
            for k in ("ok", "program", "version", "api_version", "computer")
        }
        server.devices = _devices(body)
        refused, why = version_problem(body, server.key)
        server.status = TOO_OLD_OR_NEW if refused else RUNNING
        server.detail = why or None

    def _through_tunnel(self, server: RemoteDeviceServer) -> Optional[str]:
        """Open (or keep) the tunnel that brings the Device Server to its
        port here: None once it is up, else why not."""
        destination = server.tunnel or ""
        if server.address not in LOCAL:
            return (
                f"A tunnel reaches its Device Server on this computer's own port: write "
                f"remote: 127.0.0.1:{server.port}, not {server.key}."
            )
        if not valid_destination(destination):
            return f"tunnel is user@host, not {destination!r}."
        current = self._tunnels.get(server.key)
        if (current is None or not current.open) and self._accepts(server.port):
            # Something here already answers on it: a tunnel opened by hand.
            server.tunnel_state = "by_hand"
            return None
        try:
            self._tunnels.ensure(
                server.key, destination, target=server.port, port=server.port
            )
        except TunnelDown as down:
            return f"The tunnel to {destination} is down: {down}"
        server.tunnel_state = "open"
        return None

    # -- the page's edits ------------------------------------------------------

    def add(
        self, device: str, address: str, port: Any, tunnel: Optional[str] = None
    ) -> Optional[Path]:
        """`add_entry` in the configuration the app connects with, then asked
        again at once (in the background)."""
        path = self._configuration()
        add_entry(path, device, address, port, tunnel)
        self._again()
        return path

    def remove(self, device: str) -> Optional[Path]:
        """`remove_entry`; a Device Server left serving nothing has both its
        tokens forgotten here."""
        path = self._configuration()
        before, _ = listed(path)
        remove_entry(path, device)
        after, _ = listed(path)
        left = {s.key for s in after}
        for server in before:
            if device in server.serves and server.key not in left:
                peers.forget(server.url)
                self._pairings.pop(server.key, None)
        self._again()
        return path

    # -- pairing through the gateways (C1) -------------------------------------

    def _server(self, key: str) -> RemoteDeviceServer:
        servers, _ = listed(self._configuration())
        found = next((s for s in servers if s.key == key), None)
        if found is None:
            raise PairRefused(f"The configuration has no Device Server at {key}.", 404)
        return found

    def _gateway_url(self, server: RemoteDeviceServer) -> str:
        """The device computer's gateway, through a tunnel of its own, for
        Start and Stop: it listens on its own computer only, so there is no
        reaching it without one."""
        if not server.tunnel:
            raise PairRefused(
                "Start and Stop go through the device computer's gateway, which "
                "only its own computer reaches: give this Device Server an SSH "
                "tunnel (user@host), or start it at the device computer."
            )
        try:
            tunnel = self._tunnels.ensure(
                f"{server.key} gateway", server.tunnel, target=GATEWAY_PORT
            )
        except TunnelDown as down:
            raise PairRefused(
                f"The tunnel to {server.tunnel} is down: {down}"
            ) from None
        return tunnel.url

    def pair(self, key: str) -> None:
        """Ask the Device Server to pair, in the background, through its
        tunnel or on the lab network: it passes the ask to its computer's
        gateway, the operator there allows it, and the tokens are kept here."""
        server = self._server(key)
        if self.pairing(key) == ASKING:
            return
        stop = threading.Event()
        self._cancels[key] = stop
        self._pairings[key] = (ASKING, self._clock())
        threading.Thread(
            target=self._pairing, args=(server, server.url, stop), daemon=True
        ).start()
        self._again()

    def cancel(self, key: str) -> None:
        """Stop asking: the ask lapses at the device computer."""
        stop = self._cancels.pop(key, None)
        if stop is not None:
            stop.set()
        with self._lock:
            if self._pairings.get(key, ("",))[0] == ASKING:
                del self._pairings[key]
        self._again()

    def pair_with_code(self, key: str, code: str) -> None:
        """Pair by the code the Device Server's ``--pair`` shows, the way
        when nobody can allow it at the device computer."""
        server = self._server(key)
        try:
            self._pair_code(str(code).strip(), server.url)
        except Exception as error:  # noqa: BLE001 - said on the row
            raise PairRefused(f"Not paired: {error}") from None
        self._said(f"Paired with the Device Server at {key} by its code")
        self._pairings[key] = ("Paired.", self._clock())
        self._again()

    def _pairing(
        self, server: RemoteDeviceServer, url: str, stop: threading.Event
    ) -> None:
        key, ask_id = server.key, None
        until = self._clock() + self._pair_lapse_s
        outcome = "It lapsed: nobody allowed it at the device computer."
        while not (self._stop.is_set() or stop.is_set()) and self._clock() < until:
            try:
                status, answer = self._post(
                    url,
                    ASK_ROUTE,
                    {"name": self._name(), "id": ask_id, "wait_s": 20},
                    None,
                    30.0,
                )
            except Exception as error:  # noqa: BLE001 - said on the row
                outcome = f"It didn't answer: {type(error).__name__}."
                break
            if status == 404:
                outcome = (
                    "That Device Server is older and can't be asked: update "
                    "fibsemOS there, or pair with a code."
                )
                break
            if status != 200 or not isinstance(answer, dict):
                message = (
                    (answer or {}).get("detail", {}) if isinstance(answer, dict) else {}
                )
                outcome = (
                    message.get("message") if isinstance(message, dict) else None
                ) or f"It answered {status}."
                break
            state = answer.get("state")
            if state == "waiting":
                ask_id = answer.get("id")
                continue
            if state == "allowed":
                peers.keep(server.url, answer["device_token"], answer["gateway_token"])
                outcome = "Paired."
                logger.info("Paired with the Device Server at %s", key)
            else:
                outcome = answer.get("message") or f"Not paired ({state})."
            break
        if stop.is_set():
            return
        self._cancels.pop(key, None)
        self._pairings[key] = (outcome, self._clock())
        self._said(f"Pairing with the Device Server at {key}: {outcome}")
        self._check_quietly()

    def _asked_at(self, key: str) -> Optional[float]:
        with self._lock:
            found = self._pairings.get(key)
        return found[1] if found is not None and found[0] == ASKING else None

    def pairing(self, key: str) -> Optional[str]:
        """How the pairing asked from here stands: `ASKING`, or how it ended
        while that is newer than `OUTCOME_SHOWN_S`; None otherwise."""
        with self._lock:
            found = self._pairings.get(key)
            if found is None:
                return None
            said, at = found
            if said != ASKING and self._clock() - at > OUTCOME_SHOWN_S:
                del self._pairings[key]
                return None
            return said

    def show(self, name: Optional[str]) -> None:
        """The saved configuration the page shows now: the list follows it
        while the app isn't running, and is asked again at once."""
        if name != self.shown:
            self.shown = name or None
            self._again()

    def switch(self, key: str, act: str) -> dict:
        """Start or stop the Device Server through its computer's gateway, with
        the token pairing kept. Its answer, as that gateway gives it."""
        if act not in ("start", "stop"):
            raise PairRefused(f"Start or stop, not {act!r}.", 422)
        server = self._server(key)
        token = peers.kept(server.url)
        if token is None:
            raise PairRefused(
                "Starting and stopping it from here needs Pair, then Allow at "
                "the device computer: a code pairs its devices only."
            )
        url = self._gateway_url(server)
        try:
            status, answer = self._post(
                url, f"/gateway/device-server/{act}", None, token, 15.0
            )
        except Exception as error:  # noqa: BLE001
            raise PairRefused(
                f"Its gateway didn't answer: {type(error).__name__}.", 502
            ) from None
        if status in (401, 403):
            raise PairRefused(
                "Its gateway refused: it was unpaired there. Pair again.", 403
            )
        if status != 200 or not isinstance(answer, dict):
            raise PairRefused(f"Its gateway answered {status}.", 502)
        self._again()
        return answer

    def changed(self) -> None:
        """Its configuration was edited: read it and ask again now."""
        self._again()

    def _again(self) -> None:
        threading.Thread(target=self._check_quietly, daemon=True).start()

    def _check_quietly(self) -> None:
        try:
            self.check()
        except Exception:  # noqa: BLE001
            logger.exception("Checking the Device Servers failed")

    def file(self) -> Optional[str]:
        path = self._configuration()
        return str(path) if path is not None else None

    # -- what the page shows ---------------------------------------------------

    def state(self) -> List[dict]:
        with self._lock:
            return [s.to_dict() for s in self._servers]

    def problem(self) -> Optional[str]:
        """Why the configuration's Device Servers couldn't be read, if so."""
        with self._lock:
            return self._problem


def _devices(health: Dict[str, Any]) -> List[Dict[str, Any]]:
    listed_ = health.get("devices")
    if not isinstance(listed_, dict):
        return []
    return [
        {
            "name": name,
            "ok": bool(v.get("ok", True)) if isinstance(v, dict) else True,
            "detail": v.get("detail") if isinstance(v, dict) else None,
        }
        for name, v in listed_.items()
    ]
