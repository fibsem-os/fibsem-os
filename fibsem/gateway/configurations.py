"""One saved microscope configuration as the gateway's Configurations window
reads and edits it: the microscope's address and kind, the device computers
it reaches, and its devices, each on or off and served by this microscope or
by one of those computers.

A save changes only the lines it must: every other line of the file, its
comments included, stays as it is (`fibsem.gateway.device_servers._edited`),
and the file as it was is kept beside it the first time. The app reads the
file the next time it starts.
"""

from __future__ import annotations

import re
import shutil
import socket
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import yaml

from fibsem.codec.upgrades.configuration import upgrade
from fibsem.drivers.registry import (
    get_driver,
    normalize_name,
    registered_manufacturers,
)
from fibsem.gateway import configuration_parameters, configuration_scene
from fibsem.gateway.device_servers import (
    _HOST,
    _NAME,
    LOCAL,
    TUNNEL_KEY,
    EntryRefused,
    _edited,
    _entry_named,
    _read,
    _settings,
    _text,
    _value_replaced,
    _write,
)
from fibsem.structures.system import (
    CONFIGURED_DEVICES,
    DEVICE_TYPES,
    REMOTE_KEY,
    read_device_entries,
)
from fibsem.util.tunnels import valid_destination

__all__ = ["describe", "save", "test"]

# The manufacturer a simulated microscope connects as.
SIMULATOR = "Demo"
# How long Test connections waits for each answer.
TEST_TIMEOUT_S = 4.0
# Devices whose entry with no `enabled:` is off: the FM is never assumed.
OFF_UNLESS_SAID = ("fm",)


def _on(type_: str, enabled: Optional[bool]) -> bool:
    if enabled is None:
        return type_ not in OFF_UNLESS_SAID
    return bool(enabled)


def _manufacturers() -> List[str]:
    return registered_manufacturers()


def _maker(name: Any) -> Optional[str]:
    """*name* as the drivers spell it ("Thermo" is ThermoFisher)."""

    return normalize_name(str(name)) if name else None


def describe(path: Path) -> Dict[str, Any]:
    """*path* as the window shows it: ``{path, microscope, computers,
    devices, manufacturers, editable}``. A file this window can't edit (an
    older shape, or one it can't read) says why in ``editable``."""
    text = _read(path)
    try:
        settings = yaml.safe_load(text) or {}
        entries = read_device_entries(upgrade(settings))
    except (yaml.YAMLError, ValueError, TypeError) as error:
        raise EntryRefused(f"{path.name} can't be read: {error}") from None
    editable: Optional[str] = None
    try:
        _settings(text, path.name)
    except EntryRefused as refused:
        editable = str(refused)
    info = settings.get("info") or {}
    computers: Dict[str, Dict[str, Any]] = {}
    serving: Dict[str, str] = {}
    for entry in entries.values():
        if not entry.is_remote:
            continue
        try:
            address, port = entry.remote_address()
        except ValueError as error:
            editable = editable or str(error)
            continue
        if address is None or port is None:
            continue
        key = f"{address}:{port}"
        computer = computers.setdefault(
            key,
            {
                "key": key,
                "address": address,
                "port": port,
                "tunnel": None,
                "serves": [],
            },
        )
        computer["serves"].append(entry.name)
        computer["tunnel"] = computer["tunnel"] or entry.options.get(TUNNEL_KEY)
        serving[entry.name] = key
    devices = [
        {
            "name": entry.name,
            "type": entry.type,
            "on": _on(entry.type, entry.enabled),
            "served_from": serving.get(entry.name),
        }
        for entry in entries.values()
    ]
    return {
        "path": str(path),
        "microscope": {
            "ip_address": info.get("ip_address"),
            "manufacturer": _maker(info.get("manufacturer")),
            "simulator": _maker(info.get("manufacturer")) == SIMULATOR,
        },
        "computers": list(computers.values()),
        "devices": devices,
        "manufacturers": _manufacturers(),
        "device_types": list(DEVICE_TYPES),
        "parameters": configuration_parameters.read(path),
        "scene": configuration_scene.read(path),
        "scene_choices": configuration_scene.choices(),
        "editable": editable,
    }


def _computer(raw: Dict[str, Any]) -> Tuple[str, Optional[str]]:
    """A device computer as the form sends it: its ``remote:`` value and
    its ``tunnel:`` (None for a direct link)."""
    tunnel = str(raw.get("tunnel") or "").strip() or None
    address = str(raw.get("address") or "").strip()
    if tunnel is not None:
        if not valid_destination(tunnel):
            raise EntryRefused(f"A tunnel is user@host, not {tunnel!r}.")
        address = address if address in LOCAL else "127.0.0.1"
    if not _HOST.match(address):
        raise EntryRefused(
            f"A device computer's address is a host name or IP address, not {address!r}."
        )
    try:
        port = int(raw.get("port") or "")
    except (TypeError, ValueError):
        raise EntryRefused(f"A port is a number, not {raw.get('port')!r}.") from None
    if not 0 < port < 65536:
        raise EntryRefused(f"A port is 1 to 65535, not {port}.")
    return f"{address}:{port}", tunnel


def _set_info(text: str, name: str, key: str, value: str) -> str:
    """*text* with ``info.<key>`` set to *value*, keeping the line's spacing
    and comment; the key is added under ``info:`` when it has none."""
    lines = text.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    start = next(
        (i for i, line in enumerate(lines) if re.match(r"^info:\s*(#.*)?$", line)), None
    )
    if start is None:
        raise EntryRefused(f"{name} has no info: section to write {key} in.")
    indent = "    "
    for i in range(start + 1, len(lines)):
        line = lines[i]
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if not line.startswith(" "):
            break
        indent = line[: len(line) - len(line.lstrip(" "))]
        if re.match(rf"^\s+{re.escape(key)}:", line):
            lines[i] = _value_replaced(line, key, value)
            return "".join(lines)
    lines.insert(start + 1, f"{indent}{key}: {_text(value)}\n")
    return "".join(lines)


def _device_values(
    entry: Optional[dict],
    want: Dict[str, Any],
    computers: Dict[str, Tuple[str, Optional[str]]],
) -> Dict[str, Any]:
    """The keys of one device's entry that change for *want*: its switch,
    and where it is served from."""
    entry = entry or {}
    values: Dict[str, Any] = {}
    type_ = entry.get("type") or CONFIGURED_DEVICES.get(want["name"]) or want["type"]
    if (
        not entry
        and want["name"] not in DEVICE_TYPES
        and want["name"] not in CONFIGURED_DEVICES
    ):
        values["type"] = type_
    on = bool(want.get("on"))
    if not entry or _on(type_, entry.get("enabled")) != on:
        values["enabled"] = on
    old_form = entry.get("driver") == REMOTE_KEY
    remote = entry.get(REMOTE_KEY)
    if remote is None and old_form and entry.get("address") is not None:
        remote = f"{entry.get('address')}:{entry.get('port')}"
    tunnel = entry.get(TUNNEL_KEY)
    served = want.get("served_from")
    if served is None:
        new_remote, new_tunnel = None, None
    elif served in computers:
        new_remote, new_tunnel = computers[served]
    else:
        raise EntryRefused(f"{want['name']} is served from a computer not listed.")
    if (new_remote, new_tunnel) != (remote, tunnel):
        values[REMOTE_KEY] = new_remote
        values[TUNNEL_KEY] = new_tunnel
        if old_form:
            values.update(driver=None, address=None, port=None)
    return values


def save(path: Path, body: Dict[str, Any]) -> None:
    """Write the window's ``{microscope, computers, devices, parameters,
    scene}`` to *path*.
    ``computers`` are ``{key, address, port, tunnel}``, each device's
    ``served_from`` naming one by its key; a computer no device is served
    from is not kept, since the file lists computers only through devices."""
    text = _read(path)
    _, listed_devices = _settings(text, path.name)
    microscope = body.get("microscope") or {}
    info = (yaml.safe_load(text) or {}).get("info") or {}
    address = str(microscope.get("ip_address") or "").strip()
    if address and address != str(info.get("ip_address") or ""):
        if not _HOST.match(address):
            raise EntryRefused(
                f"The microscope's address is a host name or IP address, not {address!r}."
            )
        text = _set_info(text, path.name, "ip_address", address)
    maker = str(microscope.get("manufacturer") or "").strip()
    if maker and maker != _maker(info.get("manufacturer")):
        if maker not in _manufacturers():
            raise EntryRefused(
                f"{maker} is no manufacturer this fibsemOS has a driver for."
            )
        text = _set_info(text, path.name, "manufacturer", maker)

    computers = {str(c.get("key")): _computer(c) for c in body.get("computers") or []}
    seen = set()
    for want in body.get("devices") or []:
        name = str(want.get("name") or "").strip()
        type_ = str(want.get("type") or "").strip()
        if not _NAME.match(name):
            raise EntryRefused(
                f"A device is named with letters and digits, not {name!r}."
            )
        if name in seen:
            raise EntryRefused(f"Two devices are named {name}.")
        seen.add(name)
        entry = _entry_named(listed_devices, name)
        if entry is None and type_ not in DEVICE_TYPES:
            raise EntryRefused(f"{name}'s kind is one of {', '.join(DEVICE_TYPES)}.")
        values = _device_values(entry, dict(want, name=name, type=type_), computers)
        if values:
            text = _edited(text, path.name, name, values)
            _, listed_devices = _settings(text, path.name)
    if text != _read(path):
        _write(path, text)
    if body.get("parameters"):
        configuration_parameters.save(path, body["parameters"])
    if body.get("scene"):
        configuration_scene.save(path, body["scene"])


def _tcp(address: str, port: int, timeout: float) -> Tuple[bool, str]:
    began = time.monotonic()
    try:
        with socket.create_connection((address, port), timeout=timeout):
            pass
    except OSError as error:
        return False, f"didn't answer ({error.strerror or error})"
    return True, f"answered in {(time.monotonic() - began) * 1000:.0f} ms"


def _health(url: str, timeout: float) -> Tuple[bool, str]:
    import httpx

    began = time.monotonic()
    try:
        httpx.get(f"{url}/health", timeout=timeout)
    except httpx.HTTPError as error:
        return False, f"didn't answer ({type(error).__name__})"
    return True, f"answered in {(time.monotonic() - began) * 1000:.0f} ms"


def _ssh(destination: str, timeout: float) -> Tuple[bool, str]:
    """Whether ssh reaches *destination* with this user's own key and no
    prompt, as the tunnel would."""
    ssh = shutil.which("ssh")
    if ssh is None:
        return False, "this computer has no ssh"
    began = time.monotonic()
    try:
        done = subprocess.run(
            [
                ssh,
                "-o",
                "BatchMode=yes",
                "-o",
                f"ConnectTimeout={int(timeout)}",
                destination,
                "exit",
            ],
            capture_output=True,
            text=True,
            timeout=timeout + 2,
        )
    except subprocess.TimeoutExpired:
        return False, "ssh didn't answer"
    if done.returncode != 0:
        said = (done.stderr or "").strip().splitlines()
        return False, said[-1] if said else f"ssh ended with {done.returncode}"
    return True, f"ssh answered in {(time.monotonic() - began) * 1000:.0f} ms"


def test(
    body: Dict[str, Any],
    watched: Callable[[str], Optional[dict]] = lambda key: None,
    tcp: Callable[[str, int, float], Tuple[bool, str]] = _tcp,
    health: Callable[[str, float], Tuple[bool, str]] = _health,
    ssh: Callable[[str, float], Tuple[bool, str]] = _ssh,
    timeout: float = TEST_TIMEOUT_S,
) -> Dict[str, Any]:
    """Whether each place the form names answers now: ``{microscope:
    {ok, detail}, computers: {key: {ok, detail}}}``. A device computer the
    gateway already watches through its tunnel (*watched*) answers as it
    last did; another tunnel is tried with ssh, a direct link by its health."""

    microscope = body.get("microscope") or {}
    jobs: Dict[str, Callable[[], Tuple[Optional[bool], str]]] = {}
    maker = normalize_name(str(microscope.get("manufacturer") or "")) or ""
    address = str(microscope.get("ip_address") or "").strip()
    port = None
    try:
        port = get_driver(maker).port
    except Exception:  # noqa: BLE001 - an unknown maker has nothing to try
        port = None
    if maker == SIMULATOR:
        jobs["microscope"] = lambda: (True, "a simulator: nothing to reach")
    elif port is None or not _HOST.match(address):
        jobs["microscope"] = lambda: (None, "can't be tried from here")
    else:
        jobs["microscope"] = lambda: tcp(address, port, timeout)
    for raw in body.get("computers") or []:
        key = str(raw.get("key"))
        try:
            remote, tunnel = _computer(raw)
        except EntryRefused as refused:
            jobs[key] = lambda said=str(refused): (False, said)
            continue
        seen = watched(remote) if tunnel else None
        if seen and seen.get("status") == "running":
            jobs[key] = lambda: (True, "answers through its tunnel")
        elif tunnel:
            jobs[key] = lambda t=tunnel: ssh(t, timeout)
        else:
            jobs[key] = lambda r=remote: health(f"http://{r}", timeout)
    with ThreadPoolExecutor(max_workers=max(1, len(jobs))) as pool:
        running = {key: pool.submit(job) for key, job in jobs.items()}
        answers = {key: future.result() for key, future in running.items()}
    said = {key: {"ok": ok, "detail": detail} for key, (ok, detail) in answers.items()}
    return {
        "microscope": said.pop("microscope"),
        "computers": said,
    }
