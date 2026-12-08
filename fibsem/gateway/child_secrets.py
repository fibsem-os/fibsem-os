"""The secrets the gateway hands the servers it starts (`fibsem.server.gateway_secret`):
a new one at each start, through the server's environment, kept here in memory
by the server's process id and never written down. Every call the gateway
makes to such a server, or passes on to it, carries its secret.

A server the gateway didn't start (an App Server whose window was opened by
hand) has its own secret in its discovery file instead, for agents' calls.

A gateway's Restart leaves the app running for the next gateway to take back.
The old gateway hands the secrets it keeps to the new one through the new
one's environment (`HANDOVER_ENV`, `handover`), never on disk, and the new one
takes them out of its environment before it starts anything (`take_handover`).
"""

from __future__ import annotations

import json
import os
import secrets
import threading
from typing import Dict, MutableMapping, Optional

from fibsem.api import discovery
from fibsem.server.gateway_secret import ENV, HEADER

__all__ = [
    "HANDOVER_ENV",
    "environment",
    "for_server",
    "for_url",
    "forget",
    "handover",
    "headers",
    "keep",
    "make",
    "take_handover",
]

_lock = threading.Lock()
_kept: Dict[int, str] = {}

# The secrets a restarting gateway hands the next one, ``{pid: secret}`` as JSON.
HANDOVER_ENV = "FIBSEM_GATEWAY_HANDOVER"


def make() -> str:
    """A new secret, for one start of one server."""
    return secrets.token_urlsafe(32)


def environment(secret: str, base: Optional[dict] = None) -> dict:
    """The environment to start a server with: *base* (else this process's)
    and *secret*."""
    env = dict(os.environ if base is None else base)
    env[ENV] = secret
    return env


def keep(pid: int, secret: str) -> None:
    """Remember the secret the server running as *pid* was started with."""
    with _lock:
        _kept[pid] = secret


def forget(pid: Optional[int]) -> None:
    """The server running as *pid* ended: its secret goes with it."""
    if pid is None:
        return
    with _lock:
        _kept.pop(pid, None)


def for_server(found: Optional[dict]) -> Optional[str]:
    """The secret for the server a discovery file (*found*) describes: the
    one the gateway started it with, else the one it wrote itself, else None."""
    if not found:
        return None
    with _lock:
        # A file with no pid finds nothing kept.
        handed = _kept.get(found.get("pid"))  # pyright: ignore[reportArgumentType]
    return handed or found.get("gateway_secret")


def for_url(url: str) -> Optional[str]:
    """The secret for the App Server or Agent Server at *url* on this computer."""
    want = url.rstrip("/")
    for path in (discovery.DISCOVERY_FILE, discovery.HOST_DISCOVERY_FILE):
        found = discovery.read_discovery_file(path)
        if found and str(found.get("url", "")).rstrip("/") == want:
            return for_server(found)
    return None


def headers(url: str) -> dict:
    """The header to add to a call to the server at *url*: its secret, or
    nothing when it has none."""
    secret = for_url(url)
    return {HEADER: secret} if secret else {}


def handover(base: Optional[dict] = None) -> dict:
    """The environment to start the next gateway with: *base* (else this
    process's) and the secrets kept here, for the servers it takes back."""
    env = dict(os.environ if base is None else base)
    with _lock:
        kept = {str(pid): secret for pid, secret in _kept.items()}
    if kept:
        env[HANDOVER_ENV] = json.dumps(kept)
    return env


def take_handover(environ: Optional[MutableMapping[str, str]] = None) -> int:
    """Keep the secrets an earlier gateway handed this one, taken out of the
    environment so nothing it starts sees them. How many were kept."""
    found = os.environ if environ is None else environ
    text = found.pop(HANDOVER_ENV, None)
    if not text:
        return 0
    try:
        handed = json.loads(text)
        pairs = [(int(pid), str(secret)) for pid, secret in handed.items()]
    except (ValueError, TypeError, AttributeError):
        return 0
    with _lock:
        _kept.update(pairs)
    return len(pairs)
