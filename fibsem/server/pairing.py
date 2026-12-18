"""Pairing a computer with a short code shown at the serving PC.

The operator opens pairing (the App Server dialog, the web app's Settings page, or the
headless server's terminal), and the other computer sends the code with a name
(``POST /pair``). It gets a token of its own, with the role pairing was opened
for: the operator's (the operator's app on another computer, or a browser), or
an agent's, which the agent level gates as the App Server's own agent token.
**Unpair** revokes one computer without touching the others.

A code is 4 digits, lives 5 minutes, and dies after 5 wrong tries, so one
opening is 1 in 2,000 to guess. Tokens are kept hashed on the serving PC
(``~/.fibsem/paired.json``), so the file alone pairs nothing.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import secrets
import threading
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, cast

from fibsem.api.discovery import DISCOVERY_DIR

logger = logging.getLogger(__name__)

__all__ = [
    "AGENT",
    "CODE_TTL_S",
    "HUB",
    "MAX_TRIES",
    "OPERATOR",
    "PairedComputer",
    "PairedTokens",
    "Pairing",
    "STOP_AGENT",
    "SWITCH_MODES",
]

PAIRED_FILE = DISCOVERY_DIR / "paired.json"
# A write moved into place while the other process reads the file (Windows).
REPLACE_TRIES = 20
REPLACE_WAIT_S = 0.05
CODE_DIGITS = 4
CODE_TTL_S = 300.0
MAX_TRIES = 5
# A code opened from an unpaired browser (headless) that died of wrong tries
# keeps the next one shut this long: guessing stays slow.
REQUEST_LOCKOUT_S = 3600.0
# What a paired token is: the operator's, an agent's, or a hub's (a gateway's
# only: it reads the gateway, and switches its mode with SWITCH_MODES).
OPERATOR = "operator"
AGENT = "agent"
HUB = "hub"
ROLES = (OPERATOR, AGENT)
SWITCH_MODES = "switch_modes"
# A hub pairing that may press the agent's Stop and nothing else of the acts:
# this computer's own Agent Server following the app
# (`fibsem.gateway.agent_link`).
STOP_AGENT = "stop_agent"


class PairingRefused(Exception):
    """A pairing that failed: closed, expired, wrong or too many tries."""

    def __init__(self, error_type: str, message: str):
        super().__init__(message)
        self.error_type = error_type


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class PairedComputer:
    """One paired computer: its id, the name it gave, when it paired, and
    whether it is the operator or an agent."""

    id: str
    name: str
    paired_at: float
    token_hash: str
    role: str = OPERATOR
    # The browser's own id, kept in its storage: pairing it again replaces this
    # row. Never shown, so only that browser can name it.
    browser: str = ""
    grants: Tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "paired_at": self.paired_at,
            "role": self.role,
            "grants": list(self.grants),
        }


class PairedTokens:
    """The paired computers' tokens, hashed, kept in a file (``0600``). The
    App Server and the gateway on one PC share the file, so each reads it
    again when the other has changed it."""

    def __init__(self, path: Optional[Path] = None):
        self._path = Path(path) if path is not None else PAIRED_FILE
        self._lock = threading.Lock()
        try:
            self._raw = self._read()
        except OSError:
            logger.warning("Paired computers file %s unreadable", self._path)
            self._raw = None
        self._computers: Dict[str, PairedComputer] = self._parse(self._raw)
        # When each paired computer's token last made a call here, by id: in
        # memory only, so "connected now" can be told from "paired".
        self._seen: Dict[str, float] = {}

    def _read(self) -> Optional[bytes]:
        """The file's bytes, or None when there is no file."""
        try:
            return self._path.read_bytes()
        except FileNotFoundError:
            return None

    def _fresh(self) -> None:
        """Read the file again if another process changed it (under the lock).
        Its bytes are compared, not its time and size: two writes within one
        clock tick can leave both the same. A read that fails (the other
        process moving its write into place, on Windows) keeps what we have."""
        try:
            raw = self._read()
        except OSError:
            return
        if raw != self._raw:
            self._raw = raw
            self._computers = self._parse(raw)

    def _parse(self, raw: Optional[bytes]) -> Dict[str, PairedComputer]:
        if raw is None:
            return {}
        try:
            rows = json.loads(raw).get("computers", [])
            return {
                row["id"]: PairedComputer(
                    **{**row, "grants": tuple(row.get("grants", ()))}
                )
                for row in rows
            }
        except (ValueError, TypeError, KeyError, AttributeError):
            logger.warning(
                "Paired computers file %s unreadable; none paired", self._path
            )
            return {}

    def _save(self) -> None:
        """Write the file whole, then move it into place, so a reader in the
        other process never sees half of it."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        raw = json.dumps(
            {"computers": [asdict(c) for c in self._computers.values()]}, indent=2
        ).encode("utf-8")
        partial = self._path.with_name(f"{self._path.name}.{secrets.token_hex(4)}")
        fd = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
        for attempt in range(REPLACE_TRIES):
            try:
                os.replace(partial, self._path)
                break
            except PermissionError:
                # Windows: the other process is reading it this instant.
                if attempt == REPLACE_TRIES - 1:
                    partial.unlink(missing_ok=True)
                    raise
                time.sleep(REPLACE_WAIT_S)
        self._raw = raw

    def add(
        self,
        name: str,
        role: str = OPERATOR,
        browser: str = "",
        grants: Tuple[str, ...] = (),
    ) -> "tuple[PairedComputer, str]":
        """Pair a computer named *name* as *role*: its record and its token,
        which is shown once and kept only hashed here. A *browser* paired
        before is paired afresh: its old row and token go. One agent per
        microscope: a new agent replaces the one paired before."""
        token = secrets.token_urlsafe(32)
        computer = PairedComputer(
            id=secrets.token_hex(4),
            name=name,
            paired_at=time.time(),
            token_hash=_hash(token),
            role=role,
            browser=browser,
            grants=tuple(grants),
        )
        with self._lock:
            self._fresh()
            for old in [
                c
                for c in self._computers.values()
                if (browser and c.browser == browser)
                or (role == AGENT and c.role == AGENT)
            ]:
                del self._computers[old.id]
            self._computers[computer.id] = computer
            self._save()
        return computer, token

    def remove(self, computer_id: str) -> bool:
        """Unpair one computer: its token stops working at once."""
        with self._lock:
            self._fresh()
            if self._computers.pop(computer_id, None) is None:
                return False
            self._save()
        return True

    def set_grants(
        self, computer_id: str, grants: Tuple[str, ...]
    ) -> Optional[PairedComputer]:
        """Replace one computer's grants; None when no computer has that id."""
        with self._lock:
            self._fresh()
            computer = self._computers.get(computer_id)
            if computer is None:
                return None
            computer = replace(computer, grants=tuple(grants))
            self._computers[computer_id] = computer
            self._save()
        return computer

    def match(self, token: Optional[str]) -> Optional[PairedComputer]:
        """The paired computer whose token this is, or None."""
        if not token:
            return None
        hashed = _hash(token)
        with self._lock:
            self._fresh()
            computers = list(self._computers.values())
        for computer in computers:
            if hmac.compare_digest(hashed, computer.token_hash):
                self._seen[computer.id] = time.time()
                return computer
        return None

    def seen(self, computer_id: str) -> Optional[float]:
        """When that computer's token last made a call to this process."""
        return self._seen.get(computer_id)

    def computers(self) -> List[PairedComputer]:
        with self._lock:
            self._fresh()
        return sorted(self._computers.values(), key=lambda c: c.paired_at)

    def agent(self) -> Optional[PairedComputer]:
        """The paired agent, which a new one replaces, or None."""
        return next((c for c in self.computers() if c.role == AGENT), None)


class Pairing:
    """Whether pairing is open, and its code, tries and expiry.

    ``on_change`` listeners are called with the state after each change (open,
    close, a pairing, a code that died), from whichever thread made it."""

    def __init__(
        self,
        tokens: PairedTokens,
        ttl_s: float = CODE_TTL_S,
        clock: Callable[[], float] = time.monotonic,
        roles: Tuple[str, ...] = ROLES,
    ):
        self.tokens = tokens
        self.roles = roles
        self._ttl_s = ttl_s
        self._clock = clock
        self._lock = threading.Lock()
        self._code: Optional[str] = None
        self._role = OPERATOR
        self._grants: Tuple[str, ...] = ()
        self._expires = 0.0
        self._tries = 0
        self._requested = False
        self._locked_until = 0.0
        self._listeners: List[Callable[[dict], None]] = []
        # Where the server shows a code an unpaired browser asked for (the
        # headless server's terminal); None means browsers can't ask.
        self.announce: Optional[Callable[[str], None]] = None

    def on_change(self, callback: Callable[[dict], None]) -> None:
        self._listeners.append(callback)

    def _changed(self) -> None:
        state = self.state()
        for callback in list(self._listeners):
            try:
                callback(state)
            except Exception:  # noqa: BLE001 - a listener never blocks pairing
                logger.exception("Pairing listener failed")

    def _live(self) -> bool:
        if self._code is not None and self._clock() >= self._expires:
            self._code = None
        return self._code is not None

    def open(self, role: str = OPERATOR, grants: Tuple[str, ...] = ()) -> str:
        """Open pairing with a new code for *role*, the computer getting
        *grants*; one already open is replaced."""
        if role not in self.roles:
            raise ValueError(f"No pairing role {role!r}")
        return self._open(requested=False, role=role, grants=tuple(grants))

    def _open(
        self, requested: bool, role: str = OPERATOR, grants: Tuple[str, ...] = ()
    ) -> str:
        with self._lock:
            self._code = f"{secrets.randbelow(10**CODE_DIGITS):0{CODE_DIGITS}d}"
            self._role = role
            self._grants = grants
            self._expires = self._clock() + self._ttl_s
            self._tries = 0
            self._requested = requested
            code = self._code
        self._changed()
        return code

    def request(self) -> bool:
        """Open pairing for an unpaired browser that asks (headless): its code
        is shown only by ``announce``, where the server runs. Never replaces an
        open code, and stays shut for a while after a requested code died of
        wrong tries. Whether a new code was opened."""
        announce = self.announce
        if announce is None:
            return False
        with self._lock:
            if self._live() or self._clock() < self._locked_until:
                return False
        announce(self._open(requested=True))
        return True

    def close(self) -> None:
        with self._lock:
            was_open = self._code is not None
            self._code = None
        if was_open:
            self._changed()

    def state(self) -> dict:
        """``{"open", "role", "grants", "code", "expires_in_s"}``; the code
        only while open."""
        with self._lock:
            live = self._live()
            return {
                "open": live,
                "role": self._role if live else None,
                "grants": list(self._grants) if live else [],
                "code": self._code if live else None,
                "expires_in_s": max(0.0, self._expires - self._clock())
                if live
                else 0.0,
            }

    def pair(
        self, code: str, name: str, browser: str = ""
    ) -> "tuple[PairedComputer, str]":
        """Pair a computer with *code*, or raise `PairingRefused`. A right code
        closes pairing: one code pairs one computer. *browser* is the browser's
        own id, when it gives one (`PairedTokens.add`)."""
        name = " ".join(str(name or "").split())[:80] or "computer"
        with self._lock:
            if not self._live():
                raise PairingRefused(
                    "pairing_closed",
                    "Pairing isn't open: open it at the microscope PC and try "
                    "the new code.",
                )
            if not hmac.compare_digest(
                str(code).strip().encode("utf-8"),
                # Live just above, so there is a code.
                cast(str, self._code).encode("utf-8"),
            ):
                self._tries += 1
                if self._tries < MAX_TRIES:
                    raise PairingRefused("wrong_code", "That code is wrong.")
                self._code = None
                if self._requested:
                    self._locked_until = self._clock() + REQUEST_LOCKOUT_S
                died = True
            else:
                self._code = None
                role = self._role
                grants = self._grants
                died = False
        if died:
            logger.warning("Pairing closed after %d wrong codes", MAX_TRIES)
            self._changed()
            raise PairingRefused(
                "pairing_closed",
                "Too many wrong codes: pairing closed. Open it again at the "
                "microscope PC.",
            )
        browser = str(browser or "")[:64]
        paired = self.tokens.add(name, role, browser, grants)
        logger.info("Paired %s as %s", paired[0].name, role)
        self._changed()
        return paired
