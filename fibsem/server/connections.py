"""A local agent asks to connect, and the operator allows or denies it.

The discovery file (`fibsem.api.discovery`) carries a connect token, not an
agent's. It reaches ``POST /connect`` and nothing else, so a program on the PC
that reads the file can only ask. The ask waits on the operator's card (the
gateway's page, and the web app's Agent page through it). **Allow** pairs it as an agent
(`PairedTokens.add`), listed with Unpair like a computer paired with a code;
the asking program gets the token and keeps it (`fibsem.client.pairing`), so
later connections don't ask. **Deny** refuses it, and the next ask waits a
minute.

One ask at a time: every program asking with the connect token joins it (an
agent's MCP server and its ``fibsem-mcp watch`` are one card), and all of them get
the token an Allow mints.

With **Always allow agents logged in to this PC** on
(``install.app_server.allow_local_agents``), an ask that reaches the server from this
PC's loopback address is allowed at once, as if the operator had clicked Allow:
anyone who can log in to the PC, over SSH too; never over an agent in use
(``in_use``): one agent per instrument, and only the operator replaces it.
The ask's ``origin`` ("this PC", "<address> over SSH") is what the client says,
shown on the card only.
"""

from __future__ import annotations

import logging
import secrets
import threading
import time
from dataclasses import dataclass
from typing import Callable, List, Optional, cast

from fibsem.codec import encode
from fibsem.server.pairing import AGENT, PairedComputer, PairedTokens

logger = logging.getLogger(__name__)

__all__ = ["ASK_WAIT_S", "LOCAL", "ConnectAsk", "Connections"]

# How long one POST /connect waits for the operator; the asker asks again.
ASK_WAIT_S = 25.0
# How long after an Allow the token is handed to whoever asks with the connect
# token: the agent's other programs, asking at the same time.
HAND_S = 120.0
# How long after a Deny the next ask is refused, so a looping client can't
# keep the card up.
DENIED_S = 60.0
_FIELD_LIMIT = 80
# Where an ask on the PC itself comes from; over SSH it names the address.
LOCAL = "this PC"
# A client that names itself nothing.
_NO_CLIENT = "an agent"


def _clean(value: object, default: str) -> str:
    return " ".join(str(value or "").split())[:_FIELD_LIMIT] or default


@dataclass(frozen=True)
class ConnectAsk:
    """One ask to connect: the client as it names itself, where it connects
    from (this PC, or an address over SSH) and the PC user it runs as."""

    id: str
    client: str
    origin: str
    user: str
    asked_at: float

    @property
    def name(self) -> str:
        """What the paired list calls it: "claude-code on this PC"."""
        who = self.client if self.client == _NO_CLIENT else self.client.split()[0]
        return f"{who} on {self.origin}"

    def to_dict(self) -> dict:
        return {**encode(self), "name": self.name}


@dataclass(frozen=True)
class _Decided:
    ask_id: str
    until: float
    token: Optional[str] = None
    computer: Optional[PairedComputer] = None
    reason: str = ""


class Connections:
    """The ask waiting for the operator, and how the last one ended.

    ``on_change`` listeners are called after an ask arrives or is decided,
    from whichever thread did it; ``on_allowed_always`` ones with the computer
    an ask from this PC was paired as while always allowing, and the name of
    the agent it replaced, if one."""

    def __init__(
        self,
        tokens: PairedTokens,
        clock: Callable[[], float] = time.monotonic,
        always_allow: bool = False,
        save_always_allow: Optional[Callable[[bool], None]] = None,
    ):
        self.tokens = tokens
        self._clock = clock
        self.always_allow = always_allow
        self._save_always_allow = save_always_allow
        self._allowed_always: List[Callable[[PairedComputer, Optional[str]], None]] = []
        self._changed_cond = threading.Condition()
        self._ask: Optional[ConnectAsk] = None
        self._allowed: Optional[_Decided] = None
        self._denied: Optional[_Decided] = None
        self._listeners: List[Callable[[], None]] = []
        # The agent holding this instrument's one slot and in use (its name),
        # or None: always allowing never replaces it, the operator's card does.
        self.in_use: Callable[[], Optional[str]] = lambda: None

    def on_change(self, callback: Callable[[], None]) -> Callable[[], None]:
        """Follow asks and decisions; returns the unsubscribe."""
        self._listeners.append(callback)
        return lambda: self._listeners.remove(callback)

    def on_allowed_always(
        self, callback: Callable[[PairedComputer, Optional[str]], None]
    ) -> Callable[[], None]:
        """Follow asks allowed by the setting, not a click; returns the
        unsubscribe."""
        self._allowed_always.append(callback)
        return lambda: self._allowed_always.remove(callback)

    def set_always_allow(self, on: bool) -> None:
        """Allow asks from this PC at once, or put them to the operator again;
        saved for the next launch."""
        self.always_allow = bool(on)
        if self._save_always_allow is not None:
            self._save_always_allow(self.always_allow)
        self._changed()

    def _changed(self) -> None:
        for callback in list(self._listeners):
            try:
                callback()
            except Exception:  # noqa: BLE001 - a listener never blocks an ask
                logger.exception("Connections listener failed")

    def asking(self) -> List[ConnectAsk]:
        """The ask waiting for the operator: none or one."""
        with self._changed_cond:
            return [self._ask] if self._ask is not None else []

    def ask(
        self,
        client: str,
        origin: str,
        user: str,
        wait_s: float = ASK_WAIT_S,
        loopback: bool = False,
    ) -> dict:
        """Ask to connect, or join the ask already waiting, and wait up to
        *wait_s* for the operator; *loopback* when the request came from this
        PC's loopback address, which always allowing allows at once. ``{"state": "allowed", "token", "name"}``,
        ``{"state": "denied", "message", "retry_in_s"}`` or ``{"state":
        "waiting", "id"}``, when the asker asks again. An agent in use is
        never replaced by always allowing: the ask waits for the operator."""
        # Read before the lock: it may ask the App Server when it last heard.
        busy = self.in_use() if self.always_allow and loopback else None
        with self._changed_cond:
            answered = self._answer()
            if answered is not None:
                return answered
            new = self._ask is None
            if new:
                self._ask = ConnectAsk(
                    id=secrets.token_hex(4),
                    client=_clean(client, _NO_CLIENT),
                    origin=_clean(origin, LOCAL),
                    user=_clean(user, "unknown"),
                    asked_at=time.time(),
                )
            # Made just above when there was none.
            ask_id = cast(ConnectAsk, self._ask).id
            always = self.always_allow and loopback and busy is None
        if always:
            replaced = self.tokens.agent()
            try:
                computer = self.allow(ask_id)
            except LookupError:  # another asker of the same ask allowed it
                computer = None
            for callback in list(self._allowed_always) if computer else []:
                try:
                    # The loop runs only with a computer.
                    callback(
                        cast(PairedComputer, computer),
                        replaced.name if replaced else None,
                    )
                except Exception:  # noqa: BLE001 - a listener never blocks an ask
                    logger.exception("Connections listener failed")
            with self._changed_cond:
                return self._answer() or {"state": "waiting", "id": ask_id}
        if new:
            self._changed()
        with self._changed_cond:
            self._changed_cond.wait_for(
                lambda: self._ask is None or self._ask.id != ask_id,
                timeout=max(0.0, wait_s),
            )
            answered = self._answer()
        return answered or {"state": "waiting", "id": ask_id}

    def _answer(self) -> Optional[dict]:
        now = self._clock()
        allowed, denied = self._allowed, self._denied
        # An agent unpaired since its Allow asks afresh.
        if (
            allowed is not None
            and now < allowed.until
            and self.tokens.match(allowed.token) is not None
        ):
            return {
                "state": "allowed",
                "token": allowed.token,
                # An allowed ask always names its computer.
                "name": cast(PairedComputer, allowed.computer).name,
            }
        if denied is not None and now < denied.until:
            message = "The operator denied this agent."
            if denied.reason:
                message += f" Their reason: {denied.reason}"
            return {
                "state": "denied",
                "message": f"{message} Ask again in a minute.",
                "retry_in_s": round(denied.until - now),
            }
        return None

    def _take(self, ask_id: str) -> ConnectAsk:
        if self._ask is None or self._ask.id != ask_id:
            raise LookupError("No agent is asking to connect with that id.")
        ask, self._ask = self._ask, None
        return ask

    def allow(self, ask_id: str) -> PairedComputer:
        """Pair the asking agent: a token of its own, listed with Unpair, and
        handed to it. Raises ``LookupError`` when nothing asks with that id."""
        with self._changed_cond:
            ask = self._take(ask_id)
            computer, token = self.tokens.add(ask.name, AGENT)
            self._allowed = _Decided(
                ask_id, self._clock() + HAND_S, token=token, computer=computer
            )
            self._denied = None
            self._changed_cond.notify_all()
        self._changed()
        return computer

    def deny(self, ask_id: str, reason: str = "") -> ConnectAsk:
        """Refuse the asking agent, with the operator's reason; the next ask
        waits a minute. Raises ``LookupError`` when nothing asks with that id."""
        with self._changed_cond:
            ask = self._take(ask_id)
            self._denied = _Decided(
                ask_id, self._clock() + DENIED_S, reason=reason.strip()
            )
            self._allowed = None
            self._changed_cond.notify_all()
        self._changed()
        return ask
