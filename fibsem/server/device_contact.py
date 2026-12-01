"""A Device Server's side of its link with the App Server that uses its devices.

The App Server calls ``POST /contact`` every couple of seconds
(`fibsem.drivers.remote.link.HaltLink`), saying whether it is in a Safety Halt.
That one call does three things:

- **A halt on the App Server becomes a halt here.** Every device and service of this
  computer shares one Safety Halt. While the App Server is halted they refuse
  writes and commands from anyone, and what was running is stopped. The halt is
  kept for the caller that sent it, known by the token it was paired with: only
  that computer's call lifts it, so another paired computer saying it is not
  halted changes nothing. A halt set on this computer comes first: when it is
  cleared while a caller is still halted, that caller's halt is applied at once.
- **A halt set here is told to the App Server**, in the answer, so it halts the
  rest of the instrument. It is cleared here, by the command that clears it.
- **Lost contact is noticed.** Once an App Server has called, a part marked
  ``stop_on_lost_contact`` has its running work stopped when none has called
  for ``server.contact_timeout_s`` (60 s unless the file says otherwise). No halt
  is set for that: when the App Server is back, work can start again.

It is software, and only as good as each part's own ``stop``. It is not an
interlock.
"""

import logging
import threading
import time
from typing import Any, Callable, Dict, Iterable, Optional, Tuple

from fastapi import APIRouter, Body, Request

from fibsem.devices.core import SafetyHalt, safety_action, share_safety_halt

logger = logging.getLogger(__name__)

CONTACT_TIMEOUT_S = 60.0
"""How long without the App Server before work marked for it is stopped."""

STOPS = ("stop", "cancel", "stop_live")
"""The commands that stop a part's running work, each called when it has one."""

CHECK_EVERY_S = 1.0

LIFTS = (
    "Clear it there; if that computer is not coming back, restart this Device Server."
)
"""Added to the reason of a halt that came over the link, for the operator here."""


def linked_reason(halt: str, name: str = "") -> str:
    """The reason shown here for *halt* on the App Server of the computer paired
    as *name*."""
    where = f"the App Server on {name}" if name else "the App Server"
    return f"{halt} (on {where}). {LIFTS}"


class Contact:
    """The one Safety Halt of this computer's *parts* (its devices and services),
    and when the App Server was last heard from."""

    def __init__(
        self,
        parts: Iterable[Any],
        timeout: float = CONTACT_TIMEOUT_S,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.parts = list(parts)
        self.timeout = float(timeout)
        # The halt they already share, else one made for them all.
        halts = {id(part.safety_halt): part.safety_halt for part in self.parts}
        self.halt = next(iter(halts.values())) if len(halts) == 1 else SafetyHalt()
        for part in self.parts:
            share_safety_halt(part, self.halt)
        self.lost: Optional[str] = None
        """What was stopped the last time contact was lost, for /health; None
        once the App Server is back."""
        self._clock = clock
        self._guard = threading.RLock()  # a halt's listener may read this back
        # The halt set on this computer, as (reason, clear command), kept apart from
        # the callers' by who set it: `_changed` hears every change `_settle` did
        # not make.
        self._local: Optional[Tuple[str, str]] = None
        if self.halt.reason is not None:
            self._local = (self.halt.reason, self.halt.clear_command)
        self._applying: Optional[int] = None  # the thread `_settle` is setting on
        # The halt each caller is in, as the text shown here, by the caller's id.
        self._callers: Dict[str, str] = {}
        self._last: Optional[float] = None
        self._stopped: set = set()
        self._closing = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.halt.changed.connect(self._changed)

    # -- the halt -------------------------------------------------------------------

    @property
    def halted(self) -> Optional[str]:
        """Why this computer is halted, or None."""
        return self.halt.reason

    @property
    def own_halt(self) -> Optional[str]:
        """The reason of a halt set on this computer; None for one that came over
        the link, or none at all."""
        local = self._local
        return local[0] if local else None

    def _changed(self, reason: Optional[str]) -> None:
        """The halt was set or cleared by something on this computer: that is its
        own halt now, or the end of it. A caller still halted is applied again at
        once, on this thread, so clearing a halt here never leaves this computer
        running while the App Server is halted."""
        if self._applying == threading.get_ident():
            return  # `_settle`'s own change
        with self._guard:
            if reason is None:
                self._local = None
            else:
                same = self.halt.reason == reason
                self._local = (reason, self.halt.clear_command if same else "")
            self._settle()

    def _settle(self) -> bool:
        """Make the halt what it should be, under the lock: this computer's own,
        else the first halted caller's, else none. True when it went from no halt
        to a caller's, which is when running work is stopped."""
        if self._local is not None:
            text, clear = self._local
        else:
            text, clear = next(iter(self._callers.values()), None), ""
        was = self.halt.reason
        self._applying = threading.get_ident()
        try:
            if text is None:
                self.halt.clear()
            else:
                self.halt.set(text, clear)
        finally:
            self._applying = None
        return was is None and text is not None and self._local is None

    def heard(
        self, halt: Optional[str], caller: str = "", name: str = ""
    ) -> Dict[str, Any]:
        """The App Server called, in a Safety Halt for *halt* or in none. Answers
        this computer's own halt, for it to take on.

        *caller* is who called (`caller_of`: the paired computer's id, or empty for
        this computer's own token) and *name* the name it paired with. A halt
        stands until the caller that sent it says it is over. One whose caller
        never calls again stands until this server is restarted: a computer going
        away does not make the instrument safe."""
        # The halt is set and lifted under the lock too, so two calls arriving
        # together can't leave one's halt standing after the other lifted it.
        with self._guard:
            self._last = self._clock()
            self._stopped.clear()
            self.lost = None
            if halt:
                self._callers[caller] = linked_reason(halt, name)
            else:
                self._callers.pop(caller, None)
            newly = self._settle()
            local = self._local
        if newly:
            self.stop_running(self.parts, f"Safety Halt on the App Server: {halt}")
        return {
            "halt": local[0] if local else None,
            "clear_command": local[1] if local else "",
            "timeout_s": self.timeout,
        }

    # -- lost contact -----------------------------------------------------------------

    def limit(self, part: Any) -> Optional[float]:
        """Seconds without the App Server before *part*'s work is stopped, or None
        when it carries on."""
        policy = getattr(part, "stop_on_lost_contact", False)
        if policy is False or policy is None:
            return None
        if policy is True:
            return self.timeout
        return min(float(policy), self.timeout)

    def check(self) -> None:
        """Stop the work of each part whose time without the App Server is up.
        Nothing happens before a first call: a Device Server used on its own has
        no App Server to lose."""
        with self._guard:
            if self._last is None:
                return
            silent = self._clock() - self._last
            due = []
            for part in self.parts:
                limit = self.limit(part)
                if limit is None or silent <= limit or part.name in self._stopped:
                    continue
                self._stopped.add(part.name)
                due.append(part)
            if due:
                names = ", ".join(sorted(part.name for part in due))
                self.lost = (
                    f"No contact with the App Server for {silent:.0f} s: "
                    f"stopped {names}"
                )
        if due:
            logger.warning(self.lost)
            self.stop_running(due, "contact with the App Server was lost")

    def stop_running(self, parts: Iterable[Any], why: str) -> None:
        """Call each part's stop commands, each on a thread of its own so one that
        hangs holds up neither the rest nor the caller. A failure is logged."""

        def stop(part: Any, name: str) -> None:
            try:
                with safety_action():
                    getattr(part, name)()
            except Exception as error:  # noqa: BLE001 - the others still stop
                logger.error(f"{part.name}.{name} ({why}): {error}")

        for part in parts:
            for name in STOPS:
                if name in getattr(part, "commands", {}):
                    threading.Thread(
                        target=stop, args=(part, name), daemon=True
                    ).start()

    # -- the watch --------------------------------------------------------------------

    def start(self) -> "Contact":
        """Watch for lost contact on a thread of its own, once."""
        if self._thread is None:
            self._thread = threading.Thread(target=self._watch, daemon=True)
            self._thread.start()
        return self

    def close(self) -> None:
        self._closing.set()
        try:
            self.halt.changed.disconnect(self._changed)
        except Exception:  # noqa: BLE001 - gone already
            pass

    def _watch(self) -> None:
        while not self._closing.wait(CHECK_EVERY_S):
            try:
                self.check()
            except Exception:  # noqa: BLE001 - the watch must outlive one bad check
                logger.exception("the lost-contact check failed")


def contact_timeout(settings: Any) -> float:
    """``server.contact_timeout_s`` of a Device Server's file, else the default."""
    server = (settings or {}).get("server") or {}
    stated = server.get("contact_timeout_s")
    if stated is None:
        return CONTACT_TIMEOUT_S
    timeout = float(stated)
    if timeout <= 0:
        raise ValueError("server.contact_timeout_s must be more than 0 seconds")
    return timeout


def caller_of(request: Request) -> Tuple[str, str]:
    """Who makes *request*, as (id, name): the paired computer whose token it
    carries, or two empty strings for this computer's own token. The route is
    behind the token check already, so this only tells valid callers apart; it
    reads the pairing and changes nothing."""
    header = request.headers.get("Authorization") or ""
    token = header[len("Bearer ") :] if header.startswith("Bearer ") else None
    pairing = getattr(request.app.state.auth, "pairing", None)
    computer = pairing.tokens.match(token) if pairing is not None else None
    return ("", "") if computer is None else (computer.id, computer.name)


def build_contact_router(contact: Contact) -> APIRouter:
    router = APIRouter()

    @router.post("/contact")
    def heard(
        request: Request, body: Dict[str, Any] = Body(default={})
    ) -> Dict[str, Any]:
        """The App Server's call: ``{"halt": reason or null}``. Answers this
        computer's own halt (``halt``, ``clear_command``) and ``timeout_s``."""
        halt = body.get("halt")
        return contact.heard(str(halt) if halt else None, *caller_of(request))

    return router
