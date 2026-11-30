"""A Device Server's side of its link with the App Server that uses its devices.

The App Server calls ``POST /contact`` every couple of seconds
(`fibsem.drivers.remote.link.HaltLink`), saying whether it is in a Safety Halt.
That one call does three things:

- **A halt on the App Server becomes a halt here.** Every device and service of this
  computer shares one Safety Halt. While the App Server is halted they refuse
  writes and commands from anyone, and what was running is stopped.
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
from typing import Any, Callable, Dict, Iterable, Optional

from fastapi import APIRouter, Body

from fibsem.devices.core import SafetyHalt, safety_action, share_safety_halt

logger = logging.getLogger(__name__)

CONTACT_TIMEOUT_S = 60.0
"""How long without the App Server before work marked for it is stopped."""

STOPS = ("stop", "cancel", "stop_live")
"""The commands that stop a part's running work, each called when it has one."""

CHECK_EVERY_S = 1.0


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
        self._from_link: Optional[str] = None  # the halt's text while it is the link's
        self._last: Optional[float] = None
        self._stopped: set = set()
        self._closing = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # -- the halt -------------------------------------------------------------------

    @property
    def halted(self) -> Optional[str]:
        """Why this computer is halted, or None."""
        return self.halt.reason

    @property
    def own_halt(self) -> Optional[str]:
        """The reason of a halt set on this computer; None for one that came over
        the link, or none at all."""
        reason = self.halt.reason
        return None if reason == self._from_link else reason

    def heard(self, halt: Optional[str]) -> Dict[str, Any]:
        """The App Server called, in a Safety Halt for *halt* or in none. Answers
        this computer's own halt, for it to take on."""
        # The halt is set and lifted under the lock too, so two calls arriving
        # together can't leave one's halt standing after the other lifted it.
        with self._guard:
            self._last = self._clock()
            self._stopped.clear()
            self.lost = None
            own = self.own_halt
            newly = False
            if halt and own is None:
                text = f"{halt} (on the App Server)"
                newly = self.halt.reason != text
                self._from_link = text
                if newly:
                    self.halt.set(text)
            elif not halt and own is None and self._from_link is not None:
                self._from_link = None
                self.halt.clear()
        if newly:
            self.stop_running(self.parts, f"Safety Halt on the App Server: {halt}")
        return {
            "halt": self.own_halt,
            "clear_command": self.halt.clear_command if self.own_halt else "",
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


def build_contact_router(contact: Contact) -> APIRouter:
    router = APIRouter()

    @router.post("/contact")
    def heard(body: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
        """The App Server's call: ``{"halt": reason or null}``. Answers this
        computer's own halt (``halt``, ``clear_command``) and ``timeout_s``."""
        halt = body.get("halt")
        return contact.heard(str(halt) if halt else None)

    return router
