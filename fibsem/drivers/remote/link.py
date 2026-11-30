"""The App Server's side of its link with a Device Server it uses.

Every couple of seconds it tells the Device Server whether this instrument is in a
Safety Halt, and hears whether the Device Server is in one of its own
(``POST /contact``, `fibsem.server.device_contact`):

- this instrument's halt is sent, so the Device Server halts and stops its work;
- a halt set on the Device Server is taken on here, so the whole instrument
  halts, and lifted here once it is cleared there;
- the calls themselves are how the Device Server knows the App Server is there.

A change of this instrument's halt is sent as it is made, on the thread that made
it, so once a halt is set or cleared here the Device Server has been told (or could
not be reached within `CHANGE_TIMEOUT_S`). A call that fails is tried again at the
next: after a dropped connection the two sides compare and catch up.
"""

import logging
import threading
from typing import Any, Optional

from fibsem.devices.core import SafetyHalt

logger = logging.getLogger(__name__)

CONTACT_EVERY_S = 2.0
"""Seconds between calls: how soon a halt set on the Device Server is seen here."""

CONTACT_TIMEOUT_S = 5.0

CHANGE_TIMEOUT_S = 2.0
"""How long setting or clearing a halt here waits for a Device Server to hear it."""


class HaltLink:
    """Keeps *halt* (this instrument's) and the Device Server behind *client* in
    step. *where* names that server in the reason of a halt taken from it."""

    def __init__(
        self,
        client: Any,
        halt: SafetyHalt,
        where: str,
        every: float = CONTACT_EVERY_S,
    ):
        self.client, self.halt, self.where, self.every = client, halt, where, every
        self.taken: Optional[str] = None
        """The reason this link set on the instrument's halt, while it stands."""
        self.in_contact = False
        self.supported: Optional[bool] = None
        """Whether the Device Server has ``/contact``; None until it has answered."""
        self._wake = threading.Event()
        self._calling = threading.RLock()  # one call at a time
        self._caller: Optional[int] = None
        self._closing = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> "HaltLink":
        if self._thread is None:
            self.halt.changed.connect(self._changed)
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self

    def close(self) -> None:
        """Stop calling. A halt taken from the Device Server is left standing: the
        instrument does not become safe because the link was closed."""
        self._closing.set()
        self._wake.set()
        try:
            self.halt.changed.disconnect(self._changed)
        except Exception:  # noqa: BLE001 - never connected, or gone already
            pass

    def _changed(self, _reason: Optional[str]) -> None:
        # A change this link made itself, while taking on the Device Server's
        # halt, is sent at the next call.
        if self.supported and self._caller != threading.get_ident():
            try:
                self.contact(CHANGE_TIMEOUT_S)
                return
            except Exception as error:  # noqa: BLE001 - the loop tries again
                logger.warning(
                    f"{self.where}: could not send the halt's change: {error}"
                )
        self._wake.set()

    def check(self) -> bool:
        """Whether the Device Server can be linked, from its /health: one too old
        to have ``/contact`` is left as it was, and its log line says so."""
        health = self.client.health()
        self.supported = isinstance(health, dict) and "halted" in health
        if not self.supported:
            logger.warning(
                f"{self.where}: this Device Server is too old to link its Safety "
                "Halt with this instrument's. A halt here refuses new calls to it, "
                "but does not stop what it is running. Update fibsem on that computer."
            )
        return self.supported

    def _run(self) -> None:
        while not self._closing.is_set():
            self._wake.clear()
            try:
                # Asked until it answers: a Device Server may come up after this.
                if self.supported is None:
                    self.check()
                if not self.supported:
                    return
                self.contact()
            except Exception as error:  # noqa: BLE001 - tried again at the next
                if self.in_contact:
                    logger.warning(f"{self.where}: lost contact: {error}")
                self.in_contact = False
            self._wake.wait(self.every)

    def contact(self, timeout: float = CONTACT_TIMEOUT_S) -> None:
        """One call: send this instrument's halt, and take on or lift the Device
        Server's own."""
        with self._calling:
            self._caller = threading.get_ident()
            try:
                self._contact(timeout)
            finally:
                self._caller = None

    def _contact(self, timeout: float) -> None:
        reason = self.halt.reason
        # Never send the Device Server its own halt back as this instrument's.
        ours = None if reason == self.taken else reason
        answer = self.client.request("POST", "contact", timeout, json={"halt": ours})
        if not self.in_contact:
            logger.info(f"{self.where}: in contact, Safety Halt linked")
        self.in_contact = True
        theirs = answer.get("halt")
        if theirs:
            text = f"{theirs} (on the Device Server at {self.where})"
            # This instrument's own halt stands as it is: both are halted already.
            if self.halt.reason in (None, self.taken):
                self.taken = text
                self.halt.set(text, answer.get("clear_command") or "")
        elif self.taken is not None:
            taken, self.taken = self.taken, None
            if self.halt.reason == taken:
                self.halt.clear()


def link_halt(client: Any, microscope: Any, where: str) -> Optional[HaltLink]:
    """Start the link for *microscope*'s Safety Halt with the Device Server behind
    *client*, or None with no microscope: there is no instrument halt to link."""
    halt = getattr(getattr(microscope, "resources", None), "safety_halt", None)
    if halt is None:
        return None
    return HaltLink(client, halt, where).start()
