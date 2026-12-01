"""The App Server's side of its link with a Device Server it uses.

Every couple of seconds it tells the Device Server whether this instrument is in a
Safety Halt, and hears whether the Device Server is in one of its own
(``POST /contact``, `fibsem.server.device_contact`):

- this instrument's halt is sent, so the Device Server halts and stops its work;
- a halt set on the Device Server is taken on here, so the whole instrument
  halts, and lifted here once it is cleared there;
- the calls themselves are how the Device Server knows the App Server is there.

Whose a halt is goes by who set it, never by its text: a change the link did not
make is this instrument's own. When this instrument's own halt is cleared while the
Device Server's still stands, the link applies that one again at once.

A change of this instrument's halt wakes the link, which sends it at once from its
own thread: setting a halt here never waits for a Device Server, so what stops this
instrument is not held up by one that isn't answering. A call that fails is tried
again at the next: after a dropped connection the two sides compare and catch up.
"""

import logging
import threading
from typing import Any, Optional

from fibsem.devices.core import SafetyHalt

logger = logging.getLogger(__name__)

CONTACT_EVERY_S = 2.0
"""Seconds between calls: how soon a halt set on the Device Server is seen here."""

CONTACT_TIMEOUT_S = 5.0

RECHECK_S = 60.0
"""Seconds between looks at a Device Server too old to link: it may be updated."""


class HaltLink:
    """Keeps *halt* (this instrument's) and the Device Server behind *client* in
    step. *where* names that server in the reason of a halt taken from it."""

    def __init__(
        self,
        client: Any,
        halt: SafetyHalt,
        where: str,
        every: float = CONTACT_EVERY_S,
        recheck: float = RECHECK_S,
    ):
        self.client, self.halt, self.where, self.every = client, halt, where, every
        self.recheck = recheck
        self.taken: Optional[str] = None
        """The Device Server's own halt as last heard, in the words shown here;
        None when it has none. It is this instrument's halt unless the instrument
        has one of its own."""
        self._clear = ""  # the command that clears `taken`, on the Device Server
        self._own: Optional[str] = halt.reason  # the halt this instrument set
        self._guard = threading.RLock()
        self._applying: Optional[int] = None  # the thread `_apply` is setting on
        self.in_contact = False
        self.supported: Optional[bool] = None
        """Whether the Device Server has ``/contact``; None until it has answered."""
        self._wake = threading.Event()
        self._closing = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.halt.changed.connect(self._changed)

    def start(self) -> "HaltLink":
        if self._thread is None:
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

    def _changed(self, reason: Optional[str]) -> None:
        # On the thread that set or cleared the halt. Nothing is sent from here:
        # the link is only woken.
        if self._applying == threading.get_ident():
            return  # the link's own change
        with self._guard:
            self._own = reason
            if reason is None and self.taken is not None:
                # Cleared here while the Device Server is still halted.
                self._apply(self.taken, self._clear)
        self._wake.set()

    def _apply(self, text: Optional[str], clear: str = "") -> None:
        """Set or lift the instrument's halt as the link's own change, under the
        lock."""
        self._applying = threading.get_ident()
        try:
            if text is None:
                self.halt.clear()
            else:
                self.halt.set(text, clear)
        finally:
            self._applying = None

    def check(self) -> bool:
        """Whether the Device Server can be linked, from its /health: one too old
        to have ``/contact`` is left as it was, and its log line says so."""
        health = self.client.health()
        was = self.supported
        self.supported = isinstance(health, dict) and "halted" in health
        if not self.supported and was is None:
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
                # One too old is asked again now and then: it may be updated.
                if not self.supported and not self.check():
                    self._closing.wait(self.recheck)
                    continue
                self.contact()
            except Exception as error:  # noqa: BLE001 - tried again at the next
                if self.in_contact:
                    logger.warning(f"{self.where}: lost contact: {error}")
                self.in_contact = False
            self._wake.wait(self.every)

    def contact(self) -> None:
        """One call: send this instrument's halt, and take on or lift the Device
        Server's own. Only the link's thread calls it."""
        # Only this instrument's own halt is sent, never the Device Server's back.
        ours = self._own
        answer = self.client.request(
            "POST", "contact", CONTACT_TIMEOUT_S, json={"halt": ours}
        )
        if not self.in_contact:
            logger.info(f"{self.where}: in contact, Safety Halt linked")
        self.in_contact = True
        theirs = answer.get("halt")
        with self._guard:
            if theirs:
                self.taken = f"{theirs} (on the Device Server at {self.where})"
                self._clear = answer.get("clear_command") or ""
                # This instrument's own halt stands as it is: both are halted.
                if self._own is None:
                    self._apply(self.taken, self._clear)
            elif self.taken is not None:
                self.taken, self._clear = None, ""
                if self._own is None:
                    self._apply(None)


def link_halt(client: Any, microscope: Any, where: str) -> Optional[HaltLink]:
    """Start the link for *microscope*'s Safety Halt with the Device Server behind
    *client*, or None with no microscope: there is no instrument halt to link."""
    halt = getattr(getattr(microscope, "resources", None), "safety_halt", None)
    if halt is None:
        return None
    return HaltLink(client, halt, where).start()
