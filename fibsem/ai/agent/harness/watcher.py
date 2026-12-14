"""The ``fibsem-mcp watch`` process the harness runs, and what it puts on the queue."""

import threading
from dataclasses import dataclass
from typing import Callable, Dict, Optional

from fibsem.ai.agent import (
    wake_lines,
)
from fibsem.ai.agent import watch as watch_mod
from fibsem.ai.agent.harness.prompts import defaults
from fibsem.ai.agent.harness.settings import log
from fibsem.api.discovery import check_api, code_mismatch


@dataclass
class TurnEnd:
    """How one turn ended: the SDK's result subtype and what it reported."""

    subtype: str = "success"
    cost_usd: Optional[float] = None
    session_id: Optional[str] = None
    # Why the model did not answer (the SDK's AssistantMessage.error), if so.
    error: Optional[str] = None
    # The turn's tokens ({input, output, cache_read, cache_write}).
    tokens: Optional[Dict[str, int]] = None
    # How full the context is: {used, window, compact_at}, in tokens.
    context: Optional[Dict[str, int]] = None
    # Why the model stopped (the SDK's ResultMessage.stop_reason): "refusal"
    # when a safety check declined the turn.
    stop_reason: Optional[str] = None


class _Stopped(Exception):
    """The harness is stopping: raised inside ``watch()`` to end it."""


class _Seeded:
    """The watch has read where the event stream stands: from here on, no
    line is missed."""


@dataclass
class _WatchEnded:
    code: int


@dataclass
class _Cursor:
    """The id of the newest event the watch has read: its lines came before
    this. Kept once the turn carrying them is over, so a resumed session
    watches from there (`watch.watch` ``after``)."""

    event_id: str


def _last_line(batch) -> bool:
    """Whether the watch said it is giving up (`watch.LAST_KINDS`)."""
    return bool(watch_mod.kinds(batch) & watch_mod.LAST_KINDS)


# how long stopping the watch waits for a poll in flight (s)
STOP_JOIN_S = 5.0


class _WatchClient:
    """The watch's client: it refuses another request once stopped."""

    def __init__(self, client, stopping: threading.Event) -> None:
        self._client = client
        self._stopping = stopping

    def request(self, method, path, *args, **kwargs):
        if self._stopping.is_set():
            raise _Stopped
        return self._client.request(method, path, *args, **kwargs)


class Watcher:
    """``watch()`` on a daemon thread. ``deliver`` gets each line, a
    ``_Seeded`` once the watch holds its place, and a ``_WatchEnded`` when it
    gives up."""

    def __init__(
        self,
        client,
        deliver: Callable[[object], None],
        poll_s: float = watch_mod.POLL_S,
        retry_s: Optional[float] = None,
        quiet_s: Optional[float] = None,
        after: Optional[str] = None,
        lines: Optional[wake_lines.Lines] = None,
    ) -> None:
        self._client = client
        self._deliver = deliver
        # The instrument kind's own lines (`wake_lines`); the FIB-SEM's for None.
        self._lines = lines
        # An event id to watch from, for a resumed session; None starts at the tail.
        self._after = after
        self._poll_s = poll_s
        self._retry_s = retry_s
        # A running workflow quiet this long wakes the agent, once.
        self._quiet_s = quiet_s or defaults().quiet_min * 60
        self._stopping = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name="fibsem-agent-watch", daemon=True
        )

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        """Ends the watch: closing its client ends a parked poll as well."""
        self._stopping.set()
        _close(self._client)
        # wait for a poll in flight to come back, so its connection is closed
        # with the client instead of left open after it
        if self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(STOP_JOIN_S)

    def _out(self, line: str) -> None:
        if self._stopping.is_set():
            raise _Stopped
        self._deliver(line)
        log.info("watch: %s", line)

    def _sleep(self, seconds: float) -> None:
        if self._retry_s is not None:
            seconds = min(seconds, self._retry_s)
        self._stopping.wait(seconds)

    def _run(self) -> None:
        client = _WatchClient(self._client, self._stopping)
        try:
            # The harness marks a message read when the turn carrying it starts.
            code = watch_mod.watch(
                client,
                out=self._out,
                sleep_fn=self._sleep,
                poll_s=self._poll_s,
                quiet_s=self._quiet_s,
                report_reads=False,
                on_seeded=lambda: self._deliver(_Seeded()),
                after=self._after,
                on_cursor=lambda event_id: self._deliver(_Cursor(event_id)),
                lines=self._lines,
            )
        except _Stopped:
            return
        except Exception:
            log.exception("The watcher failed")
            code = 1
        finally:
            _close(self._client)
        if not self._stopping.is_set():
            try:
                self._deliver(_WatchEnded(code))
            except _Stopped:
                pass


def _level_of(client) -> Optional[str]:
    """The agent level the App Server reports (``/capabilities``), or None."""
    try:
        response = client.request("GET", "/capabilities", timeout=10.0)
        level = response.json().get("level") if response.status_code == 200 else None
    except Exception:  # noqa: BLE001 - an unknown level takes the policy for none
        return None
    return level if isinstance(level, str) else None


def _close(client) -> None:
    """Close a client the harness is done with, and its pooled connections."""
    try:
        client.close()
    except Exception:
        log.debug("Closing a client failed.", exc_info=True)


def _reachable(client) -> bool:
    """Whether the App Server answers this client, at any level; a warning
    when it runs other fibsem code than fibsem-agent. Raises `ApiMismatch`
    when its routes are another version's."""
    try:
        response = client.request("GET", "/capabilities", timeout=10.0)
    except Exception:
        return False
    if response.status_code == 200:
        try:
            capabilities = response.json()
        except Exception:  # noqa: BLE001 - not an App Server's answer
            return False
        check_api(capabilities, "fibsem-agent")
        try:
            warning = code_mismatch(capabilities, "fibsem-agent")
        except Exception:  # noqa: BLE001 - a warning never costs the connection
            warning = None
        if warning:
            log.warning(warning)
    return response.status_code != 401 and response.status_code < 500
