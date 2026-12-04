"""Show the gateway at this computer: the "fibsemOS Gateway" desktop shortcut and
``fibsem-gateway open`` run it.

It starts the gateway when none runs, then brings the gateway's window to the
front. A gateway without a window opens its page in the browser instead, signed
in as the operator, as the window's Open page does. Nothing else starts: the
operator picks the microscope, the app and the agent in the window or on the page.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
import webbrowser
from typing import Any, Callable, Optional

from fibsem.api.operator_token import read_operator_token
from fibsem.gateway.gateway import read_gateway_file
from fibsem.gateway.main import call, start_gateway
from fibsem.tools.apps import GATEWAY
from fibsem.unreleased import refuse

logger = logging.getLogger(__name__)

__all__ = [
    "OpenFailed",
    "gateway_page",
    "open_gateway",
    "open_gateway_page",
    "open_page",
]

GATEWAY_WAIT_S = 60.0
# How long a gateway just started has to open its window.
WINDOW_WAIT_S = 15.0
POLL_S = 1.0


class OpenFailed(Exception):
    """Why the page didn't open, in words for the operator."""


def _answers(ask: Callable[..., Any]) -> bool:
    try:
        return ask("GET", "/gateway", timeout=10.0) is not None
    except (OSError, ValueError):
        return False


def gateway_page(
    page: str = "gateway",
    ask: Callable[..., Any] = call,
    start: Callable[[], None] = start_gateway,
    found: Callable[[], Optional[dict]] = read_gateway_file,
    token: Callable[[], Optional[str]] = read_operator_token,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> str:
    """The web app's *page* on the gateway (``gateway``, ``agent``,
    ``events``), signed in as the operator; the gateway started first when none
    runs. Raises `OpenFailed`."""
    if not _answers(ask):
        start()
        deadline = clock() + GATEWAY_WAIT_S
        while not _answers(ask):
            if clock() > deadline:
                raise OpenFailed(
                    "The gateway didn't start. Run `fibsem-gateway` in a terminal "
                    "to see why."
                )
            sleep(POLL_S)
    gateway = found()
    if gateway is None:
        raise OpenFailed("The gateway stopped.")
    return f"{gateway['url']}/ui/{page}#token={token() or ''}"


def show_window(
    ask: Callable[..., Any] = call,
    wait_s: float = 0.0,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    """Bring the gateway's window to the front, waiting up to *wait_s* for it
    to open; False when the gateway runs without one."""
    deadline = clock() + wait_s
    while True:
        try:
            answer = ask("POST", "/gateway/show", {}, timeout=5.0)
            if answer and answer.get("shown"):
                return True
        except (OSError, ValueError):
            pass  # a gateway from before the route: open the page
        if clock() >= deadline:
            return False
        sleep(POLL_S)


def open_gateway(
    open_page: Callable[[str], Any] = webbrowser.open,
    ask: Callable[..., Any] = call,
    show: Callable[..., bool] = show_window,
    page: Callable[..., str] = gateway_page,
) -> int:
    """The gateway's window in front, else `gateway_page` in the browser; a
    failure printed and shown in a dialog, since a desktop shortcut has no
    console to read."""
    try:
        started = not _answers(ask)
        url = page(ask=ask)
        if not show(ask=ask, wait_s=WINDOW_WAIT_S if started else 0.0):
            open_page(url)
    except OpenFailed as failed:
        print(failed)
        _show(str(failed))
        return 1
    return 0


def _show(text: str) -> None:
    """*text* in a dialog, when Qt is there."""
    from fibsem.tools.desktop_launch import _say

    try:
        _say(GATEWAY, text)
    except ImportError:
        pass


def open_page(
    page: str,
    open_url: Callable[[str], Any] = webbrowser.open,
    url: Callable[..., str] = gateway_page,
) -> threading.Thread:
    """Open the web app's *page* in the browser, from the gateway, which
    starts first when none runs: the pages and pairing are the gateway's. In
    the background, so a window that asks never waits on a gateway starting;
    a failure is logged."""

    def run() -> None:
        try:
            open_url(url(page))
        except OpenFailed as failed:
            logger.warning("Could not open the %s page: %s", page, failed)

    thread = threading.Thread(target=run, name=f"open-{page}-page", daemon=True)
    thread.start()
    return thread


def open_gateway_page() -> None:
    """``fibsem-gateway-open``: the "fibsemOS Gateway" desktop shortcut."""
    refuse("fibsem-gateway-open")
    sys.exit(open_gateway())
