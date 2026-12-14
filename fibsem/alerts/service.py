"""Telling someone away from the instrument, on Slack.

One per session, started by the host: it reads the session's record and what
waits in it every few seconds (`AlertRules`), and posts what is due. Settings
are read again on every pass, so a change in Settings counts at once; the token
is read when it starts (``FIBSEM_SLACK_TOKEN``: the environment's, else the
stored one, `fibsem.keystore`).

Off unless set up: nothing is sent while notifications are off, no token is
set, no channel is named, or the settings can't be read. What happened
meanwhile is not sent later.

The agent's notification (`Alerts.notify`) is sent at once, from the route the
agent calls, so its answer says where it went or why it didn't: at most
`NOTIFY_PER_HOUR` an hour, `NOTIFY_MAX_CHARS` characters each, and the same
text not twice in an hour.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from typing import Any, Callable, Dict, List, Optional

import httpx

from fibsem.alerts.rules import AGENT, Alert, AlertRules
from fibsem.alerts.slack import SlackChannel, SlackError
from fibsem.api.responses import Notified
from fibsem.config import NotificationPreferences, load_user_preferences
from fibsem.keystore import get_secret

logger = logging.getLogger(__name__)

TOKEN_ENV = "FIBSEM_SLACK_TOKEN"
POLL_S = 3.0

# The agent's notifications: how many an hour, how long each, and how long
# the same text is refused after it was sent.
NOTIFY_PER_HOUR = 6
NOTIFY_MAX_CHARS = 500
HOUR_S = 3600.0


def slack_token() -> str:
    return (get_secret(TOKEN_ENV) or "").strip()


def notification_settings() -> NotificationPreferences:
    return load_user_preferences().install.notifications


def wanted(settings: NotificationPreferences, alert: Alert) -> bool:
    """The agent's notification when the agent may notify; an event when it
    is ticked."""
    if alert.kind == AGENT:
        return bool(settings.agent)
    return alert.kind in (settings.events or [])


def _channel_name(settings: NotificationPreferences) -> str:
    return (settings.channel_id or settings.channel).strip()


def _not_set_up(settings: NotificationPreferences, token: str) -> str:
    """Why the agent's notification can't go from this computer; "" when it can."""
    if not settings.enabled:
        return "Slack notifications are off on this computer"
    if not settings.agent:
        return "the agent's notifications are turned off on this computer"
    if not token:
        return f"no Slack token ({TOKEN_ENV}) is set on this computer"
    if not _channel_name(settings):
        return "no Slack channel is named on this computer"
    return ""


def _clock(t: float) -> str:
    return time.strftime("%H:%M", time.localtime(t))


def check_text(text: str) -> str:
    """The notification's text, stripped. Raises ``ValueError`` for an
    empty one or one over `NOTIFY_MAX_CHARS`."""
    text = str(text).strip()
    if not text:
        raise ValueError("A notification needs its text.")
    if len(text) > NOTIFY_MAX_CHARS:
        raise ValueError(
            f"A notification is at most {NOTIFY_MAX_CHARS} characters; "
            f"this one is {len(text)}."
        )
    return text


class NotifyLimit:
    """One sender's notifications in the last hour: at most
    `NOTIFY_PER_HOUR`, and the same text not twice. Not thread-safe: its
    owner holds a lock around `refusal` and `sent`."""

    def __init__(self, now: Callable[[], float] = time.time) -> None:
        self._now = now
        self._sent: List[tuple] = []

    def refusal(self, text: str) -> str:
        """Why *text* can't go now; "" when it can."""
        now = self._now()
        self._sent = [(t, x) for t, x in self._sent if now - t < HOUR_S]
        same = [t for t, x in self._sent if x == text]
        if same:
            return (
                f"the same text was sent at {_clock(same[-1])}; "
                f"it can go again after {_clock(same[-1] + HOUR_S)}"
            )
        if len(self._sent) >= NOTIFY_PER_HOUR:
            first = self._sent[0][0]
            return (
                f"{NOTIFY_PER_HOUR} were sent in the last hour; the next "
                f"can go after {_clock(first + HOUR_S)}"
            )
        return ""

    def sent(self, text: str) -> None:
        self._sent.append((self._now(), text))

    def __len__(self) -> int:
        return len(self._sent)


def send_test(
    settings: NotificationPreferences,
    token: Optional[str] = None,
    channel: Optional[Callable[..., Any]] = None,
    link: str = "",
) -> str:
    """Post a test message to the channel the settings name, whether or not
    notifications are on. Returns the channel's ID; raises ``ValueError`` when
    there is no token or channel, and ``SlackError`` when Slack refuses."""
    token = slack_token() if token is None else token
    if not token:
        raise ValueError(
            f"No Slack token: run fibsem-cli key set {TOKEN_ENV} on this PC, "
            "then start fibsemOS again."
        )
    name = _channel_name(settings)
    if not name:
        raise ValueError("No Slack channel: name one first.")
    poster = (channel or SlackChannel)(token, name, settings.link or link)
    try:
        return poster.send(
            Alert(
                "test",
                "test",
                "Test from fibsemOS",
                ["Notifications from this instrument come here."],
            )
        )
    finally:
        poster.close()


def post_event(
    alert: Alert,
    settings: Optional[NotificationPreferences] = None,
    token: Optional[str] = None,
    channel: Optional[Callable[..., Any]] = None,
    link: str = "",
) -> bool:
    """Post one event from outside a session (the gateway's, with no App
    Server to send it), if its event is ticked and Slack is set up here.
    True when it went; failures are logged, never raised."""
    try:
        settings = notification_settings() if settings is None else settings
    except Exception:  # noqa: BLE001 - unreadable settings send nothing
        logger.warning(
            "Slack notifications: could not read the settings", exc_info=True
        )
        return False
    token = slack_token() if token is None else token
    name = _channel_name(settings)
    if not (settings.enabled and token and name and wanted(settings, alert)):
        return False
    poster = (channel or SlackChannel)(token, name, settings.link or link)
    try:
        poster.send(alert)
        return True
    except Exception as e:  # noqa: BLE001 - say why, never the token
        logger.warning(
            "Slack notifications: could not send %r: %s",
            alert.headline,
            type(e).__name__ + f": {e}",
        )
        return False
    finally:
        poster.close()


class Alerts:
    """Reads the session and posts what is due; ``tick`` is one pass."""

    def __init__(
        self,
        session: Any,
        settings: Callable[[], NotificationPreferences] = notification_settings,
        token: Optional[str] = None,
        channel: Callable[..., Any] = SlackChannel,
        clock: Callable[[], float] = time.monotonic,
        now: Callable[[], float] = time.time,
        poll_s: float = POLL_S,
        link: str = "",
    ):
        self._session = session
        # The web app as the host serves it, for the Open button when the
        # settings name no other address.
        self._link = link
        self._settings = settings
        self._token = slack_token() if token is None else token
        self._make_channel = channel
        self._rules = AlertRules(session, clock=clock)
        self._now = now
        self._poll_s = poll_s
        # The last record read from each stream (the idle one and each
        # microscope's), so a reconnect reads on from where it was.
        self._seen: Dict[str, int] = {}
        # What happened before this started is history, not news: the stream
        # there is now is read as history here, and a stream first seen
        # later only from this moment on.
        self._started = now()
        self._read(news=False)
        self._poster: Optional[Any] = None
        self._poster_for: Optional[tuple] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        # One sender at a time: the passes and the agent's notifications.
        self._lock = threading.Lock()
        # The agent's notifications sent in the last hour.
        self._notified = NotifyLimit(now)

    # --- running -------------------------------------------------------------

    def start(self) -> None:
        if self._thread is not None:
            return
        if not self._token:
            # Read only here, so nothing could be sent until a restart.
            logger.info("Slack notifications: no %s, so none are sent", TOKEN_ENV)
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name="fibsem-alerts", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        if self._poster is not None:
            self._poster.close()
            self._poster = None

    def _run(self) -> None:
        while not self._stop.wait(self._poll_s):
            try:
                self.tick()
            except Exception:  # noqa: BLE001 - one bad pass must not end the next
                logger.warning("Slack notifications: a pass failed", exc_info=True)

    # --- one pass ------------------------------------------------------------

    def _read(self, news: bool = True) -> None:
        buffer = self._session.event_buffer
        stream = buffer.stream
        known = stream in self._seen
        page = buffer.events_since(self._seen.get(stream, 0))
        for record in page["events"]:
            new = news and (known or record.get("timestamp", 0) >= self._started)
            self._rules.feed(record, news=new)
        self._seen[stream] = page["latest_seq"]

    def tick(self) -> List[Alert]:
        """Read what is new, and send what is due; returns what was sent."""
        self._read()
        try:
            asks = self._rules.asks()
        except Exception:  # noqa: BLE001 - keep what was last seen
            logger.debug(
                "Slack notifications: could not read what waits", exc_info=True
            )
            asks = None
        try:
            settings = self._settings()
        except Exception:  # noqa: BLE001 - unreadable settings send nothing
            logger.warning(
                "Slack notifications: could not read the settings", exc_info=True
            )
            settings = None
        wait_s = max(0.0, float(settings.wait_minutes)) * 60 if settings else 0.0
        due = self._rules.due(wait_s, asks)
        if settings is None or not settings.enabled or not self._token:
            return []
        sent = []
        with self._lock:
            poster = self._poster_of(settings)
            if poster is None:
                return []
            for alert in due:
                if wanted(settings, alert) and self._send(
                    poster, alert, settings.images
                ):
                    sent.append(alert)
        return sent

    # --- the agent's notification -------------------------------------------

    def notify(
        self, text: str, image: Optional[Callable[[], Optional[bytes]]] = None
    ) -> Notified:
        """Send the agent's notification now, if this computer lets it: where
        it went, or why it didn't. *image* draws its picture, sent only when
        images are on. Raises ``ValueError`` for an empty or too long text."""
        text = check_text(text)
        try:
            settings = self._settings()
        except Exception:  # noqa: BLE001 - unreadable settings send nothing
            logger.warning(
                "Slack notifications: could not read the settings", exc_info=True
            )
            return Notified(False, why="the Slack settings can't be read here")
        why = _not_set_up(settings, self._token)
        if why:
            return Notified(False, why=why)
        with self._lock:
            refused = self._notified.refusal(text)
            if refused:
                return Notified(False, why=refused)
            poster = self._poster_of(settings)
            if poster is None:
                return Notified(False, why="no Slack channel is named on this computer")
            alert = self._rules.notification(f"notify|{uuid.uuid4().hex}", text)
            alert.image = image
            picture = None
            if settings.images and image is not None:
                try:
                    picture = image()
                except Exception:  # noqa: BLE001 - send it without the picture
                    logger.debug("Slack notifications: no picture", exc_info=True)
            try:
                poster.send(alert, picture)
            except SlackError as e:
                logger.warning("Slack notifications: Slack refused: %s", e.error)
                return Notified(False, why=f"Slack refused it ({e.error})")
            except httpx.HTTPError as e:
                logger.warning(
                    "Slack notifications: could not reach Slack: %s", type(e).__name__
                )
                return Notified(False, why="Slack couldn't be reached")
            self._notified.sent(text)
        return Notified(True, to=settings.channel or settings.channel_id)

    def _poster_of(self, settings: NotificationPreferences) -> Optional[Any]:
        name = _channel_name(settings)
        if not name:
            return None
        key = (name, settings.link or self._link)
        if self._poster_for != key:
            if self._poster is not None:
                self._poster.close()
            self._poster = self._make_channel(self._token, *key)
            self._poster_for = key
        return self._poster

    def _send(self, poster: Any, alert: Alert, images: bool) -> bool:
        image = None
        if images and alert.image is not None:
            try:
                image = alert.image()
            except Exception:  # noqa: BLE001 - send it without the picture
                logger.debug(
                    "Slack notifications: no picture for %s", alert.key, exc_info=True
                )
        try:
            poster.send(alert, image)
            return True
        except Exception as e:  # noqa: BLE001 - the next one may go
            # The message names Slack's error or the network's, never the token.
            logger.warning(
                "Slack notifications: could not send %r: %s",
                alert.headline,
                type(e).__name__ + f": {e}",
            )
            return False
