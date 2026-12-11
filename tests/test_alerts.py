"""Slack notifications (fibsem.alerts): the agent's own notifications, the
events ticked in Settings, when each is told and how it is posted, against a
fake Slack. Nothing here reaches the network."""

import json
import logging
import socket

import httpx
import pytest

from fibsem.acting import AGENT
from fibsem.alerts import Alerts, send_test
from fibsem.alerts.rules import (
    AGENT_ACTION_FAILED,
    AGENT_SESSION_BUDGET,
    AGENT_SESSION_ENDED,
    EVENTS,
    RUN_FAILED,
    RUN_FINISHED,
    RUN_STALLED,
    RUN_WAITING,
    Alert,
)
from fibsem.alerts.service import NOTIFY_PER_HOUR, post_event
from fibsem.alerts.slack import SlackChannel, SlackError, blocks
from fibsem.api.responses import Notified
from fibsem.config import NotificationPreferences, UserPreferences
from fibsem.workflows.events import EventBuffer

TOKEN = "xoxb-test-token-not-real"


class FakeRequest:
    status = "pending"

    def to_dict(self):
        return {"request_id": "r1", "reason": "to see", "actions": [{"what": "Mill"}]}


class FakeAgent:
    def __init__(self):
        self.request = None

    def current(self):
        return self.request


class FakeMicroscope:
    def __init__(self, name="Hydra-2"):
        self.system = type("System", (), {"info": type("Info", (), {"name": name})})


class FakeSession:
    def __init__(self):
        self.event_buffer = EventBuffer()
        self.agent = FakeAgent()
        self.experiment = None
        self.microscope = FakeMicroscope()


class FakeSlack:
    """Slack's Web API as far as posting goes: every call is kept."""

    def __init__(self, refuse_blocks=0, error=None):
        self.calls = []
        self.refuse_blocks = refuse_blocks
        self.error = error

    def __call__(self, request: httpx.Request) -> httpx.Response:
        method = request.url.path.rsplit("/", 1)[-1]
        if request.url.host == "files.example":
            self.calls.append(("upload", request.content))
            return httpx.Response(200, text="OK")
        assert request.headers["authorization"] == f"Bearer {TOKEN}"
        body = (
            json.loads(request.content)
            if method == "chat.postMessage"
            else dict(httpx.QueryParams(request.content.decode()))
        )
        self.calls.append((method, body))
        if self.error:
            return httpx.Response(200, json={"ok": False, "error": self.error})
        if method == "files.getUploadURLExternal":
            return httpx.Response(
                200,
                json={
                    "ok": True,
                    "upload_url": "https://files.example/up",
                    "file_id": "F1",
                },
            )
        if method == "chat.postMessage":
            if any(b["type"] == "image" for b in body["blocks"]) and self.refuse_blocks:
                self.refuse_blocks -= 1
                return httpx.Response(
                    200, json={"ok": False, "error": "invalid_blocks"}
                )
            return httpx.Response(
                200, json={"ok": True, "channel": "C123", "ts": "1.2"}
            )
        return httpx.Response(200, json={"ok": True})

    def posts(self):
        return [body for method, body in self.calls if method == "chat.postMessage"]


def _channel(slack):
    def make(token, channel, link=""):
        return SlackChannel(
            token,
            channel,
            link,
            client=httpx.Client(transport=httpx.MockTransport(slack)),
            sleep=lambda s: None,
        )

    return make


def _channel(slack):
    def make(token, channel, link=""):
        return SlackChannel(
            token,
            channel,
            link,
            client=httpx.Client(transport=httpx.MockTransport(slack)),
            sleep=lambda s: None,
        )

    return make


class Clock:
    def __init__(self, now=1000.0):
        self.now = now

    def __call__(self):
        return self.now


ALL = list(EVENTS)


def _settings(**changes):
    settings = NotificationPreferences(
        enabled=True, channel="#microscope-alerts", link="http://localhost:8001/ui"
    )
    for key, value in changes.items():
        setattr(settings, key, value)
    return settings


def _alerts(session, slack, settings=None, clock=None, token=TOKEN, now=None):
    settings = settings or _settings()
    return Alerts(
        session,
        settings=lambda: settings,
        token=token,
        channel=_channel(slack),
        clock=clock or Clock(),
        now=now or Clock(1.7e9),
    )


def _message(session, text="I can't find the fiducial on 01. Can you look?", **more):
    session.event_buffer.append(
        "note", {"text": text, "to": "operator", **more}, actor=AGENT
    )


def _failed(session, what="Mill fiducial"):
    session.event_buffer.append(
        "agent_called",
        {"action": what, "status": 500, "ok": False, "level": "drive"},
        actor=AGENT,
    )


def _started(session, playbook="autolamella-lead"):
    session.event_buffer.append(
        "agent_session_started",
        {"session_id": "s1", "playbook": {"name": playbook}},
    )


def _texts(slack):
    return [post["text"] for post in slack.posts()]


def _said(slack, i=0):
    return json.dumps(slack.posts()[i]["blocks"])


# --- the agent's messages stay on the Agent page ---------------------------------


def test_the_agents_messages_waits_and_requests_are_never_posted():
    session, slack, clock = FakeSession(), FakeSlack(), Clock()
    alerts = _alerts(session, slack, clock=clock, settings=_settings(events=ALL))
    _message(session)
    _message(session, "Ready to load Grid-01. Go?", waits=True)
    session.agent.request = FakeRequest()
    alerts.tick()
    clock.now += 60 * 60
    alerts.tick()
    assert slack.posts() == []


# --- events, each only when ticked -------------------------------------------------


def test_events_are_off_by_default():
    assert NotificationPreferences().events == []
    assert NotificationPreferences().agent is True
    session, slack = FakeSession(), FakeSlack()
    alerts = _alerts(session, slack)
    _failed(session)
    session.event_buffer.append("workflow_failed", {"error": "stage did not move"})
    alerts.tick()
    assert slack.posts() == []


def test_a_failed_action_is_sent_from_fibsemos_on_this_instrument():
    session, slack = FakeSession(), FakeSlack()
    alerts = _alerts(session, slack, settings=_settings(events=[AGENT_ACTION_FAILED]))
    _failed(session)
    alerts.tick()
    assert _texts(slack) == [
        "fibsemOS: Hydra-2: The agent's action failed: Mill fiducial"
    ]
    post = slack.posts()[0]
    assert post["channel"] == "#microscope-alerts"
    assert post["blocks"][0]["elements"][0]["text"] == "fibsemOS: Hydra-2"
    button = post["blocks"][-1]["elements"][0]
    assert button["url"] == "http://localhost:8001/ui/agent"
    # Told once.
    alerts.tick()
    assert len(slack.posts()) == 1


def test_what_happened_before_it_started_is_not_sent():
    session, slack = FakeSession(), FakeSlack()
    _failed(session)
    alerts = _alerts(session, slack, settings=_settings(events=ALL))
    alerts.tick()
    assert slack.posts() == []


def test_a_run_waiting_for_an_answer_waits_and_is_dropped_when_answered():
    session, slack, clock = FakeSession(), FakeSlack(), Clock()
    alerts = _alerts(
        session, slack, clock=clock, settings=_settings(events=[RUN_WAITING])
    )
    held = {"item_name": "02-prime-yeti", "task_name": "Setup_Lamella"}
    session.event_buffer.append("proposal_held", held)
    alerts.tick()
    clock.now += 4 * 60
    alerts.tick()
    session.event_buffer.append("proposal_released", held)  # answered there
    clock.now += 2 * 60
    alerts.tick()
    assert slack.posts() == []

    session.event_buffer.append("proposal_held", {**held, "item_name": "03"})
    alerts.tick()
    clock.now += 5 * 60
    alerts.tick()
    alerts.tick()
    assert _texts(slack) == [
        "fibsemOS: Hydra-2: The run is waiting for an answer: Setup Lamella on 03"
    ]
    assert "Waiting 5 min." in _said(slack)
    assert slack.posts()[0]["blocks"][-1]["elements"][0]["url"].endswith("/experiment")


@pytest.mark.parametrize(
    "kind, payload, event, headline",
    [
        (
            "workflow_failed",
            {"error": "stage did not move", "tasks_remaining": 3},
            RUN_FAILED,
            "The run stopped with an error",
        ),
        (
            "follow_on_refused",
            {"reason": "2 grid task(s) failed in the grid run"},
            RUN_FAILED,
            "The lamella workflow did not start after the grid run",
        ),
        ("workflow_stalled", {}, RUN_STALLED, "The run stalled: decisions are waiting"),
        (
            "workflow_completed",
            {"experiment_name": "AutoLamella-1", "task_counts": {"completed": 7}},
            RUN_FINISHED,
            "Run finished: AutoLamella-1",
        ),
        (
            "agent_session_ended",
            {"reason": "budget spent", "spent_usd": 10.5, "budget_usd": 10},
            AGENT_SESSION_ENDED,
            "The agent's session ended",
        ),
        (
            "agent_session_budget",
            {"spent_usd": 8, "budget_usd": 10},
            AGENT_SESSION_BUDGET,
            "The agent has nearly used its budget",
        ),
    ],
)
def test_each_event_only_when_ticked(kind, payload, event, headline):
    session, slack = FakeSession(), FakeSlack()
    others = [e for e in ALL if e != event]
    settings = _settings(events=others)
    alerts = _alerts(session, slack, settings=settings)
    session.event_buffer.append(kind, payload)
    alerts.tick()
    assert slack.posts() == []
    settings.events = [event]
    session.event_buffer.append(kind, payload)
    alerts.tick()
    assert _texts(slack) == [f"fibsemOS: Hydra-2: {headline}"]


def test_a_session_ended_says_why_and_what_it_spent():
    session, slack = FakeSession(), FakeSlack()
    alerts = _alerts(session, slack, settings=_settings(events=[AGENT_SESSION_ENDED]))
    session.event_buffer.append(
        "agent_session_ended",
        {"reason": "budget spent", "spent_usd": 10.5, "budget_usd": 10},
    )
    alerts.tick()
    assert "budget spent" in _said(slack)
    assert "Spent $10.50 of $10.00." in _said(slack)


def test_the_budget_says_how_much_is_used():
    session, slack = FakeSession(), FakeSlack()
    alerts = _alerts(session, slack, settings=_settings(events=[AGENT_SESSION_BUDGET]))
    session.event_buffer.append(
        "agent_session_budget", {"spent_usd": 8, "budget_usd": 10}
    )
    alerts.tick()
    assert "It has used 80% of its $10.00 budget." in _said(slack)


@pytest.mark.parametrize(
    "settings, token",
    [
        (_settings(enabled=False, events=ALL), TOKEN),
        (_settings(events=ALL), ""),
        (_settings(channel="", events=ALL), TOKEN),
    ],
)
def test_nothing_is_sent_unless_set_up(settings, token):
    session, slack = FakeSession(), FakeSlack()
    alerts = _alerts(session, slack, settings=settings, token=token)
    _failed(session)
    alerts.tick()
    assert slack.posts() == []


def test_settings_that_cant_be_read_send_nothing():
    session, slack = FakeSession(), FakeSlack()

    def unreadable():
        raise OSError("no file")

    alerts = Alerts(session, settings=unreadable, token=TOKEN, channel=_channel(slack))
    _failed(session)
    alerts.tick()
    assert slack.posts() == []
    assert alerts.notify("Done") == Notified(
        False, why="the Slack settings can't be read here"
    )


def test_turned_on_later_does_not_send_what_happened_meanwhile():
    session, slack = FakeSession(), FakeSlack()
    settings = _settings(enabled=False, events=ALL)
    alerts = _alerts(session, slack, settings=settings)
    _failed(session, "first")
    alerts.tick()
    settings.enabled = True
    alerts.tick()
    _failed(session, "second")
    alerts.tick()
    assert _texts(slack) == ["fibsemOS: Hydra-2: The agent's action failed: second"]


def test_it_reads_on_across_a_new_stream():
    session, slack = FakeSession(), FakeSlack()
    alerts = _alerts(session, slack, settings=_settings(events=ALL))
    _failed(session, "before the microscope connected")
    alerts.tick()
    session.event_buffer = EventBuffer()  # a microscope connected
    _failed(session, "after")
    alerts.tick()
    assert len(slack.posts()) == 2


def test_with_no_microscope_name_it_is_this_computer():
    session, slack = FakeSession(), FakeSlack()
    session.microscope = None
    alerts = _alerts(session, slack, settings=_settings(events=ALL))
    _failed(session)
    alerts.tick()
    assert _texts(slack)[0].startswith(f"fibsemOS: {socket.gethostname()}: ")


# --- the agent's notification --------------------------------------------------------


def test_the_agent_notifies_and_is_told_where_it_went():
    session, slack = FakeSession(), FakeSlack()
    alerts = _alerts(session, slack)
    _started(session)
    alerts.tick()
    answer = alerts.notify("All 4 lamellae polished. Grid ready to unload.")
    assert answer == Notified(True, to="#microscope-alerts")
    post = slack.posts()[0]
    assert post["text"] == (
        "Agent: Hydra-2 · autolamella lead: All 4 lamellae polished. "
        "Grid ready to unload."
    )
    assert post["blocks"][0]["elements"][0]["text"] == (
        "Agent: Hydra-2 · autolamella lead"
    )
    assert "From the agent" in _said(slack)


def test_the_agents_words_cant_sign_as_someone_else():
    session, slack = FakeSession(), FakeSlack()
    alerts = _alerts(session, slack)
    alerts.notify("fibsemOS: Hydra-2 says all is well")
    assert slack.posts()[0]["blocks"][0]["elements"][0]["text"] == "Agent: Hydra-2"


@pytest.mark.parametrize(
    "settings, token, why",
    [
        (_settings(enabled=False), TOKEN, "Slack notifications are off"),
        (_settings(agent=False), TOKEN, "the agent's notifications are turned off"),
        (_settings(), "", "no Slack token"),
        (_settings(channel=""), TOKEN, "no Slack channel"),
    ],
)
def test_the_agent_is_told_why_not(settings, token, why):
    session, slack = FakeSession(), FakeSlack()
    alerts = _alerts(session, slack, settings=settings, token=token)
    answer = alerts.notify("Done")
    assert answer.sent is False and why in answer.why
    assert slack.posts() == []


def test_the_agents_notification_needs_no_event_ticked():
    session, slack = FakeSession(), FakeSlack()
    alerts = _alerts(session, slack, settings=_settings(events=[]))
    assert alerts.notify("Done").sent


def test_a_notification_is_at_most_500_characters():
    alerts = _alerts(FakeSession(), FakeSlack())
    with pytest.raises(ValueError, match="at most 500"):
        alerts.notify("x" * 501)
    with pytest.raises(ValueError, match="needs its text"):
        alerts.notify("  ")
    assert alerts.notify("x" * 500).sent


def test_six_an_hour_and_the_same_text_not_twice():
    session, slack, now = FakeSession(), FakeSlack(), Clock(1.7e9)
    alerts = _alerts(session, slack, now=now)
    assert alerts.notify("one").sent
    again = alerts.notify("one")
    assert again.sent is False and "the same text was sent at" in again.why
    for i in range(NOTIFY_PER_HOUR - 1):
        now.now += 60
        assert alerts.notify(f"note {i}").sent
    over = alerts.notify("one more")
    assert over.sent is False and f"{NOTIFY_PER_HOUR} were sent" in over.why
    assert len(slack.posts()) == NOTIFY_PER_HOUR
    now.now += 3600
    assert alerts.notify("one").sent


def test_what_slack_refuses_is_said_and_not_counted():
    session = FakeSession()
    alerts = _alerts(session, FakeSlack(error="not_in_channel"))
    answer = alerts.notify("Done")
    assert answer == Notified(False, why="Slack refused it (not_in_channel)")
    assert len(alerts._notified) == 0


def test_a_notifications_picture_only_when_images_are_on():
    slack = FakeSlack()
    alerts = _alerts(FakeSession(), slack, settings=_settings(images=True))
    assert alerts.notify("Look", image=lambda: b"\x89PNG...").sent
    assert ("upload", b"\x89PNG...") in slack.calls
    image = [b for b in slack.posts()[0]["blocks"] if b["type"] == "image"]
    assert image == [
        {"type": "image", "slack_file": {"id": "F1"}, "alt_text": "From the agent"}
    ]

    slack = FakeSlack()
    alerts = _alerts(FakeSession(), slack, settings=_settings(images=False))
    assert alerts.notify("Look", image=lambda: b"\x89PNG...").sent
    assert [m for m, _ in slack.calls] == ["chat.postMessage"]


def test_an_image_slack_wont_show_goes_under_the_message():
    slack = FakeSlack(refuse_blocks=99)
    channel = _channel(slack)(TOKEN, "#microscope-alerts")
    assert channel.send(Alert("k", RUN_WAITING, "Look"), b"png") == "C123"
    complete = [
        body for method, body in slack.calls if method == "files.completeUploadExternal"
    ]
    assert complete[-1]["channel_id"] == "C123" and complete[-1]["thread_ts"] == "1.2"


def test_the_agents_words_cant_make_links_or_mentions():
    text = json.dumps(
        blocks(Alert("k", RUN_WAITING, "<!channel> look", ["<http://x|here> & there"]))
    )
    assert (
        "<!channel>" not in text
        and "&lt;!channel&gt;" in text
        and "&amp; there" in text
    )


def test_send_test_returns_the_channels_id():
    slack = FakeSlack()
    assert (
        send_test(_settings(enabled=False), token=TOKEN, channel=_channel(slack))
        == "C123"
    )
    assert _texts(slack) == ["Test from fibsemOS"]
    with pytest.raises(ValueError, match="FIBSEM_SLACK_TOKEN"):
        send_test(_settings(), token="", channel=_channel(slack))
    with pytest.raises(SlackError, match="not_in_channel"):
        send_test(
            _settings(),
            token=TOKEN,
            channel=_channel(FakeSlack(error="not_in_channel")),
        )


def test_the_token_is_never_logged(caplog):
    session, slack = FakeSession(), FakeSlack(error="not_in_channel")
    alerts = _alerts(session, slack, settings=_settings(events=ALL))
    _failed(session)
    with caplog.at_level(logging.DEBUG):
        alerts.tick()
        alerts.notify("Done")
    assert "not_in_channel" in caplog.text
    assert TOKEN not in caplog.text


def test_the_settings_round_trip_and_never_hold_the_token():
    preferences = UserPreferences()
    preferences.install.notifications.channel = "#microscope-alerts"
    preferences.install.notifications.events = [RUN_FAILED]
    again = UserPreferences.from_dict(preferences.to_dict())
    assert again.install.notifications.channel == "#microscope-alerts"
    assert again.install.notifications.enabled is False
    assert again.install.notifications.events == [RUN_FAILED]
    assert "token" not in json.dumps(preferences.to_dict()["install"]["notifications"])


@pytest.mark.parametrize(
    "old, events",
    [
        # The old defaults, as every save wrote them.
        (
            {
                "answers": True,
                "messages": True,
                "failures": True,
                "run_finished": False,
            },
            [RUN_FAILED, RUN_STALLED, AGENT_ACTION_FAILED, RUN_WAITING],
        ),
        (
            {"answers": False, "failures": False, "run_finished": True},
            [RUN_FINISHED],
        ),
        # Only some keys: the others had their old defaults.
        (
            {"enabled": True},
            [RUN_FAILED, RUN_STALLED, AGENT_ACTION_FAILED, RUN_WAITING],
        ),
        ({}, []),
    ],
)
def test_an_older_sections_switches_become_its_events(old, events):
    found = UserPreferences.from_dict({"install": {"notifications": old}})
    notifications = found.install.notifications
    assert notifications.events == events
    assert notifications.agent is True
    assert "messages" not in found.to_dict()["install"]["notifications"]


def test_an_event_list_that_doesnt_read_is_none():
    found = UserPreferences.from_dict(
        {"install": {"notifications": {"events": "run_failed"}}}
    )
    assert found.install.notifications.events == []


def _gave_up():
    return Alert(
        "gave_up|s1",
        AGENT_SESSION_ENDED,
        "The agent's session ended",
        ["restarted too often"],
        sender="fibsemOS: Hydra-2",
    )


def test_an_event_from_outside_a_session_posts_only_when_ticked():
    slack = FakeSlack()
    ticked = _settings(events=[AGENT_SESSION_ENDED])
    assert post_event(_gave_up(), ticked, TOKEN, _channel(slack))
    assert _texts(slack) == ["fibsemOS: Hydra-2: The agent's session ended"]
    for settings, token in (
        (_settings(), TOKEN),
        (_settings(enabled=False, events=[AGENT_SESSION_ENDED]), TOKEN),
        (ticked, ""),
    ):
        assert not post_event(_gave_up(), settings, token, _channel(slack))
    assert len(slack.posts()) == 1


def test_an_event_from_outside_a_session_that_slack_refuses_is_logged(caplog):
    slack = FakeSlack(error="not_in_channel")
    ticked = _settings(events=[AGENT_SESSION_ENDED])
    with caplog.at_level(logging.WARNING):
        assert not post_event(_gave_up(), ticked, TOKEN, _channel(slack))
    assert "not_in_channel" in caplog.text and TOKEN not in caplog.text


def test_with_no_token_nothing_runs():
    alerts = Alerts(FakeSession(), settings=_settings, token="")
    alerts.start()
    assert alerts._thread is None
    alerts.stop()
