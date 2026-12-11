"""The agent's notification to Slack: ``POST /app/agent/notify``
(``notify_operator``), and its row on the Agent page."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from fibsem.acting import AGENT
from fibsem.ai.agent.recent import MUTED, OK, RecentActions
from fibsem.api.responses import Notified
from fibsem.server import AuthConfig
from fibsem.server.access.levels import AgentLevel
from fibsem.server.agent.notify import build_agent_notify_router


@pytest.fixture
def server():
    """The route on its own: what it was asked to send, and what it put on
    the record."""
    sent, recorded = [], []
    answers = {"next": Notified(True, to="#microscope-alerts")}

    def notify(text, image):
        sent.append((text, image))
        return answers["next"]

    app = FastAPI()
    app.state.auth = AuthConfig.generate(level=AgentLevel.WATCH)
    app.include_router(
        build_agent_notify_router(
            notify,
            lambda kind, payload, actor=None: recorded.append((kind, payload, actor)),
            lambda request: None,
        )
    )
    client = TestClient(
        app, headers={"Authorization": f"Bearer {app.state.auth.token}"}
    )
    return client, sent, recorded, answers


def test_a_notification_is_sent_and_on_the_record(server):
    client, sent, recorded, _ = server
    response = client.post("/app/agent/notify", json={"text": " All done. "})
    assert response.status_code == 200
    assert response.json() == {"sent": True, "to": "#microscope-alerts", "why": ""}
    assert sent == [("All done.", None)]
    assert recorded == [
        (
            "agent_notified",
            {"text": "All done.", "sent": True, "to": "#microscope-alerts"},
            AGENT,
        )
    ]


def test_one_not_sent_says_why_and_is_on_the_record_too(server):
    client, _, recorded, answers = server
    answers["next"] = Notified(False, why="Slack notifications are off")
    answer = client.post("/app/agent/notify", json={"text": "All done."}).json()
    assert answer["sent"] is False and answer["why"] == "Slack notifications are off"
    assert recorded[0][1] == {
        "text": "All done.",
        "sent": False,
        "why": "Slack notifications are off",
    }


@pytest.mark.parametrize("text", ["", "   ", "x" * 501])
def test_empty_or_too_long_is_refused_and_nothing_is_sent(server, text):
    client, sent, recorded, _ = server
    response = client.post("/app/agent/notify", json={"text": text})
    assert response.status_code == 422
    assert sent == [] and recorded == []


def test_the_agent_page_shows_each_notification_as_a_row():
    rows = RecentActions()
    rows.add(
        {
            "kind": "agent_notified",
            "seq": 1,
            "actor": AGENT,
            "payload": {"text": "All done.", "sent": True, "to": "#alerts"},
        }
    )
    rows.add(
        {
            "kind": "agent_notified",
            "seq": 2,
            "actor": AGENT,
            "payload": {"text": "Again", "sent": False, "why": "Slack is off"},
        }
    )
    first, second = rows.rows
    assert (first.text, first.outcome, first.tone) == (
        "Notified on Slack: All done.",
        "sent to #alerts",
        OK,
    )
    assert (second.outcome, second.tone, second.why) == (
        "not sent",
        MUTED,
        "Slack is off",
    )
