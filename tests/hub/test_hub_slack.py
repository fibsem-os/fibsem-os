"""The Hub's own Slack messages (`fibsem.hub.slack`): its settings, the
notifications of agents with no instrument, a thread per session, and the
events only the Hub can see."""

from types import SimpleNamespace

import pytest

from fibsem.gateway.gateway import GatewayRefused
from fibsem.hub import slack as hub_slack
from fibsem.hub.slack import AGENT_ENDED, AGENT_WAITING, GATEWAY_LOST, HubSlack


class FakeHub:
    def __init__(self):
        self.saved = {}

    def settings(self):
        return dict(self.saved)

    def set_settings(self, **changed):
        self.saved.update(changed)
        return self.saved


class FakeChannel:
    """Slack as the Hub posts to it: each post, in order."""

    def __init__(self, posts):
        self.posts = posts

    def __call__(self, token, channel, link):
        self.channel, self.link = channel, link
        return self

    def post(self, alert, thread="", broadcast=False):
        ts = f"{len(self.posts) + 1}.0"
        self.posts.append(
            {
                "alert": alert,
                "thread": thread,
                "broadcast": broadcast,
                "channel": self.channel,
                "link": self.link,
            }
        )
        return "C1", ts

    def close(self):
        pass


@pytest.fixture
def made(tmp_path):
    hub, posts = FakeHub(), []
    clock = SimpleNamespace(t=1000.0)
    slack = HubSlack(
        hub,
        tmp_path,
        token="xoxb-test",
        channel=FakeChannel(posts),
        title=lambda session_id: "Review grids" if session_id == "s-1" else None,
        link=lambda: "http://127.0.0.1:8020/ui",
        clock=lambda: clock.t,
        now=lambda: clock.t,
    )
    return SimpleNamespace(
        slack=slack, hub=hub, posts=posts, clock=clock, root=tmp_path
    )


PLAIN = {
    "instrument": None,
    "playbook": "plain",
    "goal": "Look at runs",
    "who": "operator",
}
HYDRA = {
    "instrument": "Hydra-2",
    "playbook": "autolamella-lead",
    "goal": "Mill",
    "who": "op",
}


def _on(made, **more):
    made.slack.save(enabled=True, channel="#lab-agents", **more)


def test_nothing_is_sent_until_turned_on(made):
    answer = made.slack.notify("s-1", "Done: 4 lamellae.", PLAIN)
    assert not answer.sent and answer.why == "Slack messages are off on the Hub"
    assert made.posts == []


def test_an_agent_with_no_instrument_notifies_in_its_sessions_thread(made):
    _on(made)
    first = made.slack.notify("s-1", "I need the data folder.", PLAIN)
    second = made.slack.notify("s-1", "Done.", PLAIN)
    assert first.sent and first.to == "#lab-agents" and second.sent
    card, one, two = made.posts
    assert card["thread"] == "" and card["alert"].lines[0] == "Started by operator"
    assert card["alert"].sender == "Agent: Hub · Review grids"
    assert card["alert"].page == "hub/session/s-1"
    assert (one["thread"], two["thread"]) == ("1.0", "1.0"), (
        "replies in the card's thread"
    )
    assert one["broadcast"] and one["alert"].lines == ["I need the data folder."]
    assert one["link"] == "http://127.0.0.1:8020/ui"


def test_the_thread_outlives_a_restarted_hub(made):
    _on(made)
    made.slack.notify("s-1", "One.", PLAIN)
    again = HubSlack(made.hub, made.root, token="x", channel=FakeChannel(made.posts))
    again.notify("s-1", "Two.", PLAIN)
    assert [p["thread"] for p in made.posts] == ["", "1.0", "1.0"]


def test_an_agent_with_no_title_is_named_by_its_goal(made):
    assert made.slack.sender("s-2", PLAIN) == "Agent: Hub · Look at runs"
    assert made.slack.sender("s-2", HYDRA) == "Agent: Hydra-2 · autolamella lead"


def test_the_same_limits_as_an_instruments(made):
    _on(made)
    assert made.slack.notify("s-1", "Same.", PLAIN).sent
    again = made.slack.notify("s-1", "Same.", PLAIN)
    assert not again.sent and "the same text was sent" in again.why
    for n in range(5):
        assert made.slack.notify("s-1", f"Line {n}.", PLAIN).sent
    over = made.slack.notify("s-1", "One more.", PLAIN)
    assert not over.sent and "6 were sent in the last hour" in over.why
    assert made.slack.notify("s-2", "Another session.", PLAIN).sent, "per session"


def test_agents_notifications_can_be_turned_off(made):
    _on(made, agent=False)
    answer = made.slack.notify("s-1", "Hello.", PLAIN)
    assert not answer.sent and "turned off on the Hub" in answer.why


def test_an_agent_that_ended_by_itself_is_told_in_its_thread_and_channel(made):
    _on(made, events=[AGENT_ENDED])
    row = {**HYDRA, "session_id": "s-3", "why": "the level was changed", "asked": False}
    made.slack.ended(row, lost_slot=True)
    card, ended = made.posts
    assert card["alert"].page == "hub/agent/Hydra-2"
    assert ended["alert"].headline == "The agent lost Hydra-2"
    assert ended["thread"] == "1.0" and ended["broadcast"]


def test_an_end_a_person_asked_for_is_not_told(made):
    _on(made, events=[AGENT_ENDED])
    made.slack.ended({**PLAIN, "session_id": "s-1", "asked": True}, lost_slot=False)
    assert made.posts == []


def test_an_event_not_ticked_is_not_told(made):
    _on(made)
    made.slack.ended({**PLAIN, "session_id": "s-1", "asked": False}, lost_slot=False)
    assert made.posts == []


def _state(reachable, why=None):
    one = SimpleNamespace(name="Hydra-2", paired=True, reachable=reachable, why=why)
    return SimpleNamespace(instruments=[one])


def test_a_gateway_lost_for_5_min_is_told_once_and_its_return_once(made):
    _on(made, events=[GATEWAY_LOST])
    made.slack.tick(_state(False, "timed out"), {})
    made.clock.t += 299
    made.slack.tick(_state(False), {})
    assert made.posts == [], "not answering, not yet lost"
    made.clock.t += 2
    made.slack.tick(_state(False, "timed out"), {})
    made.slack.tick(_state(False), {})
    made.slack.tick(_state(True), {})
    made.slack.tick(_state(True), {})
    lost, back = made.posts
    assert lost["alert"].headline == "Hydra-2's gateway isn't answering"
    assert lost["alert"].lines == ["Lost (no answer for 5 min).", "timed out"]
    assert (
        lost["thread"] == ""
        and back["alert"].headline == "Hydra-2's gateway answers again"
    )


def test_a_blip_shorter_than_lost_says_nothing(made):
    _on(made, events=[GATEWAY_LOST])
    made.slack.tick(_state(False), {})
    made.clock.t += 60
    made.slack.tick(_state(True), {})
    made.clock.t += 600
    made.slack.tick(_state(True), {})
    assert made.posts == []


def test_an_agent_waiting_past_the_wait_is_told_once(made):
    _on(made, events=[AGENT_WAITING], wait_minutes=5)
    waiting = {"s-1": {**PLAIN, "session_id": "s-1"}}
    made.slack.tick(SimpleNamespace(instruments=[]), waiting)
    made.clock.t += 301
    made.slack.tick(SimpleNamespace(instruments=[]), waiting)
    made.slack.tick(SimpleNamespace(instruments=[]), waiting)
    card, told = made.posts
    assert told["alert"].headline == "The agent is waiting on you"
    assert told["thread"] == "1.0" and not told["broadcast"]
    made.slack.tick(SimpleNamespace(instruments=[]), {})
    made.slack.tick(SimpleNamespace(instruments=[]), waiting)
    made.clock.t += 301
    made.slack.tick(SimpleNamespace(instruments=[]), waiting)
    assert len(made.posts) == 3, "a new wait is told again"


def test_settings_are_checked(made):
    with pytest.raises(GatewayRefused) as refused:
        made.slack.save(events=["run_failed"])
    assert refused.value.error_type == "unknown_event"
    with pytest.raises(GatewayRefused):
        made.slack.save(enabled="yes")
    with pytest.raises(GatewayRefused):
        made.slack.save(token="xoxb")
    saved = made.slack.save(channel=" #lab ", events=[AGENT_WAITING, GATEWAY_LOST])
    assert saved.channel == "#lab" and saved.events == [GATEWAY_LOST, AGENT_WAITING]


def test_the_view_says_whether_the_token_is_set_never_the_token(made):
    view = made.slack.view()
    assert view["token_set"] is True and "xoxb-test" not in repr(view)
    assert [e["name"] for e in view["events"]] == list(hub_slack.EVENTS)


def test_a_test_keeps_the_channel_id_slack_answered(made):
    made.slack.save(channel="#lab-agents")
    assert made.slack.test() == "C1"
    assert made.slack.settings().channel_id == "C1"
    made.slack.save(channel="#other")
    assert made.slack.settings().channel_id == "", "a new name is tested again"


def test_a_test_with_no_token_says_how_to_set_it(made, tmp_path):
    bare = HubSlack(made.hub, tmp_path, token="", channel=FakeChannel([]))
    bare.save(channel="#lab")
    with pytest.raises(GatewayRefused) as refused:
        bare.test()
    assert "fibsem-cli key set FIBSEM_SLACK_TOKEN" in str(refused.value)


def test_the_routes_show_to_any_operator_and_change_only_at_the_hub_computer(tmp_path):
    from fastapi.testclient import TestClient

    from fibsem.hub.hub import Hub
    from fibsem.hub.server import build_hub_app, hub_auth
    from fibsem.server.pairing import OPERATOR as OPERATOR_ROLE

    token_file = tmp_path / "operator-token.json"
    token_file.write_text('{"token": "operator-token"}')
    auth = hub_auth(token_file, tmp_path / "paired.json")
    _, paired = auth.pairing.tokens.add("laptop", role=OPERATOR_ROLE)
    browser = {"Authorization": f"Bearer {paired}"}
    here = {"Authorization": "Bearer operator-token"}
    hub = Hub(file=tmp_path / "hub.yaml", tokens=tmp_path / "hub")
    posts = []
    slack = HubSlack(hub, tmp_path, token="xoxb-test", channel=FakeChannel(posts))
    client = TestClient(build_hub_app(hub, auth, slack=slack))
    assert client.get("/hub/slack").status_code == 401
    shown = client.get("/hub/slack", headers=browser).json()
    assert shown["at_this_pc"] is False and shown["settings"]["enabled"] is False
    body = {"enabled": True, "channel": "#lab-agents", "events": [GATEWAY_LOST]}
    refused = client.put("/hub/slack", json=body, headers=browser)
    assert refused.json()["detail"]["error_type"] == "at_this_pc_only"
    saved = client.put("/hub/slack", json=body, headers=here).json()
    assert saved["settings"]["events"] == [GATEWAY_LOST] and saved["token_set"]
    assert client.post("/hub/slack/test", headers=browser).status_code == 403
    assert client.post("/hub/slack/test", headers=here).json() == {"channel_id": "C1"}
    bad = client.put("/hub/slack", json={"events": ["nope"]}, headers=here)
    assert bad.status_code == 422
    # The file keeps the settings, never a token.
    assert "xoxb" not in (tmp_path / "hub.yaml").read_text()


def test_each_event_is_heard_in_words_slack_or_not(made):
    heard = []
    made.slack.heard = lambda text, session_id: heard.append((text, session_id))
    row = {**HYDRA, "session_id": "s-3", "why": "the level was changed", "asked": False}
    made.slack.ended(row, lost_slot=True)
    assert heard == [("The agent lost Hydra-2. the level was changed", "s-3")]
    assert made.posts == []
