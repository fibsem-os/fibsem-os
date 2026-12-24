"""The Hub's schedules: the rules for when, the runs they start, the runs
they skip, and the routes the page uses."""

from datetime import datetime

import pytest
from fastapi.testclient import TestClient

from fibsem.gateway.gateway import GatewayRefused
from fibsem.hub import schedules as sched
from fibsem.hub.hub import Hub
from fibsem.hub.schedules import Schedules, checked_when, next_after, upcoming, words
from fibsem.hub.server import build_hub_app, build_schedules_router, hub_auth
from fibsem.server.pairing import OPERATOR as OPERATOR_ROLE

OPERATOR = {"Authorization": "Bearer operator-token"}
# A Wednesday.
WED = datetime(2026, 12, 23, 9, 30)


@pytest.mark.parametrize(
    "when, after, expected",
    [
        ({"once": "2026-12-24T07:00"}, WED, datetime(2026, 12, 24, 7, 0)),
        ({"once": "2026-12-22T07:00"}, WED, None),
        ({"every": "hour", "n": 1, "minute": 15}, WED, datetime(2026, 12, 23, 10, 15)),
        ({"every": "hour", "n": 1, "minute": 45}, WED, datetime(2026, 12, 23, 9, 45)),
        ({"every": "hour", "n": 6, "minute": 0}, WED, datetime(2026, 12, 23, 12, 0)),
        ({"every": "day", "n": 1, "at": "07:00"}, WED, datetime(2026, 12, 24, 7, 0)),
        ({"every": "day", "n": 1, "at": "22:00"}, WED, datetime(2026, 12, 23, 22, 0)),
        (
            {"every": "week", "days": ["mon"], "at": "07:00"},
            WED,
            datetime(2026, 12, 28, 7, 0),
        ),
        (
            {"every": "week", "days": ["mon", "wed"], "at": "10:00"},
            WED,
            datetime(2026, 12, 23, 10, 0),
        ),
        ({"every": "month", "day": 1, "at": "07:00"}, WED, datetime(2027, 1, 1, 7, 0)),
        # The 31st of a shorter month runs on its last day.
        (
            {"every": "month", "day": 31, "at": "07:00"},
            datetime(2027, 2, 1),
            datetime(2027, 2, 28, 7, 0),
        ),
    ],
)
def test_the_next_time_a_rule_runs(when, after, expected):
    assert next_after(checked_when(when), after) == expected


def test_every_n_days_keeps_its_spacing():
    times = upcoming(checked_when({"every": "day", "n": 3, "at": "07:00"}), WED, 3)
    assert [(b - a).days for a, b in zip(times, times[1:])] == [3, 3]


@pytest.mark.parametrize(
    "when",
    [
        None,
        {"once": "tomorrow"},
        {"every": "fortnight"},
        {"every": "day", "at": "25:00"},
        {"every": "hour", "n": 0},
        {"every": "week", "days": [], "at": "07:00"},
        {"every": "week", "days": ["monday"], "at": "07:00"},
        {"every": "month", "day": 32, "at": "07:00"},
    ],
)
def test_a_rule_that_does_not_read_is_refused(when):
    with pytest.raises(GatewayRefused) as refused:
        checked_when(when)
    assert refused.value.status == 422


def test_a_rule_in_words():
    assert (
        words(checked_when({"every": "week", "days": ["mon"], "at": "07:00"}))
        == "Mondays 07:00"
    )
    assert (
        words(checked_when({"every": "hour", "n": 2, "minute": 5}))
        == "Every 2 hours at :05"
    )
    assert (
        words(checked_when({"every": "day", "n": 1, "at": "22:00"}))
        == "Every day 22:00"
    )
    assert words(checked_when({"once": "2026-12-18T17:00"})) == "Once, Fri 18 Dec 17:00"


class FakeAgents:
    """What the schedules ask of `HubAgents`: a start, and whether a run goes."""

    def __init__(self):
        self.started = []
        self.live = set()
        self.refuse = None

    def start(
        self,
        name,
        playbook,
        goal,
        level,
        who,
        budget_usd=None,
        replace=False,
        given=None,
    ):
        if self.refuse:
            raise self.refuse
        session_id = f"s{len(self.started) + 1}"
        self.started.append(
            {
                "name": name,
                "playbook": playbook,
                "goal": goal,
                "who": who,
                "budget_usd": budget_usd,
            }
        )
        self.live.add(session_id)
        return {"session_id": session_id}

    def running(self, session_id):
        return session_id in self.live


class Clock:
    def __init__(self, at):
        self.at = at

    def __call__(self):
        return self.at


@pytest.fixture
def lab(tmp_path):
    hub = Hub(file=tmp_path / "hub.yaml", tokens=tmp_path / "hub")
    agents = FakeAgents()
    clock = Clock(WED)
    schedules = Schedules(
        hub, agents, state_file=tmp_path / "schedules.json", now=clock
    )
    return hub, agents, clock, schedules


KNOWLEDGE = {
    "name": "Knowledge check",
    "goal": "Report stale entries.",
    "budget_usd": 2,
    "when": {"every": "day", "n": 1, "at": "10:00"},
}


def test_a_due_run_starts_an_agent_with_no_instrument(lab):
    hub, agents, clock, schedules = lab
    made = schedules.add(KNOWLEDGE, "operator")
    assert made["next"] == "2026-12-23T10:00" and made["words"] == "Every day 10:00"
    assert hub.settings()["schedules"][0]["name"] == "Knowledge check"
    schedules.tick()
    assert agents.started == []
    clock.at = datetime(2026, 12, 23, 10, 0, 20)
    schedules.tick()
    assert agents.started == [
        {
            "name": None,
            "playbook": "plain",
            "goal": "Report stale entries.",
            "who": "schedule Knowledge check",
            "budget_usd": 2.0,
        }
    ]
    row = schedules.listed()["schedules"][0]
    assert row["last"]["result"] == "started" and row["last"]["running"] is True
    assert row["next"] == "2026-12-24T10:00"
    # The same time again starts nothing more.
    schedules.tick()
    assert len(agents.started) == 1


def test_a_run_is_skipped_while_the_last_one_still_goes(lab):
    _, agents, clock, schedules = lab
    schedules.add(KNOWLEDGE, "operator")
    clock.at = datetime(2026, 12, 23, 10, 1)
    schedules.tick()
    clock.at = datetime(2026, 12, 24, 10, 1)
    schedules.tick()
    assert len(agents.started) == 1
    last = schedules.listed()["schedules"][0]["last"]
    assert last["result"] == "skipped" and "still going" in last["why"]
    agents.live.clear()
    clock.at = datetime(2026, 12, 25, 10, 1)
    schedules.tick()
    assert len(agents.started) == 2


def test_a_run_due_while_the_hub_was_off_is_skipped_not_made_up(lab):
    hub, agents, clock, schedules = lab
    schedules.add(KNOWLEDGE, "operator")
    # The Hub comes back the next day: a new Schedules reads the kept state.
    clock.at = datetime(2026, 12, 24, 8, 0)
    again = Schedules(hub, agents, state_file=schedules._file, now=clock)
    again.tick()
    assert agents.started == []
    row = again.listed()["schedules"][0]
    assert row["last"]["result"] == "skipped" and "off" in row["last"]["why"]
    assert row["next"] == "2026-12-24T10:00"


def test_a_once_runs_once(lab):
    _, agents, clock, schedules = lab
    schedules.add({**KNOWLEDGE, "when": {"once": "2026-12-23T11:00"}}, "operator")
    clock.at = datetime(2026, 12, 23, 11, 0)
    schedules.tick()
    agents.live.clear()
    clock.at = datetime(2026, 12, 30, 11, 0)
    schedules.tick()
    assert len(agents.started) == 1
    assert schedules.listed()["schedules"][0]["next"] is None


def test_a_refused_start_is_kept_as_the_last_run(lab):
    _, agents, clock, schedules = lab
    schedules.add(KNOWLEDGE, "operator")
    agents.refuse = GatewayRefused(409, "too_many", "5 agents already run.")
    clock.at = datetime(2026, 12, 23, 10, 0)
    schedules.tick()
    last = schedules.listed()["schedules"][0]["last"]
    assert last["result"] == "failed" and "5 agents" in last["why"]


def test_switched_off_runs_nothing_and_run_now_runs_at_once(lab):
    _, agents, clock, schedules = lab
    made = schedules.add({**KNOWLEDGE, "on": False}, "operator")
    assert made["next"] is None
    clock.at = datetime(2026, 12, 23, 10, 0)
    schedules.tick()
    assert agents.started == []
    ran = schedules.run_now(made["id"], "operator")
    assert ran["last"]["result"] == "started" and len(agents.started) == 1
    changed = schedules.change(made["id"], {"on": True}, "operator")
    assert changed["next"] == "2026-12-24T10:00"


@pytest.mark.parametrize(
    "change, error",
    [
        ({"name": ""}, "Name it"),
        ({"goal": ""}, "goal"),
        ({"budget_usd": None}, "budget"),
        ({"budget_usd": 0}, "budget"),
        ({"when": {"every": "year"}}, "Repeat"),
    ],
)
def test_a_schedule_needs_a_name_a_goal_a_budget_and_a_rule(lab, change, error):
    with pytest.raises(GatewayRefused) as refused:
        lab[3].add({**KNOWLEDGE, **change}, "operator")
    assert error in str(refused.value)


def test_settings_are_checked_when_saved(lab):
    with pytest.raises(GatewayRefused) as refused:
        lab[3].add({**KNOWLEDGE, "settings": {"code": True}}, "operator")
    assert refused.value.error_type == "not_offered"


def test_the_routes(lab, tmp_path):
    hub, agents, clock, schedules = lab
    token_file = tmp_path / "operator-token.json"
    token_file.write_text('{"token": "operator-token"}')
    auth = hub_auth(token_file, tmp_path / "paired.json")
    app = build_hub_app(hub, auth)
    app.include_router(build_schedules_router(schedules, auth))
    client = TestClient(app)
    _, paired = auth.pairing.tokens.add("laptop", role=OPERATOR_ROLE)
    browser = {"Authorization": f"Bearer {paired}"}

    assert client.get("/hub/schedules").status_code == 401
    assert client.get("/hub/schedules", headers=browser).json() == {
        "schedules": [],
        "at_this_pc": False,
    }
    # A paired browser reads; only this computer (or an admin browser) changes.
    assert (
        client.post("/hub/schedules", json=KNOWLEDGE, headers=browser).status_code
        == 403
    )
    preview = client.post(
        "/hub/schedules/preview", json={"when": KNOWLEDGE["when"]}, headers=browser
    ).json()
    assert preview["next"] == [
        "2026-12-23T10:00",
        "2026-12-24T10:00",
        "2026-12-25T10:00",
    ]
    made = client.post("/hub/schedules", json=KNOWLEDGE, headers=OPERATOR).json()
    bad = client.post(
        "/hub/schedules", json={**KNOWLEDGE, "budget_usd": 0}, headers=OPERATOR
    )
    assert (
        bad.status_code == 422 and bad.json()["detail"]["error_type"] == "bad_schedule"
    )
    changed = client.put(
        f"/hub/schedules/{made['id']}", json={"name": "Check"}, headers=OPERATOR
    ).json()
    assert changed["name"] == "Check" and changed["goal"] == KNOWLEDGE["goal"]
    ran = client.post(f"/hub/schedules/{made['id']}/run", headers=OPERATOR).json()
    assert ran["last"]["result"] == "started"
    assert (
        client.delete(f"/hub/schedules/{made['id']}", headers=OPERATOR).status_code
        == 200
    )
    assert client.get("/hub/schedules", headers=OPERATOR).json()["schedules"] == []
    assert client.delete("/hub/schedules/nope", headers=OPERATOR).status_code == 404


def test_the_thread_starts_and_stops(lab):
    schedules = lab[3]
    schedules._every_s = 0.01
    schedules.start()
    schedules.stop()
    assert sched.CHECK_S > 0


def test_a_schedule_that_names_a_persistent_agent_wakes_it(tmp_path):
    hub = Hub(file=tmp_path / "hub.yaml", tokens=tmp_path / "hub")
    agents = FakeAgents()
    clock = Clock(WED)
    woke = []

    def wake(name, why, who, sender):
        woke.append((name, why, who, sender))
        return {"name": name, "session_id": "s1", "how": "told"}

    schedules = Schedules(
        hub, agents, state_file=tmp_path / "s.json", now=clock, wake=wake
    )
    # No budget or settings of its own: the agent has them.
    schedules.add(
        {
            "name": "Morning",
            "goal": "Write the morning summary.",
            "agent": "Hub",
            "when": {"every": "day", "n": 1, "at": "10:00"},
        },
        "operator",
    )
    for day in (23, 24):
        clock.at = datetime(2026, 12, day, 10, 0, 20)
        schedules.tick()
    # Woken each time, its session running or not; nothing started here.
    assert (
        woke
        == [
            (
                "Hub",
                "Write the morning summary.",
                "schedule Morning",
                "the schedule Morning",
            )
        ]
        * 2
    )
    assert agents.started == []
    last = schedules.listed()["schedules"][0]["last"]
    assert last["result"] == "woke" and last["how"] == "told"


def test_a_schedule_that_names_an_agent_is_refused_with_none_to_wake(lab):
    _, _, _, schedules = lab
    with pytest.raises(GatewayRefused) as refused:
        schedules.add({**KNOWLEDGE, "agent": "Hub"}, "operator")
    assert "no persistent agents" in str(refused.value)
