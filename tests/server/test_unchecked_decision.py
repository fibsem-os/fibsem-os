"""A decision its task wants a second look on, made with no call to a
subagent whose file says it is one, goes on the review list
(`fibsem.server.agent.unchecked`)."""

import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from fibsem.ai.agent.files import AgentFiles
from fibsem.server.agent.review import store_of
from fibsem.server.agent.unchecked import TITLE, flag_unchecked_decision

SESSION = "S1"
# What each subagent's file says its answer is, as the harness copies it onto
# the Agent call's line. The names are any lab's.
LOOKS = ["second-look"]
ASKED = datetime(2026, 11, 30, 8, 0, tzinfo=timezone.utc)


def _request(tmp_path, steps):
    folder = tmp_path / "sessions" / SESSION / "agent"
    folder.mkdir(parents=True)
    with open(folder / f"transcript-{SESSION}.jsonl", "w") as out:
        for seq, (subagent, at, *checks) in enumerate(steps, start=1):
            line = {"t": at.isoformat(), "kind": "step", "text": "x", "seq": seq}
            if subagent:
                line["subagent"] = subagent
            if checks:
                line["checks"] = checks[0]
            out.write(json.dumps(line) + "\n")
    files = AgentFiles(
        lambda: None, folder=lambda sid: tmp_path / "sessions" / sid / "agent"
    )
    state = SimpleNamespace(
        auth=SimpleNamespace(agent_session={"session_id": SESSION}),
        agent_files=files,
    )
    return SimpleNamespace(app=SimpleNamespace(state=state))


def _flag(request):
    return flag_unchecked_decision(
        request, lambda: None, "Lamella-03", "Setup Lamella Position", ASKED
    )


def test_a_decision_with_no_second_look_is_flagged(tmp_path):
    request = _request(
        tmp_path,
        [
            # a second look, but before this question was asked: another site's
            ("a-checker", ASKED - timedelta(minutes=5), LOOKS),
            (None, ASKED),
            # a subagent after it, but not a second look
            ("a-finder", ASKED + timedelta(minutes=1)),
            ("a-veto", ASKED + timedelta(minutes=1), ["veto"]),
        ],
    )
    added = _flag(request)
    assert added is not None and added["title"] == TITLE
    assert added["level"] == "check" and added["item_name"] == "Lamella-03"
    store = store_of(request, lambda: None)
    assert [i["title"] for i in store.current(SESSION)] == [TITLE]


def test_a_decision_a_second_look_saw_is_not_flagged_whatever_its_name(tmp_path):
    request = _request(
        tmp_path, [("renamed-reviewer", ASKED + timedelta(minutes=1), LOOKS)]
    )
    assert _flag(request) is None


def test_a_naive_asked_time_is_read_as_this_machine_s(tmp_path):
    request = _request(tmp_path, [("a-checker", ASKED + timedelta(minutes=1), LOOKS)])
    naive = ASKED.astimezone().replace(tzinfo=None)
    assert (
        flag_unchecked_decision(
            request, lambda: None, "L", "Setup Lamella Position", naive
        )
        is None
    )


def test_no_session_flags_nothing(tmp_path):
    request = _request(tmp_path, [])
    request.app.state.auth.agent_session = {}
    assert _flag(request) is None


def test_only_a_pending_question_the_playbook_names_wants_a_second_look():
    from fibsem.ai.agent.review_rules import SecondLook
    from fibsem.server.app_routes import _second_look_asked
    from fibsem.workflows.proposals import Proposal

    area = Proposal(kind="alignment_area", created_at=ASKED)
    poi = Proposal(kind="point_of_interest", created_at=ASKED)
    item = SimpleNamespace(
        name="Lamella-03", current_proposals=lambda task: [poi, area]
    )
    experiment = SimpleNamespace(get_item_by_id=lambda item_id: item)
    context = SimpleNamespace(_experiment=experiment)
    looks = [SecondLook("setup", "alignment_area")]

    def asked(task, proposal_id, wanted=looks):
        body = SimpleNamespace(item_id="i", task_name=task)
        return _second_look_asked(context, wanted, body, proposal_id)

    assert asked("Setup Lamella Position", area.id) == ("Lamella-03", ASKED)
    assert asked("Setup Lamella Position", "") == ("Lamella-03", ASKED)
    assert asked("Setup Lamella Position", poi.id) is None
    assert asked("Rough Milling", area.id) is None
    # A playbook that names none wants none.
    assert asked("Setup Lamella Position", area.id, []) is None


def test_a_site_placement_wants_a_second_look_under_the_shipped_playbook(
    tmp_path, monkeypatch
):
    from fibsem.ai.agent import harness, playbooks
    from fibsem.server.app_routes import _second_look_asked
    from fibsem.workflows.proposals import SITE_PLACEMENT, Proposal

    placement = Proposal(kind=SITE_PLACEMENT, created_at=ASKED)
    item = SimpleNamespace(
        name="Lamella-03", current_proposals=lambda task: [placement]
    )
    experiment = SimpleNamespace(get_item_by_id=lambda item_id: item)
    context = SimpleNamespace(_experiment=experiment)
    monkeypatch.setenv("FIBSEM_HOME", str(tmp_path / "home"))
    looks = playbooks.load("autolamella", harness.find_checkout()).second_look
    body = SimpleNamespace(item_id="i", task_name="Setup Lamella Position")

    assert _second_look_asked(context, looks, body, placement.id) == (
        "Lamella-03",
        ASKED,
    )


def test_a_session_kept_on_an_agent_server_is_checked_there(tmp_path):
    """The App Server, told the session only, puts the question on the record;
    the Agent Server that keeps the transcript checks it when it is relayed."""
    from fibsem.server.auth import AuthConfig
    from fibsem.server.agent.host import AgentHost
    from fibsem.server.agent.review import store_in
    from fibsem.workflows.events.kinds import AGENT_SECOND_LOOK_DUE

    request = _request(tmp_path, [])
    request.app.state.auth.agent_session = {"session_id": SESSION, "record_at": "host"}
    told = []
    added = flag_unchecked_decision(
        request,
        lambda: None,
        "Lamella-03",
        "Setup Lamella Position",
        ASKED,
        emit=lambda kind, payload, actor=None: told.append((kind, payload)),
    )
    assert added is None
    assert store_of(request, lambda: None).current(SESSION) == []
    [(kind, due)] = told
    assert kind == AGENT_SECOND_LOOK_DUE and due["session_id"] == SESSION

    # On the Agent Server: its own transcript shows no second look.
    auth = AuthConfig("t", agent_session={"session_id": SESSION})
    host = AgentHost(auth, tmp_path / "host")
    host.files = request.app.state.agent_files
    host.state = SimpleNamespace(agent_files=host.files)
    host.relayed({"kind": kind, "payload": due}, "Scope 1")
    assert [
        i["title"] for i in store_in(host.state, lambda: None).current(SESSION)
    ] == [TITLE]
    # Another session's question is not this one's.
    host.relayed({"kind": kind, "payload": {**due, "session_id": "S2"}}, "Scope 1")
    assert len(store_in(host.state, lambda: None).current(SESSION)) == 1
    # What the instrument records of this session is already on its record here.
    seq = host.buffer.wait_for()["latest_seq"]
    started = {"kind": "agent_session_started", "payload": {"session_id": SESSION}}
    host.relayed(started, "Scope 1")
    assert host.buffer.wait_for()["latest_seq"] == seq
    host.close()
