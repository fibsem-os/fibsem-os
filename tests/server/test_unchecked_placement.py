"""A Setup placement decided with no quick reviewer or Verifier call goes
on the review list (`fibsem.server.agent.unchecked`)."""

import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from fibsem.server.agent.files import AgentFiles
from fibsem.server.agent.review import store_of
from fibsem.server.agent.unchecked import TITLE, flag_unchecked_placement

SESSION = "S1"
ASKED = datetime(2026, 11, 30, 8, 0, tzinfo=timezone.utc)


def _request(tmp_path, steps):
    folder = tmp_path / "sessions" / SESSION / "agent"
    folder.mkdir(parents=True)
    with open(folder / f"transcript-{SESSION}.jsonl", "w") as out:
        for seq, (subagent, at) in enumerate(steps, start=1):
            line = {"t": at.isoformat(), "kind": "step", "text": "x", "seq": seq}
            if subagent:
                line["subagent"] = subagent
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
    return flag_unchecked_placement(
        request, lambda: None, "Lamella-03", "Setup Lamella Position", ASKED
    )


def test_a_placement_with_no_check_is_flagged(tmp_path):
    # a Verifier call, but before this placement was asked: another site's
    request = _request(
        tmp_path,
        [("autolamella-verifier", ASKED - timedelta(minutes=5)), (None, ASKED)],
    )
    added = _flag(request)
    assert added is not None and added["title"] == TITLE
    assert added["level"] == "check" and added["item_name"] == "Lamella-03"
    store = store_of(request, lambda: None)
    assert [i["title"] for i in store.current(SESSION)] == [TITLE]


def test_a_placement_the_reviewer_saw_is_not_flagged(tmp_path):
    request = _request(
        tmp_path, [("autolamella-reviewer", ASKED + timedelta(minutes=1))]
    )
    assert _flag(request) is None


def test_a_naive_asked_time_is_read_as_this_machine_s(tmp_path):
    request = _request(
        tmp_path, [("autolamella-verifier", ASKED + timedelta(minutes=1))]
    )
    naive = ASKED.astimezone().replace(tzinfo=None)
    assert (
        flag_unchecked_placement(
            request, lambda: None, "L", "Setup Lamella Position", naive
        )
        is None
    )


def test_no_session_flags_nothing(tmp_path):
    request = _request(tmp_path, [])
    request.app.state.auth.agent_session = {}
    assert _flag(request) is None


def test_only_a_pending_setup_alignment_area_is_a_placement():
    from fibsem.server.app_routes import _placement_asked

    area = SimpleNamespace(
        kind="alignment_area", pending=True, id="p1", created_at=ASKED
    )
    poi = SimpleNamespace(
        kind="point_of_interest", pending=True, id="p2", created_at=ASKED
    )
    item = SimpleNamespace(
        name="Lamella-03", current_proposals=lambda task: [poi, area]
    )
    experiment = SimpleNamespace(get_item_by_id=lambda item_id: item)
    context = SimpleNamespace(_experiment=experiment)

    assert _placement_asked(context, "i", "Setup Lamella Position", "p1") == (
        "Lamella-03",
        ASKED,
    )
    assert _placement_asked(context, "i", "Setup Lamella Position", "p2") is None
    assert _placement_asked(context, "i", "Rough Milling", "p1") is None
