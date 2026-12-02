"""The operator token and the operator's routes: what the agent chip and card do,
from the web page or a script, and nothing the agent's token can reach."""

import base64
import os
import re
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from fibsem.acting import OPERATOR
from fibsem.ai.agent.session import MESSAGE_LIMIT
from fibsem.api import operator_token
from fibsem.api.headers import EVIDENCE_HEADER
from fibsem.api.operator_token import (
    load_operator_token,
    new_operator_token,
)
from fibsem.applications.autolamella.server.context import (
    AutoLamellaAppContext,
)
from fibsem.applications.session import AppSession
from fibsem.server import AuthConfig, files
from fibsem.server.access.levels import AgentLevel
from fibsem.server.hosting import AppServerHost
from fibsem.workflows.actions import ACTION, NOTE
from tests.autolamella.test_select_position_asks import (  # noqa: F401
    SETUP,
    _experiment,
    microscope,
)
from tests.waiting import free_port

os.environ.setdefault("FIBSEM_SIM_NO_DELAY", "1")


def _bearer(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def server(microscope, tmp_path):  # noqa: F811
    """An App Server over a windowless session, the agent at Watch."""
    session = AppSession()
    session.microscope = microscope
    session.experiment = _experiment(tmp_path / "exp", microscope)
    session.start_recording()
    session.agent_auth = AuthConfig.generate(level=AgentLevel.WATCH)
    session.app_server = AppServerHost(
        session,
        lambda: AutoLamellaAppContext(session),
        port=free_port(),
        discovery_path=tmp_path / "app-server.json",
        serve_microscope=False,
    )
    assert session.app_server.start()
    with httpx.Client(base_url=session.app_server.url, timeout=30) as client:
        client.session = session
        client.config = session.agent_auth
        client.operator = _bearer(session.agent_auth.operator_token)
        client.agent = _bearer(session.agent_auth.token)
        yield client
    session.app_server.stop()
    session.stop_recording()


def _notes(server):
    events = server.get("/app/events", headers=server.operator).json()["events"]
    return [e for e in events if e["kind"] == NOTE]


def test_the_token_is_kept_between_launches(tmp_path):
    path = tmp_path / "operator-token.json"
    token = load_operator_token(path)
    assert load_operator_token(path) == token
    assert new_operator_token(path) != token
    assert load_operator_token(path) != token


def test_two_launches_making_the_token_at_once_get_the_same_one(tmp_path, monkeypatch):
    # The other launch saved its token after this one looked for one.
    path = tmp_path / "operator-token.json"
    theirs = new_operator_token(path)
    read = operator_token.read_operator_token
    looked = []

    def read_before_it_was_saved(p=None):
        looked.append(p)
        return None if len(looked) == 1 else read(p)

    monkeypatch.setattr(operator_token, "read_operator_token", read_before_it_was_saved)
    assert load_operator_token(path) == theirs
    assert read(path) == theirs


def test_the_server_takes_the_install_token(server, tmp_path):
    assert server.config.operator_token == load_operator_token(
        tmp_path / "operator-token.json"
    )


@pytest.mark.parametrize("who, status", [("agent", 403), ("nobody", 401)])
def test_only_the_operator_reaches_the_operator_routes(server, who, status):
    headers = {
        "agent": server.agent,
        "nobody": _bearer("wrong"),
    }[who]
    answer = server.put("/app/agent/level", headers=headers, json={"level": "drive"})
    assert answer.status_code == status, answer.text
    assert server.config.level is AgentLevel.WATCH


def test_the_operator_reaches_the_agents_routes_whatever_its_level(server):
    assert server.get("/capabilities", headers=server.operator).status_code == 200
    assert server.get("/app/events", headers=server.operator).status_code == 200
    # Drive's route at Watch, with no reason: the operator's own stop.
    answer = server.post("/app/workflow/stop", headers=server.operator, json={})
    assert answer.status_code == 200, answer.text
    # Not served here: the page reads why.
    answer = server.get("/microscope", headers=server.operator)
    assert answer.json()["detail"]["error_type"] == "microscope_off"
    # Reading is not the agent being heard from.
    assert server.config.seconds_since_seen() is None


def test_the_operator_reads_what_the_agent_runs_with(server):
    assert (
        server.get("/app/agent/customisation", headers=server.agent).status_code == 403
    )
    answer = server.get("/app/agent/customisation", headers=server.operator)
    assert answer.status_code == 200, answer.text
    found = answer.json()
    tools = {tool["name"]: tool for tool in found["tools"]}
    assert tools["beam_acquire_image"]["category"] == "Imaging"
    assert tools["beam_acquire_image"]["hardware"] is True
    assert tools["stage_get_position"]["level"] == "watch"
    assert {tool["category"] for tool in found["tools"]} <= set(found["categories"])
    assert found["skills"][0]["name"] == "fibsem-agent"
    assert all(skill["description"] for skill in found["skills"])
    assert all(agent["description"] for agent in found["specialists"])
    assert "profiles" not in found
    assert any(row["device"] == "Chamber" for row in found["never"])


def test_the_operator_reads_what_the_microscope_is(microscope, tmp_path):  # noqa: F811
    session = AppSession()
    session.microscope = microscope
    session.agent_auth = AuthConfig.generate(level=AgentLevel.WATCH)
    host = AppServerHost(
        session,
        lambda: AutoLamellaAppContext(session),
        port=free_port(),
        discovery_path=tmp_path / "app-server.json",
        serve_microscope=True,
    )
    assert host.start()
    operator = _bearer(session.agent_auth.operator_token)
    try:
        with httpx.Client(base_url=host.url, timeout=30) as client:
            # What it is, its state and what it has: the page's Microscope panel.
            assert client.get("/microscope", headers=operator).json()["manufacturer"]
            state = client.get("/microscope/state", headers=operator).json()
            assert "stage_position" in state["microscope_state"]
            # What it has, and a device's values.
            assert client.get("/microscope/devices", headers=operator).json()
            assert client.get("/microscope/services", headers=operator).json()
            values = client.get("/microscope/devices/stage/values", headers=operator)
            assert values.status_code == 200, values.text
            assert session.agent_auth.seconds_since_seen() is None
    finally:
        host.stop()


def test_a_message_goes_on_the_record_as_the_operators(server):
    answer = server.post(
        "/app/agent/messages", headers=server.operator, json={"text": "how's 01?"}
    )
    assert answer.status_code == 201, answer.text
    message_id = answer.json()["id"]
    note = _notes(server)[-1]
    assert note["payload"]["id"] == message_id
    assert note["payload"]["text"] == "how's 01?"
    assert str(note["actor"]).startswith(str(OPERATOR))


def test_a_message_to_a_running_subagent_names_its_run_and_is_plain(server):
    body = {"text": "/now look at square C", "run": "toolu_01AbC"}
    answer = server.post("/app/agent/messages", headers=server.operator, json=body)
    assert answer.status_code == 201, answer.text
    note = _notes(server)[-1]
    assert note["payload"]["run"] == "toolu_01AbC"
    assert note["payload"]["text"] == body["text"]
    # Not a stop of the lead's turn: it is for the subagent.
    assert not note["payload"].get("interrupt")


def test_a_stop_message_is_marked_to_interrupt_and_a_plain_one_is_not(server):
    for text, interrupt in (("/now look at 01", True), ("look at 01", False)):
        answer = server.post(
            "/app/agent/messages", headers=server.operator, json={"text": text}
        )
        assert answer.status_code == 201, answer.text
        note = _notes(server)[-1]
        assert note["payload"]["text"] == text
        assert bool(note["payload"].get("interrupt")) is interrupt, text


def test_interrupt_now_goes_on_the_record_as_the_operators(server):
    answer = server.post("/app/agent/messages/ab12/interrupt", headers=server.operator)
    assert answer.status_code == 200, answer.text
    assert answer.json() == {"id": "ab12"}
    events = server.get("/app/events", headers=server.operator).json()["events"]
    action = [e for e in events if e["kind"] == ACTION][-1]
    assert action["payload"]["interrupts"] == "ab12"
    assert str(action["actor"]).startswith(str(OPERATOR))


@pytest.mark.parametrize(
    "body", [{}, {"text": "  "}, {"text": "x" * (MESSAGE_LIMIT + 1)}]
)
def test_an_empty_or_long_message_is_refused(server, body):
    answer = server.post("/app/agent/messages", headers=server.operator, json=body)
    assert answer.status_code == 422


def _marked_image(server) -> str:
    """A FIB image saved in the experiment, as the viewer opens one."""
    from fibsem.structures.settings import BeamType, ImageSettings

    image = server.session.microscope.imaging.acquire(
        image_settings=ImageSettings(
            resolution=(128, 96), hfw=80e-6, beam_type=BeamType.ION
        )
    )
    image.save(os.path.join(str(server.session.experiment.path), "ref_fib.tif"))
    return "ref_fib.tif"


def test_a_message_carries_the_image_the_operator_marked(server):
    image = _marked_image(server)
    marks = {
        "points": [{"x": 64, "y": 48, "label": "target"}],
        "areas": [{"x": 80, "y": 50, "width": 20, "height": 10, "label": "keep clear"}],
        "lines": [{"x1": 10, "y1": 10, "x2": 40, "y2": 30, "arrow": True}],
    }
    answer = server.post(
        "/app/agent/messages",
        headers=server.operator,
        json={"text": "mill here", "evidence": {"image": image, "marks": marks}},
    )
    assert answer.status_code == 201, answer.text
    evidence_id = answer.json()["evidence_id"]
    events = server.get("/app/events", headers=server.operator).json()["events"]
    (kept,) = [e for e in events if e["kind"] == "evidence"]
    assert str(kept["actor"]).startswith(str(OPERATOR))
    assert kept["payload"]["by"] == "operator"
    # The centre pixel is where the image was taken.
    point = kept["payload"]["marks"]["points"][0]
    taken = server.session.microscope.stage.position.get_value()
    assert point["stage"]["x"] == pytest.approx(taken.x, abs=1e-6)
    assert point["stage"]["y"] == pytest.approx(taken.y, abs=1e-6)
    assert "stage1" in kept["payload"]["marks"]["lines"][0]
    note = _notes(server)[-1]
    assert note["payload"]["evidence"] == evidence_id
    # The page reads it back as the operator's.
    read = server.get(f"/app/agent/evidence/{evidence_id}", headers=server.operator)
    assert read.json()["by"] == "operator"


def test_marks_on_a_stack_s_plane_read_back_on_that_plane(server):
    from tests.fixtures.fm_stacks import planes_stack

    planes_stack(os.path.join(str(server.session.experiment.path), "stack.ome.tiff"))
    marks = {"points": [{"x": 80, "y": 20, "z": 2, "label": "POI"}, {"x": 5, "y": 5}]}
    answer = server.post(
        "/app/agent/messages",
        headers=server.operator,
        json={"text": "", "evidence": {"image": "stack.ome.tiff", "marks": marks}},
    )
    assert answer.status_code == 201, answer.text
    read = server.get(
        f"/app/agent/evidence/{answer.json()['evidence_id']}", headers=server.operator
    ).json()
    assert read["plane"] == 2
    # The image to mark in reply is the stack itself.
    assert read["source"] == "stack.ome.tiff"
    assert [p.get("z") for p in read["marks"]["points"]] == [2, None]


@pytest.mark.parametrize(
    "marks",
    [
        {"points": [{"x": 1, "y": 1, "label": "x" * 33}]},
        {"points": [{"x": 1, "y": 1, "shape": "star"}]},
        {"polygons": []},
    ],
)
def test_bad_marks_send_nothing(server, marks):
    image = _marked_image(server)
    before = len(_notes(server))
    answer = server.post(
        "/app/agent/messages",
        headers=server.operator,
        json={"text": "here", "evidence": {"image": image, "marks": marks}},
    )
    assert answer.status_code == 422, answer.text
    assert len(_notes(server)) == before


def test_marks_may_be_the_whole_message_and_a_measured_line_says_its_length(server):
    image = _marked_image(server)
    answer = server.post(
        "/app/agent/messages",
        headers=server.operator,
        json={
            "text": "",
            "evidence": {
                "image": image,
                "marks": {
                    "lines": [{"x1": 0, "y1": 0, "x2": 32, "y2": 0, "measure": True}]
                },
            },
        },
    )
    assert answer.status_code == 201, answer.text
    events = server.get("/app/events", headers=server.operator).json()["events"]
    (kept,) = [e for e in events if e["kind"] == "evidence"]
    # 128 px across 80 µm: 32 px is 20 µm.
    assert kept["payload"]["marks"]["lines"][0]["label"] == "20 µm"


def test_channels_are_for_a_fluorescence_stack(server):
    answer = server.post(
        "/app/agent/messages",
        headers=server.operator,
        json={
            "text": "here",
            "evidence": {"image": _marked_image(server), "channels": ["GFP"]},
        },
    )
    assert answer.status_code == 422
    assert "fluorescence" in answer.json()["detail"]["message"]


def test_the_operator_sets_the_level_and_stops_the_agent(server):
    answer = server.put(
        "/app/agent/level", headers=server.operator, json={"level": "Drive"}
    )
    assert answer.status_code == 200, answer.text
    assert server.config.level is AgentLevel.DRIVE
    state = server.get("/app/agent", headers=server.operator).json()
    assert state["level"] == "drive" and not state["stopped"]
    assert state["chip"] == "Agent: Driving"

    answer = server.post("/app/agent/stop", headers=server.operator)
    assert answer.status_code == 200, answer.text
    assert answer.json()["level"] == "watch"
    assert server.config.level is AgentLevel.WATCH and server.config.stopped


def test_a_level_that_isnt_one_is_refused(server):
    answer = server.put(
        "/app/agent/level", headers=server.operator, json={"level": "sometimes"}
    )
    assert answer.status_code == 422
    assert answer.json()["detail"]["error_type"] == "bad_level"


SUPERVISE = {
    "tool": "protocol_set_supervision",
    "arguments": {"task_name": SETUP, "supervise": True},
}


def _file(server):
    server.put("/app/agent/level", headers=server.operator, json={"level": "assist"})
    answer = server.post(
        "/app/agent/requests",
        headers=server.agent,
        json={"actions": [SUPERVISE], "reason": "watch the setup"},
    )
    assert answer.status_code == 202, answer.text
    return answer.json()["request_id"]


def test_the_agent_cannot_approve_its_own_request(server):
    request_id = _file(server)
    answer = server.post(
        f"/app/agent/requests/{request_id}/approve", headers=server.agent
    )
    assert answer.status_code == 403
    state = server.get("/app/agent", headers=server.operator).json()
    assert state["request"]["request_id"] == request_id
    assert state["chip"] == "Agent asks"


def test_the_operator_approves_a_request(server):
    request_id = _file(server)
    answer = server.post(
        f"/app/agent/requests/{request_id}/approve", headers=server.operator
    )
    assert answer.status_code == 200, answer.text
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        status = server.get(
            f"/app/agent/requests/{request_id}", headers=server.agent
        ).json()["status"]
        if status != "applying":
            break
        time.sleep(0.05)
    assert status == "applied"


def test_the_operator_rejects_a_request_with_a_reason(server):
    request_id = _file(server)
    answer = server.post(
        f"/app/agent/requests/{request_id}/reject",
        headers=server.operator,
        json={"reason": "not yet"},
    )
    assert answer.status_code == 200, answer.text
    request = server.get(f"/app/agent/requests/{request_id}", headers=server.agent)
    assert request.json()["status"] == "rejected"
    # Deciding it twice is refused, as in the window.
    again = server.post(
        f"/app/agent/requests/{request_id}/reject", headers=server.operator
    )
    assert again.status_code >= 400


def test_a_new_token_revokes_the_old_one(server):
    old = server.operator
    server.session.app_server.new_operator_token()
    assert server.get("/app/agent", headers=old).status_code == 401
    new = _bearer(server.config.operator_token)
    assert server.get("/app/agent", headers=new).status_code == 200


def test_the_card_s_rows_read_as_a_conversation(server):
    server.post(
        "/app/agent/messages", headers=server.operator, json={"text": "how's 01?"}
    )
    message_id = _notes(server)[-1]["payload"]["id"]
    server.session.recorder.buffer.append(
        NOTE, {"text": "01 is **fine**", "reply_to": message_id}, actor="agent"
    )
    rows = server.get("/app/agent/recent", headers=server.operator).json()["rows"]
    assert [(row["kind"], row["text"]) for row in rows[-2:]] == [
        ("you", "how's 01?"),
        ("message", "01 is **fine**"),
    ]
    assert server.get("/app/agent/recent", headers=server.agent).status_code == 403


def test_the_agent_s_state_names_the_experiment(server):
    state = server.get("/app/agent", headers=server.operator).json()
    assert state["experiment"] == os.path.basename(server.session.experiment.path)
    assert state["request"] is None
    # Doing nothing on the microscope, and the levels as the card's menu has them.
    assert state["now"] is None
    assert [(level["name"], level["tip"]) for level in state["levels"]][1:3] == [
        ("Watch", "Read only"),
        ("Assist", "Asks first"),
    ]


def test_evidence_names_its_image_for_the_files_panel(server):
    import io

    from PIL import Image

    from fibsem.ai.agent import evidence as evidence_record

    root = str(server.session.experiment.path)
    buffer = io.BytesIO()
    Image.new("L", (32, 16)).save(buffer, "PNG")
    record = evidence_record.save(
        lambda: root, upload=base64.b64encode(buffer.getvalue()).decode()
    )
    answer = server.get(
        f"/app/agent/evidence/{record['evidence_id']}", headers=server.operator
    ).json()
    assert answer["path"] == record["evidence_id"]
    assert answer["preview"]["full_width"] == 32
    # Drawn from no image: the picture itself is marked in reply.
    assert answer["source"] == answer["path"]
    image = _marked_image(server)
    drawn = evidence_record.save(
        lambda: root, upload=base64.b64encode(buffer.getvalue()).decode(), source=image
    )
    answer = server.get(
        f"/app/agent/evidence/{drawn['evidence_id']}", headers=server.operator
    ).json()
    assert answer["source"] == image


def test_missing_evidence_is_not_found(server):
    answer = server.get("/app/agent/evidence/0123abcd", headers=server.operator)
    assert answer.status_code == 404


def test_the_card_s_picture_as_the_session_drew_it(server):
    # Nothing waiting, no picture.
    assert (
        server.get("/app/agent/pictures/request", headers=server.operator).status_code
        == 404
    )
    server.session.agent.set_picture("request", b"\x89PNG fake", "Ion beam")
    state = server.get("/app/agent", headers=server.operator).json()
    assert state["pictures"]["request"]["image"] is True
    picture = server.get("/app/agent/pictures/request", headers=server.operator).json()
    assert base64.b64decode(picture["image_b64_png"]) == b"\x89PNG fake"
    assert picture["caption"] == "Ion beam"
    # Only a caption: why there is no picture.
    server.session.agent.set_picture("request", None, "No ion image yet")
    state = server.get("/app/agent", headers=server.operator).json()
    assert state["pictures"]["request"] == {
        "caption": "No ion image yet",
        "image": False,
        "version": state["pictures"]["request"]["version"],
    }
    server.session.agent.set_picture("request", None)
    assert server.get("/app/agent", headers=server.operator).json()["pictures"] == {}


def test_the_session_draws_a_waiting_request_without_a_window(server):
    """Headless, the chat page shows the same picture the card
    would: the session draws it as the request is filed."""
    from fibsem.structures.image import FibsemImage
    from fibsem.structures.settings import BeamType

    server.session.images.set(
        FibsemImage.generate_blank_image(resolution=(300, 200), hfw=100e-6),
        BeamType.ION,
    )
    server.session.agent.keep_pictures()
    try:
        server.put(
            "/app/agent/level", headers=server.operator, json={"level": "assist"}
        )
        answer = server.post(
            "/app/agent/requests",
            headers=server.agent,
            json={
                "actions": [{"tool": "item_add", "arguments": {}}],
                "reason": "a lamella where the stage is",
            },
        )
        assert answer.status_code == 202, answer.text
        deadline = time.monotonic() + 10
        while server.session.agent.picture("request") is None:
            assert time.monotonic() < deadline, "no picture was drawn"
            time.sleep(0.1)
        picture = server.get(
            "/app/agent/pictures/request", headers=server.operator
        ).json()
        assert base64.b64decode(picture["image_b64_png"]).startswith(b"\x89PNG")
        assert picture["caption"].startswith("FIB")
        server.post(
            f"/app/agent/requests/{answer.json()['request_id']}/reject",
            headers=server.operator,
            json={"reason": "not now"},
        )
        deadline = time.monotonic() + 10
        while server.session.agent.picture("request") is not None:
            assert time.monotonic() < deadline, "the picture stayed up"
            time.sleep(0.1)
    finally:
        server.session.agent.stop_pictures()


def test_the_connect_text_is_the_card_s(server):
    from fibsem.server.agent.setup import setup_text

    answer = server.get("/app/agent/connect", headers=server.operator)
    # The card's text points the agent at the gateway, where it pairs.
    assert answer.json()["text"] == setup_text(server.session.app_server.connect_url)
    assert server.get("/app/agent/connect", headers=server.agent).status_code == 403


def _asked(server):
    """A Setup point of interest the run is stopped on."""
    from fibsem.structures.settings import Point
    from fibsem.workflows.proposals import POINT_OF_INTEREST, Proposal
    from fibsem.workflows.status import TaskStatus

    experiment = server.session.experiment
    lamella = experiment.positions[0]
    lamella.task_state.name = SETUP
    lamella.task_state.task_id = "run-1"
    lamella.task_state.status = TaskStatus.InProgress
    proposal = Proposal(
        kind=POINT_OF_INTEREST,
        values={"poi": Point(0.0, 0.0)},
        provenance={"task_id": "run-1"},
    )
    assert experiment.ask_proposal(lamella.id, SETUP, proposal)
    return lamella, proposal


def _suggest(server, lamella, proposal, values=None):
    """The agent files the decision it would make, alone in a request."""
    decide = {
        "item_id": lamella.id,
        "task_name": SETUP,
        "proposal_id": proposal.id,
        "outcome": "Confirmed",
        "values": values or {"poi": {"x": 1e-6, "y": 0.0}},
    }
    return server.post(
        "/app/agent/requests",
        headers=server.agent,
        json={
            "actions": [{"tool": "proposal_decide", "arguments": decide}],
            "reason": "1 µm right",
        },
    )


def test_the_operator_approves_the_agent_s_suggestion(server):
    from fibsem.structures.settings import Point
    from fibsem.workflows.proposals import DecisionOutcome

    server.config.level = AgentLevel.ASSIST
    lamella, proposal = _asked(server)
    filed = _suggest(server, lamella, proposal)
    assert filed.status_code == 202, filed.text
    request_id = filed.json()["request_id"]
    shown = server.get("/app/agent", headers=server.operator).json()
    assert shown["chip"] == "Agent suggests"
    assert shown["request"]["request_id"] == request_id
    path = f"/app/agent/requests/{request_id}/approve"
    assert server.post(path, headers=server.agent).status_code == 403
    assert server.post(path, headers=server.operator).status_code == 200
    done = server.session.agent.requests.wait(request_id, timeout=10)
    assert done.status == "applied", done.results
    # The agent's decision, as it suggested, which the operator approved.
    decision = proposal.current
    assert decision.outcome is DecisionOutcome.Confirmed
    assert decision.actor.kind.value == "agent"
    assert decision.values["poi"] == Point(1e-6, 0.0)
    assert done.decided_by.startswith("operator")


def test_the_operator_rejects_the_agent_s_suggestion(server):
    server.config.level = AgentLevel.ASSIST
    lamella, proposal = _asked(server)
    request_id = _suggest(server, lamella, proposal).json()["request_id"]
    answer = server.post(
        f"/app/agent/requests/{request_id}/reject",
        headers=server.operator,
        json={"reason": "that is the trench"},
    )
    assert answer.status_code == 200, answer.text
    assert proposal.pending
    rejected = server.session.agent.requests.get(request_id)
    assert rejected.status == "rejected"
    assert rejected.reject_reason == "that is the trench"


def test_deciding_the_proposal_another_way_cancels_the_suggestion(server):
    from fibsem.workflows.proposals import Decision, DecisionOutcome

    server.config.level = AgentLevel.ASSIST
    lamella, proposal = _asked(server)
    request_id = _suggest(server, lamella, proposal).json()["request_id"]
    decided = server.session.experiment.decide(
        lamella.id,
        SETUP,
        Decision(
            outcome=DecisionOutcome.Rejected,
            actor="operator:op",
            reason="not here",
            proposal_id=proposal.id,
        ),
    )
    assert decided.applied, decided.reason
    cancelled = server.session.agent.requests.get(request_id)
    assert cancelled.status == "cancelled"
    assert "decided another way" in cancelled.cancel_reason
    assert server.get("/app/agent", headers=server.operator).json()["request"] is None


def test_at_drive_a_request_is_only_a_suggestion(server):
    server.config.level = AgentLevel.DRIVE
    lamella, proposal = _asked(server)
    move = server.post(
        "/app/agent/requests",
        headers=server.agent,
        json={
            "actions": [
                {"tool": "stage_move_relative", "arguments": {"dx": 1e-6, "dy": 0.0}}
            ],
            "reason": "nudge",
        },
    )
    assert move.status_code == 403, move.text
    assert move.json()["detail"]["error_type"] == "level"
    assert _suggest(server, lamella, proposal).status_code == 202


def test_a_suggestion_that_could_not_be_approved_is_refused_when_filed(server):
    server.config.level = AgentLevel.ASSIST
    lamella, proposal = _asked(server)
    foreign = _suggest(server, lamella, proposal, values={"milling_config": {}})
    assert foreign.status_code == 422, foreign.text
    assert foreign.json()["detail"]["error_type"] == "invalid_value"
    stale = _suggest(server, lamella, SimpleNamespace(id="gone"))
    assert stale.status_code == 422, stale.text
    assert server.session.agent.requests.pending() is None


def test_the_operator_reads_the_agents_session(server):
    assert server.get("/app/agent", headers=server.operator).json()["session"] is None
    server.post(
        "/app/agent/session",
        headers=server.agent,
        json={
            "model": "claude-opus",
            "goal": "Mill 01",
            "spent_usd": 1.5,
            "code": True,
        },
    )
    answer = server.get("/app/agent", headers=server.operator).json()
    # The goal and the budget are the side panel's: the line keeps the rest.
    assert re.fullmatch(
        r"claude-opus · code mode · started \d\d:\d\d", answer["session"]
    )
    assert answer["budget_low"] is False
    server.post(
        "/app/agent/session",
        headers=server.agent,
        json={"budget_usd": 5, "spent_usd": 4.1, "checklist": [{"text": "Mill 01"}]},
    )
    assert (
        server.get("/app/agent", headers=server.operator).json()["budget_low"] is True
    )
    session = server.get("/app/agent/session", headers=server.operator).json()[
        "session"
    ]
    assert session["goal"] == "Mill 01"
    assert session["checklist"] == [{"text": "Mill 01", "state": "open"}]


def _asked(server):
    from fibsem.structures.settings import Point
    from fibsem.workflows.proposals import POINT_OF_INTEREST, Proposal
    from fibsem.workflows.status import TaskStatus

    lamella = server.session.experiment.positions[0]
    lamella.task_state.name = SETUP
    lamella.task_state.task_id = "run-1"
    lamella.task_state.status = TaskStatus.InProgress
    proposal = Proposal(
        kind=POINT_OF_INTEREST,
        values={"poi": Point(0.0, 0.0)},
        provenance={"task_id": "run-1"},
    )
    assert server.session.experiment.ask_proposal(lamella.id, SETUP, proposal)
    return lamella, proposal


@pytest.mark.parametrize("who", ["operator", "agent"])
def test_a_decision_is_recorded_as_whoever_decided(server, who):
    from fibsem.acting import Actor

    lamella, proposal = _asked(server)
    server.config.level = AgentLevel.DRIVE
    answer = server.post(
        "/app/workflow/decide",
        headers=getattr(server, who),
        json={
            "item_id": lamella.id,
            "task_name": SETUP,
            "proposal_id": proposal.id,
            "outcome": "Confirmed",
            "actor": "claude",
        },
    )
    assert answer.status_code == 200, answer.text
    expected = (
        server.session.experiment.actor()
        if who == "operator"
        else Actor.agent("claude")
    )
    assert proposal.current.actor == expected


def _signer(server, who):
    from fibsem.acting import Actor

    if who == "operator":
        return str(server.session.experiment.actor())
    return str(Actor.agent("remote"))


@pytest.mark.parametrize("who", ["operator", "agent"])
def test_a_grid_verdict_is_signed_by_whoever_judged(server, who):
    from fibsem.workflows.grids import GridRecord

    grid = server.session.experiment.add_grid(GridRecord(name="grid-aspen"))
    server.config.level = AgentLevel.DRIVE
    answer = server.post(
        "/app/experiment/grids/grid-aspen/quality",
        headers=getattr(server, who),
        json={"verdict": "FAILED", "reason": "cracked"},
    )
    assert answer.status_code == 200, answer.text
    assert grid.quality.actor == _signer(server, who)


@pytest.mark.parametrize("who", ["operator", "agent"])
def test_a_lamella_verdict_is_signed_by_whoever_patched_it(server, who):
    lamella = server.session.experiment.positions[0]
    server.config.level = AgentLevel.DRIVE
    read = server.get(
        f"/app/experiment/items/{lamella.name}", headers=getattr(server, who)
    ).json()
    answer = server.post(
        f"/app/experiment/items/{lamella.name}",
        headers=getattr(server, who),
        json={
            # an actor in the patch is not taken at its word
            "patch": {"defect.verdict": "FAILED", "defect.actor": "operator:someone"},
            "version": read["version"],
        },
    )
    assert answer.status_code == 200, answer.text
    assert lamella.defect.actor == _signer(server, who)


def test_a_cleared_lamella_verdict_names_nobody(server):
    lamella = server.session.experiment.positions[0]
    server.config.level = AgentLevel.DRIVE
    for verdict in ("FAILED", "UNASSESSED"):
        read = server.get(
            f"/app/experiment/items/{lamella.name}", headers=server.operator
        ).json()
        answer = server.post(
            f"/app/experiment/items/{lamella.name}",
            headers=server.operator,
            json={"patch": {"defect.verdict": verdict}, "version": read["version"]},
        )
        assert answer.status_code == 200, answer.text
    assert lamella.defect.actor == ""


def test_the_app_answers_what_the_gateway_builds_with(server):
    # The bug report and knowledge entries are the gateway's
    # (`fibsem.gateway.report`, `fibsem.gateway.knowledge`).
    answer = server.get("/app/context", headers=server.operator)

    assert answer.status_code == 200, answer.text
    context = answer.json()
    assert context["experiment"] == str(server.session.experiment.path)
    assert "fibsem_version" in context["system"]
    # At Watch, the agent's token too: a knowledge write asks with it.
    assert server.get("/app/context", headers=server.agent).status_code == 200


def test_the_operator_adds_a_file_to_the_experiment(server):
    root = Path(server.session.experiment.path)

    def upload(name, body=b"# Plan\n", headers=None, **params):
        return server.post(
            "/app/experiment/upload",
            params={"name": name, **params},
            content=body,
            headers=headers or server.operator,
        )

    answer = upload("plan.md")
    assert answer.status_code == 200, answer.text
    assert answer.json()["path"] == "notes/plan.md"
    assert (root / "notes" / "plan.md").read_bytes() == b"# Plan\n"
    # A name already there is kept: the new one is numbered.
    assert upload("plan.md").json()["path"] == "notes/plan-2.md"
    assert upload("../../my plan.md").json()["path"] == "notes/my-plan.md"
    assert upload("plan.md", headers=server.agent).status_code == 403
    refused = upload("report.docx")
    assert refused.status_code == 415
    assert refused.json()["detail"]["error_type"] == "not_taken"
    assert upload("plan.md", dir="../elsewhere").status_code == 403


def _pdf(*pages: str) -> bytes:
    """A PDF with one line of text on each page."""
    count = len(pages)
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(count))
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {count} >>".encode(),
    ]
    font = 3 + 2 * count
    for i, text in enumerate(pages):
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {4 + 2 * i} 0 R"
            f" /Resources << /Font << /F1 {font} 0 R >> >> >>".encode()
        )
        objects.append(
            b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream)
        )
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    out, offsets = b"%PDF-1.4\n", []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        xref,
    )
    return out


def test_the_agent_reads_an_attached_pdf_as_its_text(server):
    answer = server.post(
        "/app/experiment/upload",
        params={"name": "protocol.pdf"},
        content=_pdf("Mill at 30 kV", "Polish at 50 pA"),
        headers=server.operator,
    )
    assert answer.status_code == 200, answer.text
    read = server.get("/app/experiment/files/notes/protocol.pdf", headers=server.agent)
    assert read.status_code == 200, read.text
    text = read.json()["text"]
    assert "Page 1\nMill at 30 kV" in text
    assert "Page 2\nPolish at 50 pA" in text
    # A scan carries no text: the agent is told so, not handed blank pages.
    server.post(
        "/app/experiment/upload",
        params={"name": "scan.pdf"},
        content=_pdf(""),
        headers=server.operator,
    )
    blank = server.get("/app/experiment/files/notes/scan.pdf", headers=server.agent)
    assert blank.status_code == 422
    assert "no text" in blank.json()["detail"]["message"]


def test_a_file_over_the_limit_is_not_kept(server, monkeypatch):
    monkeypatch.setattr(files, "UPLOAD_LIMIT", 10)
    answer = server.post(
        "/app/experiment/upload",
        params={"name": "big.txt"},
        content=b"x" * 11,
        headers=server.operator,
    )
    assert answer.status_code == 413
    assert list((Path(server.session.experiment.path) / "notes").iterdir()) == []


def test_the_agent_says_which_messages_it_has_read(server):
    sent = server.post(
        "/app/agent/messages", headers=server.operator, json={"text": "Skip 04."}
    )
    message_id = sent.json()["id"]

    def mine():
        rows = server.get("/app/agent/recent", headers=server.operator).json()["rows"]
        return [row for row in rows if row["kind"] == "you"][-1]

    assert (mine()["message_id"], mine()["read"]) == (message_id, "")
    read = server.post(
        "/app/agent/read", headers=server.agent, json={"ids": [message_id]}
    )
    assert read.status_code == 200, read.text
    assert mine()["read"]
    for ids in ([], ["not an id"], "ab12"):
        refused = server.post(
            "/app/agent/read", headers=server.agent, json={"ids": ids}
        )
        assert refused.status_code == 422


def _agent_picks(server) -> str:
    """The agent draws two picks on a saved FIB image and cites the drawn
    picture as evidence: its id."""
    image = _marked_image(server)
    marks = {"points": [{"x": 30, "y": 30, "label": "1"}, {"x": 90, "y": 60}]}
    drawn = server.post(
        "/app/experiment/images/drawn",
        headers=server.agent,
        json={"path": image, "marks": marks},
    )
    assert drawn.status_code == 200, drawn.text
    cited = server.post(
        "/app/experiment/evidence",
        headers=server.agent,
        json={"image": drawn.json()["path"]},
    )
    assert cited.status_code == 200, cited.text
    return cited.json()["evidence_id"]


def test_a_drawn_picture_is_marked_on_the_image_it_was_drawn_on(server):
    evidence_id = _agent_picks(server)
    read = server.get(f"/app/agent/evidence/{evidence_id}", headers=server.operator)
    assert read.status_code == 200, read.text
    read = read.json()
    assert read["path"].startswith("drawn/")
    assert read["source"] == "ref_fib.tif"
    # The picks, on that image, to say good or bad of.
    assert [p["label"] for p in read["source_marks"]["points"]] == ["1", ""]


def test_the_operator_says_which_picks_were_wrong(server):
    picks = _agent_picks(server)
    body = {
        "text": "These are on grid bars, try the ones closer to the centre.",
        "evidence": {
            "answers": picks,
            "judged": [
                {"kind": "points", "index": 0, "verdict": "bad"},
                {
                    "kind": "points",
                    "index": 1,
                    "verdict": "good",
                    "moved_to": {"x": 90, "y": 92},
                },
            ],
            "marks": {
                "points": [{"x": 64, "y": 48, "label": "cell 4", "verdict": "good"}],
                "outlines": [
                    {
                        "points": [[10, 10], [20, 10], [15, 20]],
                        "label": "ice",
                        "verdict": "bad",
                    }
                ],
            },
        },
    }
    answer = server.post("/app/agent/messages", headers=server.operator, json=body)
    assert answer.status_code == 201, answer.text
    events = server.get("/app/events", headers=server.operator).json()["events"]
    kept = [e for e in events if e["kind"] == "evidence"][-1]["payload"]
    # Marked on the image the picture was drawn on, no image given.
    assert kept["image"].endswith("ref_fib.tif")
    assert kept["answers"] == picks
    first, second = kept["judged"]
    assert (first["label"], first["verdict"]) == ("1", "bad")
    assert second["moved_px"] == pytest.approx(32)
    # 128 px across 80 µm.
    assert second["moved_m"] == pytest.approx(20e-6)
    assert "stage" in second["moved_to"]
    assert "stage" in kept["marks"]["outlines"][0]
    read = server.get(
        f"/app/agent/evidence/{answer.json()['evidence_id']}", headers=server.operator
    ).json()
    assert read["answers"] == picks and read["judged"][0]["verdict"] == "bad"


def test_good_or_bad_alone_is_a_message(server):
    picks = _agent_picks(server)
    answer = server.post(
        "/app/agent/messages",
        headers=server.operator,
        json={"text": "", "evidence": {"answers": picks, "verdict": "good"}},
    )
    assert answer.status_code == 201, answer.text
    events = server.get("/app/events", headers=server.operator).json()["events"]
    kept = [e for e in events if e["kind"] == "evidence"][-1]["payload"]
    assert kept["verdict"] == "good" and kept["judged"] is None


def test_the_picture_reads_what_was_last_said_of_it(server):
    picks = _agent_picks(server)

    def said():
        return server.get(
            f"/app/agent/evidence/{picks}", headers=server.operator
        ).json()["said"]

    assert said() is None
    for verdict in ("good", "bad"):
        server.post(
            "/app/agent/messages",
            headers=server.operator,
            json={"text": "", "evidence": {"answers": picks, "verdict": verdict}},
        )
        assert said() == verdict


@pytest.mark.parametrize(
    "said",
    [
        {"verdict": "maybe"},
        {"judged": [{"kind": "points", "index": 5, "verdict": "bad"}]},
        {"judged": [{"kind": "points", "index": 0}]},
        {"judged": [{"kind": "stars", "index": 0, "verdict": "bad"}]},
    ],
)
def test_feedback_that_names_no_pick_sends_nothing(server, said):
    picks = _agent_picks(server)
    before = len(_notes(server))
    answer = server.post(
        "/app/agent/messages",
        headers=server.operator,
        json={"text": "no", "evidence": {"answers": picks, **said}},
    )
    assert answer.status_code == 422, answer.text
    assert len(_notes(server)) == before


def test_a_verdict_is_on_a_picture(server):
    answer = server.post(
        "/app/agent/messages",
        headers=server.operator,
        json={
            "text": "no",
            "evidence": {"image": _marked_image(server), "verdict": "bad"},
        },
    )
    assert answer.status_code == 422
    assert "answers" in answer.json()["detail"]["message"]


def _plan_sample(server, sample: str) -> None:
    """The agent reports its session and names the sample in its plan."""
    reported = server.post(
        "/app/agent/session", headers=server.agent, json={"session_id": "s1"}
    )
    assert reported.status_code == 200, reported.text
    brief = server.post(
        "/app/agent/plan/section",
        headers=server.agent,
        json={"section": "Brief", "text": f"Sample: {sample}\nFind round cells."},
    )
    assert brief.status_code == 200, brief.text


def test_kept_feedback_is_an_example_of_the_sample(server, monkeypatch, tmp_path):
    from fibsem import knowledge

    monkeypatch.setenv("FIBSEM_HOME", str(tmp_path / "state"))
    picks = _agent_picks(server)
    server.post(
        "/app/experiment/notes",
        headers={**server.agent, EVIDENCE_HEADER: picks},
        json={"text": "Picked two cells for lamellae."},
    )
    _plan_sample(server, "yeast")
    body = {
        "text": "Not on the grid bar.",
        "evidence": {
            "answers": picks,
            "judged": [
                {"kind": "points", "index": 0, "verdict": "bad"},
                {"kind": "points", "index": 1, "moved_to": {"x": 90, "y": 92}},
            ],
            "marks": {
                "points": [{"x": 64, "y": 48, "label": "here", "verdict": "good"}]
            },
            "keep": True,
        },
    }
    answer = server.post("/app/agent/messages", headers=server.operator, json=body)
    assert answer.status_code == 201, answer.text
    [row] = knowledge.entries(knowledge.SAMPLE, sample="yeast")
    entry = knowledge.read(knowledge.SAMPLE, row.id, sample="yeast")
    assert entry.by == knowledge.OPERATOR and entry.status == knowledge.KEPT
    assert entry.tags["sample"] == "yeast"
    # its own copy of the picture, with where it came from as names, not a path
    assert len(entry.images) == 1
    assert (Path(entry.path).parent / entry.images[0]).is_file()
    assert entry.source["images"] == {entry.images[0]: "ref_fib.tif"}
    assert entry.source["evidence_id"] == answer.json()["evidence_id"]
    assert "Task: note: Picked two cells for lamellae." in entry.text
    assert '- "1": bad' in entry.text
    assert "point 2: moved 20.0 µm" in entry.text
    assert '- point "here": good' in entry.text
    # and as data, for a scorer: each pick, what was said, where it should be
    import json

    saved = json.loads((Path(entry.path).parent / "marks.json").read_text())
    assert saved["image"] == "ref_fib.tif"
    assert (saved["width"], saved["height"]) == (128, 96)
    assert saved["pixel_size"] == pytest.approx(80e-6 / 128)
    first, second = saved["picks"]
    assert first["verdict"] == "bad" and first["mark"]["label"] == "1"
    assert second["moved_to"]["x"] == 90 and "stage" in second["moved_to"]
    # moved, not rated
    assert second["verdict"] == "unrated"
    assert saved["marks"]["points"][0]["verdict"] == "good"
    # the image itself, as the agent saw it
    assert saved["source_file"] == "source.tif"
    assert (Path(entry.path).parent / "source.tif").is_file()


def test_keep_needs_a_verdict_and_what_it_is_kept_under(server, monkeypatch, tmp_path):
    from fibsem import knowledge

    monkeypatch.setenv("FIBSEM_HOME", str(tmp_path / "state"))
    picks = _agent_picks(server)

    def keep(under, **evidence):
        evidence = {"answers": picks, "verdict": "bad", "keep": under, **evidence}
        return server.post(
            "/app/agent/messages",
            headers=server.operator,
            json={"text": "", "evidence": evidence},
        )

    # nothing said good or bad is no example
    assert keep(True, verdict=None).status_code == 422
    # under a sample or a playbook, there has to be one
    refused = keep("sample")
    assert refused.status_code == 409 and "no_sample" in refused.text
    refused = keep("playbook")
    assert refused.status_code == 409 and "no_playbook" in refused.text
    assert keep("elsewhere").status_code == 422
    # with no sample named, an example is this microscope's
    assert keep(True).status_code == 201
    assert keep("instrument").status_code == 201
    assert len(knowledge.entries(knowledge.INSTRUMENT)) == 2
    # the playbook the session runs
    reported = server.post(
        "/app/agent/session",
        headers=server.agent,
        json={"session_id": "s1", "playbook": {"name": "lamella-sites"}},
    )
    assert reported.status_code == 200, reported.text
    plan = server.get("/app/agent/plan", headers=server.operator).json()
    assert plan["playbook"] == "lamella-sites"
    assert keep("playbook").status_code == 201
    assert len(knowledge.entries(knowledge.PLAYBOOK, playbook="lamella-sites")) == 1
    # once the plan names a sample, that is where an example goes
    _plan_sample(server, "yeast")
    assert keep(True).status_code == 201
    assert len(knowledge.entries(knowledge.SAMPLE, sample="yeast")) == 1


def test_the_operator_names_the_sample_when_keeping(server, monkeypatch, tmp_path):
    from fibsem import knowledge

    monkeypatch.setenv("FIBSEM_HOME", str(tmp_path / "state"))
    picks = _agent_picks(server)
    evidence = {"answers": picks, "verdict": "good", "keep": True}
    named = {"text": "", "evidence": {**evidence, "sample": "  root   tips "}}
    kept = server.post("/app/agent/messages", headers=server.operator, json=named)
    assert kept.status_code == 201, kept.text
    # it is the experiment's sample now: the plan answers it, the next keep uses it
    plan = server.get("/app/agent/plan", headers=server.operator).json()
    assert plan["sample"] == "root tips"
    again = {"text": "", "evidence": evidence}
    kept = server.post("/app/agent/messages", headers=server.operator, json=again)
    assert kept.status_code == 201, kept.text
    rows = knowledge.entries(knowledge.SAMPLE, sample="root tips")
    assert len(rows) == 2


def test_evidence_is_read_by_its_picture_s_path_as_the_page_encodes_it(server):
    from urllib.parse import quote

    import numpy as np
    import tifffile

    from fibsem.ai.agent import evidence as evidence_record

    root = str(server.session.experiment.path)
    os.makedirs(os.path.join(root, "Mill Fiducial"), exist_ok=True)
    tifffile.imwrite(
        os.path.join(root, "Mill Fiducial", "ref ib.tif"), np.zeros((16, 24), np.uint8)
    )
    record = evidence_record.save(
        lambda: root,
        image="Mill Fiducial/ref ib.tif",
        marks={"points": [{"x": 3, "y": 4}]},
    )
    assert record["evidence_id"].startswith("Mill Fiducial/drawn/ref ib-")
    answer = server.get(
        f"/app/agent/evidence/{quote(record['evidence_id'], safe='')}",
        headers=server.operator,
    )
    assert answer.status_code == 200, answer.text
    assert answer.json()["path"] == "Mill Fiducial/ref ib.tif"
    assert answer.json()["marks"]["points"][0]["x"] == 3
