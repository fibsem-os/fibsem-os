"""Evidence: kept in the experiment, an image of the experiment's or one the
agent made, and cited by id on its calls, requests, suggestions, decisions and
notes."""

import asyncio
import base64
import io
import os

import numpy as np
import pytest
import tifffile
from fastapi.testclient import TestClient
from PIL import Image
from psygnal.containers import EventedDict

from fibsem.ai.agent import evidence as evidence_record
from fibsem.api.catalog import CATALOG
from fibsem.api.headers import EVIDENCE_HEADER, headers_for
from fibsem.applications.autolamella.server import AutoLamellaAppContext
from fibsem.applications.autolamella.structures import (
    AutoLamellaTaskProtocol,
    Experiment,
)
from fibsem.imaging import evidence
from fibsem.server import AuthConfig, build_server
from fibsem.server.access.calls import from_headers
from fibsem.server.access.levels import AgentLevel
from fibsem.server.agent.part import agent_part
from fibsem.structures.settings import MicroscopeState
from fibsem.workflows.actions import ACTION, NOTE
from fibsem.workflows.proposals import (
    Decision,
    DecisionOutcome,
    Suggestion,
)
from tests.run_state import stub_session

AGENT = {"Authorization": "Bearer agent"}
MOVE_RELATIVE = "/microscope/services/stage_movement/commands/move_relative"
NUDGE = {
    "kwargs": {
        "delta": {
            "name": None,
            "x": 1e-6,
            "y": 0.0,
            "z": 0.0,
            "r": 0.0,
            "t": 0.0,
            "coordinate_system": "RAW",
        }
    }
}


class RecordingContext(AutoLamellaAppContext):
    def __init__(self, session):
        super().__init__(session)
        self.recorded = []

    def record_event(self, kind, payload, actor=None):
        self.recorded.append((kind, payload))


@pytest.fixture
def context(tmp_path, microscope):
    host = stub_session()
    exp = Experiment(path=tmp_path / "exp", name="evidence-exp")
    exp.task_protocol = AutoLamellaTaskProtocol()
    (tmp_path / "exp").mkdir(parents=True, exist_ok=True)
    exp.add_new_lamella(MicroscopeState(), EventedDict())
    host.experiment = exp
    host.microscope = microscope
    return RecordingContext(host)


@pytest.fixture
def client(microscope, context):
    auth = AuthConfig(token="agent")
    auth.set_level(AgentLevel.DRIVE)
    app = build_server(microscope, app_context=context, auth=auth, agent=agent_part())
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client


def _png(width=40, height=30, fmt="PNG") -> str:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (200, 40, 160)).save(buffer, format=fmt)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _recorded(context, kind):
    return [p for k, p in context.recorded if k == kind]


def _keep(client, **body):
    return client.post("/app/experiment/evidence", headers=AGENT, json=body)


def test_an_upload_is_saved_into_the_experiment(client, context):
    exp = context._session.experiment
    item = exp.positions[0].name
    marks = {"points": [{"x": 10, "y": 12, "label": "edge"}]}
    resp = _keep(client, upload=_png(), marks=marks, item_name=item)
    assert resp.status_code == 200, resp.text
    record = resp.json()
    root = os.path.realpath(exp.path)
    # The id is the picture's path: a drawn picture in the experiment.
    assert record["image"] == os.path.normpath(
        os.path.join(root, record["evidence_id"])
    )
    assert record["evidence_id"].startswith("drawn/upload-")
    assert not os.path.exists(evidence_record.folder(root))
    assert record["uploaded"] is True
    with Image.open(record["image"]) as saved:
        assert saved.format == "PNG" and saved.size == (40, 30)
    (kept,) = _recorded(context, evidence.EVIDENCE)
    assert kept["evidence_id"] == record["evidence_id"]
    assert kept["marks"]["points"][0]["label"] == "edge"
    assert kept["item_id"] == exp.positions[0].id


def test_paths_are_kept_relative_so_a_moved_experiment_finds_them(client, context):
    exp = context._session.experiment
    record = _keep(client, upload=_png()).json()
    picture = os.path.join(exp.path, record["evidence_id"])
    with open(os.path.splitext(picture)[0] + ".json") as f:
        assert str(exp.path) not in f.read()


def test_a_large_upload_is_saved_at_most_2048_px(client):
    resp = _keep(client, upload=_png(3000, 1000, "JPEG"))
    assert resp.status_code == 200, resp.text
    with Image.open(resp.json()["image"]) as saved:
        assert saved.format == "PNG" and max(saved.size) == evidence_record.MAX_SIDE


@pytest.mark.parametrize(
    "body, status",
    [
        ({}, 422),  # no image
        ({"upload": _png(), "image": "/etc/hostname"}, 422),  # both
        ({"upload": "not base64!"}, 422),
        ({"upload": base64.b64encode(b"GIF89a").decode()}, 422),
        ({"upload": _png(), "marks": {"points": [{"x": "a"}]}}, 422),
        ({"upload": _png(), "item_name": "nope"}, 404),
        ({"image": os.path.abspath(__file__)}, 403),  # outside the experiment
        # A crop is of an image in the experiment.
        ({"upload": _png(), "marks": {"crop": "A1", "points": []}}, 422),
    ],
)
def test_evidence_that_cannot_be_kept_is_refused(client, body, status):
    resp = client.post("/app/experiment/evidence", headers=AGENT, json=body)
    assert resp.status_code == status, resp.text


def test_an_upload_over_4_mb_is_refused(client):
    big = base64.b64encode(
        b"\x89PNG" + b"\0" * evidence_record.MAX_UPLOAD_BYTES
    ).decode()
    assert _keep(client, upload=big).status_code == 413


def test_a_call_and_a_note_cite_the_evidence(client, context, microscope):
    kept = _keep(client, upload=_png()).json()
    cite = {**AGENT, EVIDENCE_HEADER: kept["evidence_id"]}
    note = client.post("/app/experiment/notes", headers=cite, json={"text": "accepted"})
    assert note.status_code == 200, note.text
    assert _recorded(context, NOTE)[-1]["evidence"] == kept["evidence_id"]

    recorded = []

    def record(kind, payload):
        recorded.append((kind, payload))

    microscope.session.record_signal.connect(record)
    try:
        moved = client.post(
            MOVE_RELATIVE,
            headers={**cite, "X-Agent-Tool": "stage_move_relative"},
            json=NUDGE,
        )
    finally:
        microscope.session.record_signal.disconnect(record)
    assert moved.status_code == 200, moved.text
    (called,) = [p for kind, p in recorded if kind == ACTION]
    assert called["evidence"] == kept["evidence_id"]


def test_citing_evidence_that_is_not_there_is_refused(client):
    cite = {**AGENT, EVIDENCE_HEADER: "00000000"}
    note = client.post("/app/experiment/notes", headers=cite, json={"text": "x"})
    assert note.status_code == 404


def test_the_evidence_header_round_trips():
    headers = {
        k.lower(): v for k, v in headers_for("x", {}, evidence="ab12cd34").items()
    }
    assert from_headers(headers).evidence == "ab12cd34"
    assert from_headers({}).evidence is None


def test_the_mcp_server_keeps_a_file_and_the_call_cites_it(
    client, context, microscope, tmp_path, monkeypatch
):
    """An acting tool's evidence: the MCP server reads the file in the agent's
    working folder, keeps it in the experiment, and the call names it."""
    pytest.importorskip("mcp")
    from fibsem.ai.agent.mcp.server import build_mcp_server

    monkeypatch.setenv("FIBSEM_AGENT_WORKDIR", str(tmp_path))
    overlay = tmp_path / "overlay.png"
    overlay.write_bytes(base64.b64decode(_png()))
    client.headers.update(AGENT)
    mcp_server = build_mcp_server(client, client.get("/capabilities").json())
    recorded = []

    def record(kind, payload):
        recorded.append((kind, payload))

    microscope.session.record_signal.connect(record)
    try:
        asyncio.run(
            mcp_server.call_tool(
                "stage_move_relative",
                {
                    "dx": 1e-6,
                    "evidence": {"file": str(overlay)},
                },
            )
        )
    finally:
        microscope.session.record_signal.disconnect(record)
    (kept,) = _recorded(context, evidence.EVIDENCE)
    assert kept["uploaded"] is True
    assert os.path.isfile(kept["image"])
    (called,) = [p for kind, p in recorded if kind == ACTION]
    assert called["evidence"] == kept["evidence_id"]
    # The arguments the server describes the call by leave the evidence out.
    assert "evidence" not in called.get("arguments", {})


def test_the_mcp_server_reads_an_evidence_file_only_in_the_working_folder(
    tmp_path, monkeypatch
):
    """The MCP server runs outside code mode's sandbox, so it reads no file
    outside the agent's working folder, through a link or not."""
    pytest.importorskip("mcp")
    from fibsem.ai.agent.mcp.server import _evidence_body, _Failure

    work, elsewhere = tmp_path / "work", tmp_path / "elsewhere"
    work.mkdir()
    elsewhere.mkdir()
    encoded = _png()
    png = base64.b64decode(encoded)
    (work / "overlay.png").write_bytes(png)
    (elsewhere / "secret.png").write_bytes(png)
    outside = [elsewhere / "secret.png", work / ".." / "x"]
    try:
        (work / "link.png").symlink_to(elsewhere / "secret.png")
        outside.append(work / "link.png")
    except OSError:  # Windows without the privilege to make links
        pass
    monkeypatch.setenv("FIBSEM_AGENT_WORKDIR", str(work))

    body = _evidence_body({"file": str(work / "overlay.png"), "source": "a.tif"})
    assert body == {"source": "a.tif", "upload": encoded}
    for path in outside:
        refused = _evidence_body({"file": str(path)})
        assert isinstance(refused, _Failure), path
        assert "outside your working folder" in str(refused)

    # Without code mode's folder, the working folder is where it runs.
    monkeypatch.delenv("FIBSEM_AGENT_WORKDIR")
    monkeypatch.chdir(elsewhere)
    assert "upload" in _evidence_body({"file": "secret.png"})


def test_every_acting_tool_takes_evidence_and_no_read_does():
    by_name = {t.name: t for t in CATALOG}
    assert by_name["stage_move_relative"].takes_evidence
    assert by_name["request_create"].takes_evidence
    assert by_name["experiment_add_note"].takes_evidence
    assert by_name["proposal_suggest"].takes_evidence
    assert not by_name["stage_get_position"].takes_evidence
    assert "image" not in by_name["request_create"].params
    assert "image" not in by_name["proposal_suggest"].params


def test_a_suggestion_and_a_decision_keep_the_evidence_they_cite():
    suggestion = Suggestion(actor="agent:x", reason="r", evidence="ab12cd34")
    assert Suggestion.from_dict(suggestion.to_dict()).evidence == "ab12cd34"
    decision = Decision(
        outcome=DecisionOutcome.Confirmed, actor="agent:x", evidence="ab12cd34"
    )
    assert decision.to_dict()["evidence"] == "ab12cd34"
    assert Decision.from_dict(decision.to_dict()).evidence == "ab12cd34"
    # Saved only when there is one: old files read the same.
    assert Decision(DecisionOutcome.Confirmed, "agent:x").to_dict()["evidence"] == ""


def test_a_reference_image_is_cited_as_proposal_list_gives_it(client, context):
    """Round 10: proposal_list gives a reference image relative to
    its item's folder, and evidence took only absolute paths."""
    exp = context._session.experiment
    item = exp.positions[0].name
    folder = os.path.join(exp.path, item)
    os.makedirs(folder, exist_ok=True)
    Image.new("L", (16, 16)).save(os.path.join(folder, "ref_final_ib.png"))
    for body in (
        {"image": "ref_final_ib.png", "item_name": item},
        {"image": "ref_final_ib.png"},  # the one item folder that holds it
        {"image": os.path.join(item, "ref_final_ib.png")},
    ):
        resp = _keep(client, **body)
        assert resp.status_code == 200, (body, resp.text)
    missing = _keep(client, image="nowhere.png")
    assert missing.status_code == 422
    assert "nowhere.png" in missing.json()["detail"]["message"]


def test_only_a_beam_image_is_a_frame_to_draw_on():
    """A picture the agent rendered (PNG) is shown as it is, like an upload."""
    from fibsem.imaging.evidence import frame_path

    assert frame_path({"image": "/exp/overview.tif"}) == "/exp/overview.tif"
    assert frame_path({"image": "/exp/markers/overview.png"}) is None
    assert frame_path({"image": "/exp/a.png", "uploaded": True}) is None
    assert frame_path(None) is None


def test_marks_read_off_a_crop_are_kept_in_the_image_s_pixels(client, context):
    exp = context._session.experiment
    path = os.path.join(str(exp.path), "wide.png")
    Image.new("RGB", (3072, 2048)).save(path)
    marks = {"crop": "B2", "points": [{"x": 10, "y": 20}]}
    record = _keep(client, image=path, marks=marks).json()
    point = record["marks"]["points"][0]
    assert (point["x"], point["y"]) == (778, 703)
    bad = _keep(client, image=path, marks={"crop": "Q1", "points": []})
    assert bad.status_code == 422 and "A1 to D3" in bad.json()["detail"]["message"]


def test_marks_on_an_image_are_kept_as_a_drawn_picture_and_a_drawn_one_as_it_is(
    client, context
):
    exp = context._session.experiment
    root = os.path.realpath(exp.path)
    image = os.path.join(root, "first.tif")
    tifffile.imwrite(image, np.zeros((16, 24), np.uint8))
    marks = {"points": [{"x": 3, "y": 4, "label": "edge"}]}
    first = _keep(client, image="first.tif", marks=marks).json()
    second = _keep(client, image="first.tif", marks=marks).json()
    # Each is its own picture, named by its time, never drawn over.
    assert first["evidence_id"] != second["evidence_id"]
    assert first["evidence_id"].startswith("drawn/first-")
    assert first["image"] == image and first["marks"]["points"][0]["label"] == "edge"
    loaded = evidence_record.load(lambda: root, first["evidence_id"])
    assert loaded == {k: v for k, v in first.items() if k != "recorded"}
    # Its note says what it was drawn on, as a draw tool's picture does.
    from fibsem.imaging.marks import drawn_from

    drawn = drawn_from(os.path.join(root, first["evidence_id"]))
    assert drawn["source"] == image and drawn["marks"]["points"][0]["x"] == 3
    # A picture the draw tools drew is cited as it is: no new record.
    cited = _keep(client, image=first["evidence_id"])
    assert cited.status_code == 200, cited.text
    cited = cited.json()
    assert cited["evidence_id"] == first["evidence_id"]


def test_a_cited_picture_s_path_travels_in_the_header_quoted():
    path = "01-better-duck/Mill Fiducial/drawn/ref µm-20261130-153312.png"
    headers = headers_for("experiment_add_note", {}, evidence=path)
    headers[EVIDENCE_HEADER].encode("ascii")
    assert from_headers(headers).evidence == path


def test_marks_on_a_drawn_picture_are_kept_beside_it(client, context):
    root = os.path.realpath(context._session.experiment.path)
    tifffile.imwrite(os.path.join(root, "first.tif"), np.zeros((16, 24), np.uint8))
    marks = {"points": [{"x": 3, "y": 4}]}
    first = _keep(client, image="first.tif", marks=marks).json()
    again = _keep(client, image=first["evidence_id"], marks=marks).json()
    assert os.path.dirname(again["evidence_id"]) == "drawn"
    assert os.path.basename(again["evidence_id"]).startswith("first-")


def test_said_of_and_feedback_stay_inside_the_experiment(tmp_path, caplog):
    root = tmp_path / "exp"
    root.mkdir()
    outside = tmp_path / "other.json"
    outside.write_text('{"said": {"verdict": "good"}}')
    assert evidence_record.said_of(str(root), "../other.png") is None
    evidence_record._say_of(str(root), "../other.png", "bad", "now")
    assert "good" in outside.read_text()
    assert "outside the experiment" in caplog.text


def test_a_picture_that_could_not_be_drawn_says_so(
    context, client, caplog, monkeypatch
):
    root = os.path.realpath(context._session.experiment.path)
    tifffile.imwrite(os.path.join(root, "first.tif"), np.zeros((16, 24), np.uint8))
    marks = {"points": [{"x": 3, "y": 4}]}
    drawn = _keep(client, image="first.tif", marks=marks).json()
    assert drawn["drawn"] is True

    def broken(*args, **kwargs):
        raise RuntimeError("no figure")

    monkeypatch.setattr(evidence, "marked_picture", broken)
    failed = _keep(client, image="first.tif", marks=marks).json()
    assert failed["drawn"] is False
    assert evidence_record.load(lambda: root, failed["evidence_id"])["drawn"] is False
    assert "could not draw" in caplog.text


def test_the_records_old_names_forward_with_a_warning():
    import fibsem.imaging.evidence as old

    with pytest.warns(DeprecationWarning, match="fibsem.ai.agent.evidence"):
        assert old.save is evidence_record.save
    with pytest.raises(AttributeError):
        old.not_a_name  # noqa: B018


def test_a_server_handed_no_agent_part_serves_no_agent(microscope, context):
    auth = AuthConfig(token="agent")
    auth.set_level(AgentLevel.DRIVE)
    app = build_server(microscope, app_context=context, auth=auth)
    with TestClient(app, raise_server_exceptions=False) as client:
        # The agent's own routes are not there; the record's are.
        assert client.get("/app/agent/session", headers=AGENT).status_code == 404
        keep = client.post("/app/experiment/evidence", headers=AGENT, json={})
        assert keep.status_code == 404
        # A cited id is read by nobody: the note is kept, citing nothing.
        cite = {**AGENT, EVIDENCE_HEADER: "00000000"}
        note = client.post("/app/experiment/notes", headers=cite, json={"text": "x"})
        assert note.status_code == 200
        assert "evidence" not in _recorded(context, NOTE)[-1]
