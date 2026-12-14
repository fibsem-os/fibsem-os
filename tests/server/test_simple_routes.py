"""Simple mode's /app/simple routes over a real experiment with the shipped
protocol: the state each lamella reads as, its settings drawn on its FIB image,
the edits the operator makes, and the agent at Watch kept out of them."""

import copy
import os

import pytest
from fastapi.testclient import TestClient
from psygnal.containers import EventedDict

import fibsem.applications.autolamella as autolamella
from fibsem.applications.autolamella.server import AutoLamellaAppContext
from fibsem.applications.autolamella.simple.settings import (
    read_settings,
    settings_stages,
)
from fibsem.applications.autolamella.structures import (
    AutoLamellaTaskProtocol,
    Experiment,
)
from fibsem.server import AuthConfig, build_server
from fibsem.server.auth import AgentLevel
from fibsem.structures.settings import BeamType, ImageSettings, MicroscopeState
from tests.run_state import stub_session

AGENT, OPERATOR = "agent", "operator"


def _protocol() -> AutoLamellaTaskProtocol:
    return AutoLamellaTaskProtocol.load(
        os.path.join(
            os.path.dirname(autolamella.__file__), "protocol", "task-protocol.yaml"
        )
    )


@pytest.fixture
def host(tmp_path, microscope, monkeypatch):
    """Two lamellae on the shipped protocol, the first with a FIB image."""
    monkeypatch.setenv("FIBSEM_SIM_NO_DELAY", "1")
    fib = microscope.imaging.acquire(
        image_settings=ImageSettings(
            resolution=(384, 256), hfw=80e-6, beam_type=BeamType.ION
        )
    )
    host = stub_session()
    (tmp_path / "exp").mkdir()
    experiment = Experiment(path=tmp_path / "exp", name="simple-exp")
    experiment.task_protocol = _protocol()
    for _ in range(2):
        experiment.add_new_lamella(MicroscopeState(), EventedDict())
    for item in experiment.positions:
        for name, config in experiment.task_protocol.task_config.items():
            item.task_config[name] = copy.deepcopy(config)
        os.makedirs(str(item.path), exist_ok=True)
    fib.save(os.path.join(str(experiment.positions[0].path), "ref_ion_ib.tif"))
    host.experiment = experiment
    host.microscope = microscope
    return host


@pytest.fixture
def client(microscope, host):
    auth = AuthConfig(token=AGENT, operator_token=OPERATOR, level=AgentLevel.WATCH)
    app = build_server(microscope, app_context=AutoLamellaAppContext(host), auth=auth)
    with TestClient(app, raise_server_exceptions=False) as client:
        client.headers.update({"Authorization": f"Bearer {OPERATOR}"})
        yield client


def test_state_lists_each_lamella_waiting_to_be_placed(client, host):
    state = client.get("/app/simple").json()
    assert state["supported"] is True
    assert state["settings"]["width"] == pytest.approx(
        read_settings(host.experiment.task_protocol.task_config).width
    )
    assert [lam["stage"] for lam in state["lamellae"]] == ["new", "new"]
    assert state["lamellae"][0]["placement"]["word"] == "Waiting"
    assert state["phases"]["place"] and state["phases"]["mill"]
    assert "simple_mode" in client.get("/capabilities").json()["parts"]


def test_site_draws_the_settings_in_the_image_s_pixels(client, host):
    name = host.experiment.positions[0].name
    site = client.get(f"/app/simple/items/{name}").json()
    drawn = site["outlines"]
    assert (drawn["width"], drawn["height"]) == (384, 256)
    assert drawn["stages"] and all(s["polygons"] for s in drawn["stages"])
    handles = {h["name"]: h["at"] for h in drawn["handles"]}
    across = (handles["right"][0] - handles["left"][0]) * drawn["pixel_size"]
    assert across == pytest.approx(site["settings"]["width"])


def test_a_lamella_with_no_image_has_its_settings_and_no_outlines(client, host):
    name = host.experiment.positions[1].name
    site = client.get(f"/app/simple/items/{name}").json()
    assert site["outlines"] is None and site["settings"]["width"] > 0


def test_preview_saves_nothing_and_put_writes_the_task_configs(client, host):
    lamella = host.experiment.positions[0]
    width = read_settings(lamella.task_config).width
    path = f"/app/simple/items/{lamella.name}"
    preview = client.post(f"{path}/preview", json={"values": {"width": width * 2}})
    assert preview.json()["settings"]["width"] == pytest.approx(width * 2)
    assert read_settings(lamella.task_config).width == pytest.approx(width)

    done = client.put(f"{path}/settings", json={"values": {"width": width * 2}})
    assert done.status_code == 200, done.text
    assert read_settings(lamella.task_config).width == pytest.approx(width * 2)


def test_a_settings_field_it_does_not_have_is_refused(client, host):
    name = host.experiment.positions[0].name
    answer = client.put(f"/app/simple/items/{name}/settings", json={"values": {"x": 1}})
    assert answer.status_code == 422


def test_approve_then_skip_is_kept_beside_the_experiment(client, host):
    lamella = host.experiment.positions[0]
    path = f"/app/simple/items/{lamella.name}/decide"
    client.post(path, json={"decision": "approve"})
    client.post(path, json={"decision": "skip"})
    state = client.get("/app/simple").json()
    assert state["lamellae"][0]["skipped"] and not state["lamellae"][0]["approved"]
    assert os.path.exists(os.path.join(host.experiment.path, "simple-mode.json"))
    assert client.post(path, json={"decision": "mill"}).status_code == 422


def test_the_default_settings_reaches_lamellae_not_yet_placed(client, host):
    width = client.get("/app/simple").json()["settings"]["width"]
    client.put("/app/simple/settings", json={"values": {"width": width + 2e-6}})
    for lamella in host.experiment.positions:
        assert read_settings(lamella.task_config).width == pytest.approx(width + 2e-6)


def test_the_agent_at_watch_reads_but_does_not_act(client, host):
    client.headers.update({"Authorization": f"Bearer {AGENT}"})
    name = host.experiment.positions[0].name
    assert client.get("/app/simple").status_code == 200
    answer = client.post(
        f"/app/simple/items/{name}/decide", json={"decision": "approve"}
    )
    assert answer.status_code == 403


def test_milling_with_nothing_approved_is_refused(client):
    answer = client.post("/app/simple/start", json={"step": "through"})
    assert answer.status_code == 422
    assert "ready" in answer.text
    assert client.post("/app/simple/start", json={"step": "mill"}).status_code == 422


def test_a_negative_depth_is_refused(client, host):
    name = host.experiment.positions[0].name
    answer = client.put(
        f"/app/simple/items/{name}/settings", json={"values": {"rough_depth": -1e-6}}
    )
    assert answer.status_code == 422


def test_later_rough_passes_take_the_fib_current_one_step_down(
    client, host, microscope
):
    from fibsem.structures.settings import BeamType

    choices = sorted(microscope.beams[BeamType.ION].parameters["current"].choices)
    lamella = host.experiment.positions[0]
    rough = choices[-2]
    path = f"/app/simple/items/{lamella.name}/settings"
    assert (
        client.put(path, json={"values": {"rough_current": rough}}).status_code == 200
    )
    stages = settings_stages(lamella.task_config)
    assert stages[0].milling.milling_current == pytest.approx(rough)
    assert stages[1].milling.milling_current == pytest.approx(choices[-3])


def test_a_value_that_is_not_a_finite_number_is_refused(client, host):
    path = f"/app/simple/items/{host.experiment.positions[0].name}/settings"
    for body in ('{"values": {"width": NaN}}', '{"values": {"fiducial": "false"}}'):
        answer = client.put(
            path, content=body, headers={"Content-Type": "application/json"}
        )
        assert answer.status_code == 422, body


def test_a_refused_start_leaves_the_protocol_as_it_was(client, host, monkeypatch):
    from fibsem.api.responses import refused
    from fibsem.structures.attention import Attention

    protocol = host.experiment.task_protocol
    task = "Setup Lamella Position"
    protocol.set_attention(task, Attention.supervised)
    monkeypatch.setattr(
        AutoLamellaAppContext,
        "_start_run",
        lambda self, *a, **k: refused("task_running", "busy"),
    )
    assert client.post("/app/simple/start", json={"step": "place"}).status_code == 409
    assert protocol.get_attention(task) is Attention.supervised


def test_correlation_opens_on_the_fm_stack_and_the_last_fib_image(client, host):
    lamella = host.experiment.positions[0]
    open(os.path.join(str(lamella.path), "stack.ome.tiff"), "wb").close()
    start = client.get(f"/app/simple/items/{lamella.name}/correlation").json()
    assert start["fm"] == os.path.join(lamella.name, "stack.ome.tiff")
    assert start["fib"] == os.path.join(lamella.name, "ref_ion_ib.tif")
    assert start["run"] is None and start["fib_points"] == []


def test_correlation_keeps_the_last_run_s_points(client, host):
    from fibsem.correlation.history import new_run_dir, save_run
    from fibsem.correlation.structures import (
        Coordinate,
        CorrelationInputData,
        CorrelationState,
        PointType,
        PointXYZ,
    )

    lamella = host.experiment.positions[0]
    run = new_run_dir(str(lamella.path))
    points = [
        Coordinate(PointXYZ(10.0 * i, 20.0, 0.0), PointType.FIB) for i in range(4)
    ]
    save_run(run, CorrelationState(CorrelationInputData(fib_coordinates=points)))
    start = client.get(f"/app/simple/items/{lamella.name}/correlation").json()
    assert start["run"] == os.path.relpath(run, str(host.experiment.path))
    assert start["fib_points"][3] == [30.0, 20.0]
