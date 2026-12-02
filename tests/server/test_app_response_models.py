"""Every /app route answers what its response model says: each answer on the
Demo decodes, strictly, as the route's declared class."""

import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from psygnal.containers import EventedDict

from fibsem.applications.autolamella.experiment_setup import (
    default_protocol_path,
)
from fibsem.applications.autolamella.server import AutoLamellaAppContext
from fibsem.applications.autolamella.structures import (
    AutoLamellaTaskProtocol,
    Experiment,
)
from fibsem.codec import decode
from fibsem.gateway.server import routes_beside_the_app
from fibsem.server import AuthConfig, build_server
from fibsem.server.agent.part import agent_part
from fibsem.structures.settings import MicroscopeState
from fibsem.workflows.events import EventBuffer
from fibsem.workflows.grids import GridRecord
from tests.run_state import stub_session

TOKEN = "test-token"


def _client(microscope, experiment, folder):
    host = stub_session()
    host.experiments_folder = str(folder)
    host.experiment = experiment
    host.microscope = microscope
    app = build_server(
        microscope,
        app_context=AutoLamellaAppContext(host, event_buffer=EventBuffer()),
        auth=AuthConfig.generate(level="drive", token=TOKEN),
        agent=agent_part(),
    )
    for router in routes_beside_the_app():
        app.include_router(router)
    client = TestClient(app)
    client.headers["Authorization"] = f"Bearer {TOKEN}"
    return client


@pytest.fixture
def client(tmp_path, microscope, monkeypatch):
    # protocols saved, experiments made and the recents list land here, not in
    # the repository
    from fibsem import config as fibsem_cfg
    from fibsem.applications.autolamella import experiment_setup

    config = tmp_path / "config"
    config.mkdir()
    monkeypatch.setattr(fibsem_cfg, "CONFIG_PATH", str(config))
    monkeypatch.setattr(
        fibsem_cfg, "USER_PREFERENCES_PATH", str(config / "user-preferences.yaml")
    )

    protocols = tmp_path / "protocols"
    protocols.mkdir()
    monkeypatch.setattr(experiment_setup, "protocol_directory", lambda: str(protocols))
    exp = Experiment(path=tmp_path / "exp", name="models-exp")
    exp.task_protocol = AutoLamellaTaskProtocol.load(default_protocol_path())
    (tmp_path / "exp").mkdir(parents=True, exist_ok=True)
    exp.add_new_lamella(MicroscopeState(), EventedDict())
    exp.add_grid(GridRecord(name="grid-aspen"))
    exp.save()
    with _client(microscope, exp, tmp_path) as client:
        yield client


def _models(client):
    """Each /app route's declared answer class, by (method, path)."""
    models = {}

    def walk(routes, prefix=""):
        for route in routes:
            router = getattr(route, "original_router", None)
            if router is not None:
                # A router included in another (the shared record routes),
                # under the prefix it was included with.
                context = getattr(route, "include_context", None)
                walk(router.routes, prefix + (getattr(context, "prefix", "") or ""))
            elif isinstance(route, APIRoute):
                path = prefix + route.path
                if path.startswith("/app"):
                    for method in route.methods:
                        models[method, path] = route.response_model

    walk(client.app.routes)
    return models


class _Checked:
    """Calls the app, decoding each 200 answer as its route's class."""

    def __init__(self, client):
        self.client = client
        self.models = _models(client)
        self.answered = set()

    def __call__(self, method, path, route=None, **kwargs):
        response = self.client.request(method, path, **kwargs)
        assert response.status_code == 200, (method, path, response.text)
        model = self.models[method, route or path]
        assert model is not None, f"{method} {route or path} declares no answer"
        decoded = decode(model, response.json(), strict=True)
        self.answered.add((method, route or path))
        return decoded

    def refused(self, status, error_type, method, path, **kwargs):
        """The refusal a route answers: *status*, and the one detail shape."""
        response = self.client.request(method, path, **kwargs)
        assert response.status_code == status, (method, path, response.text)
        detail = response.json()["detail"]
        assert detail["error_type"] == error_type, (method, path, detail)
        assert isinstance(detail["message"], str) and detail["message"]
        return detail


def test_the_app_reads_decode_as_their_declared_class(client):
    call = _Checked(client)
    item = call("GET", "/app/experiment").items[0].item_name
    task = call("GET", "/app/experiment/protocol").tasks[0].name
    call("GET", "/app/workflow/status")
    call("GET", "/app/workflow/queue")
    call.refused(404, "not_found", "GET", "/app/workflow/summary")  # no run yet
    call("GET", "/app/experiment/task_history")
    call("GET", "/app/log")
    call(
        "GET",
        f"/app/experiment/protocol/task_config/{task}",
        "/app/experiment/protocol/task_config/{task_name}",
    )
    # a new lamella has no config of its own until a run gives it one
    call.refused(
        404, "not_found", "GET", f"/app/experiment/items/{item}/task_config/{task}"
    )
    call(
        "GET",
        f"/app/experiment/items/{item}/history",
        "/app/experiment/items/{item_name}/history",
    )
    call("GET", f"/app/experiment/items/{item}", "/app/experiment/items/{item_name}")
    call(
        "GET",
        f"/app/experiment/items/{item}/outputs",
        "/app/experiment/items/{item_name}/outputs",
    )
    call("GET", "/app/experiment/protocols")
    call("GET", "/app/experiment/recent")
    call("GET", "/app/experiment/all")
    call("GET", "/app/experiment/files")
    for path in ("experiment.yaml", item):
        call(
            "GET", f"/app/experiment/files/{path}", "/app/experiment/files/{path:path}"
        )
    call("GET", "/app/workflow/proposals")
    call("GET", "/app/events")
    call("GET", "/app/events/history")

    grids = call("GET", "/app/experiment/grids")
    grid = grids.items[0].name
    call("GET", f"/app/experiment/grids/{grid}", "/app/experiment/grids/{grid_name}")
    call.refused(404, "not_found", "GET", "/app/experiment/grids/nowhere")
    call.refused(
        404,
        "not_found",
        "GET",
        f"/app/experiment/grids/{grid}/outputs/none.tif/markers",
    )
    grid_task = call("GET", "/app/experiment/protocol").grid_tasks[0].name
    call(
        "GET",
        f"/app/experiment/grid_protocol/task_config/{grid_task}",
        "/app/experiment/grid_protocol/task_config/{task_name}",
    )
    call("POST", "/app/workflow/grids/plan", json={"task_names": [grid_task]})


def _png() -> str:
    import base64
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.new("L", (8, 8)).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def _flipped(config, path=""):
    """A patch flipping *config*'s first flag, by its dotted path."""
    for key, value in config.items():
        if isinstance(value, bool):
            return {path + key: not value}
        if isinstance(value, dict) and (patch := _flipped(value, f"{path}{key}.")):
            return patch
    return None


def test_the_app_edits_decode_as_their_declared_class(client, tmp_path):
    call = _Checked(client)
    item = call("GET", "/app/experiment").items[0].item_name
    protocol = call("GET", "/app/experiment/protocol")
    order = [task.name for task in protocol.tasks]
    task = order[0]
    grid_task = protocol.grid_tasks[0].name

    call("POST", "/app/experiment/notes", json={"text": "a note", "item_name": item})
    call("POST", "/app/experiment/evidence", json={"upload": _png()})

    # the workflow's tasks
    call(
        "POST",
        "/app/experiment/protocol/supervision",
        json={"task_name": task, "supervise": True},
    )
    call(
        "POST", "/app/workflow/schedule", json={"task_name": task, "scheduled_at": None}
    )
    call("POST", "/app/workflow/options", json={"turn_beams_off": False})
    types = client.post(
        "/app/experiment/protocol/tasks", json={"task_type": "?", "task_name": "x"}
    ).json()["detail"]["task_type_names"]
    call(
        "POST",
        "/app/experiment/protocol/tasks",
        json={"task_type": types[0], "task_name": "Extra"},
    )
    call(
        "POST",
        "/app/experiment/protocol/tasks/Extra/requirements",
        "/app/experiment/protocol/tasks/{task_name}/requirements",
        json={"requires": [task]},
    )
    call(
        "POST",
        "/app/experiment/protocol/tasks/reorder",
        json={"order": [*order, "Extra"]},
    )
    call(
        "DELETE",
        "/app/experiment/protocol/tasks/Extra",
        "/app/experiment/protocol/tasks/{task_name}",
    )
    call(
        "POST", "/app/experiment/protocol/lamella_defaults", json={"use_petname": True}
    )
    call("POST", "/app/experiment/protocol/save", json={"name": "copy"})

    # task configs, each patch flipping a flag and each read its version
    route = "/app/experiment/protocol/task_config/{task_name}"
    read = call("GET", f"/app/experiment/protocol/task_config/{task}", route)
    call(
        "POST",
        f"/app/experiment/protocol/task_config/{task}",
        route,
        json={"patch": _flipped(read.config), "version": read.version},
    )
    milled = "Rough Milling"
    read = call("GET", f"/app/experiment/protocol/task_config/{milled}", route)
    key, milling = next(iter(read.config["milling"].items()))
    stages = [stage["name"] for stage in milling["stages"]]
    call(
        "POST",
        f"/app/experiment/protocol/task_config/{milled}/stages/reorder",
        route + "/stages/reorder",
        json={"milling_key": key, "order": stages, "version": read.version},
    )
    # the item's own copies, from the protocol's
    call(
        "POST",
        f"/app/experiment/items/{item}/apply_protocol",
        "/app/experiment/items/{item_name}/apply_protocol",
        json={"task_names": [task, milled]},
    )
    route = "/app/experiment/items/{item_name}/task_config/{task_name}"
    read = call("GET", f"/app/experiment/items/{item}/task_config/{task}", route)
    call(
        "POST",
        f"/app/experiment/items/{item}/task_config/{task}",
        route,
        json={"patch": _flipped(read.config), "version": read.version},
    )
    read = call("GET", f"/app/experiment/items/{item}/task_config/{milled}", route)
    call(
        "POST",
        f"/app/experiment/items/{item}/task_config/{milled}/stages/reorder",
        route + "/stages/reorder",
        json={"milling_key": key, "order": stages, "version": read.version},
    )
    route = "/app/experiment/grid_protocol/task_config/{task_name}"
    read = call("GET", f"/app/experiment/grid_protocol/task_config/{grid_task}", route)
    call(
        "POST",
        f"/app/experiment/grid_protocol/task_config/{grid_task}",
        route,
        json={"patch": _flipped(read.config), "version": read.version},
    )
    grid_order = [t.name for t in protocol.grid_tasks]
    call(
        "POST",
        "/app/experiment/grid_protocol/tasks/reorder",
        json={"order": grid_order},
    )
    call(
        "POST",
        f"/app/experiment/grid_protocol/tasks/{grid_task}/requirements",
        "/app/experiment/grid_protocol/tasks/{task_name}/requirements",
        json={"requires": []},
    )

    # grids
    grid = call("GET", "/app/experiment/grids").items[0].name
    base = "/app/experiment/grids/{grid_name}"
    call(
        "POST",
        f"/app/experiment/grids/{grid}/quality",
        base + "/quality",
        json={"verdict": "GOOD", "reason": "clean"},
    )
    call(
        "POST",
        f"/app/experiment/grids/{grid}/note",
        base + "/note",
        json={"note": "a note"},
    )
    call(
        "POST",
        f"/app/experiment/grids/{grid}/rename",
        base + "/rename",
        json={"name": "grid-birch"},
    )
    call("DELETE", "/app/experiment/grids/grid-birch", base)

    # items
    added = call("POST", "/app/experiment/items", json={"name": "extra"}).item
    assert added.item_name == "extra"
    base = "/app/experiment/items/{item_name}"
    call(
        "POST",
        "/app/experiment/items/extra/move_to",
        base + "/move_to",
        json={"pose": "MILLING"},
    )
    call(
        "POST", "/app/experiment/items/extra/poses/MILLING", base + "/poses/{pose_name}"
    )
    position = added.poses["MILLING"]
    call(
        "POST",
        "/app/experiment/items/extra/position",
        base + "/position",
        json={"stage_position": position.to_dict()},
    )
    detail = call("GET", "/app/experiment/items/extra", base)
    call(
        "POST",
        "/app/experiment/items/extra",
        base,
        json={"patch": {"description": "moved"}, "version": detail.version},
    )
    call("DELETE", "/app/experiment/items/extra", base)

    # the run
    call("POST", "/app/workflow/stop", json={"reason": "a test"})
    call(
        "POST",
        "/app/workflow/stop_task",
        json={"item_name": item, "task_name": task, "reason": "a test"},
    )
    call("POST", "/app/workflow/grids/plan", json={"task_names": [grid_task]})

    # experiments and protocols
    name = call("GET", "/app/experiment/protocols").protocols[0].name
    call("POST", "/app/experiment/protocol/load", json={"protocol": name})
    created = call("POST", "/app/experiment/create", json={"name": "models-new"})
    assert created.applied and created.experiment.items == []

    # what is not done without a run is refused, saying why
    unknown = call.refused(
        404,
        "not_found",
        "POST",
        "/app/workflow/start",
        json={"task_names": ["Nothing"]},
    )
    assert task in unknown["task_names"]
    call.refused(
        404,
        "not_found",
        "POST",
        "/app/workflow/grids/start",
        json={"task_names": [grid_task], "grid_names": ["none"]},
    )
    for path, body in (
        ("/app/workflow/queue/requeue", {"item_name": item, "task_name": task}),
        (
            "/app/workflow/queue/edit",
            {"item_name": item, "task_name": task, "action": "remove"},
        ),
        (
            "/app/workflow/queue/grids",
            {"task_names": [grid_task], "grid_names": ["none"]},
        ),
    ):
        call.refused(409, "not_running", "POST", path, json=body)

    call(
        "POST",
        "/app/experiment/load",
        json={"path": str(tmp_path / "models-new" / "experiment.yaml")},
    )


def test_with_no_experiment_the_reads_are_refused(client):
    """Every read of the experiment answers 409 ``no_experiment`` when none is
    open; what is not the experiment's still answers."""
    client.app.state.app_context._session.experiment = None
    call = _Checked(client)
    for path in (
        "/app/experiment",
        "/app/experiment/protocol",
        "/app/experiment/task_history",
        "/app/experiment/items/x",
        "/app/experiment/items/x/outputs",
        "/app/experiment/items/x/history",
        "/app/experiment/items/x/task_config/y",
        "/app/experiment/protocol/task_config/y",
        "/app/experiment/grids",
        "/app/experiment/grids/x",
        "/app/experiment/grid_protocol/task_config/y",
        "/app/workflow/proposals",
        "/app/events/history",
        "/app/log",
    ):
        call.refused(409, "no_experiment", "GET", path)
    call("GET", "/app/workflow/status")
    call("GET", "/app/workflow/queue")
    call("GET", "/app/events")


def test_every_app_route_declares_its_answer(client):
    """A route answers a declared class, or a file (an image, a bundle)."""
    images = {
        "/app/report",
        "/app/experiment/items/{item_name}/outputs/{filename:path}",
        "/app/experiment/grids/{grid_name}/outputs/{filename:path}",
        "/app/experiment/planes/{path:path}",
        "/app/experiment/export/image",
        "/app/experiment/export/animation",
        "/app/knowledge/{section}/{id}/images/{name}",
    }
    untyped = [
        (method, path)
        for (method, path), model in _models(client).items()
        if model is None and path not in images and not path.startswith("/app/agent")
    ]
    assert untyped == []


def test_each_app_tool_returns_its_route_s_class(client):
    """`ToolSpec.returns` names what the tool's route answers, as the app
    writes it (`answer_class`)."""
    import re

    from fibsem.api.catalog import CATALOG
    from fibsem.api.responses import answer_class

    def shape(path):
        return re.sub(r"\{[^}]*\}", "{}", path)

    models = {(m, shape(p)): model for (m, p), model in _models(client).items()}
    types = client.app.state.app_context.answer_types
    for spec in CATALOG:
        if spec.router != "app":
            continue
        model = models[spec.method, shape(spec.path)]
        expected = answer_class(spec.answers, types) if spec.returns else None
        assert model == expected, spec.name
