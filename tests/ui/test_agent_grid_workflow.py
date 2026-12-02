"""The grid run verbs end to end: a remote start request validated and started on
the GUI thread, sharing the lamella run's worker slot, and the plan that goes
before it. Same three-thread shape as the lamella start test."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import threading
import time

import pytest

pytest.importorskip("qtpy.QtWidgets")

from fastapi.testclient import TestClient  # noqa: E402
from psygnal.containers import EventedDict  # noqa: E402

from fibsem.applications.autolamella.server import AutoLamellaAppContext  # noqa: E402
from fibsem.applications.autolamella.structures import (  # noqa: E402
    AutoLamellaTaskProtocol,
    Experiment,
)
from fibsem.applications.autolamella.ui.window import AutoLamellaWindow  # noqa: E402
from fibsem.server import AuthConfig, build_server  # noqa: E402
from fibsem.server.agent.part import agent_part
from fibsem.structures.settings import MicroscopeState  # noqa: E402
from fibsem.workflows.grid.imaging import (  # noqa: E402
    BeamOverviewGridTaskConfig,
)
from fibsem.workflows.grid.manager import (  # noqa: E402
    LOAD_ENTRY_NAME,
)
from fibsem.workflows.grids import GridRecord  # noqa: E402
from fibsem.workflows.runner import GRIDS
from tests.fixtures.connecting import connect_and_wait  # noqa: E402
from tests.fixtures.main_window import close_window  # noqa: E402
from tests.run_state import hold_runs

TOKEN = "test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


@pytest.fixture
def ui(qapp, monkeypatch, tmp_path):
    import fibsem.config as fibsem_config

    arctis_config = os.path.join(
        os.path.dirname(fibsem_config.__file__),
        "config",
        "sim-arctis-configuration.yaml",
    )
    widget = AutoLamellaWindow()
    monkeypatch.setattr(
        widget.system_widget,
        "load_configuration",
        lambda configuration_name=None: arctis_config,
    )
    connect_and_wait(widget.system_widget)

    experiment = Experiment(path=tmp_path, name="grid-start")
    experiment.task_protocol = AutoLamellaTaskProtocol()
    experiment.grid_protocol.add(BeamOverviewGridTaskConfig(task_name="overview_sem"))
    experiment.add_grid(GridRecord(name="grid-aspen"))
    experiment.add_grid(GridRecord(name="grid-birch"))
    experiment.add_new_lamella(MicroscopeState(), EventedDict())
    widget.experiment = experiment

    yield widget
    widget.experiment = None
    if widget.microscope is not None:
        widget.microscope.disconnect()
    close_window(widget)
    widget.deleteLater()
    qapp.processEvents()


def _client(ui, arm_control):
    app = build_server(
        ui.microscope,
        app_context=AutoLamellaAppContext(ui.session),
        auth=AuthConfig.generate(
            level="drive" if arm_control else "watch", token=TOKEN
        ),
        agent=agent_part(),
    )
    return TestClient(app, raise_server_exceptions=False)


def _spin_until(qapp, predicate, timeout_s=10.0):
    deadline = time.monotonic() + timeout_s
    while not predicate():
        if time.monotonic() > deadline:
            raise TimeoutError("condition not reached")
        qapp.processEvents()
        time.sleep(0.01)


def _post(qapp, client, path, body):
    """POST from another thread while the GUI thread spins, like production."""
    posted = {}

    def do_post():
        posted["response"] = client.post(path, headers=AUTH, json=body)

    threading.Thread(target=do_post, daemon=True).start()
    _spin_until(qapp, lambda: "response" in posted)
    return posted["response"]


def _refused(resp, status):
    """*resp* is a refusal with *status*; its detail."""
    assert resp.status_code == status, resp.text
    return resp.json()["detail"]


def test_grid_start_validates_and_starts_on_the_gui_thread(ui, qapp, monkeypatch):
    held = hold_runs(monkeypatch, GRIDS)
    runner = ui.session.runner

    def calls():
        return [
            (
                list(r.task_names),
                list(r.names) if r.names is not None else None,
                r.option("inventory_first"),
            )
            for r in held.requests
        ]

    def ends():
        return [
            (r.option("unload_at_end"), r.option("report_at_end"))
            for r in held.requests
        ]

    with _client(ui, arm_control=True) as client:
        # The protocol read names the grid tasks a run can use.
        protocol = client.get("/app/experiment/protocol", headers=AUTH).json()
        assert protocol["grid_tasks"] == [
            {"name": "overview_sem", "type": "BEAM_OVERVIEW_GRID"}
        ]

        refused = _refused(
            _post(
                qapp, client, "/app/workflow/grids/start", {"task_names": ["No Such"]}
            ),
            404,
        )
        assert refused["task_names"] == ["overview_sem"]

        refused = _refused(
            _post(
                qapp,
                client,
                "/app/workflow/grids/start",
                {"task_names": ["overview_sem"], "grid_names": ["grid-oak"]},
            ),
            404,
        )
        assert refused["grid_names"] == ["grid-aspen", "grid-birch"]

        refused = _refused(
            _post(
                qapp,
                client,
                "/app/workflow/grids/start",
                {
                    "task_names": ["overview_sem"],
                    "grid_names": ["grid-aspen"],
                    "screen_all": True,
                },
            ),
            422,
        )
        assert "screen_all" in refused["message"]
        assert calls() == []

        # Omitted grids means every recorded grid; the plan comes back with it.
        started = _post(
            qapp, client, "/app/workflow/grids/start", {"task_names": ["overview_sem"]}
        ).json()
        assert started["started"] is True
        assert started["screen_all"] is False
        assert started["plan"] == [
            {"grid": "grid-aspen", "step": LOAD_ENTRY_NAME},
            {"grid": "grid-aspen", "step": "overview_sem"},
            {"grid": "grid-birch", "step": LOAD_ENTRY_NAME},
            {"grid": "grid-birch", "step": "overview_sem"},
        ]
        assert calls() == [(["overview_sem"], ["grid-aspen", "grid-birch"], False)]

        # One worker slot: while it is "running", neither kind of run may start.
        again = _refused(
            _post(
                qapp,
                client,
                "/app/workflow/grids/start",
                {"task_names": ["overview_sem"]},
            ),
            409,
        )
        assert "already running" in again["message"]
        lamella = _refused(
            _post(
                qapp, client, "/app/workflow/start", {"task_names": ["overview_sem"]}
            ),
            409,
        )
        assert "already running" in lamella["message"]
        held.end(runner)

        # Screen all grids: inventory first, no grid list, no plan to promise.
        screened = _post(
            qapp,
            client,
            "/app/workflow/grids/start",
            {"task_names": ["overview_sem"], "screen_all": True},
        ).json()
        assert screened == {"started": True, "screen_all": True}
        assert calls()[-1] == (["overview_sem"], None, True)
        held.end(runner)

        # The confirmation's end-of-run options reach the run.
        assert ends()[-1] == (False, False)
        ended = _post(
            qapp,
            client,
            "/app/workflow/grids/start",
            {
                "task_names": ["overview_sem"],
                "unload_at_end": True,
                "report_at_end": True,
            },
        ).json()
        assert ended["started"] is True
        assert ends()[-1] == (True, True)
        held.end(runner)


def test_grid_start_requires_control_and_a_valid_body(ui, qapp):
    with _client(ui, arm_control=False) as client:
        refused = client.post(
            "/app/workflow/grids/start", headers=AUTH, json={"task_names": ["x"]}
        )
        assert refused.status_code == 403
        assert refused.json()["detail"]["level"] == "watch"
        # The plan is a read: it needs no arming.
        plan = client.post(
            "/app/workflow/grids/plan",
            headers=AUTH,
            json={"task_names": ["overview_sem"]},
        )
        assert plan.status_code == 200
        # The confirmation's time, and the overview's tiles and size.
        estimate = plan.json()["estimate"]
        assert estimate["seconds"] > 0
        (task,) = estimate["tasks"]
        assert task["task_name"] == "overview_sem" and task["count"] == 2
        assert (
            task["overview"]["tiles"]
            == task["overview"]["nrows"] * task["overview"]["ncols"]
        )
    with _client(ui, arm_control=True) as client:
        for body, error_type in (
            ({}, "missing_field"),
            ({"task_names": []}, "missing_field"),
            ({"task_names": ["x"], "screen_all": "yes"}, "invalid"),
        ):
            rejected = client.post("/app/workflow/grids/start", headers=AUTH, json=body)
            assert rejected.status_code == 422, body
            assert rejected.json()["detail"]["error_type"] == error_type
