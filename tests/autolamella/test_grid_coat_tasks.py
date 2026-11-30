"""The GIS Deposition and Sputter Coating grid tasks on the Arctis simulator."""

import pytest

from fibsem.applications.autolamella.structures import (
    AutoLamellaTaskProtocol,
    Experiment,
)
from fibsem.drivers.demo.devices import _sample_scene
from fibsem.workflows.grid.coating import (
    GisDepositionGridTaskConfig,
    SputterCoatingGridTaskConfig,
)
from fibsem.workflows.grid.manager import GridTaskManager
from fibsem.workflows.status import TaskStatus
from tests.fixtures.microscopes import demo_microscope

GIS = "GIS Deposition"
SPUTTER = "Sputter Coating"

microscope = demo_microscope("sim-arctis-configuration.yaml", scope="function")


@pytest.fixture
def experiment(tmp_path, microscope):
    exp = Experiment(path=tmp_path, name="exp")
    (tmp_path / "exp").mkdir()
    exp.task_protocol = AutoLamellaTaskProtocol()
    exp.grid_protocol.add(GisDepositionGridTaskConfig(task_name=GIS, seconds=5))
    exp.grid_protocol.add(SputterCoatingGridTaskConfig(task_name=SPUTTER, seconds=5))
    exp.sync_grids_from_inventory(microscope.sample_handling)
    return exp


def _run(microscope, exp, tasks):
    GridTaskManager(microscope, exp).run(tasks, [exp.grids[0].name])
    return {run.name: run for run in exp.grids[0].task_history}


@pytest.mark.hardware_sim
def test_each_coat_runs_on_the_grid(microscope, experiment):
    scene = _sample_scene(microscope)
    runs = _run(microscope, experiment, [GIS, SPUTTER])
    assert runs[GIS].status is TaskStatus.Completed, runs[GIS].status_message
    assert runs[SPUTTER].status is TaskStatus.Completed, runs[SPUTTER].status_message
    assert scene.gis_thickness > 0
    assert scene.sputter_thickness > 0


@pytest.mark.hardware_sim
def test_an_instrument_without_a_gis_says_so(microscope, experiment, monkeypatch):
    monkeypatch.setattr(microscope, "coating", None)
    runs = _run(microscope, experiment, [GIS])
    assert runs[GIS].status is TaskStatus.Failed
    assert "no coating service" in runs[GIS].status_message


def test_the_coater_numbers_slots_from_one(microscope):
    coater = microscope.coating.sputter_coater
    assert [coater.grid_number(i) for i in (0, 1)] == [1, 2]

