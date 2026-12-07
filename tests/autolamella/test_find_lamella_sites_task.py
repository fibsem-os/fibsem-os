"""The Find lamella sites grid task on the Arctis simulator.

A FIB overview at the milling angle records tiles; the task reads them and adds
a lamella per site. The model is the simulator's own labels, read at each
tile's stage position, so the test checks the task and not a network.
"""

import contextlib
import logging
import math
import os
import time
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy import ndimage as ndi

from fibsem import config as cfg
from fibsem.alignment import ALIGNMENT_SUBDIR
from fibsem.alignment.references import crop_reference
from fibsem.applications.autolamella.structures import (
    AutoLamellaTaskProtocol,
    Experiment,
)
from fibsem.applications.autolamella.workflows import grid_sites
from fibsem.applications.autolamella.workflows.grid_sites import (
    SITE_REFERENCE_FILENAME,
    SITES_ROLE,
    FindLamellaSitesGridTaskConfig,
)
from fibsem.applications.autolamella.workflows.tasks.rough import MillRoughTaskConfig
from fibsem.applications.autolamella.workflows.tasks.select_position import (
    SelectMillingPositionTaskConfig,
)
from fibsem.applications.session import AppSession
from fibsem.drivers.demo.sim import labels as sim_labels
from fibsem.structures.image import FibsemImage
from fibsem.structures.settings import (
    DEFAULT_ALIGNMENT_AREA,
    BeamType,
    FibsemRectangle,
    ImageSettings,
    OverviewAcquisitionSettings,
    Point,
)
from fibsem.workflows.grid import BeamOverviewGridTaskConfig
from fibsem.workflows.grid.manager import GridTaskManager
from fibsem.workflows.grid.runs import check_grid_run
from fibsem.workflows.grid.sites import read_sites
from fibsem.workflows.outputs import item_outputs
from fibsem.workflows.runner import GRIDS, RunRequest
from fibsem.workflows.status import TaskStatus
from tests.fixtures.microscopes import demo_session
from tests.protocols import add_planned, planned

OVERVIEW = "FIB overview"
FIND = "Find sites"
HFW = 100e-6
RES = 1024
SIM_CLASSES = {"target": 3, "grid_bar": 2, "contamination": 7, "crack": 6}


@pytest.fixture
def microscope(tmp_path_factory):
    """The Arctis simulator with its grid turned and its stage error off, so
    the sites, and where the stage lands, are the same every run."""
    with open(
        os.path.join(cfg.SHIPPED_CONFIG_PATH, "sim-arctis-configuration.yaml")
    ) as f:
        config = yaml.safe_load(f)
    config["sim"]["sample"]["grid_rotation"] = 12
    config["sim"]["stage_error"]["enabled"] = False
    # the cell sizes these sites and their 1 um check were laid out with
    config["sim"]["sample"]["rpe_radius"] = [11e-6, 21e-6]
    path = tmp_path_factory.mktemp("sim") / "sim.yaml"
    path.write_text(yaml.safe_dump(config))
    microscope = demo_session(str(path))
    yield microscope
    microscope.disconnect()


class _Card:
    label = "sim-labels@1"

    def class_id(self, key):
        return SIM_CLASSES[key]


class _Segmentation:
    def __init__(self, mask, warnings=()):
        self.mask = mask
        self.warnings = list(warnings)


class _SimLabels:
    """The simulator's labels for a tile, standing in for a model."""

    card = _Card()
    sha256 = "0" * 64
    warnings: tuple = ()

    def __init__(self, microscope):
        self.microscope = microscope

    def segment(self, tile):
        self.microscope.stage_movement.safe_absolute_stage_movement(
            tile.metadata.microscope_state.stage_position
        )
        found = sim_labels.of(self.microscope, BeamType.ION, HFW, (RES, RES))
        return _Segmentation(found.classes, self.warnings)


@pytest.fixture
def sim_model(microscope, monkeypatch):
    class Runtime:
        @contextlib.contextmanager
        def lease(self, path):
            yield _SimLabels(microscope)

    monkeypatch.setattr(grid_sites, "default_runtime", lambda: Runtime())


def _experiment(path, microscope, **find):
    exp = Experiment(path=path, name="exp")
    (path / "exp").mkdir()
    exp.task_protocol = AutoLamellaTaskProtocol()
    overview = OverviewAcquisitionSettings(
        image_settings=ImageSettings(
            resolution=(RES, RES), hfw=HFW, beam_type=BeamType.ION, dwell_time=1e-6
        ),
        nrows=1,
        ncols=5,
    )
    exp.grid_protocol.add(
        BeamOverviewGridTaskConfig(
            task_name=OVERVIEW, orientation="MILLING", settings=overview
        )
    )
    exp.grid_protocol.add(
        FindLamellaSitesGridTaskConfig(task_name=FIND, model="sim", **find)
    )
    exp.sync_grids_from_inventory(microscope.sample_handling)
    return exp


def _run(microscope, exp, tasks):
    GridTaskManager(microscope, exp).run(tasks, [exp.grids[0].name])
    return {run.name: run for run in exp.grids[0].task_history}


def _cell_offset_um(microscope, position) -> float:
    """How far the nearest cell's centre is from the centre of the FIB view."""
    microscope.stage_movement.safe_absolute_stage_movement(position)
    classes = sim_labels.of(microscope, BeamType.ION, HFW, (RES, RES)).classes
    cells, n = ndi.label(classes == SIM_CLASSES["target"])
    centres = ndi.center_of_mass(cells > 0, cells, range(1, n + 1))
    nearest = min(math.hypot(r - RES / 2, c - RES / 2) for r, c in centres)
    return nearest * HFW / RES * 1e6


@pytest.mark.slow
@pytest.mark.hardware_sim
def test_sites_become_lamellae_centred_on_their_cells(tmp_path, microscope, sim_model):
    exp = _experiment(tmp_path, microscope)
    runs = _run(microscope, exp, [OVERVIEW, FIND])
    assert runs[FIND].status is TaskStatus.Completed, runs[FIND].status_message
    grid = exp.grids[0]
    lamellae = exp.get_lamellae_for_grid(grid)
    assert lamellae, "the simulated grid should give at least one site"

    assert item_outputs(exp, grid, SITES_ROLE)
    sites = read_sites(exp, grid)
    assert all(s.status.actor == "auto-targeting" for s in sites)
    assert all(s.metadata["finder"] == "auto-targeting" for s in sites)
    assert sorted(s.name for s in sites)[0] == "site-01"
    added = {s.item_name for s in sites if s.item_name}
    assert all(s.status.state == "kept" for s in sites if s.item_name)
    assert added == {lam.name for lam in lamellae}
    for lamella in lamellae:
        assert os.path.isfile(os.path.join(str(lamella.path), SITE_REFERENCE_FILENAME))
        assert _cell_offset_um(microscope, lamella.stage_position) < 1.0

    # Run again: the same sites are already lamellae, so none is added twice,
    # and the shared list keeps their names.
    runs = _run(microscope, exp, [FIND])
    assert runs[FIND].status is TaskStatus.Completed
    assert len(exp.get_lamellae_for_grid(grid)) == len(lamellae)
    again = read_sites(exp, grid)
    kept = {s.name: s.item_name for s in sites if s.item_name}
    assert {s.name: s.item_name for s in again if s.name in kept} == kept
    assert all(s.status.state == "kept" for s in again if s.name in kept)
    assert all(
        s.metadata["note"] == "found with sim-labels@1 (sha256 000000000000)"
        for s in again
    )


@pytest.mark.slow
@pytest.mark.hardware_sim
def test_record_only_adds_no_lamellae(tmp_path, microscope, sim_model):
    exp = _experiment(tmp_path, microscope, add_lamellae=False)
    runs = _run(microscope, exp, [OVERVIEW, FIND])
    assert runs[FIND].status is TaskStatus.Completed
    assert len(exp.positions) == 0
    assert item_outputs(exp, exp.grids[0], SITES_ROLE)


@pytest.mark.slow
@pytest.mark.hardware_sim
def test_a_model_out_of_its_range_warns_and_still_adds_lamellae(
    tmp_path, microscope, sim_model, monkeypatch, caplog
):
    monkeypatch.setattr(_SimLabels, "warnings", ("pixel size is outside the range",))
    exp = _experiment(tmp_path, microscope)
    with caplog.at_level(logging.WARNING, logger=grid_sites.__name__):
        runs = _run(microscope, exp, [OVERVIEW, FIND])
    assert runs[FIND].status is TaskStatus.Completed, runs[FIND].status_message
    assert "outside the range" in caplog.text
    assert exp.get_lamellae_for_grid(exp.grids[0])


def test_no_overview_tiles_fails_with_the_reason(tmp_path, microscope, sim_model):
    exp = _experiment(tmp_path, microscope)
    runs = _run(microscope, exp, [FIND])
    assert runs[FIND].status is TaskStatus.Failed
    assert "no FIB overview tiles" in runs[FIND].status_message


def test_the_site_reference_is_the_patch_around_the_site():
    tile = FibsemImage.generate_blank_image(
        resolution=(400, 200), pixel_size=Point(1e-7, 1e-7)
    )
    tile.data = np.arange(400 * 200, dtype=np.uint16).reshape(200, 400) % 251
    tile.data = tile.data.astype(np.uint8)
    crop = crop_reference(tile, (100.0, 80.0), 0.25)
    assert crop.data.shape == (100, 100)
    assert (crop.data == tile.data[30:130, 50:150]).all()
    area = crop.metadata.image_settings.reduced_area
    assert (area.left, area.top, area.width, area.height) == pytest.approx(
        (0.375, 0.25, 0.25, 0.5)
    )
    # Near an edge the patch shrinks to stay centred on the site.
    near = crop_reference(tile, (390.0, 100.0), 0.25)
    assert near.data.shape == (100, 18)


SETUP = "Setup"


@pytest.mark.slow
@pytest.mark.hardware_sim
def test_the_grid_run_starts_the_lamella_workflow_on_the_new_sites(
    tmp_path, microscope, sim_model
):
    """Overview, sites, then the lamella workflow by itself: Select position
    aligns each lamella to its site crop, with no one asked."""
    exp = _experiment(tmp_path, microscope)
    add_planned(
        exp.task_protocol,
        planned(
            SETUP,
            config=SelectMillingPositionTaskConfig(
                milling_angle=15,
                use_autofocus=False,
                select_poi=False,
                confirm_position=False,
                confirm_tilt=False,
                confirm_alignment_area=False,
            ),
        ),
    )
    session = AppSession()
    session.microscope = microscope
    session.experiment = exp
    started = session.runner.start(
        exp,
        RunRequest(
            kind=GRIDS,
            task_names=(OVERVIEW, FIND),
            names=(exp.grids[0].name,),
            options={"lamellae_at_end": True},
        ),
    )
    assert started.started, started.reason
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        session.runner.join(5)
        lamellae = exp.positions
        if (
            lamellae
            and all(
                any(run.name == SETUP for run in lam.task_history) for lam in lamellae
            )
            and not session.runner.is_running
        ):
            break
    lamellae = list(exp.positions)
    assert lamellae
    for lamella in lamellae:
        setup = [run for run in lamella.task_history if run.name == SETUP]
        assert setup and setup[-1].status is TaskStatus.Completed, (
            setup[-1].status_message if setup else "Setup never ran"
        )
        assert _cell_offset_um(microscope, lamella.stage_position) < 1.0
        aligned = list(Path(lamella.path).rglob("*AlignmentResult*")) or list(
            Path(lamella.path).rglob(f"*{ALIGNMENT_SUBDIR}*")
        )
        assert aligned, f"no site alignment saved for {lamella.name}"


def test_lamellae_at_end_is_refused_with_an_unload(tmp_path, microscope):
    exp = _experiment(tmp_path, microscope)
    checked = check_grid_run(
        exp,
        microscope,
        RunRequest(
            kind=GRIDS,
            task_names=(OVERVIEW,),
            options={"lamellae_at_end": True, "unload_at_end": True},
        ),
    )
    assert not checked.started
    assert "unloaded" in checked.reason


@pytest.mark.slow
@pytest.mark.hardware_sim
def test_the_protocol_s_trenches_and_alignment_area_are_used(
    tmp_path, microscope, sim_model
):
    """With Rough Milling and Setup in the protocol, every kept site's trenches
    are clear of the bars, and alignment areas lie over a bar."""
    exp = _experiment(tmp_path, microscope)
    add_planned(
        exp.task_protocol,
        planned("Rough", config=MillRoughTaskConfig()),
        planned(SETUP, config=SelectMillingPositionTaskConfig()),
    )
    runs = _run(microscope, exp, [OVERVIEW, FIND])
    assert runs[FIND].status is TaskStatus.Completed, runs[FIND].status_message
    sites = read_sites(exp, exp.grids[0])
    kept = [s for s in sites if s.item_name]
    assert kept
    assert all(s.metadata["sub_scores"]["pattern_on_bar"] <= 0.2 for s in kept)
    default = FibsemRectangle.from_dict(DEFAULT_ALIGNMENT_AREA)
    placed = [lam for lam in exp.positions if lam.alignment_area != default]
    assert placed, "no lamella had its alignment area put on a bar"
    setup = SelectMillingPositionTaskConfig()
    fov = setup.reference_imaging.field_of_view1
    w, h = setup.imaging.resolution
    for lamella in placed:
        area = lamella.alignment_area
        assert area.is_valid_reduced_area
        microscope.stage_movement.safe_absolute_stage_movement(lamella.stage_position)
        classes = sim_labels.of(
            microscope, BeamType.ION, fov, (int(w / 2), int(h / 2))
        ).classes
        rows, cols = classes.shape
        patch = classes[
            int(area.top * rows) : int((area.top + area.height) * rows),
            int(area.left * cols) : int((area.left + area.width) * cols),
        ]
        assert (patch == SIM_CLASSES["grid_bar"]).mean() > 0.3
