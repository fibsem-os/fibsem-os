"""Fluorescence acquisitions on the experiment's record.

Each test runs the real acquisition code on the simulated FM (this package's
conftest switches to the Arctis simulator configuration), with a real
``EventRecorder`` writing a real ``events.jsonl``, and reads back what it wrote.
"""

import os

import pytest

import fibsem.config as cfg
from fibsem import utils
from fibsem.autofunctions.autofocus import FocusSweepPass
from fibsem.fm.acquisition import acquire_image
from fibsem.fm.calibration import run_coarse_fine_autofocus
from fibsem.fm.structures import (
    AutoFocusMode,
    AutoFocusSettings,
    ChannelSettings,
    EmissionFilter,
    FocusMethod,
    OverviewParameters,
    ZParameters,
)
from fibsem.workflows.events.recording import (
    EVENTS_FILENAME,
    EventRecorder,
    read_events,
)

CHANNEL = ChannelSettings(
    name="GFP",
    excitation_wavelength=488,
    emission_filter=EmissionFilter.band("509 nm", 509),
    power=0.2,
    exposure_time=0.1,
)


ARCTIS = os.path.join(cfg.SHIPPED_CONFIG_PATH, "sim-arctis-configuration.yaml")


@pytest.fixture
def microscope():
    os.environ.setdefault("FIBSEM_SIM_NO_DELAY", "1")
    microscope, _ = utils.setup_session(manufacturer="Demo", ip_address="localhost")
    microscope.system.stage.shuttle_pre_tilt = 0
    microscope.stage_device.compustage = True
    microscope.stage_movement.move_to_device("FM")
    return microscope


def _recorded(tmp_path, kind):
    path = tmp_path / EVENTS_FILENAME
    return [r for r in read_events(path) if r["kind"] == kind] if path.exists() else []


def test_a_z_stack_records_the_file_it_was_saved_to(microscope, tmp_path):
    filename = str(tmp_path / "01-lamella-zstack.ome.tiff")
    recorder = EventRecorder(microscope, experiment_path=tmp_path)
    try:
        image = acquire_image(
            microscope.fm,
            CHANNEL,
            zparams=ZParameters(zmin=-2e-6, zmax=2e-6, zstep=1e-6),
            filename=filename,
        )
    finally:
        recorder.close()
    (event,) = _recorded(tmp_path, "fm_image_acquired")
    payload = event["payload"]
    assert payload["path"] == image.filepath == filename
    assert os.path.exists(payload["path"])
    assert [c["name"] for c in payload["channels"]] == ["GFP"]
    assert payload["channels"][0]["exposure_time"] == pytest.approx(0.1)
    assert len(payload["z_positions"]) == len(image.metadata.z_positions or [None])
    assert payload["acquired_at"] == image.metadata.acquisition_datetime.isoformat()
    assert payload["overview"] is None


def test_an_image_that_was_not_saved_is_recorded_without_a_path(microscope, tmp_path):
    recorder = EventRecorder(microscope, experiment_path=tmp_path)
    try:
        acquire_image(microscope.fm, CHANNEL)
    finally:
        recorder.close()
    (event,) = _recorded(tmp_path, "fm_image_acquired")
    assert event["payload"]["path"] is None
    assert event["payload"]["z_positions"] is None


def test_an_overview_is_one_event_not_one_per_tile(microscope, tmp_path):
    from fibsem.fm.acquisition import OverviewDestination, acquire_fm_tiled_overview

    parameters = OverviewParameters(
        rows=2, cols=2, overlap=0.1, use_zstack=False, autofocus_mode=AutoFocusMode.NONE
    )
    recorder = EventRecorder(microscope, experiment_path=tmp_path)
    try:
        path = acquire_fm_tiled_overview(
            microscope,
            [CHANNEL],
            parameters,
            OverviewDestination.create(str(tmp_path)),
        ).mosaic_path
    finally:
        recorder.close()
    (event,) = _recorded(tmp_path, "fm_image_acquired")  # not the four tiles
    assert event["payload"]["path"] == path and os.path.exists(path)
    assert event["payload"]["overview"] == {"rows": 2, "cols": 2, "overlap": 0.1}


def _af_settings():
    return AutoFocusSettings(
        passes=[
            FocusSweepPass(search_range=4e-6, step_size=2e-6),
            FocusSweepPass(search_range=2e-6, step_size=1e-6),
        ],
        method=FocusMethod.LAPLACIAN,
    )


def test_fm_autofocus_records_where_it_moved_the_objective(tmp_path):
    # The 3D sim, at its focus, so the sweep has a real peak to find.
    microscope, _ = utils.setup_session(config_path=ARCTIS)
    objective = microscope.fm.objective
    objective.move_absolute(objective.focus_position)
    recorder = EventRecorder(microscope, experiment_path=tmp_path)
    try:
        result = run_coarse_fine_autofocus(
            microscope.fm,
            _af_settings(),
            microscope.fm.default_channel(),
            path=str(tmp_path / "autofunctions"),
            name="af",
        )
    finally:
        recorder.close()
        microscope.disconnect()
    (event,) = _recorded(tmp_path, "fm_autofocus")
    payload = event["payload"]
    assert payload["status"] == "completed"
    assert payload["position"] == pytest.approx(result.working_distance)
    assert payload["initial_position"] == pytest.approx(result.initial_working_distance)
    assert payload["passes"] == payload["completed_passes"] == 2
    # when it started, for its duration, and where it saved, for its figure
    assert payload["started_at"] < event["t"]
    assert payload["path"] == str(tmp_path / "autofunctions" / "af")
    assert os.path.isfile(os.path.join(payload["path"], "plot.png"))


def test_a_stopped_fm_autofocus_is_recorded_as_cancelled(microscope, tmp_path):
    import threading

    stop = threading.Event()
    stop.set()
    recorder = EventRecorder(microscope, experiment_path=tmp_path)
    try:
        result = run_coarse_fine_autofocus(
            microscope.fm, _af_settings(), CHANNEL, stop_event=stop
        )
    finally:
        recorder.close()
    assert result is None
    (event,) = _recorded(tmp_path, "fm_autofocus")
    assert event["payload"]["status"] == "cancelled"
    assert event["payload"]["completed_passes"] == 0


def test_a_failed_fm_autofocus_is_recorded_and_raised(
    microscope, tmp_path, monkeypatch
):
    def broken(*args, **kwargs):
        raise RuntimeError("the camera is not responding")

    monkeypatch.setattr(microscope.fm, "acquire_image", broken)
    recorder = EventRecorder(microscope, experiment_path=tmp_path)
    try:
        with pytest.raises(RuntimeError, match="not responding"):
            run_coarse_fine_autofocus(microscope.fm, _af_settings(), CHANNEL)
    finally:
        recorder.close()
    (event,) = _recorded(tmp_path, "fm_autofocus")
    assert event["payload"]["status"] == "failed"
    assert event["payload"]["error"] == "RuntimeError: the camera is not responding"


def test_an_fm_autofocus_with_no_pass_enabled_is_recorded_as_skipped(
    microscope, tmp_path
):
    settings = _af_settings()
    for sweep_pass in settings.passes:
        sweep_pass.enabled = False
    recorder = EventRecorder(microscope, experiment_path=tmp_path)
    try:
        assert run_coarse_fine_autofocus(microscope.fm, settings, CHANNEL) is None
    finally:
        recorder.close()
    (event,) = _recorded(tmp_path, "fm_autofocus")
    assert event["payload"]["status"] == "skipped"
    assert event["payload"]["reason"] == "no autofocus pass is enabled"


def test_the_objective_records_its_insert_and_retract_not_every_move(
    microscope, tmp_path
):
    objective = microscope.fm.objective
    recorder = EventRecorder(microscope, experiment_path=tmp_path)
    try:
        objective.retract()
        objective.insert()
        objective.move_relative(1e-6)  # a focus step: still inserted
        objective.move_relative(-1e-6)
        objective.retract()
    finally:
        recorder.close()
    states = [
        r["payload"]["state"] for r in _recorded(tmp_path, "objective_state_changed")
    ]
    assert states == ["retracted", "inserted", "retracted"]


def test_report_v2_reads_each_acquisition_once(microscope, tmp_path):
    """A z-stack and a stitched overview, read back as report v2's fm table:
    one row each, with what was acquired and for how long."""
    from fibsem.applications.autolamella.tools.event_tables import read_event_tables
    from fibsem.fm.acquisition import OverviewDestination, acquire_fm_tiled_overview

    recorder = EventRecorder(microscope, experiment_path=tmp_path)
    try:
        stack = acquire_image(
            microscope.fm,
            CHANNEL,
            zparams=ZParameters(zmin=-2e-6, zmax=2e-6, zstep=1e-6),
            filename=str(tmp_path / "01-lamella-zstack.ome.tiff"),
        )
        overview = acquire_fm_tiled_overview(
            microscope,
            [CHANNEL],
            OverviewParameters(
                rows=2,
                cols=2,
                overlap=0.1,
                use_zstack=False,
                autofocus_mode=AutoFocusMode.NONE,
            ),
            OverviewDestination.create(str(tmp_path)),
        ).mosaic_path
    finally:
        recorder.close()

    rows = read_event_tables(tmp_path).fm.to_dict("records")

    first, second = rows
    assert (first["planes"], first["path"]) == (
        len(stack.metadata.z_positions),
        stack.filepath,
    )
    assert not isinstance(first["overview"], str)  # None, or NaN on pandas 3
    assert (second["planes"], second["overview"], second["path"]) == (
        1,
        "2×2",
        overview,
    )
    assert all(r["channels"] == ["GFP"] for r in rows)
    assert all(r["start"] <= r["end"] and r["duration"] >= 0 for r in rows)
