"""The FIB autofocus step in the spot burn task, from real runs on Demo.

With ``autofocus`` on, the task focuses the ion beam at the field of view of the
reference image the points are placed on, before taking it, and keeps the
sweep's own record in its autofunctions folder. Off, it does not focus. A Stop
during the sweep is a cancellation, not a failure.
"""

import os
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from psygnal.containers import EventedDict

import fibsem.config as cfg
from fibsem import utils
from fibsem.applications.autolamella.structures import Experiment, Lamella
from fibsem.cancellation import OperationCancelledError
from fibsem.structures.settings import BeamType, Point
from fibsem.workflows.events.recording import EVENTS_FILENAME, read_events
from fibsem.workflows.site_tasks.spot_burn import (
    SpotBurnFiducialTask,
    SpotBurnFiducialTaskConfig,
)
from tests.protocols import planned, task_protocol
from tests.run_state import run_lamellae

SPOT_BURN = "Spot Burn"
ARCTIS = os.path.join(cfg.SHIPPED_CONFIG_PATH, "sim-arctis-configuration.yaml")


@pytest.fixture
def microscope():
    microscope, _ = utils.setup_session(config_path=ARCTIS)
    yield microscope
    microscope.disconnect()


def _config(autofocus: bool) -> SpotBurnFiducialTaskConfig:
    config = SpotBurnFiducialTaskConfig(
        task_name=SPOT_BURN, autofocus=autofocus, coordinates=[Point(0.5, 0.5)]
    )
    # Small FIB-only images keep the run quick; the steps are the same.
    config.reference_imaging.acquire_sem = False
    config.reference_imaging.acquire_image2 = False
    config.imaging.resolution = [384, 256]
    return config


def _run(microscope, tmp_path, autofocus: bool):
    """A real spot burn run; its lamella and the steps it recorded."""
    config = _config(autofocus)
    experiment = Experiment(path=tmp_path, name="spot-burn")
    experiment.task_protocol = task_protocol(planned(name=SPOT_BURN, config=config))
    experiment.add_new_lamella(microscope.get_state(), EventedDict({SPOT_BURN: config}))
    experiment.save()

    run_lamellae(microscope, experiment, [SPOT_BURN])

    records = list(read_events(Path(experiment.path) / EVENTS_FILENAME))
    return experiment.positions[0], records


def _first(records, kind, **payload):
    for i, record in enumerate(records):
        found = record.get("payload") or {}
        if record["kind"] == kind and all(
            found.get(k) == v for k, v in payload.items()
        ):
            return i, found
    raise AssertionError(f"no {kind} {payload}")


def test_autofocus_runs_on_the_ion_beam_before_the_reference_image(
    microscope, tmp_path
):
    """The points are placed on that image, so focusing after it would be too late;
    and the sweep is scored on the view the task goes on to use."""
    lamella, records = _run(microscope, tmp_path, autofocus=True)

    focus, sweep = _first(records, "autofocus")
    reference, _ = _first(records, "image_acquired", beam_type="ION")
    burn, _ = _first(records, "spot_burn_started")
    assert focus < reference < burn
    field_of_view = lamella.task_config[SPOT_BURN].reference_imaging.field_of_view1
    assert (sweep["beam_type"], sweep["hfw"]) == ("ION", pytest.approx(field_of_view))
    assert lamella.has_completed_task(SPOT_BURN)
    # The sweep keeps its own record, in the run's autofunctions folder.
    folder = Path(lamella.path) / SPOT_BURN
    runs = list(folder.glob(f"*/autofunctions/{SPOT_BURN}_autofocus_*/*.tif"))
    assert runs, f"no sweep images under {folder}"


def test_without_autofocus_nothing_is_focused(microscope, tmp_path):
    lamella, records = _run(microscope, tmp_path, autofocus=False)

    assert "autofocus" not in {r["kind"] for r in records}
    assert lamella.has_completed_task(SPOT_BURN)


def _task(microscope, tmp_path) -> SpotBurnFiducialTask:
    lamella = Lamella(path=tmp_path / "lam", number=0, petname="test")
    (tmp_path / "lam").mkdir()
    experiment = SimpleNamespace(item_path=lambda item: item.path)
    return SpotBurnFiducialTask(
        microscope, _config(True), lamella, experiment=experiment
    )


def test_a_stop_during_the_sweep_is_a_cancellation(microscope, tmp_path):
    task = _task(microscope, tmp_path)
    task._stop_event = threading.Event()
    task._stop_event.set()
    before = microscope.beams[BeamType.ION].working_distance.value

    with pytest.raises(OperationCancelledError) as stopped:
        task._run_autofocus(BeamType.ION)

    assert task._is_cancellation(stopped.value) is True
    assert microscope.beams[BeamType.ION].working_distance.value == pytest.approx(
        before
    )


def test_the_sweep_defaults_to_the_task_s_imaging_field_width(
    microscope, tmp_path, monkeypatch
):
    """The task's own imaging, not an attribute only two tasks set mid-run; and
    an explicit 0 is not replaced by it."""
    import fibsem.autofunctions.autofocus as af

    asked = []
    monkeypatch.setattr(
        af, "run_auto_focus", lambda microscope, **kwargs: asked.append(kwargs["hfw"])
    )
    task = _task(microscope, tmp_path)

    task._run_autofocus(BeamType.ION)
    task._run_autofocus(BeamType.ION, hfw=0)

    assert asked == [task.config.imaging.hfw, 0]


def test_a_sweep_the_backend_declines_is_skipped_and_saves_nothing(
    microscope, tmp_path, monkeypatch
):
    """run_auto_focus returns None where the working distance cannot be set (the
    ion beam on one vendor): the task says skipped and writes no artifact."""
    import fibsem.autofunctions.autofocus as af

    monkeypatch.setattr(af, "run_auto_focus", lambda microscope, **kwargs: None)
    task = _task(microscope, tmp_path)
    said = []
    task.log_status_message = lambda *a, **k: said.append(a)

    assert task._run_autofocus(BeamType.ION, hfw=150e-6) is None

    assert any("skipped" in str(line).lower() for line in said)
    assert not os.path.exists(os.path.join(task.item.path, "autofunctions"))


def test_autofocus_is_an_opt_in_task_setting():
    """Off by default and for protocols saved before it; on the task's settings
    form; not part of what is burned."""
    config = SpotBurnFiducialTaskConfig(task_name=SPOT_BURN)
    assert config.autofocus is False
    assert "autofocus" in config.parameters
    assert not hasattr(_config(True).to_settings(), "autofocus")
    older = SpotBurnFiducialTaskConfig.from_dict(
        {"task_type": "SPOT_BURN_FIDUCIAL", "parameters": {}}
    )
    assert older.autofocus is False


def test_config_imaging_hands_back_the_stored_object_not_a_copy():
    """What makes reading config.imaging safe: the acquisition helpers change
    `.hfw` on the object select_position captured, and the default must follow."""
    config = SpotBurnFiducialTaskConfig(task_name=SPOT_BURN)
    assert config.imaging is config.reference_imaging.imaging is config.imaging
    config.imaging.hfw = 1.234e-4
    assert config.imaging.hfw == 1.234e-4
