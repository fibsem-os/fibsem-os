"""The FM overview's frame is anchored at the sample's height on an offset FM.

A METEOR's FM entry gives the origin's x and y only (odemis's CALIB dx, dy), and the
overview read the missing z as 0: its sample plane sat 32 mm below the sample. A
double-click near an overview's corner drove the stage 15 mm in y and 21 mm in z under
the inserted objective (odemis simulator, deployment B, 2026-10-26). These hold the
frame to the stage's own position, and the last line of defence to its refusal.
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from copy import deepcopy  # noqa: E402

import pytest  # noqa: E402

pytest.importorskip("qtpy.QtWidgets")

import fibsem.config as cfg  # noqa: E402
from fibsem import utils  # noqa: E402
from fibsem.imaging.overview_session import FLUORESCENCE, OverviewSession  # noqa: E402
from fibsem.structures.settings import FibsemStagePosition  # noqa: E402
from fibsem.ui.fm.widgets import fm_overview_widget as module  # noqa: E402

# A METEOR's sample height: odemis's SAMPLE_CENTERS put the grids at z = 32 mm.
SAMPLE_Z = 32.0e-3


@pytest.fixture
def widget(qapp, monkeypatch):
    microscope, _ = utils.setup_session(
        config_path=os.path.join(cfg.SHIPPED_CONFIG_PATH, "sim-iflm-configuration.yaml")
    )
    sem = microscope.stage_movement.orientation("SEM")
    microscope.stage.move_absolute(
        FibsemStagePosition(x=0.0, y=0.0, z=SAMPLE_Z, r=sem.r, t=sem.t)
    )
    microscope.stage_movement.move_to_device("FM")
    assert microscope.stage.position.get_value().z == pytest.approx(SAMPLE_Z)

    toasts = []
    monkeypatch.setattr(
        module.notification_service,
        "show_toast",
        lambda message, *a, **k: toasts.append(message),
    )
    built = module.FMOverviewWidget(OverviewSession(microscope, FLUORESCENCE))
    built.toasts = toasts
    yield built
    built.close()


def test_the_stage_maps_back_onto_itself(widget):
    """Where the stage is, drawn and read back, is where the stage is: a frame
    anchored at the wrong height reads it back somewhere else along the tilted plane."""
    here = widget.microscope.stage.position.get_value()
    frame = widget._frame(fresh=True)

    back = frame.to_stage(*frame.to_canvas(here))

    assert back.y == pytest.approx(here.y, abs=1e-6)
    assert back.z == pytest.approx(here.z, abs=1e-6)


def test_a_click_beside_the_stage_stays_at_its_height(widget):
    here = widget.microscope.stage.position.get_value()
    frame = widget._frame(fresh=True)
    cx, cy = frame.to_canvas(here)
    near = deepcopy(here)
    near.x += 100e-6
    nx, ny = frame.to_canvas(near)

    target = widget._stage_position_at(nx + (nx - cx), cy)

    assert target is not None, widget.toasts
    assert abs(target.z - here.z) < module.MAX_CLICK_DZ
    assert abs(target.y - here.y) < 1e-3


def test_a_target_far_off_in_height_is_refused(widget):
    far = deepcopy(widget.microscope.stage.position.get_value())
    far.z -= 21e-3

    assert not widget._within_click_height(far)
    assert widget.toasts and "Refused" in widget.toasts[-1]


# A METEOR's FM entry sets y as well as x (odemis's CALIB dx, dy), and its grids sit
# millimetres from y = 0. With the canvas anchored on the FM's origin -- the travel,
# not a stage position -- every double-click came back about 1.9 mm off in z and was
# refused, and the y it resolved to was most of a millimetre off.
METEOR_OFFSET = (48.7852e-3, -0.087e-3)
SAMPLE_Y = -2.7336e-3


def _meteor_like(microscope):
    """The FM entry and travel calibration of a METEOR on a Hydra: x and y set."""
    from fibsem.structures.system import DeviceCalibration

    fm = microscope.system.stage.devices["FM"]
    fm.offset.x, fm.offset.y = METEOR_OFFSET
    fm.range = FibsemStagePosition(x=10.0e-3, y=30.0e-3)
    microscope.system.stage.device_calibration = DeviceCalibration(
        fibsem=FibsemStagePosition(x=2.3725e-3, y=-2.73358e-3),
        fm=FibsemStagePosition(x=51.16117e-3, y=-2.83475e-3),
    )
    fib = microscope.stage_movement.orientation("FIB")
    microscope.stage.move_absolute(
        FibsemStagePosition(x=2.3725e-3, y=SAMPLE_Y, z=SAMPLE_Z, r=fib.r, t=fib.t)
    )
    return microscope


@pytest.fixture
def meteor_widget(qapp, monkeypatch):
    microscope, _ = utils.setup_session(
        config_path=os.path.join(cfg.SHIPPED_CONFIG_PATH, "sim-iflm-configuration.yaml")
    )
    _meteor_like(microscope)
    microscope.stage_movement.move_to_device("FM")

    toasts = []
    monkeypatch.setattr(
        module.notification_service,
        "show_toast",
        lambda message, *a, **k: toasts.append(message),
    )
    built = module.FMOverviewWidget(OverviewSession(microscope, FLUORESCENCE))
    built.toasts = toasts
    yield built
    built.close()


def _centre_click(widget):
    here = widget.microscope.stage.position.get_value()
    frame = widget._frame(fresh=True)
    return here, widget._stage_position_at(*frame.to_canvas(here))


def test_a_click_on_the_stage_lands_on_the_stage_with_a_y_offset(meteor_widget):
    here, target = _centre_click(meteor_widget)

    assert target is not None, meteor_widget.toasts
    assert target.x == pytest.approx(here.x, abs=1e-6)
    assert target.y == pytest.approx(here.y, abs=1e-6)
    assert target.z == pytest.approx(here.z, abs=1e-6)


def test_the_anchor_is_the_sample_not_the_travel(meteor_widget):
    here = meteor_widget.microscope.stage.position.get_value()
    meteor_widget._frame()

    assert meteor_widget.origin.y == pytest.approx(here.y, abs=1e-9)
    assert meteor_widget.origin.y != pytest.approx(METEOR_OFFSET[1], abs=1e-4)


def test_a_click_beside_the_stage_stays_near_its_height_with_a_y_offset(
    meteor_widget,
):
    here = meteor_widget.microscope.stage.position.get_value()
    frame = meteor_widget._frame(fresh=True)
    cx, cy = frame.to_canvas(here)

    target = meteor_widget._stage_position_at(cx, cy - 200)

    assert target is not None, meteor_widget.toasts
    assert abs(target.z - here.z) < module.MAX_CLICK_DZ / 2


def test_an_image_fixes_the_anchor_at_the_sample_with_a_y_offset(meteor_widget):
    from fibsem.fm.structures import ChannelSettings

    microscope = meteor_widget.microscope
    image = microscope.fm.acquire_image(ChannelSettings(name="Channel-01"))
    image.metadata.stage_position = microscope.stage.position.get_value()
    meteor_widget.set_image(image)

    here, target = _centre_click(meteor_widget)

    assert meteor_widget.origin.y == pytest.approx(here.y, abs=1e-9)
    assert target is not None, meteor_widget.toasts
    assert target.z == pytest.approx(here.z, abs=1e-6)


def test_before_the_move_the_anchor_is_where_the_sample_will_be(qapp):
    microscope, _ = utils.setup_session(
        config_path=os.path.join(cfg.SHIPPED_CONFIG_PATH, "sim-iflm-configuration.yaml")
    )
    _meteor_like(microscope)
    expected = microscope.stage_movement.target_position(
        microscope.stage.position.get_value(), target_device="FM"
    )
    widget = module.FMOverviewWidget(OverviewSession(microscope, FLUORESCENCE))
    try:
        widget._frame()
        assert widget.origin.x == pytest.approx(expected.x, abs=1e-9)
        assert widget.origin.y == pytest.approx(expected.y, abs=1e-9)
    finally:
        widget.close()


def test_a_dragged_grid_centres_at_the_stage_height(meteor_widget):
    here = meteor_widget.microscope.stage.position.get_value()
    frame = meteor_widget._frame(fresh=True)
    cx, cy = frame.to_canvas(here)

    meteor_widget._on_grid_move(cx, cy - 200)

    target = meteor_widget._target
    assert target is not None, meteor_widget.toasts
    assert abs(target.z - here.z) < module.MAX_CLICK_DZ / 2


def test_a_dragged_grid_far_off_in_height_is_refused(meteor_widget, monkeypatch):
    far = deepcopy(meteor_widget.microscope.stage.position.get_value())
    far.z -= 21e-3
    frame = meteor_widget._frame(fresh=True)
    monkeypatch.setattr(frame, "to_stage", lambda x, y: far)
    monkeypatch.setattr(meteor_widget, "_frame", lambda *a, **k: frame)

    meteor_widget._on_grid_move(0.0, 0.0)

    assert meteor_widget._target is None
    assert meteor_widget.toasts and "Refused" in meteor_widget.toasts[-1]
