"""Select Position, supervised, asks everything it needs on the Microscope tab.

The tilt to the milling angle (Tilt or Skip) and the move to the milling
position (Continue) are ``state`` questions on the prompt bar. The point of
interest is the marker on the FIB view and the alignment area the rectangle
on it, each with Continue. Every answer is a decision on the record, the task
carries on, and nothing waits on it once it ends.
"""

import os

from tests.fixtures.main_window import close_window

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import threading
import time

import pytest

pytest.importorskip("qtpy.QtWidgets")

from psygnal.containers import EventedDict
from qtpy.QtCore import QCoreApplication, QEvent

from fibsem.acting import ActorKind
from fibsem.applications.autolamella.structures import (
    Experiment,
)
from fibsem.applications.autolamella.workflows.tasks.manager import TaskManager
from fibsem.applications.autolamella.workflows.tasks.rough import MillRoughTaskConfig
from fibsem.applications.autolamella.workflows.tasks.select_position import (
    SelectMillingPositionTask,
    SelectMillingPositionTaskConfig,
)
from fibsem.structures.attention import Attention
from fibsem.structures.settings import BeamType, FibsemRectangle, FibsemStagePosition
from fibsem.ui.run.proposals import MILLING_PREVIEW
from fibsem.ui.widgets.canvas.overlays.poi_marker import poi_pixel
from fibsem.workflows.proposals import (
    ALIGNMENT_AREA,
    POINT_OF_INTEREST,
    SITE_PLACEMENT,
    STATE,
    DecisionOutcome,
)
from fibsem.workflows.status import HoldKind, TaskStatus
from tests.fixtures.connecting import connect_and_wait
from tests.protocols import planned, task_protocol

SETUP = "Setup Lamella Position"
ROUGH = "Rough Milling"
MILLING_ANGLE = 15.0


@pytest.fixture
def window(qapp, tmp_path):
    from fibsem.applications.autolamella.ui import window as module

    win = module.AutoLamellaWindow()
    connect_and_wait(win.system_widget)
    ui = win
    experiment = Experiment(path=tmp_path, name="setup-exp")
    os.makedirs(experiment.path, exist_ok=True)
    experiment.task_protocol = task_protocol(
        planned(name=SETUP, required=True, attention=Attention.supervised),
        planned(name=ROUGH, required=True, requires=[SETUP]),
    )
    experiment.add_new_lamella(
        ui.microscope.get_state(),
        EventedDict(
            {
                SETUP: SelectMillingPositionTaskConfig(
                    task_name=SETUP,
                    milling_angle=MILLING_ANGLE,
                    auto_milling_alignment=False,
                    use_autofocus=False,
                    select_poi=True,
                ),
                ROUGH: MillRoughTaskConfig(task_name=ROUGH),
            }
        ),
    )
    lamella = experiment.positions[0]
    lamella.path.mkdir(parents=True, exist_ok=True)
    lamella.milling_pose = ui.microscope.get_state()
    ui.experiment = experiment
    win._on_experiment_update()
    win.tab_widget.setCurrentIndex(0)
    win._started = []

    yield win
    for manager, thread in win._started:
        manager.stop()
        _pump(qapp, lambda: not thread.is_alive())
    ui.session.disconnect()
    close_window(win)
    win.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    qapp.processEvents()


def _pump(qapp, predicate, timeout_s=30.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        qapp.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def _start(window):
    """The real task, its real run, on a worker thread."""
    ui = window
    experiment = ui.experiment
    manager = TaskManager(
        microscope=ui.microscope,
        experiment=experiment,
        responder=ui.ui_responder,
        deciders=ui.session.deciders,
    )
    # The window hears it as it hears a run the runner starts.
    ui.session.runner.relay(manager)
    lamella = experiment.positions[0]
    task = SelectMillingPositionTask(
        microscope=ui.microscope,
        config=lamella.task_config[SETUP],
        lamella=lamella,
        task_manager=manager,
    )
    seen = {}

    def _target():
        try:
            task.run()
        except Exception as exc:  # noqa: BLE001 - run re-raises for the manager
            seen["error"] = exc

    thread = threading.Thread(target=_target, daemon=True)
    thread.start()
    window._started.append((manager, thread))
    return task, thread, seen


def _drag(qapp, canvas, start, end) -> None:
    """A left-button drag on *canvas* from *start* to *end*, in image pixels."""
    from matplotlib.backend_bases import MouseEvent

    ax = canvas.figure.axes[0]
    for kind, at in (
        ("button_press_event", start),
        ("motion_notify_event", end),
        ("button_release_event", end),
    ):
        x, y = ax.transData.transform(at)
        MouseEvent(kind, canvas.figure.canvas, x, y, button=1)._process()
    _pump(qapp, lambda: False, timeout_s=0.3)


def _prompt_says(ui, words: str) -> bool:
    # Text and enabled state, not isVisible(): the window is never shown
    # offscreen, so nothing in it is "visible".
    return (
        words in ui.panel.prompt_bar.message.text()
        and not ui.panel.prompt_bar.message.isHidden()
        and ui.panel.prompt_bar.yes.isEnabled()
    )


def _drag_both(qapp, ui, controller, col, row) -> None:
    """Both are dragged with the mouse: the area onto the point, then the
    point out from under it; the rough milling follows the point."""
    canvas = controller.get_canvas(BeamType.ION)
    _pump(qapp, lambda: False, timeout_s=0.5)  # the overlays are drawn and armed
    area = ui.panel.image_widget.get_alignment_area()
    content = canvas._content_rect()
    centre = (
        (area.left + area.width / 2) * content.width,
        (area.top + area.height / 2) * content.height,
    )
    _drag(qapp, canvas, centre, (col, row))
    covering = ui.panel.image_widget.get_alignment_area()
    assert covering != area, "the area moved"
    _drag(qapp, canvas, (col, row), (col + 40, row))
    assert controller.overlay_points(BeamType.ION, "poi")[0] == pytest.approx(
        (col + 40, row), abs=1
    ), "the point under the area is dragged, not the area"
    assert ui.panel.image_widget.get_alignment_area() == covering
    # read in pixels of the frame the view draws, wherever the drag left it
    shown = controller.image(BeamType.ION)
    assert poi_pixel(shown, ui.proposals.poi_marker.read()) == pytest.approx(
        (col + 40, row), abs=1
    )
    # The rough milling is drawn beside them, and moved with the point.
    preview = controller._states[canvas].overlays.get(MILLING_PREVIEW)
    assert preview is not None and preview.stages, "the milling is drawn"
    assert not preview.draggable, "a guide, not an editor"
    point = ui.proposals.poi_marker.read()
    assert preview.stages[0].pattern.point.x == pytest.approx(point.x)
    assert preview.stages[0].pattern.point.y == pytest.approx(point.y)


def test_the_tilt_and_the_position_are_confirmed_on_the_prompt_bar(window, qapp):
    ui = window
    lamella = ui.experiment.positions[0]
    microscope = ui.microscope
    assert microscope.stage_movement.current_milling_angle() == pytest.approx(38.0)
    task, thread, seen = _start(window)

    # 1. the tilt
    assert _pump(qapp, lambda: _prompt_says(ui, "Tilt to the milling angle")), (
        ui.panel.prompt_bar.message.text(),
        ui.run_relay.hold,
        seen,
    )
    assert (ui.panel.prompt_bar.yes.text(), ui.panel.prompt_bar.no.text()) == (
        "Tilt",
        "Skip",
    )
    assert ui.panel.prompt_bar.no.isEnabled(), "Skip is how not to tilt"
    assert ui.run_relay.hold is not None and ui.run_relay.hold.kind is HoldKind.proposal
    tilt = lamella.proposal(SETUP, STATE)
    assert tilt is not None and tilt.pending and tilt.asking
    assert microscope.stage_movement.current_milling_angle() == pytest.approx(38.0), (
        "not tilted until confirmed"
    )

    ui.panel.prompt_bar.yes.click()

    # 2. the position, on the image taken at the milling angle
    assert _pump(qapp, lambda: _prompt_says(ui, "Double click the image")), (
        ui.panel.prompt_bar.message.text(),
        seen,
    )
    assert microscope.stage_movement.current_milling_angle() == pytest.approx(
        MILLING_ANGLE
    )
    assert tilt.current.outcome is DecisionOutcome.Confirmed
    assert tilt.current.actor.kind is ActorKind.operator and tilt.current.via == (
        "workflow"
    )
    position = lamella.proposal(SETUP, STATE)
    assert position is not tilt and position.asking
    assert position.provenance["reference_image"].endswith("_post_tilt_ib.tif")
    assert (
        ui.panel.prompt_bar.yes.text() == "Continue"
        and ui.panel.prompt_bar.no.isHidden()
    )

    ui.panel.prompt_bar.yes.click()

    # 3. the point of interest and the alignment area together: the marker
    # and the rectangle on the FIB view at once, one Continue
    assert _pump(qapp, lambda: _prompt_says(ui, "point of interest and the")), (
        ui.panel.prompt_bar.message.text(),
        seen,
    )
    pose = position.current.values["stage_position"]
    assert isinstance(pose, FibsemStagePosition), "filled in by the task"
    placement = lamella.proposal(SETUP, SITE_PLACEMENT)
    assert placement.asking and ui.run_relay.hold.kind is HoldKind.proposal
    assert placement.provenance["reference_image"].endswith("_post_tilt_ib.tif")
    assert isinstance(placement.values["alignment_area"], FibsemRectangle)
    controller = window.view_controller
    marker = controller.overlay_points(BeamType.ION, "poi")
    assert marker, "the marker is up"
    assert ui.panel.image_widget.get_alignment_area() is not None, "and the area"
    col, row = marker[0]
    _drag_both(qapp, ui, controller, col, row)

    ui.panel.prompt_bar.yes.click()

    assert _pump(qapp, lambda: not placement.asking), "decided"
    assert placement.current.outcome is DecisionOutcome.Confirmed
    moved = placement.current.values["poi"]
    assert moved.x > 0 and lamella.poi == moved, "the dragged point, written"
    decided_area = placement.current.values["alignment_area"]
    assert isinstance(decided_area, FibsemRectangle)
    # an area the moved point left over the milling is asked once more

    def placements():
        return [p for p in lamella.proposals_from(SETUP) if p.kind == SITE_PLACEMENT]

    _pump(
        qapp,
        lambda: _prompt_says(ui, "lay over the milling") or not thread.is_alive(),
    )
    if placements()[-1].asking:
        ui.panel.prompt_bar.yes.click()
    assert _pump(qapp, lambda: not thread.is_alive()), "the task went on"
    assert "error" not in seen, seen
    assert not controller.overlay_points(BeamType.ION, "poi"), "marker down"
    canvas = controller.get_canvas(BeamType.ION)
    assert MILLING_PREVIEW not in controller._states[canvas].overlays, "and the milling"
    last = [p for p in lamella.proposals_from(SETUP) if p.kind == SITE_PLACEMENT][-1]
    assert lamella.alignment_area == last.current.values["alignment_area"]
    kinds = [p.kind for p in lamella.proposals_from(SETUP)]
    assert kinds[:3] == [STATE, STATE, SITE_PLACEMENT]
    assert POINT_OF_INTEREST not in kinds and ALIGNMENT_AREA not in kinds
    assert lamella.task_state.status is TaskStatus.Completed, "nothing waits"
    assert task.task_manager._defer_reason(lamella, ROUGH) is None


def test_skip_does_not_tilt(window, qapp):
    """Skip rejects the tilt: the task carries on at the angle it is at, and
    asks for the position there."""
    ui = window
    experiment = ui.experiment
    lamella = experiment.positions[0]
    microscope = ui.microscope
    task, thread, seen = _start(window)

    assert _pump(qapp, lambda: _prompt_says(ui, "Tilt to the milling angle")), (
        ui.panel.prompt_bar.message.text(),
        seen,
    )
    tilt = lamella.proposal(SETUP, STATE)
    ui.panel.prompt_bar.no.click()

    assert _pump(qapp, lambda: _prompt_says(ui, "Double click the image")), (
        ui.panel.prompt_bar.message.text(),
        seen,
    )
    assert "error" not in seen, seen
    assert tilt.current.outcome is DecisionOutcome.Rejected
    assert tilt.current.reason == "Skip pressed"
    assert microscope.stage_movement.current_milling_angle() == pytest.approx(38.0), (
        "not tilted"
    )
    position = lamella.proposal(SETUP, STATE)
    assert position is not tilt and position.asking

    task.task_manager.stop()
    assert _pump(qapp, lambda: not thread.is_alive())
    assert isinstance(seen.get("error"), InterruptedError)
