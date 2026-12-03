"""The Lamella tab's milling context: the setup and spot burn tasks show the
lamella's milling behind them, a click on a pattern selects its stage
(another task's shows that task), and the Milling Stages reset button puts the shown task's
patterns back on the point of interest."""

from __future__ import annotations

import copy
import os
import sys
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from psygnal.containers import EventedDict

pytest.importorskip("qtpy.QtWidgets")

from qtpy.QtWidgets import QApplication

from fibsem import utils
from fibsem.applications.autolamella import config as cfg
from fibsem.applications.autolamella.structures import (
    AutoLamellaTaskProtocol,
    Experiment,
)
from fibsem.applications.autolamella.ui.protocol.lamella_editor import (
    AutoLamellaProtocolEditorWidget,
)
from fibsem.applications.autolamella.workflows.tasks.tasks import (
    MillPolishingTaskConfig,
    MillRoughTaskConfig,
    SelectMillingPositionTaskConfig,
    SpotBurnFiducialTaskConfig,
)
from fibsem.milling.patterning.utils import stage_at
from fibsem.structures.image import FibsemImage
from fibsem.structures.settings import BeamType, MicroscopeState, Point
from tests.fixtures.app_session import app_session

_app = QApplication.instance() or QApplication(sys.argv)

_HFW = 150e-6
_RESOLUTION = (1536, 1024)
ROUGH = "Rough Milling"
SPOT_BURN = "Spot Burn"


def _editor():
    microscope, _ = utils.setup_session(manufacturer="Demo")
    protocol = AutoLamellaTaskProtocol.load(cfg.TASK_PROTOCOL_PATH)
    exp = Experiment(path=tempfile.mkdtemp(), name="related")
    exp.task_protocol = protocol
    task_config = EventedDict(copy.deepcopy(dict(protocol.task_config)))
    task_config[SPOT_BURN] = SpotBurnFiducialTaskConfig()
    exp.add_new_lamella(MicroscopeState(), task_config)
    editor = AutoLamellaProtocolEditorWidget(session=app_session(microscope, exp))
    editor.select_lamella(exp.positions[0].name)
    editor.image = FibsemImage.generate_blank_image(resolution=_RESOLUTION, hfw=_HFW)
    editor.view_controller.set_image(BeamType.ION, editor.image)
    return editor, exp.positions[0]


def _show(editor, task_name: str) -> None:
    tasks = editor.listWidget_selected_task
    for i in range(tasks._list.count()):
        if tasks._list.item(i).text() == task_name:
            tasks._list.setCurrentRow(i)
            break
    editor._on_selected_task_changed()
    _app.processEvents()


def _milling_overlay(editor):
    canvas = editor.view_controller.get_canvas(BeamType.ION)
    return editor.view_controller._states[canvas].overlays.get("milling")


def test_spot_burn_is_related_to_the_lamella_milling():
    related = SpotBurnFiducialTaskConfig.related_tasks
    assert MillRoughTaskConfig in related and MillPolishingTaskConfig in related


def test_the_spot_burn_task_shows_the_lamella_milling_behind_it():
    editor, lamella = _editor()
    _show(editor, SPOT_BURN)
    if editor.listWidget_selected_task.selected_task != SPOT_BURN:
        pytest.skip("the task list does not list the spot burn task here")

    spec = _milling_overlay(editor)
    assert spec is not None, "no milling drawn for the spot burn task"
    assert list(spec.stages) == []
    assert spec.draggable is False
    expected = lamella.related_milling_stages(SPOT_BURN)
    assert expected and list(spec.background_stages) == expected


def test_the_setup_task_shows_the_lamella_milling_behind_it():
    editor, lamella = _editor()
    setup = next(
        name
        for name, config in lamella.task_config.items()
        if isinstance(config, SelectMillingPositionTaskConfig)
    )
    _show(editor, setup)

    spec = _milling_overlay(editor)
    assert spec is not None, "no milling drawn for the setup task"
    assert list(spec.stages) == []
    assert spec.draggable is False
    expected = lamella.related_milling_stages(setup)
    assert expected and list(spec.background_stages) == expected


def test_related_milling_hidden_leaves_the_spot_burn_task_without_milling():
    editor, _ = _editor()
    editor.show_related_milling_tasks = False
    _show(editor, SPOT_BURN)
    if editor.listWidget_selected_task.selected_task != SPOT_BURN:
        pytest.skip("the task list does not list the spot burn task here")
    assert _milling_overlay(editor) is None


def test_reset_patterns_to_point_of_interest_puts_every_pattern_on_it():
    editor, lamella = _editor()
    _show(editor, ROUGH)
    if editor.task_editor.task_name != ROUGH:
        pytest.skip("the task list does not list rough milling here")
    milling = editor.task_editor.milling
    stages = milling.config_widget.milling_stages_widget.get_enabled_stages()
    assert len(stages) > 1
    stages[1].pattern.point = Point(2e-6, -1e-6)

    lamella.poi = Point(10e-6, 5e-6)
    button = milling.config_widget.btn_reset_to_poi
    assert not button.isHidden()
    button.click()

    stages = milling.config_widget.milling_stages_widget.get_enabled_stages()
    for stage in stages:
        assert (stage.pattern.point.x, stage.pattern.point.y) == pytest.approx(
            (10e-6, 5e-6)
        )

    assert milling.undo_pattern_change()  # one undo step
    stages = milling.config_widget.milling_stages_widget.get_enabled_stages()
    assert (stages[1].pattern.point.x, stages[1].pattern.point.y) == pytest.approx(
        (2e-6, -1e-6)
    )


def test_the_selected_stage_is_marked_on_the_canvas():
    editor, _ = _editor()
    _show(editor, ROUGH)
    if editor.task_editor.task_name != ROUGH:
        pytest.skip("the task list does not list rough milling here")
    stages_widget = editor.task_editor.milling.config_widget.milling_stages_widget
    stages = stages_widget.get_enabled_stages()
    assert len(stages) > 1
    stages_widget._list.select_stage(stages[1])
    _app.processEvents()
    assert _milling_overlay(editor).selected_index == 1


def test_clicking_a_background_pattern_shows_its_task_and_stage():
    editor, lamella = _editor()
    _show(editor, SPOT_BURN)
    if editor.listWidget_selected_task.selected_task != SPOT_BURN:
        pytest.skip("the task list does not list the spot burn task here")
    background = lamella.related_milling_stages(SPOT_BURN)
    shape = background[-1].define_patterns()[0]  # a point on a shape, not a gap
    point = Point(shape.centre_x, shape.centre_y)
    clicked = background[stage_at(background, point.x, point.y)]
    owner = next(
        name
        for name, config in lamella.task_config.items()
        for milling in (config.milling or {}).values()
        if any(s is clicked for s in milling.enabled_stages)
    )

    canvas = editor.view_controller.get_canvas(BeamType.ION)
    overlay = editor.view_controller._overlay_objs[canvas]["milling"]
    assert overlay.press(point.x, point.y)
    _app.processEvents()

    assert editor.listWidget_selected_task.selected_task == owner
    selected = editor.task_editor.milling.config_widget.milling_stages_widget
    assert selected._list._selected_stage.name == clicked.name


def test_dragging_the_point_of_interest_moves_it():
    editor, lamella = _editor()
    _show(editor, ROUGH)
    canvas = editor.view_controller.get_canvas(BeamType.ION)
    poi = editor.view_controller._overlay_objs[canvas]["poi"]
    assert not poi._modal  # draggable while no other overlay owns the canvas
    width, height = _RESOLUTION
    pixel = _HFW / width
    target = (width / 2 + 20, height / 2 - 10)  # 20 px right, 10 px up
    editor.view_controller.overlay_edited.emit(BeamType.ION, "poi", [target])
    _app.processEvents()
    assert (lamella.poi.x, lamella.poi.y) == pytest.approx(
        (20 * pixel, 10 * pixel), abs=pixel
    )


def test_the_patterns_follow_the_point_of_interest_while_it_is_dragged():
    editor, lamella = _editor()
    _show(editor, ROUGH)
    canvas = editor.view_controller.get_canvas(BeamType.ION)
    poi = editor.view_controller._overlay_objs[canvas]["poi"]
    width, height = _RESOLUTION
    pixel = _HFW / width
    target = Point(20 * pixel, 10 * pixel)  # 20 px right, 10 px up
    shown = lamella.task_config[ROUGH].milling
    before = [copy.deepcopy(s.pattern.point) for m in shown.values() for s in m.stages]
    poi.point_dragging.emit(0, width / 2 + 20, height / 2 - 10)  # a step, no drop
    _app.processEvents()

    spec = _milling_overlay(editor)
    first = spec.stages[0].pattern.point
    assert (first.x, first.y) == pytest.approx((target.x, target.y), abs=pixel)
    moved = dict((id(p), to) for p, to in lamella.poi_sync_plan(target)[1])
    background = lamella.related_milling_stages(ROUGH)
    assert len(spec.background_stages) == len(background)
    for drawn, own in zip(spec.background_stages, background):
        to = moved.get(id(own.pattern), own.pattern.point)
        assert (drawn.pattern.point.x, drawn.pattern.point.y) == pytest.approx(
            (to.x, to.y), abs=pixel
        )
    after = [s.pattern.point for m in shown.values() for s in m.stages]
    assert after == before  # nothing changes before the drop
    assert (lamella.poi.x, lamella.poi.y) == (0, 0)

    editor.view_controller.overlay_edited.emit(
        BeamType.ION, "poi", [(width / 2 + 20, height / 2 - 10)]
    )
    _app.processEvents()
    assert editor.task_editor.milling._poi_preview is None
    assert (lamella.poi.x, lamella.poi.y) == pytest.approx(
        (target.x, target.y), abs=pixel
    )


def _legend_rows(editor):
    canvas = editor.view_controller.get_canvas(BeamType.ION)
    objs = editor.view_controller._overlay_objs[canvas]
    legend = objs["milling"]._legend
    assert objs["poi"]._legend is None  # no box of its own
    return [t.get_text() for t in legend.get_texts()] if legend else []


def test_the_point_of_interest_is_a_row_of_the_milling_legend():
    editor, lamella = _editor()
    _show(editor, ROUGH)
    stages = [
        s.name
        for m in lamella.task_config[ROUGH].milling.values()
        for s in m.enabled_stages
    ]
    assert _legend_rows(editor) == ["Point of Interest", *stages]


def test_the_spot_burns_are_a_row_of_the_milling_legend():
    editor, _ = _editor()
    _show(editor, SPOT_BURN)
    if editor.listWidget_selected_task.selected_task != SPOT_BURN:
        pytest.skip("the task list does not list the spot burn task here")
    spots = editor.spot_burn_coordinates_widget
    spots.set_active(True)  # as when shown
    spots._coordinates = [Point(0.4, 0.4), Point(0.6, 0.4)]
    spots._sync_overlay()
    _app.processEvents()
    assert _legend_rows(editor) == ["Point of Interest", "Spot Burn"]
