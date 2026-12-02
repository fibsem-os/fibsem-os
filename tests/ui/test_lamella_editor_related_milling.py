"""The Lamella tab's milling context: the spot burn task shows the lamella's
milling behind it, and the right-click menu brings the shown task's patterns
back to the point of interest."""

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
    SpotBurnFiducialTaskConfig,
)
from fibsem.structures.image import FibsemImage
from fibsem.structures.settings import BeamType, MicroscopeState, Point
from fibsem.ui.widgets.custom_widgets import ContextMenuConfig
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


def test_related_milling_hidden_leaves_the_spot_burn_task_without_milling():
    editor, _ = _editor()
    editor.show_related_milling_tasks = False
    _show(editor, SPOT_BURN)
    if editor.listWidget_selected_task.selected_task != SPOT_BURN:
        pytest.skip("the task list does not list the spot burn task here")
    assert _milling_overlay(editor) is None


def _menu_actions(editor, point: Point) -> dict:
    config = ContextMenuConfig()
    editor._add_poi_context_menu_action(config, point)
    return {action.label: action.callback for action in config.actions}


def test_move_patterns_to_point_of_interest_keeps_their_offsets():
    editor, lamella = _editor()
    _show(editor, ROUGH)
    if editor.task_editor.task_name != ROUGH:
        pytest.skip("the task list does not list rough milling here")
    milling = editor.task_editor.milling
    stages = milling.config_widget.milling_stages_widget.get_enabled_stages()
    assert len(stages) > 1
    stages[1].pattern.point = Point(2e-6, -1e-6)
    offsets = [s.pattern.point - stages[0].pattern.point for s in stages]
    milling.config_widget.milling_stages_widget._list.select_stage(stages[0])

    lamella.poi = Point(10e-6, 5e-6)
    actions = _menu_actions(editor, Point(0.0, 0.0))
    actions["Move Patterns to Point of Interest"]()

    stages = milling.config_widget.milling_stages_widget.get_enabled_stages()
    assert (stages[0].pattern.point.x, stages[0].pattern.point.y) == pytest.approx(
        (10e-6, 5e-6)
    )
    for stage, offset in zip(stages, offsets):
        moved = stage.pattern.point - stages[0].pattern.point
        assert (moved.x, moved.y) == pytest.approx((offset.x, offset.y))
