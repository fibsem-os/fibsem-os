"""The workflow panel's lists share one header, one row size and one type scale
(`list_chrome`), so they read as one widget rather than three.

They had a header each: a bold "Select All" over "Status" on the lamellae, a
larger "Select All" with a + on the tasks. Rows were 34 and 40 px, names 11 and
15 px, and a long task name was cut mid-word at the panel's width.
"""

import os
from datetime import datetime, timedelta, timezone

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("qtpy.QtWidgets")

from fibsem.applications.autolamella.structures import (  # noqa: E402
    Lamella,
)
from fibsem.applications.autolamella.ui.common.lamella_display import (
    completed_text,  # noqa: E402
)
from fibsem.applications.autolamella.ui.lamella.rows import (
    LamellaListWidget,  # noqa: E402
)
from fibsem.ui.widgets import lists as list_chrome  # noqa: E402  # noqa: E402
from fibsem.ui.widgets.workflow.task_list import (
    WorkflowTaskList,  # noqa: E402
)
from fibsem.workflows.status import TaskState  # noqa: E402
from fibsem.workflows.task_config import TaskPlan
from tests.fixtures.connecting import connect_and_wait  # noqa: E402
from tests.protocols import planned, task_protocol


@pytest.fixture
def lists(qapp, tmp_path):
    lamellae = LamellaListWidget()
    for n, name in enumerate(["01-tough-goose", "02-pro-moose"], start=1):
        lamellae.add_lamella(
            Lamella(petname=name, path=str(tmp_path / name), number=n), checked=True
        )
    protocol = task_protocol(
        *(
            planned(name=name, requires=requires)
            for name, requires in [
                ("Setup Lamella Position", []),
                ("Acquire Fluorescence Image", []),
                ("Rough Milling", ["Mill Fiducial"]),
            ]
        )
    )
    tasks = WorkflowTaskList()
    tasks.set_protocol(protocol)
    for task in protocol.workflow_config.tasks:
        tasks.add_task(task)
    yield lamellae, tasks
    lamellae.deleteLater()
    tasks.deleteLater()


def test_both_lists_have_the_shared_header(lists):
    lamellae, tasks = lists
    for widget, title, count in ((lamellae, "Lamella", "2"), (tasks, "Tasks", "3")):
        assert isinstance(widget._header, list_chrome.ListHeader)
        assert widget._header.title_label.text() == title
        assert widget._header.count_label.text() == count


def test_both_lists_have_the_same_rows(lists):
    lamellae, tasks = lists
    for widget in lists:
        item = widget._list.item(0)
        assert item.sizeHint().height() == list_chrome.ROW_HEIGHT
    name_px = f"font-size: {list_chrome.NAME_PX}px"
    assert name_px in lamellae._row(0).name_label.styleSheet()
    assert name_px in tasks._row(0).name_label.styleSheet()


def test_a_task_without_a_dependency_gives_its_name_the_room(lists):
    _, tasks = lists
    no_dependency, with_dependency = tasks._row(1), tasks._row(2)
    assert no_dependency.requires_label.isHidden()
    assert not with_dependency.requires_label.isHidden()
    assert with_dependency.requires_label.text() == "after Mill Fiducial"


def test_the_count_follows_the_list(lists):
    lamellae, tasks = lists
    tasks.clear()
    assert tasks._header.count_label.text() == ""
    lamellae.clear()
    assert lamellae._header.count_label.text() == ""


def test_the_chip_is_the_tinted_one(lists):
    _, tasks = lists
    chip = tasks._row(0).btn_attention
    assert chip.height() == list_chrome.CHIP_HEIGHT
    assert "border: none" in chip.styleSheet() and "rgba(" in chip.styleSheet()


# --- the panel: settings behind ⚙, no footer (the status line says it) -------------


@pytest.fixture
def panel(qapp):
    from fibsem.applications.autolamella.ui.workflow.lamella_run import (
        LamellaWorkflowWidget,
    )

    panel = LamellaWorkflowWidget()
    yield panel
    panel._settings_popup.hide()
    panel.deleteLater()


def test_the_workflow_settings_are_behind_the_gear(panel):
    """Name, description and Turn beams off were a quarter of the panel on every
    view; they open from the ⚙ on the task list's header."""
    assert panel.info.window() is panel._settings_popup, "not in the panel's layout"
    panel.show()
    panel.btn_settings.click()
    assert panel._settings_popup.isVisible()
    assert panel.info.name_edit.isVisible()


def test_the_gear_says_when_something_in_it_is_set(panel):
    from fibsem.workflows.task_config import WorkflowOptions

    assert panel.btn_settings.toolTip() == "Workflow settings"
    panel.set_options(WorkflowOptions(turn_beams_off=True))
    assert panel.btn_settings.toolTip() == "Workflow settings (some set)"


def test_the_hints_are_the_question_marks_tooltip(panel):
    from qtpy.QtWidgets import QLabel

    from fibsem.applications.autolamella.ui.workflow.lamella_run import TASK_LIST_HINTS

    assert panel.btn_help.toolTip() == TASK_LIST_HINTS
    texts = [label.text() for label in panel.findChildren(QLabel)]
    assert not any("Drag to reorder" in t for t in texts), "no footer line"
    assert not any("to run the workflow" in t for t in texts)


def test_the_status_line_says_what_the_selection_allows(no_quit, qapp, tmp_path):
    """The footer's "Select a lamella and a task to run the workflow" is the status
    line's last instruction now, and it follows the ticks."""
    from fibsem.applications.autolamella.structures import (
        AutoLamellaTaskProtocol,
        Experiment,
    )
    from fibsem.applications.autolamella.ui import window as module

    window = module.AutoLamellaWindow()
    ui = window
    connect_and_wait(ui.system_widget)
    experiment = Experiment(path=str(tmp_path), name="panel")
    experiment.positions.append(
        Lamella(petname="01-test", path=str(tmp_path / "01-test"), number=1)
    )
    ui.experiment = experiment
    experiment.task_protocol = AutoLamellaTaskProtocol()
    window._update_instructions()
    workflow = window.workflow_tab.lamella_workflow_widget
    workflow.add_lamella(experiment.positions[0], checked=False)
    workflow.add_task(TaskPlan(name="Polishing"), checked=True)
    window.workflow_tab.selection_changed()
    assert window.status_bar.text == "Select a lamella to run the workflow."
    workflow.lamella_list.set_all_selected(True)
    window.workflow_tab.selection_changed()
    assert window.status_bar.text == "Ready to run: 1 lamella, 1 task."
    ui.microscope.disconnect()
    window.close()
    window.deleteLater()
    qapp.processEvents()


def test_the_status_says_when_after_a_dot():
    """The last task and its time as the preflight and timeline say a time:
    "1:44PM", not "(01:44PM)", in the viewer's zone, with the day when not today."""

    def at_1344(days_ago):
        # from the local clock, so a daylight-saving change between then and
        # now does not move the hour
        day = datetime.now() - timedelta(days=days_ago)
        return day.replace(hour=13, minute=44, second=0, microsecond=0).astimezone()

    task = TaskState(name="Rough Milling", end_timestamp=at_1344(0))
    assert completed_text(task) == "Rough Milling \u00b7 1:44PM"
    task.end_timestamp = at_1344(0).astimezone(timezone.utc)  # recorded elsewhere
    assert completed_text(task) == "Rough Milling \u00b7 1:44PM"
    task.end_timestamp = at_1344(1)
    assert completed_text(task) == "Rough Milling \u00b7 Yesterday, 1:44PM"
    task.end_timestamp = earlier = at_1344(30)
    assert completed_text(task) == (
        f"Rough Milling \u00b7 {earlier:%b} {earlier.day}, 1:44PM"
    )
    assert completed_text(TaskState(name="Polishing")) == "Polishing"


def test_a_lamella_that_finished_its_workflow_reads_done(tmp_path):
    """Done once every required task completed, with the last one's time; not
    while one is missing or failed, and never for a lamella judged failed."""
    from fibsem.applications.autolamella.ui.common.lamella_display import status_look
    from fibsem.workflows.quality import Verdict
    from fibsem.workflows.status import TaskStatus

    lamella = Lamella(petname="01-done", path=str(tmp_path / "01-done"), number=1)
    at = datetime.now().replace(hour=13, minute=44, second=0, microsecond=0)
    workflow = ["Setup", "Rough Milling"]

    def run(name, status):
        lamella.task_history.append(
            TaskState(name=name, status=status, end_timestamp=at.astimezone())
        )

    run("Setup", TaskStatus.Completed)
    assert status_look(lamella, workflow)[0] == "Setup · 1:44PM"
    run("Rough Milling", TaskStatus.Failed)
    assert status_look(lamella, workflow)[0] == "Setup · 1:44PM"
    run("Rough Milling", TaskStatus.Completed)
    text, style = status_look(lamella, workflow)
    assert text == "✓ Done · 1:44PM"
    assert "color" in style
    assert status_look(lamella)[0] == "Rough Milling · 1:44PM"  # no workflow
    lamella.defect.verdict = Verdict.FAILED
    assert status_look(lamella, workflow)[0] == "Rough Milling · 1:44PM"


def test_the_list_passes_the_workflow_to_its_rows(tmp_path):
    from fibsem.workflows.status import TaskStatus

    widget = LamellaListWidget()
    lamella = Lamella(petname="01-row", path=str(tmp_path / "01-row"), number=1)
    lamella.task_history.append(TaskState(name="Setup", status=TaskStatus.Completed))
    widget.set_workflow(["Setup"])
    widget.set_lamellae([lamella])
    assert widget._row(0).status_label.text().startswith("✓ Done")
    widget.set_workflow(["Setup", "Polishing"])
    assert widget._row(0).status_label.text() == "Setup"
    widget.deleteLater()
