"""The volume window's Protocol tab: the protocol's tasks in run order, with
when each needs a person, Add Task, and Edit Task for what a task requires and
when it may start. Ticked tasks are the ones Run runs. The task clicked shows
its settings beside the list, once a microscope is connected. Volume milling
shows its trench, lanes, start slice and slices in one form, with a preview of
where they mill, and opens the full milling editor from "All milling settings…".

Every edit to the tasks is a ``workflow_edits`` function, the one the App
Server's protocol edits call, saved with the protocol and recorded. A refusal
is said on a toast and the list is drawn again from the protocol. The settings
are the shared task editor's, written as the App Server's config edits are.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional

from qtpy.QtCore import QTimer
from qtpy.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from fibsem.applications.volume.ui.volume_milling import (
    VolumeMillingForm,
    VolumePreview,
    volume_form_fits,
)
from fibsem.structures.attention import Attention
from fibsem.ui import notification_service, stylesheets
from fibsem.ui.edit_recording import PendingEdits
from fibsem.ui.widgets.workflow.add_task_dialog import AddTaskDialog
from fibsem.ui.widgets.workflow.task_config_editor import TaskConfigEditor
from fibsem.ui.widgets.workflow.task_editor_dialog import TaskEditorDialog
from fibsem.ui.widgets.workflow.task_list import WorkflowTaskList
from fibsem.workflows import workflow_edits
from fibsem.workflows.task_config import TaskPlan

if TYPE_CHECKING:
    from fibsem.applications.session import AppSession
    from fibsem.microscope import FibsemMicroscope

__all__ = ["ProtocolTab"]

TASK_LIST_WIDTH = 480
SETTINGS_WIDTH = 400


class ProtocolTab(QWidget):
    def __init__(self, session: "AppSession", parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.session = session
        self.tasks = WorkflowTaskList()
        self.tasks.setFixedWidth(TASK_LIST_WIDTH)
        self._editor = TaskEditorDialog(self)
        # Each settings edit, for the experiment's record.
        self._edits = PendingEdits(
            lambda: self.session.microscope, via="protocol editor", parent=self
        )
        self.task_editor: Optional[TaskConfigEditor] = None
        self.volume_form = VolumeMillingForm()
        self.volume_preview = VolumePreview()
        self.volume_settings_button = QPushButton("Volume milling only")
        self.volume_settings_button.setStyleSheet(
            stylesheets.SECONDARY_BUTTON_STYLESHEET
        )
        # the full editor, for a volume milling task, after "All milling settings…"
        self._all_settings = False

        self._settings = QScrollArea()
        self._settings.setWidgetResizable(True)
        self._settings.setFixedWidth(SETTINGS_WIDTH)
        self._settings.setVisible(False)
        self._layout = QHBoxLayout(self)
        self._layout.addWidget(self.tasks)
        self._layout.addWidget(self._settings)
        self._layout.addWidget(self.volume_preview, 1)
        self._layout.addStretch(1)
        self.volume_preview.setVisible(False)

        self.tasks.add_task_clicked.connect(self._on_add)
        self.tasks.attention_toggled.connect(self._on_attention)
        self.tasks.edit_requested.connect(self._on_edit)
        self.tasks.order_changed.connect(self._on_reorder)
        self.tasks.current_changed.connect(lambda _task: self._on_current_changed())
        self.volume_form.values_changed.connect(self._on_volume_values)
        self.volume_form.all_settings_clicked.connect(
            lambda: self._set_all_settings(True)
        )
        self.volume_settings_button.clicked.connect(
            lambda: self._set_all_settings(False)
        )
        self._editor.editor.apply_clicked.connect(self._on_edited)
        self._editor.remove_requested.connect(self._on_remove)
        self.refresh()

    def set_microscope(self, microscope: Optional["FibsemMicroscope"]) -> None:
        """The settings need the microscope (the milling editor's): built on the
        first, told of a reconnect, dropped when it goes."""
        if microscope is None:
            if self.task_editor is not None:
                self._edits.flush()
                self._layout.removeWidget(self.task_editor.milling)
                self.task_editor.milling.deleteLater()
                # the volume milling widgets outlive the column
                for widget in (self.volume_settings_button, self.volume_form):
                    widget.setParent(self)
                    widget.setVisible(False)
                self._settings.takeWidget().deleteLater()
                self.task_editor = None
            self.volume_form.set_microscope(None)
            self._settings.setVisible(False)
            self.volume_preview.setVisible(False)
            return
        self.volume_form.set_microscope(microscope)
        if self.task_editor is not None:
            self.task_editor.set_microscope(microscope)
            return
        self.task_editor = TaskConfigEditor(
            self.session, microscope, self._edits, "protocol"
        )
        self.task_editor.edited.connect(lambda _name: self._on_edited_settings())
        column = QWidget()
        stack = QVBoxLayout(column)
        stack.setContentsMargins(0, 0, 0, 0)
        stack.addWidget(self.volume_settings_button)
        stack.addWidget(self.task_editor)
        stack.addWidget(self.volume_form)
        stack.addStretch(1)
        self._settings.setWidget(column)
        self._layout.insertWidget(2, self.task_editor.milling, 1)
        self._show_settings()

    def flush_pending_save(self) -> None:
        """Record and write the settings edits still settling."""
        self._edits.flush()

    @property
    def protocol(self):
        experiment = self.session.experiment
        return experiment.task_protocol if experiment is not None else None

    def refresh(self) -> None:
        """Draw the tasks from the protocol, keeping the ticks; every task is
        ticked when there were none."""
        protocol = self.protocol
        self.setEnabled(protocol is not None)
        if protocol is None:
            self.tasks.clear()
            return
        fresh = not self.tasks.get_tasks()
        current = self.tasks.current_task()
        self.tasks.set_protocol(protocol)
        self.tasks.set_config(protocol.workflow_config)
        if fresh:
            self.tasks.set_all_selected(True)
        self.tasks.set_current(current.name if current is not None else None)
        self._show_settings()

    def _show_settings(self) -> None:
        """The current task's settings, or none: a volume milling task's form
        and preview, unless all its settings were asked for."""
        if self.task_editor is None:
            return
        task = self.tasks.current_task() if self.protocol is not None else None
        config = self.task_editor.show_task(task.name if task is not None else None)
        self._settings.setVisible(config is not None)
        fits = volume_form_fits(config)
        form_only = fits and not self._all_settings
        self.task_editor.setVisible(not form_only)
        self.task_editor.milling.setVisible(
            self.task_editor.milling.isVisibleTo(self) and not form_only
        )
        self.volume_form.setVisible(form_only)
        self.volume_preview.setVisible(form_only)
        self.volume_settings_button.setVisible(fits and self._all_settings)
        if form_only:
            self.volume_form.show_config(config)
            self.volume_preview.show_config(config)

    def _on_current_changed(self) -> None:
        self._all_settings = False
        self._show_settings()

    def _set_all_settings(self, all_settings: bool) -> None:
        self._all_settings = all_settings
        self._show_settings()

    def _on_volume_values(self, values: dict) -> None:
        self.task_editor.set_values(values)

    def _on_edited_settings(self) -> None:
        """Draw the preview again from what was written."""
        if self.volume_preview.isVisibleTo(self):
            name = self.task_editor.task_name
            self.volume_preview.show_config(self.protocol.task_config[name])

    def selected_task_names(self) -> List[str]:
        """The ticked tasks, in run order."""
        return [task.name for task in self.tasks.get_selected()]

    def _done(self, result: dict) -> None:
        """Say a refusal, and draw the list from the protocol after the click
        or drop that made the edit has finished."""
        if not result["applied"]:
            notification_service.show_toast(result["error"], "warning")
        QTimer.singleShot(0, self.refresh)

    def _record(self, kind, payload) -> None:
        self.session.record_event(kind, payload)

    def _on_add(self) -> None:
        protocol = self.protocol
        if protocol is None:
            return
        dialog = AddTaskDialog(
            {name: cls.config_cls for name, cls in protocol.task_classes().items()},
            protocol.task_config,
            parent=self,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted or dialog.chosen is None:
            return
        task_type, task_name = dialog.chosen
        self._done(
            workflow_edits.add_task(
                self.session.experiment, task_type, task_name, self._record
            )
        )

    def _on_attention(self, task: TaskPlan) -> None:
        supervised = self.protocol.get_attention(task.name) is Attention.supervised
        self._done(
            workflow_edits.set_supervision(
                self.session.experiment, task.name, not supervised, self._record
            )
        )

    def _on_edit(self, task: TaskPlan) -> None:
        # Only the tasks before it: a task cannot require one that runs later.
        names = [t.name for t in self.tasks.get_tasks()]
        self._editor.open_for(
            task,
            self.protocol.requirements(task.name),
            available_tasks=names[: names.index(task.name)],
        )

    def _on_edited(self, edited: TaskPlan, requires: list) -> None:
        experiment = self.session.experiment
        result = workflow_edits.set_requirements(
            experiment, edited.name, requires, edited.required, self._record
        )
        if result["applied"]:
            result = workflow_edits.set_schedule(
                experiment, edited.name, edited.scheduled_at, self._record
            )
        self._done(result)

    def _on_remove(self, task: TaskPlan) -> None:
        self._done(
            workflow_edits.remove_task(self.session.experiment, task.name, self._record)
        )

    def _on_reorder(self, tasks: List[TaskPlan]) -> None:
        self._done(
            workflow_edits.reorder_tasks(
                self.session.experiment, [t.name for t in tasks], self._record
            )
        )
