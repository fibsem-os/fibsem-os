import dataclasses
import logging
import os
import threading
from typing import TYPE_CHECKING, Any, Callable, List, Optional, Tuple

import numpy as np
from qtpy.QtCore import QEvent, Qt, Signal
from qtpy.QtWidgets import (
    QCheckBox,
    QGridLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from fibsem import conversions
from fibsem.fm.config import record_recent_channels, save_fm_configuration
from fibsem.fm.progress import FluorescenceAcquisitionStatus
from fibsem.fm.structures import (
    AutoFocusSettings,
    ChannelSettings,
    FluorescenceConfiguration,
    FluorescenceImage,
    OverviewParameters,
    ZParameters,
)
from fibsem.microscope import FibsemMicroscope
from fibsem.session_state import session_state_for
from fibsem.structures.settings import FibsemStagePosition, Point
from fibsem.structures.system import DeviceImagingState
from fibsem.ui import notification_service
from fibsem.ui.control import control_of, operator_acts
from fibsem.ui.fm.widgets import (
    CameraWidget,
    ObjectiveControlWidget,
)
from fibsem.ui.fm.widgets.acquisition_settings import FMAcquisitionSettingsWidget
from fibsem.ui.item_selection import ItemSelection
from fibsem.ui.qt.coalesce import Coalescer
from fibsem.ui.qt.main_thread import ensure_main_thread
from fibsem.ui.qt.threading import FunctionWorker
from fibsem.ui.stylesheets import (
    PRIMARY_BUTTON_STYLESHEET,
    SECONDARY_BUTTON_STYLESHEET,
)
from fibsem.ui.widgets.custom_widgets import (
    IconToolButton,
    TitledPanel,
    ValueComboBox,
)
from fibsem.workflows.item import FLUORESCENCE_POSE

if TYPE_CHECKING:
    from fibsem.fm.progress import FluorescenceAcquisitionProgress

logger = logging.getLogger(__name__)


# Live frames are shown at most this many pixels across: a full camera frame costs
# hundreds of milliseconds to draw, a quarter of its pixels a quarter of that.
LIVE_DISPLAY_MAX_PX = 1024


def binned_for_display(
    image: FluorescenceImage, max_px: int = LIVE_DISPLAY_MAX_PX
) -> FluorescenceImage:
    """A single-plane image mean-binned to at most *max_px* across, for drawing only.

    The pixel size grows with the bin, so the scalebar and click-to-move stay right.
    Z-stacks, and anything already small enough, come back as they are.
    """
    data = np.asarray(image.data)
    if data.ndim < 2 or (data.ndim >= 3 and data.shape[-3] != 1):
        return image
    h, w = data.shape[-2:]
    factor = -(-max(h, w) // max_px)  # ceil
    if factor <= 1:
        return image
    h, w = (h // factor) * factor, (w // factor) * factor
    blocks = data[..., :h, :w].reshape(
        *data.shape[:-2], h // factor, factor, w // factor, factor
    )
    if np.issubdtype(data.dtype, np.integer):
        binned = blocks.sum(axis=(-3, -1), dtype=np.int64) // (factor * factor)
    else:
        binned = blocks.mean(axis=(-3, -1))
    md = image.metadata
    metadata = dataclasses.replace(
        md,
        pixel_size_x=md.pixel_size_x * factor,
        pixel_size_y=md.pixel_size_y * factor,
        resolution=(w // factor, h // factor),
    )
    return dataclasses.replace(image, data=binned.astype(data.dtype), metadata=metadata)


class FMControlWidget(QWidget):
    """Widget for Fluorescence Microscope Control"""

    acquisition_finished_signal = Signal()

    def __init__(
        self,
        microscope: FibsemMicroscope,
        viewer=None,  # optional: quad-view hosts run viewer-less
        parent: Optional[QWidget] = None,
        *,
        view_controller: Callable[[], Any] = lambda: None,
        item_selection: Optional[ItemSelection] = None,
        experiment: Callable[[], Any] = lambda: None,
        set_host_enabled: Optional[Callable[[bool], None]] = None,
    ):
        super().__init__(parent)

        self.microscope = microscope
        self._host_view_controller = view_controller
        self._item_selection = item_selection
        self._experiment = experiment
        self._set_host_enabled = set_host_enabled

        self.viewer = viewer
        self._lock = threading.RLock()

        if self.microscope.fm is None:
            raise ValueError(
                "FluorescenceMicroscope (fm) must be initialized in the FibsemMicroscope."
            )
        self.fm = self.microscope.fm

        self.field_of_view = self.fm.camera.field_of_view

        # default settings, on wavelengths this FM has
        self.channel_settings = self.fm.default_channel()

        # Consolidated acquisition threading
        self._acquisition_thread: Optional[FunctionWorker] = None
        self._current_acquisition_type: Optional[str] = None
        # A Stop waiting for the live view's last frame, on a worker
        self._live_stop_worker: Optional[FunctionWorker] = None

        # FM canvas click context (quad-view): retained from the latest image so a
        # double-click can convert pixel -> stage
        self._fm_pixelsize: Optional[float] = None
        self._fm_image_shape: Optional[tuple] = None
        self._fm_canvas = None  # quad-view FM canvas we connect to (for teardown)
        # the FM's imaging state the controls were last set from, to log a change
        self._last_imaging_state: Optional[DeviceImagingState] = None
        self._fm_move_lock = threading.Lock()  # serialize canvas-driven stage moves

        # guards the debounced working-state autosave while applying a config
        self._loading_config = False

        self.initUI()
        self.connect_signals()
        self._update_acquisition_button_states()

    def initUI(self):
        """Initialize the user interface."""
        self.objectiveControlWidget = ObjectiveControlWidget(fm=self.fm, parent=self)
        self.btn_refresh_objective = IconToolButton(
            icon="mdi:refresh", tooltip="Refresh objective position"
        )
        # The focus and limit spin boxes move the objective for this session. This
        # is what makes their values the instrument's calibration: written into the
        # microscope configuration, and read from there at every connect.
        self.btn_save_objective_calibration = IconToolButton(
            icon="mdi:content-save-outline",
            tooltip="Save focus position and insertion limit as this instrument's "
            "calibration, so every session starts from them",
        )
        self.objectivePanel = TitledPanel(
            "Objective Control", content=self.objectiveControlWidget, collapsible=True
        )
        self.objectivePanel.add_header_widget(self.btn_save_objective_calibration)
        self.objectivePanel.add_header_widget(self.btn_refresh_objective)
        self.objectivePanel.expand()  # expand objective control by default

        self.cameraWidget = CameraWidget(fm=self.fm, parent=self)
        self.cameraPanel = TitledPanel(
            "Camera", content=self.cameraWidget, collapsible=True
        )
        self.cameraPanel.collapse()

        self.acquisitionSettingsWidget = FMAcquisitionSettingsWidget(
            fm=self.fm,
            channel_settings=[self.channel_settings],
            z_parameters=ZParameters(),
            z_title="Z-Stack Parameters",
            autofocus_before_z=True,
            parent=self,
        )

        self.pushButton_toggle_acquisition = QPushButton("Start Acquisition", self)
        self.pushButton_acquire_single_image = QPushButton("Acquire Image", self)
        self.pushButton_acquire_zstack = QPushButton("Acquire Z-Stack", self)
        self.pushButton_run_autofocus = QPushButton("Run Auto-Focus", self)
        self.pushButton_cancel_acquisition = QPushButton("Cancel Acquisition", self)

        # Default orientation for fluorescence pose when adding a lamella. This is a
        # *planning* choice -- which pose new lamellas get their fluorescence pose
        # derived into -- and both options are orientations; the device the pose is
        # imaged at is not this control's business.
        self.label_default_orientation = QLabel("Default Orientation", self)
        self.comboBox_default_orientation = ValueComboBox(parent=self)
        self.comboBox_default_orientation.addItems(["SEM", "FM"])
        self.comboBox_default_orientation.setCurrentText(self.fm.default_orientation)
        self.comboBox_default_orientation.setToolTip(
            "Stage orientation used when computing the fluorescence pose for new lamellas"
        )
        # On an offset mount there is no FM orientation: fluorescence poses take the
        # pose the FM device declares, so a choice here would decide nothing.
        if not self.microscope._fm_is_a_pose():
            self.comboBox_default_orientation.setEnabled(False)
            self.comboBox_default_orientation.setToolTip(
                "On an offset-mounted FM, fluorescence poses use the orientation the "
                "FM is configured to image from."
            )

        # saving to the selected item's folder
        noun = self._noun.lower()
        self.checkBox_associate_with_item = QCheckBox(
            f"Save to Selected {self._noun}", self
        )
        self.checkBox_associate_with_item.setChecked(True)
        self.checkBox_associate_with_item.setToolTip(
            f"When checked, saves files in the selected {noun}'s directory with {noun} name prefix.\n"
            "When unchecked, saves files in the experiment directory."
        )

        self.pushButton_toggle_acquisition.setStyleSheet(PRIMARY_BUTTON_STYLESHEET)
        self.pushButton_acquire_single_image.setStyleSheet(SECONDARY_BUTTON_STYLESHEET)
        self.pushButton_acquire_zstack.setStyleSheet(SECONDARY_BUTTON_STYLESHEET)
        self.pushButton_run_autofocus.setStyleSheet(SECONDARY_BUTTON_STYLESHEET)
        self.pushButton_cancel_acquisition.setStyleSheet(SECONDARY_BUTTON_STYLESHEET)

        self.progressBar_current_acquisition = QProgressBar(self)
        self.progressText = QLabel("Acquisition Progress", self)
        self.progressBar_current_acquisition.hide()
        self.progressText.hide()

        scroll_content = QWidget()
        scroll_layout = QVBoxLayout(scroll_content)
        scroll_layout.addWidget(self.objectivePanel)
        scroll_layout.addWidget(self.cameraPanel)
        scroll_layout.addWidget(self.acquisitionSettingsWidget)
        scroll_layout.addStretch()

        scroll_area = QScrollArea()
        scroll_area.setWidget(scroll_content)
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        button_layout = QGridLayout()
        button_layout.addWidget(self.label_default_orientation, 0, 0)
        button_layout.addWidget(self.comboBox_default_orientation, 0, 1)
        button_layout.addWidget(self.checkBox_associate_with_item, 1, 0, 1, 2)
        button_layout.addWidget(self.pushButton_toggle_acquisition, 2, 0, 1, 2)
        button_layout.addWidget(self.pushButton_run_autofocus, 3, 0, 1, 2)
        button_layout.addWidget(self.pushButton_acquire_single_image, 4, 0)
        button_layout.addWidget(self.pushButton_acquire_zstack, 4, 1)
        button_layout.addWidget(self.pushButton_cancel_acquisition, 5, 0, 1, 2)
        button_layout.addWidget(self.progressText, 6, 0, 1, 2)
        button_layout.addWidget(self.progressBar_current_acquisition, 7, 0, 1, 2)

        layout = QVBoxLayout()
        layout.addWidget(scroll_area)
        layout.addLayout(button_layout)
        self.setLayout(layout)

    @property
    def _has_worker(self) -> bool:
        """Whether *this widget's* acquisition thread is still going.

        Whether anything is acquiring is the microscope's answer (the imaging service
        marks this widget's work as it runs it); only `cancel_acquisition` wants the
        local half, as it joins the thread and would hit `None.join()` on somebody
        else's run.
        """
        return bool(self._acquisition_thread and self._acquisition_thread.is_alive())

    @property
    def is_acquisition_active(self) -> bool:
        """Check if any acquisition or operation is currently running.

        Returns:
            True if any acquisition (single image, overview, z-stack, positions) or autofocus is active
        """
        return self._current_acquisition_type is not None

    def _get_current_settings(self):
        """Get current settings from all widgets for acquisition operations.

        Returns:
            Dictionary containing all current settings for acquisitions
        """
        channel_settings = self.acquisitionSettingsWidget.channel_settings

        selected_channel_settings = self.acquisitionSettingsWidget.selected_channel

        return {
            "channel_settings": channel_settings,
            "selected_channel_settings": selected_channel_settings,
            "z_parameters": self.acquisitionSettingsWidget.z_parameters,
            "autofocus_settings": self.acquisitionSettingsWidget.autofocus_settings,
            "camera_settings": self.cameraWidget.camera_settings,
        }

    def connect_signals(self):
        """Connect internal signals."""
        self.pushButton_toggle_acquisition.clicked.connect(self.toggle_acquisition)
        self.pushButton_acquire_single_image.clicked.connect(self.acquire_image)
        self.pushButton_acquire_zstack.clicked.connect(self.acquire_image)
        self.pushButton_run_autofocus.clicked.connect(self.run_autofocus)
        self.pushButton_cancel_acquisition.clicked.connect(self.cancel_acquisition)
        self.btn_refresh_objective.clicked.connect(
            lambda: self.objectiveControlWidget.update_objective_position_labels(None)
        )
        self.btn_save_objective_calibration.clicked.connect(
            self.objectiveControlWidget.save_calibration
        )
        self.comboBox_default_orientation.currentTextChanged.connect(
            lambda orientation: setattr(self.fm, "default_orientation", orientation)
        )

        # microscope signals
        # Only the newest frame is drawn, at most LIVE_DRAW_INTERVAL_MS apart: live
        # frames arrive faster than the quad view can draw them.
        self._fm_frames = Coalescer(self.update_image, parent=self)
        self.fm.acquisition_signal.connect(self._fm_frames.put)
        self.acquisition_finished_signal.connect(self._on_acquisition_finished)
        self.fm.acquisition_progress_signal.connect(self._on_acquisition_progress)
        self.fm.acquiring_changed.connect(self._on_fm_acquiring_changed)
        self.fm.acquisition_failed.connect(self._on_live_view_failed)
        # An offset FM's controls follow the stage to the FM and back: a travel made
        # anywhere else (the Movement tab, the calibration, a task) only says so here.
        stage = getattr(self.microscope, "stage", None)
        if stage is not None:
            stage.position.changed.connect(self._on_stage_moved)
        # The objective going in or out ends every travel to the FM and back, after
        # the last stage move. The controls are worked out again then from a fresh
        # read of the stage, so a stage report that never arrived, or arrived out of
        # order, does not leave them as they were before the travel.
        self.fm.objective.position_changed.connect(self._on_objective_moved)

        # live parameter updates from channel list
        self.acquisitionSettingsWidget.channels_widget.channel_field_changed.connect(
            self._on_channel_field_changed
        )

        # Debounced auto-save of the FM working state on any settings change, so
        # edits persist even if the app is force-killed before closeEvent runs.
        from superqt.utils import qdebounced

        self._autosave_fm_configuration = qdebounced(
            self.save_fm_configuration, timeout=1000
        )
        self.acquisitionSettingsWidget.settings_changed.connect(
            self._on_fm_settings_changed
        )
        self.cameraWidget.settings_changed.connect(self._on_fm_settings_changed)
        self.comboBox_default_orientation.currentTextChanged.connect(
            self._on_fm_settings_changed
        )
        self.objectiveControlWidget.doubleSpinBox_focus_position.valueChanged.connect(
            self._on_fm_settings_changed
        )
        self.objectiveControlWidget.doubleSpinBox_objective_limit.valueChanged.connect(
            self._on_fm_settings_changed
        )

        # Route FM canvas double-click (-> relative move) and Shift+scroll (-> objective)
        # to the matplotlib canvas.
        controller = self._view_controller()
        if controller is not None:
            # bound methods (not lambdas) so they can be disconnected on teardown; the
            # canvas outlives this widget, so a leaked connection would drive a stale
            # stage move through a destroyed widget
            self._fm_canvas = controller.fm_canvas
            self._fm_canvas.canvas_double_clicked.connect(
                self._on_canvas_fm_double_click
            )
            self._fm_canvas.canvas_scrolled.connect(
                self.objectiveControlWidget._on_canvas_scroll
            )
            controller.fm_widget.set_full_scale(self._camera_max_value())

        # Update checkbox text when the selected item changes
        if self._item_selection is not None:
            self._item_selection.item_selected.connect(self._update_checkbox_text)

        # Initialize checkbox text
        self._update_checkbox_text()

    def _teardown_connections(self):
        """Disconnect every external signal/callback wired in connect_signals.

        Idempotent and fully guarded, so it can be called from ``closeEvent`` AND from
        the host's teardown (the ``deleteLater`` path, where ``closeEvent`` never
        fires). The quad-view ``fm_canvas`` outlives this widget, so its connections
        MUST come down or a stale double-click/scroll drives the stage or objective
        through a destroyed widget — and PyQt turns that into qFatal.

        The four ``fm`` signals are psygnal, not Qt, so nothing disconnects them for
        us when the widget dies: psygnal's weak ref is to the *Python* object, and
        ``deleteLater`` destroys the C++ one underneath it while that stays alive. The
        host tears down without stopping the acquisition first
        (``MicroscopePanel.show_microscope``), so a disconnect during a live run leaves
        a worker emitting into these slots.
        """
        for signal, slot in (
            (self.fm.acquisition_signal, self._fm_frames.put),
            (self.fm.acquisition_progress_signal, self._on_acquisition_progress),
            (self.fm.acquiring_changed, self._on_fm_acquiring_changed),
            (self.fm.acquisition_failed, self._on_live_view_failed),
            (self.fm.objective.position_changed, self._on_objective_moved),
        ):
            try:
                signal.disconnect(slot)
            except (TypeError, RuntimeError):
                pass
        try:
            self._fm_frames.stop()
        except RuntimeError:  # already deleted with the widget
            pass
        stage = getattr(self.microscope, "stage", None)
        if stage is not None:
            try:
                stage.position.changed.disconnect(self._on_stage_moved)
            except (TypeError, RuntimeError, ValueError):
                pass

        if self._fm_canvas is not None:
            for signal, slot in (
                (
                    self._fm_canvas.canvas_double_clicked,
                    self._on_canvas_fm_double_click,
                ),
                (
                    self._fm_canvas.canvas_scrolled,
                    self.objectiveControlWidget._on_canvas_scroll,
                ),
            ):
                try:
                    signal.disconnect(slot)
                except (TypeError, RuntimeError):
                    pass
            self._fm_canvas = None

        # Clear the FM panel's live chrome. The canvas outlives this widget, and the
        # host tears down without stopping the acquisition first
        # (`MicroscopePanel.show_microscope`), so the green border and badge would
        # otherwise stay on a panel with nothing left to drive them.
        controller = self._view_controller()
        if controller is not None:
            try:
                controller.set_fm_live(False)
            except RuntimeError:
                pass  # the view went first

        self.objectiveControlWidget.cleanup()

        if self._item_selection is not None:
            try:
                self._item_selection.item_selected.disconnect(
                    self._update_checkbox_text
                )
            except (TypeError, RuntimeError):
                pass

    def close_widget(self):
        """Disconnect external signals and close the widget."""
        self._teardown_connections()
        self.close()

    def _fm_relative_move_from_pixel(self, x, y, image_shape, pixelsize):
        """Convert an FM-image pixel (x=col, y=row) into a relative stage move that
        recentres that point, then move via ``fm_stable_move``.

        ``fm_stable_move`` undoes the display transform itself (``FluorescenceMicroscope
        ._transform``) and projects through the camera's axis tilt, so the move is
        foreshortening-correct and holds focus. Do NOT pre-apply the camera transform
        here — that would double-apply it.

        The click keeps the sign convention the beam paths use (y up-positive, straight
        out of ``image_to_microscope_image_coordinates2``), with no negation: on a
        compustage the projection already reverses y between t=0 and t=-180, so a
        constant negation could only be right at one of them.
        """
        point_clicked = conversions.image_to_microscope_image_coordinates2(
            coord=Point(x=x, y=y),
            image_shape=image_shape,
            pixelsize=pixelsize,
        )
        logger.info(f"FM relative move: {point_clicked}")
        operator_acts(
            control_of(self.microscope),
            "move stage",
            self.microscope.stage_movement.fm_stable_move,
            dx=point_clicked[0],
            dy=point_clicked[1],
        )

    def _on_canvas_fm_double_click(self, x, y, modifiers):
        """Quad-view FM canvas double-click -> relative stage move that recentres the
        clicked point. Every guard runs here on the UI thread, so a rejected click never
        starts a thread; the move itself runs off-thread. Modifiers are ignored.
        """
        if self.is_acquisition_active:
            logger.info("Stage movement disabled during acquisition")
            return
        # READY strictly: a click is a stage move computed through a frame built from
        # the current pose, so from one the objective cannot image from, nothing has
        # checked where it would send the stage.
        if (
            self.microscope.stage_movement.device_imaging_state("FM")
            is not DeviceImagingState.READY
        ):
            logger.info(
                "Stage must be at the fluorescence microscope to move via FM "
                f"(current: {self.microscope.stage_movement.stage_orientation()})"
            )
            return
        shape, pixelsize = self._fm_image_shape, self._fm_pixelsize
        if shape is None or pixelsize is None:
            logger.info("No FM image available to move from")
            return
        if not (0 <= x < shape[1] and 0 <= y < shape[0]):
            return  # click landed outside the image area
        # serialize: drop the click if a stage move is already running
        if not self._fm_move_lock.acquire(blocking=False):
            logger.info("FM stage move already in progress; ignoring click")
            return
        worker = FunctionWorker(self._canvas_fm_move_worker, x, y, shape, pixelsize)
        if not worker.start(control=control_of(self.microscope), action="move stage"):
            self._fm_move_lock.release()

    def _canvas_fm_move_worker(self, x, y, shape, pixelsize):
        try:
            self._fm_relative_move_from_pixel(x, y, shape, pixelsize)
        except Exception as exc:
            logger.exception("FM stage move failed")
            notification_service.show_toast(
                f"FM stage move failed: {exc}", notification_type="error"
            )
        finally:
            self._fm_move_lock.release()

    def _on_channel_field_changed(self, channel, field: str, value) -> None:
        """Update a single microscope parameter during live acquisition."""
        if not self.fm.is_streaming:
            return
        if channel is not self.acquisitionSettingsWidget.selected_channel:
            return
        logger.info(f"Channel field changed: {field} -> {value}")
        if field == "excitation_wavelength":
            self.fm.filter_set.excitation_wavelength = value
        elif field == "emission_filter":
            self.fm.filter_set.emission_filter = value
        elif field == "exposure_time":
            self.fm.set_exposure_time(value)  # seconds
        elif field == "gain":
            self.fm.set_gain(value)  # fraction
        elif field == "power":
            self.fm.set_power(value)  # fraction
        elif field == "color":
            self.fm.set_channel_color(value)

    def _on_acquisition_finished(self):
        """Handle consolidated acquisition completion in the main thread."""

        self._current_acquisition_type = None

        self.progressBar_current_acquisition.hide()
        self.progressText.setText("")

        # refresh overview bbox, objective widget, and button states
        self.objectiveControlWidget.update_objective_position_labels()

        self._update_acquisition_button_states()

    @ensure_main_thread
    def _on_acquisition_progress(
        self, report: "FluorescenceAcquisitionProgress"
    ) -> None:
        """Update progress bars on acquisition signal.

        Two branches the dict form carried are absent rather than ported:

        * `state == "moving"` -- nothing has emitted a stage move on this signal since
          the workflow emits were deleted in step 1 of this issue. The two remaining
          `state: "moving"` sites in `fm/acquisition.py` belong to the tileset runner
          and go to the imaging service's `tiled_progress`.
        * `state == "autofocus"` -- the sweep-start announcement, deleted in this stack.
          It set "Running Autofocus…" and reset the bar, and the per-step report that
          arrives microseconds later overwrote both with something strictly better,
          having named the channel and the step.
        """
        if not self.progressBar_current_acquisition.isVisible():
            self.progressBar_current_acquisition.show()
        if not self.progressText.isVisible():
            self.progressText.show()

        if report.status is FluorescenceAcquisitionStatus.FINISHED:
            self.progressBar_current_acquisition.hide()
            self.progressText.setText("Acquisition complete.")
            self.progressText.hide()
            return

        channel = report.channel
        is_autofocus = (
            report.status is FluorescenceAcquisitionStatus.ACQUIRING_AUTOFOCUS
        )

        if is_autofocus:
            # Handled before the channel branch, not inside it: a sweep with no channel
            # reports an empty name, which would leave the previous message sitting
            # there.
            self.progressText.setText(
                f"Focusing on {channel}..." if channel else "Focusing..."
            )
        elif channel:
            index = report.channel_index or 1
            total = report.total_channels or 1
            self.progressText.setText(f"Acquiring {channel} ({index}/{total})...")

        if report.zlevel and report.total_zlevels:
            self.progressBar_current_acquisition.setValue(
                int((report.zlevel / report.total_zlevels) * 100)
            )
            if is_autofocus:
                # A focus sweep steps the objective through a search range. Calling
                # those positions "Z-level" names the z-stack, which is not running --
                # and says which pass, so a coarse sweep followed by a fine one does
                # not look like the same bar inexplicably starting over.
                total_passes = report.total_passes or 1
                which = (
                    f" · pass {report.pass_index or 1}/{total_passes}"
                    if total_passes > 1
                    else ""
                )
                label = f"Focus {report.zlevel}/{report.total_zlevels}{which}"
            else:
                label = f"Z-level {report.zlevel}/{report.total_zlevels}"
            self.progressBar_current_acquisition.setFormat(label)

    @ensure_main_thread
    def update_image(self, image: FluorescenceImage):

        if not isinstance(image, FluorescenceImage):
            return
        image = binned_for_display(image)

        data = image.data
        if data.ndim == 4 and data.shape[0] == 1 and data.shape[1] == 1:
            data = data.squeeze(axis=(0, 1))  # squish to 2D

        # retain click context for the FM canvas double-click -> move. The canvas emits
        # data coords, so this is all the geometry that path needs — no layer metadata.
        self._fm_pixelsize = getattr(image.metadata, "pixel_size_x", None)
        self._fm_image_shape = data.shape[-2:]

        # Composite the acquired image onto the FM canvas via the controller. It handles
        # per-channel colour and blending.
        controller = self._view_controller()
        if controller is not None:
            controller.set_fm_image(image)

    def _camera_max_value(self):
        """The camera's saturation value, for the histogram's full range; None when
        the FM can't say."""
        try:
            return self.fm.camera.max_value
        except Exception as e:  # a display help, never a reason to fail
            logger.debug(f"No camera maximum for the histogram: {e}")
            return None

    def _view_controller(self):
        """The host's quad-view ``MicroscopeViewController``, or ``None``."""
        return self._host_view_controller()

    @property
    def _noun(self) -> str:
        """What the app calls an item, for the save-to-item labels."""
        return self._item_selection.item_noun if self._item_selection else "Item"

    def _selected_item(self):
        if self._item_selection is None:
            return None
        return self._item_selection.selected_item

    def _refuse_to_start(self, what: str) -> bool:
        """Whether *what* may not be started, having logged why. True means "do not".

        Both reasons in one place, asked by all three ways in. The running check is
        `fm.is_acquiring`, which covers this widget's own work too (the imaging service
        marks it as it runs it).

        Asked before an image, a z-stack or an autofocus sweep as well as an acquisition:
        the buttons are not the guard. Both questions live on the instrument
        (`fm.refusal_to_start`), where every
        entry point can ask them; this wrapper is the widget's delivery -- log it --
        plus the bool shape its three callers already branch on.
        """
        refusal = self.fm.refusal_to_start(what)
        if refusal is not None:
            logger.warning(refusal)
            return True
        return False

    @ensure_main_thread
    def _on_fm_acquiring_changed(self, acquiring: bool) -> None:
        """Something started driving the FM, or stopped -- re-derive what is clickable.

        Marshalled, because the flag is cleared on whichever thread finished with the
        instrument, and this ends in `setEnabled` calls.
        """
        self._update_acquisition_button_states()

    def _on_live_view_failed(self, reason: str) -> None:
        notification_service.show_toast(
            f"Live view stopped: {reason}", notification_type="error"
        )

    @ensure_main_thread
    def _on_stage_moved(self, stage_position: FibsemStagePosition) -> None:
        """The stage moved: on an offset FM that is the difference between the
        controls on (at the FM) and off (at the beams). Marshalled, as the position is
        reported on whichever thread moved or read the stage."""
        self._update_acquisition_button_states(stage_position)

    @ensure_main_thread
    def _on_objective_moved(self, *_: object) -> None:
        """The objective moved, went in or came out: work the controls out again,
        reading where the stage is now."""
        self._update_acquisition_button_states()

    def showEvent(self, event: QEvent) -> None:
        """Opening the tab works the controls out again, from where the stage is now."""
        super().showEvent(event)
        self._update_acquisition_button_states()

    def _fm_imaging_state(
        self, stage_position: Optional[FibsemStagePosition]
    ) -> Optional[DeviceImagingState]:
        """Whether the FM can image from *stage_position* (the stage's own when None),
        or None when it could not be worked out, which is logged with its traceback.
        A change is logged, so a run's log says when the controls came on or went off."""
        try:
            state = self.microscope.stage_movement.device_imaging_state(
                "FM", stage_position
            )
        except Exception:  # noqa: BLE001 - the controls stay off; the log says why
            logger.exception("Could not tell whether the FM can image from here")
            return None
        if state is not self._last_imaging_state:
            logger.info(
                f"FM controls: {state.value} at "
                f"{stage_position.pretty if stage_position is not None else 'the stage'}"
            )
            self._last_imaging_state = state
        return state

    def start_acquisition(self):
        """Start the fluorescence acquisition."""

        if self._refuse_to_start("live acquisition"):
            return

        settings = self._get_current_settings()
        selected_channel_settings = settings["selected_channel_settings"]

        if selected_channel_settings is None:
            logger.warning("No channel selected for live acquisition")
            return

        logger.info(
            f"Starting acquisition with channel settings: {selected_channel_settings}"
        )
        record_recent_channels(
            selected_channel_settings, session_state_for(self.microscope, writable=True)
        )
        self.fm.start_acquisition(channel_settings=selected_channel_settings)
        self._update_acquisition_button_states()

    def stop_acquisition(self):
        """Stop the fluorescence acquisition."""

        if self._live_stopping:
            return
        logger.info("Acquisition stopped")
        # Off the GUI thread: stopping waits for the frame in flight.
        self._live_stop_worker = FunctionWorker(self.fm.stop_acquisition)
        self._live_stop_worker.finished.connect(self._on_live_stop_done)
        self._live_stop_worker.start()
        self._update_acquisition_button_states()

    @property
    def _live_stopping(self) -> bool:
        worker = getattr(self, "_live_stop_worker", None)
        return worker is not None and worker.is_alive()

    def _on_live_stop_done(self) -> None:
        self._live_stop_worker = None
        self._update_acquisition_button_states()

    def cancel_acquisition(self):
        """Cancel all ongoing acquisitions (single image, z-stack, overview, positions, autofocus)."""

        # Cancel consolidated acquisition (single image or future consolidated types)
        if self._has_worker:
            logger.info(f"Cancelling {self._current_acquisition_type} acquisition")
            # The worker's own finish resets the controls; waiting here froze the window.
            self.microscope.imaging.stop()

        logger.info("All acquisitions cancelled")

    def toggle_acquisition(self):
        """Toggle acquisition start/stop with F6 key."""
        if self.fm.is_streaming:
            logger.info("F6 pressed: Stopping acquisition")
            self.stop_acquisition()
        else:
            logger.info("F6 pressed: Starting acquisition")
            self.start_acquisition()

    def _update_checkbox_text(self, _=None):
        """Update the checkbox text and state to include the selected item's name."""
        base_text = f"Save to Selected {self._noun}"

        item = self._selected_item()
        if item is not None:
            self.checkBox_associate_with_item.setText(f"{base_text} ({item.name})")
            self.checkBox_associate_with_item.setEnabled(True)
            self._update_checkbox_tooltip(item)
            return

        # nothing selected: nowhere to save to
        self.checkBox_associate_with_item.setText(base_text)
        self.checkBox_associate_with_item.setEnabled(False)
        self._update_checkbox_tooltip(None)

    def _update_checkbox_tooltip(self, item):
        """Update the checkbox tooltip to show actual save paths.

        Args:
            item: The selected item, or None if none is selected
        """
        noun = self._noun.lower()
        if item is not None:
            experiment_path = "experiment directory"
            experiment = self._experiment()
            if experiment is not None:
                experiment_path = str(experiment.path)

            tooltip = (
                f"When checked: Saves to {noun} directory\n"
                f"  Path: {item.path}\n"
                f"  Filename: {item.name}-image-HH-MM-SS.ome.tiff\n\n"
                f"When unchecked: Saves to experiment directory\n"
                f"  Path: {experiment_path}\n"
                f"  Filename: image-HH-MM-SS.ome.tiff"
            )
        else:
            tooltip = (
                f"No {noun} selected.\n\n"
                f"When a {noun} is selected and this option is checked,\n"
                f"files will be saved in the {noun}'s directory with the {noun} name prefix.\n"
                "Otherwise, files are saved in the experiment directory."
            )

        self.checkBox_associate_with_item.setToolTip(tooltip)

    def _acquisition_destination(self, name: str) -> Tuple[str, str]:
        """The folder an acquisition saves to and its name: the experiment's
        folder, or the selected item's with its name in front when the box is
        ticked. The imaging service adds the time to the name.

        Args:
            name: Base name for the file (e.g., "image", "z-stack")
        """
        path = os.getcwd()
        item_prefix = ""

        experiment = self._experiment()
        if experiment is not None:
            path = experiment.path

        if self.checkBox_associate_with_item.isChecked():
            item = self._selected_item()
            if item is not None:
                self._validate_item_selection(item)

                path = item.path
                item_prefix = f"{item.name}-"

        return str(path), f"{item_prefix}{name}"

    def _validate_item_selection(self, item: Any) -> None:
        # Check if current position is close to the item's fluorescence pose
        pose = getattr(item, "poses", {}).get(FLUORESCENCE_POSE)
        if pose is None or pose.stage_position is None:
            return  # No fluorescence pose defined, skip check

        current_position = self.microscope.stage.position.get_value()
        item_position = pose.stage_position

        # Check if positions are close using x, y, z axes with 5 micrometer tolerance
        is_close = current_position.is_close2(
            item_position, tol=5e-6, axes=["x", "y", "z"]
        )

        if not is_close:
            msg_box = QMessageBox(self)
            msg_box.setIcon(QMessageBox.Icon.Warning)
            msg_box.setWindowTitle("Position Mismatch Warning")
            msg_box.setText(
                f"Current stage position is not close to selected {self._noun.lower()} '{item.name}' fluorescence pose."
            )
            msg_box.setInformativeText(
                f"Current Position: {current_position.pretty}\n"
                f"{self._noun} Position: {item_position.pretty}\n"
                f"Tolerance: 5.0 μm\n\n"
                f"Do you want to continue with the acquisition?"
            )

            msg_box.addButton("Continue", QMessageBox.ButtonRole.AcceptRole)
            cancel_button = msg_box.addButton(
                "Cancel", QMessageBox.ButtonRole.RejectRole
            )

            if cancel_button is not None:
                msg_box.setDefaultButton(cancel_button)

            msg_box.exec()

            if msg_box.clickedButton() == cancel_button:
                logger.info("Acquisition cancelled by user due to position mismatch")
                raise RuntimeError(
                    "Acquisition cancelled by user due to position mismatch"
                )

    def acquire_image(self):
        """Start threaded image acquisition using the current Z parameters and channel settings."""

        if self._refuse_to_start("image acquisition"):
            return

        logger.info("Starting image acquisition")
        self._current_acquisition_type = "image"
        self._update_acquisition_button_states()

        settings = self._get_current_settings()

        # Both buttons take every channel in the list; the z-stack one adds the
        # planes. The selected channel is for the live view.
        channel_settings = settings["channel_settings"]
        z_parameters = None
        if self.sender() is self.pushButton_acquire_zstack:
            z_parameters = settings["z_parameters"]

        name = "z-stack" if z_parameters is not None else "image"
        try:
            path, name = self._acquisition_destination(name)
        except RuntimeError as e:
            # User cancelled acquisition due to position mismatch
            logger.info(f"Acquisition cancelled: {e}")
            self._current_acquisition_type = None
            self._update_acquisition_button_states()
            return

        record_recent_channels(
            channel_settings, session_state_for(self.microscope, writable=True)
        )

        self._acquisition_thread = FunctionWorker(
            self._image_acquistion_worker, channel_settings, z_parameters, path, name
        )
        if not self._acquisition_thread.start(
            control=control_of(self.microscope), action="acquire FM images"
        ):
            self.acquisition_finished_signal.emit()

    def _image_acquistion_worker(
        self,
        channel_settings: List[ChannelSettings],
        z_parameters: Optional[ZParameters],
        path: str,
        name: str,
    ):
        """Worker thread for an image or z-stack, through the imaging service: the
        same acquisition, refusals and stop the agent gets.

        Args:
            channel_settings: Channel settings for acquisition
            z_parameters: Z-stack parameters (None for single image)
            path: The folder to save the image in
            name: The image's name, before the service adds the time
        """
        try:
            result = self.microscope.imaging.fm_acquire_image(
                channel_settings, path=path, name=name, zparams=z_parameters
            )
            if result["status"] == "cancelled":
                logger.info("image acquisition was cancelled")
                return
            saved = result["image"]["path"]
            if not os.path.exists(saved):
                raise RuntimeError(f"the image was not written to {saved}")
            logger.info(f"Image saved to {saved}")

        except Exception as e:
            logger.error(f"Error during image acquisition: {e}")
            notification_service.show_toast(
                f"Image not acquired: {e}", notification_type="error"
            )

        finally:
            self.acquisition_finished_signal.emit()

    def _update_acquisition_button_states(
        self, stage_position: Optional[FibsemStagePosition] = None
    ):
        """Update acquisition button states and control widgets based on live acquisition or specific acquisition status.

        *stage_position* is where the stage is, when the caller already knows: a stage
        move passes the position it reported, so this reads nothing from the stage."""
        # Every control below answers one of three questions, and the microscope owns
        # all three.
        acquiring = self.fm.is_acquiring  # anything running, here or anywhere
        streaming = self.fm.is_streaming  # the live view specifically
        interactive = self.fm.is_interactive  # may the user drive the hardware

        # A fourth input, not a fourth question: where the stage is does not change what
        # is running, but it does stop new work being started -- `start_acquisition`
        # refuses on it too -- and stops the hardware being driven by hand.
        #
        # Folded in rather than returned early, so every control below is still set. A
        # compustage keeps its buttons everywhere (it can never need
        # travel); an offset mount loses them at the beams, where the objective is
        # 48.8 mm from the sample.
        state = self._fm_imaging_state(stage_position)
        posed = state is not None and state.allows_acquisition
        may_start = posed and not acquiring
        may_touch = posed and interactive

        # Deliberately not gated on the pose, unlike everything else here: taking Cancel
        # away from a run that is under way leaves no way to stop it, and a stage that
        # has wandered somewhere unrecognised is exactly when you want it.
        self.pushButton_cancel_acquisition.setVisible(self.is_acquisition_active)

        # Update toggle acquisition button text based on state
        stopping = self._live_stopping
        self.pushButton_toggle_acquisition.setText(
            "Stopping…"
            if stopping
            else ("Stop Acquisition" if streaming else "Start Acquisition")
        )
        # Clickable while the live stream *is* what is running -- it is the only way to
        # stop one, and stopping is allowed from any pose -- but not while anything else
        # has the microscope: starting a stream mid-tileset changes the settings the
        # remaining tiles are acquired at.
        self.pushButton_toggle_acquisition.setEnabled(
            not stopping and (streaming or may_start)
        )

        # Anything that starts new work waits for whatever is running to finish.
        for button in (
            self.pushButton_acquire_single_image,
            self.pushButton_acquire_zstack,
            self.pushButton_run_autofocus,
            self.objectiveControlWidget.pushButton_insert_objective,
            self.objectiveControlWidget.pushButton_move_to_focus,
            self.objectiveControlWidget.pushButton_retract_objective,
        ):
            button.setEnabled(may_start)

        # Parameters for the *next* run, so they follow the same rule.
        self.acquisitionSettingsWidget.z_parameters_widget.setEnabled(may_start)

        # The FM panel's own green border + "LIVE" badge, the chrome the beam panels have
        # had all along. Driven from `is_streaming` rather than inferred from a button or
        # this widget's own worker: the stream is the microscope's state, and another tab
        # can start or stop one. Costs nothing when there is no quad view --
        # the standalone hosts have no controller.
        controller = self._view_controller()
        if controller is not None:
            controller.set_fm_live(streaming)

        # Hardware the user drives by hand. Live during a stream -- focusing and tuning
        # exposure while watching is the point of them -- and not while a tileset,
        # z-stack or autofocus sweep is driving the same hardware itself, from this tab
        # or another.
        self.objectiveControlWidget.setEnabled(may_touch)
        self.acquisitionSettingsWidget.channels_widget.setEnabled(may_touch)

    def run_autofocus(self):
        """Start threaded auto-focus using the current channel settings and Z parameters."""
        if self._refuse_to_start("auto-focus"):
            return

        logger.info("Starting auto-focus")
        self._current_acquisition_type = "autofocus"
        self._update_acquisition_button_states()

        settings = self._get_current_settings()
        channel_settings = settings["selected_channel_settings"]
        autofocus_settings = settings["autofocus_settings"]

        self._acquisition_thread = FunctionWorker(
            self._autofocus_worker, channel_settings, autofocus_settings
        )
        if not self._acquisition_thread.start(
            control=control_of(self.microscope), action="FM autofocus"
        ):
            self.acquisition_finished_signal.emit()

    def _autofocus_worker(
        self, channel_settings: ChannelSettings, autofocus_settings: AutoFocusSettings
    ):
        """Worker thread for auto-focus."""
        try:
            ranges = ", ".join(
                f"{p.search_range * 1e6:.1f}µm/{p.step_size * 1e6:.1f}µm"
                for p in autofocus_settings.passes
                if p.enabled
            )
            logger.info(
                f"Running auto-focus: {len(autofocus_settings.passes)} pass(es) [{ranges}], "
                f"method={autofocus_settings.method.value}"
            )

            result = self.microscope.imaging.fm_auto_focus(
                autofocus_settings, channel=channel_settings
            )
            if result["status"] == "cancelled":
                logger.info("Auto-focus was cancelled")
                return
            if result["status"] == "no_focus":
                logger.warning(f"Auto-focus: {result['message']}")
                return

            logger.info(
                f"Auto-focus completed successfully. Best focus: {result['working_distance'] * 1e6:.1f} μm"
            )

        except Exception as e:
            logger.error(f"Auto-focus failed: {e}")
            notification_service.show_toast(
                f"Auto-focus failed: {e}", notification_type="error"
            )
        finally:
            self.acquisition_finished_signal.emit()

    def closeEvent(self, event: QEvent):
        """Handle the close event to stop acquisition."""
        logger.info(
            "Closing FluorescenceControlWidget, stopping acquisition if running."
        )

        if self.microscope.fm is None:
            event.accept()
            return

        # Disconnect every external signal/callback (idempotent), then stop live
        self._teardown_connections()
        if self.microscope.fm.is_streaming:
            try:
                self.microscope.fm.stop_acquisition()
            except Exception as e:
                logger.error(f"Error stopping acquisition: {e}")
            finally:
                logger.warning("Acquisition stopped due to widget close.")

        if self._set_host_enabled is not None:
            self._set_host_enabled(True)

        event.accept()

    def _build_fluorescence_configuration(self) -> FluorescenceConfiguration:
        """Build a complete FluorescenceConfiguration from the current UI settings."""
        settings = self._get_current_settings()
        return FluorescenceConfiguration(
            channel_settings=settings["channel_settings"],
            z_parameters=settings["z_parameters"],
            overview_parameters=OverviewParameters(),
            autofocus_settings=settings["autofocus_settings"],
            camera_settings=settings["camera_settings"],
            # Written only while the microscope configuration does not state them.
            # Once it does, that is the calibration's home and this file stops
            # carrying a copy that could disagree with it.
            focus_position=(
                self.fm.objective.focus_position
                if self._configured_objective("focus_position") is None
                else None
            ),
            limit_position=(
                self.fm.objective.limit_position
                if self._configured_objective("limit_position") is None
                else None
            ),
            default_orientation=self.fm.default_orientation,
        )

    def _configured_objective(self, name: str) -> Optional[float]:
        """What the microscope configuration states for the objective, or None."""
        system = getattr(self.microscope, "system", None)
        fm = getattr(system, "fm", None)
        return getattr(fm, name, None)

    def save_fm_configuration(self) -> None:
        """Persist the current FM configuration as the auto-loaded working state."""
        if self.microscope.fm is None:
            return

        try:
            save_fm_configuration(
                self._build_fluorescence_configuration(),
                session_state_for(self.microscope, writable=True),
            )
        except Exception as e:
            logger.warning(f"Could not save FM working state: {e}")

    def _on_fm_settings_changed(self, *args) -> None:
        """Trigger a debounced working-state save when an FM setting changes."""
        if self._loading_config:
            return
        self._autosave_fm_configuration()

    def _apply_fluorescence_configuration(self, config: FluorescenceConfiguration):
        """Apply a FluorescenceConfiguration to the widget settings."""
        self._loading_config = True
        try:
            self.acquisitionSettingsWidget.channel_settings = config.channel_settings
            self.acquisitionSettingsWidget.z_parameters = config.z_parameters
            if config.camera_settings is not None:
                self.cameraWidget.camera_settings = config.camera_settings
            if config.autofocus_settings is not None:
                self.acquisitionSettingsWidget.autofocus_settings = (
                    config.autofocus_settings
                )
            # The working file's positions apply only while the microscope
            # configuration is silent. When it states a value, the objective was
            # already set from it at connect, and a working file rewritten every
            # second by an autosave must not override an insertion limit somebody
            # calibrated.
            if (
                config.focus_position is not None
                and self._configured_objective("focus_position") is None
            ):
                self.objectiveControlWidget._set_focus_position(config.focus_position)
            if (
                config.limit_position
                and self._configured_objective("limit_position") is None
            ):
                self.objectiveControlWidget._set_limit_position(config.limit_position)
            self.comboBox_default_orientation.setCurrentText(config.default_orientation)
        finally:
            self._loading_config = False
