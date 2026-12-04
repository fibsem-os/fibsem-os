import logging
from typing import Any, Callable, List, Optional

from qtpy import QtCore, QtWidgets
from qtpy.QtCore import QEvent, Signal

from fibsem import acquire, utils
from fibsem.constants import TIME_FILE
from fibsem.imaging.latest import LatestImages
from fibsem.microscope import FibsemMicroscope
from fibsem.session_state import session_state_for
from fibsem.structures.image import FibsemImage
from fibsem.structures.settings import (
    BeamSettings,
    BeamType,
    FibsemDetectorSettings,
    FibsemRectangle,
    ImageSettings,
)
from fibsem.theme import tokens
from fibsem.ui import notification_service
from fibsem.ui import stylesheets as stylesheets
from fibsem.ui.control import control_of
from fibsem.ui.icon import fibsem_icon
from fibsem.ui.item_selection import ItemSelection
from fibsem.ui.qt.main_thread import ensure_main_thread
from fibsem.ui.qt.threading import FunctionWorker, thread_worker
from fibsem.ui.widgets.custom_widgets import IconToolButton, TitledPanel, _SpinnerLabel
from fibsem.ui.widgets.dual_beam_widget import FibsemDualBeamWidget
from fibsem.ui.widgets.image_settings_widget import ImageSettingsWidget
from fibsem.ui.widgets.imaging_presets_widget import ImagingPresetsWidget

logger = logging.getLogger(__name__)


class FibsemImageSettingsWidget(QtWidgets.QWidget):
    viewer_update_signal = Signal()  # when the viewer is updated
    acquisition_progress_signal = Signal(dict)
    alignment_area_updated = Signal(FibsemRectangle)
    _live_changed = Signal()  # a beam's live view started or ended

    def __init__(
        self,
        microscope: FibsemMicroscope,
        image_settings: ImageSettings,
        parent: Optional[QtWidgets.QWidget] = None,
        images: Optional[LatestImages] = None,
        *,
        view_controller: Callable[[], Any] = lambda: None,
        toggle_movement: Optional[Callable[[bool], None]] = None,
        item_selection: Optional[ItemSelection] = None,
        experiment: Optional[Callable[[], Any]] = None,
        revise_prompt: Optional[Callable[[str, bool], None]] = None,
    ):
        """``images``: where the latest image of each beam is kept, the app
        session's when there is one, so readers need no widget; else this
        widget's own, following the microscope.

        What the host offers, each None when it has none: ``view_controller``
        returns the quad view; ``toggle_movement`` locks the Movement tab with
        this one; ``item_selection`` (the app's selected item) and ``experiment`` (a
        getter) are where images can be saved; ``revise_prompt(msg,
        can_continue)`` says on the prompt bar whether an alignment area can
        be confirmed."""
        super().__init__(parent=parent)
        if images is None:
            images = LatestImages()
            images.follow(microscope)
        self.images = images

        self._host_view_controller = view_controller
        self._toggle_movement = toggle_movement
        self._item_selection = item_selection
        self._experiment = experiment
        self._revise_prompt = revise_prompt
        self.microscope = microscope
        # generate initial blank images, labelled with their slot's beam type:
        # generate_blank_image defaults both to ELECTRON, and _on_acquire routes
        # by metadata — acquisition_finished replaying a mislabelled ION blank
        # would clobber eb_image with it.
        for beam_type in (BeamType.ELECTRON, BeamType.ION):
            blank = FibsemImage.generate_blank_image(
                resolution=image_settings.resolution, hfw=image_settings.hfw
            )
            blank.metadata.image_settings.beam_type = beam_type
            self.images.set(blank)

        self.is_acquiring: bool = False
        self._live_beam: Optional[BeamType] = (
            None  # beam currently live (canvas LIVE badge)
        )
        self._overlay_edited_wired = False  # subscribed to controller.overlay_edited
        self._stopping_live = False  # a Stop is waiting for the live view's last frame
        self._live_stop_worker: Optional[FunctionWorker] = None
        self._beam_connections: List[tuple] = []

        self._setup_ui()
        self.setup_connections()

        if image_settings is not None:
            self.image_settings = image_settings
            self._set_image_settings_to_ui(image_settings)
            self.update_ui_saving_settings()

        # NOTE: the canvases are intentionally left empty ("No image") on connect — no
        # blank placeholder is seeded. eb_image / ib_image remain as internal fallbacks
        # and appear once an image is shown (``imaging.show``) or a beam's live_frame
        # arrives.

    @property
    def eb_image(self) -> Optional[FibsemImage]:
        """The latest electron image (`images`)."""
        return self.images.get(BeamType.ELECTRON)

    @eb_image.setter
    def eb_image(self, image: FibsemImage) -> None:
        self.images.set(image, BeamType.ELECTRON)

    @property
    def ib_image(self) -> Optional[FibsemImage]:
        """The latest ion image (`images`)."""
        return self.images.get(BeamType.ION)

    @ib_image.setter
    def ib_image(self, image: FibsemImage) -> None:
        self.images.set(image, BeamType.ION)

    # ------------------------------------------------------------------
    # Display backend
    # ------------------------------------------------------------------

    def _view_controller(self):
        """The quad-view MicroscopeViewController, or None when inactive."""
        return self._host_view_controller()

    # ------------------------------------------------------------------
    # Backward-compatibility properties for callers outside this widget
    # ------------------------------------------------------------------

    @property
    def checkBox_image_save_image(self):
        return self.image_settings_widget.save_image_check

    @property
    def lineEdit_image_path(self):
        return self.image_settings_widget.path_edit

    @property
    def lineEdit_image_label(self):
        return self.image_settings_widget.filename_edit

    # ------------------------------------------------------------------

    def _setup_ui(self):
        """Set up the UI components and layout"""

        # --- Outer layout + scroll area ---
        self.gridLayout = QtWidgets.QGridLayout(self)

        self.scrollArea = QtWidgets.QScrollArea(self)
        self.scrollArea.setMinimumSize(QtCore.QSize(0, 0))
        self.scrollArea.setWidgetResizable(True)

        self.scrollAreaWidgetContents = QtWidgets.QWidget()
        self.gridLayout_2 = QtWidgets.QGridLayout(self.scrollAreaWidgetContents)

        self.gridLayout_2.addItem(
            QtWidgets.QSpacerItem(
                20,
                40,
                QtWidgets.QSizePolicy.Policy.Minimum,
                QtWidgets.QSizePolicy.Policy.Expanding,
            ),
            10,
            0,
            1,
            2,
        )

        self.scrollArea.setWidget(self.scrollAreaWidgetContents)
        self.gridLayout.addWidget(self.scrollArea, 1, 0, 1, 2)

        self.pushButton_start_acquisition = QtWidgets.QPushButton("Start Acquisition")
        self.pushButton_acquire_fib_image = QtWidgets.QPushButton("Acquire FIB Image")
        self.pushButton_acquire_sem_image = QtWidgets.QPushButton("Acquire SEM Image")
        self.pushButton_take_all_images = QtWidgets.QPushButton("Acquire All Images")
        self.pushButton_run_autocontrast = QtWidgets.QPushButton("Run AutoContrast")
        self.pushButton_run_autofocus = QtWidgets.QPushButton("Run AutoFocus")
        self.checkBox_save_with_selected_item = QtWidgets.QCheckBox(
            f"Save with Selected {self._noun}"
        )

        # Spinner (hidden until acquiring / auto-function running)
        self._spinner = _SpinnerLabel(parent=self)
        self._spinner.setVisible(False)

        # Scalebar and crosshair are the canvas's, with its own controls.

        tools_row = QtWidgets.QWidget()
        tools_layout = QtWidgets.QHBoxLayout(tools_row)
        tools_layout.setContentsMargins(0, 0, 0, 0)
        tools_layout.setSpacing(4)
        tools_layout.addWidget(self.checkBox_save_with_selected_item)
        tools_layout.addStretch()
        tools_layout.addWidget(self._spinner)

        # add buttons to layout — scroll area at row 1, tools row at row 2, buttons below
        self.gridLayout.addWidget(tools_row, 2, 0, 1, 2)
        self.gridLayout.addWidget(self.pushButton_run_autocontrast, 3, 0)
        self.gridLayout.addWidget(self.pushButton_run_autofocus, 3, 1)
        self.gridLayout.addWidget(self.pushButton_start_acquisition, 4, 0, 1, 2)
        self.gridLayout.addWidget(self.pushButton_acquire_sem_image, 5, 0)
        self.gridLayout.addWidget(self.pushButton_acquire_fib_image, 5, 1)
        self.gridLayout.addWidget(self.pushButton_take_all_images, 6, 0, 1, 2)

        self._build_image_panel()

        # --- FibsemDualBeamWidget (SEM + FIB beam & detector settings) ---
        self.dual_beam_widget = FibsemDualBeamWidget(
            microscope=self.microscope,
            initial_beam_type=BeamType.ELECTRON,
            parent=self.scrollAreaWidgetContents,
        )
        self.dual_beam_widget.populate_combos()
        self.dual_beam_widget.sync_from_microscope()
        self._use_selected_beam()

        self.gridLayout_2.addWidget(self.dual_beam_widget, 2, 0, 1, 3)
        self.gridLayout_2.addWidget(self.image_group, 3, 0, 1, 3)

    def _build_image_panel(self) -> None:
        """The Image panel: its presets row, then the image settings."""
        # --- ImageSettingsWidget (resolution, dwell, hfw, integration, save) ---
        self.image_settings_widget = ImageSettingsWidget(
            parent=self.scrollAreaWidgetContents,
            show_save=True,
            show_advanced=False,
        )
        self.image_settings_widget.set_show_advanced_button(False)

        self._btn_advanced_image = IconToolButton(
            icon="mdi:tune",
            checked_icon="mdi:tune-variant",
            checked_color=tokens.GRAY_WHITE_COLOR,
            tooltip="Show advanced settings",
            checked_tooltip="Hide advanced settings",
        )

        # Named imaging settings to switch between, kept for this instrument: the
        # first row of the panel, above the settings they set.
        self.imaging_presets = ImagingPresetsWidget(
            self.image_settings_widget,
            lambda writable: session_state_for(self.microscope, writable=writable),
        )
        image_body = QtWidgets.QWidget()
        image_layout = QtWidgets.QVBoxLayout(image_body)
        image_layout.setContentsMargins(0, 0, 0, 0)
        image_layout.setSpacing(4)
        image_layout.addWidget(self.imaging_presets)
        image_layout.addWidget(self.image_settings_widget)
        image_layout.addStretch()
        self.image_group = TitledPanel("Image", content=image_body)
        self.image_group.add_header_widget(self._btn_advanced_image)
        self.image_group._btn_collapse.setChecked(True)  # expanded by default

    def _use_selected_beam(self, *_) -> None:
        self.image_settings_widget.use_beam(
            self.microscope, self.dual_beam_widget.beam_type
        )

    @property
    def _noun(self) -> str:
        """What the app calls an item, for the save-with-item labels."""
        return self._item_selection.item_noun if self._item_selection else "Item"

    def setup_connections(self) -> None:
        """Set up the connections for the UI components, signals and initialise the UI"""

        self.pushButton_acquire_sem_image.clicked.connect(self.acquire_sem_image)
        self.pushButton_acquire_fib_image.clicked.connect(self.acquire_fib_image)
        self.pushButton_take_all_images.clicked.connect(self.acquire_reference_images)

        # save image with the selected item
        self.checkBox_save_with_selected_item.setVisible(
            self._item_selection is not None
        )
        self.checkBox_save_with_selected_item.toggled.connect(
            self.update_ui_saving_settings
        )
        self.checkBox_save_with_selected_item.setToolTip(
            f"Save images to the path of the currently selected {self._noun.lower()} position in the experiment."
        )
        self.image_settings_widget.save_image_check.toggled.connect(
            self.update_ui_saving_settings
        )
        if self._item_selection is not None:
            self._item_selection.item_selected.connect(self._on_selected_item_changed)

        # the image settings offer what the selected beam can acquire
        self.dual_beam_widget.sem_radio.toggled.connect(self._use_selected_beam)

        self._btn_advanced_image.toggled.connect(
            self.image_settings_widget.set_show_advanced
        )

        self.acquisition_progress_signal.connect(
            self.handle_acquisition_progress_update
        )

        self.pushButton_run_autocontrast.clicked.connect(self.run_autocontrast)
        self.pushButton_run_autofocus.clicked.connect(self.run_autofocus)

        self.pushButton_acquire_sem_image.setStyleSheet(
            stylesheets.PRIMARY_BUTTON_STYLESHEET
        )
        self.pushButton_acquire_fib_image.setStyleSheet(
            stylesheets.PRIMARY_BUTTON_STYLESHEET
        )
        self.pushButton_take_all_images.setStyleSheet(
            stylesheets.PRIMARY_BUTTON_STYLESHEET
        )
        self.pushButton_run_autocontrast.setStyleSheet(
            stylesheets.SECONDARY_BUTTON_STYLESHEET
        )
        self.pushButton_run_autofocus.setStyleSheet(
            stylesheets.SECONDARY_BUTTON_STYLESHEET
        )

        self.pushButton_run_autocontrast.setIcon(
            fibsem_icon("mdi:contrast-circle", color=tokens.GRAY_ICON_COLOR)
        )
        self.pushButton_run_autofocus.setIcon(
            fibsem_icon("mdi:image-filter-center-focus", color=tokens.GRAY_ICON_COLOR)
        )

        self.acquisition_buttons: List[QtWidgets.QPushButton] = [
            self.pushButton_take_all_images,
            self.pushButton_acquire_sem_image,
            self.pushButton_acquire_fib_image,
        ]

        self.pushButton_start_acquisition.setStyleSheet(
            stylesheets.SECONDARY_BUTTON_STYLESHEET
        )
        # Only images someone asked to show, never every acquisition: see
        # `Imaging.image_shown`.
        if self.microscope.imaging is not None:
            self.microscope.imaging.image_shown.connect(self._on_acquire)
        for beam in getattr(self.microscope, "beams", {}).values():
            beam.live_frame.connect(self._on_acquire)
            # The button follows live view however it ends: pausing in xT ends it too.
            beam.changed.connect(self._on_beam_changed)
            self._beam_connections.append((beam.changed, self._on_beam_changed))
        self._live_changed.connect(self._sync_live_controls)
        self.pushButton_start_acquisition.clicked.connect(self.toggle_live_acquisition)

        self._connect_canvas_controls()

    def _connect_canvas_controls(self) -> None:
        """Wire the canvas controls. No-op until a controller is resolvable."""
        self._wd_scroll_connections: List[tuple] = []
        self._view_sync_connections: List[tuple] = []
        controller = self._view_controller()
        if controller is None:
            return

        # Working-distance Shift+scroll nudge on the SEM/FIB canvases (mirrors the FM
        # objective wheel). Store the bound-method connections for teardown — the canvases
        # outlive this widget, so a leaked connection would drive a dead slot on reconnect.
        for beam, canvas in (
            (BeamType.ELECTRON, controller.sem_canvas),
            (BeamType.ION, controller.fib_canvas),
        ):
            beam_widget = (
                self.dual_beam_widget.sem_widget
                if beam is BeamType.ELECTRON
                else self.dual_beam_widget.fib_widget
            )
            settings = beam_widget.beam_settings_widget
            # Shift+drag stigmation and Ctrl+drag beam shift, beside the WD nudge.
            canvas.set_drag_modifiers(("Shift", "Control"))
            for signal, slot in (
                (canvas.canvas_scrolled, settings._on_canvas_scroll),
                (canvas.canvas_dragged, settings._on_canvas_drag),
            ):
                signal.connect(slot)
                self._wd_scroll_connections.append((canvas, signal, slot))

        # Two-way sync between the quad-view selection and the SEM/FIB beam radios:
        # selecting a canvas checks its radio (revealing that beam's settings), and checking
        # a radio selects its canvas. The controller is persistent, so store the connections
        # for teardown (else a reconnect leaks onto a dead widget). Loop-safe: set_selected
        # no-ops on re-select and setChecked emits no toggled when already set.
        controller.view_selected.connect(self._on_view_selected)
        self._view_sync_connections.append(
            (controller.view_selected, self._on_view_selected)
        )
        self._on_view_selected(
            controller.selected_view
        )  # align radio to current selection
        self.dual_beam_widget.sem_radio.toggled.connect(self._on_beam_radio_toggled)
        self._view_sync_connections.append(
            (self.dual_beam_widget.sem_radio.toggled, self._on_beam_radio_toggled)
        )

    def _on_view_selected(self, key) -> None:
        """Quad-view selection changed -> check the matching beam radio (view -> radio).
        Ignores ``"fm"`` / ``None`` (no beam radio)."""
        if key is BeamType.ELECTRON:
            self.dual_beam_widget.sem_radio.setChecked(True)
        elif key is BeamType.ION:
            self.dual_beam_widget.fib_radio.setChecked(True)

    def _on_beam_radio_toggled(self, sem_checked: bool) -> None:
        """Beam radio toggled -> select the matching canvas in the quad view (radio -> view)."""
        controller = self._view_controller()
        if controller is None:
            return
        widget = getattr(controller, "widget", None)
        if widget is not None and hasattr(widget, "set_selected"):
            widget.set_selected(BeamType.ELECTRON if sem_checked else BeamType.ION)

    @ensure_main_thread
    def _on_acquire(self, image: FibsemImage):
        """Update the display from the main thread."""
        try:
            if image.metadata is None:
                raise ValueError(
                    "Image metadata is None, cannot update the display without beam type information."
                )

            controller = self._view_controller()
            if controller is not None:
                controller.set_image(image.metadata.beam_type, image)
        except Exception as e:
            logger.error(f"Error updating image: {e}")

        self.viewer_update_signal.emit()

    def _on_beam_changed(self, name: str, value: Any) -> None:
        """Called by psygnal, on whichever thread changed the beam. No widgets here."""
        if name == "live":
            self._live_changed.emit()

    def _sync_live_controls(self) -> None:
        """Live view ended without this widget's Stop: show it stopped."""
        if self._stopping_live or self._live_beam is None:
            return
        if not self.microscope.is_acquiring:
            self._show_live_stopped()

    def toggle_live_acquisition(self, event=None):
        if self._stopping_live:
            return
        if self.microscope.is_acquiring:
            self._stop_live()
            return
        self._start_live()

    def _stop_live(self) -> None:
        """Stop live view off the GUI thread: stopping waits for the frame in flight."""
        logger.info("Microscope is already acquiring. Stopping acquisition...")
        self._stopping_live = True
        self.pushButton_start_acquisition.setEnabled(False)
        self.pushButton_start_acquisition.setText("Stopping…")
        self._live_stop_worker = FunctionWorker(self.microscope.stop_acquisition)
        self._live_stop_worker.finished.connect(self._on_live_stop_done)
        self._live_stop_worker.start()

    def _on_live_stop_done(self) -> None:
        self._stopping_live = False
        self.pushButton_start_acquisition.setEnabled(True)
        if self.microscope.is_acquiring:
            # Its last frame outlasted the wait; the end is signalled when it comes.
            self.pushButton_start_acquisition.setText("Stop Acquisition")
            return
        self._show_live_stopped()

    def _show_live_stopped(self) -> None:
        self._set_live_indicator(None)  # clear the green border + LIVE badge
        self.pushButton_start_acquisition.setText("Start Acquisition")
        self.pushButton_start_acquisition.setStyleSheet(
            stylesheets.SECONDARY_BUTTON_STYLESHEET
        )
        for btn in self.acquisition_buttons:
            btn.setEnabled(True)
            btn.setStyleSheet(stylesheets.PRIMARY_BUTTON_STYLESHEET)
        for btn in [
            self.pushButton_run_autocontrast,
            self.pushButton_run_autofocus,
        ]:
            btn.setEnabled(True)
        self.image_group.setEnabled(True)
        self._spinner.stop()
        self._spinner.setVisible(False)

    def _start_live(self) -> None:
        for btn in self.acquisition_buttons:
            btn.setEnabled(False)
        for btn in [self.pushButton_run_autocontrast, self.pushButton_run_autofocus]:
            btn.setEnabled(False)
        self.image_group.setEnabled(False)
        self._spinner.start()
        self._spinner.setVisible(True)

        beam_type = self.dual_beam_widget.beam_type
        self.microscope.start_acquisition(beam_type)
        self._set_live_indicator(
            beam_type
        )  # green border + LIVE badge on the live view
        self.pushButton_start_acquisition.setText("Stop Acquisition")
        self.pushButton_start_acquisition.setStyleSheet(
            stylesheets.DANGER_BUTTON_STYLESHEET
        )

    def _set_live_indicator(self, beam_type: Optional[BeamType]) -> None:
        """Drive the quad-view live indicator (green border + 'LIVE' badge): pass the live beam,
        or None to clear. Also clears a previously-live beam (on stop or a beam switch)."""
        controller = self._view_controller()
        if (
            self._live_beam is not None
            and self._live_beam is not beam_type
            and controller is not None
        ):
            controller.set_live(self._live_beam, False)
        self._live_beam = beam_type
        if beam_type is not None and controller is not None:
            controller.set_live(beam_type, True)

    def run_autocontrast(self) -> None:
        """Run autocontrast for the selected beam type."""
        beam_type = self.dual_beam_widget.beam_type
        self._toggle_interactions(enable=False)
        worker = self._autocontrast_worker(beam_type)
        worker.finished.connect(
            lambda: self._on_auto_function_finished("AutoContrast", beam_type=beam_type)
        )
        worker.start(control=control_of(self.microscope), action="autocontrast")

    def run_autofocus(self) -> None:
        """Run autofocus for the selected beam type."""
        beam_type = self.dual_beam_widget.beam_type
        notification_service.show_toast(
            f"Running AutoFocus on {beam_type.name} beam..."
        )
        self._toggle_interactions(enable=False)
        worker = self._autofocus_worker(beam_type)
        worker.finished.connect(
            lambda: self._on_auto_function_finished("AutoFocus", beam_type=beam_type)
        )
        worker.start(control=control_of(self.microscope), action="autofocus")

    @thread_worker
    def _autocontrast_worker(self, beam_type: BeamType):
        self.microscope.imaging.autocontrast(
            beam_type,
            reduced_area=FibsemRectangle(left=0.25, top=0.25, width=0.5, height=0.5),
        )

    @thread_worker
    def _autofocus_worker(self, beam_type: BeamType):
        from fibsem.autofunctions.autofocus import (
            AutoFocusSettings,
            FocusSweepPass,
            run_auto_focus,
        )

        settings = AutoFocusSettings(
            method="tenengrad",
            passes=[
                FocusSweepPass(search_range=1e-3, step_size=100e-6),
                FocusSweepPass(search_range=100e-6, step_size=10e-6),
            ],
            reduced_area=FibsemRectangle(0.25, 0.25, 0.5, 0.5),
            use_autocontrast=True,
        )
        run_auto_focus(
            self.microscope,
            beam_type=beam_type,
            hfw=self.microscope.beams[beam_type].hfw.value,
            settings=settings,
        )

    def _on_auto_function_finished(self, name: str, beam_type: BeamType) -> None:
        self._toggle_interactions(enable=True)
        beam_widget = (
            self.dual_beam_widget.sem_widget
            if beam_type is BeamType.ELECTRON
            else self.dual_beam_widget.fib_widget
        )
        beam_widget.sync_from_microscope()
        if name == "AutoFocus":
            wd = beam_widget.beam_settings_widget.working_distance_spinbox.value()
            notification_service.show_toast(
                f"AutoFocus Complete ({beam_type.name}). Best WD: {wd:.2f}mm"
            )
        if name == "AutoContrast":
            notification_service.show_toast("AutoContrast Complete.")

    def _get_image_settings_from_ui(self) -> ImageSettings:
        self.image_settings = self.image_settings_widget.get_settings()
        self.image_settings.beam_type = self.dual_beam_widget.beam_type
        return self.image_settings

    def set_ui_from_settings(
        self,
        image_settings: ImageSettings,
        beam_type: BeamType,
        beam_settings: Optional[BeamSettings] = None,
        detector_settings: Optional[FibsemDetectorSettings] = None,
    ) -> None:
        """Update the ui from the image, beam and detector settings"""
        self._set_image_settings_to_ui(image_settings)
        beam_widget = (
            self.dual_beam_widget.sem_widget
            if beam_type is BeamType.ELECTRON
            else self.dual_beam_widget.fib_widget
        )
        if beam_settings is not None:
            beam_widget.beam_settings_widget.update_from_settings(beam_settings)
        if detector_settings is not None:
            beam_widget.detector_settings_widget.update_from_settings(detector_settings)
        self.update_ui_saving_settings()

    def _set_image_settings_to_ui(self, image_settings: ImageSettings) -> None:
        """Set the image settings to the UI components."""
        self.image_settings_widget.update_from_settings(image_settings)
        self.imaging_presets.sync()

    def update_ui_saving_settings(self) -> None:
        """Toggle the visibility / state of the image saving settings"""
        # saving with the selected item saves the image
        if self.checkBox_save_with_selected_item.isChecked():
            self.image_settings_widget.save_image_check.blockSignals(True)
            self.image_settings_widget.save_image_check.setChecked(True)
            self.image_settings_widget.save_image_check.blockSignals(False)

        save_image = self.image_settings_widget.save_image_check.isChecked()

        save_with_item = self.checkBox_save_with_selected_item.isChecked()
        self.image_settings_widget.path_edit.setEnabled(
            save_image and not save_with_item
        )

        if save_with_item:
            try:
                item = self._item_selection.selected_item
                self.image_settings_widget.path_edit.setText(str(item.path))
            except Exception as e:
                logger.debug(f"Error setting image path from the selected item: {e}")
        else:
            experiment = self._experiment() if self._experiment else None
            if experiment is not None:
                self.image_settings_widget.path_edit.setText(str(experiment.path))

    def _on_selected_item_changed(self, item):
        """Update the image path when the selected item changes"""
        try:
            if self.checkBox_save_with_selected_item.isChecked() and item is not None:
                self.image_settings_widget.path_edit.setText(str(item.path))
                self.checkBox_save_with_selected_item.setText(
                    f"Save with Selected {self._noun} ({item.name})"
                )
        except Exception as e:
            logger.debug(f"Error updating image path from the selected item: {e}")

    def _toggle_interactions(
        self, enable: bool, caller: str = None, imaging: bool = False
    ):
        for btn in self.acquisition_buttons:
            btn.setEnabled(enable)
        for btn in [
            self.pushButton_run_autocontrast,
            self.pushButton_run_autofocus,
            self.pushButton_start_acquisition,
        ]:
            btn.setEnabled(enable)
        self.image_group.setEnabled(enable)
        self.dual_beam_widget.setEnabled(enable)
        if self._toggle_movement is not None:
            self._toggle_movement(enable)
        if enable:
            for btn in self.acquisition_buttons:
                btn.setStyleSheet(stylesheets.PRIMARY_BUTTON_STYLESHEET)
            self.pushButton_take_all_images.setText("Acquire All Images")
            self.pushButton_acquire_sem_image.setText("Acquire SEM Image")
            self.pushButton_acquire_fib_image.setText("Acquire FIB Image")
            self._spinner.stop()
            self._spinner.setVisible(False)
        elif imaging:
            for btn in self.acquisition_buttons:
                btn.setStyleSheet(stylesheets.SECONDARY_BUTTON_STYLESHEET)
                btn.setText("Acquiring...")
            self._spinner.start()
            self._spinner.setVisible(True)
        else:
            self.pushButton_take_all_images.setText("Acquire All Images")
            self._spinner.start()
            self._spinner.setVisible(True)

    def handle_acquisition_progress_update(self, ddict: dict):
        logger.debug(f"Acquisition Progress Update: {ddict}")

        msg = ddict.get("msg", None)
        if msg is not None:
            logger.debug(msg)
            notification_service.show_toast(msg)

    def acquisition_finished(self, beams=()) -> None:
        """Imaging has finished, update the viewer and re-enable interactions"""
        if self.ib_image is not None:
            self._on_acquire(self.ib_image)
        if self.eb_image is not None:
            self._on_acquire(self.eb_image)
        controller = self._view_controller()
        if controller is not None:
            controller.acquisition_done(beams)
        self._toggle_interactions(True)
        self.is_acquiring = False

    def acquire_sem_image(self) -> None:
        """Acquire an SEM image with the current settings"""
        self.start_acquisition(both=False, beam_type=BeamType.ELECTRON)

    def acquire_fib_image(self) -> None:
        """Acquire an FIB image with the current settings"""
        self.start_acquisition(both=False, beam_type=BeamType.ION)

    def acquire_reference_images(self) -> None:
        """Acquire both SEM and FIB images with the current settings."""
        self.start_acquisition(both=True)

    def start_acquisition(
        self, both: bool = False, beam_type: Optional[BeamType] = None
    ) -> None:
        """Start the image acquisition process"""
        self.is_acquiring = True
        self._toggle_interactions(enable=False, imaging=True)

        self.image_settings = self._get_image_settings_from_ui()
        if beam_type is not None:
            self.image_settings.beam_type = beam_type

        try:
            filename = self.image_settings.filename
            if self.checkBox_save_with_selected_item.isChecked():
                self.image_settings.filename = f"ref_{filename}"
        except Exception as e:
            logger.error(f"Error getting the selected item for image saving: {e}")

        ts = utils.current_timestamp(TIME_FILE)
        self.image_settings.filename = f"{self.image_settings.filename}-{ts}"

        # The views' chips: a frame is on its way to each of these.
        beams = (
            [BeamType.ELECTRON, BeamType.ION]
            if both
            else [self.image_settings.beam_type]
        )
        controller = self._view_controller()
        if controller is not None:
            controller.views_acquiring(beams)

        worker = self.acquisition_worker(self.image_settings, both=both)
        # A bound method, not a lambda: PyQt drops the connection when this
        # widget is deleted, so a late ``finished`` can't call into a dead one.
        self._acquiring_beams = beams
        worker.finished.connect(self._acquisition_worker_finished)
        worker.start(control=control_of(self.microscope), action="acquire images")

    def _acquisition_worker_finished(self) -> None:
        self.acquisition_finished(self._acquiring_beams)

    @thread_worker
    def acquisition_worker(self, image_settings: ImageSettings, both: bool = False):
        """Threaded image acquisition worker"""

        msg = "Acquiring Both Images..." if both else "Acquiring Image..."
        self.acquisition_progress_signal.emit({"msg": msg})

        if both:
            self.eb_image, self.ib_image = acquire.take_reference_images(
                self.microscope, image_settings
            )
        else:
            image = acquire.acquire_image(self.microscope, image_settings)
            if image_settings.beam_type is BeamType.ELECTRON:
                self.eb_image = image
            if image_settings.beam_type is BeamType.ION:
                self.ib_image = image

        self.acquisition_progress_signal.emit({"finished": True})

        logger.debug(
            {
                "msg": "acquisition_worker",
                "image_settings": self.image_settings.to_dict(),
            }
        )

    def closeEvent(self, event: QEvent):
        self._teardown_connections()
        event.accept()

    def _teardown_connections(self) -> None:
        """Drop this widget's subscriptions to the app-lifetime quad-view controller and
        canvases. Idempotent, and called from ``closeEvent`` AND the host's disconnect path —
        ``deleteLater`` fires neither ``closeEvent`` nor ``close``, so without this a scroll
        or overlay edit after a reconnect would drive the dead widget's slot on the still-live
        controller, and PyQt aborts the process on an exception in a slot."""
        if self._overlay_edited_wired:
            controller = self._view_controller()
            if controller is not None:
                try:
                    controller.overlay_edited.disconnect(
                        self._on_controller_overlay_edited
                    )
                except (TypeError, RuntimeError):
                    pass
            self._overlay_edited_wired = False

        # WD Shift+scroll: disconnect from the (persistent) canvases and cancel any pending
        # debounced move so it can't fire on a torn-down beam-settings widget.
        for canvas, signal, slot in getattr(self, "_wd_scroll_connections", []):
            try:
                signal.disconnect(slot)
                canvas.set_drag_modifiers(())
            except (TypeError, RuntimeError):
                pass
        self._wd_scroll_connections = []
        for beam_widget in (
            self.dual_beam_widget.sem_widget,
            self.dual_beam_widget.fib_widget,
        ):
            try:
                beam_widget.beam_settings_widget._execute_wd_wheel_move.cancel()
                beam_widget.beam_settings_widget._drag_timer.stop()
            except Exception:
                pass

        for signal, slot in self._beam_connections:
            try:
                signal.disconnect(slot)
            except (TypeError, RuntimeError):
                pass
        self._beam_connections = []

        # View <-> beam-radio sync: drop both directions (controller is persistent).
        for signal, slot in getattr(self, "_view_sync_connections", []):
            try:
                signal.disconnect(slot)
            except (TypeError, RuntimeError):
                pass
        self._view_sync_connections = []

    def clear_alignment_area(self):
        """Hide the alignment area, keeping its value.

        The window reads ``get_alignment_area()`` as it hides the overlay
        (deciding an ``alignment_area`` proposal), so the rect has to
        survive being hidden — the model keeps its value while the overlay comes off.
        """
        controller = self._view_controller()
        if controller is not None:
            controller.set_alignment_edit(BeamType.ION, None, editing=False)

    def toggle_alignment_area(
        self, reduced_area: FibsemRectangle, editable: bool = True
    ):
        """Display the editable alignment area on the FIB canvas."""
        controller = self._view_controller()
        if controller is not None:
            self._ensure_overlay_edited_wiring(controller)
            # editing wins over the milling read-only display + owns FIB input
            controller.set_alignment_edit(BeamType.ION, reduced_area, editing=editable)

    def _ensure_overlay_edited_wiring(self, controller) -> None:
        """Subscribe (once) to the controller's overlay-edit signal so a user drag of the
        alignment area drives the existing validation/workflow path unchanged."""
        if self._overlay_edited_wired:
            return
        controller.overlay_edited.connect(self._on_controller_overlay_edited)
        self.alignment_area_updated.connect(self._on_alignment_area_updated)
        self._overlay_edited_wired = True

    def _on_controller_overlay_edited(self, beam, overlay_id, value) -> None:
        """Route a committed alignment-area edit into the existing signal/workflow.

        The authoritative value lives in the model (``controller.alignment_area``); this
        just drives validation, so it forwards the edit without caching it."""
        if overlay_id == "alignment":
            self.alignment_area_updated.emit(value)

    def _on_alignment_area_updated(self, reduced_area: FibsemRectangle):
        """Say on the prompt bar whether the edited alignment area can be
        confirmed."""
        if self._revise_prompt is None:
            return
        is_valid = reduced_area.is_valid_reduced_area
        msg = "Edit Alignment Area. Press Continue when done."
        if not is_valid:
            msg = "Invalid Alignment Area. Please adjust inside FIB Image."
        self._revise_prompt(msg, is_valid)

    def get_alignment_area(self) -> Optional[FibsemRectangle]:
        """Get the alignment area from the scene model."""
        controller = self._view_controller()
        if controller is not None:
            return controller.alignment_area(BeamType.ION)
        return None
