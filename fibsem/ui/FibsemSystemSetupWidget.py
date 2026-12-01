import logging
import os
import threading
from typing import Callable, Optional

from qtpy import QtCore, QtWidgets
from qtpy.QtCore import Signal

from fibsem import config as cfg
from fibsem import guided_setup, utils
from fibsem.applications.session import CONNECTED_STEP, AppSession
from fibsem.microscope import FibsemMicroscope
from fibsem.structures.settings import ImageSettings
from fibsem.structures.system import MicroscopeSettings
from fibsem.theme import tokens
from fibsem.theme.tokens import (
    BORDER_COLOR,
    NEUTRAL_500,
    PANEL_COLOR,
    PRIMARY_COLOR,
    WHITE_ICON_COLOR,
)
from fibsem.ui import notification_service, stylesheets
from fibsem.ui.icon import fibsem_icon
from fibsem.ui.qt.threading import FunctionWorker
from fibsem.ui.utils import message_box_ui, open_existing_file_dialog
from fibsem.ui.widgets.custom_widgets import (
    ValueComboBox,
)
from fibsem.ui.widgets.microscope_configuration_window import (
    MicroscopeConfigurationWindow,
)
from fibsem.workflows.changed import MICROSCOPE

logger = logging.getLogger(__name__)

# What connecting did beyond connecting (`utils.setup_session`'s `connect_actions`),
# said in the connect message.
DID = {"beams_on": "turned the beams on", "defaults": "applied its defaults"}
FAILED = {
    "beams_on": "the beams could not be turned on",
    "defaults": "its defaults could not be applied",
}


class FibsemSystemSetupWidget(QtWidgets.QWidget):
    """Connect and disconnect the session's microscope, and show which.

    The connection is the session's (``AppSession.connect``): this widget asks
    for it and follows ``session.changed``, whoever connected, the window or
    the App Server."""

    connected_signal = Signal()
    disconnected_signal = Signal()
    # The session's `changed`, carried to the GUI thread.
    _session_changed = Signal(str)
    # A connect step, from the worker thread; heard on the GUI thread.
    _connect_step = Signal(str)
    # A connect ended, connected or not; the tabs are built by then.
    connect_finished = Signal()

    def __init__(
        self,
        session: Optional[AppSession] = None,
        parent: Optional[QtWidgets.QWidget] = None,
    ):
        super().__init__(parent=parent)

        self.session = session if session is not None else AppSession()
        # The selected configuration, read before connecting.
        self._configuration: Optional[MicroscopeSettings] = None
        # Why the last attempt failed, or None if the last thing that happened was not
        # a failure. Held rather than only toasted: a toast is gone in five seconds,
        # and the reason a connection failed is exactly what the status card should
        # keep showing until the next attempt.
        self._last_connection_error: Optional[str] = None

        self.pushButton_connect_to_microscope = QtWidgets.QPushButton(
            "Connect to Microscope"
        )
        self.comboBox_configuration = ValueComboBox()
        self.comboBox_configuration.setToolTip(
            "The configuration to connect with. Disconnect to change it."
        )
        # What the selected file says it connects to, read before connecting, so a
        # wrong configuration shows before Connect rather than after.
        self.label_configuration_info = QtWidgets.QLabel("")
        self.label_configuration_info.setWordWrap(True)
        self.label_configuration_info.setStyleSheet(
            f"color: {NEUTRAL_500}; font-size: 10px; background: transparent;"
        )

        # Adding a configuration, and opening the one in use.
        self.toolButton_configuration = QtWidgets.QToolButton()
        self.toolButton_configuration.setToolTip("Configurations")
        self.toolButton_configuration.setPopupMode(
            QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup
        )
        self.toolButton_configuration.setStyleSheet(
            "QToolButton::menu-indicator { image: none; width: 0px; }"
        )
        menu = QtWidgets.QMenu(self.toolButton_configuration)
        self.action_add_configuration = menu.addAction("Add Configuration…")
        self.action_edit_configuration = menu.addAction("Edit Configuration…")
        self.toolButton_configuration.setMenu(menu)
        # The whole configuration, by kind, with the defaults editor as one tab. Built
        # when opened so it shows the live session.
        self.configurationWindow: Optional[MicroscopeConfigurationWindow] = None
        # Where the defaults' "Read from Acquire Tab" reads: the application's
        # acquire tab, once it has one.
        self._current_imaging: Optional[Callable[[], ImageSettings]] = None

        self._frame_status = self._create_connection_status_card()

        picker = QtWidgets.QHBoxLayout()
        picker.addWidget(self.comboBox_configuration, 1)
        picker.addWidget(self.toolButton_configuration)

        # No panel header: the tab already names this, and it is the only section.
        # The first-run offer sits above the configuration it is offering to create.
        self._frame_first_run = self._create_first_run_callout()
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self._frame_first_run)
        layout.addLayout(picker)
        layout.addWidget(self.label_configuration_info)
        layout.addWidget(self.pushButton_connect_to_microscope)
        layout.addWidget(self._frame_status)
        layout.addStretch()

        self._shown_connected: Optional[bool] = None
        # The connect under way, and how to stop it between steps.
        self._connect_worker: Optional[FunctionWorker] = None
        self._cancel = threading.Event()
        self._connect_step.connect(self._show_connecting)
        self.setup_connections()
        self._session_changed.connect(self._on_session_changed)
        self.session.changed.connect(self._hear_session)
        self.update_ui()
        self.refresh_first_run_offer()

    @property
    def microscope(self) -> Optional[FibsemMicroscope]:
        return self.session.microscope

    @microscope.setter
    def microscope(self, microscope: Optional[FibsemMicroscope]) -> None:
        self.session.microscope = microscope

    @property
    def settings(self) -> Optional[MicroscopeSettings]:
        """The connected microscope's settings, or the selected configuration's
        while none is connected."""
        if self.session.microscope is not None:
            return self.session.settings
        return self._configuration

    @settings.setter
    def settings(self, settings: Optional[MicroscopeSettings]) -> None:
        self._configuration = settings

    def _hear_session(self, what: str, *_: object) -> None:
        if what == MICROSCOPE:
            self._session_changed.emit(what)

    def _on_session_changed(self, what: str) -> None:
        self.update_ui()

    def _create_first_run_callout(self) -> QtWidgets.QFrame:
        """The offer to run the guided setup, shown only on a fresh install.

        Tinted rather than coloured, with an outline button: this is an offer, not a
        warning, and the tab it appears on is one people open every session. It is
        dismissible for the same reason -- someone who intends to configure by hand
        should be able to say so once.
        """
        frame = QtWidgets.QFrame()
        frame.setObjectName("frame_first_run")
        frame.setStyleSheet(f"""
            QFrame#frame_first_run {{
                background-color: rgba(0, 122, 204, 0.12);
                border: 1px solid {PRIMARY_COLOR};
                border-radius: 6px;
            }}
        """)

        layout = QtWidgets.QHBoxLayout(frame)
        layout.setContentsMargins(12, 10, 8, 10)
        layout.setSpacing(10)

        icon = QtWidgets.QLabel()
        icon.setStyleSheet("background: transparent; border: none;")
        icon.setFixedSize(20, 20)
        icon.setPixmap(fibsem_icon("mdi:auto-fix", color=PRIMARY_COLOR).pixmap(20, 20))
        layout.addWidget(icon, 0, QtCore.Qt.AlignmentFlag.AlignTop)

        text = QtWidgets.QVBoxLayout()
        text.setSpacing(2)
        title = QtWidgets.QLabel("First time here?")
        title.setStyleSheet(
            f"background: transparent; border: none; color: {PRIMARY_COLOR};"
            " font-weight: bold; font-size: 11px;"
        )
        subtitle = QtWidgets.QLabel(
            "A guided walkthrough that configures fibsemOS to work with your microscope."
        )
        subtitle.setWordWrap(True)
        subtitle.setStyleSheet(
            f"background: transparent; border: none; color: {NEUTRAL_500}; font-size: 10px;"
        )
        text.addWidget(title)
        text.addWidget(subtitle)
        layout.addLayout(text, 1)

        self._button_run_wizard = QtWidgets.QPushButton("Start Guided Setup")
        self._button_run_wizard.setStyleSheet(f"""
            QPushButton {{
                background-color: transparent;
                color: {PRIMARY_COLOR};
                border: 1px solid {PRIMARY_COLOR};
                border-radius: 4px;
                padding: 5px 12px;
                font-size: 11px;
                font-weight: bold;
            }}
            QPushButton:hover {{ background-color: rgba(0, 122, 204, 0.20); }}
        """)
        self._button_run_wizard.clicked.connect(self.run_guided_setup)
        layout.addWidget(
            self._button_run_wizard, 0, QtCore.Qt.AlignmentFlag.AlignVCenter
        )

        self._button_dismiss_first_run = QtWidgets.QToolButton()
        self._button_dismiss_first_run.setIcon(
            fibsem_icon("mdi:close", color=NEUTRAL_500)
        )
        self._button_dismiss_first_run.setToolTip("Do not offer this again")
        self._button_dismiss_first_run.setAutoRaise(True)
        self._button_dismiss_first_run.setStyleSheet(
            "border: none; background: transparent;"
        )
        self._button_dismiss_first_run.clicked.connect(self._dismiss_first_run)
        layout.addWidget(
            self._button_dismiss_first_run, 0, QtCore.Qt.AlignmentFlag.AlignTop
        )

        # Hidden until refresh_first_run_offer decides otherwise, which cannot happen
        # here -- it reads self._frame_first_run, and that is what this returns.
        frame.setVisible(False)
        return frame

    def refresh_first_run_offer(self) -> None:
        """Show the offer when nothing is configured yet and it has not been dismissed.

        Two separate conditions on purpose: inferring dismissal from the same file
        whose absence means "fresh install" would make recording a dismissal look
        like an undo of it.
        """
        self._frame_first_run.setVisible(
            not guided_setup.is_offer_dismissed() and guided_setup.is_first_run()
        )

    def _dismiss_first_run(self) -> None:
        """Hide the offer, and record that it was declined."""
        self._frame_first_run.setVisible(False)
        guided_setup.dismiss_first_run()

    def run_guided_setup(self) -> Optional[str]:
        """Open the wizard, and select whatever it saved.

        The live microscope is handed over so the wizard can read the stage without
        opening a second client against the same instrument.
        """
        from fibsem.ui.widgets.guided_setup_dialog import open_guided_setup

        name = open_guided_setup(parent=self, microscope=self.microscope)
        if name is None:
            # Backing out is not declining. The offer stays where it was, so someone
            # who cancelled to go and read the instrument's address can pick it up
            # again without hunting through the menus.
            return None
        # Finishing writes the preferences file that is_first_run reads, so this only
        # brings the change forward to now rather than to the next start.
        self._frame_first_run.setVisible(False)

        combo = self.comboBox_configuration
        combo.blockSignals(True)
        index = combo.findText(name)
        if index == -1:
            combo.addItem(name)
            index = combo.count() - 1
        combo.setCurrentIndex(index)
        combo.blockSignals(False)
        self.load_configuration(name)
        self._show_configuration_info()
        notification_service.show_toast(f"Configuration {name} is ready.", "info")
        return name

    def _create_connection_status_card(self) -> QtWidgets.QFrame:
        frame = QtWidgets.QFrame()
        frame.setObjectName("frame_connection_status")
        frame.setStyleSheet(f"""
            QFrame#frame_connection_status {{
                background-color: {PANEL_COLOR};
                border-radius: 6px;
                border: 1px solid {BORDER_COLOR};
            }}
        """)

        layout = QtWidgets.QHBoxLayout(frame)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        self._label_status_icon = QtWidgets.QLabel()
        self._label_status_icon.setStyleSheet("background: transparent; border: none;")
        self._label_status_icon.setFixedSize(20, 20)
        layout.addWidget(self._label_status_icon)

        text_layout = QtWidgets.QVBoxLayout()
        text_layout.setSpacing(2)

        self._label_status_title = QtWidgets.QLabel("Microscope Connected")
        self._label_status_title.setStyleSheet(
            f"background-color: transparent; color: {WHITE_ICON_COLOR}; font-weight: bold; font-size: 11px; border: none;"
        )

        self._label_status_subtitle = QtWidgets.QLabel("")
        # Wrapped, because this now carries the reason a connection failed -- a full
        # sentence from the backend rather than a two-word status.
        self._label_status_subtitle.setWordWrap(True)
        self._label_status_subtitle.setStyleSheet(
            f"background-color: transparent; color: {NEUTRAL_500}; font-size: 10px; border: none;"
        )

        text_layout.addWidget(self._label_status_title)
        text_layout.addWidget(self._label_status_subtitle)
        # The text takes the free width, so a short status is not wrapped narrow.
        layout.addLayout(text_layout, 1)

        self._button_disconnect = QtWidgets.QPushButton("Disconnect")
        self._button_disconnect.setStyleSheet(f"""
            QPushButton {{
                background-color: transparent;
                color: {NEUTRAL_500};
                border: 1px solid {BORDER_COLOR};
                border-radius: 3px;
                padding: 3px 8px;
                font-size: 10px;
            }}
            QPushButton:hover {{
                color: #f44336;
                border-color: #f44336;
            }}
        """)
        self._button_disconnect.clicked.connect(self.connect_to_microscope)
        layout.addWidget(self._button_disconnect)

        # Shown only while connecting.
        self._button_cancel_connect = QtWidgets.QPushButton("Cancel")
        self._button_cancel_connect.setStyleSheet(self._button_disconnect.styleSheet())
        self._button_cancel_connect.setToolTip(
            "Stop connecting. A step already under way finishes first."
        )
        self._button_cancel_connect.clicked.connect(self.cancel_connect)
        self._button_cancel_connect.setVisible(False)
        layout.addWidget(self._button_cancel_connect)

        return frame

    def setup_connections(self):

        self.pushButton_connect_to_microscope.clicked.connect(
            self.connect_to_microscope
        )

        self.comboBox_configuration.addItems(cfg.USER_CONFIGURATIONS.keys())
        self.comboBox_configuration.setCurrentText(cfg.DEFAULT_CONFIGURATION_NAME)
        self.comboBox_configuration.currentTextChanged.connect(
            lambda: self.load_configuration(None)
        )
        self.comboBox_configuration.currentTextChanged.connect(
            self._show_configuration_info
        )
        self._show_configuration_info()
        self.action_add_configuration.triggered.connect(
            self.import_configuration_from_file
        )
        self.action_edit_configuration.triggered.connect(self.open_configuration)
        self.toolButton_configuration.setIcon(
            fibsem_icon("mdi:cog-outline", color=NEUTRAL_500)
        )

    def _show_configuration_info(self, *_) -> None:
        """What the selected file connects to. Read quietly: nothing is loaded, and a
        file that cannot be read says so here rather than in a toast."""
        name = self.comboBox_configuration.currentText()
        configuration = cfg.USER_CONFIGURATIONS.get(name)
        path = configuration.get("path") if configuration else None
        # The picker already names the file (by its stem); the full path is here for
        # telling apart two files that share one.
        self.label_configuration_info.setToolTip(str(path or ""))
        if not path:
            self.label_configuration_info.setText("")
            return
        try:
            info = (utils.load_yaml(path) or {}).get("info") or {}
        except Exception as e:  # a slot: nothing may reach Qt
            logger.debug(f"Could not read configuration {path}: {e}")
            self.label_configuration_info.setText("This file could not be read.")
            return
        parts = [
            str(info.get("manufacturer") or ""),
            str(info.get("ip_address") or ""),
        ]
        self.label_configuration_info.setText("  ·  ".join(p for p in parts if p))

    def load_configuration(
        self, configuration_name: Optional[str] = None
    ) -> Optional[str]:
        if configuration_name is None:
            configuration_name = self.comboBox_configuration.currentText()

        # this runs as a currentTextChanged slot, where an exception is fatal rather
        # than merely logged, so an unregistered name or an unreadable file has to
        # report itself instead of raising.
        configuration = cfg.USER_CONFIGURATIONS.get(configuration_name)
        configuration_path = configuration.get("path") if configuration else None

        if configuration_path is None:
            notification_service.show_toast(
                f"Configuration {configuration_name} not found.", "error"
            )
            return None

        try:
            self.settings = utils.load_microscope_configuration(configuration_path)
        except Exception as e:
            logger.warning(
                f"Unable to load configuration {configuration_name} from {configuration_path}: {e}"
            )
            notification_service.show_toast(
                f"Unable to load configuration {configuration_name}: {e}", "error"
            )
            return None

        # An open window on the file that was selected is about another file now.
        window = self.configurationWindow
        if window is not None and window.offline:
            self._drop_configuration_window()
        self.action_edit_configuration.setEnabled(True)

        # print, not log: logging is configured when the microscope connects
        info = self.settings.to_dict()["info"]
        print(
            f"Configuration {info.get('name')}: {info.get('manufacturer')} "
            f"{info.get('model')} at {info.get('ip_address')}, fibsem "
            f"{info.get('fibsem_version')} ({info.get('fibsem_revision')})"
        )

        return configuration_path

    def import_configuration_from_file(self):

        path = open_existing_file_dialog(
            msg="Select microscope configuration file",
            path=cfg.CONFIG_PATH,
            _filter="YAML (*.yaml *.yml)",
            parent=self,
        )

        if path == "":
            notification_service.show_toast(
                "No file selected. Configuration not loaded.", "error"
            )
            return

        # register the configuration. this is unconditional: registering is what makes a
        # configuration selectable, so skipping it left the combo box holding a name that
        # resolved to nothing, and selecting it took the app down.
        known_names = set(cfg.USER_CONFIGURATIONS)
        configuration_name = cfg.register_configuration(path=path)

        # set default configuration. only worth asking for a configuration we hadn't
        # already seen; re-importing a known one shouldn't re-prompt.
        if configuration_name not in known_names:
            msg = "Would you like to make this the default configuration?"
            ret = message_box_ui(
                text=msg, title="Set default configuration?", parent=self
            )

            if ret:
                cfg.set_default_configuration(configuration_name=configuration_name)

        # add configuration to combobox, reusing the entry if it is already listed.
        # select it quietly and load once: setCurrentIndex stays silent when the entry is
        # already current, so leaving the load to the signal would skip it on re-import.
        combo = self.comboBox_configuration
        combo.blockSignals(True)
        index = combo.findText(configuration_name)
        if index == -1:
            combo.addItem(configuration_name)
            index = combo.count() - 1
        combo.setCurrentIndex(index)
        combo.blockSignals(False)

        self.load_configuration(configuration_name)
        self._show_configuration_info()

    def connect_to_microscope(self) -> Optional[FunctionWorker]:
        """Connect, or disconnect when connected. The connect runs on a worker
        thread, which is returned (None when no connect started); it is refused
        while one is already under way."""
        if self.is_connecting:
            return None

        if bool(self.microscope):
            # The session lets go of the microscope even when its client will not
            # close: holding one that could not be closed would leave the tab
            # offering to disconnect something it can no longer reach. Refused
            # only while a run is on.
            try:
                error = self.session.disconnect()
            except RuntimeError as e:
                notification_service.show_toast(str(e), "warning")
                return
            if error is not None:
                # Phrased as one outcome, not two: the tab does drop to
                # disconnected, so "Disconnect failed" beside it would read as a
                # contradiction.
                notification_service.show_toast(
                    f"Disconnected, but the client did not close cleanly: {error}",
                    "error",
                )
            self.update_ui()
            return None

        # Cleared before the attempt, so a retry never shows the previous reason
        # beside a connection that is still being made.
        self._last_connection_error = None
        notification_service.show_toast("Connecting to microscope...", "info")

        configuration_path = self.load_configuration(None)

        if configuration_path is None:
            notification_service.show_toast("Configuration not selected.", "error")
            self.update_ui()
            return None

        # Off the GUI thread: a ThermoFisher column turning on can take a while,
        # and the window should keep painting. The session holds nothing until
        # the connect is done, so nothing can be started against a half-made one.
        self._cancel = threading.Event()
        worker = self._connect_worker = FunctionWorker(
            self.session.connect_unless_cancelled,
            configuration_path,
            progress=self._connect_step.emit,
            cancel=self._cancel,
        )
        worker.returned.connect(self._on_connected)
        worker.errored.connect(self._on_connect_failed)
        worker.finished.connect(self._on_connect_finished)
        self._show_connecting(
            f"Connecting with {os.path.basename(configuration_path)}…"
        )
        worker.start()
        return worker

    @property
    def is_connecting(self) -> bool:
        return self._connect_worker is not None

    def cancel_connect(self) -> None:
        """Give the tab back now. The step under way (a vendor connect cannot be
        interrupted) finishes in the background, and what it connected is let
        go; Connect comes back once it has."""
        if self._connect_worker is None or self._cancel.is_set():
            return
        self._cancel.set()
        self._button_cancel_connect.setVisible(False)
        self.comboBox_configuration.setEnabled(True)
        self.action_add_configuration.setEnabled(True)
        self.pushButton_connect_to_microscope.setText("Connect to Microscope")
        self.pushButton_connect_to_microscope.setEnabled(False)
        self._label_status_icon.setPixmap(
            fibsem_icon("mdi:close-circle", color="#f44336").pixmap(20, 20)
        )
        self._label_status_title.setText("Cancelled")
        self._label_status_subtitle.setText("Letting go of the step still under way…")

    def _on_connected(self, instrument: object) -> None:
        if instrument is None or self._cancel.is_set():
            if instrument is not None:  # finished after its last check
                self.session.disconnect()
            notification_service.show_toast("Connecting was cancelled.", "info")
            return
        msg = f"Connected to microscope at {self.microscope.system.info.ip_address}"
        logger.info(msg)
        actions = getattr(self.microscope, "connect_actions", None) or {}
        done = [DID[k] for k, ok in actions.items() if ok and k in DID]
        failed = [FAILED[k] for k, ok in actions.items() if not ok and k in FAILED]
        if done:
            msg = f"{msg}, and {' and '.join(done)}"
        if failed:
            notification_service.show_toast(
                f"{msg}, but {' and '.join(failed)}. See the log.", "warning"
            )
        else:
            notification_service.show_toast(msg, "info")

    def _on_connect_failed(self, error: Exception) -> None:
        # Reported, not raised: failing to connect is an ordinary outcome -- the
        # vendor API may not be installed, the instrument may be off, the address
        # may belong to a different bay. Broad on purpose: the backends raise
        # whatever their own SDK raises.
        if isinstance(error, utils.ConnectCancelled):
            notification_service.show_toast("Connecting was cancelled.", "info")
            return
        self._last_connection_error = str(error)
        logger.error(f"Could not connect to the microscope: {error}")
        notification_service.show_toast(f"Could not connect: {error}", "error")

    def _on_connect_finished(self) -> None:
        self._connect_worker = None
        self._button_cancel_connect.setVisible(False)
        self.update_ui()
        self.connect_finished.emit()

    def _show_connecting(self, step: str) -> None:
        """Say which step connecting is on, with Cancel beside it."""
        if not self.is_connecting or self._cancel.is_set():
            return
        self.pushButton_connect_to_microscope.setEnabled(False)
        self.pushButton_connect_to_microscope.setText("Connecting…")
        self.comboBox_configuration.setEnabled(False)
        self.action_add_configuration.setEnabled(False)
        self._button_disconnect.setVisible(False)
        # Past cancelling once connected; the tabs are built next.
        self._button_cancel_connect.setVisible(step != CONNECTED_STEP)
        self._button_cancel_connect.setEnabled(True)
        self._label_status_icon.setPixmap(
            fibsem_icon("mdi:progress-clock", color=NEUTRAL_500).pixmap(20, 20)
        )
        self._label_status_title.setText("Connecting")
        self._label_status_subtitle.setText(step)
        if step == CONNECTED_STEP:
            # Painted now: the tabs are built next, on this thread, before
            # Qt would get round to it, and a Cancel left on screen meanwhile
            # looks like one that does not answer.
            self.repaint()

    def set_current_imaging(
        self, provider: Optional[Callable[[], ImageSettings]]
    ) -> None:
        """The acquire tab's settings, for the defaults' "Read from Acquire Tab"."""
        self._current_imaging = provider
        if self.configurationWindow is not None:
            self.configurationWindow.defaults.set_current_imaging(provider)

    def _selected_configuration_path(self) -> Optional[str]:
        configuration = cfg.USER_CONFIGURATIONS.get(
            self.comboBox_configuration.currentText()
        )
        return configuration.get("path") if configuration else None

    def open_configuration(self) -> None:
        """The configuration window: the connected microscope's, or, not connected,
        the selected configuration file's, to edit its defaults."""
        path = self._selected_configuration_path()
        if self.microscope is None and (self._configuration is None or not path):
            return
        window = self.configurationWindow
        if window is not None and window.isVisible():
            # Shown again rather than rebuilt: it may hold unsaved defaults.
            window.raise_()
            window.activateWindow()
            return
        self._drop_configuration_window()
        if self.microscope is None:
            self.configurationWindow = MicroscopeConfigurationWindow(
                None,
                parent=self,
                settings=self._configuration,
                configuration_path=path,
            )
        else:
            self.configurationWindow = MicroscopeConfigurationWindow(
                self.microscope,
                parent=self,
                image_settings=getattr(self.settings, "image", None),
                current_imaging=self._current_imaging,
            )
        self.configurationWindow.show()
        self.configurationWindow.raise_()
        self.configurationWindow.activateWindow()

    def _drop_configuration_window(self) -> None:
        window, self.configurationWindow = self.configurationWindow, None
        if window is not None:
            window.close_without_asking()
            window.deleteLater()

    def update_ui(self):

        if self.is_connecting:
            return  # the connecting card stays until the connect is done
        is_microscope_connected = bool(self.microscope)
        # The window builds or drops its tabs on these: once per change, though
        # the tab redraws on every connect step and session change.
        changed = is_microscope_connected != self._shown_connected
        self._shown_connected = is_microscope_connected
        # Locked while connected: the session runs on the file it was started from,
        # and picking or adding another would show one it is not using.
        self.comboBox_configuration.setEnabled(not is_microscope_connected)
        self.action_add_configuration.setEnabled(not is_microscope_connected)
        self.action_edit_configuration.setEnabled(
            is_microscope_connected or self._configuration is not None
        )
        # A window shows either the session or the file: the other one closes when
        # the microscope connects or goes away.
        window = self.configurationWindow
        if window is not None and window.offline == is_microscope_connected:
            self._drop_configuration_window()

        if is_microscope_connected:
            self.pushButton_connect_to_microscope.setVisible(False)
            if changed:
                self.connected_signal.emit()

            info = self.microscope.system.info
            self._label_status_icon.setPixmap(
                fibsem_icon("mdi:check-circle", color=tokens.GREEN_COLOR).pixmap(20, 20)
            )
            self._label_status_title.setText("Microscope Connected")
            self._label_status_subtitle.setText(
                f"Connected to {info.manufacturer}-{info.model} at {info.ip_address}"
            )
            self._button_disconnect.setVisible(True)

        else:
            self.pushButton_connect_to_microscope.setVisible(True)
            self.pushButton_connect_to_microscope.setText("Connect to Microscope")
            self.pushButton_connect_to_microscope.setEnabled(True)
            self.pushButton_connect_to_microscope.setStyleSheet(
                stylesheets.PRIMARY_BUTTON_STYLESHEET
            )
            if changed:
                self.disconnected_signal.emit()

            # "Not connected" and "tried and failed" are different states, and the
            # difference is exactly what someone needs. The card says which, and it is
            # on screen regardless of whether toasts are enabled.
            failed = self._last_connection_error is not None
            self._label_status_icon.setPixmap(
                fibsem_icon(
                    "mdi:alert-circle" if failed else "mdi:close-circle",
                    color="#f44336",
                ).pixmap(20, 20)
            )
            self._label_status_title.setText(
                "Connection Failed" if failed else "Not Connected"
            )
            self._label_status_subtitle.setText(
                self._last_connection_error or "No microscope connected"
            )
            self._button_disconnect.setVisible(False)
