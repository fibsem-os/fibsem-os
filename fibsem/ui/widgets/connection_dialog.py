"""Connect to a microscope from a dialog, rather than from a tab.

Connecting is the first thing every session does, and until now the only way to do
it was the Connection tab -- the leftmost tab of the microscope panel, a gate
sitting in a bar that otherwise means "the instrument needs you here now". A
developer flag exists purely to skip it (``--quickstart`` connects "instead of
waiting for the Connection tab"), and no menu offered the action at all.

This dialog is the other door. It is deliberately dismissable: preferences, a
protocol or the logs are all reasons to open the application without hardware, and
a modal that cannot be closed turns those into a reason not to open it at all.
"""

from __future__ import annotations

import logging
import threading
from typing import Optional, Tuple

from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import (
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from fibsem import config as cfg
from fibsem import guided_setup, utils
from fibsem.microscope import FibsemMicroscope
from fibsem.structures.system import MicroscopeSettings
from fibsem.theme.tokens import (
    BORDER_COLOR,
    ERROR_COLOR,
    OK_COLOR,
    PANEL_COLOR,
    PRIMARY_COLOR,
    SURFACE_COLOR,
    TEXT_MUTED_COLOR,
    TEXT_STRONG_COLOR,
)
from fibsem.ui.icon import fibsem_icon
from fibsem.ui.qt.threading import FunctionWorker
from fibsem.ui.stylesheets import PRIMARY_BUTTON_STYLESHEET, SECONDARY_BUTTON_STYLESHEET
from fibsem.ui.utils import message_box_ui, open_existing_file_dialog
from fibsem.workflows.session import (
    CONNECTED_STEP,
    AppSession,
    devices_configuration,
)

logger = logging.getLogger(__name__)

DIALOG_WIDTH = 400


class ConnectionDialog(QDialog):
    """Pick a configuration, see what it points at, and connect the session to it.

    Connecting and disconnecting are the session's (``AppSession.connect``); on
    success the dialog accepts. On failure it stays open carrying the reason,
    because the alternative is closing onto an application that cannot do
    anything.
    """

    # A connect step, from the worker thread; heard on the GUI thread.
    _connect_step = Signal(str)

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        session: Optional[AppSession] = None,
    ) -> None:
        """
        Args:
            session: the app's session, connected or not. The dialog is reached
                from the header chip as well as from an empty start, and changing
                the connection is most of what it is for once something is
                connected. Disconnecting is refused while a run is on.
        """
        super().__init__(parent)
        # The window bar already says what the dialog is; the heading inside says
        # what to do in it, and neither repeats the other.
        self.setWindowTitle("Connect to Microscope")
        self.setModal(True)
        self.setMinimumWidth(DIALOG_WIDTH)

        self.session = session if session is not None else AppSession()
        # Whether this dialog connected or disconnected: tells "closed without
        # touching anything" from "disconnected".
        self.changed = False
        # The connect under way, and how to stop it between steps.
        self._connect_worker: Optional[FunctionWorker] = None
        self._cancel = threading.Event()
        self._connect_address = ""
        self._connect_step.connect(self._show_step)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        self.title_label = QLabel("Select Configuration")
        self.title_label.setStyleSheet(f"color: {TEXT_STRONG_COLOR}; font-size: 14px;")
        layout.addWidget(self.title_label)

        # Above the configuration row on purpose: on a fresh install there is no
        # configuration worth choosing yet, and the walkthrough is what makes one.
        layout.addWidget(self._build_first_run_offer())
        layout.addWidget(self._build_configuration_row())
        layout.addWidget(self._build_details_panel())

        # Empty until something goes wrong, and it stays visible afterwards so the
        # reason is still there while you change the configuration and retry.
        self.message_label = QLabel()
        self.message_label.setWordWrap(True)
        self.message_label.setVisible(False)
        layout.addWidget(self.message_label)

        layout.addLayout(self._build_buttons())

        self._populate_configurations()
        self._apply_connection_state()
        self.refresh_first_run_offer()

    # ── construction ────────────────────────────────────────────────────────

    def _build_first_run_offer(self) -> QFrame:
        """The guided-setup offer.

        Here because this dialog is what a fresh install reaches first; Tools >
        Guided Setup is not somewhere a first-time user thinks to look.
        """
        frame = QFrame()
        frame.setObjectName("frame_first_run")
        frame.setStyleSheet(f"""
            QFrame#frame_first_run {{
                background-color: {PANEL_COLOR};
                border-radius: 6px;
                border: 1px solid {PRIMARY_COLOR};
            }}
        """)
        frame_layout = QHBoxLayout(frame)
        frame_layout.setContentsMargins(12, 10, 8, 10)
        frame_layout.setSpacing(10)

        icon = QLabel()
        icon.setStyleSheet("background: transparent; border: none;")
        icon.setFixedSize(20, 20)
        icon.setPixmap(fibsem_icon("mdi:auto-fix", color=PRIMARY_COLOR).pixmap(20, 20))
        frame_layout.addWidget(icon, 0, Qt.AlignmentFlag.AlignTop)

        text = QVBoxLayout()
        text.setSpacing(2)
        title = QLabel("First time here?")
        title.setStyleSheet(
            f"background: transparent; border: none; color: {PRIMARY_COLOR}; "
            "font-weight: bold; font-size: 11px;"
        )
        subtitle = QLabel("Set up fibsemOS for your microscope, step by step.")
        subtitle.setWordWrap(True)
        subtitle.setStyleSheet(
            f"background: transparent; border: none; color: {TEXT_MUTED_COLOR}; "
            "font-size: 10px;"
        )
        text.addWidget(title)
        text.addWidget(subtitle)
        frame_layout.addLayout(text, 1)
        # Fixed at two lines: a wrapped label inside a row is laid out one line
        # tall before it wraps, which cut the second line off.
        subtitle.setMinimumHeight(2 * subtitle.fontMetrics().lineSpacing() + 2)

        self.guided_setup_button = QPushButton("Start Guided Setup")
        self.guided_setup_button.setStyleSheet(f"""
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
        self.guided_setup_button.clicked.connect(self.run_guided_setup)
        frame_layout.addWidget(
            self.guided_setup_button, 0, Qt.AlignmentFlag.AlignVCenter
        )

        self.dismiss_first_run_button = QToolButton()
        self.dismiss_first_run_button.setIcon(
            fibsem_icon("mdi:close", color=TEXT_MUTED_COLOR)
        )
        self.dismiss_first_run_button.setToolTip("Do not offer this again")
        self.dismiss_first_run_button.setAutoRaise(True)
        self.dismiss_first_run_button.setStyleSheet(
            "border: none; background: transparent;"
        )
        self.dismiss_first_run_button.clicked.connect(self._dismiss_first_run)
        frame_layout.addWidget(
            self.dismiss_first_run_button, 0, Qt.AlignmentFlag.AlignTop
        )

        self.first_run_frame = frame
        frame.setVisible(False)
        return frame

    def refresh_first_run_offer(self) -> None:
        """Show the offer when nothing is configured yet and it has not been dismissed.

        The same two conditions the Connection tab applied, and separate for the
        same reason: dismissal must not be inferred from the file whose absence
        means "fresh install".
        """
        self.first_run_frame.setVisible(
            not guided_setup.is_offer_dismissed() and guided_setup.is_first_run()
        )

    def _dismiss_first_run(self) -> None:
        """Hide the offer, and record that it was declined."""
        self.first_run_frame.setVisible(False)
        guided_setup.dismiss_first_run()

    def run_guided_setup(self) -> Optional[str]:
        """Open the wizard, then select whatever it saved.

        The live microscope is handed over so the wizard can read the stage without
        opening a second client against the same instrument.
        """
        from fibsem.ui.widgets.guided_setup_dialog import open_guided_setup

        name = open_guided_setup(parent=self, microscope=self.microscope)
        if name is None:
            # Backing out is not declining, so the offer stays where it was.
            return None

        # Finishing writes the file `is_first_run` reads, so the offer goes now
        # rather than at the next start -- and the new configuration is the one
        # this dialog should be pointing at.
        self._populate_configurations()
        self.configuration_combo.setCurrentText(name)
        self.refresh_first_run_offer()
        return name

    def _build_configuration_row(self) -> QWidget:
        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(6)

        # No "Configuration" label in front of it: the heading above already says
        # Select Configuration, and the combo box holds configuration names.
        self.configuration_combo = QComboBox()
        self.configuration_combo.currentTextChanged.connect(
            self._on_configuration_changed
        )
        row_layout.addWidget(self.configuration_combo, stretch=1)

        self.import_button = QToolButton()
        self.import_button.setIcon(fibsem_icon("mdi:plus", color=TEXT_MUTED_COLOR))
        self.import_button.setToolTip("Import a configuration file")
        self.import_button.clicked.connect(self._on_import_clicked)
        row_layout.addWidget(self.import_button)

        return row

    def _build_details_panel(self) -> QFrame:
        """What this configuration points at, before committing to it.

        The tab never said: it offered a name and a Connect button, so which
        instrument a name meant was something you learned by connecting to it.

        Laid out as the Connection tab's status card is -- framed panel, icon,
        bold line, muted line, and its green tick on a connection that succeeded --
        so this reads as part of the application rather than a second way of saying
        the same thing.
        """
        frame = QFrame()
        frame.setObjectName("frame_connection_details")
        frame.setStyleSheet(f"""
            QFrame#frame_connection_details {{
                background-color: {PANEL_COLOR};
                border-radius: 6px;
                border: 1px solid {BORDER_COLOR};
            }}
        """)

        frame_layout = QHBoxLayout(frame)
        frame_layout.setContentsMargins(12, 12, 12, 12)
        frame_layout.setSpacing(10)

        self.details_icon = QLabel()
        self.details_icon.setStyleSheet("border: none;")
        self.details_icon.setFixedSize(20, 20)
        frame_layout.addWidget(self.details_icon)

        text_layout = QVBoxLayout()
        text_layout.setSpacing(2)
        self.details_title = QLabel()
        self.details_title.setStyleSheet(
            f"background-color: transparent; color: {TEXT_STRONG_COLOR}; "
            "font-weight: bold; font-size: 11px; border: none;"
        )
        self.details_subtitle = QLabel()
        self.details_subtitle.setStyleSheet(
            f"background-color: transparent; color: {TEXT_MUTED_COLOR}; "
            "font-size: 10px; border: none;"
        )
        text_layout.addWidget(self.details_title)
        text_layout.addWidget(self.details_subtitle)
        frame_layout.addLayout(text_layout)
        frame_layout.addStretch()

        return frame

    def _set_details(self, title: str, subtitle: str, icon: str, colour: str) -> None:
        """Fill the panel, in the Connection tab's own status-card language."""
        self.details_icon.setPixmap(fibsem_icon(icon, color=colour).pixmap(20, 20))
        self.details_title.setText(title)
        self.details_subtitle.setText(subtitle)

    def _build_buttons(self) -> QHBoxLayout:
        buttons = QHBoxLayout()
        buttons.setSpacing(8)

        # "Not now", not "Work offline": there is no offline mode to promise. With
        # no microscope, creating and loading an experiment are both disabled and
        # every tab stays shut, so this leaves you with preferences and the logs.
        # It dismisses the dialog; it does not open a way of working.
        self.offline_button = QPushButton("Not now")
        self.offline_button.setStyleSheet(SECONDARY_BUTTON_STYLESHEET)
        self.offline_button.setToolTip(
            "Start without a microscope. Most of the application stays unavailable "
            "until you connect, from File → Connect to Microscope."
        )
        self.offline_button.clicked.connect(self.reject)
        buttons.addWidget(self.offline_button)

        # In the same place, shown only while connecting.
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setStyleSheet(SECONDARY_BUTTON_STYLESHEET)
        self.cancel_button.setToolTip(
            "Stop connecting. A step already under way finishes first."
        )
        self.cancel_button.clicked.connect(self.cancel_connect)
        self.cancel_button.setVisible(False)
        buttons.addWidget(self.cancel_button)

        buttons.addStretch(1)

        self.disconnect_button = QPushButton("Disconnect")
        self.disconnect_button.setStyleSheet(SECONDARY_BUTTON_STYLESHEET)
        self.disconnect_button.setToolTip("Release the microscope and work with none")
        self.disconnect_button.clicked.connect(self.disconnect_from_microscope)
        buttons.addWidget(self.disconnect_button)

        self.connect_button = QPushButton("Connect")
        self.connect_button.setStyleSheet(PRIMARY_BUTTON_STYLESHEET)
        self.connect_button.setDefault(True)
        self.connect_button.clicked.connect(self.connect_to_microscope)
        buttons.addWidget(self.connect_button)

        return buttons

    # ── configuration ───────────────────────────────────────────────────────

    def _populate_configurations(self) -> None:
        self.configuration_combo.blockSignals(True)
        self.configuration_combo.clear()
        self.configuration_combo.addItems(cfg.USER_CONFIGURATIONS.keys())
        self.configuration_combo.setCurrentText(cfg.DEFAULT_CONFIGURATION_NAME)
        self.configuration_combo.blockSignals(False)
        self._on_configuration_changed(self.configuration_combo.currentText())

    def configuration_path(self) -> Optional[str]:
        """Where the selected configuration lives, or None if it resolves nowhere."""
        configuration = cfg.USER_CONFIGURATIONS.get(
            self.configuration_combo.currentText()
        )
        return configuration.get("path") if configuration else None

    def _on_configuration_changed(self, _name: str = "") -> None:
        """Read the selected configuration and show what it points at.

        Reads the file, not the microscope -- there is nothing connected yet, and
        the whole point is to say where Connect is about to go.
        """
        resolves = self.configuration_path() is not None
        self.connect_button.setEnabled(resolves)
        self._refresh_details()

    def _describe_configuration(self) -> Tuple[str, str]:
        path = self.configuration_path()
        if path is None:
            return "unknown", "unknown"
        try:
            devices = devices_configuration(path)
            if devices is not None:
                names = [d.get("name", "?") for d in _listed_devices(devices)]
                return "Devices only", ", ".join(names) or "no devices"
            settings = utils.load_microscope_configuration(path)
        except Exception as e:  # unreadable or malformed: say so rather than raise
            logger.warning(f"Could not read configuration at {path}: {e}")
            return "unreadable", "unreadable"
        return settings.system.info.manufacturer, settings.system.info.ip_address

    def _on_import_clicked(self) -> None:
        path = open_existing_file_dialog(
            msg="Select microscope configuration file",
            path=cfg.CONFIG_PATH,
            _filter="YAML (*.yaml *.yml)",
            parent=self,
        )
        if not path:
            return

        name = cfg.register_configuration(path=path)
        self._populate_configurations()
        self.configuration_combo.setCurrentText(name)

    # ── connecting ──────────────────────────────────────────────────────────

    def _refresh_details(self) -> None:
        """Say what is attached, or where Connect is about to go."""
        if self.microscope is not None:
            # A green tick, as the Connection tab's card has: the session was
            # established, and reporting that outcome is what this panel is for.
            # (The header chip in #515 stays wordless about it for a different
            # reason -- it is on screen for hours, and nothing watches the link.)
            info = self.microscope.system.info
            self._set_details(
                "Microscope connected",
                f"{info.manufacturer} {info.model} at {info.ip_address}".strip(),
                "mdi:check-circle",
                OK_COLOR,
            )
            self.details_subtitle.setToolTip(f"Serial number: {info.serial_number}")
            return
        if self.session.instrument is not None:
            self._set_details(
                "Devices connected",
                ", ".join(sorted(self.session.instrument.devices)),
                "mdi:check-circle",
                OK_COLOR,
            )
            return

        if self.configuration_path() is None:
            self._set_details(
                "No configuration",
                f"{self.configuration_combo.currentText()} could not be found",
                "mdi:alert-circle",
                ERROR_COLOR,
            )
            return

        manufacturer, address = self._describe_configuration()
        self._set_details(
            "No microscope connected",
            f"{manufacturer} at {address}",
            "mdi:close-circle",
            TEXT_MUTED_COLOR,
        )

    def _apply_connection_state(self) -> None:
        """Two states, one dialog: nothing connected, or something already is.

        Opened from the header chip mid-session, the useful actions are leaving,
        swapping to another configuration, and letting the instrument go -- not the
        same dialog worded as though nothing had happened yet.
        """
        connected = self.session.instrument is not None

        self.disconnect_button.setVisible(connected)
        self.offline_button.setText("Close" if connected else "Not now")
        self._refresh_details()

        if not connected:
            self.connect_button.setText("Connect")
            self.offline_button.setToolTip(
                "Start without a microscope. Most of the application stays "
                "unavailable until you connect, from File \u2192 Connect to Microscope."
            )
            return

        # Reconnect, not Connect: with a session in progress this drops it and takes
        # the selected configuration instead, and the button should say so.
        self.connect_button.setText("Reconnect")
        self.offline_button.setToolTip("Leave the connection as it is")

    @property
    def microscope(self) -> Optional[FibsemMicroscope]:
        return self.session.microscope

    @property
    def settings(self) -> Optional[MicroscopeSettings]:
        return self.session.settings

    def disconnect_from_microscope(self) -> None:
        """Let the instrument go, and say so to whoever opened the dialog."""
        if self.session.instrument is None:
            return

        if not self._confirm_losing_the_session("Disconnect from"):
            return

        if not self._disconnect():
            return
        self.changed = True
        self.accept()

    def _disconnect(self) -> bool:
        """Disconnect the session; False, said in the dialog, when a run is on."""
        try:
            error = self.session.disconnect()
        except RuntimeError as refused:
            self._show_message(str(refused), is_error=True)
            return False
        if error is not None:  # a failed teardown still ends the session here
            logger.warning(f"Error while disconnecting: {error}")
        return True

    def _confirm_losing_the_session(self, verb: str) -> bool:
        """Ask before the session in progress ends.

        Both paths here end it: disconnecting outright, and reconnecting, which
        drops the old one to take the selected configuration. Neither is undoable
        from this dialog, and mid-workflow both pull the instrument out from under
        whatever is running -- so the question is the same one, worded for whichever
        button was pressed.
        """
        if self.microscope is None:
            names = ", ".join(sorted(self.session.instrument.devices))
            text = f"{verb} the devices ({names})?"
        else:
            info = self.microscope.system.info
            text = f"{verb} {info.manufacturer} at {info.ip_address}?"
        return message_box_ui(title=f"{verb} microscope?", text=text, parent=self)

    def connect_to_microscope(self) -> None:
        if self.is_connecting:
            return
        path = self.configuration_path()
        if path is None:
            self._show_message(
                f"Configuration {self.configuration_combo.currentText()!r} could not "
                "be found.",
                is_error=True,
            )
            return

        manufacturer, address = self._describe_configuration()
        self._set_busy(True, f"Connecting to {address}…")

        # A reconnect is a disconnect and a connect. Leaving the old session open
        # would hold the instrument against the new one -- and losing it is worth
        # the same question as losing it deliberately.
        if self.session.instrument is not None:
            if not self._confirm_losing_the_session("Reconnect to"):
                self._set_busy(False)
                self._show_message("", is_error=False)
                return
            if not self._disconnect():
                self._set_busy(False)
                return
            self.changed = True

        self._connect_address = address
        self._cancel = threading.Event()
        worker = self._connect_worker = FunctionWorker(
            self.session.connect_unless_cancelled,
            path,
            progress=self._connect_step.emit,
            cancel=self._cancel,
        )
        worker.returned.connect(self._on_connected)
        worker.errored.connect(self._on_connect_failed)
        worker.finished.connect(self._on_connect_finished)
        worker.start()

    @property
    def is_connecting(self) -> bool:
        return self._connect_worker is not None

    def cancel_connect(self) -> None:
        """Give the dialog back now. The step under way (a vendor connect cannot
        be interrupted) finishes in the background, and what it connected is let
        go; Connect comes back once it has."""
        if self._connect_worker is None or self._cancel.is_set():
            return
        self._cancel.set()
        self._set_busy(False)
        self.connect_button.setEnabled(False)
        self._show_message(
            "Cancelled. Letting go of the step still under way…", is_error=False
        )

    def reject(self) -> None:
        """Escape and the window's close button cancel a connect first; once it
        is cancelled they close the dialog."""
        if self.is_connecting and not self._cancel.is_set():
            self.cancel_connect()
            return
        super().reject()

    def _show_step(self, step: str) -> None:
        if self.is_connecting and not self._cancel.is_set():
            self._show_message(step, is_error=False)
            if step == CONNECTED_STEP:  # past cancelling
                self.cancel_button.setEnabled(False)
                self.repaint()  # before the tabs are built on this thread

    def _on_connected(self, instrument: object) -> None:
        if instrument is None:  # cancelled
            return
        if self._cancel.is_set():  # finished after its last check: let it go
            self.session.disconnect()
            return
        logger.info(f"Connected to microscope at {self._connect_address}")
        self.changed = True
        self.accept()

    def _on_connect_failed(self, error: Exception) -> None:
        self._set_busy(False)
        if isinstance(error, utils.ConnectCancelled):
            self._show_message("Connecting was cancelled.", is_error=False)
            return
        address = self._connect_address
        logger.warning(f"Could not connect to microscope at {address}: {error}")
        self._show_message(f"Could not reach {address}.\n{error}", is_error=True)
        self.connect_button.setText("Retry")

    def _on_connect_finished(self) -> None:
        self._connect_worker = None
        if self._cancel.is_set():
            self._set_busy(False)
            self._show_message("Connecting was cancelled.", is_error=False)

    def _set_busy(self, busy: bool, message: str = "") -> None:
        """Hold the controls while connecting, and offer Cancel in their place.

        The connect runs on a worker thread, so the window keeps painting and the
        rest of the application stays responsive.
        """
        for widget in (
            self.connect_button,
            self.offline_button,
            self.disconnect_button,
            self.configuration_combo,
            self.import_button,
        ):
            widget.setEnabled(not busy)
        self.offline_button.setVisible(not busy)
        self.cancel_button.setVisible(busy)
        self.cancel_button.setEnabled(busy)
        if busy:
            self._show_message(message, is_error=False)

    def _show_message(self, message: str, is_error: bool) -> None:
        colour = ERROR_COLOR if is_error else TEXT_MUTED_COLOR
        self.message_label.setStyleSheet(
            f"color: {colour}; font-size: 11px; background: {SURFACE_COLOR}; "
            f"border-left: 3px solid {colour}; padding: 6px 8px;"
        )
        self.message_label.setText(message)
        self.message_label.setVisible(bool(message))


def connect_to_microscope_dialog(
    session: AppSession, parent: Optional[QWidget] = None
) -> bool:
    """Offer the connection, starting from whatever the session is connected
    to. Whether the dialog connected or disconnected anything."""
    dialog = ConnectionDialog(parent=parent, session=session)
    dialog.exec()
    return dialog.changed


def _listed_devices(settings: dict) -> list:
    """The device entries a configuration's ``hardware.devices`` lists."""
    devices = (settings.get("hardware") or {}).get("devices") or []
    return [d for d in devices if isinstance(d, dict)]
