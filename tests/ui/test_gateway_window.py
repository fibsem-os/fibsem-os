"""The gateway's window: what it says, its buttons, and that closing it asks
first."""

import threading
import types

import pytest

pytest.importorskip("qtpy.QtWidgets")

from qtpy.QtWidgets import QApplication, QLabel, QMessageBox  # noqa: E402

from fibsem.gateway.gateway import (  # noqa: E402
    OFF,
    RUNNING,
    STARTING,
    Gateway,
    GatewayState,
)
from fibsem.gateway.server import GatewayAuth  # noqa: E402
from fibsem.gateway.ui import window as module  # noqa: E402
from fibsem.gateway.ui.window import GatewayWindow, mode_colour  # noqa: E402
from fibsem.theme.tokens import PRIMARY_COLOR, SEMANTIC_WARNING_COLOR  # noqa: E402


class Agent:
    def __init__(self):
        self.run = None
        self.ended = []

    def state(self):
        return types.SimpleNamespace(running=self.run)

    def end(self, who, via):
        self.ended.append((who, via))


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


def _answer(monkeypatch, answer, asked=None):
    def question(parent, title, text):
        if asked is not None:
            asked.append(text)
        return answer

    monkeypatch.setattr(QMessageBox, "question", question)


@pytest.fixture
def made(qapp, tmp_path, monkeypatch):
    gateway = Gateway(home=tmp_path, discovery=lambda: None)
    auth = GatewayAuth.from_disk(tmp_path / "token.json", tmp_path / "paired.json")
    agent = Agent()
    stopping = threading.Event()
    quits = []
    clock = Clock()
    monkeypatch.setattr(qapp, "quit", lambda: quits.append(1))
    # acts run at once, on this thread
    monkeypatch.setattr(
        module.threading,
        "Thread",
        lambda target, name, daemon: (
            types.SimpleNamespace(start=lambda: None)
            if name == "gateway-window"
            else types.SimpleNamespace(start=target)
        ),
    )
    window = GatewayWindow(gateway, auth, 8010, agent, stopping, None, clock)
    yield types.SimpleNamespace(
        window=window,
        gateway=gateway,
        agent=agent,
        stopping=stopping,
        quits=quits,
        clock=clock,
        auth=auth,
    )
    window._timer.stop()
    window._quitting = True
    window.close()


def test_it_says_what_runs_and_has_no_buttons_for_it(made):
    window, gateway = made.window, made.gateway
    assert "Off" in window.app.line.text()
    assert "Connects once the app runs" in window.microscope.line.text()
    assert "No agent" in window.agent.line.text()
    assert "None" in window.devices.line.text()
    # Starting, stopping, ending and pairing are on the page.
    for section in (window.app, window.microscope, window.devices, window.agent):
        assert section.button.isHidden()
    gateway._state.mode, gateway._state.window = RUNNING, True
    gateway._state.app, gateway._state.experiment = "AutoLamella", "/data/grid-03"
    window.refresh()
    window._show_read(
        {"state": "running", "level": "assist", "goal": "Mill 01 to 04"},
        {"connected": True, "configuration": {"name": "arctis"}},
        None,
        [
            {"status": "running", "devices": [{"ok": True}]},
            {"status": "not_answering", "devices": []},
        ],
        2,
    )
    assert "AutoLamella, with its window" in window.app.line.text()
    assert window.app.detail.text() == "grid-03"
    assert "Connected · arctis" in window.microscope.line.text()
    assert "Running at Assist" in window.agent.line.text()
    assert window.agent.detail.text() == "Mill 01 to 04"
    assert "1 of 2 Device Servers answering" in window.devices.line.text()
    assert window.waiting.text() == "2 waiting" and not window.waiting.isHidden()


def test_an_agent_from_another_computer_that_went_quiet_says_so(made):
    window = made.window
    quiet = "Not heard from for 3 min. If it runs on another computer, its SSH tunnel may be down."
    window._show_read(None, None, {"name": "agent-laptop", "quiet": quiet})
    assert "agent-laptop connected" in window.agent.line.text()
    assert window.agent.detail.text() == quiet


def test_it_shows_only_the_parts_this_computer_runs(made):
    window, gateway = made.window, made.gateway
    gateway.role = lambda: {
        "role": "device",
        "suggested": "device",
        "parts": {
            "app": False,
            "agent": False,
            "devices": True,
            "device_computers": False,
        },
    }
    window._role = gateway.role()  # as the read loop keeps it
    window.refresh()
    assert window.app.isHidden() and window.microscope.isHidden()
    assert window.agent.isHidden() and not window.devices.isHidden()
    assert "Device computer" in window.where.text()
    # an app still running shows until it ends
    gateway._state.mode = RUNNING
    window.refresh()
    assert not window.app.isHidden()


def test_nothing_waiting_shows_no_count(made):
    made.window._show_read(None, None, None, [], 0)
    assert made.window.waiting.isHidden()


def test_closing_asks_and_no_keeps_the_gateway(made, monkeypatch):
    window = made.window
    asked = []
    _answer(monkeypatch, QMessageBox.StandardButton.No, asked)
    window.show()
    window.stop_button.click()
    assert window.isVisible() and made.quits == []
    assert "Stop the gateway?" in asked[0]
    _answer(monkeypatch, QMessageBox.StandardButton.Yes)
    window.close()
    assert not window.isVisible() and len(made.quits) == 1


def test_a_stop_from_elsewhere_closes_it_without_asking(made, monkeypatch):
    monkeypatch.setattr(
        QMessageBox, "question", lambda *a: pytest.fail("asked on a stop")
    )
    made.window.show()
    made.stopping.set()
    made.window.refresh()
    assert not made.window.isVisible() and len(made.quits) == 1


def test_the_question_says_what_happens_to_the_app():
    def state(**kw):
        return GatewayState(version="0", **kw)

    assert "keeps running" in module.stop_question(state(mode=RUNNING, window=True))
    assert "stops too" in module.stop_question(state(mode=RUNNING, window=False))
    assert "page stops" in module.stop_question(state(mode=OFF))
    running = state(mode=RUNNING, window=False)
    assert "takes it back" in module.stop_question(running, restart=True)
    assert mode_colour(state(mode=RUNNING, window=True)) == PRIMARY_COLOR
    starting = state(mode=OFF, switch=STARTING, switching=True)
    assert mode_colour(starting) == SEMANTIC_WARNING_COLOR


def test_restart_asks_then_restarts(made, monkeypatch):
    window = made.window
    assert window.restart_button.isHidden(), "no restart without the gateway's hook"
    restarts = []
    window._restart = lambda: restarts.append(1)
    _answer(monkeypatch, QMessageBox.StandardButton.No)
    window.restart_gateway()
    assert restarts == []
    asked = []
    _answer(monkeypatch, QMessageBox.StandardButton.Yes, asked)
    window.restart_gateway()
    assert restarts == [1] and "starts again" in asked[0]


def test_a_long_goal_stays_on_one_line_with_the_rest_in_the_tooltip(made):
    window = made.window
    window.resize(420, 400)
    window.show()
    goal = "Testing session, do some stuff, demo microscope. " * 6
    window._show_read({"state": "running", "level": "drive", "goal": goal}, None)
    QApplication.processEvents()
    detail = window.agent.detail
    assert detail.text() == goal and detail.toolTip() == goal
    drawn = QLabel.text(detail)
    assert drawn != goal and drawn.endswith("…")
    assert detail.height() <= detail.fontMetrics().lineSpacing() + 4


def test_a_linux_display_counts_only_once_qt_starts_there(monkeypatch):
    monkeypatch.setattr(module.sys, "platform", "linux")
    monkeypatch.delenv("QT_QPA_PLATFORM", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setattr(module, "qt_starts", lambda: False)
    assert module.has_display() is False
    monkeypatch.setattr(module, "qt_starts", lambda: True)
    assert module.has_display() is True


def test_a_mac_reached_over_ssh_counts_only_once_qt_starts_there(monkeypatch):
    monkeypatch.setattr(module.sys, "platform", "darwin")
    monkeypatch.delenv("SSH_CONNECTION", raising=False)
    monkeypatch.setattr(module, "qt_starts", lambda: pytest.fail("tried Qt"))
    assert module.has_display() is True
    monkeypatch.setenv("SSH_CONNECTION", "10.0.0.2 50000 10.0.0.1 22")
    monkeypatch.setattr(module, "qt_starts", lambda: False)
    assert module.has_display() is False
    monkeypatch.setattr(module, "qt_starts", lambda: True)
    assert module.has_display() is True


def test_qt_that_fails_to_start_is_logged(caplog):
    import subprocess

    def fails(args, **kwargs):
        return subprocess.CompletedProcess(
            args, -6, "", "qt.qpa.plugin: Could not load the Qt platform plugin xcb"
        )

    def hangs(args, **kwargs):
        raise subprocess.TimeoutExpired(args, kwargs["timeout"])

    def starts(args, **kwargs):
        return subprocess.CompletedProcess(args, 0, "", "")

    assert module.qt_starts(fails) is False
    assert "platform plugin xcb" in caplog.text
    assert module.qt_starts(hangs) is False
    assert module.qt_starts(starts) is True


def test_no_display_variable_means_no_window_without_trying_qt(monkeypatch):
    monkeypatch.setattr(module.sys, "platform", "linux")
    for name in ("QT_QPA_PLATFORM", "DISPLAY", "WAYLAND_DISPLAY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(module, "qt_starts", lambda: pytest.fail("tried Qt"))
    assert module.has_display() is False
