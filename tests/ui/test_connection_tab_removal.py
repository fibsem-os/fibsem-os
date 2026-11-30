"""The Connection tab: how the operator connects.

The header chip that was to replace the tab is gone with its flag (FIB-1544), and
so is the connection dialog: File > Connect to Microscope brings the tab forward.
The guided-setup offer on the tab is tested with the guided setup.

Preferences are redirected to a temp file throughout: `is_first_run` reads the
real configuration registry, and these tests must neither depend on the
developer's own state nor write to it.
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("qtpy.QtWidgets")

from fibsem import config as cfg  # noqa: E402
from fibsem.applications.autolamella.ui.window import AutoLamellaWindow  # noqa: E402


@pytest.fixture
def prefs(monkeypatch, tmp_path):
    """Isolated preferences, and a `load_user_preferences` that returns them."""
    preferences = cfg.UserPreferences()
    monkeypatch.setattr(cfg, "load_user_preferences", lambda: preferences)
    monkeypatch.setattr(
        cfg, "USER_PREFERENCES_PATH", str(tmp_path / "user-preferences.yaml")
    )
    return preferences


def _tabs(ui: AutoLamellaWindow) -> list[str]:
    return [ui.panel.tabWidget.tabText(i) for i in range(ui.panel.tabWidget.count())]


def test_the_tab_is_there(qapp, prefs):
    """Nothing about connecting has moved."""
    ui = AutoLamellaWindow()
    try:
        assert "Connection" in _tabs(ui)
        # And it is the one the panel opens on, as it always was.
        assert ui.panel.tabWidget.tabText(0) == "Connection"
        # File > Connect to Microscope brings the tab forward.
        assert ui.menu_bar.action_connect_microscope in (
            ui.menuBar().actions()[0].menu().actions()
        )
        ui.panel.tabWidget.setCurrentIndex(ui.panel.tabWidget.count() - 1)
        ui.menu_bar.action_connect_microscope.trigger()
        assert ui.panel.tabWidget.currentWidget() is ui.system_widget
    finally:
        ui.deleteLater()
