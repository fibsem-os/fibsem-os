"""Imaging presets: named imaging settings saved per instrument and switched from
the Image panel's header."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import sys

import pytest

pytest.importorskip("qtpy.QtWidgets")

from qtpy.QtWidgets import QApplication

from fibsem.imaging.presets import (
    PRESETS,
    ImagingPreset,
    load_presets,
    remove_preset,
    rename_preset,
    save_preset,
)
from fibsem.session_state import SessionState
from fibsem.structures.settings import ImageSettings
from fibsem.ui.widgets.image_settings_widget import ImageSettingsWidget
from fibsem.ui.widgets.imaging_presets_widget import ImagingPresetsWidget

_app = QApplication.instance() or QApplication(sys.argv)


@pytest.fixture
def state_for(tmp_path):
    path = tmp_path / "session.yaml"
    return lambda writable: SessionState(path, writable=writable)


def _survey():
    return ImageSettings(resolution=(768, 512), dwell_time=1e-7, hfw=150e-6)


def test_presets_are_saved_replaced_renamed_and_removed(state_for):
    state = state_for(True)
    assert save_preset(ImagingPreset.from_settings("Survey", _survey()), state)
    fine = ImageSettings(resolution=(3072, 2048), dwell_time=3e-6, line_integration=4)
    assert save_preset(ImagingPreset.from_settings("Fine", fine), state)
    # same name: replaced where it stands
    assert save_preset(ImagingPreset.from_settings("Survey", fine), state)
    assert [p.name for p in load_presets(state)] == ["Survey", "Fine"]
    assert load_presets(state)[0].settings["dwell_time"] == 3e-6

    assert rename_preset("Survey", "Quick", state)
    assert [p.name for p in load_presets(state)] == ["Quick", "Fine"]
    assert remove_preset("Quick", state)
    assert [p.name for p in load_presets(state)] == ["Fine"]
    assert load_presets(state)[0].summary() == "3072×2048 · 3 µs · ×4 lines"


def test_a_preset_holds_how_not_where(state_for):
    preset = ImagingPreset.from_settings("Survey", _survey())
    assert "hfw" not in preset.settings and "path" not in preset.settings
    here = ImageSettings(resolution=(1536, 1024), dwell_time=1e-6, hfw=20e-6)
    applied = preset.apply_to(here)
    assert applied.resolution == (768, 512) and applied.dwell_time == 1e-7
    assert applied.hfw == 20e-6  # the field of view stays


def test_a_read_only_store_or_a_bad_entry_does_no_harm(state_for):
    preset = ImagingPreset.from_settings("Survey", _survey())
    assert not save_preset(preset, state_for(False))
    state = state_for(True)
    state.save_section(PRESETS, [{"settings": {}}, preset.to_dict()])
    assert [p.name for p in load_presets(state)] == ["Survey"]


def test_the_header_panel_applies_and_ticks_the_matching_preset(state_for):
    image = ImageSettingsWidget(show_save=True)
    image.update_from_settings(
        ImageSettings(resolution=(1536, 1024), dwell_time=1e-6, hfw=20e-6)
    )
    presets = ImagingPresetsWidget(image, state_for)
    assert presets.build_panel().rows == []

    assert presets.save_as("Here")
    assert presets.btn_menu.toolTip() == "Imaging preset: Here"

    save_preset(ImagingPreset.from_settings("Survey", _survey()), state_for(True))
    presets.refresh()
    seen = []
    image.settings_changed.connect(seen.append)
    panel = presets.build_panel()
    panel.rows[1].picked.emit(panel.rows[1].preset)  # a click on its row

    settings = image.get_settings()
    assert settings.resolution == (768, 512)
    assert settings.dwell_time == pytest.approx(1e-7)
    assert settings.hfw == pytest.approx(20e-6)
    assert seen and presets.current().name == "Survey"

    image.dwell_time_spinbox.setValue(image.dwell_time_spinbox.value() * 2)
    assert presets.btn_menu.toolTip() == "Imaging presets"  # changed away from it
    presets.build_panel().rows[1].update_requested.emit("Survey")
    assert presets.current().name == "Survey"  # updated to the new dwell time

    presets.rename("Survey", "Quick")
    presets.build_panel().rows[0].remove_requested.emit("Here")
    assert [p.name for p in presets.presets()] == ["Quick"]


def test_the_configuration_default_is_offered_first_and_fixed(state_for):
    image = ImageSettingsWidget(show_save=True)
    opened = ImageSettings(resolution=(1536, 1024), dwell_time=1e-6, hfw=20e-6)
    image.update_from_settings(opened)
    presets = ImagingPresetsWidget(image, state_for)
    presets.set_default(ImageSettings(resolution=(1536, 1024), dwell_time=1e-6))
    save_preset(ImagingPreset.from_settings("Survey", _survey()), state_for(True))
    presets.refresh()
    assert presets.btn_menu.toolTip() == "Imaging preset: Default"

    presets.apply("Survey")
    panel = presets.build_panel()
    assert [(r.name, r.fixed) for r in panel.rows] == [
        ("Default", True),
        ("Survey", False),
    ]
    panel.rows[0].picked.emit(panel.rows[0].preset)
    assert image.get_settings().resolution == (1536, 1024)
    assert presets.current().name == "Default"
    assert [p.name for p in presets.presets()] == ["Survey"]  # not saved
