"""Imaging profiles: named imaging settings saved per instrument and switched from
the Image panel's header."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import sys

import pytest

pytest.importorskip("qtpy.QtWidgets")

from qtpy.QtWidgets import QApplication

from fibsem.imaging.profiles import (
    PROFILES,
    ImagingProfile,
    load_profiles,
    remove_profile,
    rename_profile,
    save_profile,
)
from fibsem.session_state import SessionState
from fibsem.structures.settings import ImageSettings
from fibsem.ui.widgets.image_settings_widget import ImageSettingsWidget
from fibsem.ui.widgets.imaging_profiles_widget import ImagingProfilesWidget

_app = QApplication.instance() or QApplication(sys.argv)


@pytest.fixture
def state_for(tmp_path):
    path = tmp_path / "session.yaml"
    return lambda writable: SessionState(path, writable=writable)


def _survey():
    return ImageSettings(resolution=(768, 512), dwell_time=1e-7, hfw=150e-6)


def test_profiles_are_saved_replaced_renamed_and_removed(state_for):
    state = state_for(True)
    assert save_profile(ImagingProfile.from_settings("Survey", _survey()), state)
    fine = ImageSettings(resolution=(3072, 2048), dwell_time=3e-6, line_integration=4)
    assert save_profile(ImagingProfile.from_settings("Fine", fine), state)
    # same name: replaced where it stands
    assert save_profile(ImagingProfile.from_settings("Survey", fine), state)
    assert [p.name for p in load_profiles(state)] == ["Survey", "Fine"]
    assert load_profiles(state)[0].settings["dwell_time"] == 3e-6

    assert rename_profile("Survey", "Quick", state)
    assert [p.name for p in load_profiles(state)] == ["Quick", "Fine"]
    assert remove_profile("Quick", state)
    assert [p.name for p in load_profiles(state)] == ["Fine"]
    assert load_profiles(state)[0].summary() == "3072×2048 · 3 µs · ×4 lines"


def test_a_profile_holds_how_not_where(state_for):
    profile = ImagingProfile.from_settings("Survey", _survey())
    assert "hfw" not in profile.settings and "path" not in profile.settings
    here = ImageSettings(resolution=(1536, 1024), dwell_time=1e-6, hfw=20e-6)
    applied = profile.apply_to(here)
    assert applied.resolution == (768, 512) and applied.dwell_time == 1e-7
    assert applied.hfw == 20e-6  # the field of view stays


def test_a_read_only_store_or_a_bad_entry_does_no_harm(state_for):
    profile = ImagingProfile.from_settings("Survey", _survey())
    assert not save_profile(profile, state_for(False))
    state = state_for(True)
    state.save_section(PROFILES, [{"settings": {}}, profile.to_dict()])
    assert [p.name for p in load_profiles(state)] == ["Survey"]


def test_the_header_panel_applies_and_ticks_the_matching_profile(state_for):
    image = ImageSettingsWidget(show_save=True)
    image.update_from_settings(
        ImageSettings(resolution=(1536, 1024), dwell_time=1e-6, hfw=20e-6)
    )
    profiles = ImagingProfilesWidget(image, state_for)
    assert profiles.build_panel().rows == []

    assert profiles.save_as("Here")
    assert profiles.btn_menu.toolTip() == "Imaging profile: Here"

    save_profile(ImagingProfile.from_settings("Survey", _survey()), state_for(True))
    profiles.refresh()
    seen = []
    image.settings_changed.connect(seen.append)
    panel = profiles.build_panel()
    panel.rows[1].picked.emit(panel.rows[1].profile)  # a click on its row

    settings = image.get_settings()
    assert settings.resolution == (768, 512)
    assert settings.dwell_time == pytest.approx(1e-7)
    assert settings.hfw == pytest.approx(20e-6)
    assert seen and profiles.current().name == "Survey"

    image.dwell_time_spinbox.setValue(image.dwell_time_spinbox.value() * 2)
    assert profiles.btn_menu.toolTip() == "Imaging profiles"  # changed away from it
    profiles.build_panel().rows[1].update_requested.emit("Survey")
    assert profiles.current().name == "Survey"  # updated to the new dwell time

    profiles.rename("Survey", "Quick")
    profiles.build_panel().rows[0].remove_requested.emit("Here")
    assert [p.name for p in profiles.profiles()] == ["Quick"]


def test_the_configuration_default_is_offered_first_and_fixed(state_for):
    image = ImageSettingsWidget(show_save=True)
    opened = ImageSettings(resolution=(1536, 1024), dwell_time=1e-6, hfw=20e-6)
    image.update_from_settings(opened)
    profiles = ImagingProfilesWidget(image, state_for)
    profiles.set_default(ImageSettings(resolution=(1536, 1024), dwell_time=1e-6))
    save_profile(ImagingProfile.from_settings("Survey", _survey()), state_for(True))
    profiles.refresh()
    assert profiles.btn_menu.toolTip() == "Imaging profile: Default"

    profiles.apply("Survey")
    panel = profiles.build_panel()
    assert [(r.name, r.fixed) for r in panel.rows] == [
        ("Default", True),
        ("Survey", False),
    ]
    panel.rows[0].picked.emit(panel.rows[0].profile)
    assert image.get_settings().resolution == (1536, 1024)
    assert profiles.current().name == "Default"
    assert [p.name for p in profiles.profiles()] == ["Survey"]  # not saved
