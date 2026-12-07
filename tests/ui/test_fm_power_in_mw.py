"""FM power can be shown and entered in mW, as odemis shows it.

The channel always keeps power as a fraction of full power. In mW a box shows that
fraction of its own band's full power: a light with one source per band (a METEOR)
has a different maximum on each band, so the same fraction is a different power.

Run directly (no display needed):
    QT_QPA_PLATFORM=offscreen python -m pytest tests/ui/test_fm_power_in_mw.py
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("qtpy.QtWidgets")

from fibsem import config as fibsem_cfg  # noqa: E402
from fibsem.devices.core import ParameterMetadata  # noqa: E402
from fibsem.drivers.demo import devices as demo  # noqa: E402
from fibsem.fm.microscope import FluorescenceMicroscope  # noqa: E402
from fibsem.fm.structures import ChannelSettings  # noqa: E402
from fibsem.structures.params import (  # noqa: E402
    RangeLimit,
    band_maxes_from_wire,
    band_maxes_to_wire,
)
from fibsem.ui.fm.widgets import fm_limits  # noqa: E402

# A METEOR-like light: 1.4 W on its 365 nm source, 0.525 W on the others.
BY_BAND = {365.0: 1.4, 450.0: 0.525, 550.0: 0.525, 635.0: 0.525}


@pytest.fixture
def fm(monkeypatch):
    monkeypatch.setattr(
        demo.DemoLightSource,
        "metadata_power",
        lambda self: ParameterMetadata(
            limits=RangeLimit(min=0.0, max=1.0),
            native_max=0.525,
            native_unit="W",
            native_max_by_band=BY_BAND,
        ),
    )
    return FluorescenceMicroscope(demo.bind_demo_fm())


@pytest.fixture(autouse=True)
def preferences(monkeypatch, tmp_path):
    """Preferences in a temporary file, starting in %."""
    monkeypatch.setattr(fibsem_cfg, "CONFIG_PATH", str(tmp_path))
    monkeypatch.setattr(
        fibsem_cfg, "USER_PREFERENCES_PATH", str(tmp_path / "preferences.yaml")
    )
    monkeypatch.setattr(fibsem_cfg, "_preferences_cache", None)
    fm_limits.power_units._in_mw = None
    yield
    fm_limits.power_units._in_mw = None


def _channel(nm=450.0, power=0.2):
    return ChannelSettings(
        name="c", excitation_wavelength=nm, power=power, exposure_time=0.1
    )


def test_the_api_gives_each_bands_full_power(fm):
    light = fm.light_source
    assert light.power_native_scale == (0.525, "W")
    assert light.power_native_max_by_band == BY_BAND
    scales = fm_limits.power_scales(fm)
    assert scales.at(368) == (1.4, "W")
    assert scales.at(640) == (0.525, "W")
    assert scales.at(None) == (0.525, "W")


def test_the_band_maxima_cross_the_wire_and_back():
    wire = band_maxes_to_wire(BY_BAND)
    assert wire[0] == [365.0, 1.4]
    assert band_maxes_from_wire(wire) == BY_BAND
    assert band_maxes_to_wire(None) is None
    assert band_maxes_from_wire(None) is None


def test_the_box_shows_percent_until_mw_is_chosen(qapp, fm):
    from fibsem.ui.fm.widgets.channel_settings_widget import ChannelSettingsWidget

    widget = ChannelSettingsWidget(fm)
    widget.set_channel(_channel(450.0, 0.2))
    assert widget.power_spin.suffix() == " %"
    assert widget.power_spin.value() == pytest.approx(20.0)

    fm_limits.power_units.set_in_mw(True)

    assert widget.power_spin.suffix() == " mW"
    assert widget.power_spin.value() == pytest.approx(105.0)  # 20% of 525 mW
    assert widget.power_spin.maximum() == pytest.approx(525.0)
    assert fibsem_cfg.load_user_preferences().qt.fm_power_in_mw is True


def test_mw_follows_the_channels_band(qapp, fm):
    from fibsem.ui.fm.widgets.channel_settings_widget import ChannelSettingsWidget

    fm_limits.power_units.set_in_mw(True)
    widget = ChannelSettingsWidget(fm)
    widget.set_channel(_channel(365.0, 0.5))
    assert widget.power_spin.value() == pytest.approx(700.0)  # 50% of 1.4 W

    widget.excitation_combo.set_value(450.0)  # the channel moves to a 525 mW source
    assert widget._channel.power == 0.5  # the fraction is kept, as on the hardware
    assert widget.power_spin.value() == pytest.approx(262.5)


def test_a_power_typed_in_mw_is_stored_as_a_fraction(qapp, fm):
    from fibsem.ui.fm.widgets.channel_settings_widget import ChannelSettingsWidget

    fm_limits.power_units.set_in_mw(True)
    widget = ChannelSettingsWidget(fm)
    channel = _channel(450.0, 0.2)
    widget.set_channel(channel)
    changes = []
    widget.channel_field_changed.connect(lambda *a: changes.append(a[1:]))

    widget.power_spin.setValue(52.5)
    widget._on_power_changed()

    assert channel.power == pytest.approx(0.1)
    assert changes == [("power", pytest.approx(0.1))]


def test_an_unchanged_box_does_not_change_the_power(qapp, fm):
    """mW is rounded for display; finishing an edit without changing the number
    must not store the rounding."""
    from fibsem.ui.fm.widgets.channel_settings_widget import ChannelSettingsWidget

    fm_limits.power_units.set_in_mw(True)
    widget = ChannelSettingsWidget(fm)
    channel = _channel(450.0, 0.123456)
    widget.set_channel(channel)
    changes = []
    widget.channel_field_changed.connect(lambda *a: changes.append(a))

    widget._on_power_changed()

    assert channel.power == 0.123456
    assert changes == []


def test_each_channel_row_shows_its_own_bands_mw(qapp, fm):
    from fibsem.ui.fm.widgets.channel_list_widget import ChannelListWidget

    fm_limits.power_units.set_in_mw(True)
    widget = ChannelListWidget(fm, [_channel(365.0, 0.1), _channel(550.0, 0.1)])
    widget._channel_list[1].name = "d"
    rows = [widget._list.itemWidget(widget._list.item(i)) for i in range(2)]

    assert rows[0].power_spin.value() == pytest.approx(140.0)
    assert rows[1].power_spin.value() == pytest.approx(52.5)
    assert rows[0].power_spin.suffix() == " mW"


def test_switching_back_to_percent_reaches_every_box(qapp, fm):
    from fibsem.ui.fm.widgets.channel_list_widget import ChannelListWidget
    from fibsem.ui.fm.widgets.channel_settings_widget import ChannelSettingsWidget

    fm_limits.power_units.set_in_mw(True)
    settings = ChannelSettingsWidget(fm)
    settings.set_channel(_channel(450.0, 0.2))
    listing = ChannelListWidget(fm, [_channel(365.0, 0.1)])
    row = listing._list.itemWidget(listing._list.item(0))

    fm_limits.power_units.set_in_mw(False)

    assert settings.power_spin.suffix() == " %"
    assert settings.power_spin.value() == pytest.approx(20.0)
    assert row.power_spin.value() == pytest.approx(10.0)


def test_without_watts_the_box_stays_in_percent(qapp):
    """The Demo light reports no full power in watts: there is no mW."""
    from fibsem.ui.fm.widgets.channel_settings_widget import ChannelSettingsWidget

    fm_limits.power_units.set_in_mw(True)
    widget = ChannelSettingsWidget(FluorescenceMicroscope(demo.bind_demo_fm()))
    widget.set_channel(_channel(450.0, 0.2))

    assert widget.power_spin.suffix() == " %"
    assert widget.power_spin.value() == pytest.approx(20.0)
    assert not widget.power_box.in_mw


def test_the_tooltip_gives_the_other_unit(qapp, fm):
    from fibsem.ui.fm.widgets.channel_settings_widget import ChannelSettingsWidget

    widget = ChannelSettingsWidget(fm)
    widget.set_channel(_channel(365.0, 0.5))
    assert widget.power_box.text() == "Light source power (%): 0.7 W"

    fm_limits.power_units.set_in_mw(True)
    assert widget.power_box.text() == "Light source power (mW): 50% of 1400 mW"
