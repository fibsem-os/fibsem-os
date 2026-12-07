"""A channel on an emission filter the FM doesn't have is refused before anything
is acquired, with the filters it does have; the FM's own default channel is one it
can acquire. On the offset-FM simulator with its reflection filter taken away, as a
METEOR has none."""

import os

import pytest

import fibsem.config as cfg
from fibsem import utils
from fibsem.fm.acquisition import acquire_image
from fibsem.fm.structures import REFLECTION, ChannelSettings

IFLM_CONFIG = os.path.join(cfg.SHIPPED_CONFIG_PATH, "sim-iflm-configuration.yaml")


def _filters(fm, monkeypatch, filters):
    monkeypatch.setattr(
        type(fm.filter_set), "available_emission_filters", property(lambda _: filters)
    )


@pytest.fixture
def fm(monkeypatch):
    microscope, _ = utils.setup_session(config_path=IFLM_CONFIG)
    fm = microscope.fm
    have = fm.filter_set.available_emission_filters
    _filters(fm, monkeypatch, tuple(f for f in have if f != REFLECTION))
    return fm


def test_a_reflection_channel_is_refused_with_the_filters_there_are(fm):
    refusal = fm.channel_refusal([ChannelSettings(name="Channel-01")])
    assert refusal is not None
    assert "'Channel-01'" in refusal and "Reflection" in refusal
    assert "Multi-band" in refusal


def test_the_fms_default_channel_is_one_it_has(fm):
    channel = fm.default_channel()
    assert channel.emission_filter != REFLECTION
    assert fm.channel_refusal([channel]) is None


def test_an_fm_that_has_reflection_takes_the_default(fm, monkeypatch):
    _filters(fm, monkeypatch, (REFLECTION, *fm.filter_set.available_emission_filters))
    assert fm.channel_refusal([ChannelSettings()]) is None


def test_acquiring_refuses_before_any_image(fm, monkeypatch):
    fm.parent.stage_movement.move_to_device("FM")
    taken = []
    monkeypatch.setattr(fm, "acquire_image", lambda *a, **k: taken.append(1))
    with pytest.raises(ValueError, match="does not have"):
        acquire_image(fm, [fm.default_channel(), ChannelSettings(name="Refl")])
    assert taken == []
