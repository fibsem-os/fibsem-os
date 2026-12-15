"""Every registered AutoLamella task config saves, loads and warns the same way.

A config reaches disk through ``to_dict``, its task's own settings in the
``parameters`` subdict. Loading it back must keep every setting, warn once for a
key it does not know (naming the config, so a typo is found), and stay quiet
for a retired key every old file carries. Each test runs over every task the
registry knows, so a new task is checked without a test of its own.
"""

import logging

import pytest

from fibsem.applications.autolamella.protocol.constants import PERFORATION_KEY
from fibsem.applications.autolamella.workflows._default_milling_config import (
    DEFAULT_MILLING_CONFIG,
)
from fibsem.applications.autolamella.workflows.tasks import get_tasks
from fibsem.applications.autolamella.workflows.tasks.perforation import (
    MillPerforationTaskConfig,
)
from fibsem.applications.autolamella.workflows.tasks.trench import (
    MillTrenchTaskConfig,
)

CONFIG_CLASSES = sorted(
    {task.config_cls for task in get_tasks().values()}, key=lambda c: c.__name__
)


def _off_default(config_cls):
    """A config with each simple setting moved off its default, so a setting
    dropped on load and replaced by the default would show."""
    config = config_cls()
    for name in config.parameters:
        value = getattr(config, name)
        if isinstance(value, bool):
            setattr(config, name, not value)
        elif isinstance(value, (int, float)):
            setattr(config, name, type(value)(value * 2 + 1))
    return config


def _unknown_field_warnings(caplog):
    return [
        r.getMessage()
        for r in caplog.records
        if r.levelno == logging.WARNING and "Unknown field" in r.getMessage()
    ]


@pytest.mark.parametrize("config_cls", CONFIG_CLASSES, ids=lambda c: c.__name__)
def test_a_saved_config_loads_back_whole_and_quietly(config_cls, caplog):
    config = _off_default(config_cls)

    with caplog.at_level(logging.WARNING):
        loaded = config_cls.from_dict(config.to_dict())

    assert _unknown_field_warnings(caplog) == []
    for name in config.parameters:
        assert getattr(loaded, name) == getattr(config, name), name
    assert list(loaded.milling) == list(config.milling)


@pytest.mark.parametrize("config_cls", CONFIG_CLASSES, ids=lambda c: c.__name__)
def test_an_unknown_parameter_warns_once_naming_the_config(config_cls, caplog):
    saved = config_cls().to_dict()
    saved["exposure_tme"] = 3

    with caplog.at_level(logging.WARNING):
        config_cls.from_dict(saved)

    (warning,) = _unknown_field_warnings(caplog)
    assert "'exposure_tme'" in warning and config_cls.__name__ in warning


@pytest.mark.parametrize(
    "config_cls",
    [c for c in CONFIG_CLASSES if c().milling],
    ids=lambda c: c.__name__,
)
def test_each_config_gets_its_own_copy_of_the_default_milling(config_cls):
    """Two tasks editing one shared config would edit each other's."""
    a, b = config_cls(), config_cls()
    key = next(iter(a.milling))

    a.milling[key].stages.clear()

    assert b.milling[key].stages
    if key in DEFAULT_MILLING_CONFIG:
        assert DEFAULT_MILLING_CONFIG[key].stages


def test_a_retired_parameter_is_dropped_without_a_warning(caplog):
    """Every saved Trench config carries ``align_reference``, retired with the
    alignment to the legacy ref_PositionReady.tif; a key nobody recognises
    still warns."""
    saved = MillTrenchTaskConfig(charge_neutralisation=False).to_dict()
    saved["align_reference"] = True
    saved["charge_neutralistion"] = True

    with caplog.at_level(logging.WARNING):
        loaded = MillTrenchTaskConfig.from_dict(saved)

    (warning,) = _unknown_field_warnings(caplog)
    assert "'charge_neutralistion'" in warning
    assert not hasattr(loaded, "align_reference")
    assert loaded.charge_neutralisation is False


def test_perforation_mills_a_two_by_five_circle_array_unless_told_otherwise():
    (stage,) = MillPerforationTaskConfig().milling[PERFORATION_KEY].stages
    assert stage.pattern.name == "ArrayPattern"
    assert (
        stage.pattern.n_columns,
        stage.pattern.n_rows,
        stage.pattern.use_circle,
    ) == (
        2,
        5,
        True,
    )

    custom = MillPerforationTaskConfig(
        milling={"custom": DEFAULT_MILLING_CONFIG[PERFORATION_KEY]}
    )
    assert list(custom.milling) == ["custom"], "only an empty milling is filled"
