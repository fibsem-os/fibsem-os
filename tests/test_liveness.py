"""One rule for lost and stuck (`fibsem.liveness`): its defaults, this
computer's setting, and the words every part uses."""

import pytest

from fibsem import config, liveness


@pytest.fixture
def prefs(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "USER_PREFERENCES_PATH", tmp_path / "prefs.yaml")
    liveness.forget()
    yield
    liveness.forget()


def _set(**values):
    def change(p):
        for key, value in values.items():
            setattr(p.install.liveness, key, value)

    config.update_user_preferences(change)
    liveness.forget()


def test_lost_is_5_min_and_stuck_20_by_default(prefs):
    assert liveness.lost_s() == 300.0
    assert liveness.stuck_s() == 1200.0


def test_each_computer_may_change_both(prefs):
    _set(lost_min=8.0, stuck_min=45.0)
    assert liveness.lost_s() == 480.0
    assert liveness.stuck_s() == 2700.0


def test_less_than_a_minute_is_taken_as_one(prefs):
    _set(lost_min=0.0, stuck_min=0.1)
    assert liveness.lost_s() == 60.0
    assert liveness.stuck_s() == 60.0


def test_the_words_are_the_same_everywhere(prefs):
    assert liveness.lost_words() == "lost (no answer for 5 min)"
    assert liveness.stuck_words() == "stuck (nothing for 20 min)"
    assert liveness.lost_words(150) == "lost (no answer for 2.5 min)"


def test_an_older_files_changed_hub_grace_becomes_lost():
    old = {"install": {"gateway": {"hub_agent_grace_s": 600.0}}}
    assert config.UserPreferences.from_dict(old).install.liveness.lost_min == 10.0


def test_an_older_files_default_hub_grace_is_the_new_default():
    old = {"install": {"gateway": {"hub_agent_grace_s": 120.0}}}
    assert config.UserPreferences.from_dict(old).install.liveness.lost_min == 5.0


def test_a_liveness_section_wins_over_the_old_grace():
    both = {
        "install": {
            "gateway": {"hub_agent_grace_s": 600.0},
            "liveness": {"lost_min": 7.0},
        }
    }
    assert config.UserPreferences.from_dict(both).install.liveness.lost_min == 7.0
