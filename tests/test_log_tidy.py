"""The experiment's log keeps what happened, not every read-back."""

import logging
import warnings

from fibsem.util.trace import TRACE


def test_a_stage_read_back_is_below_debug(microscope, caplog):
    # The old name still logs while callers move off it.
    with warnings.catch_warnings(), caplog.at_level(logging.DEBUG, "fibsem.microscope"):
        warnings.simplefilter("ignore")
        microscope.get_stage_position()
        microscope.get_state()
    assert not [r for r in caplog.records if "get_" in str(r.msg)]
    with warnings.catch_warnings(), caplog.at_level(TRACE, "fibsem.microscope"):
        warnings.simplefilter("ignore")
        microscope.get_stage_position()
    assert any(
        r.levelname == "TRACE" and "get_stage_position" in str(r.msg)
        for r in caplog.records
    )


def test_a_left_out_playbook_is_said_once(tmp_path, monkeypatch, caplog):
    from fibsem.ai.agent import playbooks
    from fibsem.ai.agent.harness import prompts

    monkeypatch.setattr(prompts, "_LEFT_OUT", set())
    monkeypatch.setattr(playbooks, "available", lambda checkout: ["broken"])

    def load(name, checkout):
        raise playbooks.PlaybookError("no such skill")

    monkeypatch.setattr(playbooks, "load", load)
    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            prompts.session_names(None)
    said = [r for r in caplog.records if "is left out" in r.getMessage()]
    assert len(said) == 1
