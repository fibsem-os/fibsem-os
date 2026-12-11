"""When the watchdog steps in for an agent gone silent (`harness.watchdog`)."""

from fibsem.ai.agent.harness import watchdog as dog_mod
from fibsem.ai.agent.harness.watchdog import CHECK, RESTART, TELL, Watchdog


def _dog():
    return Watchdog(60.0, restart_s=10.0, restarts_max=2)


def test_nothing_owed_is_never_stuck():
    dog = _dog()
    assert dog.step(1000.0, owed=False, heard=0.0) is None


def test_a_silent_turn_is_checked_once_the_limit_passes():
    dog = _dog()
    assert dog.step(100.0, owed=True, heard=90.0) is None
    assert dog.step(159.0, owed=True, heard=90.0) is None
    assert dog.step(160.0, owed=True, heard=90.0) == CHECK


def test_the_silence_counts_from_when_the_turn_was_owed():
    """An agent asleep for hours owes nothing: a line that comes now is not
    an hour overdue."""
    dog = _dog()
    assert dog.step(10_000.0, owed=True, heard=0.0) is None
    assert dog.step(10_059.0, owed=True, heard=0.0) is None
    assert dog.step(10_060.0, owed=True, heard=0.0) == CHECK


def test_after_a_check_the_cli_heard_starts_the_watch_again():
    dog = _dog()
    assert dog.step(0.0, owed=True, heard=0.0) is None
    assert dog.step(60.0, owed=True, heard=0.0) == CHECK
    dog.checked(60.0)
    assert dog.step(65.0, owed=True, heard=0.0) is None
    assert dog.step(66.0, owed=True, heard=65.0) is None
    assert dog.checked_at is None


def test_still_silent_after_a_check_restarts_then_tells_once_the_restarts_are_used():
    dog = _dog()
    for n in (1, 2):
        start = 1000.0 * n
        assert dog.step(start, owed=True, heard=0.0) is None
        assert dog.step(start + 60, owed=True, heard=0.0) == CHECK
        dog.checked(start + 60)
        assert dog.step(start + 65, owed=True, heard=0.0) is None
        assert dog.step(start + 70, owed=True, heard=0.0) == RESTART
        assert dog.restarted() == n
    assert dog.step(3000.0, owed=True, heard=0.0) is None
    assert dog.step(3060.0, owed=True, heard=0.0) == CHECK
    dog.checked(3060.0)
    assert dog.step(3070.0, owed=True, heard=0.0) == TELL
    dog.told = True
    assert dog.step(3080.0, owed=True, heard=0.0) is None


def test_the_facts_name_the_clis_last_line_and_the_lines_waiting():
    said = dog_mod.facts(
        [{"kind": "step", "text": "beam_acquire_image  SEM", "at": None}], 3
    )
    assert "was step: beam_acquire_image SEM" in said
    assert "3 watcher line(s) were waiting" in said
    assert dog_mod.facts([], 0) == "0 watcher line(s) were waiting for you."


def test_a_question_waiting_behind_a_turn_is_due_once():
    questions = dog_mod.Questions(wait_s=600)
    assert questions.due(0.0) is None
    questions.came("PROPOSAL item=01 task=setup", 100.0)
    questions.came("PROPOSAL item=02 task=setup", 300.0)
    assert questions.due(650.0) is None
    said = questions.due(700.0)
    assert said.startswith("QUESTION WAITING: the workflow asked 10 min ago")
    assert "item=01" in said and "item=02" in said
    assert questions.due(900.0) is None
    # Given to the agent: a new one counts afresh.
    questions.given()
    questions.came("PROPOSAL item=03 task=polish", 1000.0)
    assert questions.due(1500.0) is None
    assert "item=03" in questions.due(1600.0)
