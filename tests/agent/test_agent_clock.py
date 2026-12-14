"""The time line a prompt ends with when the playbook's ``time_line`` is on:
facts only, never a budget or a countdown."""

from datetime import datetime, timedelta, timezone

from fibsem.ai.agent.harness import clock

ZONE = timezone(timedelta(hours=11))
START = datetime(2026, 12, 11, 21, 30, tzinfo=ZONE)


def test_the_line_says_the_clock_and_how_long_the_run_has_gone():
    line = clock.TimeLine(START).line(now=START + timedelta(hours=5, minutes=42))
    assert line == (
        "Time: Sat 12 Dec 03:12 on this computer; this run started "
        "Fri 11 Dec 21:30 (5 h 42 min ago)."
    )
    assert "budget" not in line and "left" not in line


def test_the_current_step_counts_from_the_first_wake_that_saw_it():
    times = clock.TimeLine(START)
    times.saw_step('"Setup 01"', now=START + timedelta(minutes=10))
    times.saw_step('"Setup 01"', now=START + timedelta(minutes=30))
    line = times.line(now=START + timedelta(minutes=52))
    assert line.endswith("; on the plan's current step since 21:40 (42 min).")
    # A new step starts its own count; no open step says none.
    times.saw_step('"Setup 02"', now=START + timedelta(minutes=55))
    assert "since 22:25 (5 min)" in times.line(now=START + timedelta(hours=1))
    times.saw_step(None)
    assert "current step" not in times.line(now=START + timedelta(hours=1))


def test_only_the_next_deadline_still_ahead_is_named():
    now = START + timedelta(hours=1)
    deadlines = [
        (START + timedelta(minutes=30)).isoformat(),
        (START + timedelta(hours=9, minutes=30)).isoformat(),
        (START + timedelta(hours=3)).isoformat(),
        "not a time",
    ]
    line = clock.TimeLine(START).line(deadlines, now=now)
    assert line.endswith("; the plan's next deadline is Sat 12 Dec 00:30.")


def test_spans_read_as_a_person_says_them():
    assert clock.span(59) == "0 min"
    assert clock.span(40 * 60) == "40 min"
    assert clock.span(3600) == "1 h"
    assert clock.span(5 * 3600 + 12 * 60) == "5 h 12 min"
