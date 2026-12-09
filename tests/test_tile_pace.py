"""How long an overview tile takes here, from measured runs (`tiling.pace`)."""

import pytest

from fibsem.imaging.tiling import pace


@pytest.fixture(autouse=True)
def _no_past_runs(monkeypatch):
    monkeypatch.setattr(pace, "_beyond_scan", {})


def test_no_estimate_before_a_run_is_measured():
    assert pace.seconds_beyond_scan("ELECTRON") is None
    assert pace.estimate_run("ELECTRON", tiles=15, scan_time_per_tile=1.6) is None


def test_a_run_s_tiles_set_the_next_estimate():
    """A real 3 x 5: tiles 15 s apart in a row, 34 s at a row change, 1.6 s scans."""
    intervals = [15.0] * 4 + [34.0] + [15.0] * 4 + [34.0] + [15.0] * 4

    pace.record_run("ELECTRON", intervals, scan_time=1.6)

    beyond = sum(intervals) / len(intervals) - 1.6
    assert pace.seconds_beyond_scan("ELECTRON") == pytest.approx(beyond)
    assert pace.estimate_run("ELECTRON", 15, 1.6) == pytest.approx(15 * (1.6 + beyond))
    # Per beam: the FIB has not been measured.
    assert pace.estimate_run("ION", 15, 1.6) is None


def test_one_interval_says_nothing():
    pace.record_run("ELECTRON", [40.0], scan_time=1.0)

    assert pace.seconds_beyond_scan("ELECTRON") is None
