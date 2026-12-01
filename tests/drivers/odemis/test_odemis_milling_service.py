"""Odemis milling through the milling service, against the calls it always made.

Each case runs on an ``OdemisThermoMicroscope`` built as it is when created, over the
recording fake client of tests/drivers/odemis/test_odemis_devices.py, through ``microscope.milling``
(OdemisMilling). tests/fixtures/odemis_milling_calls.json holds what the microscope's
own milling code returned and called for the same cases before that code moved into
the service; the service must make the same odemis calls and return the same. What
the service changes on purpose, putting the beam back at the end and the setup order
it shares with AutoScript, is asserted on its own.
"""

import json
from pathlib import Path

import pytest

from fibsem.structures.settings import (
    BeamType,
    FibsemCircleSettings,
    FibsemLineSettings,
    FibsemMillingSettings,
    FibsemRectangleSettings,
    MillingState,
)
from tests.drivers.odemis.test_odemis_devices import (  # noqa: F401
    READS,
    make,
    odemis_cls,
    run,
)

SETTINGS = FibsemMillingSettings(
    milling_current=1e-9,
    milling_voltage=30e3,
    hfw=80e-6,
    application_file="Si-new",
    patterning_mode="Parallel",
)
PATTERNS = [
    FibsemRectangleSettings(
        width=10e-6, height=5e-6, depth=1e-6, centre_x=0, centre_y=0
    ),
    FibsemLineSettings(start_x=0, end_x=1e-6, start_y=0, end_y=0, depth=1e-6),
    FibsemCircleSettings(radius=2e-6, depth=1e-6, centre_x=0, centre_y=0),
]


@pytest.fixture(autouse=True)
def patterning(monkeypatch):
    monkeypatch.setitem(READS, "get_patterning_state", "Idle")
    monkeypatch.setitem(READS, "estimate_milling_time", 12.0)
    monkeypatch.setitem(READS, "create_rectangle", {"id": 1, "time": 1.0})
    monkeypatch.setitem(READS, "create_line", {"id": 2, "time": 1.0})
    monkeypatch.setitem(READS, "create_circle", {"id": 3, "time": 1.0})


with open(Path(__file__).parents[2] / "fixtures" / "odemis_milling_calls.json") as f:
    OLD_CALLS = json.load(f)


def test_odemis_builds_its_milling_service(odemis_cls):
    from fibsem.drivers.odemis.services import OdemisMilling

    microscope = make(odemis_cls)
    assert isinstance(microscope.milling, OdemisMilling)
    assert microscope.milling.ion is microscope.beams[BeamType.ION]
    assert microscope.milling.electron is microscope.beams[BeamType.ELECTRON]


def test_without_an_ion_beam_there_is_no_milling(odemis_cls):
    microscope = make(odemis_cls, ion=False)
    assert microscope.milling is None


def _setup(m):
    m.milling.setup(SETTINGS)


def _draw(m):
    for pattern in PATTERNS:
        m.milling.draw([pattern])


def _run(m):
    m.milling.setup(SETTINGS)
    _draw(m)
    return [
        m.milling.estimate_time()["seconds"],
        m.milling.state.get_value(),
        m.milling.start(),
        m.milling.pause(),
        m.milling.resume(),
        m.stop_milling(),
        m.milling.clear(),
    ]


# The service's first setup reads the beam it will put back; nothing else differs.
SAVES = [
    ["get_high_voltage", ["ion"], {}],
    ["get_beam_current", ["ion"], {}],
    ["get_field_of_view", ["ion"], {}],
]


def _in_the_shared_setup_order(calls):
    """The old calls in the order the shared beam setup (`BeamMilling`) makes them:
    the patterns cleared with the view selected, before the beam conditions, and
    the voltage written before the current, as on AutoScript (the currents a
    ThermoFisher column lists follow its voltage)."""
    names = [call[0] for call in calls]
    first_clear = names.index("clear_patterns")
    calls = list(calls)
    clear = calls.pop(first_clear)
    calls.insert(names.index("set_field_of_view"), clear)
    names = [call[0] for call in calls]
    current, voltage = names.index("set_beam_current"), names.index("set_high_voltage")
    calls[current], calls[voltage] = calls[voltage], calls[current]
    return calls


@pytest.mark.parametrize("call", [_setup, _draw, _run], ids=lambda c: c.__name__)
def test_milling_makes_the_same_odemis_calls(odemis_cls, call):
    ran = run(make(odemis_cls), call)
    result = ran["result"]
    # a voltage write reads the current choices again (they follow the voltage)
    calls = [c for c in ran["calls"] if c[0] != "beam_current_info"]
    # a current write reads the current back: the instrument sets the nearest it has
    calls = [
        c
        for i, c in enumerate(calls)
        if not (
            c[0] == "get_beam_current" and i and calls[i - 1][0] == "set_beam_current"
        )
    ]
    old = OLD_CALLS[call.__name__]
    assert result == old["result"]
    if call is not _draw:
        assert calls[: len(SAVES)] == SAVES
        calls = calls[len(SAVES) :]
        assert calls == _in_the_shared_setup_order(old["calls"])
    else:
        assert calls == old["calls"]


def test_the_state_is_read_on_the_milling_channel(odemis_cls):
    ran = run(make(odemis_cls), lambda m: m.milling.state.get_value())
    assert ran["result"] == repr(MillingState.IDLE)
    assert [c[0] for c in ran["calls"]] == [
        "set_active_view",
        "set_active_device",
        "get_patterning_state",
    ]


WRITES = ("set_high_voltage", "set_beam_current", "set_field_of_view")


def _finish(microscope):
    """The odemis calls ``finish_milling`` makes after a setup, without the reads."""
    microscope.milling.setup(SETTINGS)
    calls = run(microscope, lambda m: m.milling.finish())["calls"]
    return [
        c[:2]
        for c in calls
        if c[0] in (*WRITES, "clear_patterns", "set_patterning_mode")
    ]


def test_finish_milling_puts_the_beam_back(odemis_cls):
    """Setup saves what milling found; finish clears, puts it back, then Serial."""
    microscope = make(odemis_cls)
    assert _finish(microscope) == [
        ["clear_patterns", []],
        ["set_high_voltage", [30000.0, "ion"]],
        ["set_beam_current", [3e-11, "ion"]],
        ["set_field_of_view", [900e-6, "ion"]],
        ["set_patterning_mode", ["Serial"]],
    ]
    assert microscope.milling._saved is None


def test_odemis_mills_with_the_settings_it_says(odemis_cls, monkeypatch):
    from tests.fixtures.milling_reads import fields_setup_reads

    files = ["Si", "Si-ccs"]
    monkeypatch.setitem(READS, "get_available_application_files", files)
    microscope = make(odemis_cls)
    supported = microscope.milling.supported_settings()
    assert list(supported["application_file"].choices) == files
    assert set(supported) == fields_setup_reads(microscope.milling, SETTINGS)
    directions = microscope.milling.supported_pattern_settings()["scan_direction"]
    assert directions.choices == (
        "TopToBottom",
        "BottomToTop",
        "LeftToRight",
        "RightToLeft",
    )
