"""The rules every stage and beam driver follows, run against every driver with a fake
SDK (`tests/fixtures/fake_drivers.py`). docs/developers/devices.md lists them under
"What a stage and a beam promise"; each rule there names its test here.

These use the device API only, so they outlive the microscope's old forwarding
methods that `tests/test_microscope_contract.py` still pins. A driver that breaks a
rule says so in its `FakeDriver.known_gaps`, with the reason, by test name.
"""

import math
import numbers
from typing import Any, List, Optional

import pytest

from fibsem.devices.beam import Beam
from fibsem.devices.core import ParameterReadOnly
from fibsem.devices.stage import StageLimitError
from fibsem.structures.params import RangeLimit
from fibsem.structures.settings import BeamType, FibsemStagePosition, Point
from tests.fixtures import fake_drivers
from tests.fixtures.fake_drivers import FAKE_DRIVERS

BEAMS = [BeamType.ELECTRON, BeamType.ION]

# Every parameter a beam may have; each test skips the ones a beam has not got.
BEAM_PARAMETERS = sorted(Beam.declared_parameters())

# What the scan commands set, not a write.
NOT_WRITTEN = {"scanning_mode", "live"}


@pytest.fixture(params=sorted(FAKE_DRIVERS))
def driver(request) -> str:
    # the test's name without the driver: test_x[Tescan] is test_x
    name = request.node.name.replace(f"[{request.param}]", "")
    gap = FAKE_DRIVERS[request.param].known_gaps.get(
        name.replace(f"{request.param}-", "", 1)
    )
    if gap is not None:
        request.applymarker(pytest.mark.xfail(strict=True, reason=gap))
    return request.param


@pytest.fixture
def microscope(driver, monkeypatch):
    return fake_drivers.connect(driver, monkeypatch)


def _xyzrt(position: FibsemStagePosition) -> List[Optional[float]]:
    return [getattr(position, axis) for axis in FibsemStagePosition.AXES]


def _same_place(a: FibsemStagePosition, b: FibsemStagePosition) -> bool:
    pairs = [(x, y) for x, y in zip(_xyzrt(a), _xyzrt(b)) if x is not None]
    return all(y is not None and math.isclose(x, y, abs_tol=1e-9) for x, y in pairs)


def _inside(stage, fraction: float) -> FibsemStagePosition:
    """A position *fraction* of the way along each axis's limits, or, on an axis with
    none, within a millimetre of where it is."""
    now = stage.position.get_value()
    target = {}
    for name in stage.axes:
        low, high = stage.axes[name].limits.min, stage.axes[name].limits.max
        bounded = math.isfinite(low) and math.isfinite(high)
        # an unbounded axis moves a little either side of where it is
        nearby = getattr(now, name) + (fraction - 0.5) * 2e-3
        target[name] = low + fraction * (high - low) if bounded else nearby
    return FibsemStagePosition(**target)


# ---------------------------------------------------------------------------
# The stage
# ---------------------------------------------------------------------------


def test_the_stage_has_limits_and_is_inside_them(microscope):
    """Every axis has finite limits from the instrument, and the stage reads inside
    them."""
    stage = microscope.stage
    position = stage.position.get_value()
    assert len(stage.axes) > 0
    for name in stage.axes:
        limits = stage.axes[name].limits
        assert math.isfinite(limits.min) and math.isfinite(limits.max), name
        assert limits.min < limits.max, name
        assert limits.min <= getattr(position, name) <= limits.max, name


def test_a_move_returns_where_the_stage_reads(microscope):
    """Both moves return the position read back after the move, not the target."""
    stage = microscope.stage
    returned = stage.move_absolute(_inside(stage, 0.4))
    assert _same_place(returned, stage.position.get_value())
    returned = stage.move_relative(FibsemStagePosition(x=1e-5, y=-1e-5))
    assert _same_place(returned, stage.position.get_value())


def test_a_move_arrives(microscope):
    stage = microscope.stage
    target = _inside(stage, 0.4)
    assert _same_place(target, stage.move_absolute(target))
    before = stage.position.get_value()
    after = stage.move_relative(FibsemStagePosition(x=1e-5, y=-1e-5))
    assert after.x == pytest.approx(before.x + 1e-5, abs=1e-9)
    assert after.y == pytest.approx(before.y - 1e-5, abs=1e-9)


def test_axes_left_none_stay_put(microscope):
    stage = microscope.stage
    stage.move_absolute(_inside(stage, 0.4))
    before = stage.position.get_value()
    after = stage.move_absolute(FibsemStagePosition(x=_inside(stage, 0.6).x))
    for axis in stage.axes:
        if axis != "x":
            assert getattr(after, axis) == pytest.approx(getattr(before, axis)), axis


def test_a_move_outside_the_limits_is_refused_and_moves_nothing(microscope):
    stage = microscope.stage
    before = stage.position.get_value()
    beyond = stage.axes["x"].limits.max + 1e-3
    with pytest.raises(StageLimitError, match="x"):
        stage.move_absolute(FibsemStagePosition(x=beyond))
    assert _same_place(before, stage.position.get_value())


def test_a_move_says_so_once(microscope):
    """``position.changed`` fires once for a move, and an axis's ``changed`` only
    when that axis moved."""
    stage = microscope.stage
    stage.move_absolute(_inside(stage, 0.4))
    moves, x_moves, y_moves = [], [], []
    stage.position.changed.connect(moves.append)
    stage.axes["x"].changed.connect(x_moves.append)
    stage.axes["y"].changed.connect(y_moves.append)
    stage.move_absolute(FibsemStagePosition(x=_inside(stage, 0.6).x))
    assert len(moves) == 1
    assert len(x_moves) == 1
    assert y_moves == []


# ---------------------------------------------------------------------------
# The beams
# ---------------------------------------------------------------------------


def _parameters(microscope, beam_type, settable: bool = False):
    beam = microscope.beams.get(beam_type)
    if beam is None:
        pytest.skip(f"no {beam_type.name} beam")
    return [
        p
        for name, p in sorted(beam.parameters.items())
        if not settable or (p.settable and name not in NOT_WRITTEN)
    ]


def _another_value(param) -> Any:
    """A value *param* allows that differs from the one it has, or None."""
    current = param.get_value()
    if param.choices:
        others = [c for c in param.choices if c != current]
        return others[0] if others else None
    limits = param.limits
    if isinstance(limits, RangeLimit) and isinstance(current, numbers.Real):
        if isinstance(current, bool):
            return not current
        value = limits.min + 0.37 * (limits.max - limits.min)
        return int(value) if isinstance(current, int) else value
    if isinstance(current, bool):
        return not current
    return None


def _reads_back(param, written, read, tolerance: Optional[float]) -> bool:
    if isinstance(written, Point):
        return (read.x, read.y) == pytest.approx(
            (written.x, written.y), rel=tolerance or 1e-6, abs=1e-12
        )
    if isinstance(written, numbers.Real) and not isinstance(written, bool):
        return read == pytest.approx(written, rel=tolerance or 1e-6)
    return read == written


def _parameter(microscope, beam_type, name: str, settable: bool = False):
    """The beam's parameter *name*; skips where the beam or the parameter is not
    there (or, if asked, cannot be set)."""
    beam = microscope.beams.get(beam_type)
    if beam is None or name not in beam.parameters:
        pytest.skip(f"the {beam_type.name} beam has no {name}")
    param = beam.parameters[name]
    if settable and (not param.settable or name in NOT_WRITTEN):
        pytest.skip(f"the {beam_type.name} beam's {name} is not written")
    return param


@pytest.mark.parametrize("name", BEAM_PARAMETERS)
@pytest.mark.parametrize("beam_type", BEAMS)
def test_a_parameter_the_beam_has_reads_a_value(microscope, beam_type, name):
    """A parameter is bound only where the instrument has it, so a bound one never
    reads None: absent is unbound, never None."""
    assert _parameter(microscope, beam_type, name).get_value() is not None


@pytest.mark.parametrize("name", BEAM_PARAMETERS)
@pytest.mark.parametrize("beam_type", BEAMS)
def test_a_reading_is_one_the_parameter_allows(microscope, beam_type, name):
    """What a settable parameter reads is inside its limits, and one of its choices
    where it lists them."""
    param = _parameter(microscope, beam_type, name, settable=True)
    value = param.get_value()
    if param.choices:
        assert value in param.choices
    limits = param.limits
    if (
        isinstance(limits, RangeLimit)
        and isinstance(value, numbers.Real)
        and not isinstance(value, bool)
    ):
        assert limits.min <= value <= limits.max


@pytest.mark.parametrize("name", BEAM_PARAMETERS)
@pytest.mark.parametrize("beam_type", BEAMS)
def test_a_written_value_reads_back(microscope, driver, beam_type, name):
    """``set_value`` writes, and a read straight after gets the value written (within
    the step the instrument sets it to)."""
    param = _parameter(microscope, beam_type, name, settable=True)
    value = _another_value(param)
    if value is None:
        pytest.skip(f"{name} has no other value to write")
    written = param.set_value(value)
    tolerance = FAKE_DRIVERS[driver].tolerances.get(name)
    assert _reads_back(param, written, param.get_value(), tolerance)


@pytest.mark.parametrize("beam_type", BEAMS)
def test_a_write_to_one_beam_leaves_the_other_alone(microscope, beam_type):
    other_type = BeamType.ION if beam_type is BeamType.ELECTRON else BeamType.ELECTRON
    other = microscope.beams.get(other_type)
    if other is None:
        pytest.skip(f"no {other_type.name} beam")
    before = {name: p.get_value() for name, p in other.parameters.items()}
    for param in _parameters(microscope, beam_type, settable=True):
        value = _another_value(param)
        if value is not None:
            param.set_value(value)
    after = {name: p.get_value() for name, p in other.parameters.items()}
    changed = [name for name in before if before[name] != after[name]]
    assert not changed, changed


@pytest.mark.parametrize("beam_type", BEAMS)
def test_a_read_only_parameter_refuses_a_write(microscope, beam_type):
    read_only = [p for p in _parameters(microscope, beam_type) if not p.settable]
    if not read_only:
        pytest.skip(f"every {beam_type.name} beam parameter is settable")
    for param in read_only:
        with pytest.raises(ParameterReadOnly):
            param.set_value(param.get_value())


@pytest.mark.parametrize("beam_type", BEAMS)
@pytest.mark.parametrize(
    "parameter,on,off",
    [("on", "turn_on", "turn_off"), ("blanked", "blank", "unblank")],
)
def test_switches_are_two_commands_not_a_toggle(
    microscope, beam_type, parameter, on, off
):
    """Turning a beam on, or blanking it, twice leaves it on, or blanked: each state
    has its own command, and repeating one changes nothing."""
    beam = microscope.beams.get(beam_type)
    if beam is None or parameter not in beam.parameters:
        pytest.skip(f"the {beam_type.name} beam has no {parameter}")
    states = []
    for command in (on, on, off, off, on):
        getattr(beam, command)()
        states.append(beam.parameters[parameter].get_value())
    assert states == [True, True, False, False, True]


def test_every_driver_runs_these_rules():
    """A built-in driver with a whole-microscope fake runs this file."""
    assert set(FAKE_DRIVERS) == set(fake_drivers.built_in_packages()) - set(
        fake_drivers.PENDING
    )
