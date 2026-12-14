"""Every saved structure, built at random, survives a trip through the codec and
JSON: what ``encode`` writes, ``decode`` reads back to the same thing, and the
wire's strict reader accepts it."""

import json
import string
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from fibsem.codec import decode, encode
from fibsem.correlation import structures as correlation
from fibsem.fm import structures as fm
from fibsem.geometry.drawn import DrawnCircle, DrawnLine, DrawnRectangle, DrawnShape
from fibsem.milling.patterning import get_patterns
from fibsem.milling.patterning.base import BasePattern
from fibsem.structures import settings as structures
from fibsem.structures import system

# Numbers as a JSON file holds them: finite, and no wider than a float32 so a
# value doesn't depend on the last digit printed.
FINITE = st.floats(allow_nan=False, allow_infinity=False, width=32)
st.register_type_strategy(float, FINITE)
st.register_type_strategy(
    Path, st.builds(Path, st.text(string.ascii_letters + "/_-.", min_size=1))
)
# A polygon's corners: (n, 2) numbers.
st.register_type_strategy(
    structures.FibsemPolygonSettings,
    st.builds(
        structures.FibsemPolygonSettings,
        vertices=hnp.arrays(
            float, st.tuples(st.integers(3, 8), st.just(2)), elements=FINITE
        ),
    ),
)
# The base is never saved itself, only one of its kinds.
st.register_type_strategy(
    DrawnShape,
    st.one_of(st.builds(DrawnRectangle), st.builds(DrawnCircle), st.builds(DrawnLine)),
)

SAVED = [
    structures.BeamSettings,
    structures.FibsemDetectorSettings,
    structures.FibsemStagePosition,
    structures.FibsemManipulatorPosition,
    structures.FibsemRectangle,
    structures.FibsemRectangleSettings,
    structures.FibsemCircleSettings,
    structures.FibsemLineSettings,
    structures.FibsemPolygonSettings,
    structures.FocusStackSettings,
    structures.GridSlot,
    structures.ImageSettings,
    structures.MicroscopeState,
    structures.MillingAlignment,
    structures.Point,
    structures.ReferenceImageParameters,
    structures.SampleGrid,
    structures.SampleHolder,
    structures.SlotCalibration,
    system.BeamSystemSettings,
    system.FibsemExperimentRef,
    system.FibsemHardwareGeometry,
    system.ManipulatorSystemSettings,
    system.StageDeviceSettings,
    system.SystemInfo,
    correlation.Coordinate,
    correlation.CorrelationPointOfInterest,
    correlation.PointXYZ,
    fm.ChannelSettings,
    fm.FluorescenceConfiguration,
    fm.OverviewParameters,
    fm.ZParameters,
]


# The patterns a protocol can name: what is saved and read back.
PATTERNS = sorted(get_patterns().values(), key=lambda c: c.__name__)

EXAMPLES = settings(
    max_examples=25,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)


def _through_json(data):
    return json.loads(json.dumps(data))


@pytest.mark.parametrize("cls", SAVED, ids=lambda c: c.__name__)
@EXAMPLES
@given(data=st.data())
def test_a_structure_reads_back_as_it_was_written(cls, data):
    value = data.draw(st.from_type(cls))
    written = encode(value)

    read = decode(cls, _through_json(written))

    assert encode(read) == written


@pytest.mark.parametrize("cls", SAVED, ids=lambda c: c.__name__)
@EXAMPLES
@given(data=st.data())
def test_what_is_written_passes_the_strict_reader(cls, data):
    written = _through_json(encode(data.draw(st.from_type(cls))))

    decode(cls, written, strict=True)


@pytest.mark.parametrize("cls", PATTERNS, ids=lambda c: c.__name__)
@EXAMPLES
@given(data=st.data())
def test_a_pattern_reads_back_as_its_own_kind(cls, data):
    written = encode(data.draw(st.from_type(cls)), BasePattern)

    read = decode(BasePattern, _through_json(written))

    assert type(read) is cls
    assert encode(read, BasePattern) == written
