"""The iFLM's controllers against simulated hardware: what each sends, and what it
makes of the answers."""

import os

import pytest

from fibsem.drivers.iflm import faulhaber, smaract
from fibsem.drivers.iflm.coolled import open_coolled
from fibsem.drivers.iflm.faulhaber import open_filter_switcher
from fibsem.drivers.iflm.sim import SimCoolLed, SimFilterPort, SimPiezoLine
from fibsem.drivers.iflm.smaract import SmarActPositioner
from fibsem.drivers.iflm.transport import ControllerError

CHANNELS = {385: "C", 470: "B", 565: "D", 625: "A"}


def _led():
    port = SimCoolLed()
    return open_coolled(lambda *_: port, "COM3", CHANNELS, settle=0.0), port


def test_the_light_source_starts_with_every_channel_zero_and_off():
    _, port = _led()
    assert port.lines == ["C?", "CCI0", "CBI0", "CDI0", "CAI0", "CSF"]


def test_a_band_is_set_in_whole_percent_then_switched_on():
    led, port = _led()
    sent = led.on(470, 35.7)
    assert sent == 36.0
    assert port.lines[-2:] == ["CBI36", "CBN"]
    assert port.lit == {"B": 36.0}


def test_a_low_intensity_is_set_in_tenths_of_a_percent():
    led, port = _led()
    assert led.on(625, 1.57) == 1.6
    assert port.lines[-2:] == ["CAIX16", "CAN"]


def test_an_intensity_is_not_a_step_short_for_floating_point():
    led, port = _led()
    assert led.on(470, 0.29 * 100) == 29.0
    assert led.on(625, 0.011 * 100) == 1.1


def test_a_band_the_light_source_does_not_have_is_refused():
    led, port = _led()
    before = list(port.lines)
    with pytest.raises(ValueError, match="no 488 nm band"):
        led.on(488, 10)
    assert port.lines == before


def test_closing_the_light_source_leaves_it_dark_and_frees_the_port():
    led, port = _led()
    led.on(565, 50)
    led.close()
    assert port.lit == {}
    assert port.closed


def test_a_refused_command_is_an_error():
    led, _ = _led()
    with pytest.raises(ControllerError, match="refused"):
        led.command("Q")


def _switcher(binary):
    port = SimFilterPort(binary)
    opened = []

    def factory(name, baudrate, timeout):
        opened.append(baudrate)
        return port.open(baudrate)

    switcher = open_filter_switcher(factory, "COM6", 19, delay=0.0, poll=0.0)
    return switcher, port.drive, opened


def test_the_older_filter_drive_is_found_at_its_own_baud_rate():
    switcher, _, opened = _switcher(binary=False)
    assert isinstance(switcher, faulhaber.AsciiFilterSwitcher)
    assert opened == [faulhaber.ASCII_BAUDRATE]


def test_the_newer_filter_drive_is_found_when_the_older_does_not_answer():
    switcher, _, opened = _switcher(binary=True)
    assert isinstance(switcher, faulhaber.BinaryFilterSwitcher)
    assert opened == [faulhaber.ASCII_BAUDRATE, faulhaber.BINARY_BAUDRATE]


def test_no_filter_drive_answering_is_an_error():
    from fibsem.drivers.iflm.sim import SimSerial

    with pytest.raises(ControllerError, match="no filter switcher answered"):
        open_filter_switcher(lambda *_: SimSerial(), "COM6", 19, delay=0.0, poll=0.0)


@pytest.mark.parametrize("binary", [False, True])
def test_the_filter_drive_moves_only_once_homed(binary):
    switcher, drive, _ = _switcher(binary)
    before = drive.position
    with pytest.raises(ControllerError, match="not homed"):
        switcher.move_to(1060)
    assert drive.position == before

    switcher.home()
    assert drive.position == 0
    switcher.move_to(-34154)
    assert switcher.position() == -34154
    assert switcher.is_at(-34154 + faulhaber.POSITION_TOLERANCE)
    assert not switcher.is_at(1060)


def test_the_older_drive_takes_its_commands_as_text():
    switcher, drive, _ = _switcher(binary=False)
    switcher.home()
    switcher.move_to(1060)
    commands = [line for line in drive.lines if line not in ("0OST", "0GTYP")]
    assert commands == ["0DI", "0EN", "0GOHOSEQ", "0EN", "0LA1060", "0M"]


def test_a_binary_frame_carries_its_length_and_checksum():
    # A read of the statusword (0x6041) from node 1.
    payload = bytes([1, 1, 0x41, 0x60, 0])
    sent = faulhaber.frame(payload)
    assert sent[:2] == b"S\x07" and sent[-1:] == b"E"
    assert sent[2:-2] == payload
    assert sent[-2] == faulhaber.crc8(sent[1:-2])


def test_a_corrupt_binary_reply_is_an_error():
    switcher, drive, _ = _switcher(binary=True)
    answer = drive.answer
    drive.answer = lambda data: answer(data)[:-2] + b"\x00E"
    with pytest.raises(ControllerError, match="corrupt"):
        switcher.position()


def test_a_fault_ends_a_filter_move():
    switcher, drive, _ = _switcher(binary=True)
    switcher.home()
    drive._status = faulhaber.BinaryFilterSwitcher.FAULT
    drive._control = lambda word: None
    with pytest.raises(ControllerError, match="fault"):
        switcher.move_to(1060)


def _positioner():
    line = SimPiezoLine()
    return SmarActPositioner(line, 0, poll=0.0, reference_poll=0.0), line


def test_the_objective_moves_only_once_referenced():
    positioner, line = _positioner()
    with pytest.raises(ControllerError, match="not referenced"):
        positioner.move_to(100_000_000)
    assert not [sent for sent in line.sent if sent.startswith(":MOVE")]


def test_a_reference_run_zeroes_the_end_stop_and_sets_the_range_limit():
    positioner, line = _positioner()
    positioner.reference(3_750_000_000)
    assert positioner.referenced
    assert line.position == 0
    assert line.limit == 3_750_000_000
    sent = [s for s in line.sent if not s.endswith("?")]
    assert sent == [
        ":STOP0 ",
        # the limit is cleared first, or it would end the run short of the stop
        ":CHAN0:RLIMIT:MAX 0",
        ":CHAN0:MMOD 1",
        f":CHAN0:VEL {smaract.TRAVEL_VELOCITY}",
        f":CHAN0:ACC {smaract.ACCELERATION}",
        f":MOVE0 {smaract.BEYOND_END_STOP}",
        ":CHAN0:POS 0",
        ":CHAN0:RLIMIT:MAX 3750000000",
    ]


def test_a_move_towards_the_sample_ends_at_the_approach_speed():
    positioner, line = _positioner()
    positioner.reference(3_750_000_000)
    line.sent.clear()
    assert positioner.move_to(700_000_000) == 700_000_000
    speeds = [s for s in line.sent if ":VEL" in s]
    assert speeds[-1] == f":CHAN0:VEL {smaract.APPROACH_VELOCITY}"
    moves = [s for s in line.sent if s.startswith(":MOVE")]
    assert set(moves) == {":MOVE0 700000000"}


def test_a_move_away_from_the_sample_runs_at_the_travel_speed():
    positioner, line = _positioner()
    positioner.reference(3_750_000_000)
    positioner.move_to(700_000_000)
    line.sent.clear()
    positioner.move_to(0)
    assert [s for s in line.sent if ":VEL" in s] == [
        f":CHAN0:VEL {smaract.TRAVEL_VELOCITY}"
    ]


def test_a_move_that_ends_short_of_its_target_is_an_error():
    positioner, line = _positioner()
    positioner.reference(1_000_000_000)
    with pytest.raises(ControllerError):
        positioner.move_to(2_000_000_000)


def test_a_fault_is_reported_by_name():
    positioner, line = _positioner()
    positioner.reference(3_750_000_000)
    line.query = lambda command: "8192" if "STAT" in command else "0"
    with pytest.raises(ControllerError, match="positioner overload"):
        positioner.move_to(100_000_000)


def test_the_camera_on_pylons_emulated_camera():
    """Exposure, binning with its region, single frames and live view, on the camera
    pylon emulates: the calls the driver makes are ones pylon accepts."""
    os.environ.setdefault("PYLON_CAMEMU", "1")
    pytest.importorskip("pypylon")
    from fibsem.drivers.iflm.basler import BaslerCamera
    from fibsem.drivers.iflm.settings import SENSOR_ROI

    camera = BaslerCamera()
    camera.open()
    try:
        for binning, roi in SENSOR_ROI.items():
            camera.set_binning(binning, roi)
            assert camera.binning() == binning
            assert camera.size() == roi[2:]
            assert camera.grab().shape == (roi[3], roi[2])
        camera.set_exposure(20_000)
        assert camera.exposure() == 20_000
        low, high = camera.gain_range()
        camera.set_gain(high + 100)
        assert camera.gain() == high

        camera.start_live()
        assert camera.next_frame().shape == (1000, 1000)
        camera.set_binning(1, SENSOR_ROI[1])
        assert camera.is_live
        assert camera.next_frame().shape == (4000, 4000)
        camera.stop_live()
        assert camera.grab().shape == (4000, 4000)
    finally:
        camera.close()
