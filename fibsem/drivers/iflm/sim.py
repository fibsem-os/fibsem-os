"""Simulated iFLM hardware, at the level of the wire: what stands in for the serial
ports, the piezo's connection and the camera when an entry says ``simulated: true``,
and in the tests.

Each answers the commands its controller sends, moves at once, and keeps what it was
sent (``sent``) for a test to read.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from fibsem.drivers.iflm import faulhaber, smaract
from fibsem.drivers.iflm.settings import MAX_PIXEL_VALUE, SENSOR_ROI, IflmSettings


class SimSerial:
    """A serial port whose other end is `answer`."""

    def __init__(self) -> None:
        self._waiting = b""
        self.sent: List[bytes] = []
        self.closed = False

    def answer(self, data: bytes) -> bytes:
        return b""

    def write(self, data: bytes) -> int:
        self.sent.append(bytes(data))
        self._waiting += self.answer(bytes(data))
        return len(data)

    def flush(self) -> None:
        pass

    def read(self, size: int = 1) -> bytes:
        data, self._waiting = self._waiting[:size], self._waiting[size:]
        return data

    def read_all(self) -> bytes:
        return self.read(len(self._waiting))

    def readline(self) -> bytes:
        end = self._waiting.find(b"\n")
        return self.read(end + 1 if end >= 0 else len(self._waiting))

    def reset_input_buffer(self) -> None:
        self._waiting = b""

    def reset_output_buffer(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True

    @property
    def lines(self) -> List[str]:
        """What was sent, as text lines."""
        return [data.decode("ascii").strip() for data in self.sent]


class SimCoolLed(SimSerial):
    """The light source: each channel's intensity in percent, and whether it is on."""

    def __init__(self) -> None:
        super().__init__()
        self.intensity: Dict[str, float] = {}
        self.on: Dict[str, bool] = {}

    @property
    def lit(self) -> Dict[str, float]:
        """The intensity of each channel that is giving light, by letter."""
        return {
            letter: value
            for letter, value in self.intensity.items()
            if self.on.get(letter) and value > 0
        }

    def answer(self, data: bytes) -> bytes:
        text = data.decode("ascii").strip()
        if text == "CSF":
            self.on = {letter: False for letter in self.on}
        elif text.startswith("X") or text == "C?":
            return b"SIM\r\n"
        elif len(text) >= 3 and text[0] == "C":
            letter, rest = text[1], text[2:]
            if rest == "N":
                self.on[letter] = True
            elif rest == "F":
                self.on[letter] = False
            elif rest.startswith("IX"):
                self.intensity[letter] = int(rest[2:]) / 10.0
            elif rest.startswith("I"):
                self.intensity[letter] = float(int(rest[1:]))
            else:
                return b"Invalid Command!\r\n"
        else:
            return b"Invalid Command!\r\n"
        return b"OK\r\n"


class SimAsciiFilter(SimSerial):
    """The older filter drive."""

    def __init__(self) -> None:
        super().__init__()
        self.position = 12345  # wherever it was left: unknown until homed
        self._target = 0
        self.enabled = False

    def answer(self, data: bytes) -> bytes:
        text = data.decode("ascii").strip()[1:]
        reply = "OK"
        if text == "GTYP":
            reply = faulhaber.ASCII_TYPE
        elif text == "GSER":
            reply = "0001"
        elif text == "POS":
            reply = str(self.position)
        elif text == "OST":
            reply = str(faulhaber.AsciiFilterSwitcher.POSITION_REACHED)
        elif text in ("EN", "DI"):
            self.enabled = text == "EN"
        elif text == "GOHOSEQ":
            self.position = 0
        elif text.startswith("LA"):
            self._target = int(text[2:])
        elif text == "M":
            self.position = self._target
        return (reply + "\r\n").encode("ascii")


class SimBinaryFilter(SimSerial):
    """The newer filter drive."""

    def __init__(self) -> None:
        super().__init__()
        self.position = 12345
        self.objects: Dict[int, int] = {}
        self._status = 0

    def answer(self, data: bytes) -> bytes:
        node, command = data[2], data[3]
        index = int.from_bytes(data[4:6], "little")
        head = bytes([node, command]) + data[4:7]
        drive = faulhaber.BinaryFilterSwitcher
        if command == drive.WRITE:
            value = int.from_bytes(data[7:-2], "little", signed=True)
            self.objects[index] = value
            if index == drive.CONTROLWORD:
                self._control(value)
            return faulhaber.frame(head)
        if index == drive.STATUSWORD:
            value = self._status.to_bytes(2, "little")
        elif index == drive.POSITION:
            value = self.position.to_bytes(4, "little", signed=True)
        elif index == 0x1008:
            value = b"SIM MC"
        else:
            value = (1).to_bytes(4, "little")
        return faulhaber.frame(head + value)

    def _control(self, word: int) -> None:
        drive = faulhaber.BinaryFilterSwitcher
        mode = self.objects.get(drive.MODE)
        if word == 0x1F and mode == 6:
            self.position = 0
            self._status |= drive.HOMING_ATTAINED
        elif word == 0x3F and mode == 1:
            self.position = self.objects[drive.TARGET]
            self._status |= drive.TARGET_REACHED


class SimFilterPort:
    """The filter switcher's port: one drive that answers only at its own baud rate,
    as `open_filter_switcher` finds it."""

    def __init__(self, binary: bool = True):
        self.drive: SimSerial = SimBinaryFilter() if binary else SimAsciiFilter()
        self._baudrate = (
            faulhaber.BINARY_BAUDRATE if binary else faulhaber.ASCII_BAUDRATE
        )

    def open(self, baudrate: int) -> SimSerial:
        return self.drive if baudrate == self._baudrate else SimSerial()


class SimPiezoLine:
    """The piezo controller's connection: one channel that reaches any target at
    once, and its end stop on a move beyond it."""

    END_STOP_AT = -250_000_000

    def __init__(self) -> None:
        self.sent: List[str] = []
        self.position = 1_000_000_000  # wherever it was left: unknown until referenced
        self.limit = 0
        self.at_end_stop = False
        self.closed = False

    def open(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True

    def send(self, line: str) -> None:
        self.sent.append(line)
        command, _, argument = line.lstrip(":").partition(" ")
        if command.startswith("MOVE"):
            target = int(argument)
            if target == smaract.BEYOND_END_STOP:
                self.position, self.at_end_stop = self.END_STOP_AT, True
                return
            if self.limit > 0:
                target = min(target, self.limit)
            self.position, self.at_end_stop = target, False
        elif command.endswith(":POS"):
            self.position = int(argument)
        elif command.endswith(":RLIMIT:MAX"):
            self.limit = int(argument)

    def query(self, line: str) -> str:
        self.sent.append(line)
        command = line.lstrip(":")
        if command.endswith(":POS?"):
            return str(self.position)
        if command.endswith(":STAT?"):
            return str(smaract.END_STOP if self.at_end_stop else 0)
        if command == "SYST:ERR:COUN?":
            return "0"
        return "SIM"


class SimCamera:
    """The camera: `basler.BaslerCamera`'s settings and frames, with noise for an
    image."""

    def __init__(self) -> None:
        self._exposure = 100_000.0
        self._gain = 0.0
        self._binning = 1
        self._roi = SENSOR_ROI[1]
        self.is_live = False
        self.is_open = False
        self.frames = 0

    def open(self) -> None:
        self.is_open = True

    def close(self) -> None:
        self.is_open = self.is_live = False

    def identity(self) -> Dict[str, str]:
        return {"model": "simulated", "serial": "0"}

    def exposure(self) -> float:
        return self._exposure

    def set_exposure(self, microseconds: float) -> None:
        low, high = self.exposure_range()
        self._exposure = min(max(float(microseconds), low), high)

    def exposure_range(self) -> Tuple[float, float]:
        return (20.0, 10_000_000.0)

    def gain(self) -> float:
        return self._gain

    def set_gain(self, gain: float) -> None:
        low, high = self.gain_range()
        self._gain = min(max(float(gain), low), high)

    def gain_range(self) -> Tuple[float, float]:
        return (0.0, 24.0)

    def black_level(self) -> float:
        return 0.0

    def binning(self) -> int:
        return self._binning

    def size(self) -> Tuple[int, int]:
        return self._roi[2], self._roi[3]

    def set_binning(self, binning: int, roi: Tuple[int, int, int, int]) -> None:
        self._binning, self._roi = int(binning), tuple(roi)

    def grab(self) -> np.ndarray:
        self.frames += 1
        width, height = self.size()
        return np.random.randint(
            0, MAX_PIXEL_VALUE + 1, size=(height, width), dtype=np.uint16
        )

    def start_live(self) -> None:
        self.is_live = True

    def stop_live(self) -> None:
        self.is_live = False

    def next_frame(self) -> np.ndarray:
        return self.grab()


class Simulation:
    """One simulated iFLM: what each controller is connected to."""

    def __init__(self, binary_filter: bool = True):
        self.led = SimCoolLed()
        self.filter_port = SimFilterPort(binary_filter)
        self.piezo = SimPiezoLine()
        self.camera = SimCamera()

    def serial(self, settings: IflmSettings) -> Any:
        """A serial factory (``transport.SerialFactory``) for *settings*' ports."""

        def factory(port: str, baudrate: int, timeout: float) -> SimSerial:
            if port == settings.led_port:
                return self.led
            return self.filter_port.open(baudrate)

        return factory

    @property
    def filter(self) -> Any:
        return self.filter_port.drive
