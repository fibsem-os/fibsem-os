"""The iFLM's filter switcher: a Faulhaber drive on a serial port.

Two controller generations are fitted, told apart on connecting: one takes ASCII
commands at 9600 baud, the other binary object frames at 115200. Positions are in
motor counts from home, so nothing moves until the drive has been homed.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable, Dict, Optional

from fibsem.drivers.iflm.transport import ControllerError, SerialFactory

logger = logging.getLogger(__name__)

ASCII_BAUDRATE = 9600
BINARY_BAUDRATE = 115200
ASCII_TYPE = "MCDC3002S-RS"
# How far from a position, in counts, the drive still counts as being at it.
POSITION_TOLERANCE = 50


def crc8(data: bytes) -> int:
    """The binary protocol's checksum: CRC-8, polynomial 0xD5, reflected."""
    crc = 0xFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ 0xD5 if crc & 1 else crc >> 1
    return crc


def frame(payload: bytes) -> bytes:
    """*payload* as the binary protocol sends it: S, length, payload, checksum, E."""
    body = bytes([len(payload) + 2]) + payload
    return b"S" + body + bytes([crc8(body)]) + b"E"


class FilterSwitcher:
    """What both generations do; each implements the exchanges."""

    kind = ""

    def __init__(self, io: Any, homing_method: int, delay: float, poll: float):
        self._io = io
        self._homing_method = homing_method
        self._delay = delay
        self._poll = poll
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.homed = False
        """Whether it was homed on this connection: its positions mean nothing
        before."""

    def position(self) -> int:
        raise NotImplementedError

    def identity(self) -> Dict[str, str]:
        raise NotImplementedError

    def _home(self, timeout: float) -> None:
        raise NotImplementedError

    def _move(self, target: int, timeout: float) -> None:
        raise NotImplementedError

    def _disable(self) -> None:
        raise NotImplementedError

    def home(self, timeout: float = 60.0) -> None:
        """Find the drive's home; its positions are counted from there."""
        self._stop.clear()
        self.homed = False
        self._home(timeout)
        self.homed = True

    def move_to(self, target: int, timeout: float = 30.0) -> None:
        if not self.homed:
            raise ControllerError("the filter switcher is not homed")
        self._stop.clear()
        self._move(int(target), timeout)

    def is_at(self, target: int) -> bool:
        return abs(self.position() - target) <= POSITION_TOLERANCE

    def stop(self) -> None:
        """Interrupt a move or a homing run and disable the drive."""
        self._stop.set()
        self._disable()

    def close(self) -> None:
        if self._io is None:
            return
        try:
            self._disable()
        except ControllerError as e:
            logger.warning(f"The filter drive was not disabled on closing: {e}")
        finally:
            io, self._io = self._io, None
            io.close()

    def _wait(self, done: Callable[[], bool], timeout: float, what: str) -> None:
        deadline = time.monotonic() + timeout
        while True:
            if self._stop.is_set():
                raise ControllerError(f"the filter switcher's {what} was stopped")
            if done():
                return
            if time.monotonic() > deadline:
                raise ControllerError(
                    f"the filter switcher's {what} did not finish in {timeout:.0f} s"
                )
            time.sleep(self._poll)

    def _open_io(self) -> Any:
        if self._io is None:
            raise ControllerError("the filter switcher is not connected")
        return self._io


class AsciiFilterSwitcher(FilterSwitcher):
    kind = "MCDC3002S (ASCII)"
    # The operating status bit that says the target position was reached.
    POSITION_REACHED = 1 << 16
    HOMING_RUNNING = 1

    def command(self, mnemonic: str, argument: Optional[int] = None) -> str:
        io = self._open_io()
        text = f"0{mnemonic}{'' if argument is None else int(argument)}"
        with self._lock:
            try:
                io.reset_input_buffer()
                io.reset_output_buffer()
                io.write((text + "\n").encode("ascii"))
                io.flush()
                time.sleep(self._delay * 2)
                reply = io.readline().decode("ascii", "replace").strip()
            except Exception as e:
                raise ControllerError(
                    f"the filter switcher failed on {text!r}: {e}"
                ) from e
        logger.debug(f"filter > {text} | < {reply}")
        return reply

    def _number(self, mnemonic: str) -> int:
        reply = self.command(mnemonic)
        try:
            return int(reply)
        except ValueError:
            raise ControllerError(
                f"the filter switcher answered {reply!r} to {mnemonic}, not a number"
            ) from None

    def position(self) -> int:
        return self._number("POS")

    def identity(self) -> Dict[str, str]:
        return {"type": self.command("GTYP"), "serial": self.command("GSER")}

    def _home(self, timeout: float) -> None:
        self.command("DI")
        self.command("EN")
        self.command("GOHOSEQ")

        def done() -> bool:
            status = self._number("OST")
            return not status & self.HOMING_RUNNING and bool(
                status & self.POSITION_REACHED
            )

        self._wait(done, timeout, "homing")

    def _move(self, target: int, timeout: float) -> None:
        self.command("EN")
        self.command("LA", target)
        self.command("M")
        self._wait(
            lambda: bool(self._number("OST") & self.POSITION_REACHED), timeout, "move"
        )

    def _disable(self) -> None:
        self.command("DI")


class BinaryFilterSwitcher(FilterSwitcher):
    """The newer generation: CANopen objects (CiA 402) in serial frames."""

    kind = "Motion Controller (binary)"
    NODE = 1
    READ, WRITE, ERROR = 1, 2, 3
    CONTROLWORD, STATUSWORD = 0x6040, 0x6041
    MODE, POSITION, TARGET, HOMING_METHOD = 0x6060, 0x6064, 0x607A, 0x6098
    # Homing method 37 takes the present position as home.
    HOME_HERE = 37
    FAULT, TARGET_REACHED = 1 << 3, 1 << 10
    HOMING_ATTAINED, HOMING_ERROR = 1 << 12, 1 << 13

    def read_object(self, index: int, sub: int = 0) -> bytes:
        io = self._open_io()
        what = f"0x{index:04X}.{sub}"
        request = frame(
            bytes([self.NODE, self.READ]) + index.to_bytes(2, "little") + bytes([sub])
        )
        with self._lock:
            try:
                io.reset_input_buffer()
                io.reset_output_buffer()
                io.write(request)
                io.flush()
                time.sleep(self._delay)
                head = io.read(2)
                message = head + io.read(head[1]) if len(head) == 2 else head
            except Exception as e:
                raise ControllerError(
                    f"the filter switcher failed reading {what}: {e}"
                ) from e
        logger.debug(f"filter read {what} | < {message.hex()}")
        if (
            len(message) < 10
            or message[:1] != b"S"
            or message[-1:] != b"E"
            or crc8(message[1:-2]) != message[-2]
        ):
            raise ControllerError(
                f"the filter switcher's reply to {what} is corrupt: {message.hex()}"
            )
        if message[3] == self.ERROR:
            raise ControllerError(
                f"the filter switcher refused {what}: {message[7:-2].hex()}"
            )
        return message[7:-2]

    def write_object(self, index: int, value: int, size: int, sub: int = 0) -> None:
        io = self._open_io()
        request = frame(
            bytes([self.NODE, self.WRITE])
            + index.to_bytes(2, "little")
            + bytes([sub])
            + value.to_bytes(size, "little", signed=True)
        )
        with self._lock:
            try:
                io.reset_input_buffer()
                io.reset_output_buffer()
                io.write(request)
                io.flush()
                # The acknowledgement is left unread; the next exchange discards it.
                time.sleep(self._delay)
            except Exception as e:
                raise ControllerError(
                    f"the filter switcher failed writing 0x{index:04X}: {e}"
                ) from e
        logger.debug(f"filter write 0x{index:04X}.{sub} = {value}")

    def statusword(self) -> int:
        return int.from_bytes(self.read_object(self.STATUSWORD), "little")

    def _running_status(self) -> int:
        """The statusword during a move, which a fault ends."""
        status = self.statusword()
        if status & self.FAULT:
            raise ControllerError(
                f"the filter drive reports a fault (statusword 0x{status:04X})"
            )
        return status

    def position(self) -> int:
        return int.from_bytes(self.read_object(self.POSITION), "little", signed=True)

    def identity(self) -> Dict[str, str]:
        name = self.read_object(0x1008).decode("ascii", "replace").strip("\x00 ")
        serial = int.from_bytes(self.read_object(0x1018, 4), "little")
        return {"type": name, "serial": str(serial)}

    def _home(self, timeout: float) -> None:
        self.write_object(self.CONTROLWORD, 0x06, 2)
        self.write_object(self.CONTROLWORD, 0x0F, 2)
        self.write_object(self.MODE, 6, 1)
        self.write_object(self.HOMING_METHOD, self._homing_method, 1)
        self.write_object(self.CONTROLWORD, 0x1F, 2)

        def done() -> bool:
            status = self._running_status()
            if status & self.HOMING_ERROR:
                raise ControllerError(
                    f"the filter drive's homing failed (statusword 0x{status:04X})"
                )
            return bool(status & self.HOMING_ATTAINED)

        self._wait(done, timeout, "homing")
        self.write_object(self.HOMING_METHOD, self.HOME_HERE, 1)
        self.write_object(self.CONTROLWORD, 0x0F, 2)
        self.write_object(self.CONTROLWORD, 0x1F, 2)

    def _move(self, target: int, timeout: float) -> None:
        self.write_object(self.CONTROLWORD, 0x0F, 2)
        self.write_object(self.MODE, 1, 1)
        self.write_object(self.TARGET, target, 4)
        self.write_object(self.CONTROLWORD, 0x3F, 2)
        self._wait(
            lambda: bool(self._running_status() & self.TARGET_REACHED),
            timeout,
            "move",
        )

    def _disable(self) -> None:
        self.write_object(self.CONTROLWORD, 0x00, 2)


def open_filter_switcher(
    factory: SerialFactory,
    port: str,
    homing_method: int,
    delay: float = 0.2,
    poll: float = 0.1,
) -> FilterSwitcher:
    """The filter switcher on *port*, whichever generation answers there. *delay* is
    how long the drive is given to answer, *poll* how often a move is checked, both
    in seconds."""

    def opened(baudrate: int) -> Any:
        try:
            io = factory(port, baudrate, 2.0)
        except ControllerError:
            raise
        except Exception as e:
            raise ControllerError(
                f"the filter switcher's port {port} did not open: {e}"
            ) from e
        time.sleep(delay)
        return io

    io = opened(ASCII_BAUDRATE)
    older = AsciiFilterSwitcher(io, homing_method, delay, poll)
    try:
        reply = older.command("GTYP")
    except ControllerError:
        reply = ""
    if reply == ASCII_TYPE:
        return older
    io.close()
    io = opened(BINARY_BAUDRATE)
    newer = BinaryFilterSwitcher(io, homing_method, delay, poll)
    try:
        newer.statusword()
    except ControllerError as e:
        io.close()
        raise ControllerError(f"no filter switcher answered on {port}: {e}") from e
    return newer
