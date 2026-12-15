"""The iFLM's light source: a CoolLED controller taking ASCII lines over serial.

Intensities here are in percent of a channel's full output, as the controller takes
them.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Dict, Mapping

from fibsem.drivers.iflm.transport import ControllerError, SerialFactory

logger = logging.getLogger(__name__)

BAUDRATE = 9600
# Below this the controller takes tenths of a percent, above it whole percent.
FINE_BELOW_PERCENT = 2.0


class CoolLed:
    def __init__(self, io: Any, channels: Mapping[int, str], settle: float = 0.05):
        """*channels* is the channel letter for each band, by wavelength in nm.
        *settle* is how long a reply is given to arrive, in seconds."""
        self._io = io
        self._channels = dict(channels)
        self._settle = settle
        self._lock = threading.Lock()

    def start(self) -> None:
        """Leave every channel at zero and switched off."""
        self.command("C?")
        for letter in self._channels.values():
            self.command(f"C{letter}I0")
        self.all_off()

    def identity(self) -> Dict[str, str]:
        names = {"XMODEL": "model", "XVER": "version", "XSERIAL": "serial"}
        return {key: self.command(name).strip() for name, key in names.items()}

    def on(self, wavelength: int, percent: float) -> float:
        """Switch one band on at *percent* of its full output, leaving the others as
        they are. Returns the intensity the controller was given: the nearest
        step it takes."""
        letter = self._letter(wavelength)
        if not 0.0 <= percent <= 100.0:
            raise ValueError(f"an intensity is 0 to 100 %, not {percent}")
        if percent <= FINE_BELOW_PERCENT:
            tenths = round(percent * 10)
            self.command(f"C{letter}IX{tenths}")
            sent = tenths / 10.0
        else:
            whole = round(percent)
            self.command(f"C{letter}I{whole}")
            sent = float(whole)
        self.command(f"C{letter}N")
        return sent

    def off(self, wavelength: int) -> None:
        self.command(f"C{self._letter(wavelength)}F")

    def all_off(self) -> None:
        self.command("CSF")

    def close(self) -> None:
        """Zero every channel, switch them off and release the port."""
        if self._io is None:
            return
        try:
            for letter in self._channels.values():
                self.command(f"C{letter}IX0")
            self.all_off()
        except ControllerError as e:
            logger.warning(f"The light source was not switched off on closing: {e}")
        finally:
            io, self._io = self._io, None
            io.close()

    def command(self, text: str) -> str:
        """Send one command and return what the controller answered."""
        if self._io is None:
            raise ControllerError("the light source is not connected")
        with self._lock:
            try:
                self._io.write((text + "\n").encode("ascii"))
                self._io.flush()
                # The reply has no terminator to wait for: read until it stops growing.
                reply = b""
                for _ in range(10):
                    time.sleep(self._settle)
                    chunk = self._io.read_all()
                    if not chunk and reply:
                        break
                    reply += chunk
            except Exception as e:
                raise ControllerError(
                    f"the light source failed on {text!r}: {e}"
                ) from e
        decoded = reply.decode("ascii", "replace")
        logger.debug(f"light source > {text} | < {decoded.strip()!r}")
        if "Invalid Command!" in decoded:
            raise ControllerError(f"the light source refused {text!r}")
        return decoded

    def _letter(self, wavelength: int) -> str:
        try:
            return self._channels[int(wavelength)]
        except KeyError:
            raise ValueError(
                f"the light source has no {wavelength} nm band; it has "
                f"{sorted(self._channels)}"
            ) from None


def open_coolled(
    factory: SerialFactory, port: str, channels: Mapping[int, str], settle: float = 0.05
) -> CoolLed:
    """The light source on *port*, started with every channel off."""
    try:
        io = factory(port, BAUDRATE, 1.0)
    except ControllerError:
        raise
    except Exception as e:
        raise ControllerError(
            f"the light source's port {port} did not open: {e}"
        ) from e
    led = CoolLed(io, channels, settle)
    try:
        led.start()
    except Exception:
        io.close()
        raise
    return led
