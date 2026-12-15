"""How the iFLM's controllers are reached: a serial port, or lines over TCP.

A controller is handed its transport, so it never opens a port itself and a simulated
one (``fibsem.drivers.iflm.sim``) can stand in for the hardware.
"""

from __future__ import annotations

import socket
import threading
from typing import Any, Callable, Optional

from fibsem.extras import missing_extra_message

SerialFactory = Callable[[str, int, float], Any]
"""Opens a serial port as ``factory(port, baudrate, timeout)``. What it returns is
used as a ``serial.Serial``: ``write``, ``flush``, ``read``, ``read_all``,
``readline``, ``reset_input_buffer``, ``reset_output_buffer`` and ``close``."""


class ControllerError(RuntimeError):
    """A controller did not answer, answered something unexpected, or reported a
    fault."""


def not_installed(error: ImportError) -> ControllerError:
    """What to raise when one of the iFLM extra's packages does not import."""
    message = missing_extra_message("iflm", "The iFLM driver")
    return ControllerError(message or f"The iFLM driver could not import: {error}")


def open_serial(port: str, baudrate: int, timeout: float) -> Any:
    """A real serial port, through pyserial."""
    try:
        import serial
    except ImportError as e:
        raise not_installed(e) from e
    return serial.Serial(port, baudrate, timeout=timeout)


class TcpLine:
    """One controller that takes a line per command over TCP, and answers some of them
    with a line."""

    def __init__(self, host: str, port: int, timeout: float = 5.0):
        self._address = (host, port)
        self._timeout = timeout
        self._socket: Optional[socket.socket] = None
        self._lock = threading.Lock()

    def open(self) -> None:
        if self._socket is not None:
            return
        host, port = self._address
        try:
            self._socket = socket.create_connection(self._address, self._timeout)
        except OSError as e:
            raise ControllerError(f"no connection to {host}:{port}: {e}") from e

    def close(self) -> None:
        if self._socket is not None:
            try:
                self._socket.close()
            finally:
                self._socket = None

    def send(self, line: str) -> None:
        """Send a command that is not answered."""
        self._exchange(line, answered=False)

    def query(self, line: str) -> str:
        """Send a command and return its answer."""
        return self._exchange(line, answered=True)

    def _exchange(self, line: str, answered: bool) -> str:
        if self._socket is None:
            raise ControllerError("the connection is not open")
        with self._lock:
            try:
                self._socket.sendall((line + "\n").encode("utf-8"))
                if not answered:
                    return ""
                data = b""
                while not data.endswith(b"\n"):
                    chunk = self._socket.recv(1024)
                    if not chunk:
                        raise ControllerError("the controller closed the connection")
                    data += chunk
            except OSError as e:
                raise ControllerError(f"no answer to {line!r}: {e}") from e
        return data.decode("utf-8", "replace").strip().split("\r\n")[-1]
