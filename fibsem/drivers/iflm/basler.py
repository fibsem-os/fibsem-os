"""The iFLM's camera: a Basler camera through pylon.

Values here are the camera's own: an exposure in microseconds, a gain in the camera's
units. The camera stays open between frames, and a frame comes back as the sensor
gives it. pylon is imported when a camera is opened, so the module imports without
it.
"""

from __future__ import annotations

import logging
import threading
import warnings
from typing import Any, Dict, Optional, Tuple

import numpy as np

from fibsem.drivers.iflm.transport import ControllerError, not_installed

logger = logging.getLogger(__name__)

# Network settings a full-resolution frame needs to arrive whole over GigE.
LINK_THROUGHPUT_LIMIT = 125_000_000
INTER_PACKET_DELAY = 5000
PACKET_SIZE = 8000
# Asking for more than any sensor has sets a size to its maximum.
LARGEST = 10**9


def _pylon() -> Tuple[Any, Any]:
    try:
        # pylon's bindings warn as their types load, and a warning raised as an
        # error there (`-W error`) takes the interpreter down with it.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            from pypylon import genicam, pylon
    except ImportError as e:
        raise not_installed(e) from e
    return pylon, genicam


class BaslerCamera:
    def __init__(
        self,
        serial: Optional[str] = None,
        pixel_format: str = "Mono12",
        grab_timeout_ms: int = 30_000,
    ):
        """*serial* picks one camera where several are seen; without it, the first
        found. *grab_timeout_ms* is how long a frame may take beyond its exposure."""
        self._serial = serial
        self._pixel_format = pixel_format
        self._grab_timeout_ms = grab_timeout_ms
        self._lock = threading.RLock()
        self._camera: Any = None
        self._exposure_name = "ExposureTime"
        self._live = False

    def open(self) -> None:
        pylon, genicam = _pylon()
        with self._lock:
            if self._camera is not None:
                return
            try:
                factory = pylon.TlFactory.GetInstance()
                if self._serial is None:
                    device = factory.CreateFirstDevice()
                else:
                    found = [
                        d
                        for d in factory.EnumerateDevices()
                        if d.GetSerialNumber() == self._serial
                    ]
                    if not found:
                        raise ControllerError(f"no camera has serial {self._serial!r}")
                    device = factory.CreateDevice(found[0])
                camera = pylon.InstantCamera(device)
                camera.Open()
            except genicam.GenericException as e:
                raise ControllerError(f"no camera could be opened: {e}") from e
            self._camera = camera
            self._set("ExposureMode", "Timed")
            self._set("DeviceLinkThroughputLimit", LINK_THROUGHPUT_LIMIT)
            self._set("GevSCPD", INTER_PACKET_DELAY)
            self._set("GevSCPSPacketSize", PACKET_SIZE)
            self._set("PixelFormat", self._pixel_format)
            self._set("Gamma", 1.0)
            self._set("AcquisitionFrameRateEnable", False)
            if not self._has("ExposureTime"):
                self._exposure_name = "ExposureTimeAbs"

    def close(self) -> None:
        with self._lock:
            if self._camera is None:
                return
            try:
                self.stop_live()
                self._camera.Close()
            except Exception as e:
                logger.warning(f"The camera did not close cleanly: {e}")
            finally:
                self._camera = None

    def identity(self) -> Dict[str, str]:
        with self._lock:
            device = self._open_camera().GetDeviceInfo()
            return {"model": device.GetModelName(), "serial": device.GetSerialNumber()}

    # -- settings -----------------------------------------------------------------

    def exposure(self) -> float:
        return float(self._get(self._exposure_name))

    def set_exposure(self, microseconds: float) -> None:
        self._set(self._exposure_name, float(microseconds))

    def exposure_range(self) -> Tuple[float, float]:
        return self._range(self._exposure_name)

    def gain(self) -> float:
        return float(self._get("Gain"))

    def set_gain(self, gain: float) -> None:
        self._set("Gain", float(gain))

    def gain_range(self) -> Tuple[float, float]:
        return self._range("Gain")

    def black_level(self) -> float:
        """The level added to every pixel, in grey values; zero on a model that
        states none."""
        with self._lock:
            return float(self._get("BlackLevel")) if self._has("BlackLevel") else 0.0

    def binning(self) -> int:
        return int(self._get("BinningHorizontal"))

    def size(self) -> Tuple[int, int]:
        """The frame's (width, height) in pixels, after binning."""
        return int(self._get("Width")), int(self._get("Height"))

    def set_binning(self, binning: int, roi: Tuple[int, int, int, int]) -> None:
        """Bin by *binning* and read out *roi*, as (offset x, offset y, width,
        height) in binned pixels. A running live view is restarted around it, since
        the camera takes neither while it acquires."""
        with self._lock:
            was_live = self._live
            if was_live:
                self.stop_live()
            offset_x, offset_y, width, height = roi
            self._set("BinningHorizontal", int(binning))
            self._set("BinningVertical", int(binning))
            # Offsets to zero and the size to its maximum first, so that neither
            # write below is refused for reaching past the sensor.
            self._set("OffsetX", 0)
            self._set("OffsetY", 0)
            self._set("Width", LARGEST)
            self._set("Height", LARGEST)
            self._set("Width", width)
            self._set("Height", height)
            self._set("OffsetX", offset_x)
            self._set("OffsetY", offset_y)
            if was_live:
                self.start_live()

    # -- frames -------------------------------------------------------------------

    def grab(self) -> np.ndarray:
        """One frame with the current settings."""
        pylon, genicam = _pylon()
        with self._lock:
            camera = self._open_camera()
            if self._live:
                return self.next_frame()
            try:
                camera.StartGrabbingMax(3)
                frame = None
                while frame is None and camera.IsGrabbing():
                    frame = self._retrieve(camera, pylon)
            except genicam.GenericException as e:
                raise ControllerError(f"the camera gave no frame: {e}") from e
            finally:
                camera.StopGrabbing()
            if frame is None:
                raise ControllerError("the camera gave no usable frame in 3 attempts")
            return frame

    @property
    def is_live(self) -> bool:
        return self._live

    def start_live(self) -> None:
        """Acquire continuously, keeping only the newest frame for `next_frame`."""
        pylon, genicam = _pylon()
        with self._lock:
            camera = self._open_camera()
            if self._live:
                return
            try:
                camera.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)
            except genicam.GenericException as e:
                raise ControllerError(f"the camera did not start: {e}") from e
            self._live = True

    def stop_live(self) -> None:
        with self._lock:
            if not self._live:
                return
            self._live = False
            self._camera.StopGrabbing()

    def next_frame(self) -> np.ndarray:
        """The newest frame of a running live view, waiting for one if none is
        ready."""
        pylon, genicam = _pylon()
        with self._lock:
            camera = self._open_camera()
            if not self._live:
                raise ControllerError("the camera is not live")
            try:
                frame = None
                for _ in range(3):
                    frame = self._retrieve(camera, pylon)
                    if frame is not None:
                        return frame
            except genicam.GenericException as e:
                raise ControllerError(f"the camera gave no frame: {e}") from e
            raise ControllerError("the camera gave no usable frame in 3 attempts")

    def _retrieve(self, camera: Any, pylon: Any) -> Optional[np.ndarray]:
        """The next frame, or None when the camera reports that grab as failed."""
        timeout_ms = int(self._grab_timeout_ms + self.exposure() / 1000.0)
        result = camera.RetrieveResult(timeout_ms, pylon.TimeoutHandling_ThrowException)
        try:
            if result.GrabSucceeded():
                return np.array(result.Array)
            logger.warning(
                f"The camera reported a failed grab: {result.GetErrorCode()} "
                f"{result.GetErrorDescription()}"
            )
            return None
        finally:
            result.Release()

    # -- parameters ---------------------------------------------------------------

    def _open_camera(self) -> Any:
        if self._camera is None:
            raise ControllerError("the camera is not open")
        return self._camera

    def _node(self, name: str) -> Any:
        return self._open_camera().GetNodeMap().GetNode(name)

    def _has(self, name: str) -> bool:
        _, genicam = _pylon()
        node = self._node(name)
        return node is not None and genicam.IsReadable(node)

    def _get(self, name: str) -> Any:
        _, genicam = _pylon()
        with self._lock:
            if not self._has(name):
                raise ControllerError(f"the camera has no readable {name}")
            try:
                return getattr(self._camera, name).GetValue()
            except genicam.GenericException as e:
                raise ControllerError(f"the camera's {name} did not read: {e}") from e

    def _range(self, name: str) -> Tuple[float, float]:
        with self._lock:
            if not self._has(name):
                raise ControllerError(f"the camera has no readable {name}")
            parameter = getattr(self._camera, name)
            return float(parameter.GetMin()), float(parameter.GetMax())

    def _set(self, name: str, value: Any) -> None:
        """Write a parameter, a number brought within the camera's range and to its
        step. One the camera does not have is left alone: models differ in which
        they carry."""
        _, genicam = _pylon()
        with self._lock:
            node = self._node(name)
            if node is None or not genicam.IsWritable(node):
                logger.info(f"The camera has no writable {name}; left as it is.")
                return
            parameter = getattr(self._camera, name)
            try:
                if not isinstance(value, (bool, str)):
                    low, high = parameter.GetMin(), parameter.GetMax()
                    value = min(max(value, low), high)
                    if isinstance(low, int):
                        value = int(value)
                        value -= (value - low) % parameter.GetInc()
                    else:
                        value = float(value)
                parameter.SetValue(value)
            except genicam.GenericException as e:
                raise ControllerError(
                    f"the camera did not take {name} = {value!r}: {e}"
                ) from e
