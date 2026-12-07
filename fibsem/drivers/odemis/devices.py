"""The beams, stage, chamber and FM of a Thermo microscope driven through odemis, as
devices.

Each device is handed the microscope's `OdemisConnection` (``connection.py``). Its
odemis client (``connection.sdk``, the ``fibsem`` component) takes the channel on every
call, so nothing here selects an imaging channel first. The vendor stage is
``connection.vendor_stage`` (the ``stage-bare`` component).
``tests/fixtures/odemis_device_calls.json`` and ``tests/fixtures/odemis/old_fm_pins.json``
pin the odemis calls and their order. The device server serves the FM devices from the
METEOR PC.

The FM's excitation, emission and power are the ``FluoStream``'s settings, which odemis
applies to the light and the filter wheel only while the stream runs, so they are
"settings for the next exposure" (see ``FilterSet``). Driving the components directly
waits until the METEOR works.

Live view pulls frames: `OdemisFM.start_live` activates the stream (light on, filters
set, the camera streaming), each ``acquire_frame`` while live is the camera's next frame
(``data.get(asap=False)``), and stopping deactivates the stream (light off).

odemis is imported through ``fibsem.drivers.odemis.microscope`` or in the method that
uses it, so the module loads where odemis is not installed; loading it puts an
installed odemis on the path (``add_odemis_path``).
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from fibsem.devices.beam import UNBOUNDED_SHIFT_LIMITS, Beam
from fibsem.devices.chamber import Chamber
from fibsem.devices.core import (
    Device,
    ParameterMetadata,
    Resources,
    query,
    resources_of,
)
from fibsem.devices.entries import beam_type_of
from fibsem.devices.fm import FM, Camera, FilterSet, LightSource, Objective
from fibsem.devices.stage import Stage, axis_limits_from_degrees
from fibsem.devices.wire import Frame, to_wire
from fibsem.drivers.odemis import add_odemis_path, images
from fibsem.drivers.odemis.connection import OdemisConnection, PlainCalls, raw
from fibsem.fm import microscope as fm_api
from fibsem.fm.structures import (
    REFLECTION,
    ChannelSettings,
    EmissionFilter,
    band_name,
    matching_emission_filter,
)
from fibsem.structures.image import FibsemImage
from fibsem.structures.params import RangeLimit
from fibsem.structures.settings import (
    BeamType,
    FibsemRectangle,
    FibsemStagePosition,
    ImageSettings,
    Point,
    Resolution,
)
from fibsem.structures.system import ChamberState, InsertableDeviceState
from fibsem.util.timestamps import iso_from_posix

logger = logging.getLogger(__name__)

add_odemis_path()

# The voltages Odemis offers on a ThermoFisher column, before the column's own range
# narrows them. The same list as the AutoScript driver's: Odemis keeps its own copy so
# the drivers do not import each other.
ODEMIS_VOLTAGE_CHOICES = {
    BeamType.ELECTRON: (1000, 2000, 3000, 5000, 10000, 20000, 30000),
    BeamType.ION: (500, 1000, 2000, 8000, 16000, 30000),
}

if TYPE_CHECKING:
    from fibsem.drivers.odemis.microscope import OdemisThermoMicroscope
    from fibsem.drivers.registry import BuildContext
    from fibsem.microscope import FibsemMicroscope
    from fibsem.structures.system import DeviceEntry

# The odemis client's name for each column (``beam_type_to_odemis``).
ODEMIS_CHANNELS: Dict[BeamType, str] = {
    BeamType.ELECTRON: "electron",
    BeamType.ION: "ion",
}


class OdemisBeam(Beam):
    """A column of a Thermo microscope driven through odemis.

    The detector writes check against the choices.

    The scan commands are ``spot_mode``, ``full_frame`` and ``reduced_area`` (the client
    call ``acquire_image`` and ``autocontrast`` make). The client has no read of the
    scan mode, so ``scanning_mode`` is absent and the commands read nothing back.

    Not here, so absent (a read is None, a write does nothing): ``plasma_gas`` and
    ``preset`` (there is none).
    """

    def __init__(
        self,
        beam_type: BeamType,
        parent: OdemisThermoMicroscope,
        connection: OdemisConnection,
        resources: Optional[Resources] = None,
    ):
        super().__init__(beam_type, parent=parent, resources=resources)
        self.connection = connection
        self.channel = ODEMIS_CHANNELS[beam_type]

    @property
    def _client(self) -> Any:
        """The odemis client."""
        return self.connection.sdk

    def _set_log(self, what: str, value: Any, unit: str) -> None:
        logger.debug(
            f"{self.beam_type.name} {what} set to {value}{unit}.",
            stacklevel=2,  # name the write_* method, not this helper
        )

    def read_on(self) -> bool:
        return self._client.get_beam_is_on(self.channel)

    def write_on(self, value: bool) -> None:
        self._client.set_beam_power(value, self.channel)
        logger.info(f"{self.beam_type.name} beam turned {'on' if value else 'off'}.")

    def read_blanked(self) -> bool:
        return self._client.beam_is_blanked(self.channel)

    def write_blanked(self, value: bool) -> None:
        client = self._client
        client.blank_beam(self.channel) if value else client.unblank_beam(self.channel)
        logger.debug(
            f"{self.beam_type.name} beam {'blanked' if value else 'unblanked'}."
        )

    def read_working_distance(self) -> float:
        return self._client.get_working_distance(self.channel)

    def write_working_distance(self, value: float) -> None:
        self._client.set_working_distance(value, self.channel)
        self._set_log("working distance", value, " m")

    def read_current(self) -> float:
        return self._client.get_beam_current(self.channel)

    def write_current(self, value: float) -> None:
        self._client.set_beam_current(value, self.channel)
        self._set_log("current", value, " A")

    def metadata_current(self) -> ParameterMetadata:
        # The client gives the ion beam's currents as choices and the electron beam's
        # as a range, which doubles from the minimum, as the microscope lists them.
        info = self._client.beam_current_info(self.channel)
        if "choices" in info:
            return ParameterMetadata(choices=list(info["choices"]))
        low, high = info["range"]
        choices, current = [], low
        while current <= high:
            choices.append(current)
            current *= 2.0
        return ParameterMetadata(choices=choices)

    def read_voltage(self) -> float:
        return self._client.get_high_voltage(self.channel)

    def write_voltage(self, value: float) -> None:
        self._client.set_high_voltage(value, self.channel)
        self._set_log("voltage", value, " V")

    def metadata_voltage(self) -> ParameterMetadata:
        low, high = self._client.high_voltage_info(self.channel)["range"]
        return ParameterMetadata(
            choices=[
                v for v in ODEMIS_VOLTAGE_CHOICES[self.beam_type] if low <= v <= high
            ]
        )

    def read_hfw(self) -> float:
        return self._client.get_field_of_view(self.channel)

    def write_hfw(self, value: float) -> None:
        self._client.set_field_of_view(value, self.channel)
        self._set_log("HFW", value, " m")

    def metadata_hfw(self) -> ParameterMetadata:
        return self._range_metadata(self._client.field_of_view_info(self.channel))

    def read_dwell_time(self) -> float:
        return self._client.get_dwell_time(self.channel)

    def write_dwell_time(self, value: float) -> None:
        self._client.set_dwell_time(value, self.channel)
        self._set_log("dwell time", value, " s")

    def metadata_dwell_time(self) -> ParameterMetadata:
        return self._range_metadata(self._client.dwell_time_info(self.channel))

    @staticmethod
    def _range_metadata(info: dict) -> ParameterMetadata:
        """Limits from a client ``*_info`` answer, ``{"unit": ..., "range": (min, max)}``."""
        low, high = info["range"]
        return ParameterMetadata(limits=RangeLimit(min=low, max=high))

    def read_scan_rotation(self) -> float:
        return self._client.get_scan_rotation(self.channel)

    def write_scan_rotation(self, value: float) -> None:
        self._client.set_scan_rotation(value, self.channel)
        self._set_log("scan rotation", value, " radians")

    def read_shift(self) -> Point:
        shift = self._client.get_beam_shift(self.channel)
        return Point(shift[0], shift[1])

    def write_shift(self, value: Point) -> None:
        self._client.set_beam_shift(value.x, value.y, self.channel)
        self._set_log("shift", value, "")

    def metadata_shift(self) -> ParameterMetadata:
        # Odemis doesn't report a beam-shift range
        return ParameterMetadata(limits=UNBOUNDED_SHIFT_LIMITS)

    def read_stigmation(self) -> Point:
        stigmation = self._client.get_stigmator(self.channel)
        return Point(stigmation[0], stigmation[1])

    def write_stigmation(self, value: Point) -> None:
        self._client.set_stigmator(value.x, value.y, self.channel)
        self._set_log("stigmation", value, "")

    def read_resolution(self) -> Tuple[int, int]:
        width, height = self._client.get_resolution(self.channel)
        return (int(width), int(height))

    def write_resolution(self, value: Tuple[int, int]) -> None:
        self._client.set_resolution(value, self.channel)

    # The detector. A type or mode not in the choices warns and is not set, and a
    # brightness or contrast outside (0, 1] likewise.

    def _detector_choices(self, what: str) -> List[str]:
        return getattr(self._client, f"detector_{what}_info")(self.channel)["choices"]

    def read_detector_type(self) -> str:
        return self._client.get_detector_type(self.channel)

    def write_detector_type(self, value: str) -> None:
        if value in self._detector_choices("type"):
            self._client.set_detector_type(value, self.channel)
            logger.debug(f"Detector type set to {value}.")
        else:
            logger.warning(f"Detector type {value} not available.")

    def metadata_detector_type(self) -> ParameterMetadata:
        return ParameterMetadata(choices=list(self._detector_choices("type")))

    def read_detector_mode(self) -> str:
        return self._client.get_detector_mode(self.channel)

    def write_detector_mode(self, value: str) -> None:
        if value in self._detector_choices("mode"):
            self._client.set_detector_mode(value, self.channel)
            logger.debug(f"Detector mode set to {value}.")
        else:
            logger.warning(f"Detector mode {value} not available.")

    def metadata_detector_mode(self) -> ParameterMetadata:
        # the detector type's modes, read again when the type changes
        return ParameterMetadata(choices=list(self._detector_choices("mode")))

    def read_detector_brightness(self) -> float:
        return self._client.get_brightness(self.channel)

    def write_detector_brightness(self, value: float) -> None:
        if 0 < value <= 1:
            self._client.set_brightness(value, self.channel)
            logger.debug(f"Detector brightness set to {value}.")
        else:
            logger.warning(
                f"Detector brightness {value} not available, must be between 0 and 1."
            )

    def read_detector_contrast(self) -> float:
        return self._client.get_contrast(self.channel)

    def write_detector_contrast(self, value: float) -> None:
        if 0 < value <= 1:
            self._client.set_contrast(value, self.channel)
            logger.debug(f"Detector contrast set to {value}.")
        else:
            logger.warning(
                f"Detector contrast {value} not available, mut be between 0 and 1."
            )

    # Imaging and autocontrast, moved from ``OdemisThermoMicroscope`` as they are; the
    # FibsemImage is built by ``_image`` (``images.fibsem_image_from_frame``). No
    # ``_auto_focus``: the client has no focus call, and the working-distance sweep
    # stays ``microscope.auto_focus``'s. No ``_live``: Odemis has no live view.

    def _acquire(self, image_settings: Optional[ImageSettings]) -> FibsemImage:
        microscope, client, channel = self.parent, self._client, self.channel
        if image_settings is None:
            # acquire_image(beam_type=...): the beam's current settings
            image, _md = client.acquire_image(channel=channel, frame_settings=None)
            return self._image(image, self._current_image_settings(image))

        if image_settings.reduced_area is not None:
            area = image_settings.reduced_area
            client.set_reduced_area_scan_mode(
                channel=channel,
                left=area.left,
                top=area.top,
                width=area.width,
                height=area.height,
            )
        else:
            client.set_full_frame_scan_mode(channel=channel)

        # A square resolution can't be set, but a frame can be grabbed at one: set
        # the current resolution and ask for the square in the frame settings.
        frame_settings = None
        tmp_resolution = None
        resolution = image_settings.resolution
        if resolution[0] == resolution[1]:
            frame_settings = {"resolution": str(Resolution(*resolution))}
            tmp_resolution = resolution
            image_settings.resolution = microscope.beams[
                self.beam_type
            ].resolution.value
        microscope.set_imaging_settings(image_settings)

        image, _md = client.acquire_image(
            channel=channel, frame_settings=frame_settings
        )

        if image_settings.reduced_area is not None:
            client.set_full_frame_scan_mode(channel=channel)
        if tmp_resolution is not None:
            image_settings.resolution = tmp_resolution
        return self._image(image, image_settings)

    def _current_image_settings(self, image: np.ndarray) -> ImageSettings:
        """The beam's current imaging settings, at the resolution of the frame it gave."""
        image_settings = self.image_settings()
        image_settings.resolution = [image.shape[1], image.shape[0]]
        return image_settings

    def _image(self, data: np.ndarray, image_settings: ImageSettings) -> FibsemImage:
        """A FibsemImage with the microscope's state; the beam's acquire stamps it."""
        microscope = self.parent
        state = microscope.get_state(beam_type=image_settings.beam_type)
        return images.fibsem_image_from_frame(data, image_settings, state)

    def _autocontrast(self, reduced_area: Optional[FibsemRectangle]) -> None:
        client, channel = self._client, self.channel
        if reduced_area is not None:
            client.set_reduced_area_scan_mode(channel, **reduced_area.to_dict())
        client.run_auto_contrast_brightness(channel=channel)
        if reduced_area is not None:
            client.set_full_frame_scan_mode(channel)

    # -- the scan area, with no read of the scan mode -------------------------------

    def _scans(self) -> bool:
        return True

    def _spot(self, point: Point) -> None:
        self._client.set_spot_scan_mode(channel=self.channel, x=point.x, y=point.y)

    def _reduced_area(self, area: FibsemRectangle) -> None:
        self._client.set_reduced_area_scan_mode(
            channel=self.channel,
            left=area.left,
            top=area.top,
            width=area.width,
            height=area.height,
        )

    def _full_frame(self) -> None:
        self._client.set_full_frame_scan_mode(self.channel)


#: The stage limits, r and t in degrees. Not read from odemis: this is the fixed table
#: the base microscope class gave every backend that didn't ask its hardware.
STAGE_LIMITS = {
    "x": RangeLimit(min=-100.0e-3, max=100.0e-3),
    "y": RangeLimit(min=-100.0e-3, max=100.0e-3),
    "z": RangeLimit(min=0.0e-3, max=50.0e-3),
    "r": RangeLimit(min=-360.0, max=360.0),
    "t": RangeLimit(min=-10.0, max=90.0),
}


class OdemisStage(Stage):
    """The stage of a Thermo microscope driven through odemis.

    The position is the ``stage-bare`` component's; homed and linked ask the client.
    ``metadata_position`` is ``STAGE_LIMITS``, a fixed table in degrees for r and t,
    converted so limits and positions share one unit. A move waits on its future, and
    ``Stage.move_absolute`` and ``move_relative`` read the position back after it.
    """

    def __init__(
        self,
        parent: OdemisThermoMicroscope,
        connection: OdemisConnection,
        resources: Optional[Resources] = None,
    ):
        super().__init__(parent=parent, resources=resources)
        self.connection = connection

    @property
    def _stage(self) -> Any:
        """The vendor stage, ``stage-bare``."""
        return self.connection.vendor_stage

    def read_position(self) -> FibsemStagePosition:
        return FibsemStagePosition.from_odemis_dict(self._stage.position.value)

    def metadata_position(self) -> ParameterMetadata:
        return ParameterMetadata(limits=axis_limits_from_degrees(STAGE_LIMITS))

    def read_homed(self) -> bool:
        return self.connection.sdk.is_homed()

    def read_linked(self) -> bool:
        return self.connection.sdk.is_linked()

    def _move_absolute(self, position: FibsemStagePosition) -> None:
        from fibsem.drivers.odemis.microscope import stage_position_to_odemis_dict

        self._stage.moveAbs(stage_position_to_odemis_dict(position)).result()

    def _move_relative(self, delta: FibsemStagePosition) -> None:
        from fibsem.drivers.odemis.microscope import stage_position_to_odemis_dict

        self._stage.moveRel(stage_position_to_odemis_dict(delta)).result()

    def _home(self) -> None:
        logger.info("Homing stage...")
        self.connection.sdk.home_stage()
        logger.info("Stage homed.")

    def _link(self) -> None:
        logger.info("Linking stage...")
        self.connection.sdk.link(True)
        logger.info("Stage linked.")


class OdemisChamber(Chamber):
    """The vacuum of a Thermo microscope driven through odemis.

    ``read_state``/``read_pressure`` are the ``chamber_state``/``chamber_pressure``
    branches of ``OdemisThermoMicroscope._get``, and ``_pump``/``_vent`` the
    ``pump_chamber``/``vent_chamber`` branches of ``_set``. The client names the state
    as AutoScript does ("Pumped") or as xT does ("vacuum"); both read through
    ``ODEMIS_CHAMBER_STATES`` as before, then as a ``ChamberState``.
    """

    def __init__(
        self,
        parent: OdemisThermoMicroscope,
        connection: OdemisConnection,
        resources: Optional[Resources] = None,
    ):
        super().__init__(parent=parent, resources=resources)
        self.connection = connection

    @property
    def _client(self) -> Any:
        return self.connection.sdk

    def read_state(self) -> ChamberState:
        from fibsem.drivers.odemis.microscope import ODEMIS_CHAMBER_STATES

        state = self._client.get_chamber_state()
        return ChamberState.from_name(
            ODEMIS_CHAMBER_STATES.get(str(state).lower(), state)
        )

    def read_pressure(self) -> float:
        return self._client.get_pressure()

    def _pump(self) -> None:
        logger.info("Pumping chamber...")
        self._client.pump()
        logger.info("Chamber pumped.")

    def _vent(self) -> None:
        logger.info("Venting chamber...")
        self._client.vent()
        logger.info("Chamber vented.")


# The builders the Odemis driver record names, one per device type: how
# ``OdemisThermoMicroscope`` builds each device from its entry
# (``fibsem.devices.entries``).


def build_odemis_beam(entry: DeviceEntry, context: BuildContext) -> OdemisBeam:
    """The column an ``electron`` or ``ion`` entry names."""
    beam_type = beam_type_of(entry)
    microscope = context.microscope
    return OdemisBeam(beam_type, microscope, microscope._connection).connect()


def build_odemis_stage(entry: DeviceEntry, context: BuildContext) -> OdemisStage:
    stage = OdemisStage(context.microscope, context.microscope._connection)
    stage.name = entry.name
    return stage.connect()


def build_odemis_chamber(entry: DeviceEntry, context: BuildContext) -> OdemisChamber:
    chamber = OdemisChamber(context.microscope, context.microscope._connection)
    chamber.name = entry.name
    return chamber.connect()


# The FM.

# position tolerance for deciding the objective is at the active/deactive position
OBJECTIVE_POSITION_ATOL = 100e-6  # m


def _frame_metadata_from_data(data) -> Optional[dict]:
    """Translate odemis DataArray metadata to the neutral frame-metadata keys
    consumed by FluorescenceMicroscope._construct_image.

    Odemis DataArrays carry metadata captured at exposure time (pixel size,
    acquisition date, exposure time), which is authoritative over a state
    snapshot taken when the frame is processed.
    """
    from odemis import model

    md = getattr(data, "metadata", None)
    if not md:
        return None

    frame_metadata = {}
    pixel_size = md.get(model.MD_PIXEL_SIZE)
    if pixel_size is not None:
        frame_metadata["pixel_size"] = tuple(pixel_size)
    acquisition_date = md.get(model.MD_ACQ_DATE)
    if acquisition_date is not None:
        # POSIX, so the instant is known: written with the offset.
        frame_metadata["acquisition_date"] = iso_from_posix(acquisition_date)
    exposure_time = md.get(model.MD_EXP_TIME)
    if exposure_time is not None:
        frame_metadata["exposure_time"] = exposure_time
    return frame_metadata or None


def _odemis_bands_nm(choice: Any) -> Tuple[Tuple[float, float], ...]:
    """The bands of an Odemis emission choice in nm, lowest first. A single band is
    a tuple of edges in metres (2 or 5 values: its first and last are the edges); a
    multi-band filter is a tuple of such bands."""
    bands = choice if isinstance(choice[0], (tuple, list)) else (choice,)
    return tuple(sorted((band[0] * 1e9, band[-1] * 1e9) for band in bands))


def emission_filter_of(choice: Any) -> EmissionFilter:
    """The filter an odemis emission choice is: pass-through is reflection; a band, or
    a multi-band filter's bands, in nm."""
    from odemis import model

    if isinstance(choice, str) and choice == model.BAND_PASS_THROUGH:
        return REFLECTION
    bands = _odemis_bands_nm(choice)
    return EmissionFilter(band_name(bands), bands=bands)


class OdemisFMCamera(Camera):
    """The camera: the ``ccd`` component, with acquisitions through the stream."""

    def __init__(
        self,
        camera: Any,
        stream: Any,
        parent: Any = None,
        resources: Optional[Resources] = None,
    ):
        from odemis import model

        super().__init__(name="camera", parent=parent, resources=resources)
        self._camera = camera
        self._stream = stream
        camera_md = self._camera.getMetadata()
        # fallback values only: pixel_size/resolution are read live
        self._resolution = tuple(self._camera.resolution.value)

        pixel_size = camera_md.get(model.MD_PIXEL_SIZE)
        if pixel_size is None:
            pixel_size = self._camera.pixelSize.value  # sensor pixel size
            logger.warning(
                "Camera metadata has no MD_PIXEL_SIZE; falling back to the "
                f"sensor pixel size {pixel_size} - image scale will not "
                "account for magnification."
            )
        self._pixel_size = tuple(pixel_size)
        # not all cameras publish a baseline (only some drivers set MD_BASELINE)
        self._offset = camera_md.get(model.MD_BASELINE, 0)

    def read_max_value(self) -> int:
        # odemis gives a detector's depth as the last entry of its shape: 4096
        # for a 12-bit camera
        return int(self._camera.shape[-1]) - 1

    def read_exposure_time(self) -> float:
        return self._camera.exposureTime.value

    def write_exposure_time(self, value: float) -> None:
        self._camera.exposureTime.value = value

    def metadata_exposure_time(self) -> ParameterMetadata:
        rng = self._camera.exposureTime.range
        return ParameterMetadata(limits=RangeLimit(min=rng[0], max=rng[1]))

    def read_binning(self) -> int:
        return self._camera.binning.value[0]

    def write_binning(self, value: int) -> None:
        # Checked against the camera's binnings as they are now.
        if value not in self._binnings():
            raise ValueError(f"Binning must be one of {self._binnings()}, got {value}")
        self._camera.binning.value = (value, value)

    def metadata_binning(self) -> ParameterMetadata:
        return ParameterMetadata(choices=list(self._binnings()))

    def _binnings(self) -> Tuple[int, ...]:
        """The VA's choices when enumerated; otherwise powers of two within its range."""
        binning_va = self._camera.binning
        choices = getattr(binning_va, "choices", None)
        if choices:
            return tuple(sorted({int(c[0]) for c in choices}))
        min_binning = binning_va.range[0][0]
        max_binning = binning_va.range[1][0]
        binnings = []
        b = 1
        while b <= max_binning:
            if b >= min_binning:
                binnings.append(b)
            b *= 2
        return tuple(binnings)

    # Gain is a fraction of the camera's maximum, as power is of the light's. A camera
    # without a gain control, or whose gain gives no range or choices to scale by, has
    # no gain parameter.
    def available_gain(self) -> bool:
        from odemis import model

        return model.hasVA(raw(self._camera), "gain") and self._max_gain() is not None

    def _max_gain(self) -> Optional[float]:
        """The top of the gain VA's range or choices; None when it gives neither."""
        va = self._camera.gain
        top = va.range[1] if getattr(va, "range", None) else None
        if top is None and getattr(va, "choices", None):
            top = max(va.choices)
        return float(top) if top is not None and top > 0 else None

    def read_gain(self) -> float:
        return self._camera.gain.value / self._max_gain()

    def write_gain(self, value: float) -> None:
        if not 0.0 <= value <= 1.0:
            logger.warning(f"Gain fraction {value} outside [0, 1], clipping.")
            value = min(max(value, 0.0), 1.0)
        raw = value * self._max_gain()
        # An enumerated gain (andorcam3's FloatEnumerated) refuses anything but its
        # choices, and a channel's default fraction, 0, is often not one of them.
        choices = getattr(self._camera.gain, "choices", None)
        if choices:
            choice = min(choices, key=lambda c: abs(c - raw))
            if not math.isclose(choice, raw, rel_tol=1e-6, abs_tol=1e-12):
                logger.warning(
                    f"Camera gain {raw:g} (fraction {value:g}) is not one of "
                    f"{sorted(choices)}, set to the nearest, {choice:g}"
                )
            raw = choice
        self._camera.gain.value = raw

    def metadata_gain(self) -> ParameterMetadata:
        return ParameterMetadata(
            limits=RangeLimit(min=0.0, max=1.0),
            native_max=self._max_gain(),
            native_unit=getattr(self._camera.gain, "unit", None),
        )

    def read_offset(self) -> float:
        """The camera's MD_BASELINE, read at connect. Read-only."""
        return self._offset

    def read_pixel_size(self) -> tuple:
        """Sample-plane, from the camera metadata: odemis republishes it on binning and
        magnification changes, so no binning scaling here."""
        from odemis import model

        try:
            pixel_size = self._camera.getMetadata().get(model.MD_PIXEL_SIZE)
        except Exception as e:
            logger.warning(
                f"Failed to read camera metadata, using cached pixel size: {e}"
            )
            return tuple(self._pixel_size)
        if pixel_size is None:
            return tuple(self._pixel_size)
        return tuple(pixel_size)

    def read_resolution(self) -> tuple:
        return tuple(self._camera.resolution.value)

    def _acquire(self) -> np.ndarray:
        from odemis.acq.acqmng import acquire

        if self._stream.is_active.value:
            # asap=False guarantees the frame is acquired after this call
            return self._camera.data.get(asap=False)

        da: List[Any]
        f = acquire([raw(self._stream)])  # odemis code, run here: the stream itself
        da, err = f.result()
        if err:
            raise RuntimeError(f"Error acquiring image: {err}")
        if not da:
            raise RuntimeError("Acquisition returned no data.")
        return da[0]


class OdemisFMLightSource(LightSource):
    """The light source: the stream's power, as a fraction of its maximum."""

    def __init__(
        self, stream: Any, parent: Any = None, resources: Optional[Resources] = None
    ):
        super().__init__(name="light_source", parent=parent, resources=resources)
        self._stream = stream

    def read_power(self) -> float:
        max_power = self._stream.power.range[1]
        if max_power <= 0:
            return 0.0
        return self._stream.power.value / max_power

    def write_power(self, value: float) -> None:
        if not 0.0 <= value <= 1.0:
            logger.warning(f"Power fraction {value} outside [0, 1], clipping.")
            value = min(max(value, 0.0), 1.0)
        max_power = self._stream.power.range[1]
        self._stream.power.value = value * max_power

    def metadata_power(self) -> ParameterMetadata:
        power = self._stream.power
        return ParameterMetadata(
            limits=RangeLimit(min=0.0, max=1.0),
            native_max=power.range[1],
            native_unit=getattr(power, "unit", None),
            native_max_by_band=self._max_power_by_band(),
        )

    def _max_power_by_band(self) -> Optional[Dict[float, float]]:
        """Each source's full power, by its band's centre in nm, as the filter set
        names the bands: odemis keeps one maximum per source and changes the
        stream's power range to the selected one's. None when it can't say."""
        try:
            emitter = self._stream.emitter
            bands = emitter.spectra.value
            tops = emitter.power.range[1]
            return {band[2] * 1e9: float(top) for band, top in zip(bands, tops)}
        except Exception as e:  # a display help, never a reason to fail metadata
            logger.debug(f"No per-band power maximum from odemis: {e}")
            return None


class OdemisFMFilterSet(FilterSet):
    """The filter set: the stream's excitation and emission bands."""

    def __init__(
        self, stream: Any, parent: Any = None, resources: Optional[Resources] = None
    ):
        super().__init__(name="filter_set", parent=parent, resources=resources)
        self._stream = stream

    def _excitation_choices_by_nm(self) -> Dict[float, tuple]:
        """Centre wavelength (nm) -> excitation choice, in one pass over the choices
        (an unordered set), so selection and assignment use the same choice."""
        return {c[2] * 1e9: c for c in self._stream.excitation.choices}

    def read_excitation_wavelength(self) -> float:
        return self._stream.excitation.value[2] * 1e9

    def write_excitation_wavelength(self, value: float) -> None:
        choices_by_nm = self._excitation_choices_by_nm()
        if not choices_by_nm:
            raise ValueError("No excitation wavelengths available.")
        closest_nm = min(choices_by_nm, key=lambda nm: abs(nm - value))
        choice = choices_by_nm[closest_nm]
        logger.info(
            f"Setting excitation wavelength to {closest_nm:.0f} nm "
            f"(requested: {value} nm, band: {choice})"
        )
        self._stream.excitation.value = choice

    def metadata_excitation_wavelength(self) -> ParameterMetadata:
        return ParameterMetadata(choices=list(self._excitation_choices_by_nm()))

    def _emission_choices(self) -> List[Tuple[EmissionFilter, Any]]:
        return [(emission_filter_of(c), c) for c in self._stream.emission.choices]

    def read_emission_filter(self) -> EmissionFilter:
        return emission_filter_of(self._stream.emission.value)

    def write_emission_filter(self, value: EmissionFilter) -> None:
        choice = next((c for f, c in self._emission_choices() if f == value), None)
        if choice is None:
            raise ValueError(f"filter_set has no emission filter {value}")
        if value == REFLECTION:
            self._stream.emission.value = choice
            return
        if self._stream.emission.value == choice:
            return  # setting the emission filter is slow, skip if unchanged
        logger.info(f"Setting emission filter to {value.name} (band: {choice})")
        self._stream.emission.value = choice

    def metadata_emission_filter(self) -> ParameterMetadata:
        return ParameterMetadata(choices=[f for f, _ in self._emission_choices()])

    def select_fluorescence(self) -> None:
        """The band odemis matches to the current excitation, for a channel that
        names its emission "Fluorescence" (TFS-style)."""
        from odemis import model
        from odemis.util import fluo

        bands = {
            c
            for c in self._stream.emission.choices
            if not (isinstance(c, str) and c == model.BAND_PASS_THROUGH)
        }
        if not bands:
            raise ValueError("No emission bands available for fluorescence mode.")
        choice = fluo.get_one_band_em(bands, self._stream.excitation.value)
        if self._stream.emission.value != choice:
            logger.info(
                f"Mapping emission 'Fluorescence' to band {choice} for the "
                f"current excitation"
            )
            self._stream.emission.value = choice
        # Through the parameter's own read, so the change is cached and signalled.
        self.emission_filter.get_value()


class OdemisFMObjective(Objective):
    """The objective: the ``focus`` actuator and the ``lens`` component.

    The favourite (inserted and retracted) positions are read from the focuser's
    metadata at connect and kept.
    """

    def __init__(
        self,
        focuser: Any,
        lens: Any,
        parent: Any = None,
        resources: Optional[Resources] = None,
    ):
        from odemis import model

        super().__init__(name="objective", parent=parent, resources=resources)
        self._focuser = focuser
        self._lens = lens
        self._metadata_cache: Dict[str, Any] = {}
        try:
            metadata = self._focuser.getMetadata()
            self._metadata_cache = {
                "active_position": metadata[model.MD_FAV_POS_ACTIVE],
                "deactive_position": metadata[model.MD_FAV_POS_DEACTIVE],
            }
        except Exception as e:
            logger.warning(f"Failed to cache metadata: {e}")

        # Where the objective focuses, for the FM API: the inserted position.
        active_position = self.active_position
        if active_position is not None:
            self._focus_position = active_position["z"]
        else:
            self._focus_position = self._focuser.position.value["z"]
            logger.warning(
                "Focuser has no active-position metadata; using the current "
                f"position ({self._focus_position * 1e3:.3f} mm) as the focus position."
            )
        # default user limit: no restriction beyond the hardware range
        self._limit_position = self._limits()[1]

    def _favourite(self, key: str, md_key: str, label: str) -> Optional[dict]:
        try:
            return self._metadata_cache[key]
        except (KeyError, TypeError):
            try:
                return self._focuser.getMetadata()[md_key]
            except Exception as e:
                logger.error(f"Failed to get {label} position: {e}")
                return None

    @property
    def active_position(self) -> Optional[dict]:
        """The inserted position, ``{"z": metres}``, or None when odemis has none."""
        from odemis import model

        return self._favourite("active_position", model.MD_FAV_POS_ACTIVE, "active")

    @property
    def deactive_position(self) -> Optional[dict]:
        """The retracted position, ``{"z": metres}``, or None when odemis has none."""
        from odemis import model

        return self._favourite(
            "deactive_position", model.MD_FAV_POS_DEACTIVE, "deactive"
        )

    def available_insert_position(self) -> bool:
        return self.active_position is not None

    def read_insert_position(self) -> float:
        return self.active_position["z"]

    def available_retract_position(self) -> bool:
        return self.deactive_position is not None

    def read_retract_position(self) -> float:
        return self.deactive_position["z"]

    def _limits(self) -> Tuple[float, float]:
        rng = self._focuser.axes["z"].range
        return (rng[0], rng[1])

    def read_position(self) -> float:
        return self._focuser.position.value["z"]

    def metadata_position(self) -> ParameterMetadata:
        low, high = self._limits()
        return ParameterMetadata(limits=RangeLimit(min=low, max=high))

    def read_state(self) -> InsertableDeviceState:
        try:
            position = self._focuser.position.value["z"]
            active_position = self.active_position
            deactive_position = self.deactive_position
            if active_position is None or deactive_position is None:
                return InsertableDeviceState.UNKNOWN
            if position > active_position["z"] - OBJECTIVE_POSITION_ATOL:
                return InsertableDeviceState.INSERTED
            if position < deactive_position["z"] + OBJECTIVE_POSITION_ATOL:
                return InsertableDeviceState.RETRACTED
            return InsertableDeviceState.UNKNOWN
        except Exception as e:
            logger.error(f"Failed to get objective lens state: {e}")
            return InsertableDeviceState.ERROR

    def read_magnification(self) -> float:
        return self._lens.magnification.value

    def read_numerical_aperture(self) -> float:
        return self._lens.numericalAperture.value

    def read_limit_position(self) -> float:
        return self._limit_position

    def write_limit_position(self, value: float) -> None:
        self._limit_position = value
        logger.info(
            f"Objective user-defined position limit set to: "
            f"{self._limit_position * 1e3:.3f} mm"
        )

    def _move_absolute(self, position: float) -> None:
        # clip to the user-defined safety limit, then check the focuser's range
        # (odemis raises ValueError for an out-of-range move)
        if position > self._limit_position:
            logger.warning(
                f"Clipping position {position} to user-defined limit "
                f"{self._limit_position}"
            )
            position = self._limit_position
        limits = self._limits()
        if not limits[0] <= position <= limits[1]:
            raise ValueError(f"Position {position} outside focuser range {limits}")
        self._focuser.moveAbs({"z": position}).result()

    def _move_relative(self, delta: float) -> None:
        # the user-defined safety limit holds for a step too: it ends at the limit
        # at most, as an absolute move is clipped (and never moves away from it)
        position = self._focuser.position.value["z"]
        if position + delta > self._limit_position:
            clipped = max(self._limit_position - position, 0.0)
            logger.warning(
                f"Clipping relative move {delta * 1e6:.3f} um to {clipped * 1e6:.3f} "
                f"um: user-defined limit {self._limit_position * 1e3:.3f} mm"
            )
            if clipped < 1e-9:  # at the limit already, to rounding
                return
            delta = clipped
        self._focuser.moveRel({"z": delta}).result()

    def _insert(self) -> Optional[bool]:
        # The favourite active position is calibrated (Delmic), so the user safety
        # limit is not applied here.
        active_position = self.active_position
        if active_position is None:
            logger.warning(
                "Cannot insert objective: no active-position metadata available."
            )
            return False
        self._focuser.moveAbs(active_position).result()
        return True

    def _retract(self) -> Optional[bool]:
        deactive_position = self.deactive_position
        if deactive_position is None:
            logger.warning(
                "Cannot retract objective: no deactive-position metadata available."
            )
            return False
        self._focuser.moveAbs(deactive_position).result()
        return True


def fm_placement_from_metadata(
    metadata: dict,
) -> Tuple[Optional[Tuple[float, float]], Optional[Tuple[float, float]]]:
    """The FM's origin (CALIB dx, dy, metres) and imaging pose (FM posture rz, rx, as
    r, t in degrees) from stage-bare's metadata, each None where it is not stated."""
    from odemis import model

    calib = metadata.get(model.MD_CALIB) or {}
    posture = metadata.get(model.MD_FAV_FM_POS_ACTIVE) or {}
    origin = (
        (float(calib["dx"]), float(calib["dy"]))
        if "dx" in calib and "dy" in calib
        else None
    )
    pose = (
        (math.degrees(posture["rz"]) % 360.0, math.degrees(posture["rx"]))
        if "rz" in posture and "rx" in posture
        else None
    )
    return origin, pose


class OdemisFM(FM):
    """The Odemis FM group: a channel set up on the stream, then a frame; and live
    view, as the stream running with the camera's frames pulled."""

    def __init__(
        self,
        stream: Any,
        parent: Any = None,
        resources: Optional[Resources] = None,
        emitter: Any = None,
        vendor_stage: Any = None,
    ):
        super().__init__(name="fm", parent=parent, resources=resources)
        self._stream = stream
        self._emitter = emitter
        # stage-bare, whose metadata states where the FM is; None where odemis has
        # none, and then there is nothing to read.
        self._vendor_stage = vendor_stage
        self.placement_source = "odemis" if vendor_stage is not None else None

    def facts(self) -> Dict[str, Any]:
        """Whether odemis states the FM's place, so a computer reaching this FM
        through its Device Server offers "Read from odemis" too."""
        return {**super().facts(), "placement_source": self.placement_source}

    @query
    def vendor_placement(self) -> Dict[str, Optional[List[float]]]:
        """stage-bare's CALIB dx, dy (metres) as ``offset`` and its FM posture rz,
        rx (degrees) as ``pose``, each None where odemis states none. It moves
        nothing."""
        if self._vendor_stage is None:
            return {"offset": None, "pose": None}
        origin, pose = fm_placement_from_metadata(self._vendor_stage.getMetadata())
        return {
            "offset": list(origin) if origin is not None else None,
            "pose": list(pose) if pose is not None else None,
        }

    def check_health(self) -> Optional[str]:
        """Whether odemis answers: one live read, the camera's exposure time."""
        self.camera.exposure_time.get_value()
        return None

    def _apply_channel(self, channel: Optional[Dict[str, Any]]) -> None:
        """Set a channel: excitation, emission, power, exposure, gain."""
        if channel is None:
            return
        settings = ChannelSettings.from_dict(channel)
        filters = self.filter_set
        filters.excitation_wavelength.value = settings.excitation_wavelength
        emission = settings.emission_filter
        if _is_fluorescence(emission):
            filters.select_fluorescence()
        else:
            filters.emission_filter.value = matching_emission_filter(
                emission, filters.emission_filter.choices
            )
        self.light_source.power.value = settings.power
        camera = self.camera
        camera.exposure_time.value = settings.exposure_time
        if settings.gain is not None and "gain" in camera.parameters:
            camera.gain.value = settings.gain

    def _acquire_channel(self, channel: Optional[Dict[str, Any]]) -> np.ndarray:
        self._apply_channel(channel)
        return self.camera.acquire()

    def _acquire_frame(self, channel: Optional[Dict[str, Any]]) -> Frame:
        data = self._acquire_channel(channel)
        metadata = self._frame_metadata()
        # What odemis stamped on the frame at exposure time, over the parts' state:
        # its acquisition date among them, over the time `FM.acquire_frame` took.
        stamped = _frame_metadata_from_data(data) or {}
        metadata.update({key: to_wire(value) for key, value in stamped.items()})
        return Frame(data, metadata)

    # -- live view: the stream running, frames pulled -----------------------------------

    def _start_live(self, channel: Optional[Dict[str, Any]]) -> None:
        self._apply_channel(channel)
        self._stream.is_active.value = True  # light on, filters set, streaming

    def _stop_live(self) -> None:
        try:
            self._stream.is_active.value = False  # light off, camera stopped
        except Exception as e:
            logger.error(f"Failed to deactivate stream after live view: {e}")

    def _light_off(self) -> None:
        """The stream inactive, then every source of the light at 0 W: odemis keeps
        the light's power when the stream that set it goes away, so a stream that
        died with a server can leave it on."""
        self._stream.is_active.value = False
        if self._emitter is not None:
            power = self._emitter.power
            power.value = [0.0] * len(power.value)


class OdemisObjectiveLens(fm_api.ObjectiveLens):
    """The FM API's objective over the Odemis objective device, focusing at odemis's
    favourite inserted position (the device's saved focus position)."""


def _is_fluorescence(emission: EmissionFilter) -> bool:
    """A multi-band filter of unknown bands (TFS-style channel settings): odemis
    picks the band that matches the current excitation."""
    return emission.multi_band and not emission.bands


class OdemisFilterSet(fm_api.FilterSet):
    """The FM API's filter set over the Odemis filter set device. A "Fluorescence"
    emission (TFS-style channel settings) is the band odemis matches to the current
    excitation."""

    @property
    def emission_bands(self) -> Dict[float, Tuple[Tuple[float, float], ...]]:
        """Each emission filter's bands in nm, keyed by its bottom edge."""
        return {
            f.low: f.bands for f in self.available_emission_filters if f.low is not None
        }

    @property
    def emission_filter(self) -> EmissionFilter:
        return fm_api.FilterSet.emission_filter.fget(self)

    @emission_filter.setter
    def emission_filter(self, value: EmissionFilter) -> None:
        if _is_fluorescence(value):
            self._device.select_fluorescence()
            return
        fm_api.FilterSet.emission_filter.fset(self, value)


class OdemisFluorescenceMicroscope(fm_api.FluorescenceMicroscope):
    """The FM API over the Odemis FM devices, as a METEOR runs it. Live view is the
    stream running, with each frame pulled."""

    objective: OdemisObjectiveLens
    filter_set: OdemisFilterSet

    def __init__(self, devices, parent: Optional["FibsemMicroscope"] = None):
        super().__init__(devices, parent=parent)
        self.objective = OdemisObjectiveLens(devices["objective"], parent=self)
        self.filter_set = OdemisFilterSet(devices["filter_set"], parent=self)


def bind_odemis_fm(
    parent: Any = None,
    resources: Optional[Resources] = None,
    config: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Device]:
    """The METEOR's FM parts and group, by device name, from the odemis backend on
    this computer: its components by role, and one ``FluoStream`` over them. *config* is
    the fm entry's own keys (``mount_transform``).

    Raises:
        RuntimeError: odemis is not installed here, or its backend did not answer;
            the message says which, and what to check.
    """
    try:
        from odemis import model
        from odemis.acq.stream import FluoStream
    except ImportError as e:
        raise RuntimeError(
            f"odemis cannot be imported here ({e}). Serve the odemis FM from the "
            "METEOR PC that runs odemis."
        ) from e

    resources = resources if resources is not None else resources_of(parent)
    try:
        camera = model.getComponent(role="ccd")
        light_source = model.getComponent(role="light")
        light_filter = model.getComponent(role="filter")
        focuser = model.getComponent(role="focus")
        lens = model.getComponent(role="lens")
    except Exception as e:
        raise RuntimeError(
            f"The odemis backend did not answer ({type(e).__name__}: {e}). Check "
            "that odemis is running (odemis-start) and that this user is in the "
            "'odemis' group."
        ) from e
    try:
        vendor_stage = model.getComponent(role="stage-bare")
    except LookupError:
        # Not every odemis has one; the FM works without, with nothing to read.
        vendor_stage = None
    stream = FluoStream(
        name="fm-stream",
        detector=camera,
        dataflow=camera.data,
        emitter=light_source,
        em_filter=light_filter,
        focuser=focuser,
    )
    # The stream drives the components itself and needs them as they are; the devices
    # reach them, and the stream, through PlainCalls, so they send no numpy values.
    camera, focuser = PlainCalls(camera), PlainCalls(focuser)
    lens = PlainCalls(lens)
    stream = PlainCalls(stream)
    common = {"parent": parent, "resources": resources}
    parts: Dict[str, Device] = {
        "objective": OdemisFMObjective(focuser, lens, **common),
        "camera": OdemisFMCamera(camera, stream, **common),
        "light_source": OdemisFMLightSource(stream, **common),
        "filter_set": OdemisFMFilterSet(stream, **common),
    }
    parts["camera"].configure(config)
    group = OdemisFM(
        stream, emitter=light_source, vendor_stage=vendor_stage, **common
    ).fill_roles(**parts)
    devices = {device.name: device.connect() for device in [group, *parts.values()]}
    # Full power is the selected source's (each LED has its own maximum), and the
    # stream's power range follows the excitation: read the power's scale again.
    devices["filter_set"].excitation_wavelength.changed.connect(
        lambda _: devices["light_source"].power.refresh_metadata()
    )
    return devices


def build_odemis_fm(
    entry: DeviceEntry, context: BuildContext
) -> OdemisFluorescenceMicroscope:
    """The FM API over the Odemis FM devices.

    The FM API's own live view pulls every frame, so nothing needs to stop it when no
    frame is asked for."""
    microscope = context.microscope
    devices = bind_odemis_fm(microscope, config=entry.as_block())
    devices["fm"].live_timeout = None
    return OdemisFluorescenceMicroscope(devices, parent=microscope)
