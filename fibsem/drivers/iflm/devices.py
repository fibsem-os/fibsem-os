"""The iFLM's parts as devices, over its four controllers, and the builder that makes
them from an ``fm`` entry.

Connecting opens the controllers and moves nothing. The filter switcher and the
objective count their positions from a home found on each connection, so each has a
command to find it (``home``, ``reference``), and refuses to move before.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any, Dict, Mapping, Optional, Tuple

import numpy as np

from fibsem.devices.core import (
    Device,
    DeviceParameter,
    ParameterMetadata,
    Resources,
    command,
    resources_of,
)
from fibsem.devices.fm import FM, Camera, FilterSet, LightSource, Objective
from fibsem.drivers.iflm import smaract
from fibsem.drivers.iflm.basler import BaslerCamera
from fibsem.drivers.iflm.coolled import CoolLed, open_coolled
from fibsem.drivers.iflm.faulhaber import FilterSwitcher, open_filter_switcher
from fibsem.drivers.iflm.settings import (
    EXCITATION_WAVELENGTHS,
    MAX_PIXEL_VALUE,
    PIXEL_FORMAT,
    SENSOR_PIXEL_SIZE,
    SENSOR_ROI,
    ULTRAVIOLET_WAVELENGTH,
    IflmSettings,
)
from fibsem.drivers.iflm.sim import Simulation
from fibsem.drivers.iflm.smaract import SmarActPositioner
from fibsem.drivers.iflm.transport import ControllerError, TcpLine, open_serial
from fibsem.fm.microscope import FluorescenceMicroscope
from fibsem.fm.structures import (
    REFLECTION,
    ChannelSettings,
    EmissionFilter,
    matching_emission_filter,
)
from fibsem.structures.params import RangeLimit
from fibsem.structures.system import (
    STAGE_POSITION_KEYS,
    FluorescenceSystemSettings,
    InsertableDeviceState,
)

if TYPE_CHECKING:
    from fibsem.drivers.registry import BuildContext
    from fibsem.structures.system import DeviceEntry

logger = logging.getLogger(__name__)

FLUORESCENCE = EmissionFilter("Fluorescence", multi_band=True)
"""The switcher's fluorescence filter: several bands, which the unit does not report."""

PM_PER_M = 1e12
# The band the filter set starts on: not the ultraviolet one.
DEFAULT_EXCITATION = 470.0
# The keys any fm entry may carry, which are not this driver's.
GENERIC_FM_KEYS: Tuple[str, ...] = (
    *(f.name for f in fields(FluorescenceSystemSettings) if f.name != "driver_keys"),
    *STAGE_POSITION_KEYS,
)


class IflmCamera(Camera):
    """The iFLM's camera. Its frames are the sensor's: the mount's flip is the
    entry's ``mount_transform``."""

    def __init__(
        self,
        controller: Any,
        magnification: float,
        parent: Any = None,
        resources: Optional[Resources] = None,
    ):
        super().__init__(name="camera", parent=parent, resources=resources)
        self._controller = controller
        self._magnification = magnification

    def read_exposure_time(self) -> float:
        return self._controller.exposure() * 1e-6

    def write_exposure_time(self, value: float) -> None:
        self._controller.set_exposure(value * 1e6)

    def metadata_exposure_time(self) -> ParameterMetadata:
        low, high = self._controller.exposure_range()
        return ParameterMetadata(limits=RangeLimit(min=low * 1e-6, max=high * 1e-6))

    def read_binning(self) -> int:
        return self._controller.binning()

    def write_binning(self, value: int) -> None:
        if value not in SENSOR_ROI:
            raise ValueError(f"Binning is one of {tuple(SENSOR_ROI)}, not {value}")
        self._controller.set_binning(value, SENSOR_ROI[value])
        # The frame's size and its pixels' size follow the binning.
        for name in ("pixel_size", "resolution"):
            self.parameters[name].get_value()

    def metadata_binning(self) -> ParameterMetadata:
        return ParameterMetadata(choices=list(SENSOR_ROI))

    def read_gain(self) -> float:
        low, high = self._controller.gain_range()
        return (self._controller.gain() - low) / (high - low) if high > low else 0.0

    def write_gain(self, value: float) -> None:
        low, high = self._controller.gain_range()
        self._controller.set_gain(low + value * (high - low))

    def metadata_gain(self) -> ParameterMetadata:
        return ParameterMetadata(limits=RangeLimit(min=0.0, max=1.0))

    def read_offset(self) -> float:
        return self._controller.black_level()

    def read_max_value(self) -> int:
        return MAX_PIXEL_VALUE

    def read_pixel_size(self) -> tuple:
        size = SENSOR_PIXEL_SIZE * self._controller.binning() / self._magnification
        return (size, size)

    def read_resolution(self) -> tuple:
        return tuple(self._controller.size())

    def _acquire(self) -> np.ndarray:
        return self._controller.grab()

    @property
    def is_live(self) -> bool:
        """Whether the camera is acquiring continuously, for the FM's live view."""
        return self._controller.is_live

    def start_live(self) -> None:
        self._controller.start_live()

    def stop_live(self) -> None:
        self._controller.stop_live()


class IflmLightSource(LightSource):
    """The iFLM's light source. ``power`` is what the next exposure uses; the light is
    on only while the FM takes a frame or runs live."""

    def __init__(
        self,
        controller: CoolLed,
        ultraviolet_limit: float,
        parent: Any = None,
        resources: Optional[Resources] = None,
    ):
        super().__init__(name="light_source", parent=parent, resources=resources)
        self._controller = controller
        self._ultraviolet_limit = ultraviolet_limit
        self._power = 0.0
        # The band that is on and its intensity in percent, as last sent.
        self._lit: Optional[Tuple[int, float]] = None

    def read_power(self) -> float:
        return self._power

    def write_power(self, value: float) -> None:
        self._power = value

    def metadata_power(self) -> ParameterMetadata:
        return ParameterMetadata(limits=RangeLimit(min=0.0, max=1.0))

    def switch_on(self, wavelength: float) -> None:
        """Light the band at *wavelength* nm at the set power, and no other."""
        band = int(wavelength)
        percent = self._power * 100.0
        if band == ULTRAVIOLET_WAVELENGTH:
            percent *= self._ultraviolet_limit
        if self._lit == (band, percent):
            return
        if self._lit is not None and self._lit[0] != band:
            self._controller.off(self._lit[0])
        self._lit = None
        self._controller.on(band, percent)
        self._lit = (band, percent)

    def switch_off(self) -> None:
        self._lit = None
        self._controller.all_off()


class IflmFilterSet(FilterSet):
    """The iFLM's filter set: the light source's band for the excitation, and the
    switcher's two positions for the emission. Both are settings for the next
    exposure; the FM puts the filter in place when it acquires."""

    homed = DeviceParameter(
        bool,
        doc="Whether the filter switcher was homed on this connection. It moves only "
        "once it has been.",
    )

    def __init__(
        self,
        controller: FilterSwitcher,
        positions: Mapping[EmissionFilter, int],
        parent: Any = None,
        resources: Optional[Resources] = None,
    ):
        super().__init__(name="filter_set", parent=parent, resources=resources)
        self._controller = controller
        self._positions = dict(positions)
        self._excitation = DEFAULT_EXCITATION
        self._emission = FLUORESCENCE

    def read_excitation_wavelength(self) -> float:
        return self._excitation

    def write_excitation_wavelength(self, value: float) -> None:
        self._excitation = float(value)

    def metadata_excitation_wavelength(self) -> ParameterMetadata:
        return ParameterMetadata(choices=[float(w) for w in EXCITATION_WAVELENGTHS])

    def read_emission_filter(self) -> EmissionFilter:
        return self._emission

    def write_emission_filter(self, value: EmissionFilter) -> None:
        if value not in self._positions:
            raise ValueError(f"filter_set has no emission filter {value}")
        self._emission = value

    def metadata_emission_filter(self) -> ParameterMetadata:
        return ParameterMetadata(choices=list(self._positions))

    def read_homed(self) -> bool:
        return self._controller.homed

    @command
    def home(self) -> None:
        """Find the filter switcher's home, which its positions are counted from.
        Needed once after connecting, before the first frame."""
        try:
            self._controller.home()
        finally:
            self.parameters["homed"].get_value()

    @command(safety=True)
    def stop(self) -> None:
        """Stop the filter switcher and disable its drive."""
        self._controller.stop()

    def select_emission_filter(self) -> None:
        """Put the set emission filter in the light path, if it is not there."""
        if not self._controller.homed:
            raise RuntimeError(
                "The filter switcher is not homed: run the filter set's `home` "
                "command first."
            )
        target = self._positions[self._emission]
        if not self._controller.is_at(target):
            self._controller.move_to(target)


class IflmObjective(Objective):
    """The iFLM's objective, on its piezo. Positions are in metres from the end stop
    that ``reference`` finds, fully down; a larger one is nearer the sample."""

    referenced = DeviceParameter(
        bool,
        doc="Whether the objective found its end stop on this connection. It moves "
        "only once it has.",
    )

    def __init__(
        self,
        controller: SmarActPositioner,
        settings: IflmSettings,
        parent: Any = None,
        resources: Optional[Resources] = None,
    ):
        super().__init__(name="objective", parent=parent, resources=resources)
        self._controller = controller
        self._settings = settings
        self._limit_position = settings.objective_limit

    def read_position(self) -> float:
        return self._controller.position() / PM_PER_M

    def metadata_position(self) -> ParameterMetadata:
        return ParameterMetadata(limits=RangeLimit(min=0.0, max=self._limit_position))

    def read_state(self) -> InsertableDeviceState:
        if not self._controller.referenced:
            return InsertableDeviceState.UNKNOWN
        if self._is_at(self._settings.objective_insert_position, or_beyond=True):
            return InsertableDeviceState.INSERTED
        return InsertableDeviceState.RETRACTED

    def read_magnification(self) -> float:
        return self._settings.objective_magnification

    def read_numerical_aperture(self) -> float:
        return self._settings.objective_numerical_aperture

    def read_limit_position(self) -> float:
        return self._limit_position

    def write_limit_position(self, value: float) -> None:
        if not 0.0 <= value <= self._settings.objective_limit:
            raise ValueError(
                f"The objective's limit is within 0 and "
                f"{self._settings.objective_limit * 1e3:.3f} mm, the unit's own limit."
            )
        self._limit_position = value
        self.parameters["position"].refresh_metadata()

    def read_insert_position(self) -> float:
        return self._settings.objective_insert_position

    def read_retract_position(self) -> float:
        return 0.0

    def read_referenced(self) -> bool:
        return self._controller.referenced

    @command(
        operator_only="it drives the objective to its end stop with its range "
        "limit cleared"
    )
    def reference(self) -> None:
        """Drive the objective fully down to its end stop and call that zero. Needed
        once after connecting, before the first move."""
        try:
            self._controller.reference(round(self._settings.objective_limit * PM_PER_M))
        finally:
            self._moved()

    @command(safety=True)
    def stop(self) -> None:
        """Stop the objective where it is."""
        self._controller.stop()

    def _is_at(self, position: float, or_beyond: bool = False) -> bool:
        tolerance = smaract.AT_POSITION_TOLERANCE / PM_PER_M
        delta = self.read_position() - position
        return delta >= -tolerance if or_beyond else abs(delta) <= tolerance

    def _moved(self) -> None:
        """Read back what a move changes, so each is signalled. Called after a move
        that failed too, where a controller that stopped answering must not hide why
        the move failed."""
        try:
            for name in ("position", "state", "referenced"):
                self.parameters[name].get_value()
        except ControllerError as e:
            logger.warning(f"The objective's position was not read after a move: {e}")

    def _move_absolute(self, position: float) -> None:
        if not self._controller.referenced:
            raise RuntimeError(
                "The objective is not referenced: run its `reference` command first."
            )
        if not 0.0 <= position <= self._limit_position:
            raise ValueError(
                f"The objective can't go to {position * 1e3:.3f} mm: it moves within "
                f"0 and {self._limit_position * 1e3:.3f} mm."
            )
        try:
            self._controller.move_to(round(position * PM_PER_M))
        finally:
            self._moved()

    def _move_relative(self, delta: float) -> None:
        self._move_absolute(self.read_position() + delta)

    def _insert(self) -> Optional[bool]:
        return self._go(self._settings.objective_insert_position)

    def _retract(self) -> Optional[bool]:
        return self._go(0.0)

    def _go(self, position: float) -> Optional[bool]:
        if self._controller.referenced and self._is_at(position):
            return False
        self._move_absolute(position)
        return None


class IflmFM(FM):
    """The iFLM group: puts the filter in place, lights the band and takes the frame,
    with the light on only for as long as the frame or the live view takes."""

    simulation: Optional[Simulation] = None
    """The simulated hardware behind it, where its entry says ``simulated``."""

    def __init__(self, parent: Any = None, resources: Optional[Resources] = None):
        super().__init__(name="fm", parent=parent, resources=resources)

    def _acquire_channel(self, channel: Optional[Dict[str, Any]]) -> np.ndarray:
        self._apply_channel(channel)
        if self.is_live and self.camera.is_live:
            self._illuminate()
            return self.camera.acquire()
        try:
            self._illuminate()
            return self.camera.acquire()
        finally:
            self.light_source.switch_off()

    def _start_live(self, channel: Optional[Dict[str, Any]]) -> None:
        try:
            self._apply_channel(channel)
            self._illuminate()
            self.camera.start_live()
        except Exception:
            # Nothing is left running, so the next frame is taken on its own.
            self._stop_live()
            raise

    def _stop_live(self) -> None:
        try:
            self.camera.stop_live()
        finally:
            self.light_source.switch_off()

    def _light_off(self) -> None:
        self.light_source.switch_off()

    def _illuminate(self) -> None:
        self.filter_set.select_emission_filter()
        self.light_source.switch_on(self.filter_set.excitation_wavelength.value)

    def _apply_channel(self, channel: Optional[Dict[str, Any]]) -> None:
        if channel is None:
            return
        settings = ChannelSettings.from_dict(channel)
        filters = self.filter_set
        filters.excitation_wavelength.value = settings.excitation_wavelength
        filters.emission_filter.value = matching_emission_filter(
            settings.emission_filter, filters.emission_filter.choices
        )
        self.light_source.power.value = settings.power
        self.camera.exposure_time.value = settings.exposure_time
        if settings.gain is not None:
            self.camera.gain.value = settings.gain


@dataclass
class Controllers:
    """The iFLM's four controllers, open."""

    led: CoolLed
    switcher: FilterSwitcher
    positioner: SmarActPositioner
    camera: Any
    simulation: Optional[Simulation] = None

    def close(self) -> None:
        """Switch the light off and close every connection; one that fails is logged
        and the rest still close."""
        for part in (self.led, self.switcher, self.positioner, self.camera):
            try:
                part.close()
            except Exception as e:
                logger.warning(f"An iFLM controller did not close cleanly: {e}")


def open_controllers(
    settings: IflmSettings, simulation: Optional[Simulation] = None
) -> Controllers:
    """Connect to the four controllers *settings* names, or to *simulation*'s. Nothing
    moves; the light source is left off.

    Raises:
        ControllerError: one did not answer; those already open are closed.
    """
    if simulation is None:
        serial, line = open_serial, TcpLine(settings.piezo_host, settings.piezo_port)
        camera: Any = BaslerCamera(settings.camera_serial, PIXEL_FORMAT)
        # How long each controller is given to answer, and how often a move is
        # checked, in seconds.
        timing: Dict[str, Dict[str, float]] = {"led": {}, "filter": {}, "piezo": {}}
    else:
        serial, line = simulation.serial(settings), simulation.piezo
        camera = simulation.camera
        timing = {
            "led": {"settle": 0.0},
            "filter": {"delay": 0.0, "poll": 0.0},
            "piezo": {"poll": 0.0, "reference_poll": 0.0},
        }
    opened = []
    try:
        led = open_coolled(
            serial, settings.led_port, settings.led_channels, **timing["led"]
        )
        opened.append(led)
        switcher = open_filter_switcher(
            serial,
            settings.filter_port,
            settings.filter_homing_method,
            **timing["filter"],
        )
        opened.append(switcher)
        line.open()
        positioner = SmarActPositioner(
            line, settings.objective_channel, **timing["piezo"]
        )
        opened.append(positioner)
        # Before it opens: a camera that opened and then refused a setting is closed.
        opened.append(camera)
        camera.open()
        camera.set_binning(1, SENSOR_ROI[1])
    except Exception:
        for part in opened:
            try:
                part.close()
            except Exception as e:
                logger.warning(f"An iFLM controller did not close cleanly: {e}")
        raise
    return Controllers(led, switcher, positioner, camera, simulation)


def bind_iflm_fm(
    controllers: Controllers,
    settings: IflmSettings,
    parent: Any = None,
    resources: Optional[Resources] = None,
    config: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Device]:
    """The iFLM's parts and group, by device name, over open *controllers*. *config*
    is the fm entry's own keys (``mount_transform``)."""
    resources = resources if resources is not None else resources_of(parent)
    common = {"parent": parent, "resources": resources}
    positions = {
        FLUORESCENCE: settings.filter_fluorescence_position,
        REFLECTION: settings.filter_reflection_position,
    }
    camera = IflmCamera(controllers.camera, settings.objective_magnification, **common)
    camera.configure(config)
    parts: Dict[str, Device] = {
        "camera": camera,
        "light_source": IflmLightSource(
            controllers.led, settings.led_385_limit, **common
        ),
        "filter_set": IflmFilterSet(controllers.switcher, positions, **common),
        "objective": IflmObjective(controllers.positioner, settings, **common),
    }
    group = IflmFM(**common)
    group.simulation = controllers.simulation
    group.fill_roles(**parts)
    return {device.name: device.connect() for device in [group, *parts.values()]}


def build_iflm_fm(
    entry: "DeviceEntry", context: "BuildContext"
) -> FluorescenceMicroscope:
    """The FM API over the iFLM's devices, from its ``fm`` entry."""
    block = entry.as_block()
    settings = IflmSettings.from_entry(block, ignore=GENERIC_FM_KEYS)
    simulation = Simulation() if settings.simulated else None
    controllers = open_controllers(settings, simulation)
    context.on_disconnect(controllers.close)
    microscope = context.microscope
    devices = bind_iflm_fm(controllers, settings, microscope, config=block)
    return FluorescenceMicroscope(devices, parent=microscope)
