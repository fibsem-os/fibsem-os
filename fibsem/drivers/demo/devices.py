"""The Demo backend's parts as devices: what ``DemoMicroscope`` is built from.

Each device does what the matching part of the Demo did before devices: every
parameter and command what the matching branch of its ``_get`` and ``_set`` (or
method) did, and each FM device what the matching part of the simulated FM did
before devices.
Each keeps its own simulated part, copied when it is built from the starting parts
it is given (``start``, a ``DemoParts``), and never touches the microscope's again.
"""

from __future__ import annotations

import logging
import threading
import time
from contextlib import contextmanager
from copy import deepcopy
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Tuple,
    Union,
)

import numpy as np

from fibsem._timing import sim_delays_off, sim_sleep
from fibsem.devices.beam import UNBOUNDED_SHIFT_LIMITS, Beam
from fibsem.devices.chamber import Chamber
from fibsem.devices.chamber_camera import ChamberCamera
from fibsem.devices.core import Device, ParameterMetadata, Resources, resources_of
from fibsem.devices.entries import beam_type_of, named
from fibsem.devices.fm import FM, Camera, FilterSet, LightSource, Objective
from fibsem.devices.gis import GasInjector
from fibsem.devices.manipulator import Manipulator
from fibsem.devices.sample_loader import (
    GridExchangeError,
    Magazine,
    MagazineSlot,
    MagazineSlotState,
    SampleLoader,
    StageSample,
)
from fibsem.devices.scanner import Scanner
from fibsem.devices.sputter_coater import SputterCoater
from fibsem.devices.stage import (
    Stage,
    axis_limits_from_degrees,
    flip_stage_device_at_pose,
    flip_stage_poses,
)
from fibsem.drivers.demo.sim.faults import RAISES, raise_fired
from fibsem.drivers.demo.simulator import (
    BINNING_VALUES,
    EMISSION_WAVELENGTHS,
    EXCITATION_WAVELENGTHS,
    FM_ACTIVE_DEVICE,
    FM_ACTIVE_VIEW,
    SIM_CAMERA_BINNING,
    SIM_CAMERA_EXPOSURE_LIMITS,
    SIM_CAMERA_EXPOSURE_TIME,
    SIM_CAMERA_GAIN,
    SIM_CAMERA_OFFSET,
    SIM_CAMERA_PIXEL_SIZE,
    SIM_CAMERA_RESOLUTION,
    SIM_LIGHT_SOURCE_POWER,
    SIM_OBJECTIVE_FOCUS_POSITION,
    SIM_OBJECTIVE_INSERT_POSITION,
    SIM_OBJECTIVE_MAGNIFICATION,
    SIM_OBJECTIVE_NA,
    SIM_OBJECTIVE_POSITION_LIMITS,
    SIM_OBJECTIVE_RETRACT_POSITION,
    SIM_OBJECTIVE_TRAVEL_SECONDS,
    SIM_OBJECTIVE_USER_POSITION_LIMIT,
    STAGE_LIMITS_COMPUSTAGE,
    STAGE_LIMITS_DEFAULT,
    UINT16_MAX,
    UINT16_MIN,
    sim_is_compustage,
)
from fibsem.drivers.demo.stage_error import StageMoveError
from fibsem.fm.structures import (
    REFLECTION,
    ChannelSettings,
    EmissionFilter,
    emission_filter_for,
    matching_emission_filter,
)
from fibsem.structures.image import FibsemImage
from fibsem.structures.params import RangeLimit
from fibsem.structures.settings import (
    BeamSettings,
    BeamType,
    FibsemDetectorSettings,
    FibsemManipulatorPosition,
    FibsemRectangle,
    FibsemStagePosition,
    ImageSettings,
    Point,
    ScanMode,
)
from fibsem.structures.system import ChamberState, InsertableDeviceState
from fibsem.util.draw_numbers import draw_text

if TYPE_CHECKING:
    from fibsem.drivers.demo.microscope import (
        DemoFluorescenceMicroscope,
        DemoMicroscope,
    )
    from fibsem.drivers.demo.simulator import DemoParts, DemoSimulator
    from fibsem.drivers.registry import BuildContext
    from fibsem.structures.system import DeviceEntry

logger = logging.getLogger(__name__)


# The ranges the simulated beams take: wide enough for any real column's values.
_SIM_HFW_LIMITS = RangeLimit(min=100e-9, max=3e-3)
_SIM_DWELL_TIME_LIMITS = RangeLimit(min=1e-9, max=1e-3)


class DemoBeam(Beam):
    """A Demo beam.

    It keeps its own simulated column: ``sim_beam`` and ``sim_detector`` (the beam's
    and detector's settings), ``sim_on``, ``sim_blanked``, ``sim_scanning_mode`` and
    ``sim_scanning_mode_value``, copied when it is built from the starting
    ``electron_system`` or ``ion_system`` (``start``), and it never touches the microscope's again. The plasma gas is configuration
    (``system.ion``), not beam state, so it is still read and written there.
    """

    def __init__(
        self,
        beam_type: BeamType,
        parent: DemoMicroscope,
        connection: DemoSimulator,
        resources: Optional[Resources],
        start: DemoParts,
    ):
        super().__init__(beam_type, parent=parent, resources=resources)
        self.connection = connection
        start = (
            start.electron_system
            if beam_type is BeamType.ELECTRON
            else start.ion_system
        )
        self.sim_beam: BeamSettings = deepcopy(start.beam)
        self.sim_detector: FibsemDetectorSettings = deepcopy(start.detector)
        self.sim_on: bool = start.on
        self.sim_blanked: bool = start.blanked
        self.sim_scanning_mode: str = start.scanning_mode
        self.sim_scanning_mode_value = deepcopy(start.scanning_mode_value)
        self.sim_bit_depth: int = 8  # frames as acquired; 16 stretches them over uint16

    def _choices(self, key: str) -> ParameterMetadata:
        """The simulator's values for a parameter, as Demo's old
        ``get_available_values`` listed them."""
        from fibsem.drivers.demo import simulator as sim

        if key == "current":
            if self.beam_type is BeamType.ION:
                gas = self.read_plasma_gas() if self.available_plasma_gas() else None
                choices = sim.SIMULATOR_BEAM_CURRENTS[BeamType.ION][gas]
            else:
                choices = sim.SIMULATOR_BEAM_CURRENTS[BeamType.ELECTRON]
        elif key == "voltage":
            choices = (
                [2000, 5000, 10000, 20000, 30000]
                if self.beam_type is BeamType.ELECTRON
                else [500, 1000, 2000, 8000, 16000, 30000]
            )
        elif key == "detector_type":
            choices = ["ETD", "TLD", "EDS"]
        elif key == "detector_mode":
            choices = ["SecondaryElectrons", "BackscatteredElectrons", "EDS"]
        elif key == "plasma_gas":
            choices = sim.SIMULATOR_PLASMA_GASES
        else:
            raise KeyError(key)
        return ParameterMetadata(choices=list(choices))

    # Each parameter is the matching Demo branch as it stands.

    def read_voltage(self) -> float:
        return self.sim_beam.voltage

    def write_voltage(self, value: float) -> None:
        self.sim_beam.voltage = value

    def metadata_voltage(self) -> ParameterMetadata:
        return self._choices("voltage")

    def read_current(self) -> float:
        return self.sim_beam.beam_current

    def write_current(self, value: float) -> None:
        self.sim_beam.beam_current = value

    def metadata_current(self) -> ParameterMetadata:
        return self._choices("current")

    def read_working_distance(self) -> float:
        return self.sim_beam.working_distance

    def write_working_distance(self, value: float) -> None:
        self.sim_beam.working_distance = value

    def read_hfw(self) -> float:
        return self.sim_beam.hfw

    def write_hfw(self, value: float) -> None:
        self.sim_beam.hfw = value

    def metadata_hfw(self) -> ParameterMetadata:
        return ParameterMetadata(limits=_SIM_HFW_LIMITS)

    def read_scan_rotation(self) -> float:
        return float(self.sim_beam.scan_rotation)

    def write_scan_rotation(self, value: float) -> None:
        self.sim_beam.scan_rotation = float(value)

    def read_blanked(self) -> bool:
        return self.sim_blanked

    def write_blanked(self, value: bool) -> None:
        self.sim_blanked = value
        if not value and self.sim_scanning_mode == "spot":
            self.connection.burn_into_sample_scene(self.beam_type)  # the spot burn

    def read_detector_type(self) -> str:
        return self.sim_detector.type

    def write_detector_type(self, value: str) -> None:
        self.sim_detector.type = value

    def metadata_detector_type(self) -> ParameterMetadata:
        return self._choices("detector_type")

    def read_detector_mode(self) -> str:
        return self.sim_detector.mode

    def write_detector_mode(self, value: str) -> None:
        self.sim_detector.mode = value

    def metadata_detector_mode(self) -> ParameterMetadata:
        return self._choices("detector_mode")

    def read_detector_contrast(self) -> float:
        return self.sim_detector.contrast

    def write_detector_contrast(self, value: float) -> None:
        self.sim_detector.contrast = value

    def read_detector_brightness(self) -> float:
        return self.sim_detector.brightness

    def write_detector_brightness(self, value: float) -> None:
        self.sim_detector.brightness = value

    def read_resolution(self) -> tuple:
        return tuple(self.sim_beam.resolution)

    def write_resolution(self, value: tuple) -> None:
        self.sim_beam.resolution = value

    def read_bit_depth(self) -> int:
        return self.sim_bit_depth

    def write_bit_depth(self, value: int) -> None:
        self.sim_bit_depth = int(value)

    def read_dwell_time(self) -> float:
        return self.sim_beam.dwell_time

    def write_dwell_time(self, value: float) -> None:
        self.sim_beam.dwell_time = value

    def metadata_dwell_time(self) -> ParameterMetadata:
        return ParameterMetadata(limits=_SIM_DWELL_TIME_LIMITS)

    # Reads hand back a new Point, as the Demo branch does, so a caller can't change
    # the simulator's state through the value it was given.
    def read_stigmation(self) -> Point:
        return Point(self.sim_beam.stigmation.x, self.sim_beam.stigmation.y)

    def write_stigmation(self, value: Point) -> None:
        self.sim_beam.stigmation = value

    def read_shift(self) -> Point:
        return Point(self.sim_beam.shift.x, self.sim_beam.shift.y)

    def write_shift(self, value: Point) -> None:
        self.sim_beam.shift = value

    def metadata_shift(self) -> ParameterMetadata:
        # the simulator has no beam-shift range
        return ParameterMetadata(limits=UNBOUNDED_SHIFT_LIMITS)

    def read_on(self) -> bool:
        return self.sim_on

    def write_on(self, value: bool) -> None:
        self.sim_on = value

    def read_scanning_mode(self) -> ScanMode:
        return ScanMode(self.sim_scanning_mode)

    # The scan commands: the spot_mode, reduced_area and full_frame branches of _set.

    def _spot(self, point: Point) -> None:
        self.sim_scanning_mode = "spot"
        self.sim_scanning_mode_value = point

    def _reduced_area(self, area: FibsemRectangle) -> None:
        self.sim_scanning_mode = "reduced_area"
        self.sim_scanning_mode_value = area

    def _full_frame(self) -> None:
        self.sim_scanning_mode = "full_frame"
        self.sim_scanning_mode_value = None

    # Only a plasma ion column has a gas.
    def available_plasma_gas(self) -> bool:
        return self.beam_type is BeamType.ION and self.parent.system.ion.plasma

    def installed_plasma_gas(self) -> Optional[str]:
        """The ``sim:`` block's ``plasma_gas``, standing in for the instrument's."""
        if self.beam_type is not BeamType.ION:
            return None
        return self.parent.system.sim.get("plasma_gas")

    def read_plasma_gas(self) -> str:
        return self.parent.system.ion.plasma_gas

    def write_plasma_gas(self, value: str) -> None:
        # An unavailable gas logs and is ignored, as the Demo branch does.
        gases = self._choices("plasma_gas").choices
        logger.info(f"Checking if plasma_gas={value} is available ({BeamType.ION})")
        if value not in gases:
            logger.warning(
                f"Plasma gas {value} not available. Available values: {gases}"
            )
            return
        logger.info(f"Setting plasma gas to {value}... this may take some time...")
        self.parent.system.ion.plasma_gas = value
        logger.info(f"Plasma gas set to {value}.")

    def metadata_plasma_gas(self) -> ParameterMetadata:
        return self._choices("plasma_gas")

    # Imaging, the autofunctions and live view run on the simulator
    # (``DemoSimulator``), so the contract suite still compares like with like.

    def _acquire(self, image_settings: Optional[ImageSettings]) -> FibsemImage:
        image = self.connection.acquire(image_settings, self.beam_type)
        if self.sim_bit_depth == 16 and image.data.dtype == np.uint8:
            image.data = image.data.astype(np.uint16) * 257  # 0-255 over 0-65535
        return image

    def _autocontrast(self, reduced_area: Optional[FibsemRectangle]) -> None:
        self.connection.autocontrast(self.beam_type, reduced_area)

    def _auto_focus(self, reduced_area: Optional[FibsemRectangle]) -> None:
        self.connection.auto_focus(self.beam_type, reduced_area)

    def _live(self, stop: threading.Event) -> None:
        self.connection.live(self.beam_type, stop, self.live_frame.emit)

    # "preset" is not implemented: Demo has no presets, so it is absent.


class DemoStage(Stage):
    """The Demo stage.

    It keeps its own simulated stage in ``sim_position``, ``sim_homed`` and
    ``sim_linked``, copied when it is built from the starting ``stage_system``
    (``start``), and it never touches the microscope's again. A microscope that
    builds it routes the stage keys to it (``DemoMicroscope``).

    Positions come back as a copy, never the simulator's live object, so the cached
    value can't change under a reader. And ``_get_axis_limits`` gives r and t in degrees
    while positions are in radians; the metadata here converts them, so limits and
    values share one unit.
    """

    def __init__(
        self,
        parent: DemoMicroscope,
        resources: Optional[Resources],
        start: DemoParts,
    ):
        super().__init__(parent=parent, resources=resources)
        start = start.stage_system
        self.sim_position: FibsemStagePosition = deepcopy(start.position)
        self.sim_homed: bool = start.is_homed
        self.sim_linked: bool = start.is_linked
        # Read once when built, as a vendor's stage type and limits would be at
        # connect. The `sim:` block stands in for the hardware probe.
        self.compustage: bool = sim_is_compustage(parent.system)
        self._axis_limits = (
            STAGE_LIMITS_COMPUSTAGE if self.compustage else STAGE_LIMITS_DEFAULT
        )
        # Off unless `sim.stage_error` turns it on (`fibsem.drivers.demo.stage_error`).
        self.sim_error = StageMoveError.from_config(
            (parent.system.sim or {}).get("stage_error")
        )
        if self.sim_error is not None:
            self.sim_error.start_at(self.sim_position)
        # m in x a sample fault has left the stage off by (sim_faults: stage_off)
        self.sim_fault_offset = 0.0

    # -- position ----------------------------------------------------------------

    def read_position(self) -> FibsemStagePosition:
        sim_sleep(0.1)  # the read delay the Demo branch has
        return deepcopy(self.sim_position)

    def sim_actual(self, position: FibsemStagePosition) -> FibsemStagePosition:
        """Where the stage really is when it reads back `position`: the same, unless
        the stage error is on or a fault landed it off. The sample scene renders
        here."""
        if self.sim_error is not None:
            position = self.sim_error.actual(position)
        if self.sim_fault_offset and position.x is not None:
            position = deepcopy(position)
            position.x += self.sim_fault_offset
        return position

    def sim_calibrated(self, position: FibsemStagePosition) -> FibsemStagePosition:
        """Where a position saved on this stage really is, without a move's jitter."""
        if self.sim_error is None:
            return position
        return self.sim_error.calibrated(position)

    def metadata_position(self) -> ParameterMetadata:
        # The axes are the ones the simulator gives limits for: a compustage has no r.
        limits = axis_limits_from_degrees(self._axis_limits)
        return ParameterMetadata(limits=limits)

    # -- homing and linking -----------------------------------------------------------

    def read_homed(self) -> bool:
        return self.sim_homed

    # A compustage can't link, so "linked" is absent and link() is unavailable.
    def available_linked(self) -> bool:
        return not self.compustage

    def has_builtin_shuttle(self) -> bool:
        return self.compustage

    # The simulated compustage mirrors its back views as the instrument it stands for.
    def mirrors_back_view(self) -> bool:
        return self.compustage

    # The simulator is a compustage or an offset stage by its configuration.
    def poses(
        self, rotation_reference: float, shuttle_pre_tilt: float, fib_column_tilt: float
    ) -> Dict[str, FibsemStagePosition]:
        if self.compustage:
            return flip_stage_poses(
                rotation_reference, shuttle_pre_tilt, fib_column_tilt
            )
        return super().poses(rotation_reference, shuttle_pre_tilt, fib_column_tilt)

    def device_at_pose(self, orientation: str) -> Optional[str]:
        if self.compustage:
            return flip_stage_device_at_pose(orientation)
        return super().device_at_pose(orientation)

    def read_linked(self) -> bool:
        return self.sim_linked

    # -- commands ---------------------------------------------------------------------

    def _move_absolute(self, position: FibsemStagePosition) -> None:
        from fibsem.drivers.demo.simulator import STAGE_MOVEMENT_SLEEP_TIME

        sim_sleep(STAGE_MOVEMENT_SLEEP_TIME)
        before = deepcopy(self.sim_position)
        for axis in ("x", "y", "z", "r", "t"):
            value = getattr(position, axis)
            if value is not None:
                setattr(self.sim_position, axis, value)
        self._moved(before)
        logger.debug({"msg": "move_stage_absolute", "position": position.to_dict()})

    def _move_relative(self, delta: FibsemStagePosition) -> None:
        from fibsem.drivers.demo.simulator import STAGE_MOVEMENT_SLEEP_TIME

        sim_sleep(STAGE_MOVEMENT_SLEEP_TIME)
        before = deepcopy(self.sim_position)
        self.sim_position += delta
        self._moved(before)
        logger.debug({"msg": "move_stage_relative", "position": delta.to_dict()})

    def _moved(self, before: FibsemStagePosition) -> None:
        due = getattr(getattr(self.parent, "_connection", None), "faults_due", None)
        fired = {} if due is None else due("move")
        if any(kind in fired for kind in RAISES):
            # refused or failed: the stage where it was
            self.sim_position = before
            raise_fired(fired, self.safety_halt, f"{self.name}.move")
        if "stage_off" in fired:
            self.sim_fault_offset += fired["stage_off"].amount
        if self.sim_error is None:
            return
        self.sim_error.moved(before, self.sim_position)
        actual = self.sim_error.actual(self.sim_position)
        logger.debug(
            {
                "msg": "sim_stage_error",
                "reported": self.sim_position.to_dict(),
                "actual_xy": (actual.x, actual.y),
            }
        )

    def _home(self) -> None:
        logger.info("Homing stage...")
        self.sim_homed = True
        logger.info("Stage homed.")

    def _link(self) -> None:
        logger.info("Linking stage...")
        self.sim_linked = True
        logger.info("Stage linked.")


class DemoXYZStage(Stage):
    """A Demo stage with only x, y and z, built when there is no Demo microscope:
    the stage of a standalone instrument, such as a cryo-FM's sample stage. It
    keeps its position in ``sim_position`` and has no homing or linking."""

    LIMITS = {axis: STAGE_LIMITS_DEFAULT[axis] for axis in ("x", "y", "z")}

    def __init__(self, resources: Optional[Resources] = None):
        super().__init__(parent=None, resources=resources)
        self.sim_position = FibsemStagePosition(x=0.0, y=0.0, z=0.0)

    def read_position(self) -> FibsemStagePosition:
        return deepcopy(self.sim_position)

    def metadata_position(self) -> ParameterMetadata:
        return ParameterMetadata(limits=dict(self.LIMITS))

    def _move_absolute(self, position: FibsemStagePosition) -> None:
        for axis in self.LIMITS:
            value = getattr(position, axis)
            if value is not None:
                setattr(self.sim_position, axis, value)

    def _move_relative(self, delta: FibsemStagePosition) -> None:
        for axis in self.LIMITS:
            value = getattr(delta, axis)
            if value is not None:
                setattr(
                    self.sim_position, axis, getattr(self.sim_position, axis) + value
                )


def _insertable_state(inserted: bool) -> InsertableDeviceState:
    return (
        InsertableDeviceState.INSERTED if inserted else InsertableDeviceState.RETRACTED
    )


class DemoChamberCamera(ChamberCamera):
    """The Demo chamber camera: the simulator's chamber frame
    (``DemoSimulator.chamber_frame``), which takes the simulated imaging channel as
    Thermo's does."""

    def __init__(
        self,
        parent: DemoMicroscope,
        connection: DemoSimulator,
        resources: Optional[Resources],
    ):
        super().__init__(parent=parent, resources=resources)
        self.connection = connection

    def _acquire(self) -> np.ndarray:
        return self.connection.chamber_frame()


class DemoChamber(Chamber):
    """The Demo chamber.

    It keeps its own simulated chamber in ``sim_state`` and ``sim_pressure``, copied
    when it is built from the starting ``chamber`` (``start``), and it never touches
    the microscope's again. A microscope that builds it routes the chamber keys to it
    (``DemoMicroscope``). Each method does what the matching part of the Demo did
    before devices, on that copy:

    - ``read_state`` / ``read_pressure``: the ``chamber_state`` / ``chamber_pressure``
      branches of ``_get``;
    - ``_pump`` / ``_vent``: the ``pump_chamber`` / ``vent_chamber`` branches of
      ``_set``.
    """

    def __init__(
        self,
        parent: DemoMicroscope,
        resources: Optional[Resources],
        start: DemoParts,
    ):
        super().__init__(parent=parent, resources=resources)
        chamber = start.chamber
        self.sim_state = ChamberState.from_name(chamber.state)
        self.sim_pressure: float = chamber.pressure

    def read_state(self) -> ChamberState:
        return self.sim_state

    def read_pressure(self) -> float:
        return self.sim_pressure

    def _pump(self) -> None:
        logger.info("Pumping chamber...")
        self.sim_state = ChamberState.PUMPED
        self.sim_pressure = 1e-6
        logger.info("Chamber pumped.")

    def _vent(self) -> None:
        logger.info("Venting chamber...")
        self.sim_state = ChamberState.VENTED
        self.sim_pressure = 1e5
        logger.info("Chamber vented.")


# Demo's two saved positions. insert_manipulator goes to PARK and
# retract_manipulator to the origin, which is also EUCENTRIC.
_DEMO_PARK = FibsemManipulatorPosition(x=0, y=0, z=180e-6, r=0, t=0)
_DEMO_ORIGIN = FibsemManipulatorPosition(x=0, y=0, z=0, r=0, t=0)


class DemoManipulator(Manipulator):
    """The Demo manipulator.

    It keeps its own simulated needle in ``sim_position`` and ``sim_inserted``,
    copied when it is built from the starting ``manipulator_system`` (``start``), and
    it never touches the microscope's again. A microscope that builds it routes the
    manipulator keys to it (``DemoMicroscope``). Each method does what the matching
    part of the Demo did before devices, on that copy:

    - ``read_position`` / ``read_state``: the ``manipulator_position`` /
      ``manipulator_state`` branches of ``_get``;
    - ``saved_position``: ``_get_saved_manipulator_position``;
    - ``_insert`` / ``_retract``: ``insert_manipulator`` / ``retract_manipulator``,
      which go to one fixed position each, whatever name is asked for;
    - ``_move_absolute`` / ``_move_relative``: ``move_manipulator_absolute`` /
      ``move_manipulator_relative``.

    As with the stage, positions come back as a copy, and a move keeps a copy of
    the position it was given, so neither side can change the other's object.
    """

    def __init__(
        self,
        parent: DemoMicroscope,
        resources: Optional[Resources],
        start: DemoParts,
    ):
        super().__init__(parent=parent, resources=resources)
        start = start.manipulator_system
        self.sim_position: FibsemManipulatorPosition = deepcopy(start.position)
        self.sim_inserted: bool = start.inserted

    def is_installed(self) -> Optional[bool]:
        """The ``sim:`` block's ``has_manipulator``, standing in for the instrument's
        answer; absent is "cannot say", which is the Demo default: fitted."""
        return self.parent.system.sim.get("has_manipulator")

    def read_position(self) -> FibsemManipulatorPosition:
        return deepcopy(self.sim_position)

    def read_state(self) -> InsertableDeviceState:
        return _insertable_state(self.sim_inserted)

    def named_positions(self) -> List[str]:
        return ["PARK", "EUCENTRIC"]

    def saved_position(self, name: str = "PARK") -> FibsemManipulatorPosition:
        if name == "PARK":
            return deepcopy(_DEMO_PARK)
        if name == "EUCENTRIC":
            return deepcopy(_DEMO_ORIGIN)
        raise ValueError(f"Unknown manipulator position: {name}")

    def _insert(self, name: str) -> None:
        logger.info(f"Inserting manipulator to {name}...")
        self._move_absolute(_DEMO_PARK)
        self.sim_inserted = True
        logger.debug({"msg": "insert_manipulator", "name": name})

    def _retract(self) -> None:
        logger.info("Retracting manipulator...")
        self._move_absolute(_DEMO_ORIGIN)
        self.sim_inserted = False
        logger.debug({"msg": "retract_manipulator"})

    def _move_absolute(self, position: FibsemManipulatorPosition) -> None:
        logger.info(f"Moving manipulator: {position} (Absolute)")
        self.sim_position = deepcopy(position)
        logger.debug(
            {"msg": "move_manipulator_absolute", "position": position.to_dict()}
        )

    def _move_relative(self, delta: FibsemManipulatorPosition) -> None:
        logger.info(f"Moving manipulator: {delta} (Relative)")
        self.sim_position += delta
        logger.debug({"msg": "move_manipulator_relative", "position": delta.to_dict()})

    def _move_corrected(self, dx: float, dy: float, beam_type: BeamType) -> None:
        # Demo applies no correction: dx and dy go straight onto x and y.
        logger.info(
            f"Moving manipulator: dx={dx:.2e}, dy={dy:.2e}, "
            f"beam_type = {beam_type.name} (Corrected)"
        )
        self._move_relative(FibsemManipulatorPosition(x=dx, y=dy))

    def _stop(self) -> None:
        # Its moves finish before they return, so there is never one to stop.
        logger.info("Stopping manipulator.")


# -- The sample loader --------------------------------------------------------------


class DemoSampleLoader(SampleLoader):
    """An in-memory autoloader for a simulated compustage system.

    ``occupied`` lists the 1-based magazine slots that hold a grid, as printed on a
    real magazine; ``names`` maps a slot number to the description its grid carries
    (an occupied slot without one reads blank, as on the hardware, and the grid model
    calls it ``Grid-NN``). The slot of the grid on the stage reads ``LOADED``, as
    AutoScript 4.14 reports it.

    ``fail_next_exchange`` makes the next load or unload raise ``GridExchangeError``
    and change nothing, so a run's load-failure path can be exercised.
    ``exchange_delay`` is how long each load and each unload pretends to take, and
    ``scan_delay`` a scan, through ``sim_sleep`` (a no-op under
    ``FIBSEM_SIM_NO_DELAY=1``, as the tests run). ``start_unscanned`` starts the
    magazine as a real one reads after it has been undocked: every slot ``UNKNOWN``
    until a scan; a read does not change that.

    ``sim_grid_position`` is where this autoloader really puts a grid, (x, y, z) in
    metres from the stage origin, as a real Arctis does; the simulated
    scene draws a loaded grid there. None puts it at the origin.
    """

    def __init__(
        self,
        parent: Any = None,
        resources: Optional[Resources] = None,
        capacity: int = 12,
        occupied: Iterable[int] = (),
        names: Optional[Mapping[Union[int, str], str]] = None,
        exchange_delay: float = 0.0,
        start_unscanned: bool = False,
        scan_delay: float = 0.0,
        grid_position: Optional[Tuple[float, float, float]] = None,
    ):
        super().__init__(parent=parent, resources=resources)
        self.sim_capacity = int(capacity)
        self.exchange_delay = float(exchange_delay)
        self.scan_delay = float(scan_delay)
        self.sim_grid_position = (
            tuple(float(v) for v in grid_position) if grid_position else None
        )
        self.fail_next_exchange = False
        names = names or {}
        # slot number -> description, for each slot holding a grid
        self.sim_grids: Dict[int, str] = {}
        for number in occupied:
            number = int(number)
            if not 1 <= number <= self.sim_capacity:
                raise ValueError(
                    f"Magazine slot {number} is outside capacity {self.sim_capacity}."
                )
            self.sim_grids[number] = str(
                names.get(number, names.get(str(number))) or ""
            )
        self.sim_on_stage: Optional[int] = None  # the slot whose grid is on the stage
        self.sim_scanned = not start_unscanned

    def read_magazine(self) -> Magazine:
        slots = []
        for number in range(1, self.sim_capacity + 1):
            if not self.sim_scanned:
                slots.append(MagazineSlot(number, MagazineSlotState.UNKNOWN))
            elif number == self.sim_on_stage:
                slots.append(
                    MagazineSlot(
                        number, MagazineSlotState.LOADED, self.sim_grids[number]
                    )
                )
            elif number in self.sim_grids:
                slots.append(
                    MagazineSlot(
                        number, MagazineSlotState.OCCUPIED, self.sim_grids[number]
                    )
                )
            else:
                slots.append(MagazineSlot(number, MagazineSlotState.EMPTY))
        return Magazine(tuple(slots))

    def read_on_stage(self) -> StageSample:
        if self.sim_on_stage is None:
            return StageSample(present=False)
        return StageSample(present=True, description=self.sim_grids[self.sim_on_stage])

    def read_capacity(self) -> int:
        return self.sim_capacity

    def read_exchange_time(self) -> float:
        """An unload and a load, each ``exchange_delay``."""
        return 2 * self.exchange_delay

    def _load(self, slot: int) -> None:
        if slot not in self.sim_grids:
            raise GridExchangeError(f"Magazine slot {slot} holds no grid.")
        if self.sim_on_stage is not None:
            raise GridExchangeError("A grid is already on the stage; unload it first.")
        self._exchange()
        self.sim_on_stage = slot

    def _unload(self) -> None:
        if self.sim_on_stage is None:
            return
        self._exchange()
        self.sim_on_stage = None

    def _scan(self) -> None:
        sim_sleep(self.scan_delay)
        self.sim_scanned = True

    def _set_description(self, slot: int, text: str) -> None:
        if not 1 <= slot <= self.sim_capacity:
            raise GridExchangeError(f"The sample loader has no slot {slot}.")
        if slot in self.sim_grids:
            self.sim_grids[slot] = text

    def _exchange(self) -> None:
        if self.fail_next_exchange:
            self.fail_next_exchange = False
            raise GridExchangeError("Simulated autoloader exchange failure.")
        sim_sleep(self.exchange_delay)


# The keys a Demo sample loader entry takes, and their defaults. A simulator
# configuration from before the entry had them under `sim.loader`, which is still
# read for any key the entry leaves out.
DEMO_SAMPLE_LOADER_KEYS: Dict[str, Any] = {
    "capacity": 12,
    "occupied": (),
    "names": None,
    "exchange_delay": 0.0,
    "start_unscanned": False,
    "scan_delay": 0.0,
    "grid_position": None,
}


# -- The gas injector and the sputter coater ----------------------------------------


class DemoGasInjector(GasInjector):
    """A simulated GIS port, or multichem.

    It keeps its needle, heater and valve in ``sim_inserted``, ``sim_heated`` and
    ``sim_opened``, retracted, off and closed to start. The heater reads
    ``heated_temperature`` while on and ``room_temperature`` while off, and turning it
    on takes ``heater_delay``; a purge's wait takes as long as it asks. Both go
    through ``sim_sleep``, so they are skipped under ``FIBSEM_SIM_NO_DELAY=1``, as the
    tests run. It takes any insert position, and a gas given to ``heater_on``
    becomes its ``gas``.

    ``sim_purges`` records each purge's seconds, so a test can see one ran.
    """

    def __init__(
        self,
        parent: Any = None,
        resources: Optional[Resources] = None,
        gas: str = "Pt",
        heater_delay: float = 0.0,
        room_temperature: float = 293.0,
        heated_temperature: float = 310.0,
    ):
        super().__init__(parent=parent, resources=resources)
        self.sim_gas = str(gas)
        self.heater_delay = float(heater_delay)
        self.room_temperature = float(room_temperature)
        self.heated_temperature = float(heated_temperature)
        self.sim_inserted = False
        self.sim_heated = False
        self.sim_opened = False
        self.sim_position: Optional[str] = None
        self.sim_purges: List[float] = []
        self.sim_opened_at: Optional[float] = None
        # simulated seconds open, from a wait that skips its delay
        self.sim_open_seconds = 0.0

    def is_installed(self) -> Optional[bool]:
        return True

    def read_gas(self) -> str:
        return self.sim_gas

    def read_state(self) -> InsertableDeviceState:
        return _insertable_state(self.sim_inserted)

    def read_heated(self) -> bool:
        return self.sim_heated

    def read_opened(self) -> bool:
        return self.sim_opened

    def read_temperature(self) -> float:
        return self.heated_temperature if self.sim_heated else self.room_temperature

    def _insert(self, position: Optional[str]) -> None:
        logger.info(f"Inserting {self.name}" + (f" to {position}" if position else ""))
        self.sim_inserted = True
        self.sim_position = position

    def _retract(self) -> None:
        logger.info(f"Retracting {self.name}")
        self.sim_inserted = False
        self.sim_position = None

    def _heater_on(self, gas: Optional[str]) -> None:
        if gas:
            self.sim_gas = str(gas)
        logger.info(f"Heating {self.name} ({self.sim_gas})...")
        sim_sleep(self.heater_delay)
        self.sim_heated = True

    def _heater_off(self) -> None:
        logger.info(f"Turning off the {self.name} heater")
        self.sim_heated = False

    def _open(self) -> None:
        logger.info(f"Opening the {self.name} valve")
        scene = _sample_scene(self.parent)
        if scene is not None and "gis_closed" in scene.due("gis"):
            return  # a fault: the valve stays shut and reads closed
        self.sim_opened = True
        self.sim_opened_at = time.monotonic()
        self.sim_open_seconds = 0.0

    def _close(self) -> None:
        logger.info(f"Closing the {self.name} valve")
        self.sim_opened = False
        if self.sim_opened_at is not None:
            # the sample is coated for as long as the valve was open
            scene = _sample_scene(self.parent)
            if scene is not None:
                elapsed = time.monotonic() - self.sim_opened_at
                scene.deposit(max(elapsed, self.sim_open_seconds))
            self.sim_opened_at = None

    def _purge(self, seconds: float) -> None:
        self.sim_purges.append(seconds)
        super()._purge(seconds)

    def _wait(self, seconds: float) -> None:
        sim_sleep(seconds)


def _sample_scene(microscope: Any) -> Any:
    """The simulator's sample scene behind a Demo microscope, when it has one."""
    return getattr(getattr(microscope, "_connection", None), "sample_scene", None)


# The keys a Demo gas injector entry takes, and their defaults.
DEMO_GIS_KEYS: Dict[str, Any] = {
    "gas": "Pt",
    "heater_delay": 0.0,
    "room_temperature": 293.0,
    "heated_temperature": 310.0,
}


class DemoSputterCoater(SputterCoater):
    """A simulated sputter coater.

    ``current`` starts at ``current`` and is limited to ``current_limits``, in
    amperes; ``coats_grids`` says whether ``run`` takes the grids to coat, as a coater
    that moves the stage to each grid itself does. A run takes as long as it asks
    (``sim_sleep``, skipped under ``FIBSEM_SIM_NO_DELAY=1``), with the coater
    inserted for it, and is recorded in ``sim_runs`` as (seconds, grids, current).
    """

    def __init__(
        self,
        parent: Any = None,
        resources: Optional[Resources] = None,
        current: float = 1.0e-9,
        current_limits: Tuple[float, float] = (1.0e-9, 1.0e-6),
        coats_grids: bool = False,
    ):
        super().__init__(parent=parent, resources=resources)
        low, high = (float(v) for v in current_limits)
        self.sim_limits = RangeLimit(min=low, max=high)
        self.sim_current = float(current)
        self.coats_grids = bool(coats_grids)
        self.sim_inserted = False
        self.sim_runs: List[Tuple[float, Optional[Tuple[int, ...]], float]] = []

    def is_installed(self) -> Optional[bool]:
        return True

    def read_current(self) -> float:
        return self.sim_current

    def write_current(self, value: float) -> None:
        self.sim_current = float(value)

    def metadata_current(self) -> ParameterMetadata:
        return ParameterMetadata(limits=self.sim_limits)

    def read_inserted(self) -> bool:
        return self.sim_inserted

    def _run(self, seconds: float, grids: Optional[Tuple[int, ...]]) -> None:
        on = f" on grids {list(grids)}" if grids else ""
        logger.info(f"Sputtering for {seconds} s at {self.sim_current:.2e} A{on}...")
        self.sim_inserted = True
        try:
            sim_sleep(seconds)
            self.sim_runs.append((seconds, grids, self.sim_current))
            scene = _sample_scene(self.parent)
            if scene is not None:
                scene.sputter(seconds)
        finally:
            self.sim_inserted = False


# The keys a Demo sputter coater entry takes, and their defaults.
DEMO_SPUTTER_COATER_KEYS: Dict[str, Any] = {
    "current": 1.0e-9,
    "current_limits": (1.0e-9, 1.0e-6),
    "coats_grids": False,
}


# -- The scan generator ------------------------------------------------------------


class DemoScanGenerator(Scanner):
    """A simulated external scan generator, for testing a beam's ``scanner`` binding
    without hardware. Each frame is noise with "SG" drawn on it, so an image it
    scanned is told apart from the vendor's "SEM"/"FIB". A frame takes its dwell
    time per pixel (``sim_sleep``'s rule: none under the tests), and ``stop`` ends a
    frame in flight."""

    def __init__(self, name: str, parent: Any = None, **kwargs: Any):
        super().__init__(name=name, parent=parent, **kwargs)
        self._stop_event = threading.Event()
        self._frames: Dict[Tuple[int, int], np.ndarray] = {}
        self.sim_frames = 0
        """How many frames it has scanned, for tests to see that it was used."""

    def _acquire(self, resolution: Tuple[int, int], dwell_time: float) -> np.ndarray:
        self._stop_event.clear()
        duration = dwell_time * resolution[0] * resolution[1]
        if not sim_delays_off():
            self._stop_event.wait(duration)
        shape = (resolution[1], resolution[0])
        if resolution not in self._frames:
            self._frames[resolution] = draw_text(
                "SG",
                size=(resolution[0] // 4, resolution[1] // 4),
                thickness=max(1, min(48, resolution[0] // 16)),
                image_shape=shape,
            )
        noise = np.random.randint(0, 255, size=shape, dtype=np.uint8)
        text = self._frames[resolution]
        self.sim_frames += 1
        return np.where(text > 0, text, noise).astype(np.uint8)

    def _stop(self) -> None:
        self._stop_event.set()


# -- Builders by entry --------------------------------------------------------------
#
# The Demo driver's device builders (``DRIVER.devices`` in ``device_demo``): each
# builds one device from its ``hardware.devices`` entry. The devices of one connect
# share their starting parts and resources through the build context, and each device is named after its entry.


def _demo_start(context: "BuildContext") -> Tuple[Resources, "DemoParts"]:
    from fibsem.drivers.demo.simulator import initial_demo_parts

    if "Demo" not in context.shared:
        microscope = context.microscope
        context.shared["Demo"] = (
            resources_of(microscope),
            initial_demo_parts(microscope.system),
        )
    return context.shared["Demo"]


def build_demo_beam(entry: "DeviceEntry", context: "BuildContext") -> DemoBeam:
    """The beam an ``electron`` or ``ion`` entry names."""
    beam_type = beam_type_of(entry)
    resources, start = _demo_start(context)
    microscope = context.microscope
    return DemoBeam(
        beam_type, microscope, microscope._connection, resources, start
    ).connect()


def build_demo_stage(entry: "DeviceEntry", context: "BuildContext") -> Stage:
    """The Demo microscope's stage, or with no microscope an x, y, z stage."""
    if context.microscope is None:
        return named(DemoXYZStage(), entry)
    return named(DemoStage(context.microscope, *_demo_start(context)), entry)


def build_demo_chamber(entry: "DeviceEntry", context: "BuildContext") -> DemoChamber:
    return named(DemoChamber(context.microscope, *_demo_start(context)), entry)


def build_demo_chamber_camera(
    entry: "DeviceEntry", context: "BuildContext"
) -> DemoChamberCamera:
    resources, _ = _demo_start(context)
    microscope = context.microscope
    return named(
        DemoChamberCamera(microscope, microscope._connection, resources), entry
    )


def build_demo_manipulator(
    entry: "DeviceEntry", context: "BuildContext"
) -> DemoManipulator:
    return named(DemoManipulator(context.microscope, *_demo_start(context)), entry)


def build_demo_sample_loader(
    entry: "DeviceEntry", context: "BuildContext"
) -> DemoSampleLoader:
    """The simulated autoloader, from its entry's keys (``DEMO_SAMPLE_LOADER_KEYS``),
    each falling back to the ``sim.loader`` block, then the default."""
    microscope = context.microscope
    system = getattr(microscope, "system", None)
    legacy = (getattr(system, "sim", None) or {}).get("loader") or {}
    keys = {
        key: entry.options.get(key, legacy.get(key, default))
        for key, default in DEMO_SAMPLE_LOADER_KEYS.items()
    }
    resources, _ = _demo_start(context)
    return named(
        DemoSampleLoader(
            microscope,
            resources,
            capacity=int(keys["capacity"]),
            occupied=keys["occupied"] or (),
            names=keys["names"] or {},
            exchange_delay=float(keys["exchange_delay"]),
            start_unscanned=bool(keys["start_unscanned"]),
            scan_delay=float(keys["scan_delay"]),
            grid_position=keys["grid_position"] or None,
        ),
        entry,
    )


def build_demo_gis(entry: "DeviceEntry", context: "BuildContext") -> DemoGasInjector:
    """A simulated gas injector, from its entry's keys (``DEMO_GIS_KEYS``)."""
    keys = {key: entry.options.get(key, d) for key, d in DEMO_GIS_KEYS.items()}
    resources, _ = _demo_start(context)
    return named(
        DemoGasInjector(
            context.microscope,
            resources,
            gas=str(keys["gas"]),
            heater_delay=float(keys["heater_delay"]),
            room_temperature=float(keys["room_temperature"]),
            heated_temperature=float(keys["heated_temperature"]),
        ),
        entry,
    )


def build_demo_sputter_coater(
    entry: "DeviceEntry", context: "BuildContext"
) -> DemoSputterCoater:
    """A simulated sputter coater, from its entry's keys
    (``DEMO_SPUTTER_COATER_KEYS``)."""
    keys = {
        key: entry.options.get(key, d) for key, d in DEMO_SPUTTER_COATER_KEYS.items()
    }
    resources, _ = _demo_start(context)
    return named(
        DemoSputterCoater(
            context.microscope,
            resources,
            current=float(keys["current"]),
            current_limits=tuple(keys["current_limits"]),
            coats_grids=bool(keys["coats_grids"]),
        ),
        entry,
    )


def build_demo_scan_generator(
    entry: "DeviceEntry", context: "BuildContext"
) -> DemoScanGenerator:
    """A simulated scan generator. It has resources of its own, as a unit on its own
    cable would: scanning with it doesn't hold the microscope's locks."""
    return DemoScanGenerator(
        entry.name, context.microscope, resources=Resources()
    ).connect()


# -- The FM -------------------------------------------------------------------------
#
# The Demo FM's parts as devices. Each keeps its own simulated part in sim_*
# fields, starting from the ``SIM_*`` values. The Demo's ``fm`` is the FM API over them
# (``fibsem.fm.microscope``), and the group holds the FM's share of the Demo's imaging
# channel (``DemoFMChannel``).


class DemoCamera(Camera):
    """The Demo FM camera, on its own simulated camera.

    It images the sample scene when the microscope has one (``render_fm_scene``,
    reading the channel and focus through the microscope's ``fm``), and the stock
    noise frame with a numbered "FM<n>" otherwise.
    """

    def __init__(
        self,
        parent: Optional[DemoMicroscope] = None,
        resources: Optional[Resources] = None,
    ):
        super().__init__(name="camera", parent=parent, resources=resources)
        self.sim_exposure_time: float = SIM_CAMERA_EXPOSURE_TIME
        self.sim_binning: int = SIM_CAMERA_BINNING
        self.sim_gain: float = SIM_CAMERA_GAIN
        self.sim_offset: float = SIM_CAMERA_OFFSET
        self.sim_sensor_pixel_size: Tuple[float, float] = SIM_CAMERA_PIXEL_SIZE
        self.sim_sensor_resolution: Tuple[int, int] = SIM_CAMERA_RESOLUTION
        self.sim_index: int = 0
        self._frames: Dict[Tuple[int, Tuple[int, int]], np.ndarray] = {}

    def read_exposure_time(self) -> float:
        return self.sim_exposure_time

    def write_exposure_time(self, value: float) -> None:
        self.sim_exposure_time = value

    def metadata_exposure_time(self) -> ParameterMetadata:
        low, high = SIM_CAMERA_EXPOSURE_LIMITS
        return ParameterMetadata(limits=RangeLimit(min=low, max=high))

    def read_binning(self) -> int:
        return self.sim_binning

    def write_binning(self, value: int) -> None:
        if value not in BINNING_VALUES:
            raise ValueError(
                f"Binning must be one of {tuple(BINNING_VALUES)}, got {value}"
            )
        self.sim_binning = value

    def metadata_binning(self) -> ParameterMetadata:
        return ParameterMetadata(choices=list(BINNING_VALUES))

    def read_gain(self) -> float:
        return self.sim_gain

    def write_gain(self, value: float) -> None:
        if value < 0:
            raise ValueError("Gain must be non-negative.")
        self.sim_gain = value

    def read_offset(self) -> float:
        return self.sim_offset

    def write_offset(self, value: float) -> None:
        if value < 0:
            raise ValueError("Offset must be non-negative.")
        self.sim_offset = value

    def read_pixel_size(self) -> tuple:
        x, y = self.sim_sensor_pixel_size
        return (x * self.sim_binning, y * self.sim_binning)

    def read_resolution(self) -> tuple:
        width, height = self.sim_sensor_resolution
        return (width // self.sim_binning, height // self.sim_binning)

    def _acquire(self) -> np.ndarray:
        from fibsem.drivers.demo.simulator import render_fm_scene

        resolution = self.read_resolution()
        fm = getattr(self.parent, "fm", None)
        if fm is not None:
            frame = render_fm_scene(
                fm, self.sim_exposure_time, self.read_pixel_size()[0], resolution
            )
            if frame is not None:
                self.sim_index += 1
                return frame
        sim_sleep(self.sim_exposure_time)
        noise = np.random.randint(
            UINT16_MIN, UINT16_MAX, size=resolution[::-1], dtype=np.uint16
        )
        key = (self.sim_index % 10, resolution)
        if key not in self._frames:
            self._frames[key] = draw_text(
                f"FM{key[0]}",
                size=(resolution[0] // 4, resolution[1] // 4),
                thickness=min(64, resolution[0] // 16),
                image_shape=resolution[::-1],
            )
        self.sim_index += 1
        number = self._frames[key]
        return np.where(number > 0, number, noise)


class DemoLightSource(LightSource):
    """The Demo FM light source: one power, a fraction of the maximum, unchecked."""

    def __init__(
        self,
        parent: Optional[DemoMicroscope] = None,
        resources: Optional[Resources] = None,
    ):
        super().__init__(name="light_source", parent=parent, resources=resources)
        self.sim_power: float = SIM_LIGHT_SOURCE_POWER

    def read_power(self) -> float:
        return self.sim_power

    def write_power(self, value: float) -> None:
        self.sim_power = value

    def metadata_power(self) -> ParameterMetadata:
        return ParameterMetadata(limits=RangeLimit(min=0.0, max=1.0))


class DemoFilterSet(FilterSet):
    """The Demo FM filter set: Thermo's, simulated. Its excitation bands are
    ``EXCITATION_WAVELENGTHS``, and a wavelength between them selects the nearest, as
    on the hardware. Its emission filters are reflection and one multi-band filter
    whose bands aren't reported.

    Both are settings for the next exposure, as on every driver: the Demo FM has no
    wheel to read, and the camera renders whatever they say.
    """

    def __init__(
        self,
        parent: Optional[DemoMicroscope] = None,
        resources: Optional[Resources] = None,
    ):
        super().__init__(name="filter_set", parent=parent, resources=resources)
        self.sim_excitation_wavelength: float = EXCITATION_WAVELENGTHS[0]
        self.sim_emission_filter: EmissionFilter = REFLECTION

    @staticmethod
    def _emission_filters() -> List[EmissionFilter]:
        return [emission_filter_for(value, {}) for value in EMISSION_WAVELENGTHS]

    def read_excitation_wavelength(self) -> float:
        return self.sim_excitation_wavelength

    def write_excitation_wavelength(self, value: float) -> None:
        self.sim_excitation_wavelength = value

    def metadata_excitation_wavelength(self) -> ParameterMetadata:
        return ParameterMetadata(choices=list(EXCITATION_WAVELENGTHS))

    def read_emission_filter(self) -> EmissionFilter:
        return self.sim_emission_filter

    def write_emission_filter(self, value: EmissionFilter) -> None:
        if value not in self._emission_filters():
            raise ValueError(f"filter_set has no emission filter {value}")
        self.sim_emission_filter = value

    def metadata_emission_filter(self) -> ParameterMetadata:
        return ParameterMetadata(choices=self._emission_filters())


class DemoObjective(Objective):
    """The Demo FM objective: the simulated objective's moves, on its own copy.

    A move past ``limit_position`` is clipped to it, and insert and retract take the
    simulated travel time, as the simulated objective's do.
    """

    def __init__(
        self,
        parent: Optional[DemoMicroscope] = None,
        resources: Optional[Resources] = None,
    ):
        super().__init__(name="objective", parent=parent, resources=resources)
        self.sim_position: float = SIM_OBJECTIVE_RETRACT_POSITION
        self.sim_magnification: float = SIM_OBJECTIVE_MAGNIFICATION
        self.sim_numerical_aperture: float = SIM_OBJECTIVE_NA
        self.sim_insert_position: float = SIM_OBJECTIVE_INSERT_POSITION
        self.sim_retract_position: float = SIM_OBJECTIVE_RETRACT_POSITION
        self.sim_limit_position: float = SIM_OBJECTIVE_USER_POSITION_LIMIT
        # The Demo FM starts with a saved focus.
        self._focus_position = SIM_OBJECTIVE_FOCUS_POSITION

    def read_position(self) -> float:
        sim_sleep(0.1)
        return self.sim_position

    def metadata_position(self) -> ParameterMetadata:
        low, high = SIM_OBJECTIVE_POSITION_LIMITS
        return ParameterMetadata(limits=RangeLimit(min=low, max=high))

    def read_state(self) -> InsertableDeviceState:
        return _insertable_state(self.read_position() >= self.sim_insert_position)

    def read_magnification(self) -> float:
        return self.sim_magnification

    def read_numerical_aperture(self) -> float:
        return self.sim_numerical_aperture

    def read_insert_position(self) -> float:
        return self.sim_insert_position

    def read_retract_position(self) -> float:
        return self.sim_retract_position

    def read_limit_position(self) -> float:
        return self.sim_limit_position

    def write_limit_position(self, value: float) -> None:
        self.sim_limit_position = value
        logger.info(
            f"Objective user-defined position limit set to: {value * 1e3:.3f} mm"
        )

    # A move changes position and state; read them back so both are signalled.
    def _moved(self) -> None:
        for name in ("position", "state"):
            self.parameters[name].get_value()

    def _move_relative(self, delta: float) -> None:
        self.sim_position += delta
        logger.info(
            f"Objective moved to new position: {self.sim_position * 1e3:.3f} mm "
            f"(delta: {delta * 1e3:.3f} mm)"
        )
        self._moved()

    def _move_absolute(self, position: float) -> None:
        if not position <= self.sim_limit_position:
            logger.warning(
                f"Clipping position {position} to user-defined limits "
                f"{self.sim_limit_position}"
            )
            position = float(np.clip(position, 0, self.sim_limit_position))
        sim_sleep(0.5)
        self.sim_position = position
        logger.info(
            f"Objective moved to absolute position: {self.sim_position * 1e3:.3f} mm"
        )
        self._moved()

    def _insert(self) -> None:
        sim_sleep(SIM_OBJECTIVE_TRAVEL_SECONDS)
        self._move_absolute(self.sim_insert_position)

    def _retract(self) -> None:
        sim_sleep(SIM_OBJECTIVE_TRAVEL_SECONDS)
        self._move_absolute(self.sim_retract_position)


class DemoFMChannel:
    """The FM's share of the Demo's one imaging channel, which the FM and the beams
    share as on a TFS system: ``AutoscriptFMChannel``, simulated.

    The Demo has one active view and one active device (the simulator's
    ``imaging_system``), and whoever sets them last owns the microscope. This takes
    them the way the Thermo FM's channel takes the AutoScript connection's: the same
    depth count, the same lock (the simulator's, which is the microscope's
    ``_threading_lock``), the same restore and the same fast path, so a test written
    against the Demo says something about the hardware. Without a simulator (an FM
    served on its own, or on a microscope that is not a demo) there is no channel to
    share.
    """

    def __init__(self, simulator: Optional[DemoSimulator] = None):
        self._simulator = simulator
        # The simulator's lock, as the Thermo channel takes the connection's: an FM
        # scope and a beam acquisition then queue against each other rather than
        # interleaving.
        self.lock = simulator.lock if simulator is not None else threading.RLock()
        self._depth = 0
        self._restore_view: Optional[int] = None
        self._restore_device: Optional[int] = None

    def set_active_channel(self) -> None:
        """Point the channel at the FM and leave it there, as
        ``AutoscriptFMChannel.set_active_channel`` does."""
        if self._simulator is None:
            return
        imaging = self._simulator.imaging_system
        imaging.active_view = FM_ACTIVE_VIEW
        imaging.active_device = FM_ACTIVE_DEVICE

    def _is_ours(self) -> bool:
        """Whether the channel is already on the FM: the view alone answers it, as on
        the driver, where the device follows the view. Read outside the lock on
        purpose (``AutoscriptFMChannel._is_ours``)."""
        return self._simulator.imaging_system.active_view == FM_ACTIVE_VIEW

    @contextmanager
    def scope(self) -> Iterator[None]:
        """Hold the channel on the FM for the block, then put it back.

        ``AutoscriptFMChannel.scope`` says why: depth counted, so a tileset holding it
        for a whole run is not undone by each tile; the lock covers the bookkeeping and
        never the body; nothing taken when the channel is already the FM, which is what
        keeps the objective usable while streaming.

        Puts the device back with the view, where the driver puts back the view alone.
        On hardware the device belongs to the view and comes back with it; here they
        are two fields, and restoring only the view would leave ``active_device`` on
        the FM for the rest of the session.
        """
        if self._simulator is None:
            yield
            return

        if self._depth == 0 and self._is_ours():
            yield
            return

        imaging = self._simulator.imaging_system
        with self.lock:
            if self._depth == 0:
                self._restore_view = imaging.active_view
                self._restore_device = imaging.active_device
            self.set_active_channel()
            self._depth += 1
        try:
            yield
        finally:
            with self.lock:
                self._depth -= 1
                if self._depth == 0:
                    imaging.active_view = self._restore_view
                    imaging.active_device = self._restore_device


class DemoFM(FM):
    """The Demo FM group: sets up a channel on its parts, then takes a frame. It holds
    the FM's share of the imaging channel (``channel``), for the FM API to take."""

    def __init__(
        self,
        parent: Optional[DemoMicroscope] = None,
        resources: Optional[Resources] = None,
        simulator: Optional[DemoSimulator] = None,
    ):
        super().__init__(name="fm", parent=parent, resources=resources)
        self.channel = DemoFMChannel(simulator)

    def _acquire_channel(self, channel: Optional[Dict[str, Any]]) -> np.ndarray:
        self._apply_channel(channel)
        return self.camera.acquire()

    def _start_live(self, channel: Optional[Dict[str, Any]]) -> None:
        # The simulated camera renders a frame when asked: nothing runs between.
        self._apply_channel(channel)

    def _apply_channel(self, channel: Optional[Dict[str, Any]]) -> None:
        if channel is not None:
            settings = ChannelSettings.from_dict(channel)
            filters = self.filter_set
            filters.excitation_wavelength.value = settings.excitation_wavelength
            filters.emission_filter.value = matching_emission_filter(
                settings.emission_filter, filters.emission_filter.choices
            )
            self.light_source.power.value = settings.power
            camera = self.camera
            camera.exposure_time.value = settings.exposure_time
            if settings.gain is not None:
                camera.gain.value = settings.gain


def _demo_simulator(microscope: Optional[Any]) -> Optional[DemoSimulator]:
    """The Demo simulator *microscope* runs on, or None when it is not a Demo (an FM
    on its own, or one fitted to another driver's microscope)."""
    from fibsem.drivers.demo.simulator import DemoSimulator

    simulator = getattr(microscope, "_connection", None)
    return simulator if isinstance(simulator, DemoSimulator) else None


def bind_demo_fm(
    microscope: Optional[DemoMicroscope] = None,
    resources: Optional[Resources] = None,
    config: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Device]:
    """Build the Demo FM's parts and group, by device name, for a Demo microscope,
    or on their own without one (an FM served by itself, imaging no scene). *config*
    is the fm entry's own keys (``mount_transform``)."""
    resources = resources if resources is not None else resources_of(microscope)
    parts: Dict[str, Device] = {
        "camera": DemoCamera(microscope, resources),
        "light_source": DemoLightSource(microscope, resources),
        "filter_set": DemoFilterSet(microscope, resources),
        "objective": DemoObjective(microscope, resources),
    }
    parts["camera"].configure(config)
    group = DemoFM(microscope, resources, _demo_simulator(microscope)).fill_roles(
        **parts
    )
    return {device.name: device.connect() for device in [group, *parts.values()]}


def build_demo_fm(
    entry: "DeviceEntry", context: "BuildContext"
) -> "DemoFluorescenceMicroscope":
    """The FM API over the Demo FM devices. Bringing the FM up leaves the shared
    channel on it, as the Thermo FM's does; taking it back is the next beam
    operation's job."""
    from fibsem.drivers.demo.microscope import DemoFluorescenceMicroscope

    microscope = context.microscope
    devices = bind_demo_fm(microscope, config=entry.as_block())
    fm = DemoFluorescenceMicroscope(devices, parent=microscope)
    fm.set_active_channel()
    return fm
