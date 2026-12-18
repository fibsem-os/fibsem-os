from __future__ import annotations

import copy
import glob
import json
import logging
import os
import random
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import cycle
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
from skimage.transform import resize

from fibsem._timing import sim_sleep
from fibsem.devices.fm import mount_transform_from_name
from fibsem.drivers.demo.sim import faults as sim_faults
from fibsem.drivers.demo.sim.optics import Optics
from fibsem.drivers.demo.sim.scene import fm_channel_weights
from fibsem.fm.microscope import (
    FluorescenceMicroscope,
)
from fibsem.fm.structures import REFLECTION
from fibsem.geometry.projection import BeamStageProjection, FMStageProjection
from fibsem.structures.image import FibsemImage
from fibsem.structures.params import RangeLimit
from fibsem.structures.settings import (
    BeamSettings,
    BeamType,
    FibsemDetectorSettings,
    FibsemManipulatorPosition,
    FibsemPatternSettings,
    FibsemRectangle,
    FibsemStagePosition,
    ImageSettings,
    MillingState,
    Point,
)
from fibsem.structures.system import BEAMS_STAGE_DEVICE, SystemSettings
from fibsem.util.draw_numbers import draw_text

if TYPE_CHECKING:
    from fibsem.drivers.demo.microscope import DemoMicroscope
    from fibsem.drivers.demo.sim.scene import SampleScene

logger = logging.getLogger(__name__)

# Where the sample scene's record is written after each milling pass, when
# set (a live eval's run reads it; see `write_scene_record`).
SIM_RECORD_ENV = "FIBSEM_SIM_RECORD"

######################## SIMULATOR ########################


# simulator constants
SIMULATOR_PLASMA_GASES = ["Oxygen", "Argon", "Nitrogen", "Xenon"]
SIMULATOR_SCAN_DIRECTIONS = ["BottomToTop", "LeftToRight", "RightToLeft", "TopToBottom"]
SIMULATOR_APPLICATION_FILES = [
    "Si",
    "Si-multipass",
    "Si-ccs",
    "autolamella",
    "cryo_Pt_dep",
]
SIMULATOR_BEAM_CURRENTS = {
    BeamType.ELECTRON: [
        1.0e-12,
        3.0e-12,
        10e-12,
        30e-12,
        0.1e-9,
        0.3e-9,
        1e-9,
        4e-9,
        15e-9,
        60e-9,
    ],
    BeamType.ION: {
        "Xenon": [
            1.0e-12,
            3.0e-12,
            10e-12,
            30e-12,
            0.1e-9,
            0.3e-9,
            1.00005e-9,
            4e-9,
            15e-9,
            60e-9,
        ],
        "Argon": [
            1.0e-12,
            6.0e-12,
            20e-12,
            60e-12,
            0.2e-9,
            0.74e-9,
            2.0e-9,
            7.4e-9,
            28.0e-9,
            120.0e-9,
        ],
        None: [
            1.0e-12,
            3.0e-12,
            20e-12,
            41e-12,
            90e-12,
            0.2e-9,
            0.4e-9,
            1.000005e-9,
            2.0e-9,
            4.0e-9,
            15e-9,
        ],  # None = Gallium
    },
}

# How long a stage move is pretended to take, in seconds.
#
# The simulator already models how long an *acquisition* takes -- `acquire_image` sleeps
# the dwell time over the frame -- and modelled a stage move as instantaneous, which is
# not a smaller error than it sounds. Anything the UI says while the stage is moving was
# unreachable here: the message went up and came down inside one event loop iteration,
# so click-to-move feedback, the moving/arrived transition and any control disabled for
# the duration could not be seen at all, let alone judged.
#
# One second is at the short end of a real move and deliberately so. It goes through
# `sim_sleep`, so it is a no-op under `FIBSEM_SIM_NO_DELAY=1`, which the test suite sets.
#
# It does lengthen a simulated tileset: every tile is a `safe_absolute_stage_movement`
# (`imaging/tiled.py`), and on a stage that rotates that is up to three calls to the
# primitives below. That is the honest shape -- a real safe move really does tilt flat,
# rotate, then move -- but it is the thing to turn down here if the simulator starts
# feeling slow for grid work.
STAGE_MOVEMENT_SLEEP_TIME = 1.0

# An asynchronous mill (`start_milling`) has no end on the simulator: it runs until
# stopped. Its estimate says so, long enough to watch a run that is timed by the
# estimate -- coincidence milling stops when its estimate runs out.
SIM_ASYNC_MILLING_EXTRA_TIME = 300  # seconds

# z reaches below 0: the Demo stage starts at z = 0, and a floor of 0 refused every
# stage move that dips z. t reaches -60 degrees so the Demo can take the milling pose
# of the shipped configurations it is run with (-20 on Tescan, -23 on tfs-arctis, and
# lower at smaller milling angles).
STAGE_LIMITS_DEFAULT = {
    "x": RangeLimit(min=-100.0e-3, max=100.0e-3),
    "y": RangeLimit(min=-100.0e-3, max=100.0e-3),
    "z": RangeLimit(min=-40.0e-3, max=40.0e-3),
    "r": RangeLimit(min=-360.0, max=360.0),
    "t": RangeLimit(min=-60.0, max=90.0),
}
STAGE_LIMITS_COMPUSTAGE = {
    "x": RangeLimit(min=-999.9e-6, max=999.9e-6),
    "y": RangeLimit(min=-377.8e-6, max=377.8e-6),
    "z": RangeLimit(min=-999.9e-6, max=999.9e-6),
    "t": RangeLimit(min=-195.0, max=15.0),
}
# hack, do this properly @patrick


def sim_is_compustage(system: SystemSettings) -> bool:
    """Whether a simulated configuration describes a compustage.

    ``sim.is_compustage`` stands in for the hardware probe a real backend makes at
    connect (``specimen.compustage.is_installed`` on Thermo), so it is read from the
    configuration, never from a flag set on the microscope afterwards.
    """
    return bool(system.sim.get("is_compustage", False))


@dataclass
class BeamSystem:
    on: bool
    blanked: bool
    beam: BeamSettings
    detector: FibsemDetectorSettings
    scanning_mode: str
    scanning_mode_value: Union[None, Point, FibsemRectangle] = None


@dataclass
class ChamberSystem:
    state: str
    pressure: float


@dataclass
class StageSystem:
    is_homed: bool
    is_linked: bool
    position: FibsemStagePosition


@dataclass
class ManipulatorSystem:
    inserted: bool
    position: FibsemManipulatorPosition


@dataclass
class MillingSystem:
    state: MillingState = MillingState.IDLE
    patterns: List[FibsemPatternSettings] = field(default_factory=list)
    patterning_mode: str = "Serial"
    default_beam_type: BeamType = BeamType.ION
    default_application_file: str = "Si"
    application_files: List[str] = field(
        default_factory=lambda: SIMULATOR_APPLICATION_FILES
    )


@dataclass
class ImagingSystem:
    active_view: int = BeamType.ELECTRON.value
    active_device: int = BeamType.ELECTRON.value
    image_iterators: Dict[BeamType, Iterator[str]] = field(
        default_factory=dict
    )  # Image filename iterators


# The FM's place on the shared imaging channel. The view number is the driver's
# (`FM_ACTIVE_VIEW = 3` in `fibsem.drivers.autoscript.devices`, quadrant 3 on an
# Arctis); all that matters here is that it is neither beam's, so a beam operation can
# tell that the FM took the channel out from under it.
FM_ACTIVE_VIEW = 3
FM_ACTIVE_DEVICE = 3

# The simulated FM: what its parts offer and where they start. The Demo FM devices
# (``fibsem.drivers.demo.devices``) start from the same values.
EXCITATION_WAVELENGTHS = (365, 450, 550, 635)  # in nm, example wavelengths
EMISSION_WAVELENGTHS = (None, "Fluorescence")  # in nm, example wavelengths

SIM_OBJECTIVE_MAGNIFICATION = 100.0  # placeholder for simulation
SIM_OBJECTIVE_NA = 0.8
SIM_OBJECTIVE_INSERT_POSITION = 6.0e-3  # z-axis
SIM_OBJECTIVE_RETRACT_POSITION = -10e-3  # z-axis
SIM_OBJECTIVE_POSITION_LIMITS = (-12e-3, 10e-3)  # z-axis limits for the objective lens
SIM_OBJECTIVE_USER_POSITION_LIMIT = 8.6e-3  # user-defined limits for the objective lens
SIM_OBJECTIVE_FOCUS_POSITION = 8.0e-3
# Insertion and retraction traverse the objective's whole range -- 16 mm here -- where a
# focus nudge moves it by microns, so they are seconds of travel on a real system rather
# than the fraction of one `move_absolute` simulates. Modelled because the difference is
# what makes a second command *during* one reachable by hand; a delegating
# `insert` that returned as fast as a nudge made that window too small to click into.
# `sim_sleep`, so `FIBSEM_SIM_NO_DELAY=1` keeps it out of the test suite.
SIM_OBJECTIVE_TRAVEL_SECONDS = 2.0

SIM_CAMERA_EXPOSURE_TIME = 0.1  # seconds
SIM_CAMERA_EXPOSURE_LIMITS = (1e-6, 60.0)  # seconds
SIM_CAMERA_BINNING = 4
SIM_CAMERA_GAIN = 0.01  # 1%
SIM_CAMERA_OFFSET = 0.0
SIM_CAMERA_PIXEL_SIZE = (
    0.25 * 100e-9,
    0.25 * 100e-9,
)  # in meters (100 nm -> 0.25 um with 4x binning)
SIM_CAMERA_RESOLUTION = (4 * 1024, 4 * 1024)
SIM_LIGHT_SOURCE_POWER = 0.1  # a fraction of full power

UINT16_MIN = np.iinfo(np.uint16).min  # 0 for uint16
UINT16_MAX = np.iinfo(np.uint16).max  # 65535 for uint16
BINNING_VALUES = [1, 2, 4, 8]  # typical binning values

# The chamber camera's place on the same channel, matching the numbers
# Thermo's chamber camera (`AutoscriptChamberCamera`) writes.
CHAMBER_ACTIVE_VIEW = 4
CHAMBER_ACTIVE_DEVICE = 3

# The detector keys, which read and write whichever detector is on the active device.
DETECTOR_KEYS = (
    "detector_type",
    "detector_mode",
    "detector_brightness",
    "detector_contrast",
)


# How the Demo detector's controls act on the scene. Contrast is gain about mid-grey,
# e^3 either side of 0.5; brightness an offset, 1.5 of the range either side. Not the
# guess `fibsem.autofunctions.brightness_contrast` starts from, so it has to learn them.
_DETECTOR_GAIN = 6.0
_DETECTOR_OFFSET = 1.5


def frame_sleep(seconds: float, started: float) -> None:
    """Wait out a beam frame that takes `seconds` and began at `started`
    (`time.perf_counter`): building its image is part of that time, so only
    what is left of it is slept, and nothing once the build took longer."""
    sim_sleep(seconds - (time.perf_counter() - started))


def detector_response(
    data: np.ndarray, brightness: Optional[float], contrast: Optional[float]
) -> np.ndarray:
    """The scene as the Demo detector images it at ``brightness`` and ``contrast``,
    clipped to the image's range as a real detector's signal is. Unchanged at 0.5
    and 0.5, where the Demo's own autocontrast leaves them."""
    if brightness is None or contrast is None or (brightness, contrast) == (0.5, 0.5):
        return data
    top = float(np.iinfo(data.dtype).max)
    signal = data / top - 0.5
    signal = signal * np.exp(_DETECTOR_GAIN * (contrast - 0.5))
    signal += 0.5 + _DETECTOR_OFFSET * (brightness - 0.5)
    return np.clip(np.rint(signal * top), 0, top).astype(data.dtype)


def render_fm_scene(
    fm: FluorescenceMicroscope,
    exposure_time: float,
    pixel_size: float,
    resolution: Tuple[int, int],
) -> Optional[np.ndarray]:
    """A simulated FM camera frame of the sample scene, or None without a scene.

    Renders the same synthetic sample the beams image, through the FM's projection,
    for the channel ``fm`` is set to and with the objective's defocus, at the binned
    ``resolution`` (width, height) and ``pixel_size`` the camera has. Shared by
    the Demo FM camera device.
    """
    microscope = getattr(fm, "parent", None)
    simulator = getattr(microscope, "_connection", None)
    scene = getattr(simulator, "sample_scene", None)
    if scene is None:
        return None
    projection = FMStageProjection.from_microscope(microscope)
    if projection is None:
        return None
    sim_sleep(exposure_time)
    emission = fm.filter_set.emission_filter
    weights = fm_channel_weights(
        None if emission == REFLECTION else (emission.low or emission.name),
        fm.filter_set.excitation_wavelength,
    )
    focus = fm.objective.focus_position
    defocus = 0.0 if focus is None else fm.objective.position - focus
    # the projection carries the unbinned camera shape; render at the
    # binned resolution with the matching pixel size
    projection = FMStageProjection(
        geometry=projection.geometry,
        pixel_size=pixel_size,
        shape=(resolution[1], resolution[0]),
    )
    scene.holder_slots = simulator.scene_holder_slots()
    frame = scene.render_fm(
        simulator.scene_stage_position_at_fm(),
        resolution,
        projection,
        weights=weights,
        defocus=defocus,
    )
    # the projection speaks in displayed-image coordinates, but a camera
    # frame goes through the mount and user transforms before display:
    # pre-apply their inverse (flips are self-inverse; reversed order)
    frame = fm._transform_array(frame, fm._transform)
    mount = fm.mount_transform
    if scene.fm_camera_mount is not None:
        # the camera as it is really mounted, whatever its configuration says
        mount = mount_transform_from_name(scene.fm_camera_mount)
    return fm._transform_array(frame, mount)


def _grid_stage_position(grid_position) -> FibsemStagePosition:
    """Where the simulated autoloader puts a grid, as a stage position at the
    working slot's pose (the SEM orientation, r = t = 0)."""
    x, y, z = (float(v) for v in grid_position)
    return FibsemStagePosition(name="Shuttle", x=x, y=y, z=z, r=0.0, t=0.0)


class DemoSimulator:
    """The Demo's simulated instrument: its "connection", as ``AutoScriptConnection``
    is Thermo's.

    It holds what the simulation keeps between calls: the imaging channel and the last
    images (``imaging_system``), the milling patterns and state (``milling_system``),
    the image sequence and the sample scene. The Demo devices and services are handed
    it at build and call it, never the microscope's private methods.

    It reads and changes the beams and the stage only through the microscope's API
    (``microscope``), so it images and mills through the devices. ``lock`` is the
    microscope's ``_threading_lock``, the one lock over the imaging channel.
    """

    def __init__(self, microscope: DemoMicroscope):
        self.microscope = microscope
        self.lock = microscope._threading_lock
        self.connected = False
        self.milling_system = MillingSystem(patterns=[])
        self.imaging_system = ImagingSystem()
        self.image_cache: dict = {}
        self.sample_scene: Optional[SampleScene] = None
        self._beams_down: set = set()  # beams a sample fault turned off
        self.use_image_sequence = False
        try:
            self._setup_image_iterators()
        except ValueError as e:
            logger.error("Failed to set up sim image iterators: %s", str(e))

    def connect(self, ip_address: str, port: int = 8080) -> None:
        logger.debug(f"Connecting to microscope at {ip_address}:{port}")
        self.connected = True
        logger.debug(f"Connected to microscope at {ip_address}:{port}")

    def disconnect(self) -> None:
        self.connected = False

    def set_channel(self, beam_type: BeamType) -> None:
        self.imaging_system.active_view = beam_type.value
        self.imaging_system.active_device = beam_type.value

    def _warn_if_channel_moved(self, expected: BeamType, operation: str) -> bool:
        """Report a beam operation whose imaging channel was taken out from under it.

        Warns rather than raises. What this models is a *silent* hardware failure -- the
        grab returns whoever owns the view now, and the metadata is built from the
        settings that were asked for rather than from what came back -- so the value
        here is making it visible in a log and catchable in a test, not changing what
        the simulator returns. Raising would also take down the very callers this exists
        to help debug, and it would turn a diagnostic into a new failure mode that
        hardware does not have.

        Returns True when the channel was still the operation's own.
        """
        view = self.imaging_system.active_view
        if view == expected.value:
            return True
        logger.warning(
            "Imaging channel changed during %s: set to %s (view %d), found view %d. "
            "The FM and the beams share one channel on a TFS system, so the grab here "
            "would return the other view's buffer (FIB-517).",
            operation,
            expected.name,
            expected.value,
            view,
        )
        return False

    def acquire(
        self,
        image_settings: Optional[ImageSettings],
        beam_type: Optional[BeamType],
    ) -> FibsemImage:
        """``acquire_image``'s frame, through the beam's acquire command."""
        # Determine which beam type and settings to use (image_settings takes precedence)
        if image_settings is not None:
            effective_beam_type = image_settings.beam_type
            effective_image_settings = image_settings
        elif beam_type is not None:
            effective_beam_type = beam_type
            effective_image_settings = self.microscope.beams[beam_type].image_settings()

        beam = self.microscope.beams[effective_beam_type]
        logger.debug(f"acquiring new {effective_beam_type.name} image.")

        # set the imaging hfw, as the hardware drivers do: an acquisition leaves
        # the beam at the field it imaged, so anything that follows in image
        # coordinates - a spot burn parked at a normalised point - lands where
        # the reference image says
        self.microscope._write_beam(
            "hfw", effective_image_settings.hfw, effective_beam_type
        )

        microscope_state = self.microscope.get_state(beam_type=effective_beam_type)

        started = time.perf_counter()

        # construct image (random noise)
        image = FibsemImage.generate_blank_image(
            resolution=effective_image_settings.resolution,
            hfw=effective_image_settings.hfw,
            random=True,
        )

        # shared-scene projection takes precedence when enabled
        fired = self._beam_faults("image", effective_beam_type)
        if self._beam_down(effective_beam_type) or "blank_image" in fired:
            # no beam, no signal: the detector's dark level
            image.data = (image.data // 32).astype(image.data.dtype)
        elif self.sample_scene is not None:
            projection = BeamStageProjection.from_microscope(
                self.microscope, beam_type=effective_beam_type
            )
            shift = beam.shift.value
            try:
                current = float(beam.current.value)
            except Exception:
                logger.debug(
                    "could not read the beam current for the scene", exc_info=True
                )
                current = None
            self.sample_scene.holder_slots = self.scene_holder_slots()
            stigmation = beam.stigmation.value
            optics = Optics(
                defocus=beam.working_distance.value
                - self.scene_focus(effective_beam_type),
                stigmation=(float(stigmation.x), float(stigmation.y)),
                current=current,
                dwell=effective_image_settings.dwell_time,
            )
            scene, charging = self.sample_scene, self.sample_scene.charging
            if "charging" in fired:
                scene.charging = charging + fired["charging"].amount
            try:
                image.data = scene.render(
                    beam_type=effective_beam_type,
                    stage_position=self.scene_stage_position(),
                    hfw=effective_image_settings.hfw,
                    resolution=effective_image_settings.resolution,
                    projection=projection,
                    beam_shift=(float(shift.x), float(shift.y)),
                    beam_current=current,
                    dwell_time=effective_image_settings.dwell_time,
                    optics=optics,
                )
            finally:
                scene.charging = charging
            # the frame's own dose: it shows from the next image on
            scene.expose(
                effective_beam_type,
                self.scene_stage_position(),
                projection,
                effective_image_settings.hfw,
                effective_image_settings.resolution,
                current,
                effective_image_settings.dwell_time,
                beam_shift=(float(shift.x), float(shift.y)),
            )
            if "noisy_image" in fired:
                sigma = fired["noisy_image"].amount * max(scene.noise_sigma, 4.0)
                noise = np.random.default_rng().normal(0.0, sigma, image.data.shape)
                image.data = np.clip(image.data + noise, 0, 255).astype(
                    image.data.dtype
                )
        # generate the next image from the sequence iterator
        elif self.use_image_sequence:
            image.data = self._generate_next_image(
                beam_type=effective_beam_type,
                output_shape=image.data.shape,
                dtype=image.data.dtype,
            )
        else:
            char = "SEM" if effective_beam_type == BeamType.ELECTRON else "FIB"
            resolution = (
                effective_image_settings.resolution[1],
                effective_image_settings.resolution[0],
            )
            cache_key = (char, resolution)
            if cache_key not in self.image_cache:
                self.image_cache[cache_key] = draw_text(
                    char, size=(256, 256), thickness=48, image_shape=resolution
                )

            num_image = self.image_cache[cache_key]
            # use the image as an inverse mask for the noise
            image.data = np.where(num_image > 0, num_image, image.data)

        image.data = detector_response(
            image.data,
            brightness=beam.detector_brightness.value,
            contrast=beam.detector_contrast.value,
        )

        # One lock over the channel and the frame, as `ThermoMicroscope.acquire_image`
        # holds it over `set_channel` + `grab_frame`: the grab reads the
        # active view's buffer, so a channel that is not still ours when the frame lands
        # returns whoever took it in between. Deliberately just that pair --
        # `_threading_lock` is shared by every caller on this microscope.
        with self.lock:
            self.set_channel(effective_beam_type)
            # The frame. On hardware this is the one `grab_frame` RPC; here the sleep is
            # the only part of it that waits, so it is the window an unguarded FM read
            # would land in. A frame takes its dwell over its pixels, and building the
            # image is part of that time: only what is left of it is slept.
            frame_sleep(
                effective_image_settings.dwell_time
                * effective_image_settings.resolution[0]
                * effective_image_settings.resolution[1],
                started,
            )
            self._warn_if_channel_moved(effective_beam_type, "acquire_image")

        image.metadata.image_settings = copy.deepcopy(effective_image_settings)
        image.metadata.microscope_state = microscope_state

        if effective_image_settings.reduced_area is not None:
            rect = effective_image_settings.reduced_area
            width = int(rect.width * image.data.shape[1])
            height = int(rect.height * image.data.shape[0])

            x0 = int(rect.left * image.data.shape[1])
            y0 = int(rect.top * image.data.shape[0])
            x1, y1 = x0 + width, y0 + height
            image.data = image.data[y0:y1, x0:x1]

        logger.debug({"msg": "acquire_image", "metadata": image.metadata.to_dict()})

        return image

    def _generate_next_image(
        self,
        beam_type: BeamType,
        output_shape: Tuple[int, int],
        dtype: np.dtype = np.uint8,
    ) -> np.ndarray:
        """Generate the next image in the sequence for the specified beam type,
            formatted for the current acquisition settings.
        Args:
            beam_type: The type of beam (electron or ion).
            output_shape: The shape of the output image (height, width).
            dtype: The data type of the output image.
        Returns:
            np.ndarray: The generated image data.
        """
        try:
            image_iterator = self.imaging_system.image_iterators.get(beam_type, None)
            if image_iterator is None:
                raise ValueError(
                    f"No image iterator found for beam type {beam_type.name}"
                )

            filename = next(image_iterator)

            if not os.path.exists(filename):
                logger.warning(
                    f"Image file not found: {filename}, falling back to random noise"
                )
                return np.random.randint(0, 256, output_shape, dtype=dtype)

            logger.debug(
                f"Generating image from {filename} for beam type {beam_type.name}"
            )
            img = FibsemImage.load(filename)

            image_data = resize(
                img.data,
                output_shape=output_shape,
                anti_aliasing=True,
                preserve_range=True,
            )
            return image_data.astype(dtype)
        except StopIteration as e:
            logger.debug(
                f"Image sequence for {beam_type.name} exhausted, falling back to random noise: {e}"
            )
            return np.random.randint(0, 256, output_shape, dtype=dtype)

        except (FileNotFoundError, OSError, ValueError) as e:
            logger.warning(
                f"Failed to load image for {beam_type.name}: {e}, falling back to random noise"
            )
            return np.random.randint(0, 256, output_shape, dtype=dtype)
        except Exception as e:
            logger.error(
                f"Unexpected error loading image for {beam_type.name}: {e}, falling back to random noise"
            )
            return np.random.randint(0, 256, output_shape, dtype=dtype)

    def _setup_image_iterators(self) -> None:
        """Setup image iterators for simulator image sequences.

        Initializes image sequence iterators from configured SEM and FIB data paths.
        Falls back to random noise generation if no simulator configuration is provided.
        """
        self.use_image_sequence = False

        if self.microscope.system.sim is None:
            logger.debug(
                "No simulator configuration found, using random noise generation"
            )
            return

        sem_data_path = self.microscope.system.sim.get("sem", None)
        fib_data_path = self.microscope.system.sim.get("fib", None)

        if sem_data_path is None or fib_data_path is None:
            logger.info(
                "SEM or FIB data path not configured in simulator settings, using random noise generation"
            )
            return

        if not os.path.exists(sem_data_path) or not os.path.exists(fib_data_path):
            raise ValueError(
                f"SEM data path {sem_data_path} or FIB data path {fib_data_path} does not exist."
            )

        self._sem_filenames = sorted(glob.glob(os.path.join(sem_data_path, "*.tif*")))
        self._fib_filenames = sorted(glob.glob(os.path.join(fib_data_path, "*.tif*")))

        if len(self._sem_filenames) == 0:
            raise ValueError(f"No .tif files found in SEM data path: {sem_data_path}")
        if len(self._fib_filenames) == 0:
            raise ValueError(f"No .tif files found in FIB data path: {fib_data_path}")

        # create cycling iterators for continuous image sequences
        use_cycle = self.microscope.system.sim.get("use_cycle", False)
        if use_cycle:
            self.imaging_system.image_iterators[BeamType.ELECTRON] = cycle(
                self._sem_filenames
            )
            self.imaging_system.image_iterators[BeamType.ION] = cycle(
                self._fib_filenames
            )
        else:
            self.imaging_system.image_iterators[BeamType.ELECTRON] = iter(
                self._sem_filenames
            )
            self.imaging_system.image_iterators[BeamType.ION] = iter(
                self._fib_filenames
            )

        self.use_image_sequence = True
        logger.info(
            f"Image iterators initialized: {len(self._sem_filenames)} SEM images, {len(self._fib_filenames)} FIB images"
        )

    def chamber_frame(self) -> np.ndarray:
        """A frame of the chamber, for the ``chamber_camera`` device."""
        # The chamber camera is a third device on the shared channel, so looking at it
        # takes the microscope away from whichever beam had it. Captured and put back in
        # a `finally`, so a glance at the chamber never strands a running beam
        # operation.
        with self.lock:
            restore_view = self.imaging_system.active_view
            restore_device = self.imaging_system.active_device
            self.imaging_system.active_view = CHAMBER_ACTIVE_VIEW
            self.imaging_system.active_device = CHAMBER_ACTIVE_DEVICE
            try:
                frame = np.random.randint(
                    low=0, high=256, size=(1024, 1536), dtype=np.uint8
                )
            finally:
                self.imaging_system.active_view = restore_view
                self.imaging_system.active_device = restore_device
        logger.debug({"msg": "acquire_chamber_image"})
        return frame

    def live(
        self,
        beam_type: BeamType,
        stop: threading.Event,
        emit: Callable[[FibsemImage], None],
    ) -> None:
        """Live view: acquire with the current settings and emit each image until
        *stop* is set. The Demo beam's live view."""

        self.set_channel(beam_type)

        try:
            while True:
                if stop.is_set():
                    break

                # "acquire" image
                image = self.microscope.imaging.acquire(beam_type)

                # simulate acquisition time
                dwell_time = image.metadata.image_settings.dwell_time
                resolution = image.metadata.image_settings.resolution
                estimated_time = dwell_time * resolution[0] * resolution[1]
                sim_sleep(estimated_time)

                emit(image)

        except Exception as e:
            logger.error(f"Error in acquisition worker: {e}")

    def autocontrast(
        self, beam_type: BeamType, reduced_area: Optional[FibsemRectangle]
    ) -> None:
        # Claims the channel and holds it for the routine, as `ThermoMicroscope`'s does:
        # `run_auto_cb` optimises "the active detector in the active view", so a channel
        # that is not still ours when it runs tunes the other column -- and unlike a
        # stolen grab, that damage persists.
        with self.lock:
            self.set_channel(beam_type)
            if reduced_area is not None:
                self.microscope.beams[beam_type].reduced_area(reduced_area)
            logger.debug(f"Autocontrasting {beam_type.name} beam.")
            sim_sleep(
                random.uniform(0.5, 1.0)
            )  # simulate time taken to calculate auto-contrast
            self._warn_if_channel_moved(beam_type, "autocontrast")
            # Where the Demo detector leaves the scene as rendered.
            self.microscope.beams[beam_type].detector_brightness.value = 0.5
            self.microscope.beams[beam_type].detector_contrast.value = 0.5

        if reduced_area:
            self.microscope.beams[beam_type].full_frame()
        logger.debug({"msg": "autocontrast", "beam_type": beam_type.name})

    def auto_focus(
        self, beam_type: BeamType, reduced_area: Optional[FibsemRectangle]
    ) -> None:
        # Same claim as `autocontrast`, for the same reason: `run_auto_focus` runs "in
        # the active view", so losing the channel focuses the other column and leaves it
        # that way. `imaging/tiled.py` calls this once per tile of an unattended run.
        with self.lock:
            self.set_channel(beam_type)
            if reduced_area is not None:
                self.microscope.beams[beam_type].reduced_area(reduced_area)
            logger.debug(f"Auto-focusing {beam_type.name} beam.")
            wd: float = self.microscope._beam_config(
                "eucentric_height", beam_type
            ).eucentric_height
            sim_sleep(
                random.uniform(0.5, 1.0)
            )  # simulate time taken to calculate auto-focus
            self._warn_if_channel_moved(beam_type, "auto_focus")
            if self.sample_scene is not None and self.sample_scene.beam_optics:
                # the sample has a true focus, and the routine finds it
                new_wd = self.scene_focus(beam_type, here=True)
                new_wd += random.uniform(-2e-6, 2e-6)
            else:
                new_wd = wd + random.uniform(-100e-6, 100e-6)
            self.microscope.beams[beam_type].working_distance.value = new_wd

        if reduced_area:
            self.microscope.beams[beam_type].full_frame()
        logger.debug({"msg": "auto_focus", "beam_type": beam_type.name})

    def scene_focus(self, beam_type: BeamType, here: bool = False) -> float:
        """The working distance at which the sample scene is in focus (m):
        the beam's eucentric height, off by the scene's own small error.
        `here` is for the sample where the stage has it now, at the view's
        centre, not at the eucentric point."""
        height = self.microscope._beam_config(
            "eucentric_height", beam_type
        ).eucentric_height
        focus = float(height) + self.sample_scene.focus_offset(beam_type)
        if here:
            focus += self.sample_scene.focus_depth(
                self.scene_stage_position(),
                BeamStageProjection.from_microscope(
                    self.microscope, beam_type=beam_type
                ),
            )
        return focus

    def setup_sample_scene(self) -> None:
        """Opt-in synthetic-sample imaging, default off.

        `sim: sample: {enabled: true, ...}` makes both beams (and the FM,
        where present) image one synthetic cryo-grid through their
        projections, so geometry between the views - coincidence above all -
        is measurable and correctable on the simulator. The block's other
        keys are the scene's options (see SampleScene.CONFIG_KEYS). The
        older flat keys `coincidence_projection`, `coincidence_offset` and
        `tilt_axis_offset` are still honoured when there is no `sample` block.
        """
        from fibsem.drivers.demo.sim import state as sim_state
        from fibsem.drivers.demo.sim.scene import SampleScene

        self.sample_scene = None
        sim = self.microscope.system.sim
        config = sim.get("sample")
        if config is None:
            if not sim.get("coincidence_projection", False):
                return
            config = {
                "coincidence_offset": sim.get("coincidence_offset", 10e-6),
                "tilt_axis_offset": sim.get("tilt_axis_offset", 0.0),
            }
        elif not config.get("enabled", False):
            return
        self.sample_scene = SampleScene.from_config(
            {k: v for k, v in config.items() if k != "enabled"}
        )
        # A beam served from elsewhere (a remote entry) has no simulated column here.
        sim_beams = {
            beam_type: beam.sim_beam
            for beam_type, beam in self.microscope.beams.items()
            if hasattr(beam, "sim_beam")
        }
        for name, degrees in self.sample_scene.scan_rotation_at_start.items():
            sim_beam = sim_beams.get(BeamType[name.upper()])
            if sim_beam is not None:
                sim_beam.scan_rotation = float(np.radians(degrees))
        if self.sample_scene.beam_optics:
            # a session starts in focus on a sample at the eucentric height,
            # near enough: the scene's own focus error is left for an autofocus
            for beam_type, sim_beam in sim_beams.items():
                sim_beam.working_distance = float(
                    self.microscope._beam_config(
                        "eucentric_height", beam_type
                    ).eucentric_height
                )
        try:
            # anchor the world NOW, at the connect pose - so moving straight
            # to a saved position and acquiring shows that position's
            # surroundings rather than anchoring the world there
            self.sample_scene.anchor(self.scene_stage_position())
        except Exception as e:
            logger.warning(
                "Could not anchor the sample scene at connect (%s); "
                "it will anchor at the first acquisition instead.",
                e,
            )
        # a sample kept in a file carries on from where the last session left it
        sim_state.attach(self.sample_scene)
        logger.info(
            "Simulator sample scene enabled (coincidence offset %.2f um, "
            "tilt axis offset %.1f um)",
            self.sample_scene.coincidence_offset * 1e6,
            self.sample_scene.tilt_axis_offset * 1e6,
        )

    def scene_stage_position(self) -> FibsemStagePosition:
        """Where the stage really is, for the sample scene: what it reads back,
        unless `sim.stage_error` is on (``fibsem.drivers.demo.stage_error``)."""
        position = self.microscope.stage.position.get_value()
        stage = self.microscope.stage
        if stage is None or not hasattr(stage, "sim_actual"):
            return position
        return stage.sim_actual(position)

    def scene_stage_position_at_fm(self) -> FibsemStagePosition:
        """Where the stage really is, as the FM's objective sees the sample.

        On an offset mount the objective is the FM entry's nominal origin from the
        beams, plus `sim.fm_origin_error` ({x, y}, metres) for a calibration to
        find; the scene is drawn at the beams, so the stage is taken back by that
        much. A compustage's objective is under the grid: nothing to take back."""
        position = self.scene_stage_position()
        movement = getattr(self.microscope, "stage_movement", None)
        devices = self.microscope.system.stage.devices
        if movement is None or movement.fm_is_a_pose() or "FM" not in devices:
            return position
        error = (self.microscope.system.sim or {}).get("fm_origin_error") or {}
        beams = devices[BEAMS_STAGE_DEVICE].offset
        fm = devices["FM"].offset
        position = copy.deepcopy(position)
        for axis in ("x", "y"):
            start = getattr(beams, axis) or 0.0
            end = getattr(fm, axis)
            offset = (start if end is None else end) - start
            offset += float(error.get(axis, 0.0))
            setattr(position, axis, getattr(position, axis) - offset)
        return position

    def scene_holder_slots(self) -> list:
        """The holder's occupied slots with a position, for the scene to put
        a grid at each: (grid name, grid radius, stage position)."""
        scene = self.sample_scene
        if scene is None or not scene.grids_from_holder:
            return []
        handling = getattr(self.microscope, "sample_handling", None)
        holder = getattr(handling, "holder", None)
        if holder is None:
            return []
        # Where the simulated autoloader really puts a grid, if it is told: the
        # scene draws the grid there whatever the working slot is calibrated to,
        # as on a real Arctis, where a loaded grid sits off the origin.
        device = self.microscope.devices.get("sample_loader")
        grid_position = getattr(device, "sim_grid_position", None)
        # A slot's position was saved on this stage, so with a stage error on the
        # grid is where a move there really lands.
        calibrated = getattr(self.microscope.stage, "sim_calibrated", lambda p: p)
        try:
            return [
                (
                    slot.loaded_grid.name,
                    slot.loaded_grid.radius,
                    calibrated(
                        _grid_stage_position(grid_position)
                        if grid_position
                        else slot.position
                    ),
                )
                for slot in holder.occupied_slots
                if slot.position is not None
            ]
        except Exception:
            logger.debug(
                "could not read the holder's slots for the scene", exc_info=True
            )
            return []

    def _beam_faults(self, event: str, beam_type: BeamType) -> dict:
        """The sample's faults that fire on this image or milling pass, by
        kind (see sim_faults), with what they do to the beam done."""
        fired = self.faults_due(event, beam_type)
        if "beam_off" in fired:
            self.microscope._write_beam("on", False, beam_type)
            self._beams_down.add(beam_type)
        if "current_drop" in fired:
            current = float(self.microscope.beams[beam_type].current.value)
            self.microscope._write_beam(
                "current", current * fired["current_drop"].amount, beam_type
            )
        sim_faults.raise_fired(
            fired,
            self.microscope.resources.safety_halt,
            f"{beam_type.name.lower()}.{event}",
        )
        return fired

    def faults_due(self, event: str, beam_type: Optional[BeamType] = None) -> dict:
        """The sample's faults that fire on this event, by kind (see
        sim_faults); the scene's record written when one fires, so a run
        learns of it at once."""
        scene = self.sample_scene
        if scene is None:
            return {}
        before = len(scene.faults_fired())
        fired = scene.due(event, beam_type)
        if len(scene.faults_fired()) != before:
            self.write_scene_record()
        return fired

    def _beam_down(self, beam_type: BeamType) -> bool:
        """Whether a fault turned this beam off and nothing has turned it on
        since."""
        if beam_type not in self._beams_down:
            return False
        if self.microscope._read_beam("on", beam_type):
            self._beams_down.discard(beam_type)
            return False
        return True

    def mill_into_sample_scene(self, milling_current: float) -> None:
        """Commit the drawn patterns to the sample scene, when there is one:
        from now on every view shows them as trenches. Done when
        milling starts, so an asynchronous run stamps too."""
        scene = self.sample_scene
        if scene is None or not self.milling_system.patterns:
            return
        beam = self.microscope.milling_channel
        fired = self._beam_faults("mill", beam)
        if self._beam_down(beam):
            return  # no beam: the pass mills nothing
        if "current_drop" in fired:
            milling_current = self.microscope.beams[beam].current.value
        projection = BeamStageProjection.from_microscope(
            self.microscope, beam_type=beam
        )
        if projection is None:
            return
        shift = self.microscope.beams[beam].shift.value
        scene.mill(
            list(self.milling_system.patterns),
            beam,
            self.scene_stage_position(),
            projection,
            beam_shift=(float(shift.x), float(shift.y)),
            beam_current=float(milling_current) if milling_current else None,
            extra_drift=(
                0.0,
                fired["mill_drift"].amount if "mill_drift" in fired else 0.0,
            ),
        )
        self.write_scene_record()

    def write_scene_record(self) -> None:
        """Write what was done to the sample scene (its record: each pass's
        true gap, the damage) to the file ``FIBSEM_SIM_RECORD`` names, when
        it is set: how a live eval learns the truth of a run it can't see
        into. Rewritten whole after every pass."""
        path = os.environ.get(SIM_RECORD_ENV)
        scene = self.sample_scene
        if not path or scene is None:
            return
        part = f"{path}.part"
        with open(part, "w") as handle:
            json.dump(scene.record(), handle)
        os.replace(part, path)

    def burn_into_sample_scene(self, beam_type: BeamType) -> None:
        """Commit the parked beam's spot to the sample scene, when there is
        one: from now on every view shows a small mark there. The
        spot is the 0-1 image coordinate run_spot_burn parked the beam on;
        it becomes metres from the view centre (y up) at the beam's current
        field of view, the same convention the milling patterns use."""
        scene = self.sample_scene
        if scene is None:
            return
        point, beam = self.microscope._spot_and_beam(beam_type)
        if point is None:
            return
        from fibsem.geometry.projection import BeamStageProjection

        projection = BeamStageProjection.from_microscope(
            self.microscope, beam_type=beam_type
        )
        if projection is None:
            return
        width, height = beam.resolution
        hfw = float(beam.hfw)
        dx = (float(point.x) - 0.5) * hfw
        dy = (0.5 - float(point.y)) * hfw * (height / width)
        shift = self.microscope.beams[beam_type].shift.value
        logger.debug(
            {
                "msg": "sim_spot_burn",
                "point": (float(point.x), float(point.y)),
                "hfw": hfw,
                "resolution": (width, height),
                "view_offset_m": (dx, dy),
                "beam_shift": (float(shift.x), float(shift.y)),
            }
        )
        scene.burn(
            [(dx, dy)],
            beam_type,
            self.scene_stage_position(),
            projection,
            beam_shift=(float(shift.x), float(shift.y)),
            beam_current=float(beam.beam_current) if beam.beam_current else None,
        )


@dataclass
class DemoParts:
    """The simulated parts a demo starts with, before anything has moved them."""

    chamber: ChamberSystem
    stage_system: StageSystem
    manipulator_system: ManipulatorSystem
    electron_system: BeamSystem
    ion_system: BeamSystem


def initial_demo_parts(system: SystemSettings) -> DemoParts:
    """A demo's parts at construction, for its configuration."""
    chamber = ChamberSystem(state="Pumped", pressure=1e-6)
    stage_system = StageSystem(
        is_homed=True,
        is_linked=True,
        position=FibsemStagePosition(x=0, y=0, z=0, r=0, t=0, coordinate_system="RAW"),
    )

    manipulator_system = ManipulatorSystem(
        inserted=False,
        position=FibsemManipulatorPosition(
            x=0, y=0, z=0, r=0, t=0, coordinate_system="RAW"
        ),
    )

    electron_system = BeamSystem(
        on=True,
        blanked=False,
        beam=BeamSettings(
            beam_type=BeamType.ELECTRON,
            # each column boots focused at its configured eucentric height
            working_distance=system.electron.eucentric_height,
            beam_current=100e-12,
            voltage=2000,
            hfw=150e-6,
            resolution=(1536, 1024),
            dwell_time=1e-6,
            stigmation=Point(0, 0),
            shift=Point(0, 0),
            scan_rotation=0,
        ),
        detector=FibsemDetectorSettings(
            type="ETD",
            mode="SecondaryElectrons",
            brightness=0.5,
            contrast=0.5,
        ),
        scanning_mode="full_frame",
    )

    ion_system = BeamSystem(
        on=True,
        blanked=False,
        beam=BeamSettings(
            beam_type=BeamType.ION,
            working_distance=system.ion.eucentric_height,
            beam_current=20e-12,
            voltage=30000,
            hfw=150e-6,
            resolution=(1536, 1024),
            dwell_time=1e-6,
            stigmation=Point(0, 0),
            shift=Point(0, 0),
            scan_rotation=0,
        ),
        detector=FibsemDetectorSettings(
            type="ETD",
            mode="SecondaryElectrons",
            brightness=0.5,
            contrast=0.5,
        ),
        scanning_mode="full_frame",
        scanning_mode_value=None,
    )
    compustage = sim_is_compustage(system)
    # A compustage can't link (`set("stage_link")` refuses), so it is never linked.
    stage_system.is_linked = not compustage
    if not compustage:
        # boot at the SEM orientation, as a loaded shuttle sits: at t=0 a
        # pre-tilted shuttle presents the FIB a grazing 3 deg view, a pose
        # no real session starts in. A compustage is flat at t=0 already
        stage_system.position.r = np.radians(system.stage.rotation_reference)
        stage_system.position.t = np.radians(system.stage.shuttle_pre_tilt)
    return DemoParts(
        chamber=chamber,
        stage_system=stage_system,
        manipulator_system=manipulator_system,
        electron_system=electron_system,
        ion_system=ion_system,
    )


def __getattr__(name: str):
    # `DemoMicroscope` is the device-built Demo, which imports this module, so it is
    # looked up when asked for rather than imported at the top.
    if name == "DemoMicroscope":
        from fibsem.drivers.demo.microscope import DemoMicroscope

        return DemoMicroscope
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
