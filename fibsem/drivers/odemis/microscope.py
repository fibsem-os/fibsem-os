from __future__ import annotations

import logging
import math
import os
from copy import deepcopy
from typing import TYPE_CHECKING, Optional, Tuple

from fibsem.drivers.odemis import add_odemis_path
from fibsem.drivers.odemis.connection import OdemisConnection
from fibsem.drivers.tescan.microscope import TescanMicroscope
from fibsem.microscope import (
    FibsemMicroscope,
)
from fibsem.structures.image import FibsemImage, FibsemImageMetadata
from fibsem.structures.settings import (
    BeamSettings,
    BeamType,
    FibsemDetectorSettings,
    FibsemStagePosition,
    ImageSettings,
    MicroscopeState,
    Point,
)
from fibsem.structures.system import (
    DeviceEntry,
    FibsemExperimentRef,
    FibsemUser,
    SystemSettings,
)

logger = logging.getLogger(__name__)

add_odemis_path()

# Guarded like the other drivers' SDKs, so the registry can read DRIVER below on a
# computer without odemis.
try:
    from odemis import model
    from odemis.util.dataio import open_acquisition

    ODEMIS_API_AVAILABLE = True
except ImportError as e:
    ODEMIS_API_AVAILABLE = False
    logger.debug(f"Odemis not installed. {e}")

if TYPE_CHECKING:
    from odemis.driver.autoscript_client import SEM as OdemisAutoscriptClient


def stage_position_to_odemis_dict(position: FibsemStagePosition) -> dict:
    """Convert a FibsemStagePosition to a dict with the odemis keys"""
    pdict = position.to_dict()
    pdict.pop("name")
    pdict.pop("coordinate_system")  # odemis does not take it
    pdict["rz"] = pdict.pop("r")
    pdict["rx"] = pdict.pop("t")

    # if any values are None, remove them
    pdict = {k: v for k, v in pdict.items() if v is not None}

    return pdict


def odemis_dict_to_stage_position(pdict: dict) -> FibsemStagePosition:
    """Convert a dict with the odemis keys to a FibsemStagePosition"""

    pdict = deepcopy(pdict)

    pdict["r"] = pdict.pop("rz")
    pdict["t"] = pdict.pop("rx")
    pdict["coordinate_system"] = pdict.get("coordinate_system", "RAW")
    return FibsemStagePosition.from_dict(pdict)


def beam_settings_from_odemis_dict(channel: str, md: dict, wd: float) -> BeamSettings:
    c2b = {"electron": BeamType.ELECTRON, "ion": BeamType.ION}

    shift = md["shift"][0]
    stigmator = md["stigmator"][0]

    return BeamSettings(
        beam_type=c2b[channel],
        working_distance=wd,
        beam_current=md["beamCurrent"][0],
        dwell_time=md["dwellTime"][0],
        voltage=md["accelVoltage"][0],
        hfw=md["horizontalFoV"][0],
        resolution=md["resolution"][0],
        scan_rotation=md["rotation"][0],
        shift=Point(shift[0], shift[1]),
        stigmation=Point(stigmator[0], stigmator[1]),
    )


def detector_settings_from_odemis_dict(md: dict) -> FibsemDetectorSettings:
    return FibsemDetectorSettings(
        type=md["type"][0],
        mode=md["mode"][0],
        brightness=md["brightness"][0],
        contrast=md["contrast"][0],
    )


def odemis_md_to_microscope_state(md) -> MicroscopeState:
    # stage position
    stage_md = md["Stage"]["position"][0]
    stage_position = FibsemStagePosition.from_odemis_dict(stage_md)

    # electron beam
    ebs = BeamSettings.from_odemis_dict(
        channel="electron",
        md=md["Electron-Beam"],
        wd=md["Electron-Focus"]["position"][0]["z"],
    )

    # ion beam
    ibs = BeamSettings.from_odemis_dict(
        channel="ion", md=md["Ion-Beam"], wd=md["Ion-Focus"]["position"][0]["z"]
    )

    # electron detector
    eds = FibsemDetectorSettings.from_odemis_dict(md["Electron-Detector"])

    # ion detector
    ids = FibsemDetectorSettings.from_odemis_dict(md["Ion-Detector"])

    ms = MicroscopeState(
        stage_position=stage_position,
        electron_beam=ebs,
        electron_detector=eds,
        ion_beam=ibs,
        ion_detector=ids,
    )

    return ms


def from_odemis_image(image: model.DataArray, path: str = None) -> FibsemImage:
    md = image.metadata
    ms = MicroscopeState.from_odemis_dict(md[model.MD_EXTRA_SETTINGS])

    # image settings
    pixel_size = Point.from_list(md[model.MD_PIXEL_SIZE])

    d2b = {"SEM": BeamType.ELECTRON, "FIB": BeamType.ION}

    if d2b[md[model.MD_DESCRIPTION]] is BeamType.ELECTRON:
        sys_state = ms.electron_beam
    if d2b[md[model.MD_DESCRIPTION]] is BeamType.ION:
        sys_state = ms.ion_beam

    filename = None
    if path is not None:
        path = os.path.dirname(path)
        filename = os.path.basename(path)

    image_settings = ImageSettings(
        resolution=[image.shape[1], image.shape[0]],
        dwell_time=sys_state.dwell_time,
        hfw=sys_state.hfw,
        beam_type=sys_state.beam_type,
        path=path,
        filename=filename,
        save=True,
        autocontrast=False,
    )

    image_md = FibsemImageMetadata(
        image_settings=image_settings,
        pixel_size=pixel_size,
        microscope_state=ms,
    )

    # get the data
    da = image.getData() if isinstance(image, model.DataArrayShadow) else image

    return FibsemImage(data=da, metadata=image_md)


def load_odemis_image(path: str) -> FibsemImage:
    """Load an odemis image from a file and convert it to a FibsemImage"""
    acq = open_acquisition(path)
    image: FibsemImage = FibsemImage.from_odemis(acq[0], path=path)
    return image


# add as class methods
FibsemStagePosition.to_odemis_dict = stage_position_to_odemis_dict
FibsemStagePosition.from_odemis_dict = odemis_dict_to_stage_position
BeamSettings.from_odemis_dict = beam_settings_from_odemis_dict
FibsemDetectorSettings.from_odemis_dict = detector_settings_from_odemis_dict
MicroscopeState.from_odemis_dict = odemis_md_to_microscope_state
FibsemImage.from_odemis = from_odemis_image
FibsemImage.load_odemis_image = load_odemis_image

beam_type_to_odemis = {
    BeamType.ELECTRON: "electron",
    BeamType.ION: "ion",
}

# Pattern settings the Delmic AutoScript adapter (xtadapter 1.16.0) does not pass on.
ODEMIS_DROPPED_PATTERN_SETTINGS = ("is_exclusion", "passes", "time")
# The scan directions a pattern can take through the adapter.
ODEMIS_SCAN_DIRECTIONS = ("TopToBottom", "BottomToTop", "LeftToRight", "RightToLeft")

# xT's vacuum states, as the odemis client documents them, by the names
# ThermoMicroscope reports. A state not listed here is passed through.
ODEMIS_CHAMBER_STATES = {
    "vacuum": "Pumped",
    "pumped": "Pumped",
    "vented": "Vented",
    "pumping": "Pumping",
    "venting": "Venting",
    "vacuum_error": "Error",
}


# The devices Odemis builds by itself. There is no other code for what they do, so
# each is required: one that cannot be built fails the connection. One the
# configuration switches off (`enabled: false`) is not built.
ODEMIS_DEVICES = (
    DeviceEntry(name="electron", type="beam", required=True),
    DeviceEntry(name="ion", type="beam", required=True),
    DeviceEntry(name="stage", type="stage", required=True),
    DeviceEntry(name="chamber", type="chamber", required=True),
)
# The FM is built on its own path; any other type a configuration adds is built
# after these.
_FM_TYPES = ("fm",)


def fm_placement_from_metadata(
    metadata: dict,
) -> Tuple[Optional[Tuple[float, float]], Optional[Tuple[float, float]]]:
    """The FM's origin (CALIB dx, dy, metres) and imaging pose (FM posture rz, rx, as
    r, t in degrees) from stage-bare's metadata, each None where it is not stated."""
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


class OdemisThermoMicroscope(FibsemMicroscope):
    """TFS integration through Odemis.
    Requires Odemis installation, unlike ThermoMicroscope which provides direct TFS integration."""

    driver_name = "Odemis"

    #: An Odemis system has no manipulator: the base class's manipulator methods
    #: raise. Nothing here can ask the instrument, so this is the backend's own answer.
    DEFAULT_FITTED = {
        "manipulator": False,
    }

    _connection: Optional[OdemisConnection] = None
    vertical_move_views = (BeamType.ION, BeamType.ELECTRON)
    fm_placement_source = "odemis"

    def vendor_fm_placement(
        self,
    ) -> Tuple[Optional[Tuple[float, float]], Optional[Tuple[float, float]]]:
        """stage-bare's CALIB dx, dy and its FM posture (rz, rx). CALIB is the
        nominal FIB to FM translation, the same as the FM entry's origin; the Fluorescence Microscope Travel
        calibration measures the travel that replaces it."""
        return fm_placement_from_metadata(self._connection.vendor_stage.getMetadata())

    @property
    def rotation_centre(self) -> Tuple[float, float]:
        """Where a half turn is centred, in stage-bare's (x, y), metres.

        stage-bare is AutoScript RAW plus the specimen offset odemis measures at
        startup, so the specimen origin, which xT turns about, is its (0, 0); odemis's
        posture manager mirrors about the same point. Plus the instrument's calibrated
        `rotation_centre_correction`, as ThermoFisher adds it. Delmic's adapter turns
        compucentric rotation off, so without this a move to an orientation by name
        turned the stage and left x and y where they were.
        """
        return tuple(self.system.stage.rotation_centre_correction)

    def __init__(self, system_settings: SystemSettings):
        if not ODEMIS_API_AVAILABLE:
            raise ImportError("Odemis is not installed, so its driver cannot connect.")
        self.system: SystemSettings = system_settings

        # the fibsem client and the stage-bare stage, which every device is handed
        client: OdemisAutoscriptClient = model.getComponent(role="fibsem")
        vendor_stage: model.Actuator = model.getComponent(role="stage-bare")
        self._connection = OdemisConnection(client, vendor_stage, self._threading_lock)

        logger.info("OdemisThermoMicroscope initialized")

        software_version = client.get_software_version()
        hardware_version = client.get_hardware_version()
        self.system.info.model = hardware_version
        self.system.info.serial_number = hardware_version
        self.system.info.hardware_version = software_version
        self.system.info.software_version = software_version
        info = self.system.info
        logger.info(
            f"Microscope client connected to model {info.model} with serial number {info.serial_number} and software version {info.software_version}."
        )

        # internal parameters
        self.milling_channel: BeamType = BeamType.ION

        self.user = FibsemUser.from_environment()
        self.experiment = FibsemExperimentRef()

        self._build_odemis_devices()
        self._build_milling()
        self._build_stage_movement()
        self._build_spot_burn()
        self._build_imaging()

        self.fm = self._build_fluorescence(self.driver_name)
        self._apply_fluorescence_calibration()

        try:
            self._build_sample_handling()
        except Exception as e:
            logger.warning(f"Could not build the sample handling: {e}")

    def _build_odemis_devices(self) -> None:
        """Build the beam, stage and chamber devices from the configuration's
        ``hardware.devices`` entries over ``ODEMIS_DEVICES``, then any other device it
        adds.

        The moves, ``home``, ``link``, ``pump`` and ``vent`` then go through the
        devices. There is no other code for them, so a device that cannot be built
        fails the connection, and one switched off is unsupported.
        """
        self._build_devices(ODEMIS_DEVICES, exclude_types=_FM_TYPES)
        self._bind_device_roles()

    def _build_milling(self) -> None:
        """Build the milling service over the beams; the milling methods then go to it
        (`FibsemMicroscope`). Without an ion beam there is none, and they raise."""
        from fibsem.drivers.odemis.services import bind_odemis_milling

        self.milling = bind_odemis_milling(self)

    def _build_spot_burn(self) -> None:
        """Build the spot burn service over the beams; `run_spot_burn` then goes to
        it: the point-by-point burn, with the beams' spot and blank commands."""
        from fibsem.services.spot_burn import SpotBurn, bind_spot_burn

        self.spot_burn = bind_spot_burn(SpotBurn, self)

    def connect_to_microscope(
        self, ip_address: str, port: int, reset_beam_shift: bool = True
    ) -> None:
        pass

    def _disconnect(self) -> None:
        pass

    def _fluorescence_default(self) -> bool:
        """The Odemis stack drives its own FM, and has always built one unasked."""
        return True


class OdemisTescanMicroscope(TescanMicroscope):
    """Tescan integration through Odemis.

    Currently wraps TescanMicroscope; will be extended to support Odemis-specific
    features (e.g., MicroscopePostureManager).

    Kept for an external consumer that imports it by this name, although nothing in
    fibsem uses it and the driver registry does not list it. It is the one place the
    Odemis driver imports another driver (Tescan), so keep it when moving or removing
    code here.
    """

    def __init__(self, system_settings: SystemSettings):
        super().__init__(system_settings=system_settings)
        logger.info("OdemisTescanMicroscope initialized")
