"""What an iFLM is: the facts every unit shares, and the keys its ``fm`` entry states.

The constants are the product's. ``IflmSettings`` is one site's: where its controllers
answer and what was calibrated when the unit was fitted. A calibrated value has no
default, so an entry that leaves one out is refused instead of moving to a guess.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

from fibsem.codec import decode

EXCITATION_WAVELENGTHS: Tuple[int, ...] = (385, 470, 565, 625)
"""The light source's bands, by centre, in nm."""

ULTRAVIOLET_WAVELENGTH = 385
"""The band whose output a site may cap (``led_385_limit``)."""

SENSOR_PIXEL_SIZE = 2.74e-6
"""The camera's pixel pitch on the sensor, in metres."""

SENSOR_ROI: Dict[int, Tuple[int, int, int, int]] = {
    1: (256, 256, 4000, 4000),
    2: (128, 128, 2000, 2000),
    4: (64, 64, 1000, 1000),
}
"""The region read out at each binning, as (offset x, offset y, width, height) in
binned pixels: the part of the sensor the optics fill."""

PIXEL_FORMAT = "Mono12"
MAX_PIXEL_VALUE = 4095


@dataclass(frozen=True)
class IflmSettings:
    """The iFLM's own keys on its ``fm`` entry. Lengths are in metres."""

    led_port: str
    filter_port: str
    piezo_host: str
    led_channels: Mapping[int, str]
    """The light source's channel letter for each band, by wavelength in nm: how the
    LED modules were fitted."""
    filter_fluorescence_position: int
    filter_reflection_position: int
    """Where the filter switcher puts each filter, in motor counts from home."""
    objective_limit: float
    """The furthest the objective may go from its end stop: the controller's range
    limit, and the most ``limit_position`` can be."""
    objective_insert_position: float
    objective_magnification: float
    objective_numerical_aperture: float

    piezo_port: int = 55551
    camera_serial: Optional[str] = None
    """Which camera, where this computer sees more than one; else the first found."""
    led_385_limit: float = 1.0
    """The most the 385 nm band gives, as a fraction of its full output."""
    filter_homing_method: int = 19
    objective_channel: int = 0
    has_shutter: bool = False
    simulated: bool = False
    """Simulated controllers in place of the hardware, for development."""

    def __post_init__(self) -> None:
        channels = {
            int(band): str(letter) for band, letter in self.led_channels.items()
        }
        if set(channels) != set(EXCITATION_WAVELENGTHS):
            raise ValueError(
                f"led_channels names {sorted(channels)}; it gives a channel letter for "
                f"each of {list(EXCITATION_WAVELENGTHS)}"
            )
        object.__setattr__(self, "led_channels", channels)
        if not 0.0 <= self.led_385_limit <= 1.0:
            raise ValueError(f"led_385_limit is a fraction, not {self.led_385_limit}")
        if self.objective_limit <= 0:
            raise ValueError(f"objective_limit is {self.objective_limit}")
        if not 0.0 <= self.objective_insert_position <= self.objective_limit:
            raise ValueError(
                f"objective_insert_position {self.objective_insert_position} is not "
                f"within the objective's limit {self.objective_limit}"
            )
        if self.objective_magnification <= 0:
            raise ValueError(
                f"objective_magnification is {self.objective_magnification}"
            )
        if self.has_shutter:
            # Raising the objective under a closed shutter would drive it into the
            # shutter, and nothing here opens one.
            raise ValueError(
                "an iFLM with a shutter is not supported: this driver does not "
                "move the shutter"
            )

    @classmethod
    def from_entry(
        cls, block: Mapping[str, Any], ignore: Tuple[str, ...] = ()
    ) -> "IflmSettings":
        """The settings an ``fm`` entry states. *ignore* names the keys every ``fm``
        entry may carry, which are not this driver's.

        Raises:
            ValueError: a key is missing, unknown or of the wrong kind, naming it.
        """
        given = {key: value for key, value in block.items() if key not in ignore}
        return decode(cls, given, strict=True)
