"""The iFLM driver: a fluorescence microscope on four controllers of its own.

The light source and the filter switcher are on serial ports, the objective's piezo
on the network and the camera on pylon; none goes through the beams' connection, so
the driver builds only an ``fm`` device and is named on its entry (``driver: iFLM``).
This module holds only its ``DRIVER`` record and imports nothing from the package.
"""

from fibsem.drivers.registry import DeviceBuilder, DriverEntry

DRIVER = DriverEntry(
    manufacturer="iFLM",
    devices={"fm": DeviceBuilder("fibsem.drivers.iflm.devices:build_iflm_fm")},
)
