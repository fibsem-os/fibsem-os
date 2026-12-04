"""The ranges and choices the FM widgets offer, as the connected FM reports them.

A channel's exposure, power and gain, and the camera's binning, are bound to the FM's
devices (``ChannelSettings`` declares ``device_parameter="camera.exposure_time"``), so
``bound_spec`` resolves them the way every bound field is: what the FM's device
reports, else what the device class declares when there is no FM or it can't say.

Power and gain are percentages of the hardware's maximum. Where the driver knows what
that maximum is in the hardware's own units (watts, camera gain), the box's tooltip
shows the value in those units too. A power box can also show and take mW instead
(`PowerBox`, right-click), as odemis does; the choice is a preference, the same for
every power box.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Tuple, cast

from qtpy.QtCore import QEvent, QObject, Qt, Signal
from qtpy.QtGui import QHelpEvent
from qtpy.QtWidgets import QAbstractSpinBox, QDoubleSpinBox, QMenu, QToolTip

from fibsem import config as fibsem_cfg
from fibsem.fm.structures import ChannelSettings
from fibsem.structures.params import Parameter
from fibsem.ui.widgets.custom_widgets import ValueSpinBox
from fibsem.ui.widgets.form_builder import bound_spec, configure_spinbox

logger = logging.getLogger(__name__)

NativeScale = Tuple[float, Optional[str]]

# The channel numbers with a box of their own, each bound to one of the FM's devices.
CHANNEL_NUMBERS = ("exposure_time", "power", "gain")

_BINNING = Parameter(device_parameter="camera.binning")


def _in_steps(
    limits: Tuple[float, float], scale: float, decimals: int
) -> Tuple[float, float]:
    """``limits`` times ``scale``, narrowed to values a box showing ``decimals``
    places can hold, so its minimum never displays as a value the FM refuses."""
    step = 10.0**-decimals
    low, high = (float(v) * scale / step for v in limits)
    low, high = math.ceil(round(low, 6)) * step, math.floor(round(high, 6)) * step
    return (round(low, decimals), round(high, decimals))


def _read(fm: Any, what: str, read) -> Optional[Any]:
    if fm is None:
        return None
    try:
        return read(fm)
    except Exception as e:  # a widget must open even when the FM can't answer
        logger.warning(f"Could not read the FM's {what}, using the defaults: {e}")
        return None


def _devices(fm: Any) -> Mapping[str, Any]:
    """The FM's devices by name; none without an FM, or when it can't say."""
    return _read(fm, "devices", lambda fm: getattr(fm, "devices", None)) or {}


def channel_range(fm: Any, name: str) -> Tuple[float, float]:
    """The range a channel's ``name`` box offers, in the units it shows."""
    spec = bound_spec(ChannelSettings.params[name], _devices(fm))
    limits = spec.limits
    return _in_steps((limits.min, limits.max), spec.scale, spec.display.decimals)


def channel_ranges(fm: Any) -> Dict[str, Tuple[float, float]]:
    """``channel_range`` for each of the channel's numbers."""
    return {name: channel_range(fm, name) for name in CHANNEL_NUMBERS}


def channel_spinbox(name: str, shown_range: Tuple[float, float]) -> ValueSpinBox:
    """A box for one of a channel's numbers, shown as ``ChannelSettings`` declares
    it (its device's unit, step and decimals) over ``shown_range``, what the FM
    reports."""
    spinbox = ValueSpinBox()
    configure_spinbox(spinbox, ChannelSettings.params[name])
    spinbox.setRange(*shown_range)
    return spinbox


def shown_channel_value(channel: ChannelSettings, name: str) -> float:
    """A channel's number in the units its box shows; an unset one shows as 0."""
    value = getattr(channel, name)
    return (value or 0.0) * ChannelSettings.params[name].scale


def stored_channel_value(spinbox: QAbstractSpinBox, name: str) -> float:
    """What a channel box shows, in the units the channel stores."""
    return spinbox.value() / ChannelSettings.params[name].scale


def available_binnings(fm: Any) -> Tuple[int, ...]:
    """The binnings the camera takes."""
    return tuple(int(b) for b in bound_spec(_BINNING, _devices(fm)).choices)


@dataclass(frozen=True)
class PowerScales:
    """The light's full power in its own units: the selected band's, and each band's
    by its centre in nm where the light has one source per band."""

    full: float
    unit: Optional[str]
    by_band: Mapping[float, float] = field(default_factory=dict)

    def at(self, excitation_wavelength: Optional[float]) -> NativeScale:
        """Full power for a channel on the band nearest *excitation_wavelength*."""
        if excitation_wavelength is None or not self.by_band:
            return (self.full, self.unit)
        nearest = min(self.by_band, key=lambda nm: abs(nm - excitation_wavelength))
        return (self.by_band[nearest], self.unit)


def power_scales(fm: Any) -> Optional[PowerScales]:
    """The light's full power in its own units, when the driver knows."""

    def read(fm: Any) -> Optional[PowerScales]:
        light = fm.light_source
        scale = getattr(light, "power_native_scale", None)
        if scale is None:
            return None
        by_band = getattr(light, "power_native_max_by_band", None) or {}
        return PowerScales(scale[0], scale[1], dict(by_band))

    return _read(fm, "power units", read)


def gain_scale(fm: Any) -> Optional[NativeScale]:
    """A gain of 100% in the camera's own units, as (value, unit), when known."""
    return _read(
        fm, "gain units", lambda fm: getattr(fm.camera, "gain_native_scale", None)
    )


def in_native_units(percent: float, scale: NativeScale) -> str:
    """``percent`` of ``scale`` in the hardware's units: "0.12 W", or "6 of 16" for a
    camera gain with no unit."""
    full, unit = scale
    value = percent / 100.0 * full
    if unit:
        return f"{value:.3g} {unit}"
    return f"{value:.3g} of {full:.3g}"


class _NativeUnitsTooltip(QObject):
    """Shows a percentage box's value in hardware units in its tooltip, worked out
    when the tooltip opens so it is right however the value was set."""

    def __init__(self, spin: QAbstractSpinBox, scale: NativeScale) -> None:
        super().__init__(spin)
        self._scale = scale
        self._base = spin.toolTip()

    def text(self, spin: QAbstractSpinBox) -> str:
        native = in_native_units(spin.value(), self._scale)
        return f"{self._base}: {native}" if self._base else native

    def eventFilter(self, spin: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.ToolTip:
            QToolTip.showText(event.globalPos(), self.text(spin), spin)
            return True
        return False


def show_native_units(spin: QAbstractSpinBox, scale: Optional[NativeScale]) -> None:
    """Give a percentage box a tooltip in hardware units; without a scale it keeps
    its tooltip as it is."""
    if scale is None:
        return
    tooltip = _NativeUnitsTooltip(spin, scale)
    spin.installEventFilter(tooltip)
    spin._native_units_tooltip = tooltip  # what a test reads, and kept alive


# -- power in mW ---------------------------------------------------------------------

MW_PER_W = 1000.0


class _PowerUnits(QObject):
    """Whether power boxes show mW: one preference for all of them, so switching one
    switches every open box."""

    changed = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._in_mw: Optional[bool] = None

    @property
    def in_mw(self) -> bool:
        if self._in_mw is None:
            try:
                self._in_mw = bool(fibsem_cfg.load_user_preferences().qt.fm_power_in_mw)
            except Exception as e:  # a display choice, never a reason to fail
                logger.warning(f"Could not read the power unit preference: {e}")
                self._in_mw = False
        return self._in_mw

    def set_in_mw(self, in_mw: bool) -> None:
        if in_mw == self.in_mw:
            return
        self._in_mw = in_mw

        def change(preferences: Any) -> None:
            preferences.qt.fm_power_in_mw = in_mw

        try:
            fibsem_cfg.update_user_preferences(change)
        except Exception as e:
            logger.warning(f"Could not save the power unit preference: {e}")
        self.changed.emit()


power_units = _PowerUnits()


class PowerBox(QObject):
    """A channel's power box, shown in % of full power or in mW.

    The channel always stores a fraction of full power. In mW the box shows that
    fraction of the full power of the channel's own band (`set_band`), so on a
    light with one source per band the same fraction is a different power on
    another band, as on the hardware. mW is offered only where the light reports
    its full power in watts; elsewhere the box stays in %.
    """

    def __init__(
        self,
        spin: QDoubleSpinBox,
        scales: Optional[PowerScales],
        percent_range: Tuple[float, float],
    ) -> None:
        super().__init__(spin)
        self._spin = spin
        self._scales = scales
        self._percent_range = percent_range
        self._band: Optional[float] = None
        self._fraction = 0.0
        self._base = spin.toolTip()
        spin.installEventFilter(self)
        spin.customContextMenuRequested.connect(self._menu)
        power_units.changed.connect(self._apply)
        self.set_scales(scales, percent_range)

    def set_scales(
        self, scales: Optional[PowerScales], percent_range: Tuple[float, float]
    ) -> None:
        """Another FM's full power and range, as on a reconnect."""
        self._scales = scales
        self._percent_range = percent_range
        # Its own menu only where there is a choice; elsewhere the box's usual one.
        self._spin.setContextMenuPolicy(
            Qt.ContextMenuPolicy.CustomContextMenu
            if self._watts() is not None
            else Qt.ContextMenuPolicy.DefaultContextMenu
        )
        self._apply()

    # -- what it shows ---------------------------------------------------------------

    def _scale(self) -> Optional[NativeScale]:
        return None if self._scales is None else self._scales.at(self._band)

    def _watts(self) -> Optional[float]:
        """Full power in W for the channel's band, when the light says it in W."""
        scale = self._scale()
        if scale is None or scale[1] != "W" or scale[0] <= 0:
            return None
        return scale[0]

    @property
    def in_mw(self) -> bool:
        return power_units.in_mw and self._watts() is not None

    def _full_mw(self) -> Optional[float]:
        """Full power in mW for the channel's band, when showing mW."""
        watts = self._watts()
        return watts * MW_PER_W if watts is not None and power_units.in_mw else None

    def _per_fraction(self) -> float:
        """What a fraction of 1 shows as in the box."""
        full = self._full_mw()
        return 100.0 if full is None else full

    def set_band(self, excitation_wavelength: Optional[float]) -> None:
        """The channel's band, whose full power mW is of."""
        self._band = excitation_wavelength
        self._apply()

    def show(self, fraction: Optional[float]) -> None:
        """Show the channel's power, a fraction of full power."""
        self._fraction = fraction or 0.0
        self._apply()

    def fraction(self) -> float:
        """The box's value as a fraction of full power. A value the box shows for the
        fraction it was given reads back as that fraction, not its rounding."""
        per = self._per_fraction()
        value = self._spin.value()
        step = 10.0 ** -self._spin.decimals()
        if abs(value - self._fraction * per) < step / 2:
            return self._fraction
        self._fraction = min(max(value / per, 0.0), 1.0)
        return self._fraction

    def _apply(self) -> None:
        spin = self._spin
        blocked = spin.blockSignals(True)
        try:
            tooltip = spin.toolTip()
            configure_spinbox(spin, ChannelSettings.params["power"])
            spin.setToolTip(tooltip)
            full = self._full_mw()
            if full is not None:
                decimals = 3 if full < 10 else 2 if full < 100 else 1
                spin.setSuffix(" mW")
                spin.setDecimals(decimals)
                spin.setSingleStep(max(round(full / 100.0, decimals), 10.0**-decimals))
                low, high = (v / 100.0 * full for v in self._percent_range)
                spin.setRange(round(low, decimals), round(high, decimals))
            else:
                spin.setRange(*self._percent_range)
            spin.setValue(self._fraction * self._per_fraction())
        finally:
            spin.blockSignals(blocked)

    def text(self) -> str:
        """The tooltip: the power in the units the box is not showing."""
        full = self._full_mw()
        if full is not None:
            other = f"{self._fraction * 100:.3g}% of {full:.4g} mW"
            return f"Light source power (mW): {other}"
        scale = self._scale()
        if scale is None:
            return self._base
        native = in_native_units(self._fraction * 100.0, scale)
        return f"{self._base}: {native}" if self._base else native

    def eventFilter(self, spin: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.ToolTip:
            self.fraction()  # what the box holds now, however it was set
            text = self.text()
            if self._watts() is not None:
                other = "%" if power_units.in_mw else "mW"
                text = f"{text}\nRight-click to show power in {other}"
            where = cast(QHelpEvent, event).globalPos()
            QToolTip.showText(where, text, self._spin)
            return True
        return False

    def _menu(self, pos: Any) -> None:
        menu = QMenu(self._spin)
        action = menu.addAction(
            "Show power in %" if power_units.in_mw else "Show power in mW"
        )
        chosen = menu.exec_(self._spin.mapToGlobal(pos))
        if chosen is action:
            self.fraction()
            power_units.set_in_mw(not power_units.in_mw)
