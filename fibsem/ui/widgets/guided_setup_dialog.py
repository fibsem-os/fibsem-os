"""The first-run guided setup: from a fresh install to a configuration that connects.

Five steps for everybody; an instrument whose driver knows its stage is shown the third
rather than asked it:

1. **Microscope** -- first, because the answer decides which of the rest are still
   questions.
2. **Computer and connection** -- never skipped. The address is a property of the site
   that no shipped file can imply, and step 3 reads the stage, so the connection has to
   be *proven* here rather than merely typed.
3. **Stage configuration** -- read-only where the driver knows the stage (a compustage
   has no reference rotation to measure and no pre-tilted shuttle); the step is shown
   and explained rather than skipped, so the diagram can say why there is nothing to
   enter. Every other model prefills from its shipped configuration and still asks: those
   values belong to the shuttle fitted and to how a sample is loaded at that site, not
   to the model.
4. **Folders**.
5. **Review and save**.

The answers live in :mod:`fibsem.guided_setup`, which is Qt-free and does the writing.
This module is the collection of them and nothing else.

Connections are never opened alongside an existing one. If the application is already
connected, the wizard borrows that microscope to read the stage and leaves it alone
otherwise; if it is not, the wizard opens its own and closes it on the way out. Two
SDK clients from one process is not a thing to find out about on a first run.
"""

from __future__ import annotations

import logging
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from qtpy import QtCore, QtGui, QtWidgets
from qtpy.QtCore import Qt, Signal

from fibsem import config as cfg
from fibsem import guided_setup as wizard
from fibsem.guided_setup import (
    COMPUTER_LOCATIONS,
    MANUFACTURER_ICON,
    MODEL_ICON,
    DeviceChoice,
    SetupChoices,
    manufacturers,
    microscope_models,
)
from fibsem.structures.settings import SampleHolder
from fibsem.structures.system import StageSystemSettings
from fibsem.theme.tokens import (
    BORDER_COLOR,
    NEUTRAL_500,
    PANEL_COLOR,
    PRIMARY_COLOR,
    TEXT_COLOR,
    TEXT_MUTED_COLOR,
    TEXT_STRONG_COLOR,
    WARN_COLOR,
)
from fibsem.ui import stylesheets
from fibsem.ui.icon import fibsem_icon
from fibsem.ui.qt.threading import FunctionWorker
from fibsem.ui.utils import install_wheel_blocker_recursive
from fibsem.ui.widgets.custom_widgets import QDirectoryLineEdit, QFileLineEdit
from fibsem.ui.widgets.form_builder import configure_spinbox
from fibsem.ui.widgets.library_folder_edit import LibraryFolderEdit

logger = logging.getLogger(__name__)

OK_GREEN = "#4ec26a"
FAIL_RED = "#e05252"
# The fluorescence objective's barrel, which on a compustage looks *up* at the sample
# from underneath -- at the FM orientation the stage has flipped the grid over. Black,
# like the real thing, and outlined so it reads against a panel nearly as dark.
FM_BARREL_COLOUR = "#0d0f12"

# Painted on top of a panel, which already has the background and the border. Without
# this every child label repaints the panel's rounded rectangle as a square one, since
# the application stylesheet sets a background on bare QWidget.
ON_PANEL = "background: transparent; border: none;"

# The shuttle's base, below the ramp, in the stage diagram. The body's height follows
# the ramp rather than being fixed: a wedge is only as deep as its slope needs, so at
# zero pre-tilt this collapses to a thin plate carrying the grid, which is what a
# holder without a wedge in it actually looks like.
BASE_THICKNESS = 8

# The pre-tilt wedge is annotated on top of the shuttle body, so it needs to read
# against the accent colour rather than in it.
WEDGE_COLOUR = "#dfe5ec"

STEP_MICROSCOPE = 0
STEP_CONNECTION = 1
STEP_STAGE = 2
STEP_DEVICES = 3
STEP_FOLDERS = 4
STEP_REVIEW = 5

STEP_TITLES = [
    "Microscope",
    "Computer and connection",
    "Stage configuration",
    "Other devices",
    "Folders",
    "Review and save",
]

STEP_SUBTITLES = [
    "Picks the configuration to start from. Every value stays editable afterwards.",
    "Where this runs, and how it reaches the instrument. The stage step reads from the "
    "microscope, so this comes first.",
    "The two values that describe how the sample sits on the stage.",
    "Devices an installed plugin offers, beside the microscope's own. Each one ticked "
    "is added to the configuration.",
    "Two different places: where this configuration is saved, and where experiments "
    "are created.",
    "These answers are written as a new microscope configuration.",
]


# ---------------------------------------------------------------------------
# Small painted pieces
# ---------------------------------------------------------------------------


def _tint(hex_colour: str, alpha: float) -> str:
    """A translucent version of a token colour, for a fill that sits over a panel.

    Derived from the token rather than hand-mixed into an opaque hex, so it follows
    the palette instead of drifting from it. The previous selected-card fill was a
    fixed ``#12293d``, which is roughly a tenth of the primary blue but with the red
    channel pulled *below* the panel's -- darker and more saturated than a real tint,
    which is what made it read as heavily as it did.
    """
    r, g, b = (int(hex_colour[i : i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r}, {g}, {b}, {alpha})"


# Two cards are selected at once on the first step -- a manufacturer and one of its
# instruments -- so the fill lands twice on one screen. The border and the tick carry
# the selection; the fill only has to say "this group has an answer".
SELECTED_TINT = _tint(PRIMARY_COLOR, 0.08)


def _label_style(size: int, color: str, bold: bool = False) -> str:
    """The full rule for a label, so recolouring one cannot drop the rest.

    Qt stylesheets replace wholesale rather than merge, so a later
    ``setStyleSheet("color: ...")`` silently takes the font size and the panel
    background with it. Anything that recolours a label after the fact builds its rule
    from here.
    """
    return (
        f"{ON_PANEL} color: {color}; font-size: {size}px;"
        f"{' font-weight: bold;' if bold else ''}"
    )


def _label(
    text: str,
    size: int = 11,
    color: str = TEXT_COLOR,
    bold: bool = False,
    wrap: bool = False,
) -> QtWidgets.QLabel:
    label = QtWidgets.QLabel(text)
    label.setWordWrap(wrap)
    label.setStyleSheet(_label_style(size, color, bold))
    return label


def _disable_default_buttons(root: QtWidgets.QWidget) -> None:
    """Stop Return anywhere in the dialog from pressing a button.

    Typing a rotation and hitting Return should commit the number, not leave the step.
    Qt disagrees by default: a QDialog gives Return to its default button, and failing
    that to the first button whose ``autoDefault`` is set -- which is every QPushButton
    in a dialog unless told otherwise. So a value typed and confirmed the way people
    confirm values silently advanced a step, and on the last step it went further than
    that and saved.

    Both flags have to be cleared, and on every button rather than on Next alone:
    clearing ``default`` only hands the keypress to the next auto-default button along.
    """
    for button in root.findChildren(QtWidgets.QPushButton):
        button.setAutoDefault(False)
        button.setDefault(False)


def _panel(name: str = "wizardPanel") -> QtWidgets.QFrame:
    frame = QtWidgets.QFrame()
    frame.setObjectName(name)
    frame.setStyleSheet(
        f"QFrame#{name} {{ background: {PANEL_COLOR};"
        f" border: 1px solid {BORDER_COLOR}; border-radius: 6px; }}"
    )
    return frame


class ChoiceCard(QtWidgets.QFrame):
    """One of a set of mutually exclusive answers, drawn as a card.

    Focusable and operable from the keyboard. A card that can only be clicked looks
    the same in a screenshot and is unusable to anyone driving the dialog by tab and
    space, which on an instrument PC with a trackball is not a rare way to work.
    """

    clicked = Signal()

    def __init__(self, title: str, summary: str, icon: str = "", parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("choiceCard")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._icon_name = icon
        self._selected = False

        row = QtWidgets.QHBoxLayout(self)
        row.setContentsMargins(12, 10, 12, 10)
        row.setSpacing(10)

        self._icon = QtWidgets.QLabel()
        self._icon.setStyleSheet(ON_PANEL)
        self._icon.setFixedSize(22, 22)
        row.addWidget(self._icon, 0, Qt.AlignmentFlag.AlignVCenter)

        column = QtWidgets.QVBoxLayout()
        column.setSpacing(2)
        self._title = _label(title, 12, TEXT_COLOR, bold=True)
        self._summary = _label(summary, 10, TEXT_MUTED_COLOR, wrap=True)
        column.addWidget(self._title)
        column.addWidget(self._summary)
        row.addLayout(column, 1)

        self._tick = QtWidgets.QLabel()
        self._tick.setStyleSheet(ON_PANEL)
        self._tick.setFixedSize(18, 18)
        row.addWidget(self._tick, 0, Qt.AlignmentFlag.AlignVCenter)

        self.set_selected(False)

    def set_summary(self, summary: str) -> None:
        """Replace the card's subtitle after construction.

        The Microscope PC card names the manufacturer's own control software, which is
        not known until the step before it has been answered.
        """
        self._summary.setText(summary)

    def set_selected(self, selected: bool) -> None:
        self._selected = bool(selected)
        border = PRIMARY_COLOR if selected else BORDER_COLOR
        fill = SELECTED_TINT if selected else PANEL_COLOR
        self.setStyleSheet(
            f"QFrame#choiceCard {{ background: {fill};"
            f" border: {2 if selected else 1}px solid {border}; border-radius: 6px; }}"
            f"QFrame#choiceCard:focus {{ border: 2px solid {PRIMARY_COLOR}; }}"
        )
        self._title.setStyleSheet(
            f"{ON_PANEL} color: {TEXT_STRONG_COLOR if selected else TEXT_COLOR};"
            " font-size: 12px; font-weight: bold;"
        )
        if self._icon_name:
            colour = PRIMARY_COLOR if selected else NEUTRAL_500
            self._icon.setPixmap(
                fibsem_icon(self._icon_name, color=colour).pixmap(22, 22)
            )
        if selected:
            self._tick.setPixmap(
                fibsem_icon("mdi:check-circle", color=PRIMARY_COLOR).pixmap(18, 18)
            )
        else:
            self._tick.clear()

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt naming
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        self.clicked.emit()
        super().mousePressEvent(event)

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt naming
        if event.key() in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.clicked.emit()
            return
        super().keyPressEvent(event)


class StatusCard(QtWidgets.QFrame):
    """An icon, a headline and a sentence. What happened, and what it means."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("statusCard")
        self.setStyleSheet(
            f"QFrame#statusCard {{ background: {PANEL_COLOR};"
            f" border: 1px solid {BORDER_COLOR}; border-radius: 6px; }}"
        )
        row = QtWidgets.QHBoxLayout(self)
        row.setContentsMargins(12, 10, 12, 10)
        row.setSpacing(10)

        self._icon = QtWidgets.QLabel()
        self._icon.setStyleSheet(ON_PANEL)
        self._icon.setFixedSize(20, 20)
        row.addWidget(self._icon, 0, Qt.AlignmentFlag.AlignTop)

        column = QtWidgets.QVBoxLayout()
        column.setSpacing(2)
        self._title = _label("", 11, TEXT_COLOR, bold=True)
        self._detail = _label("", 10, TEXT_MUTED_COLOR, wrap=True)
        column.addWidget(self._title)
        column.addWidget(self._detail)
        row.addLayout(column, 1)

    def show_status(self, icon: str, colour: str, title: str, detail: str) -> None:
        self._icon.setPixmap(fibsem_icon(icon, color=colour).pixmap(20, 20))
        self._title.setStyleSheet(
            f"{ON_PANEL} color: {colour}; font-size: 11px; font-weight: bold;"
        )
        self._title.setText(title)
        self._detail.setText(detail)
        self.setVisible(True)


class StageDiagram(QtWidgets.QWidget):
    """Side view of stage, shuttle and both beams, with the pre-tilt as a wedge.

    Drawn from the numbers on the page rather than shipped as an image. A picture of
    35 degrees sitting beside a spin box reading 27 is worse than no picture: it is
    the one thing on the step a user can check their real stage against, so it has to
    be checking the value they actually entered.

    **This is the SEM orientation.** ``microscope.py`` defines the three: SEM is
    ``rotation_reference`` with the stage at ``shuttle_pre_tilt``; MILLING keeps that
    rotation and turns the sample off flat; FIB is ``rotation_180`` -- a half turn,
    which reverses the pre-tilt's sense relative to the beams. So SEM and MILLING are
    the same side view at different tilts, and FIB cannot be the same view at all,
    which is why the readout says so rather than letting the picture imply otherwise.

    MILLING is not one angle. ``FibsemStageSettings.milling_angle`` merely *defaults*
    to 15, and ``_update_orientations`` re-derives the tilt from whatever it currently
    is -- set it to 12 and the stage goes somewhere else and is still at the MILLING
    orientation. Nothing here hardcodes a milling angle: the readout measures it off
    the drawn geometry, so the picture follows the number rather than assuming one.

    The SEM orientation is drawn because it is the checkable one: set the stage to your
    pre-tilt and the sample comes flat, square to the electron beam. Someone can hold
    that against the real instrument and see immediately whether the number they typed
    is right, which is the whole reason the picture is here.

    The stage tilt is whatever was read from the instrument; until something is read it
    shows the pre-tilt, which is the SEM orientation itself.
    """

    SEM_COLOUR = "#4ec26a"
    FIB_COLOUR = "#e8a020"
    # The rest of the palette, as attributes so a diagram used somewhere other than the
    # wizard can be quieter than one that is the whole of a step. None for the frame
    # paints none, for a host that already draws its own.
    BACKGROUND_COLOUR = PANEL_COLOR
    FRAME_COLOUR = BORDER_COLOR
    PLATE_COLOUR = NEUTRAL_500
    SHUTTLE_COLOURS = (PRIMARY_COLOR, "#0a5c9e")
    GRID_COLOUR = "#d9dde3"
    WEDGE_COLOUR = WEDGE_COLOUR
    # Degrees from vertical, and drawn to the right of the SEM column. The instrument's
    # ion column tilt: every host sets it (`set_column_tilt`), from the system or, in
    # the wizard, from the chosen driver's defaults. Zero until then.
    FIB_ANGLE = 0.0
    # The offset FM objective's own axis. None draws it along the ion column, which it
    # coincides with today; it is a separate mount and not obliged to, so the day it
    # differs is one assignment rather than a hunt through code that assumed they were
    # the same number.
    FM_ANGLE: Optional[float] = None

    def effective_stage_tilt(self) -> float:
        """The stage tilt to draw: what was read, or the SEM orientation."""
        return self._pre_tilt if self._stage_tilt is None else self._stage_tilt

    def ramp_tilt(self) -> float:
        """The shuttle's wedge, as this view sees it.

        Negated by a half turn, because rotating the stage 180 degrees about its
        vertical axis mirrors the whole profile left to right. That single sign is why
        `column_tilt - shuttle_pre_tilt` is the tilt that squares the sample to the ion
        beam: mirrored, the wedge adds to the stage tilt instead of cancelling it.
        """
        return -self._pre_tilt if self._mirrored else self._pre_tilt

    def surface_tilt(self) -> float:
        """Degrees the sample surface is turned clockwise on screen.

        Unmirrored, the shuttle's pre-tilt works *against* the stage tilt, so the two
        cancel at the SEM orientation. Everything the diagram draws rotates by this or
        by the stage tilt alone, so the sign lives in one place.
        """
        return self.effective_stage_tilt() - self.ramp_tilt()

    def sample_normal(self) -> tuple:
        """The direction the sample faces, in screen coordinates (y down)."""
        angle = math.radians(self.surface_tilt())
        return (math.sin(angle), -math.cos(angle))

    def milling_angle(self) -> float:
        """The angle between the ion beam and the sample surface.

        The quantity `convert_stage_tilt_to_milling_angle` computes as
        `90 - column_tilt + stage_tilt - pretilt`. Taken from the drawn geometry rather
        than that formula because the formula assumes the unmirrored frame: at the FIB
        orientation the stage has turned 180 degrees, which flips the pre-tilt's sign,
        and the formula would report 20 degrees for a beam that is actually square on.

        Absolute, because a compustage mills the *back* of the grid -- there the beam is
        normal to the surface from behind, which is still a 90 degree approach.
        """
        normal = self.sample_normal()
        fib = self.beam_direction(self.FIB_ANGLE)
        dot = normal[0] * fib[0] + normal[1] * fib[1]
        between = math.degrees(math.acos(max(-1.0, min(1.0, dot))))
        return abs(90.0 - between)

    @classmethod
    def beam_direction(cls, degrees_from_vertical: float) -> tuple:
        """From the sample toward a beam's source, in screen coordinates."""
        angle = math.radians(degrees_from_vertical)
        return (math.sin(angle), -math.cos(angle))

    def __init__(
        self,
        pre_tilt: float = 0.0,
        stage_tilt=None,
        mirrored: bool = False,
        show_fm: bool = False,
        orientation: str = "",
        parent=None,
    ):
        super().__init__(parent)
        self._pre_tilt = pre_tilt
        # None means nothing has been read yet, which is different from a stage that
        # was read at zero.
        self._stage_tilt = stage_tilt
        # A half turn about the vertical stage axis is a left-right mirror in this
        # view, which is what makes the FIB orientation drawable here at all -- see
        # `ramp_tilt`. False everywhere the wizard uses this; the reference material
        # is what needs the other orientations.
        self._mirrored = mirrored
        self._show_fm = show_fm
        self._objective_inserted = True
        # Set for an offset FM mount, where the stage translates in x to a separate
        # station. None means the beams and the sample are at the same point.
        self._station_offset_mm = None
        self._orientation = orientation
        # The wizard explains the angles in words beside the picture; a diagram used
        # as a display rather than a lesson turns that off.
        self._show_readout = True
        self.setMinimumHeight(212)

    def set_orientation(
        self,
        name: str = "",
        stage_tilt=None,
        mirrored: bool = False,
        show_fm: bool = False,
        objective_inserted: bool = True,
    ) -> None:
        """Show a named orientation, rather than only the SEM one."""
        self._orientation = name
        self._stage_tilt = stage_tilt
        self._mirrored = mirrored
        self._show_fm = show_fm
        self._objective_inserted = objective_inserted
        self.update()

    def set_pre_tilt(self, degrees: float) -> None:
        self._pre_tilt = float(degrees)
        self.update()

    def set_stage_tilt(self, degrees: float) -> None:
        self._stage_tilt = float(degrees)
        self.update()

    def set_readout_visible(self, visible: bool) -> None:
        """Show or hide the lines of text in the top-left corner."""
        self._show_readout = bool(visible)
        self.update()

    def set_column_tilt(self, degrees: float) -> None:
        """Draw the ion column at the instrument's angle, in degrees from vertical.

        Columns differ between instruments, so a diagram that follows one has to use
        that instrument's angle.
        """
        self.FIB_ANGLE = float(degrees)
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt naming
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        width, height = self.width(), self.height()
        painter.fillRect(self.rect(), QtGui.QColor(self.BACKGROUND_COLOUR))
        if self.FRAME_COLOUR is not None:
            painter.setPen(QtGui.QPen(QtGui.QColor(self.FRAME_COLOUR), 1))
            painter.drawRoundedRect(0, 0, width - 1, height - 1, 6, 6)

        cx, cy = width * 0.56, height * 0.66
        if self._show_fm and self._station_offset_mm is None:
            # The objective hangs below the sample, retracted about 100 px of barrel
            # and label down, which the usual low pivot leaves no room for.
            cy = min(height * 0.56, height - 110.0)
        total = self.surface_tilt()

        # Read-out first, in the top-left corner. At the bottom it sat where the stage
        # plate and the shuttle swing as the angles change, and a caption crossed by
        # the thing it describes is worse than one that is merely early.
        font = painter.font()
        font.setPointSize(8)
        painter.setFont(font)
        painter.setPen(QtGui.QColor(TEXT_MUTED_COLOR))
        lines = [
            f"shuttle pre-tilt   {self._pre_tilt:g}°",
            f"stage tilt   {self.effective_stage_tilt():g}°",
            "sample square to the electron beam"
            if abs(total) < 0.05
            else f"{abs(total):g}° from the SEM orientation",
        ]
        # No FIB at an offset station, so no angle to it worth quoting.
        if self._station_offset_mm is None:
            lines.append(
                f"milling angle   {self.milling_angle():.0f}°   (FIB to sample)"
            )
        if self._orientation:
            lines.insert(
                0,
                f"{self._orientation} orientation"
                + ("   ·   rotated 180°" if self._mirrored else ""),
            )
        else:
            lines.append("FIB orientation is a half turn away")
        for index, line in enumerate(lines if self._show_readout else []):
            painter.drawText(
                QtCore.QRectF(12, 10 + index * 14, width - 24, 14),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                line,
            )

        # Beams first, so the shuttle drawn over them occludes whatever falls below the
        # sample surface. A beam that carries on through the holder reads as passing
        # into it rather than landing on it.
        if self._station_offset_mm is None:
            self._draw_beam(painter, cx, cy, 0, self.SEM_COLOUR, "SEM")
            self._draw_beam(
                painter,
                cx,
                cy,
                self.FIB_ANGLE,
                self.FIB_COLOUR,
                f"FIB  {self.FIB_ANGLE:g}°",
            )
            if self._show_fm:
                self._draw_objective(
                    painter,
                    cx,
                    cy,
                    0.0,
                    from_below=True,
                    inserted=self._objective_inserted,
                )
        else:
            # The columns are not here. Drawing them at the sample would put three
            # instruments at one point when the stage has driven 50 mm away from two
            # of them -- the whole thing this mount does.
            self._draw_objective(
                painter,
                cx,
                cy,
                self.FIB_ANGLE if self.FM_ANGLE is None else self.FM_ANGLE,
                from_below=False,
                inserted=self._objective_inserted,
            )
            self._draw_station_offset(painter, cx, cy, width, height)

        # Everything below is drawn in the stage's frame, with the sample at the origin.
        # The shuttle sits *flat* on the plate and carries its pre-tilt in its own
        # shape -- a low front, a ramp, a raised shelf behind, which is the profile a
        # pre-tilted shuttle actually has. Rotating a plain bar by pre-tilt + stage tilt
        # arrives at the same sample angle while drawing a holder nobody would
        # recognise.
        painter.save()
        painter.translate(cx, cy)
        painter.rotate(self.effective_stage_tilt())

        # The ramp, rising to the right by the pre-tilt, with the sample seated on it.
        ramp = math.radians(self.ramp_tilt())
        half = 26.0
        low = QtCore.QPointF(-half * math.cos(ramp), half * math.sin(ramp))
        high = QtCore.QPointF(half * math.cos(ramp), -half * math.sin(ramp))
        front_x, back_x = low.x() - 15, high.x() + 15
        plate_y = BASE_THICKNESS + half * abs(math.sin(ramp))

        painter.setPen(QtGui.QPen(QtGui.QColor(self.PLATE_COLOUR), 2))
        painter.drawLine(-95, int(plate_y), 95, int(plate_y))
        painter.setPen(
            QtGui.QPen(QtGui.QColor(self.PLATE_COLOUR), 1, Qt.PenStyle.DashLine)
        )
        painter.drawLine(-95, int(plate_y) + 8, 95, int(plate_y) + 8)

        body = QtGui.QPolygonF(
            [
                QtCore.QPointF(front_x, plate_y),
                QtCore.QPointF(front_x, low.y()),
                low,
                high,
                QtCore.QPointF(back_x, high.y()),
                QtCore.QPointF(back_x, plate_y),
            ]
        )
        gradient = QtGui.QLinearGradient(front_x, 0, back_x, 0)
        gradient.setColorAt(0, QtGui.QColor(self.SHUTTLE_COLOURS[0]))
        gradient.setColorAt(1, QtGui.QColor(self.SHUTTLE_COLOURS[1]))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(gradient)
        painter.drawPolygon(body)

        # The grid, lying on the ramp rather than on top of the block.
        painter.save()
        painter.rotate(-self.ramp_tilt())
        painter.setBrush(QtGui.QColor(self.GRID_COLOUR))
        painter.drawRoundedRect(QtCore.QRectF(-13, -4, 26, 4), 1, 1)
        painter.restore()

        # The wedge, annotated where it physically is: at the foot of the ramp, between
        # the shuttle's own base and the face the sample sits on. Measuring it out in
        # open space was readable but described an angle nothing in the picture had.
        label_at = None
        if self._pre_tilt:
            radius = 34
            # Light, not the accent: this is drawn over the shuttle body, which is
            # the accent colour, so blue on blue was unreadable. Reads as a
            # dimension line over the part, which is what it is.
            painter.setPen(
                QtGui.QPen(QtGui.QColor(self.WEDGE_COLOUR), 1, Qt.PenStyle.DotLine)
            )
            painter.setBrush(Qt.BrushStyle.NoBrush)
            # A half turn swaps which end of the ramp is its foot, so the wedge has to
            # move with it; drawn from the wrong end it floats off the holder entirely.
            span = self.ramp_tilt()
            foot = low if span >= 0 else high
            start = 0.0 if span >= 0 else 180.0
            reach = radius + 12 if span >= 0 else -(radius + 12)
            painter.drawLine(foot, QtCore.QPointF(foot.x() + reach, foot.y()))
            painter.drawArc(
                QtCore.QRectF(
                    foot.x() - radius, foot.y() - radius, 2 * radius, 2 * radius
                ),
                int(start * 16),
                int(span * 16),
            )
            # Mapped out of the rotated frame, so the text itself stays upright -- a
            # label that tilts with the stage is the one thing here nobody can read.
            middle = math.radians(start + span / 2)
            label_at = painter.transform().map(
                QtCore.QPointF(
                    foot.x() + math.cos(middle) * (radius + 14),
                    foot.y() - math.sin(middle) * (radius + 14),
                )
            )
        painter.restore()

        if label_at is not None:
            font = painter.font()
            font.setPointSize(8)
            painter.setFont(font)
            painter.setPen(QtGui.QColor(self.WEDGE_COLOUR))
            painter.drawText(
                QtCore.QRectF(label_at.x() - 22, label_at.y() - 8, 44, 16),
                Qt.AlignmentFlag.AlignCenter,
                f"{self._pre_tilt:g}°",
            )
        painter.end()

    def _draw_station_offset(self, painter, cx, cy, width, height) -> None:
        """How far the stage drove to reach this station, along the viewing axis.

        x points into the screen here, so the travel is straight away from the reader
        and has no length in this view at all. An arrow across the picture would be the
        one thing a side view cannot honestly draw -- it would read as sliding sideways.
        So it is marked the way any drawing marks a vector going away: a circled cross,
        the tail of an arrow seen from behind.
        """
        radius = 9.0
        x = cx + 96.0
        y = min(height - 30.0, cy + 58.0)
        painter.setPen(QtGui.QPen(QtGui.QColor(TEXT_MUTED_COLOR), 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(QtCore.QPointF(x, y), radius, radius)
        span = radius * 0.62
        painter.drawLine(
            QtCore.QPointF(x - span, y - span), QtCore.QPointF(x + span, y + span)
        )
        painter.drawLine(
            QtCore.QPointF(x - span, y + span), QtCore.QPointF(x + span, y - span)
        )

        font = painter.font()
        font.setPointSize(8)
        painter.setFont(font)
        painter.drawText(
            QtCore.QRectF(x - 150, y + radius + 4, 300, 26),
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
            f"≈{self._station_offset_mm:g} mm in x, into the page,\nfrom the SEM / FIB station",
        )

    def _draw_objective(
        self, painter, cx, cy, angle_degrees: float, from_below: bool, inserted: bool
    ) -> None:
        """The fluorescence objective, as a barrel rather than a beam.

        It is a physical lens that travels along z, not a column firing from far away,
        and its bulk is the part that matters: `FluorescenceObjective.position_changed`
        notes that a guard suppresses stage z and r while the objective is inserted,
        because moving then "moves the stage with the objective in the chamber". So the
        gap between the front element and the sample is the quantity worth drawing.
        """
        gap = 18.0 if inserted else 46.0
        length = 30.0
        edge = QtGui.QColor(NEUTRAL_500)
        glass = QtGui.QColor("#dfe5ec")
        if not inserted:
            edge.setAlpha(120)
            glass.setAlpha(120)

        painter.save()
        painter.translate(cx, cy)
        # Rotated onto the objective's own axis, which is not always the vertical: on an
        # offset mount it comes in along the ion column's angle, so the sample -- which
        # is normal to the FIB there -- faces it square on. `from_below` is the extra
        # half turn a compustage needs, having flipped the grid over to meet it.
        painter.rotate(angle_degrees + (180.0 if from_below else 0.0))
        painter.setPen(QtGui.QPen(edge, 1))
        painter.setBrush(QtGui.QColor(FM_BARREL_COLOUR))
        painter.drawPolygon(
            QtGui.QPolygonF(
                [
                    QtCore.QPointF(-7, -gap),
                    QtCore.QPointF(7, -gap),
                    QtCore.QPointF(15, -gap - length),
                    QtCore.QPointF(-15, -gap - length),
                ]
            )
        )
        # The front element, so which end faces the sample is never in doubt.
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(glass)
        painter.drawRect(QtCore.QRectF(-7, -gap - 3, 14, 3))
        # The working distance, which is what a collision closes.
        painter.setPen(QtGui.QPen(edge, 1, Qt.PenStyle.DotLine))
        painter.drawLine(QtCore.QPointF(0, 0), QtCore.QPointF(0, -gap))
        label_at = painter.transform().map(QtCore.QPointF(0, -gap - length - 20))
        painter.restore()

        font = painter.font()
        font.setPointSize(8)
        painter.setFont(font)
        painter.setPen(QtGui.QColor(TEXT_MUTED_COLOR))
        # A display names it as it names the beams; in or out is the drawing's to say.
        if self._show_readout:
            label = "FM objective" + ("" if inserted else "  (retracted)")
        else:
            label = "FM"
        painter.drawText(
            QtCore.QRectF(label_at.x() - 90, label_at.y() - 7, 180, 14),
            Qt.AlignmentFlag.AlignCenter,
            label,
        )

    @staticmethod
    def _draw_beam(
        painter, cx, cy, angle_degrees, colour, name, from_below: bool = False
    ) -> None:
        painter.setPen(QtGui.QPen(QtGui.QColor(colour), 2))
        angle = math.radians(angle_degrees)
        # Below means the objective looks up at the sample, which is where the FM sits
        # once a compustage has turned the grid over: the same ray through the pivot,
        # pointing the other way.
        away = -1.0 if from_below else 1.0
        room = (painter.device().height() - cy) if from_below else cy
        reach = min(118, max(24.0, room - 24))
        x2 = cx + away * math.sin(angle) * reach
        y2 = cy - away * math.cos(angle) * reach
        painter.drawLine(QtCore.QPointF(x2, y2), QtCore.QPointF(cx, cy))
        # No arrow head. The shuttle is painted over these, so a head at the sample
        # would be buried in it -- the two lines converging and stopping at the surface
        # already say where the beams land.
        font = painter.font()
        font.setPointSize(8)
        painter.setFont(font)
        painter.setPen(QtGui.QColor(colour))
        painter.drawText(
            QtCore.QRectF(x2 - 34, y2 + (2 if from_below else -16), 68, 14),
            Qt.AlignmentFlag.AlignCenter,
            name,
        )


class _RailRow(QtWidgets.QWidget):
    """One step in the left-hand rail.

    Clickable, but only backwards -- see ``set_navigable``. The rail is the only thing
    on screen that shows where you are in a sequence, so it is the thing people try to
    click to get back to somewhere they have been.
    """

    clicked = Signal()

    def __init__(self, index: int, title: str, parent=None) -> None:
        super().__init__(parent)
        self._navigable = False
        row = QtWidgets.QHBoxLayout(self)
        row.setContentsMargins(0, 4, 0, 4)
        row.setSpacing(9)

        self._marker = QtWidgets.QLabel(str(index + 1))
        self._marker.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._marker.setFixedSize(20, 20)
        row.addWidget(self._marker, 0, Qt.AlignmentFlag.AlignTop)

        column = QtWidgets.QVBoxLayout()
        column.setSpacing(0)
        self._title = _label(title, 11, TEXT_MUTED_COLOR)
        self._title.setWordWrap(True)
        self._note = _label("", 9, TEXT_MUTED_COLOR)
        self._note.setVisible(False)
        column.addWidget(self._title)
        column.addWidget(self._note)
        row.addLayout(column, 1)

    def set_number(self, number: int) -> None:
        """The number shown, which counts only the steps shown: a hidden step leaves
        no gap."""
        self._marker.setText(str(number))

    def set_navigable(self, navigable: bool) -> None:
        """Whether clicking this row goes to its step.

        Only steps already visited are navigable. Jumping *forward* would skip the
        read that happens on leaving a step, so the review would be built from answers
        the intervening steps never contributed to -- and the point of the review is
        that it shows what will actually be written.
        """
        self._navigable = bool(navigable)
        self.setCursor(
            Qt.CursorShape.PointingHandCursor
            if navigable
            else Qt.CursorShape.ArrowCursor
        )

    def mousePressEvent(self, event) -> None:
        if self._navigable and event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
            return
        super().mousePressEvent(event)

    def set_state(self, state: str, note: str = "") -> None:
        """``current``, ``done``, ``skipped`` or ``pending``."""
        colours = {
            "current": (PRIMARY_COLOR, TEXT_STRONG_COLOR),
            "done": (OK_GREEN, TEXT_COLOR),
            "skipped": (BORDER_COLOR, TEXT_MUTED_COLOR),
            "pending": (BORDER_COLOR, TEXT_MUTED_COLOR),
        }
        marker_colour, title_colour = colours.get(state, colours["pending"])
        filled = state in ("current", "done")
        self._marker.setStyleSheet(
            f"border: 1px solid {marker_colour}; border-radius: 10px;"
            f" background: {marker_colour if filled else 'transparent'};"
            f" color: {'#ffffff' if filled else TEXT_MUTED_COLOR}; font-size: 10px;"
        )
        self._title.setStyleSheet(
            f"{ON_PANEL} color: {title_colour}; font-size: 11px;"
            f"{' font-weight: bold;' if state == 'current' else ''}"
        )
        self._note.setText(note)
        self._note.setVisible(bool(note))


def _key_editor(default: Any) -> QtWidgets.QWidget:
    """An editor for a device entry key, by its default's type."""
    if isinstance(default, bool):
        editor = QtWidgets.QCheckBox()
        editor.setChecked(default)
        editor.setStyleSheet("background: transparent;")
    elif isinstance(default, int):
        editor = QtWidgets.QSpinBox()
        editor.setRange(-(2**31), 2**31 - 1)
        editor.setValue(default)
    elif isinstance(default, float):
        editor = QtWidgets.QDoubleSpinBox()
        editor.setRange(-1e12, 1e12)
        editor.setDecimals(6)
        editor.setValue(default)
    else:
        editor = QtWidgets.QLineEdit("" if default is None else str(default))
    return editor


def _read_key(editor: QtWidgets.QWidget) -> Any:
    if isinstance(editor, QtWidgets.QCheckBox):
        return editor.isChecked()
    if isinstance(editor, (QtWidgets.QSpinBox, QtWidgets.QDoubleSpinBox)):
        return editor.value()
    return editor.text().strip()


# ---------------------------------------------------------------------------
# The wizard
# ---------------------------------------------------------------------------


class GuidedSetupDialog(QtWidgets.QDialog):
    """Collects the answers in :class:`~fibsem.guided_setup.SetupChoices` and saves them.

    ``configuration_saved`` carries the *registered* name, which is not always the name
    that was typed -- ``register_configuration`` suffixes a collision rather than
    refusing -- so the connection tab has something it can actually select.
    """

    configuration_saved = Signal(str)

    def __init__(self, parent=None, microscope=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Microscope Setup")
        # The default is sized so the stage step -- the tallest, because of the diagram
        # -- fits without scrolling. The minimum is lower so the dialog still opens on a
        # 768-pixel laptop screen; below the default the step bodies scroll rather than
        # clip.
        self.setMinimumSize(760, 560)
        self.resize(860, 700)

        self.choices = SetupChoices()
        # The application's connection, if it has one. Borrowed, never closed here.
        self._external_microscope = microscope
        # Ours, if we opened one. Closed on the way out.
        self._microscope = None
        self._worker: Optional[FunctionWorker] = None
        self._index = STEP_MICROSCOPE
        self._stage_read: Optional[str] = None
        # Set before the widget is torn down, so a connection that lands afterwards
        # knows not to touch it. See _on_connected.
        self._closed = False

        self._build_ui()
        self._show_step(STEP_MICROSCOPE)

    # -- layout ------------------------------------------------------------

    def _build_ui(self) -> None:
        outer = QtWidgets.QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        outer.addWidget(self._build_rail())

        divider = QtWidgets.QFrame()
        divider.setFrameShape(QtWidgets.QFrame.Shape.VLine)
        divider.setStyleSheet(f"color: {BORDER_COLOR};")
        outer.addWidget(divider)

        right = QtWidgets.QVBoxLayout()
        right.setContentsMargins(20, 18, 20, 16)
        right.setSpacing(14)

        self._title_label = _label("", 16, TEXT_STRONG_COLOR, bold=True)
        self._subtitle_label = _label("", 11, TEXT_MUTED_COLOR, wrap=True)
        right.addWidget(self._title_label)
        right.addWidget(self._subtitle_label)

        self._stack = QtWidgets.QStackedWidget()
        for build in (
            self._build_microscope_step,
            self._build_connection_step,
            self._build_stage_step,
            self._build_devices_step,
            self._build_folders_step,
            self._build_review_step,
        ):
            # Scrolled, with the bar left to appear on its own. A fixed-height body
            # that silently clips is the failure mode here -- the button someone needs
            # is the one below the fold.
            area = QtWidgets.QScrollArea()
            area.setWidgetResizable(True)
            area.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
            area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            area.setStyleSheet("background: transparent;")
            area.setWidget(build())
            self._stack.addWidget(area)
        right.addWidget(self._stack, 1)

        right.addLayout(self._build_footer())
        outer.addLayout(right, 1)

        # Every step body is inside a scroll area, and a spin box that changes value
        # when the page scrolls past it is worse here than anywhere: the rotation
        # reference is a number nobody re-checks after typing it once.
        install_wheel_blocker_recursive(self)
        _disable_default_buttons(self)

        # Once the stage controls exist. The first _select_model runs while step 1 is
        # still being built, so its prefill had nothing to write into. Unconditional:
        # a compustage cannot edit the step, but it is still shown, and the disabled
        # spin box and the diagram must show the shipped 0° rather than the spin
        # box's generic 35° beside a blurb that says the holder is flat.
        self._prefill_stage_from_model()

    def _build_rail(self) -> QtWidgets.QWidget:
        rail = QtWidgets.QWidget()
        rail.setFixedWidth(196)
        rail.setStyleSheet(f"background: {PANEL_COLOR};")
        column = QtWidgets.QVBoxLayout(rail)
        column.setContentsMargins(18, 20, 12, 18)
        column.setSpacing(2)

        column.addWidget(_label("Microscope setup", 12, TEXT_STRONG_COLOR, bold=True))
        column.addSpacing(12)

        self._rail_rows: List[_RailRow] = []
        for index, title in enumerate(STEP_TITLES):
            row = _RailRow(index, title)
            row.clicked.connect(lambda index=index: self._go_back_to_step(index))
            self._rail_rows.append(row)
            column.addWidget(row)
        column.addStretch()
        return rail

    def _build_footer(self) -> QtWidgets.QHBoxLayout:
        footer = QtWidgets.QHBoxLayout()
        footer.setSpacing(8)

        self.button_cancel = QtWidgets.QPushButton("Cancel")
        self.button_cancel.setStyleSheet(stylesheets.SECONDARY_BUTTON_STYLESHEET)
        self.button_cancel.clicked.connect(self.reject)
        footer.addWidget(self.button_cancel)
        footer.addStretch()

        self.button_back = QtWidgets.QPushButton("Back")
        self.button_back.setStyleSheet(stylesheets.SECONDARY_BUTTON_STYLESHEET)
        self.button_back.clicked.connect(self._on_back)
        footer.addWidget(self.button_back)

        self.button_next = QtWidgets.QPushButton("Next")
        self.button_next.setStyleSheet(stylesheets.PRIMARY_BUTTON_STYLESHEET)
        # Deliberately not setDefault(True) -- see _disable_default_buttons. Next is
        # the primary action by colour, not by catching Return from whatever field
        # someone is in the middle of typing.
        self.button_next.clicked.connect(self._on_next)
        footer.addWidget(self.button_next)
        return footer

    # -- step 1: microscope -------------------------------------------------

    def _build_microscope_step(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        column = QtWidgets.QVBoxLayout(page)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(8)

        # Manufacturer first. It is the question people can always answer, and it
        # settles both the column tilts and which vendor API has to be installed --
        # neither of which the instrument list alone could decide.
        column.addWidget(_label("Manufacturer", 11, TEXT_COLOR))
        self._manufacturer_cards = {}
        for manufacturer in manufacturers():
            card = ChoiceCard(
                manufacturer.label, manufacturer.summary, MANUFACTURER_ICON
            )
            card.clicked.connect(
                lambda key=manufacturer.key: self._select_manufacturer(key)
            )
            self._manufacturer_cards[manufacturer.key] = card
            column.addWidget(card)

        self._instrument_caption = _label("Instrument", 11, TEXT_COLOR)
        self._instrument_caption.setContentsMargins(0, 8, 0, 0)
        column.addWidget(self._instrument_caption)

        # Every instrument gets a card, and the ones belonging to other manufacturers
        # are hidden rather than rebuilt. Rebuilding the list on every manufacturer
        # click means destroying widgets a signal may still be in the middle of, which
        # is a crash rather than a glitch; hiding is the boring option.
        self._model_cards = {}
        for model in microscope_models():
            card = ChoiceCard(model.label, model.summary, MODEL_ICON)
            card.clicked.connect(lambda key=model.key: self._select_model(key))
            self._model_cards[model.key] = card
            column.addWidget(card)

        column.addWidget(
            _label(
                "Each option starts from a configuration file that ships with the "
                "application, so everything this wizard does not ask about is already "
                "the right answer for that model.",
                10,
                TEXT_MUTED_COLOR,
                wrap=True,
            )
        )
        # What has to be installed for the choice above to be able to connect. Checked
        # on this computer rather than stated in general, because "you will need the
        # vendor package" is not news to someone who already has it, while "it was not
        # found here" is the whole problem stated at the moment it can still be
        # acted on -- rather than at connect time, three steps later.
        self._api_note = _label("", 10, TEXT_MUTED_COLOR, wrap=True)
        column.addWidget(self._api_note)
        column.addStretch()
        self._select_manufacturer(self.choices.manufacturer_key)
        return page

    def _select_manufacturer(self, key: str) -> None:
        """Choose a manufacturer, and with it the instruments on offer.

        Always lands on an instrument: the previous choice if it belongs to this
        manufacturer, otherwise the first one listed. Leaving the instrument unset
        would let Next proceed with a model from the manufacturer just abandoned.
        """
        self.choices.manufacturer_key = key
        for card_key, card in self._manufacturer_cards.items():
            card.set_selected(card_key == key)

        models = wizard.models_for(key)
        offered = {model.key for model in models}
        for card_key, card in self._model_cards.items():
            card.setVisible(card_key in offered)

        if self.choices.model_key not in offered:
            self._select_model(models[0].key)
        else:
            self._select_model(self.choices.model_key)

    def _update_api_note(self) -> None:
        manufacturer = self.choices.manufacturer
        installed = wizard.api_is_installed(manufacturer)
        if installed is None:
            self._api_note.setText(
                "The simulator is built in — there is nothing else to install."
            )
            self._api_note.setStyleSheet(_label_style(10, TEXT_MUTED_COLOR))
            return
        if installed:
            self._api_note.setText(
                f"{wizard.api_label(manufacturer)} is installed on this computer."
            )
            self._api_note.setStyleSheet(_label_style(10, TEXT_MUTED_COLOR))
            return
        # Not fatal, and deliberately not blocking: the configuration this wizard
        # writes is still correct and still worth saving, and the API can be installed
        # afterwards. What it must not do is let the connection fail later with nothing
        # pointing back at this step.
        self._api_note.setText(
            f"{wizard.api_label(manufacturer)} was not found on this computer. "
            f"Connecting to a {manufacturer.label} instrument needs it installed; "
            "setup can still be finished, and the configuration saved, without it."
        )
        self._api_note.setStyleSheet(_label_style(10, WARN_COLOR))

    def _select_model(self, key: str) -> None:
        self.choices.model_key = key
        for card_key, card in self._model_cards.items():
            card.set_selected(card_key == key)
        self._update_api_note()
        if self.choices.stage_is_readonly:
            # Answers to a question this model no longer asks. Left in place they would
            # be written anyway -- and for a compustage, which reaches the other side of
            # the grid by tilting rather than turning round, a reference typed for some
            # other model is exactly the wrong thing to keep.
            self.choices.rotation_reference = None
            self.choices.shuttle_pre_tilt = None
            self._stage_read = None
        self._prefill_stage_from_model()
        if hasattr(self, "_stage_note"):
            self._stage_note.setText("")
        self._update_stage_controls()
        # Guarded because step 1 is built before step 2, and this runs once during
        # construction to select the default.
        if hasattr(self, "_address_edit"):
            self._update_connection_controls()
        self._update_rail()

    def _prefill_stage_from_model(self) -> None:
        """Seed the stage controls from the chosen model's shipped configuration.

        A starting point, not an answer -- the pre-tilt belongs to whichever shuttle is
        fitted and the reference rotation to how this site loads a sample, so the step
        is still asked. Confirming a number is easier than recalling one.
        """
        # Guarded because selecting a model happens while step 1 is being built, which
        # is before step 3 exists.
        if not hasattr(self, "_rotation_spin"):
            return
        values = wizard.shipped_stage_values(self.choices.model)
        self._rotation_spin.setValue(values["rotation_reference"])
        self._pre_tilt_spin.setValue(values["shuttle_pre_tilt"])
        if hasattr(self, "_stage_diagram"):
            # The column tilt the configuration will be written with: the chosen
            # driver's (`build_configuration`), or the diagram's own when it has none.
            for entry in self.choices.manufacturer.devices:
                if entry.get("name") == "ion" and "column_tilt" in entry:
                    self._stage_diagram.set_column_tilt(entry["column_tilt"])

    # -- step 2: computer and connection ------------------------------------

    def _build_connection_step(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        column = QtWidgets.QVBoxLayout(page)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(8)

        self._location_cards = {}
        for location in COMPUTER_LOCATIONS:
            card = ChoiceCard(
                location.label,
                wizard.location_summary(location, self.choices.manufacturer),
                location.icon,
            )
            card.clicked.connect(lambda key=location.key: self._select_location(key))
            self._location_cards[location.key] = card
            column.addWidget(card)

        column.addSpacing(6)
        address_row = QtWidgets.QHBoxLayout()
        address_row.setSpacing(8)
        caption = _label("Microscope address", 11, TEXT_COLOR)
        caption.setFixedWidth(140)
        self._address_edit = QtWidgets.QLineEdit()
        self._address_edit.setFixedWidth(200)
        self.button_test = QtWidgets.QPushButton("Test Connection")
        self.button_test.setStyleSheet(stylesheets.SECONDARY_BUTTON_STYLESHEET)
        self.button_test.clicked.connect(self._on_test_connection)
        address_row.addWidget(caption)
        address_row.addWidget(self._address_edit)
        address_row.addWidget(self.button_test)
        address_row.addStretch()
        column.addLayout(address_row)

        self._address_hint = _label("", 10, TEXT_MUTED_COLOR, wrap=True)
        self._address_hint.setContentsMargins(148, 0, 0, 0)
        column.addWidget(self._address_hint)

        # Only for a driver whose vendor library lives in a folder of its own.
        self._library_box = QtWidgets.QWidget()
        library_column = QtWidgets.QVBoxLayout(self._library_box)
        library_column.setContentsMargins(0, 6, 0, 0)
        library_column.setSpacing(3)
        library_row = QtWidgets.QHBoxLayout()
        library_row.setSpacing(8)
        self._library_caption = _label("", 11, TEXT_COLOR)
        self._library_caption.setFixedWidth(140)
        self._library_edit = LibraryFolderEdit()
        self._library_edit.textChanged.connect(self._on_library_folder_changed)
        library_row.addWidget(self._library_caption)
        library_row.addWidget(self._library_edit, 1)
        library_column.addLayout(library_row)
        self._library_hint = _label("", 10, TEXT_MUTED_COLOR, wrap=True)
        self._library_hint.setContentsMargins(148, 0, 0, 0)
        library_column.addWidget(self._library_hint)
        column.addWidget(self._library_box)

        self._connection_status = StatusCard()
        self._connection_status.setVisible(False)
        column.addWidget(self._connection_status)
        column.addStretch()

        self._select_location(self.choices.location_key)
        return page

    def _select_location(self, key: str) -> None:
        self.choices.location_key = key
        for card_key, card in self._location_cards.items():
            card.set_selected(card_key == key)
        self._update_connection_controls()

    def _update_connection_controls(self) -> None:
        """Show the connection step as asking, or as already answered.

        The simulator answers it: there is no address to reach and nothing to test.
        The cards and the field stay on screen, disabled, for the same reason the
        compustage's stage step does -- an answered question reads as an answer, an
        absent one reads as an omission.
        """
        simulated = self.choices.is_simulator
        manufacturer = self.choices.manufacturer
        for key, card in self._location_cards.items():
            card.setEnabled(not simulated)
            # The chosen driver's control software only, rather than every driver's,
            # which would name software the reader does not have.
            card.set_summary(
                wizard.location_summary(wizard.get_location(key), manufacturer)
            )

        self._address_edit.setText(
            "" if simulated else wizard.default_address(self.choices.location_key)
        )
        self._address_edit.setEnabled(not simulated)
        self._address_edit.setPlaceholderText(
            "no address to reach" if simulated else ""
        )
        self._address_hint.setText(
            ""
            if simulated
            else "Prefilled from the choice above. On the microscope PC itself this "
            "would be localhost."
        )
        self.button_test.setEnabled(not simulated and self._external_microscope is None)
        self._update_library_controls()

        if simulated:
            self._connection_status.show_status(
                "mdi:cloud-off-outline",
                TEXT_MUTED_COLOR,
                "Simulator",
                "Nothing to reach. You chose the simulator, so this step has no "
                "address to collect and no connection to prove.",
            )
        elif self._external_microscope is not None:
            # Defensively read: this paints a status card from a slot, where an
            # AttributeError is a process abort rather than a missing sentence.
            system = getattr(self._external_microscope, "system", None)
            info = getattr(system, "info", None)
            named = (
                f" to {info.manufacturer}-{info.model} at {info.ip_address}"
                if info is not None
                else ""
            )
            detail = (
                f"Using the connection the application already has{named}. "
                "A second connection is not opened from here."
            )
            self._connection_status.show_status(
                "mdi:check-circle", OK_GREEN, "Already connected", detail
            )
        else:
            self._connection_status.setVisible(False)
        self._update_rail()

    def _update_library_controls(self) -> None:
        """Ask for the vendor library's folder, prefilled with where this PC has it."""
        library = self.choices.manufacturer.library
        self._library_box.setVisible(library is not None)
        if library is None:
            return
        self._library_caption.setText(library.label[:1].upper() + library.label[1:])
        self._library_edit.library = library
        found = wizard.library_status(self.choices.manufacturer)
        self._library_edit.setText(found.folder or "")
        self._show_library_status()

    def _on_library_folder_changed(self, text: str) -> None:
        self.choices.library_folder = text.strip()
        self._show_library_status()

    def _show_library_status(self) -> None:
        library = self.choices.manufacturer.library
        if library is None:
            return
        folder = self.choices.library_folder
        if not folder:
            self._library_hint.setText(
                f"Not found on this computer. Choose the folder that contains the "
                f"{library.label}, or press Find."
            )
            self._library_hint.setStyleSheet(_label_style(10, WARN_COLOR))
            return
        found = wizard.library_status(self.choices.manufacturer, folder)
        if found.ok:
            version = f", version {found.version}" if found.version else ""
            self._library_hint.setText(f"Found the {library.label}{version}.")
            self._library_hint.setStyleSheet(_label_style(10, OK_GREEN))
        else:
            self._library_hint.setText(
                f"This folder doesn't contain the {library.label}."
            )
            self._library_hint.setStyleSheet(_label_style(10, WARN_COLOR))

    def _on_test_connection(self) -> None:
        """Open a connection with the answers so far, off the GUI thread."""
        if self._worker is not None and self._worker.is_alive():
            return
        self._disconnect_own()

        self.choices.address = self._address_edit.text().strip()
        # The driver reads its library folder from this PC's preferences at connect.
        wizard.save_library_folder(self.choices)
        self.button_test.setEnabled(False)
        self._connection_status.show_status(
            "mdi:progress-clock",
            PRIMARY_COLOR,
            "Connecting…",
            f"Reaching {self.choices.address or 'the instrument'}.",
        )

        # The manufacturer is always known now -- it was the first question -- so the
        # test connects as what the configuration will say, rather than as whatever the
        # shipped starting file happened to name.
        self._worker = FunctionWorker(
            self._connect, self.choices.manufacturer.config_value
        )
        self._worker.returned.connect(self._on_connected)
        self._worker.errored.connect(self._on_connect_failed)
        self._worker.start()

    def _connect(self, manufacturer: Optional[str]):
        from fibsem import utils

        # setup_logging=False: this runs inside a session that already configured its
        # logging, and setup_session would otherwise reconfigure the root handlers
        # underneath the running application.
        microscope, _ = utils.setup_session(
            config_path=self.choices.model.path,
            ip_address=self.choices.address,
            manufacturer=manufacturer,
            setup_logging=False,
        )
        return microscope

    def _on_connected(self, microscope) -> None:
        if self._closed:
            # Closed while the connection was still opening. Touching a widget here
            # would raise inside a slot, which PyQt5 turns into a process abort
            # -- and the client would leak with nothing left to close it.
            try:
                microscope.disconnect()
            except Exception as e:  # pragma: no cover - defensive
                logger.warning(f"Could not close a late wizard connection: {e}")
            return
        self._microscope = microscope
        info = microscope.system.info
        self._connection_status.show_status(
            "mdi:check-circle",
            OK_GREEN,
            "Connected",
            f"{info.manufacturer} {info.model} at {info.ip_address}. "
            "The stage settings can now be read from the instrument.",
        )
        self.button_test.setEnabled(True)
        self._update_stage_controls()
        self._update_rail()

    def _on_connect_failed(self, error) -> None:
        if self._closed:
            return
        self._connection_status.show_status(
            "mdi:alert-circle",
            FAIL_RED,
            "Could not connect",
            f"No response from {self.choices.address or 'the instrument'}: {error}. "
            "You can carry on and finish setup, but the stage settings will have to "
            "be entered by hand.",
        )
        self.button_test.setEnabled(True)
        self._update_stage_controls()

    # -- step 3: stage ------------------------------------------------------

    def _build_stage_step(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        column = QtWidgets.QVBoxLayout(page)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(12)

        read = _panel()
        read_layout = QtWidgets.QVBoxLayout(read)
        read_layout.setContentsMargins(14, 12, 14, 12)
        read_layout.setSpacing(8)
        read_layout.addWidget(
            _label("Reference rotation", 12, TEXT_STRONG_COLOR, bold=True)
        )
        # Held, because the page explains itself differently when it is not asking.
        self._rotation_blurb = _label("", 10, TEXT_MUTED_COLOR, wrap=True)
        read_layout.addWidget(self._rotation_blurb)
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(8)
        self.button_read_stage = QtWidgets.QPushButton("Read Current Stage Position")
        self.button_read_stage.setStyleSheet(stylesheets.SECONDARY_BUTTON_STYLESHEET)
        self.button_read_stage.clicked.connect(self._on_read_stage)
        self._rotation_spin = QtWidgets.QDoubleSpinBox()
        configure_spinbox(
            self._rotation_spin, StageSystemSettings.params["rotation_reference"]
        )
        self._rotation_spin.setFixedWidth(110)
        row.addWidget(self.button_read_stage)
        row.addWidget(self._rotation_spin)
        row.addStretch()
        read_layout.addLayout(row)
        self._stage_note = _label("", 10, TEXT_MUTED_COLOR, wrap=True)
        read_layout.addWidget(self._stage_note)
        # Its own label rather than sharing ``_stage_note``, which carries transient
        # results -- a read, an error, a prompt to connect. This one is a standing
        # caution about the frame the numbers are in, and it must not be cleared by
        # the next thing that happens to have something to say.
        self._coordinate_note = _label("", 10, WARN_COLOR, wrap=True)
        read_layout.addWidget(self._coordinate_note)
        column.addWidget(read)

        tilt = _panel()
        tilt_layout = QtWidgets.QVBoxLayout(tilt)
        tilt_layout.setContentsMargins(14, 12, 14, 12)
        tilt_layout.setSpacing(8)
        tilt_layout.addWidget(
            _label("Shuttle pre-tilt", 12, TEXT_STRONG_COLOR, bold=True)
        )
        self._pre_tilt_blurb = _label("", 10, TEXT_MUTED_COLOR, wrap=True)
        tilt_layout.addWidget(self._pre_tilt_blurb)
        self._pre_tilt_spin = QtWidgets.QDoubleSpinBox()
        configure_spinbox(self._pre_tilt_spin, SampleHolder.params["pre_tilt"])
        self._pre_tilt_spin.setFixedWidth(110)
        self._pre_tilt_spin.valueChanged.connect(self._on_pre_tilt_changed)
        tilt_row = QtWidgets.QHBoxLayout()
        tilt_row.addWidget(self._pre_tilt_spin)
        tilt_row.addStretch()
        tilt_layout.addLayout(tilt_row)
        column.addWidget(tilt)

        # Its own panel rather than inside one: it paints its background and border.
        self._stage_diagram = StageDiagram(self._pre_tilt_spin.value())
        column.addWidget(self._stage_diagram)
        self._prefill_stage_from_model()
        column.addStretch()
        return page

    def _on_pre_tilt_changed(self, value: float) -> None:
        self._stage_diagram.set_pre_tilt(value)

    def _on_read_stage(self) -> None:
        microscope = self._active_microscope()
        if microscope is None:
            return
        try:
            position = microscope.stage.position.get_value()
        except Exception as e:
            logger.warning(f"Could not read the stage position: {e}")
            self._stage_note.setText(f"Could not read the stage position: {e}")
            return
        rotation = float(np.degrees(position.r))
        tilt = float(np.degrees(position.t))
        self._rotation_spin.setValue(rotation)
        # The diagram was drawing a flat stage until now, which is right while nothing
        # has been read and wrong the moment something has.
        self._stage_diagram.set_stage_tilt(tilt)
        self._stage_read = f"read from the stage at tilt {tilt:.2f}°"
        self._stage_note.setText(
            f"Read {rotation:.2f}° rotation, with the stage tilted {tilt:.2f}°."
        )

    def _update_stage_controls(self) -> None:
        if not hasattr(self, "button_read_stage"):
            return

        # The compustage answers this step, so it is shown and explained rather than
        # asked. Disabled rather than hidden: an empty page says nothing, while a
        # filled-in one that cannot be edited says the answer is already known.
        editable = self.choices.stage_is_editable
        self._rotation_spin.setEnabled(editable)
        self._pre_tilt_spin.setEnabled(editable)
        # Empty for any instrument the caution would not be true of: the note is the
        # model's own (`SetupModel.stage_note`).
        self._coordinate_note.setText(self.choices.stage_coordinate_note)
        if not editable:
            self.button_read_stage.setEnabled(False)
            self._rotation_blurb.setText(
                f"The {self.choices.model.label} stage reaches the other side of the "
                "sample by tilting rather than rotating, so there is no "
                "reference rotation to measure. It comes from the configuration."
            )
            self._pre_tilt_blurb.setText(
                "Nothing to enter: this instrument has no pre-tilted shuttle, which is "
                "why the holder below is flat and the sample already sits square to "
                "the electron beam."
            )
            self._stage_note.setText("")
            return

        self._rotation_blurb.setText(
            "Put the stage in the SEM orientation — sample flat, square to the electron "
            "beam — then read it. That rotation becomes the reference every orientation "
            "is measured from; MILLING shares it, and FIB is a half turn from it. The "
            "wizard reads the stage; it never moves it. The value below starts from the "
            "configuration you chose — confirm it rather than assume it, since it "
            "depends on how a sample is loaded here."
        )
        self._pre_tilt_blurb.setText(
            "The fixed tilt built into the shuttle or holder. Entered rather than read: "
            "the stage cannot tell the difference between its own tilt and the "
            "shuttle's. Prefilled from the configuration you chose, but it belongs to "
            "whichever shuttle is actually fitted. It is also the stage tilt of the SEM "
            "orientation, which is what the diagram below shows."
        )

        connected = self._active_microscope() is not None
        self.button_read_stage.setEnabled(connected)
        if not connected and not self._stage_note.text():
            self._stage_note.setText(
                "Not connected, so the stage cannot be read. Enter the rotation by "
                "hand, or go back and test the connection."
            )

    # -- step 4: other devices ----------------------------------------------

    def _build_devices_step(self) -> QtWidgets.QWidget:
        """A checkbox per device an installed plugin offers, with its keys and its
        usual role. Only shown when there is one (see ``_is_skipped``)."""
        page = QtWidgets.QWidget()
        column = QtWidgets.QVBoxLayout(page)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(12)
        self._offered_devices = wizard.offered_devices()
        # by OfferedDevice.key: (its checkbox, its key editors, its role checkbox)
        self._device_rows: Dict[
            str,
            Tuple[QtWidgets.QCheckBox, Dict[str, QtWidgets.QWidget], Any],
        ] = {}
        for offered in self._offered_devices:
            setup = offered.setup
            panel = _panel()
            inner = QtWidgets.QVBoxLayout(panel)
            inner.setContentsMargins(14, 12, 14, 12)
            inner.setSpacing(6)
            check = QtWidgets.QCheckBox(f"{setup.label}  ({offered.driver})")
            check.setStyleSheet(
                f"background: transparent; color: {TEXT_STRONG_COLOR}; font-size: 12px;"
            )
            inner.addWidget(check)
            inner.addWidget(_label(setup.summary, 10, TEXT_MUTED_COLOR, wrap=True))

            body = QtWidgets.QWidget()
            # by name, so the key editors keep their own backgrounds
            body.setObjectName("deviceKeys")
            body.setStyleSheet("QWidget#deviceKeys { background: transparent; }")
            form = QtWidgets.QFormLayout(body)
            form.setContentsMargins(22, 4, 0, 0)
            editors: Dict[str, QtWidgets.QWidget] = {}
            for key in setup.keys:
                editor = _key_editor(key.default)
                editor.setToolTip(key.doc)
                if not isinstance(editor, QtWidgets.QCheckBox):
                    editor.setFixedWidth(200)
                form.addRow(_label(key.label or key.name, 11, TEXT_COLOR), editor)
                editors[key.name] = editor
            role_check = None
            if setup.role:
                holder, role = setup.role
                role_check = QtWidgets.QCheckBox(f"Use it as the {role} of {holder}")
                role_check.setChecked(True)
                role_check.setStyleSheet(
                    f"background: transparent; color: {TEXT_COLOR}; font-size: 11px;"
                )
                form.addRow(role_check)
            body.setVisible(False)
            check.toggled.connect(body.setVisible)
            inner.addWidget(body)
            column.addWidget(panel)
            self._device_rows[offered.key] = (check, editors, role_check)
        column.addStretch()
        return page

    def _read_devices_step(self) -> None:
        chosen: Dict[str, DeviceChoice] = {}
        for key, (check, editors, role_check) in self._device_rows.items():
            if not check.isChecked():
                continue
            chosen[key] = DeviceChoice(
                values={name: _read_key(editor) for name, editor in editors.items()},
                bind_role=role_check is None or role_check.isChecked(),
            )
        self.choices.devices = chosen

    # -- step 5: folders ----------------------------------------------------

    def _build_folders_step(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        column = QtWidgets.QVBoxLayout(page)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(16)

        preferences = cfg.load_user_preferences()

        # First, because it is the one directory this wizard actually writes to, and
        # named, so "Experiments" is not answered for both.
        self._configuration_dir = QDirectoryLineEdit()
        self._configuration_dir.setText(cfg.CONFIG_PATH)
        self._configuration_dir.textChanged.connect(self._on_configuration_dir_changed)
        column.addLayout(
            self._directory_row(
                "Configuration",
                self._configuration_dir,
                "Where this configuration file is saved. The default is inside the "
                "installed package, so an upgrade replaces it — point it elsewhere to "
                "keep it.",
            )
        )

        self._experiment_dir = QDirectoryLineEdit()
        self._experiment_dir.setText(
            preferences.shared.default_experiment_directory or os.path.expanduser("~")
        )
        column.addLayout(
            self._directory_row(
                "Experiments",
                self._experiment_dir,
                "Somewhere else entirely: where a new experiment is created unless you "
                "say otherwise. Experiments hold data, and there will be many of them.",
            )
        )

        self._protocol_file = QFileLineEdit()
        self._protocol_file.setText(preferences.shared.default_protocol_path)
        column.addLayout(
            self._directory_row(
                "Default protocol",
                self._protocol_file,
                "Optional. The protocol a new experiment starts from.",
            )
        )
        column.addStretch()
        return page

    def _on_configuration_dir_changed(self, text: str) -> None:
        """Kept live so the review screen's path is never stale."""
        self.choices.configuration_directory = text.strip()

    @staticmethod
    def _directory_row(caption: str, editor: QtWidgets.QWidget, hint: str):
        outer = QtWidgets.QVBoxLayout()
        outer.setSpacing(3)
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(8)
        label = _label(caption, 11, TEXT_COLOR)
        label.setFixedWidth(140)
        row.addWidget(label)
        row.addWidget(editor, 1)
        outer.addLayout(row)
        hint_label = _label(hint, 10, TEXT_MUTED_COLOR, wrap=True)
        hint_label.setContentsMargins(148, 0, 0, 0)
        outer.addWidget(hint_label)
        return outer

    # -- step 6: review -----------------------------------------------------

    def _build_review_step(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        column = QtWidgets.QVBoxLayout(page)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(14)

        name_row = QtWidgets.QVBoxLayout()
        name_row.setSpacing(3)
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(8)
        caption = _label("Configuration name", 11, TEXT_COLOR)
        caption.setFixedWidth(140)
        self._name_edit = QtWidgets.QLineEdit()
        self._name_edit.setPlaceholderText("e.g. FIB-SEM, bay 2")
        self._name_edit.textChanged.connect(self._update_review)
        row.addWidget(caption)
        row.addWidget(self._name_edit, 1)
        name_row.addLayout(row)
        self._filename_hint = _label("", 10, TEXT_MUTED_COLOR, wrap=True)
        self._filename_hint.setContentsMargins(148, 0, 0, 0)
        name_row.addWidget(self._filename_hint)
        column.addLayout(name_row)

        self._default_check = QtWidgets.QCheckBox("Set as the default configuration")
        self._default_check.setStyleSheet(
            f"background: transparent; color: {TEXT_COLOR}; font-size: 11px;"
        )
        self._default_check.setChecked(True)
        self._default_check.setToolTip(
            "Selected automatically the next time the application starts."
        )
        column.addWidget(self._default_check)

        self._summary_panel = _panel()
        self._summary_layout = QtWidgets.QVBoxLayout(self._summary_panel)
        self._summary_layout.setContentsMargins(14, 12, 14, 12)
        self._summary_layout.setSpacing(6)
        column.addWidget(self._summary_panel)

        column.addWidget(
            _label(
                "Not set up here: the beam and imaging defaults, and sample holder slot "
                "positions. Both use the values shipped with the configuration and stay "
                "editable afterwards.",
                10,
                TEXT_MUTED_COLOR,
                wrap=True,
            )
        )
        column.addStretch()
        return page

    def _update_review(self) -> None:
        """Rebuild the summary from what would actually be written."""
        self.choices.name = self._name_edit.text().strip()
        # The whole path, since the folder is now a question rather than a constant.
        # A wizard whose entire output is one file should say where that file goes.
        self._filename_hint.setText(
            "Saved as "
            + os.path.join(
                self.choices.resolved_configuration_directory,
                f"{wizard.configuration_slug(self.choices.name)}.yaml",
            )
            + ", and listed on the connection tab under this name."
        )

        while self._summary_layout.count():
            item = self._summary_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

        try:
            config = wizard.build_configuration(self.choices)
        except Exception as e:  # pragma: no cover - unreadable shipped file
            logger.warning(f"Could not build the configuration summary: {e}")
            self._summary_layout.addWidget(
                _label(
                    f"Could not read the base configuration: {e}",
                    11,
                    FAIL_RED,
                    wrap=True,
                )
            )
            return

        info = config.get("info", {})
        from fibsem import utils

        stage = utils.configuration_device(config, "stage")
        calibration = config.get("calibration") or {}
        # "from the shipped configuration" is said rather than left implicit: a value
        # nobody typed still ends up in the file, and it should be visible that it was
        # chosen for them rather than by them.
        from_file = (
            " (from the shipped configuration)"
            if self.choices.stage_is_readonly
            else ""
        )
        rows = [
            # Read back from the built configuration rather than from the card that was
            # clicked: this screen's job is to show what is about to be written, which is
            # the driver's registry name.
            ("Manufacturer", info.get("manufacturer", "")),
            ("Microscope", self.choices.model.label),
            (
                "Computer",
                "not applicable"
                if self.choices.is_simulator
                else self.choices.location.label,
            ),
            (
                "Address",
                info.get("ip_address") or "none — running against the simulator",
            ),
            (
                "Reference rotation",
                f"{float(stage.get('rotation_reference', 0)):.2f}°"
                + (
                    f" ({self._stage_read})"
                    if self._stage_read and self.choices.stage_is_editable
                    else from_file
                ),
            ),
            (
                "Shuttle pre-tilt",
                f"{float(calibration.get('shuttle_pre_tilt', 0)):.1f}°{from_file}",
            ),
            ("Configuration folder", self.choices.resolved_configuration_directory),
            ("Experiments folder", self.choices.experiment_directory or "not set"),
        ]
        if self.choices.stage_is_editable:
            # Only shown when the wizard derived it. It is the rotation the other side
            # of the sample is reached at, and someone who typed 250° should see that
            # this became 70° rather than discover it from a stage that turned the
            # wrong way. Computed here rather than read back from `stage`, which no
            # longer carries it -- and only reachable for an editable stage,
            # i.e. one that rotates, so the modulo is the whole of the derivation.
            reference = float(stage.get("rotation_reference", 0))
            rows.insert(
                5,
                (
                    "Rotated 180°",
                    f"{(reference + 180) % 360:.2f}° (derived)",
                ),
            )
        if self.choices.protocol_path:
            rows.append(("Default protocol", self.choices.protocol_path))
        rows += wizard.chosen_device_rows(self.choices)

        for caption, value in rows:
            row = QtWidgets.QHBoxLayout()
            label = _label(caption, 10, TEXT_MUTED_COLOR)
            label.setFixedWidth(150)
            row.addWidget(label)
            row.addWidget(_label(value, 11, TEXT_COLOR, wrap=True), 1)
            container = QtWidgets.QWidget()
            container.setStyleSheet("background: transparent;")
            container.setLayout(row)
            row.setContentsMargins(0, 0, 0, 0)
            self._summary_layout.addWidget(container)

    # -- navigation ---------------------------------------------------------

    def _is_skipped(self, index: int) -> bool:
        """Only the other-devices step, when no installed plugin offers a device: a
        step with nothing on it.

        Every other step is shown, answered or not: the compustage's stage step is
        shown read-only instead, so the diagram can say why there is nothing to enter.
        """
        return index == STEP_DEVICES and not getattr(self, "_offered_devices", ())

    def _update_rail(self) -> None:
        shown = [i for i in range(len(self._rail_rows)) if not self._is_skipped(i)]
        for index, row in enumerate(self._rail_rows):
            if index in shown:
                row.set_number(shown.index(index) + 1)
            # The note travels with the step whatever state it is in, because it says
            # something about the step rather than about where you are in the wizard.
            note = ""
            if index == STEP_STAGE and self.choices.stage_is_readonly:
                note = "set by the configuration"
            elif index == STEP_CONNECTION and self.choices.is_simulator:
                note = "nothing to reach"
            # Only what is behind you can be clicked. A step you have not reached has
            # nothing to go back to.
            row.set_navigable(index < self._index)
            row.setVisible(not self._is_skipped(index))
            if self._is_skipped(index):
                row.set_state("skipped", note)
            elif index == self._index:
                row.set_state("current", note)
            elif index < self._index:
                row.set_state("done", note)
            else:
                row.set_state("pending", note)

    def _show_step(self, index: int) -> None:
        self._index = index
        self._stack.setCurrentIndex(index)
        self._title_label.setText(STEP_TITLES[index])
        self._subtitle_label.setText(STEP_SUBTITLES[index])
        self.button_back.setEnabled(index > STEP_MICROSCOPE)
        is_last = index == STEP_REVIEW
        self.button_next.setText("Save && Finish" if is_last else "Next")
        if index == STEP_STAGE:
            self._update_stage_controls()
        if is_last:
            self._update_review()
        self._update_rail()

    def _next_index(self, start: int, step: int) -> int:
        index = start + step
        while 0 <= index < len(STEP_TITLES) and self._is_skipped(index):
            index += step
        return index

    def _on_back(self) -> None:
        index = self._next_index(self._index, -1)
        if index >= STEP_MICROSCOPE:
            self._show_step(index)

    def _go_back_to_step(self, index: int) -> None:
        """Jump straight to an earlier step from the rail.

        Backwards only, and guarded here rather than trusted from the caller: the rail
        row that emitted this is only navigable while it is behind the current step,
        but the two are updated from different places and a forward jump would skip
        the steps in between.

        Deliberately does not read the current step's controls, matching Back. Widgets
        keep what was typed, so nothing is lost -- the value simply is not written into
        ``choices`` until the step is left forwards.
        """
        if index < STEP_MICROSCOPE or index >= self._index:
            return
        self._show_step(index)

    def _on_next(self) -> None:
        self._read_current_step()
        if self._index == STEP_REVIEW:
            self._save()
            return
        index = self._next_index(self._index, +1)
        if index < len(STEP_TITLES):
            self._show_step(index)

    def _read_current_step(self) -> None:
        """Pull the current step's controls into ``choices``.

        On leaving rather than on every keystroke: the review step is built from
        ``choices``, so it only has to be right at the moment it is read.
        """
        if self._index == STEP_CONNECTION:
            # The simulator has no address, and the field is disabled rather than
            # cleared-and-enabled, so read it only when the step actually asked.
            self.choices.address = (
                self._address_edit.text().strip()
                if self.choices.connection_is_editable
                else ""
            )
        elif self._index == STEP_STAGE and self.choices.stage_is_editable:
            # Only when the step asked. Reading the disabled controls back would turn
            # "the wizard did not ask" into "the user answered 0", and the derivation
            # that then runs hands the compustage a 180-degree rotation it does not
            # have -- the shipped pair is 0 *and* 0.
            self.choices.rotation_reference = self._rotation_spin.value()
            self.choices.shuttle_pre_tilt = self._pre_tilt_spin.value()
        elif self._index == STEP_DEVICES:
            self._read_devices_step()
        elif self._index == STEP_FOLDERS:
            self.choices.configuration_directory = (
                self._configuration_dir.text().strip()
            )
            self.choices.experiment_directory = self._experiment_dir.text().strip()
            self.choices.protocol_path = self._protocol_file.text().strip()
        elif self._index == STEP_REVIEW:
            self.choices.name = self._name_edit.text().strip()
            self.choices.set_as_default = self._default_check.isChecked()

    # -- finishing ----------------------------------------------------------

    def _save(self) -> None:
        if not self.choices.name:
            QtWidgets.QMessageBox.warning(
                self,
                "Name the configuration",
                "Give the configuration a name. It is what the connection tab lists, "
                "and what the file is named after.",
            )
            self._name_edit.setFocus()
            return

        try:
            result = wizard.apply_setup(self.choices)
        except Exception as e:
            logger.error(f"Guided setup could not save the configuration: {e}")
            QtWidgets.QMessageBox.critical(
                self,
                "Could not save the configuration",
                f"{e}\n\nNothing was changed. Go back and adjust the answers, or "
                f"cancel and configure the microscope by hand.",
            )
            return

        message = f"Saved {result.configuration_name} to {result.path}." + (
            "\n\nIt is now the default configuration." if result.is_default else ""
        )
        if result.warnings:
            message += "\n\n" + "\n".join(result.warnings)
        QtWidgets.QMessageBox.information(self, "Setup complete", message)

        self.configuration_saved.emit(result.configuration_name)
        self.accept()

    # -- lifecycle ----------------------------------------------------------

    def _active_microscope(self):
        """Whichever connection is available for reading the stage."""
        return self._microscope or self._external_microscope

    def _disconnect_own(self) -> None:
        """Close the connection this dialog opened, and only that one."""
        if self._microscope is None:
            return
        try:
            self._microscope.disconnect()
        except Exception as e:  # pragma: no cover - defensive
            logger.warning(f"Could not close the wizard's connection: {e}")
        self._microscope = None

    def done(self, result: int) -> None:  # noqa: D102 - Qt override
        # Both Accept and Reject land here, which is the point: a wizard that leaves a
        # client open on finish is the same leak as one that leaves it open on cancel.
        self._closed = True
        self._disconnect_own()
        super().done(result)


def open_guided_setup(parent=None, microscope=None) -> Optional[str]:
    """Run the wizard modally; return the saved configuration name, or None."""
    dialog = GuidedSetupDialog(parent=parent, microscope=microscope)
    saved: List[str] = []
    dialog.configuration_saved.connect(saved.append)
    dialog.exec()
    return saved[0] if saved else None


def main():  # pragma: no cover - manual harness
    """Standalone harness, in the dark palette the dialog is painted for."""
    import sys

    app = QtWidgets.QApplication(sys.argv)
    app.setStyleSheet(stylesheets.NAPARI_STYLE)
    print(open_guided_setup())
    sys.exit(0)


if __name__ == "__main__":  # pragma: no cover
    main()
