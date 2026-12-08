"""Where an offset FM is from the beams and the orientation it images in.

The ``fm`` entry's ``offset`` (x, y) and its FM orientation (r, t), in the
configuration window, with the rest of the entry shown read-only beside them and
where each value comes from. Typing is the gateway's FM page's (Edit opens it):
here the boxes are filled only by Read from odemis or Use stage pose, and the
window's Save writes them through the same save as that page
(`fibsem.gateway.configuration_fm`). Used from the next connect: the session's
stage keeps the place and orientation it was built with until then.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from qtpy.QtCore import Signal
from qtpy.QtWidgets import QFormLayout, QLabel, QPushButton, QWidget

from fibsem.gateway import configuration_fm
from fibsem.gateway.launch import open_page
from fibsem.ui import notification_service, stylesheets
from fibsem.ui.widgets.custom_widgets import ValueSpinBox

logger = logging.getLogger(__name__)


class FMPlacementForm(QWidget):
    """The FM's offset and pose; ``changed`` fires on every edit."""

    changed = Signal()

    def __init__(self, microscope, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.microscope = microscope
        device = microscope.system.stage.devices["FM"]
        fib = microscope.stage_movement.orientation("FIB")

        self.offset_x = ValueSpinBox("mm", -100.0, 100.0, 0.01, 4)
        self.offset_y = ValueSpinBox("mm", -100.0, 100.0, 0.01, 4)
        typed = " Typed on the gateway's FM page (Edit)."
        self.offset_x.setToolTip("From the beams, along x (odemis CALIB dx)." + typed)
        self.offset_y.setToolTip("From the beams, along y (odemis CALIB dy)." + typed)
        self.pose_r = ValueSpinBox("°", -360.0, 360.0, 0.1, 2)
        self.pose_t = ValueSpinBox("°", -90.0, 90.0, 0.1, 2)
        for box in (self.offset_x, self.offset_y, self.pose_r, self.pose_t):
            box.setReadOnly(True)
        self._fib_pose = (
            round(float(np.degrees(fib.r)), 2),
            round(float(np.degrees(fib.t)), 2),
        )
        self.button_stage_pose = QPushButton("Use stage pose")
        self.button_stage_pose.setStyleSheet(stylesheets.SECONDARY_BUTTON_STYLESHEET)
        self.button_stage_pose.setToolTip("Take r and t from the stage's position now.")
        source = microscope.fm_placement_source
        self.button_vendor = QPushButton(f"Read from {source}") if source else None
        if self.button_vendor is not None:
            self.button_vendor.setStyleSheet(stylesheets.SECONDARY_BUTTON_STYLESHEET)
            self.button_vendor.setToolTip(
                f"Fill the offset and pose from {source}'s calibration and FM position."
            )

        self.offset_x.setValue((device.offset.x or 0.0) * 1e3)
        self.offset_y.setValue((device.offset.y or 0.0) * 1e3)
        pose = device.pose
        self.pose_r.setValue(
            float(np.degrees(fib.r if pose is None or pose.r is None else pose.r))
        )
        self.pose_t.setValue(
            float(np.degrees(fib.t if pose is None or pose.t is None else pose.t))
        )
        self._saved = self.values()

        form = QFormLayout(self)
        form.setContentsMargins(8, 6, 8, 6)
        form.addRow("Offset x", self.offset_x)
        form.addRow("Offset y", self.offset_y)
        form.addRow("Rotation", self.pose_r)
        form.addRow("Tilt", self.pose_t)
        form.addRow("", self.button_stage_pose)
        if self.button_vendor is not None:
            form.addRow("", self.button_vendor)
            self.button_vendor.clicked.connect(self.read_from_vendor)
        self.summary: Dict[str, QLabel] = {}
        for key, label in SUMMARY:
            self.summary[key] = QLabel()
            self.summary[key].setWordWrap(True)
            form.addRow(label, self.summary[key])
        self.button_edit = QPushButton("Edit on the gateway page")
        self.button_edit.setStyleSheet(stylesheets.SECONDARY_BUTTON_STYLESHEET)
        self.button_edit.setToolTip(
            "Opens the gateway's page: Edit configurations, then Fluorescence "
            "microscope. Saved there, used from the next connect."
        )
        self.button_edit.clicked.connect(lambda: open_page("gateway"))
        form.addRow("", self.button_edit)
        self.show_summary()

        for box in (self.offset_x, self.offset_y, self.pose_r, self.pose_t):
            box.valueChanged.connect(self.changed)
        self.button_stage_pose.clicked.connect(self.use_stage_pose)

    def _path(self) -> Optional[Path]:
        path = getattr(self.microscope, "configuration_path", None)
        return Path(path) if path else None

    def show_summary(self) -> None:
        """The rest of the fm entry, from the file, with where each value comes from."""
        path = self._path()
        found = configuration_fm.read(path) if path and path.exists() else None
        for key, label in self.summary.items():
            label.setText(_summary(found, key) if found else "not in a file")

    def values(self) -> Tuple[Tuple[float, float], Optional[Tuple[float, float]]]:
        """((x, y) in metres, (r, t) in degrees, or None while the pose is FIB's)."""
        offset = (self.offset_x.value() * 1e-3, self.offset_y.value() * 1e-3)
        pose = (round(self.pose_r.value(), 2), round(self.pose_t.value(), 2))
        return offset, None if pose == self._fib_pose else pose

    def is_modified(self) -> bool:
        return self.values() != self._saved

    def use_stage_pose(self) -> None:
        position = self.microscope.stage.position.get_value()
        self.pose_r.setValue(float(np.degrees(position.r)) % 360.0)
        self.pose_t.setValue(float(np.degrees(position.t)))

    def read_from_vendor(self) -> None:
        """Fill what the vendor software states; Save writes it."""
        source = self.microscope.fm_placement_source
        try:
            offset, pose = self.microscope.vendor_fm_placement()
        except Exception as e:
            logger.error(f"Could not read the FM's place from {source}: {e}")
            notification_service.show_toast(
                f"Could not read the FM's place from {source}: {e}", "error"
            )
            return
        if offset is not None:
            self.offset_x.setValue(offset[0] * 1e3)
            self.offset_y.setValue(offset[1] * 1e3)
        if pose is not None:
            self.pose_r.setValue(pose[0])
            self.pose_t.setValue(pose[1])
        if offset is None or pose is None:
            missing = " and ".join(
                name
                for name, value in (("offset", offset), ("pose", pose))
                if value is None
            )
            notification_service.show_toast(
                f"{source} states no FM {missing}.", "warning"
            )

    def save_to_configuration(self) -> bool:
        """Write the FM's place and orientation into the configuration file, through
        the gateway's FM page's save. Returns whether it was saved."""
        path = self._path()
        if path is None:
            notification_service.show_toast(
                "This session was not started from a configuration file, so there is "
                "nowhere to save the FM's place.",
                "warning",
            )
            return False
        offset, pose = self.values()
        try:
            found = configuration_fm.read(path) or {"values": {}}
            listed: List[Any] = list(found["values"].get("orientations") or [])
            first: Any = (
                "FIB" if pose is None else {"name": "FM", "r": pose[0], "t": pose[1]}
            )
            configuration_fm.save(
                path,
                {
                    "offset": {"x": offset[0], "y": offset[1]},
                    "orientations": [first, *listed[1:]],
                },
            )
        except Exception as e:
            logger.error(f"Could not save the FM's place: {e}")
            notification_service.show_toast(
                f"Could not save the FM's place: {e}", "error"
            )
            return False
        pose_changed = pose != self._saved[1]
        self._saved = self.values()
        self.show_summary()
        self.changed.emit()
        logger.info(f"FM offset {offset} m and orientation {pose} deg saved to {path}")
        message = "FM offset and orientation saved. Reconnect to use them."
        if pose_changed and self.microscope.system.stage.fm_calibrated():
            message += " The Fluorescence Microscope Travel calibration was measured in the old orientation: run it again."
        notification_service.show_toast(message, "info")
        return True


# The rest of the fm entry, shown read-only under the boxes.
SUMMARY = (
    ("range", "Range"),
    ("orientations", "Orientations"),
    ("camera_tilt", "Camera tilt"),
    ("objective_blocked_axes", "Held with objective in"),
)


def _words(key: str, value: Any) -> str:
    if key == "range":
        return ", ".join(f"{a} {v * 1e3:g} mm" for a, v in (value or {}).items())
    if key == "orientations":
        return ", ".join(
            f"FM at r {o['r']:g}°, t {o['t']:g}°" if isinstance(o, dict) else str(o)
            for o in value
        )
    if key == "objective_blocked_axes":
        return ", ".join(value) or "none"
    return f"{value:g}°"


def _summary(found: Dict[str, Any], key: str) -> str:
    """One row: the value and where it comes from."""
    source = found["sources"][key]
    value = found["values"].get(key, source.get("value"))
    if source["source"] == "derived":
        return f"{source['value']:g}°, worked out. {source.get('rule', '')}"
    if source["source"] == "missing":
        return "missing: an offset FM states it (Edit)"
    if value is None:
        return "not set"
    return f"{_words(key, value)} (from the file)"
