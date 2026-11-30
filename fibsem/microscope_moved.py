"""`FibsemMicroscope`'s old forwarding methods, which moved to a service or a
device: where each went, and the warning a call to one gives.

The methods still work for one minor release. A call from outside fibsem warns with
`MovedWarning`, naming where to call instead; fibsem's own calls (the drivers, the
forwards themselves) do not, since the person using it can't change them.
"""

from __future__ import annotations

import functools
import sys
import warnings
from typing import Any, Callable, Dict


class MovedWarning(DeprecationWarning):
    """A call to one of `FibsemMicroscope`'s old forwarding methods, which moved to a
    service or a device and go in the next minor release."""


# Each old forwarding method and where its work is now, on the microscope:
# `microscope.stage_movement.stable_move`, `microscope.beams[beam_type].hfw.value`.
# The same table as `scripts/codemods/microscope_services.py`, which moves callers.
MOVED: Dict[str, str] = {
    "stable_move": "stage_movement.stable_move",
    "vertical_move": "stage_movement.vertical_move",
    "project_stable_move": "stage_movement.project_stable_move",
    "move_to_orientation": "stage_movement.move_to_orientation",
    "safe_absolute_stage_movement": "stage_movement.safe_absolute_stage_movement",
    "is_close_to_milling_angle": "stage_movement.is_close_to_milling_angle",
    "move_to_milling_angle": "stage_movement.move_to_milling_angle",
    "project_fm_stable_move": "stage_movement.project_fm_stable_move",
    "fm_stable_move": "stage_movement.fm_stable_move",
    "to_device": "stage_movement.to_device",
    "explain_imaging_state": "stage_movement.explain_imaging_state",
    "move_to_device": "stage_movement.move_to_device",
    "is_at_device": "stage_movement.is_at_device",
    "get_device_origin": "stage_movement.device_origin",
    "get_device_imaging_state": "stage_movement.device_imaging_state",
    "get_target_position": "stage_movement.target_position",
    "get_stage_orientation": "stage_movement.stage_orientation",
    "get_current_milling_angle": "stage_movement.current_milling_angle",
    "get_orientation": "stage_movement.orientation",
    "get_stage_position": "stage.position.get_value",
    "move_stage_absolute": "stage.move_absolute",
    "move_stage_relative": "stage.move_relative",
    "setup_milling": "milling.setup",
    "run_milling": "milling.run",
    "finish_milling": "milling.finish",
    "start_milling": "milling.start",
    "pause_milling": "milling.pause",
    "resume_milling": "milling.resume",
    "draw_patterns": "milling.draw",
    "draw_pattern": "milling.draw",
    "estimate_milling_time": "milling.estimate_time",
    "autocontrast": "imaging.autocontrast",
    "auto_focus": "imaging.auto_focus",
    "get_microscope_state": "get_state",
    "set_microscope_state": "set_state",
    "get_beam_current": "beams[beam_type].current.value",
    "get_beam_voltage": "beams[beam_type].voltage.value",
    "get_resolution": "beams[beam_type].resolution.value",
    "get_field_of_view": "beams[beam_type].hfw.value",
    "get_working_distance": "beams[beam_type].working_distance.value",
    "get_dwell_time": "beams[beam_type].dwell_time.value",
    "get_stigmation": "beams[beam_type].stigmation.value",
    "get_beam_shift": "beams[beam_type].shift.value",
    "get_scan_rotation": "beams[beam_type].scan_rotation.value",
    "get_detector_type": "beams[beam_type].detector_type.value",
    "get_detector_mode": "beams[beam_type].detector_mode.value",
    "get_detector_contrast": "beams[beam_type].detector_contrast.value",
    "get_detector_brightness": "beams[beam_type].detector_brightness.value",
    "get_preset": "beams[beam_type].preset.value",
    "is_on": "beams[beam_type].on.value",
    "is_blanked": "beams[beam_type].blanked.value",
    "set_beam_current": "beams[beam_type].current.value",
    "set_beam_voltage": "beams[beam_type].voltage.value",
    "set_resolution": "beams[beam_type].resolution.value",
    "set_field_of_view": "beams[beam_type].hfw.value",
    "set_working_distance": "beams[beam_type].working_distance.value",
    "set_dwell_time": "beams[beam_type].dwell_time.value",
    "set_stigmation": "beams[beam_type].stigmation.value",
    "set_beam_shift": "beams[beam_type].shift.value",
    "set_scan_rotation": "beams[beam_type].scan_rotation.value",
    "set_detector_type": "beams[beam_type].detector_type.value",
    "set_detector_mode": "beams[beam_type].detector_mode.value",
    "set_detector_contrast": "beams[beam_type].detector_contrast.value",
    "set_detector_brightness": "beams[beam_type].detector_brightness.value",
    "set_preset": "beams[beam_type].preset.value",
    "blank": "beams[beam_type].blank",
    "unblank": "beams[beam_type].unblank",
    "turn_on": "beams[beam_type].turn_on",
    "turn_off": "beams[beam_type].turn_off",
    "beam_shift": "beams[beam_type].shift_by",
    "set_reduced_area_scanning_mode": "beams[beam_type].reduced_area",
    "set_full_frame_scanning_mode": "beams[beam_type].full_frame",
    "get_imaging_settings": "beams[beam_type].image_settings",
    "acquire_image": "imaging.acquire",
}


def _moved(method: Callable[..., Any], new: str) -> Callable[..., Any]:
    """*method*, warning a caller outside fibsem that it moved to *new*."""

    @functools.wraps(method)
    def forward(*args: Any, **kwargs: Any) -> Any:
        caller = sys._getframe(1).f_globals.get("__name__", "")
        if caller != "fibsem" and not caller.startswith("fibsem."):
            warnings.warn(
                f"FibsemMicroscope.{method.__name__} has moved: use "
                f"microscope.{new}. The old name goes in the next minor release.",
                MovedWarning,
                stacklevel=2,
            )
        return method(*args, **kwargs)

    return forward


def install(cls: type) -> None:
    """Make each of *cls*'s moved methods warn as it is called."""
    for name, new in MOVED.items():
        setattr(cls, name, _moved(getattr(cls, name), new))
