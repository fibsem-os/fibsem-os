"""Evidence's marks: what someone marked on an image they judged from, read,
checked, placed in the image's pixels and on the stage, and drawn.

The record of each piece of evidence, kept in the open experiment (who marked
which image, what was said of it), is the agent's: `fibsem.ai.agent.evidence`.
Its old names here (``save``, ``load``, ``find``, ``said_of``, ``folder``
and the upload limits) forward there until 0.8.
"""

from __future__ import annotations

import logging
import math
import os
import warnings
from typing import Any, Dict, List, Optional

from fibsem.imaging.marks import (
    DRAWN_WIDTH,
    load_marked_image,
    mark_colour,
    marked_picture,
    plane_shown,
    png_bytes,
)

logger = logging.getLogger(__name__)

# The record's kind for evidence kept.
EVIDENCE = "evidence"

MAX_MARKS = 50
MAX_LABEL = 32
# Who marked the image: the agent, or the operator in a message to it.
AGENT, OPERATOR = "agent", "operator"
# A point's mark: a cross, or a ring crosshair.
POINT_SHAPES = ("cross", "target")
# What someone says of a mark, or of a whole picture: right or wrong.
GOOD, BAD = "good", "bad"
VERDICTS = (GOOD, BAD)
# The kinds of marks, in the order they are listed.
KINDS = ("points", "areas", "circles", "lines", "outlines")
# An outline's corners: at least a triangle, at most this many.
MAX_CORNERS = 64


class EvidenceRefused(Exception):
    """Evidence that can't be kept or found: (status, error_type, message)."""

    def __init__(self, status_code: int, error_type: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_type = error_type
        self.message = message
        self.detail = {"error_type": error_type, "message": message}


def _number(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError
    return float(value)


class _LongLabel(ValueError):
    pass


def _label(mark: Dict[str, Any]) -> str:
    label = mark.get("label", "")
    if not isinstance(label, str):
        raise ValueError
    label = label.strip()
    if len(label) > MAX_LABEL:
        raise _LongLabel(label)
    return label


def _verdict(mark: Dict[str, Any]) -> Dict[str, str]:
    """A mark's ``{"verdict": good | bad}``, or nothing when it has none."""
    verdict = mark.get("verdict")
    if verdict is None:
        return {}
    if verdict not in VERDICTS:
        raise ValueError
    return {"verdict": verdict}


def _corners(outline: Dict[str, Any]) -> List[List[float]]:
    corners = [[_number(x), _number(y)] for x, y in outline["points"]]
    if not 3 <= len(corners) <= MAX_CORNERS:
        raise ValueError
    return corners


def centroid(corners: List[List[float]]) -> tuple:
    """The centre of an outline's *corners*, the mean of its corners."""
    return (
        sum(x for x, _ in corners) / len(corners),
        sum(y for _, y in corners) / len(corners),
    )


def _flag(mark: Dict[str, Any], name: str) -> bool:
    value = mark.get(name, False)
    if not isinstance(value, bool):
        raise ValueError
    return value


_SHAPE = (
    "marks is {points: [{x, y, shape?, label?}], areas: [{x, y, width, height, "
    "label?}], circles: [{x, y, radius, label?}], lines: [{x1, y1, x2, y2, "
    "arrow?, measure?, label?}], outlines: [{points: [[x, y], ...], label?}], "
    "crop?}, in the image's full-resolution pixels from "
    "its top left, or as read off a crop's picture when crop names it (a cell, B3, "
    "or the box [x, y, width, height]); shape is cross or target; an outline has "
    f"3 to {MAX_CORNERS} corners. Any mark may take verdict, good or bad. On a "
    "fluorescence stack any mark may take z, the plane it is on (0 the first, as "
    "the correlation tools count): a picture of the stack then shows that plane."
)


def _marks(marks: Any) -> Optional[Dict[str, List[Dict[str, Any]]]]:
    """*marks* as ``{points, areas, circles, lines}`` (`_SHAPE`) in the
    image's pixels (origin top left), only the kinds given; None for none."""
    if marks is None:
        return None
    try:
        if not isinstance(marks, dict) or set(marks) - set(KINDS):
            raise ValueError
        checked = {
            "points": [
                {
                    "x": _number(p["x"]),
                    "y": _number(p["y"]),
                    "shape": _shape(p),
                    "label": _label(p),
                    **_verdict(p),
                    **_z(p),
                }
                for p in marks.get("points") or []
            ],
            "areas": [
                {
                    "x": _number(a["x"]),
                    "y": _number(a["y"]),
                    "width": _number(a["width"]),
                    "height": _number(a["height"]),
                    "label": _label(a),
                    **_verdict(a),
                    **_z(a),
                }
                for a in marks.get("areas") or []
            ],
            "circles": [
                {
                    "x": _number(c["x"]),
                    "y": _number(c["y"]),
                    "radius": _number(c["radius"]),
                    "label": _label(c),
                    **_verdict(c),
                    **_z(c),
                }
                for c in marks.get("circles") or []
            ],
            "lines": [
                {
                    "x1": _number(line["x1"]),
                    "y1": _number(line["y1"]),
                    "x2": _number(line["x2"]),
                    "y2": _number(line["y2"]),
                    "arrow": _flag(line, "arrow"),
                    "measure": _flag(line, "measure"),
                    "label": _label(line),
                    **_verdict(line),
                    **_z(line),
                }
                for line in marks.get("lines") or []
            ],
            "outlines": [
                {
                    "points": _corners(o),
                    "label": _label(o),
                    **_verdict(o),
                    **_z(o),
                }
                for o in marks.get("outlines") or []
            ],
        }
    except _LongLabel as long:
        raise EvidenceRefused(
            422,
            "invalid",
            f"A mark's label is at most {MAX_LABEL} characters: shorten {str(long)!r}.",
        ) from long
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise EvidenceRefused(422, "invalid", _SHAPE) from exc
    if sum(len(kind) for kind in checked.values()) > MAX_MARKS:
        raise EvidenceRefused(422, "invalid", f"At most {MAX_MARKS} marks.")
    checked = {name: kind for name, kind in checked.items() if kind}
    return checked or None


NOT_A_STACK = "z is for marks on a fluorescence stack's planes."


def _z(mark: Dict[str, Any]) -> Dict[str, float]:
    """A mark's plane of a stack, ``{"z": n}``, or nothing when it has none: a
    fraction (a fitted z, as correlation_refine_point answers it) is kept, and
    drawn on the nearest plane."""
    z = mark.get("z")
    if z is None:
        return {}
    if _number(z) < 0:
        raise ValueError
    return {"z": z}


def _on_planes(
    marks: Optional[Dict[str, List[Dict[str, Any]]]], image_path: str
) -> Optional[Dict[str, List[Dict[str, Any]]]]:
    """*marks*, refused when one names a plane the image doesn't have: z is
    for a fluorescence stack's planes."""
    planes = [m["z"] for kind in (marks or {}).values() for m in kind if "z" in m]
    if not planes:
        return marks
    from fibsem.fm.preview import is_fluorescence_image
    from fibsem.fm.stack_file import StackFile

    count = 0
    if is_fluorescence_image(image_path):
        with StackFile(image_path) as stack:
            count = stack.planes
    if not count:
        raise EvidenceRefused(422, "invalid", NOT_A_STACK)
    if round(max(planes)) >= count:
        raise EvidenceRefused(
            422,
            "invalid",
            f"z is a plane of the stack, 0 to {count - 1}: not {max(planes):g}.",
        )
    return marks


def _shape(point: Dict[str, Any]) -> str:
    shape = point.get("shape", POINT_SHAPES[0])
    if shape not in POINT_SHAPES:
        raise ValueError
    return shape


def read_channels(channels: Any) -> Optional[List[str]]:
    """The fluorescence *channels* shown when marks were made on a stack's
    projection, as a list of names; None for none."""
    if channels is None:
        return None
    if not isinstance(channels, list) or not all(
        isinstance(name, str) and name for name in channels
    ):
        raise EvidenceRefused(
            422, "invalid", "channels is a list of the channel names shown."
        )
    return list(channels)


def _with_lengths(
    marks: Optional[Dict[str, List[Dict[str, Any]]]], image_path: str
) -> Optional[Dict[str, List[Dict[str, Any]]]]:
    """*marks* with each measured line labelled with its length, from the
    image's pixel size, as the ruler reads it; unlabelled when the image
    doesn't say its pixel size."""
    measured = [line for line in (marks or {}).get("lines", []) if line["measure"]]
    if not measured:
        return marks
    from fibsem.geometry.saved_images import image_pixel_size
    from fibsem.imaging.export import format_si

    try:
        size = image_pixel_size(image_path)
    except Exception:  # noqa: BLE001 - an image that doesn't read stays unmeasured
        size = None
    for line in measured:
        if size:
            pixels = math.hypot(line["x2"] - line["x1"], line["y2"] - line["y1"])
            line["label"] = format_si(pixels * size, "m")
        else:
            line["label"] = ""
    return marks


def _with_stage(
    marks: Optional[Dict[str, List[Dict[str, Any]]]], image_path: str
) -> Optional[Dict[str, List[Dict[str, Any]]]]:
    """*marks* with the stage position (metres) under each place they name,
    from the image's own metadata (`image_points_to_stage`): a point, an
    area's and a circle's centre, a line's two ends. Left as they are when the
    image has no stage geometry."""
    from fibsem.geometry.saved_images import image_points_to_stage

    if not marks:
        return marks
    places = []
    for point in marks.get("points", []):
        places.append((point, "stage", point["x"], point["y"]))
    for area in marks.get("areas", []):
        centre = (area["x"] + area["width"] / 2, area["y"] + area["height"] / 2)
        places.append((area, "stage", *centre))
    for circle in marks.get("circles", []):
        places.append((circle, "stage", circle["x"], circle["y"]))
    for line in marks.get("lines", []):
        places.append((line, "stage1", line["x1"], line["y1"]))
        places.append((line, "stage2", line["x2"], line["y2"]))
    for outline in marks.get("outlines", []):
        places.append((outline, "stage", *centroid(outline["points"])))
    try:
        positions = image_points_to_stage(image_path, [(x, y) for _, _, x, y in places])
    except Exception:  # noqa: BLE001 - an image that doesn't read keeps pixels only
        return marks
    for (mark, key, _, _), position in zip(places, positions):
        if position is not None:
            mark[key] = {"x": float(position.x), "y": float(position.y)}
    return marks


def _uncropped(marks: Any) -> Any:
    """*marks* without the crop they may be given in."""
    if isinstance(marks, dict) and "crop" in marks:
        return {key: value for key, value in marks.items() if key != "crop"}
    return marks


def _moved(
    marks: Optional[Dict[str, List[Dict[str, Any]]]], crop: Any, image_path: str
) -> Optional[Dict[str, List[Dict[str, Any]]]]:
    """*marks* read off the picture of *crop* (a cell's name or a box,
    `fibsem.imaging.cells.from_crop`) moved into the image's pixels; as they
    are when no crop is given."""
    if crop is None:
        return marks
    from fibsem.imaging.cells import from_crop
    from fibsem.imaging.marks import scaled_marks

    try:
        scale, x0, y0, _ = from_crop(image_path, crop)
    except ValueError as exc:
        raise EvidenceRefused(422, "invalid", str(exc)) from exc
    return scaled_marks(marks, scale, scale, x0, y0)


def crop_of(marks: Any) -> Any:
    """The crop *marks* were read off, or None."""
    return marks.get("crop") if isinstance(marks, dict) else None


def read_marks(marks: Any) -> Optional[Dict[str, List[Dict[str, Any]]]]:
    """*marks* as `_marks` reads them, without the crop they may name
    (refused as it refuses them); None for none."""
    return _marks(_uncropped(marks))


def placed_marks(
    marks: Optional[Dict[str, List[Dict[str, Any]]]], crop: Any, image_path: str
) -> Optional[Dict[str, List[Dict[str, Any]]]]:
    """*marks* (as `read_marks` answers them) moved from *crop* into the
    image's pixels, refused when one names a plane the image doesn't have,
    each measured line labelled with its length and each place given its
    stage position, from the image at *image_path*."""
    placed = _on_planes(_moved(marks, crop, image_path), image_path)
    return _with_stage(_with_lengths(placed, image_path), image_path)


def checked_marks(
    marks: Any, image_path: str
) -> Optional[Dict[str, List[Dict[str, Any]]]]:
    """*marks* read (`read_marks`) and placed on the image at *image_path*
    (`placed_marks`)."""
    return placed_marks(read_marks(marks), crop_of(marks), image_path)


def marked_on(record: Dict[str, Any]) -> tuple:
    """``(image, marks, plane)``: the image to answer the evidence *record* on
    (absolute), and its marks there. The image a drawn picture or an upload
    was drawn on, with the marks drawn (none known for an upload); else the
    record's own image and marks."""
    if record.get("source"):
        return (
            record["source"],
            record.get("source_marks"),
            record.get("source_plane"),
        )
    return record.get("image"), record.get("marks"), None


_JUDGED = (
    "judged is [{kind, index, verdict?, moved_to?}]: a mark of the picture "
    "answered, by its kind (points, areas, circles, lines, outlines) and place in "
    "that list (0 the first), good or bad, and where it should be instead, "
    "{x, y} in the image's pixels."
)


def _place(kind: str, mark: Dict[str, Any]) -> tuple:
    """Where a mark of *kind* is, as one point in its image's pixels."""
    if kind == "areas":
        return mark["x"] + mark["width"] / 2, mark["y"] + mark["height"] / 2
    if kind == "lines":
        return mark["x1"], mark["y1"]
    if kind == "outlines":
        return centroid(mark["points"])
    return mark["x"], mark["y"]


def judged_marks(
    judged: Any, answered: Dict[str, Any], image_path: str, root: str
) -> List[Dict[str, Any]]:
    """*judged* checked against the marks of the picture *answered* on the
    image at *image_path*: each with the mark's label and place, and, when
    moved, how far (pixels, and metres when the image says its pixel size)
    and the stage position it was moved to."""
    from fibsem.geometry.saved_images import image_pixel_size

    on, marks, _ = marked_on(answered)
    if os.path.realpath(str(on or "")) != os.path.realpath(image_path):
        raise EvidenceRefused(
            422,
            "invalid",
            "judged marks are on the image the picture was drawn on: "
            f"{os.path.relpath(str(on), root) if on else 'none'}.",
        )
    try:
        size = image_pixel_size(image_path)
    except Exception:  # noqa: BLE001 - an image that doesn't read is unmeasured
        size = None
    out = []
    try:
        if not isinstance(judged, list) or len(judged) > MAX_MARKS:
            raise ValueError
        for entry in judged:
            kind, index = entry["kind"], entry["index"]
            if kind not in KINDS or isinstance(index, bool):
                raise ValueError
            mark = ((marks or {}).get(kind) or [])[int(index)]
            if int(index) < 0:
                raise IndexError
            given = _verdict(entry)
            moved = entry.get("moved_to")
            if not given and moved is None:
                raise ValueError
            x, y = _place(kind, mark)
            one = {"kind": kind, "index": int(index), "label": mark.get("label", "")}
            one.update(given)
            one["at"] = {"x": x, "y": y}
            if moved is not None:
                to = {"x": _number(moved["x"]), "y": _number(moved["y"])}
                pixels = math.hypot(to["x"] - x, to["y"] - y)
                one["moved_to"] = to
                one["moved_px"] = pixels
                one["moved_m"] = pixels * size if size else None
            out.append(one)
    except (IndexError, TypeError) as exc:
        raise EvidenceRefused(
            422, "invalid", f"{_JUDGED} The picture has no such mark."
        ) from exc
    except (KeyError, ValueError, AttributeError) as exc:
        raise EvidenceRefused(422, "invalid", _JUDGED) from exc
    moved = [one for one in out if "moved_to" in one]
    if moved:
        staged = _with_stage(
            {"points": [dict(m["moved_to"]) for m in moved]}, image_path
        )
        for one, point in zip(moved, staged["points"]):
            if "stage" in point:
                one["moved_to"]["stage"] = point["stage"]
    return out


def draw_picture(picture: str, record: Dict[str, Any]) -> bool:
    """Draw *record*'s marks on its image, saved as *picture*; whether it was."""
    try:
        plane, marks = plane_shown(record.get("marks"))
        image, options = load_marked_image(
            str(record["image"]), record.get("channels"), plane
        )
        if image is None:
            logger.warning(
                "could not draw %s: no image at %s", picture, record["image"]
            )
            return False
        rgb = marked_picture(
            image, marks, mark_colour(record.get("by")), options, DRAWN_WIDTH
        )
        with open(picture, "wb") as f:
            f.write(png_bytes(rgb))
        return True
    except Exception:  # noqa: BLE001 - the record is kept whether or not it draws
        logger.warning("could not draw %s", picture, exc_info=True)
        return False


def frame_path(evidence: Optional[Dict[str, Any]]) -> Optional[str]:
    """The beam image *evidence* is, to draw values on; None for none or for an
    image the agent made (uploaded, or a picture it rendered such as markers on
    an overview), which is shown as it is."""
    if not evidence or evidence.get("uploaded"):
        return None
    image = evidence.get("image")
    if not image or not str(image).lower().endswith((".tif", ".tiff")):
        return None
    return image


# Moved to the agent's record of evidence (`fibsem.ai.agent.evidence`).
_MOVED = (
    "save",
    "load",
    "find",
    "said_of",
    "folder",
    "FOLDER",
    "MAX_UPLOAD_BYTES",
    "MAX_SIDE",
)


def __getattr__(name: str) -> Any:
    if name not in _MOVED:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from fibsem.ai.agent import evidence as moved

    warnings.warn(
        f"fibsem.imaging.evidence.{name} moved to fibsem.ai.agent.evidence; "
        "the old name goes in 0.8",
        DeprecationWarning,
        stacklevel=2,
    )
    return getattr(moved, name)
