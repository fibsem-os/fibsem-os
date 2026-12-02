"""The agent's record of evidence: the image someone judged from, with marks on
it, kept in the open experiment as a drawn picture. The words for it are the
reason of what cites it.

An agent's acting call, request, suggestion, decision or note may cite one by
its id, and so may an operator's message to the agent (``by`` says whose it
is). The id is the drawn picture's path in the experiment: a picture the draw
tools drew is cited as it is; marks on any other image, or an image the agent
made (uploaded), are kept as a new ``drawn/<name>-<time>.png`` with its note
beside it, which holds the record. Paths are kept relative to the experiment,
so a moved experiment still finds them. Experiments from before keep their
records in ``<experiment>/evidence/<id>.json``, read as they are.

The marks themselves (read, checked, placed and drawn) are the image's:
`fibsem.imaging.evidence`.
"""

from __future__ import annotations

import base64
import binascii
import io
import json
import logging
import os
import re
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Optional

from fibsem.imaging.evidence import (
    AGENT,
    NOT_A_STACK,
    OPERATOR,
    VERDICTS,
    EvidenceRefused,
    crop_of,
    draw_picture,
    judged_marks,
    marked_on,
    placed_marks,
    read_channels,
    read_marks,
)
from fibsem.imaging.marks import drawn_path, image_stem, without_time
from fibsem.util.files import write_atomic

logger = logging.getLogger(__name__)

FOLDER = "evidence"

# An uploaded image: PNG or JPEG, at most this many bytes, and saved at most
# this many pixels on its longest side.
MAX_UPLOAD_BYTES = 4 * 1024 * 1024
MAX_SIDE = 2048

_ID = re.compile(r"^[0-9a-f]{8}$")


def folder(experiment_path: str) -> str:
    return os.path.join(experiment_path, FOLDER)


def _root(experiment_path: Callable[[], Optional[str]]) -> str:
    root = experiment_path()
    if not root:
        raise EvidenceRefused(
            409, "no_experiment", "Evidence is kept in the experiment: open one first."
        )
    return os.path.realpath(str(root))


def _found(path: str, root: str, item_name: Optional[str]) -> Optional[str]:
    """The file *path* names: as given when absolute; a relative one (as
    proposal_list gives a reference image) in the item's folder, then the
    experiment's, then the one item folder that holds it."""
    if os.path.isabs(path):
        return path if os.path.isfile(path) else None
    folders = [os.path.join(root, item_name)] if item_name else []
    for candidate in [os.path.join(f, path) for f in folders + [root]]:
        if os.path.isfile(candidate):
            return candidate
    if item_name:
        return None
    held = [
        candidate
        for candidate in (
            os.path.join(root, entry, path) for entry in sorted(os.listdir(root))
        )
        if os.path.isfile(candidate)
    ]
    return held[0] if len(held) == 1 else None


def _inside(path: Any, root: str, name: str, item_name: Optional[str] = None) -> str:
    """*path*, an image file inside the experiment at *root*, relative to it."""
    found = _found(path, root, item_name) if isinstance(path, str) and path else None
    if found is None:
        raise EvidenceRefused(
            422,
            "invalid",
            f"{name} is the path of an image file you took or read (as the image "
            "tools answered it), or one proposal_list gives, relative to its item's "
            f"folder (pass item_name) or the experiment's: no file {path!r}.",
        )
    path = found
    target = os.path.realpath(path)
    try:
        inside = os.path.commonpath([root, target]) == root
    except ValueError:  # another drive, on Windows
        inside = False
    if not inside:
        raise EvidenceRefused(
            403,
            "not_allowed",
            f"{name}: give a path inside the open experiment ({root}), not {path}.",
        )
    return os.path.relpath(target, root).replace(os.sep, "/")


def _save_upload(data: Any, target: str) -> None:
    """Decode the uploaded *data* (base64 PNG or JPEG) and save it, re-encoded
    and at most `MAX_SIDE` on its longest side, as the PNG *target*: what is
    kept is what was drawn, never the bytes as sent."""
    from PIL import Image

    try:
        raw = base64.b64decode(str(data), validate=True)
    except (binascii.Error, ValueError) as exc:
        raise EvidenceRefused(
            422, "invalid", "upload is base64 PNG or JPEG bytes."
        ) from exc
    if len(raw) > MAX_UPLOAD_BYTES:
        raise EvidenceRefused(
            413,
            "too_large",
            f"An uploaded image is at most {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
        )
    try:
        with Image.open(io.BytesIO(raw)) as image:
            if image.format not in ("PNG", "JPEG"):
                raise ValueError(image.format)
            image.load()
            image = image.convert("RGBA" if "A" in image.getbands() else "RGB")
    except Exception as exc:  # noqa: BLE001 - anything PIL can't read is refused
        raise EvidenceRefused(
            422, "invalid", "upload must be a PNG or JPEG image."
        ) from exc
    image.thumbnail((MAX_SIDE, MAX_SIDE))
    image.save(target, format="PNG")


def _drawn_on(image_path: str, root: str) -> Dict[str, Any]:
    """For a picture the draw tools drew: ``{source, source_marks,
    source_plane}``, the image inside the experiment it was drawn on and the
    marks drawn there; empty for any other image."""
    from fibsem.imaging.marks import drawn_from

    drawn = drawn_from(image_path)
    if drawn is None:
        return {}
    try:
        source = _inside(drawn["source"], root, "source")
    except EvidenceRefused:
        return {}
    return {
        "source": source,
        "source_marks": drawn.get("marks"),
        "source_plane": drawn.get("plane"),
    }


def _answered(
    experiment_path: Callable[[], Optional[str]], answers: Any
) -> Optional[Dict[str, Any]]:
    """The record of the picture *answers* names, or None for none."""
    if answers is None:
        return None
    try:
        return load(experiment_path, answers)
    except EvidenceRefused as refusal:
        raise EvidenceRefused(
            refusal.status_code,
            refusal.error_type,
            f"answers is the evidence id of the picture: {refusal.message}",
        ) from refusal


def save(
    experiment_path: Callable[[], Optional[str]],
    image: Any = None,
    upload: Any = None,
    marks: Any = None,
    source: Any = None,
    item_name: Optional[str] = None,
    by: str = AGENT,
    channels: Any = None,
    answers: Any = None,
    verdict: Any = None,
    judged: Any = None,
) -> Dict[str, Any]:
    """Keep one piece of evidence in the open experiment; answer its record.

    One of *image* (a path inside the experiment) or *upload* (base64 PNG or
    JPEG, saved into the experiment); *marks*, as `_marks` reads them, each
    given its stage position when the image says where it was taken;
    *source*, the experiment image an upload was drawn from; *by*, who marked
    it; *channels*, the fluorescence channels shown when the marks were made
    on a stack's projection.

    Feedback on a picture: *answers*, the evidence id of the picture it is
    about; *verdict* on the whole picture, good or bad; *judged*, a verdict
    on each of that picture's marks (`_judged`). With *answers* and no
    *image*, the image is the one the picture was drawn on (`marked_on`).
    A picture the draw tools drew (`fibsem.imaging.marks.drawn_from`) keeps
    the image it was drawn on as *source*, with the marks drawn there."""
    root = _root(experiment_path)
    answered = _answered(experiment_path, answers)
    if answered is not None and image is None and upload is None:
        image = marked_on(answered)[0]
    if (image is None) == (upload is None):
        raise EvidenceRefused(
            422,
            "missing_field",
            "Pass one of image (a path inside the experiment) or upload (an "
            "image you made).",
        )
    if item_name is not None and not isinstance(item_name, str):
        raise EvidenceRefused(422, "invalid", "item_name is a string.")
    if verdict is not None and verdict not in VERDICTS:
        raise EvidenceRefused(422, "invalid", "verdict is good or bad.")
    if (verdict is not None or judged is not None) and answered is None:
        raise EvidenceRefused(
            422, "invalid", "verdict and judged are about a picture: give answers."
        )
    checked_marks = read_marks(marks)
    checked_channels = read_channels(channels)
    checked_source = _inside(source, root, "source", item_name) if source else None
    drawn_on: Dict[str, Any] = {}
    if upload is not None:
        if crop_of(marks) is not None:
            raise EvidenceRefused(
                422,
                "invalid",
                "A crop is for marks on an image in the experiment, not an upload.",
            )
        if any("z" in m for kind in (checked_marks or {}).values() for m in kind):
            raise EvidenceRefused(422, "invalid", NOT_A_STACK)
        picture = (
            _new_picture(root, checked_source)
            if checked_source
            else drawn_path(os.path.join(root, "upload.png"), "upload")
        )
        os.makedirs(os.path.dirname(picture), exist_ok=True)
        _save_upload(upload, picture)
        path = os.path.relpath(picture, root).replace(os.sep, "/")
    else:
        path = _inside(image, root, "image", item_name)
        if checked_channels is not None:
            from fibsem.fm.preview import is_fluorescence_image

            if not is_fluorescence_image(os.path.join(root, path)):
                raise EvidenceRefused(
                    422,
                    "invalid",
                    "channels is for marks on a fluorescence stack's projection; "
                    f"{image} is not one.",
                )
        image_path = os.path.join(root, path)
        checked_marks = placed_marks(checked_marks, crop_of(marks), image_path)
        if checked_source is None:
            drawn_on = _drawn_on(image_path, root)
            checked_source = drawn_on.pop("source", None)
    checked_judged = (
        judged_marks(judged, answered, os.path.join(root, path), root)
        if judged is not None
        else None
    )
    if (
        drawn_on
        and upload is None
        and checked_marks is None
        and checked_channels is None
        and answered is None
    ):
        # A picture the draw tools drew, cited as it is: its own record.
        return load(experiment_path, path)
    if upload is None:
        picture = _new_picture(root, path)
    evidence_id = os.path.relpath(picture, root).replace(os.sep, "/")
    record = {
        "evidence_id": evidence_id,
        "by": by,
        "image": path,
        "uploaded": upload is not None,
        "source": checked_source,
        "marks": checked_marks,
        "channels": checked_channels,
        "item_name": item_name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        **drawn_on,
    }
    if answered is not None:
        record["answers"] = answered["evidence_id"]
        record["verdict"] = verdict
        record["judged"] = checked_judged
    _keep(root, picture, record, uploaded=upload is not None)
    if answered is not None and by == OPERATOR and verdict is not None:
        _say_of(root, answered["evidence_id"], verdict, record["created_at"])
    return _absolute(record, root)


def _new_picture(root: str, image: str) -> str:
    """Where a new picture of *image* (inside the experiment at *root*) is
    kept: in its folder's ``drawn/``, or beside it when it is a drawn
    picture itself."""
    beside = os.path.join(root, without_time(image))
    if os.path.basename(os.path.dirname(beside)) == "drawn":
        beside = os.path.dirname(beside)
    return drawn_path(beside, image_stem(without_time(image)))


def _keep(root: str, picture: str, record: Dict[str, Any], uploaded: bool) -> None:
    """The note beside *picture* holding *record*, with the image to answer it
    on and its marks there, as a drawn picture's note says them
    (`fibsem.imaging.marks.drawn_from`); then, unless it is the upload itself,
    the picture drawn."""
    image, marks, plane = marked_on(_absolute(record, root))
    note: Dict[str, Any] = {"record": record}
    if image:
        note.update(
            {
                "source": os.path.relpath(image, os.path.dirname(picture)).replace(
                    os.sep, "/"
                ),
                "marks": marks,
                "plane": plane,
            }
        )
    os.makedirs(os.path.dirname(picture), exist_ok=True)
    if not uploaded:
        # A picture that could not be drawn is said so on its record.
        record["drawn"] = draw_picture(picture, _absolute(record, root))
    write_atomic(_note(picture), json.dumps(note, indent=2))


def _note(picture: str) -> str:
    return os.path.splitext(picture)[0] + ".json"


def _record_file(root: str, evidence_id: str) -> Optional[str]:
    """The file that holds the record of *evidence_id* in the experiment at
    *root* (a real path): an id from before in ``evidence/``, else the note
    beside the picture; None for a path outside the experiment."""
    if _ID.match(evidence_id):
        return os.path.join(folder(root), f"{evidence_id}.json")
    picture = os.path.realpath(os.path.join(root, evidence_id))
    try:
        inside = os.path.commonpath([root, picture]) == root
    except ValueError:  # another drive, on Windows
        inside = False
    return _note(picture) if inside else None


def _say_of(root: str, evidence_id: str, verdict: str, at: str) -> None:
    """Keep what the operator said of the whole picture *evidence_id* in its
    record, for `said_of`."""
    target = _record_file(root, evidence_id)
    try:
        if target is None:
            raise ValueError(f"{evidence_id} is outside the experiment")
        with open(target) as f:
            kept = json.load(f)
        kept["said"] = {"verdict": verdict, "at": at}
        write_atomic(target, json.dumps(kept, indent=2))
    except (OSError, ValueError, TypeError):
        logger.warning("could not keep what was said of %s", evidence_id, exc_info=True)


def _absolute(record: Dict[str, Any], root: str) -> Dict[str, Any]:
    """*record* with its image paths joined to the experiment at *root*."""
    record = dict(record)
    for name in ("image", "source"):
        if record.get(name):
            record[name] = os.path.normpath(os.path.join(root, record[name]))
    return record


def load(
    experiment_path: Callable[[], Optional[str]], evidence_id: Any
) -> Dict[str, Any]:
    """The record of the evidence *evidence_id* in the open experiment: a
    drawn picture's path, or an id from before (``evidence/<id>.json``)."""
    root = _root(experiment_path)
    if not isinstance(evidence_id, str) or not evidence_id:
        raise EvidenceRefused(422, "invalid", "evidence is an evidence_id.")
    try:
        if _ID.match(evidence_id):
            with open(os.path.join(folder(root), f"{evidence_id}.json")) as f:
                return _absolute(json.load(f), root)
        return _absolute(_picture_record(root, evidence_id), root)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise EvidenceRefused(
            404, "not_found", f"No evidence {evidence_id} in the open experiment."
        ) from exc


def _picture_record(root: str, evidence_id: str) -> Dict[str, Any]:
    """The record a drawn picture's note keeps, or, for a picture the draw
    tools drew, the record of the picture itself."""
    note_file = _record_file(root, evidence_id)
    if note_file is None:
        raise ValueError(evidence_id)
    picture = os.path.realpath(os.path.join(root, evidence_id))
    with open(note_file) as f:
        note = json.load(f)
    if isinstance(note.get("record"), dict):
        return note["record"]
    if not os.path.isfile(picture):
        raise ValueError(evidence_id)
    drawn = _drawn_on(picture, root)
    if not drawn:
        raise ValueError(evidence_id)
    created = datetime.fromtimestamp(os.path.getmtime(picture), timezone.utc)
    return {
        "evidence_id": evidence_id,
        "by": AGENT,
        "image": evidence_id,
        "uploaded": False,
        "source": drawn.pop("source"),
        "marks": None,
        "channels": None,
        "item_name": None,
        "created_at": created.isoformat(),
        **drawn,
    }


def find(experiment_path: Optional[str], evidence_id: Any) -> Optional[Dict[str, Any]]:
    """The record of *evidence_id* in the experiment at *experiment_path*, or
    None when there is none to show."""
    if not evidence_id or not experiment_path:
        return None
    try:
        return load(lambda: experiment_path, evidence_id)
    except EvidenceRefused:
        return None


def said_of(experiment_path: Optional[str], evidence_id: str) -> Optional[str]:
    """What the operator last said of the whole picture *evidence_id*, good
    or bad; None when nothing."""
    if not experiment_path or not evidence_id:
        return None
    root = os.path.realpath(experiment_path)
    target = _record_file(root, evidence_id)
    if target is None:
        return None
    try:
        with open(target) as f:
            said = (json.load(f).get("said") or {}).get("verdict")
    except (OSError, ValueError, AttributeError):
        said = None
    if said in VERDICTS:
        return said
    return _said_before(root, evidence_id)


def _said_before(experiment_path: str, evidence_id: str) -> Optional[str]:
    """What an experiment from before says of *evidence_id*, from the feedback
    records answering it in its ``evidence/`` folder."""
    last: tuple = ("", None)
    try:
        names = os.listdir(folder(experiment_path))
    except OSError:
        return None
    for name in names:
        if not name.endswith(".json"):
            continue
        try:
            with open(os.path.join(folder(experiment_path), name)) as f:
                record = json.load(f)
        except (OSError, ValueError):
            continue
        if (
            isinstance(record, dict)
            and record.get("by") == OPERATOR
            and record.get("answers") == evidence_id
            and record.get("verdict") in VERDICTS
            and str(record.get("created_at") or "") >= last[0]
        ):
            last = (str(record.get("created_at") or ""), record["verdict"])
    return last[1]
