"""Compare the stage tree (`fibsem.geometry.kinematics`) with the code that runs today.

For every shipped configuration, run on the Demo driver, each operation is computed
both ways and the largest difference recorded. Writes the golden values (today's
outputs) and a parity board:

    python scripts/stage_model_board.py --golden tests/golden/stage-model.json \
        --board stage-model-board.html

The Demo driver stands in for every vendor, so what a driver reports (the rotation
centre, whether the FM is a pose, whether a back view is mirrored) is the Demo's.
"""

from __future__ import annotations

import argparse
import copy
import html
import json
import logging
import math
import os
import tempfile
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import yaml

import fibsem.config as cfg
from fibsem import utils
from fibsem.geometry.frames import StageModel, in_plane_slide
from fibsem.geometry.kinematics import BEAMS, StageTree, stage_model
from fibsem.geometry.movement import _image_y_flip
from fibsem.geometry.projection import BeamStageProjection
from fibsem.geometry.stage_places import StagePlane
from fibsem.structures.settings import BeamType, FibsemStagePosition

UM, MM = 1e-6, 1e-3
MATCH_UM = 0.01
SITES = ((2.0 * MM, -3.0 * MM), (-1.5 * MM, 1.0 * MM), (0.3 * MM, 0.2 * MM))
STEPS = ((120 * UM, 0.0), (0.0, 120 * UM))
OPERATIONS = (
    ("orientation", "Change orientation"),
    ("device", "Move to a device"),
    ("step", "Step along the surface"),
    ("image", "Draw on a beam image"),
    ("map", "Draw on the stage map"),
    ("milling", "Milling angle and its tilt"),
    ("table", "Named orientations"),
)
# The operations whose values are angles: their gaps are in thousandths of a degree.
ANGLES = ("milling", "table")
OFF_REFERENCE = (0.0, 3.0, 30.0, 177.0, 180.0)
MILLING_ANGLES = (8.0, 15.0, 30.0)
# An FM with its own orientation a few degrees from the FIB's, as measured on one
# instrument. No shipped file states one yet.
OWN_ORIENTATION = "offset-fm-own-orientation"
OWN_CENTRE = (-422.66 * UM, 383.17 * UM)


def _own_orientation(data: dict) -> None:
    devices = data["hardware"]["devices"]
    next(d for d in devices if d["name"] == "stage")["rotation_reference"] = -70
    fm = next(d for d in devices if d["name"] == "fm")
    fm.pop("available_orientations", None)
    fm.update(
        offset={"x": 48.7852e-3, "y": -0.087e-3},
        pose={"r": 107, "t": 20.3},
        range={"x": 20e-3, "y": 30e-3},
    )
    data["calibration"]["devices"]["fm"] = {"origin": {"x": 48.7852e-3, "y": -0.087e-3}}


# What a real driver asks the hardware at connect and a shipped file therefore does
# not state. The Demo driver reads it from ``sim``, so the row is given it here.
PROBED = {"tfs-arctis-configuration.yaml": {"is_compustage": True}}


def configurations() -> List[Tuple[str, str, Optional[Callable[[dict], None]]]]:
    """(label, shipped file, change to make to it) for every row of the board."""
    rows: List[Tuple[str, str, Optional[Callable[[dict], None]]]] = [
        (name[: -len("-configuration.yaml")], name, None)
        for name in sorted(os.listdir(cfg.SHIPPED_CONFIG_PATH))
        if name.endswith("-configuration.yaml") and "remote" not in name
    ]
    rows.append((OWN_ORIENTATION, "sim-iflm-configuration.yaml", _own_orientation))
    return rows


def session(shipped: str, change: Optional[Callable[[dict], None]]):
    """A Demo microscope on a shipped configuration, changed if asked."""
    with open(os.path.join(cfg.SHIPPED_CONFIG_PATH, shipped)) as f:
        data = yaml.safe_load(f)
    data["info"]["manufacturer"] = "Demo"
    data.setdefault("sim", {}).update(PROBED.get(shipped, {}))
    if change is not None:
        change(data)
    path = os.path.join(tempfile.mkdtemp(), shipped)
    with open(path, "w") as f:
        yaml.safe_dump(data, f)
    microscope, _ = utils.setup_session(config_path=path)
    if change is _own_orientation:
        microscope.rotation_centre = OWN_CENTRE
    return microscope


def tree_of(microscope) -> StageTree:
    """The tree for a microscope, read from what it already states."""
    return StageTree.from_microscope(microscope)


def _gap(a: FibsemStagePosition, b: FibsemStagePosition) -> float:
    return max(abs(getattr(a, k) - getattr(b, k)) for k in "xyz") / UM


def _try(convert, *args) -> Optional[FibsemStagePosition]:
    """Today's answer, or None where today's code refuses the conversion."""
    try:
        return convert(*args)
    except ValueError:
        return None


def _held(movement, names) -> Dict[str, List[FibsemStagePosition]]:
    """Each site, held at the beams in each orientation, by today's code."""
    sem = movement.orientation("SEM")
    held: Dict[str, List[FibsemStagePosition]] = {name: [] for name in names}
    for x, y in SITES:
        site = FibsemStagePosition(x=x, y=y, z=4 * MM, r=sem.r, t=sem.t)
        for name in names:
            convert = movement.target_position
            at = (
                site
                if name == "SEM"
                else _try(convert, copy.deepcopy(site), name, BEAMS)
            )
            if at is not None:
                held[name].append(at)
    return held


def _half_or_no_turn(a: float, b: float) -> bool:
    turn = abs(math.degrees(math.remainder(a - b, 2 * math.pi)))
    return min(turn, abs(turn - 180)) < 1e-6


def collect(microscope) -> Dict[str, dict]:
    """Every operation both ways: today's values, and the largest gap to the tree."""
    with stage_model(False):  # "today" is today's rules, whatever the process runs on
        return _collect(microscope)


def _collect(microscope) -> Dict[str, dict]:
    movement = microscope.stage_movement
    geometry = microscope.hardware_geometry()
    tree = tree_of(microscope)
    names = [n for n in ("SEM", "FIB", "MILLING", "FM") if n in movement.orientations]
    held = _held(movement, names)
    cells: Dict[str, dict] = {key: _cell() for key, _ in OPERATIONS}

    for a in names:
        for b in names:
            if a == b:
                continue
            for position in held[a]:
                convert = movement.target_position
                today = _try(convert, copy.deepcopy(position), b, BEAMS)
                if today is not None:
                    model = tree.move_to_view(position, (today.r, today.t))
                    _add(cells["orientation"], today, model)

    for a in names:
        for position in held[a]:
            today = _try(movement.to_device, copy.deepcopy(position), "FM")
            if today is None:
                continue
            model = tree.move_to_view(position, (today.r, today.t), "FM")
            exact = math.isclose(today.t, tree.devices["FM"].tilt, abs_tol=1e-9)
            _add(cells["device"], today, model, None if exact else "tilt")

    todays = StageModel.from_geometry(geometry)
    views = (0.0, math.radians(geometry.fib_column_tilt), tree.devices["FM"].view_tilt)
    for name in names:
        r, t = movement.orientation(name).r, movement.orientation(name).t
        for view in views:
            for dx, dy in STEPS:
                try:
                    today = in_plane_slide(todays, dx, dy, view, r, t)
                    model = tree.move_along_sample(dx, dy, view, r, t)
                except np.linalg.LinAlgError:
                    continue
                gap = max(abs(p - q) for p, q in zip(today, model)) / UM
                reason = (
                    None if _half_or_no_turn(r, tree.rotation_reference) else "pitch"
                )
                _record(cells["step"], list(today), gap, reason)

    for base_name, beam in (("SEM", BeamType.ELECTRON), ("FIB", BeamType.ION)):
        if not held[base_name]:
            continue
        base = held[base_name][0]
        projection = BeamStageProjection(geometry, beam, scan_rotation=0.0)
        view = projection._view_tilt()
        flip = _image_y_flip(geometry, view, base.r, base.t)
        for a in names:
            for position in held[a]:
                today = projection.to_plane(position, base)
                x, y = tree.project(position, base, view)
                gap = math.dist(today, (x, -flip * y)) / UM
                reason = None if _half_or_no_turn(position.r, base.r) else "turn"
                _record(cells["image"], list(today), gap, reason)

    plane = StagePlane.build(microscope, z=4 * MM)
    if plane is not None:
        for a in names:
            for position in held[a]:
                at_fm = _try(movement.to_device, copy.deepcopy(position), "FM")
                for drawn in filter(None, (position, at_fm)):
                    today = plane.point(drawn)
                    x, y = tree.project(drawn, plane.origin, 0.0)
                    _record(cells["map"], list(today), math.dist(today, (x, -y)) / UM)

    _milling(movement, tree, cells["milling"])
    today = movement.stage_poses()
    with stage_model(True):
        model = movement.stage_poses()
    for name, at in today.items():
        gap = max(abs(at.r - model[name].r), abs(at.t - model[name].t))
        _record(cells["table"], [at.r, at.t], math.degrees(gap) * 1e3)
    return cells


def _milling(movement, tree, cell) -> None:
    """The milling angle at a spread of orientations, and the tilt for a milling
    angle, by today's code and with the tree on."""
    sem = movement.orientation("SEM")
    turns = OFF_REFERENCE if tree.has_rotation else (0.0,)
    for turn in turns:
        r = sem.r + math.radians(turn)
        for tilt in (-10.0, 7.0, 20.0, 35.0, 52.0):
            at = FibsemStagePosition(r=r, t=math.radians(tilt))
            today = movement.current_milling_angle(at)
            with stage_model(True):
                model = movement.current_milling_angle(at)
            _record(cell, [today], abs(today - model) * 1e3)
        for angle in MILLING_ANGLES:
            today = movement._tilt_for_milling_angle(angle, r, sem.t)
            with stage_model(True):
                model = movement._tilt_for_milling_angle(angle, r, sem.t)
            gap = math.degrees(abs(today - model)) * 1e3
            _record(cell, [today], gap, None if turn == 0.0 else "search")


def _cell() -> dict:
    return {"today": [], "gap_um": 0.0, "cases": 0, "reasons": {}}


def _add(cell, today, model, reason=None) -> None:
    values = [getattr(today, k) for k in "xyzrt"]
    _record(cell, values, _gap(today, model), reason)


def _record(cell, today, gap, reason=None) -> None:
    cell["today"].append([round(float(v), 12) for v in today])
    cell["cases"] += 1
    cell["gap_um"] = max(cell["gap_um"], round(gap, 4))
    if gap > MATCH_UM:
        key = reason or "unexplained"
        cell["reasons"][key] = max(cell["reasons"].get(key, 0.0), round(gap, 4))


REASONS = {
    "pitch": (
        "open",
        "Sign of the surface's pitch (its turn about y, which tilts it along image "
        "x) away from the reference rotation. The tree turns the surface the way a "
        "change of orientation turns a site; today's step turns it the other way. "
        "To settle at the instrument.",
    ),
    "turn": (
        "fixed",
        "Today's image projection ignores a rotation that is not a half turn, so the "
        "site is drawn mirrored through the rotation centre. The tree turns it.",
    ),
    "tilt": (
        "differs",
        "The device's travel is stated at its own tilt. At another tilt the tree "
        "tilts the travel with the stage; today's adds it unchanged.",
    ),
    "search": (
        "fixed",
        "Away from the reference rotation today's tilt for a milling angle is "
        "searched for in steps of 0.05 degrees, between -90 and 90. The tree "
        "solves for it.",
    ),
    "unexplained": ("differs", "Not explained yet."),
}
LABELS = {
    "match": "matches",
    "fixed": "fixes a known bug",
    "open": "open question",
    "differs": "differs",
    "none": "not covered",
}


def status(cell: dict, unit: str = "um") -> Tuple[str, str]:
    """A cell's class and the sentence that explains it."""
    if not cell["cases"]:
        return "none", "No case for this configuration."
    if not cell["reasons"]:
        return "match", f"{cell['cases']} cases, all within {MATCH_UM} {unit}."
    order = ("unexplained", "pitch", "tilt", "turn", "search")
    worst = next(key for key in order if key in cell["reasons"])
    kind, why = REASONS[worst]
    notes = [
        f"{REASONS[key][1]} Up to {gap:g} {unit}."
        for key, gap in cell["reasons"].items()
        if key != worst
    ]
    return kind, " ".join([f"{why} Up to {cell['reasons'][worst]:g} {unit}.", *notes])


def _unit(key: str) -> str:
    return "thousandths of a degree" if key in ANGLES else "um"


def board(rows: Dict[str, Dict[str, dict]]) -> str:
    """The parity board, as one self-contained page."""
    head = "".join(f"<th>{html.escape(title)}</th>" for _, title in OPERATIONS)
    body = []
    for label, cells in rows.items():
        tds = []
        for key, _ in OPERATIONS:
            kind, why = status(cells[key], _unit(key))
            tds.append(
                f'<td class="{kind}" title="{html.escape(why)}"><b>{LABELS[kind]}</b>'
                f"<span>{html.escape(why)}</span></td>"
            )
        body.append(f"<tr><th>{html.escape(label)}</th>{''.join(tds)}</tr>")
    counts = {kind: 0 for kind in LABELS}
    for cells in rows.values():
        for key, _ in OPERATIONS:
            counts[status(cells[key])[0]] += 1
    summary = " · ".join(f"{n} {LABELS[kind]}" for kind, n in counts.items() if n)
    callers = "".join(
        f"<tr><td>{html.escape(what)}</td><td><code>{html.escape(where)}</code></td>"
        f"<td>{html.escape(note)}</td></tr>"
        for what, where, note in CALLERS
    )
    return _PAGE.format(head=head, body="".join(body), summary=summary, callers=callers)


# What runs on the tree when FIBSEM_STAGE_MODEL=1: (what, where, what changes).
CALLERS = (
    (
        "Draw a position on a beam image",
        "BeamStageProjection.to_plane",
        "Any rotation between the position and the image is turned, not only a "
        "half turn.",
    ),
    (
        "Draw a position on a saved overview",
        "tiling.reprojection.calculate_reprojected_stage_position2",
        "The same, from the geometry the image carries. An image saved without "
        "its geometry keeps today's path.",
    ),
    (
        "Draw a position on an FM image",
        "fm.reprojection.project_stage_position",
        "Same result within one orientation. A live view knows where the objective "
        "focuses; an image read from disk does not yet.",
    ),
    (
        "Draw a position on the stage map",
        "StagePlane.point",
        "Same result; the map's own turn is no longer needed.",
    ),
    (
        "Click to move, stable moves, tiles",
        "movement.image_to_stage_delta, view_corrected_stage_movement",
        "Same result by default. FIBSEM_STAGE_MODEL_PITCH=rigid turns the surface "
        "the way sites turn, the open question.",
    ),
    (
        "Change orientation",
        "orientations.repose",
        "The site stays under the beams through any rotation, by the position's "
        "own recorded rotation. Today a few degrees are left as slop unless a "
        "caller asks.",
    ),
    (
        "Milling angle of a position, and the tilt for a milling angle",
        "orientations.milling_angle_at, tilt_for_milling_angle",
        "Same angle. The tilt is solved for, where today it is searched for in "
        "steps of 0.05 degrees away from the reference rotation.",
    ),
    (
        "The SEM, FIB and FM orientations of a stage",
        "devices.stage.rotating_stage_poses, flip_stage_poses",
        "Same table, worked out as the tilt at which the surface faces each column.",
    ),
    (
        "Restore coincidence from an offset seen in the FIB",
        "movement.vertical_move_delta",
        "Same move, as a move along the electron view. Works for any two views "
        "that do not look along the same line.",
    ),
    (
        "Which device the stage is at (shadow only)",
        "StageMovement.current_device",
        "Nothing changes: today's answer is always the one used, since it feeds "
        "the guards. The tree is asked beside it and a different answer is logged.",
    ),
)


_PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Stage model parity board</title>
<style>
:root {{ color-scheme: light dark; }}
body {{ font: 14px/1.45 system-ui, sans-serif; margin: 24px; }}
table {{ border-collapse: collapse; width: 100%; }}
th, td {{ border: 1px solid #8884; padding: 8px 10px; text-align: left;
  vertical-align: top; }}
td span {{ display: block; font-size: 12px; opacity: .8; margin-top: 2px; }}
td.match b {{ color: #2a8a4a; }} td.fixed b {{ color: #2f6fd0; }}
td.open b {{ color: #c07a00; }} td.differs b {{ color: #c03030; }}
td.none b {{ opacity: .5; }}
h2 {{ font-size: 16px; margin-top: 28px; }}
</style></head><body>
<h1>Stage model parity board</h1>
<p>Each cell compares the stage tree with the code that runs today, for one
configuration and one operation. {summary}.</p>
<table><thead><tr><th>Configuration</th>{head}</tr></thead>
<tbody>{body}</tbody></table>
<h2>What runs on the tree</h2>
<p>Off by default. With <code>FIBSEM_STAGE_MODEL=1</code> these callers take their
geometry from the tree; today's code stays in place beside them.</p>
<table><thead><tr><th>Operation</th><th>Where</th><th>What changes</th></tr></thead>
<tbody>{callers}</tbody></table>
<p>Every configuration runs on the Demo driver, so driver-reported facts are the
Demo's. The last row is an offset FM with its own orientation, three degrees from the
FIB's.</p>
</body></html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--golden", help="write today's outputs to this JSON file")
    parser.add_argument("--board", help="write the parity board to this HTML file")
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    rows = {
        label: collect(session(shipped, change))
        for label, shipped, change in configurations()
    }
    if args.golden:
        golden = {
            label: {key: cell["today"] for key, cell in cells.items()}
            for label, cells in rows.items()
        }
        with open(args.golden, "w") as f:
            json.dump(golden, f, sort_keys=True, separators=(",", ":"))
            f.write("\n")
    if args.board:
        with open(args.board, "w") as f:
            f.write(board(rows))
    for label, cells in rows.items():
        print(label, {key: status(cells[key])[0] for key, _ in OPERATIONS})


if __name__ == "__main__":
    main()
