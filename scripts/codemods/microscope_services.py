"""Move calls off `FibsemMicroscope`'s forwarding methods onto the service or device
that does the work.

    python scripts/codemods/microscope_services.py [PATH ...]   # default: the repo

`microscope.stable_move(...)` becomes `microscope.stage_movement.stable_move(...)`,
`microscope.run_milling()` becomes `microscope.milling.run()`, and so on, from the
`RENAMES` table below. Only calls on a receiver named `microscope` or `scope` (or an
attribute ending in one of those, `self.microscope`) are changed; a call on another
name is listed at the end so it can be moved by hand.

A rule can rename a keyword argument too, where the service names it differently
(`get_stage_orientation(stage_position=p)` becomes `stage_orientation(position=p)`).

Run `ruff format` on the changed files after it. Run it again on a branch made
before the change to move the calls that branch added: it is idempotent.
"""

from __future__ import annotations

import ast
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

SKIP_DIRS = {".git", "external", "node_modules", "build", "dist", ".venv", "venv"}
# The forwards themselves, which stay for one minor release, and the tests that pin
# what the old calls do (they keep making them until the forwards go).
SKIP_FILES = {
    "fibsem/microscope.py",
    "scripts/codemods/microscope_services.py",
    # driver code whose vendor calls the tests pin: it keeps the forwards' path
    "fibsem/drivers/autoscript/devices.py",
    "fibsem/drivers/tescan/devices.py",
    "tests/test_microscope_contract.py",
    "tests/test_beam_resolution_choices.py",
    "tests/test_imaging_service.py",
    "tests/test_acquire_image_api.py",
    "tests/drivers/odemis/test_odemis_microscope.py",
    "tests/drivers/odemis/test_odemis_devices.py",
    "tests/drivers/odemis/test_odemis_vertical_move.py",
    "tests/drivers/tescan/test_tescan_imaging.py",
    "tests/drivers/tescan/test_tescan_no_control.py",
    "tests/fixtures/autoscript_beam_parity.py",
    "tests/fixtures/autoscript_fm_parity.py",
    "tests/fixtures/autoscript_imaging_parity.py",
    "tests/fixtures/autoscript_milling_parity.py",
    "tests/fixtures/autoscript_parts_parity.py",
    "tests/fixtures/autoscript_spot_burn_parity.py",
    "tests/fixtures/autoscript_stage_parity.py",
}
RECEIVER = re.compile(r"(^|\.|_)(microscope|scope)$")
# Other names a microscope goes by, checked by hand: a service's parent, and the
# test fixtures and locals that hold one.
OTHER_RECEIVERS = {
    "self.parent",
    "m",
    "remote",
    "offset",
    "offset_fm",
    "traced",
    "new",
    "electron_only",
    "compustage",
    "compustage_fm",
    "at_sem",
    "iflm",
    "site",
    "pretilted",
    "stale_microscope",
    "demo",
    "aquilos",
    "arctis",
    "at_a_known_height",
    "first",
    "ripped",
    "probe",
    "m_default",
    "m_relaxed",
    "m0",
    "m180",
    "bound",
    "scope[1]",
}


@dataclass(frozen=True)
class Rule:
    service: str
    method: str
    keywords: Dict[str, str] = field(default_factory=dict)
    # text added after the call: `estimate_milling_time()` returns the seconds
    suffix: str = ""
    # the call's arguments are wrapped: `draw_pattern(p)` draws `[p]`
    wrap_first_in_list: bool = False


_MOVE = "stage_movement"
RENAMES: Dict[str, Rule] = {
    # stage movement
    "stable_move": Rule(_MOVE, "stable_move"),
    "vertical_move": Rule(_MOVE, "vertical_move"),
    "project_stable_move": Rule(_MOVE, "project_stable_move"),
    "move_to_orientation": Rule(_MOVE, "move_to_orientation"),
    "safe_absolute_stage_movement": Rule(_MOVE, "safe_absolute_stage_movement"),
    "is_close_to_milling_angle": Rule(_MOVE, "is_close_to_milling_angle"),
    "move_to_milling_angle": Rule(_MOVE, "move_to_milling_angle"),
    "project_fm_stable_move": Rule(_MOVE, "project_fm_stable_move"),
    "fm_stable_move": Rule(_MOVE, "fm_stable_move"),
    "to_device": Rule(_MOVE, "to_device"),
    "explain_imaging_state": Rule(_MOVE, "explain_imaging_state"),
    "move_to_device": Rule(_MOVE, "move_to_device"),
    "is_at_device": Rule(_MOVE, "is_at_device"),
    "get_device_origin": Rule(_MOVE, "device_origin"),
    "get_device_imaging_state": Rule(_MOVE, "device_imaging_state"),
    "get_target_position": Rule(_MOVE, "target_position"),
    "get_stage_orientation": Rule(
        _MOVE, "stage_orientation", {"stage_position": "position"}
    ),
    "get_current_milling_angle": Rule(
        _MOVE, "current_milling_angle", {"stage_position": "position"}
    ),
    "get_orientation": Rule(_MOVE, "orientation", {"orientation": "name"}),
    # the stage device: its moves return where the stage ended up, as these did
    "get_stage_position": Rule("stage", "position.get_value"),
    "move_stage_absolute": Rule("stage", "move_absolute"),
    "move_stage_relative": Rule("stage", "move_relative"),
    # milling
    "setup_milling": Rule("milling", "setup", {"mill_settings": "settings"}),
    "run_milling": Rule("milling", "run"),
    "finish_milling": Rule("milling", "finish"),
    "start_milling": Rule("milling", "start"),
    "pause_milling": Rule("milling", "pause"),
    "resume_milling": Rule("milling", "resume"),
    "draw_patterns": Rule("milling", "draw"),
    "draw_pattern": Rule(
        "milling", "draw", {"pattern": "patterns"}, wrap_first_in_list=True
    ),
    "estimate_milling_time": Rule("milling", "estimate_time", suffix='["seconds"]'),
    # imaging
    "autocontrast": Rule("imaging", "autocontrast"),
    "auto_focus": Rule("imaging", "auto_focus"),
    # the instrument's own: `Instrument.get_state` and `set_state`
    "get_microscope_state": Rule("", "get_state"),
    "set_microscope_state": Rule("", "set_state"),
}


# Calls rebuilt whole, from their arguments, rather than renamed: the beam wrappers
# become the beam device's parameter or command, and `acquire_image` the imaging
# service's `acquire`. Each entry: the method's parameters in order, with defaults,
# and a function of (receiver, arguments by name, whether the call is a statement)
# giving the new text. A value of None in the arguments means not given.

_NOT_GIVEN = object()


def _beam(receiver: str, beam_type: str) -> str:
    if beam_type == "BeamType.ELECTRON":
        return f"{receiver}.electron"
    if beam_type == "BeamType.ION":
        return f"{receiver}.ion"
    return f"{receiver}.beams[{beam_type}]"


def _get(param: str):
    def build(r, a, statement):
        return f"{_beam(r, a['beam_type'])}.{param}.value"

    return build


def _set(value: str, param: str):
    def build(r, a, statement):
        target = f"{_beam(r, a['beam_type'])}.{param}"
        if statement:
            return f"{target}.value = {a[value]}"
        return f"{target}.set_value({a[value]})"

    return build


def _command(command: str, *args: str):
    def build(r, a, statement):
        inner = ", ".join(a[x] for x in args if a[x] is not None)
        return f"{_beam(r, a['beam_type'])}.{command}({inner})"

    return build


_NOT_IMAGE_SETTINGS = re.compile(r"channel|\bch\b|\bchannels?\b")


def _acquire(r, a, statement):
    # The FM's `acquire_image(channel_settings)` shares the name: a call given no
    # settings or beam type, or a channel, is the FM's and is left alone.
    if a["image_settings"] is None and a["beam_type"] is None:
        return None
    if a["image_settings"] is not None and _NOT_IMAGE_SETTINGS.search(
        a["image_settings"]
    ):
        return None
    parts = []
    if a["beam_type"] is not None:
        parts.append(a["beam_type"])
    if a["image_settings"] is not None:
        parts.append(f"image_settings={a['image_settings']}")
    return f"{r}.imaging.acquire({', '.join(parts)})"


BT = ("beam_type", None)
_GETTERS = {
    "get_beam_current": "current",
    "get_beam_voltage": "voltage",
    "get_resolution": "resolution",
    "get_field_of_view": "hfw",
    "get_working_distance": "working_distance",
    "get_dwell_time": "dwell_time",
    "get_stigmation": "stigmation",
    "get_beam_shift": "shift",
    "get_scan_rotation": "scan_rotation",
    "get_detector_type": "detector_type",
    "get_detector_mode": "detector_mode",
    "get_detector_contrast": "detector_contrast",
    "get_detector_brightness": "detector_brightness",
    "get_preset": "preset",
    "is_on": "on",
    "is_blanked": "blanked",
}
_SETTERS = {
    "set_beam_current": ("current", "current"),
    "set_beam_voltage": ("voltage", "voltage"),
    "set_resolution": ("resolution", "resolution"),
    "set_field_of_view": ("hfw", "hfw"),
    "set_working_distance": ("wd", "working_distance"),
    "set_dwell_time": ("dwell_time", "dwell_time"),
    "set_stigmation": ("stigmation", "stigmation"),
    "set_beam_shift": ("shift", "shift"),
    "set_scan_rotation": ("rotation", "scan_rotation"),
    "set_detector_type": ("detector_type", "detector_type"),
    "set_detector_mode": ("mode", "detector_mode"),
    "set_detector_contrast": ("contrast", "detector_contrast"),
    "set_detector_brightness": ("brightness", "detector_brightness"),
    "set_preset": ("preset", "preset"),
}

CALLS: Dict[str, Tuple[Tuple[Tuple[str, Optional[str]], ...], object]] = {
    **{name: ((BT,), _get(param)) for name, param in _GETTERS.items()},
    **{
        name: (((value, None), BT), _set(value, param))
        for name, (value, param) in _SETTERS.items()
    },
    "blank": ((BT,), _command("blank")),
    "unblank": ((BT,), _command("unblank")),
    "turn_on": ((BT,), _command("turn_on")),
    "turn_off": ((BT,), _command("turn_off")),
    "beam_shift": (
        (("dx", None), ("dy", None), ("beam_type", "BeamType.ION")),
        _command("shift_by", "dx", "dy"),
    ),
    "set_reduced_area_scanning_mode": (
        (("reduced_area", None), BT),
        _command("reduced_area", "reduced_area"),
    ),
    "set_full_frame_scanning_mode": ((BT,), _command("full_frame")),
    "get_imaging_settings": ((BT,), _command("image_settings")),
    "acquire_image": (
        (("image_settings", None), ("beam_type", None)),
        _acquire,
    ),
}


def _dotted(rule: Rule) -> str:
    return f".{rule.service}.{rule.method}" if rule.service else f".{rule.method}"


def _offsets(source: str) -> List[int]:
    starts = [0]
    for line in source.splitlines(keepends=True):
        starts.append(starts[-1] + len(line))
    return starts


def _pos(starts: List[int], line: int, col: int) -> int:
    return starts[line - 1] + col


def _edits(
    source: str, tree: ast.AST, path: str
) -> Tuple[List[Tuple[int, int, str]], List[str]]:
    starts = _offsets(source)
    edits: List[Tuple[int, int, str]] = []
    skipped: List[str] = []
    statements = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Expr)}
    called = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    # A reference that isn't called (a callback, a test's patch `microscope.x = f`)
    # is renamed like a call; one whose rule changes the call itself is listed.
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Attribute)
            and id(node) not in called
            and node.attr in RENAMES
        ):
            continue
        receiver = (ast.get_source_segment(source, node.value) or "").replace(" ", "")
        if not (RECEIVER.search(receiver) or receiver in OTHER_RECEIVERS):
            continue
        rule = RENAMES[node.attr]
        if rule.suffix or rule.wrap_first_in_list or rule.keywords:
            skipped.append(
                f"{path}:{node.lineno}: {receiver}.{node.attr} (reference, by hand)"
            )
            continue
        edits.append(
            (
                _pos(starts, node.value.end_lineno, node.value.end_col_offset),
                _pos(starts, node.end_lineno, node.end_col_offset),
                _dotted(rule),
            )
        )
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and (node.func.attr in RENAMES or node.func.attr in CALLS)
        ):
            continue
        receiver = ast.get_source_segment(source, node.func.value) or ""
        receiver = receiver.replace(" ", "")
        if not (RECEIVER.search(receiver) or receiver in OTHER_RECEIVERS):
            skipped.append(f"{path}:{node.lineno}: {receiver}.{node.func.attr}")
            continue
        if node.func.attr in CALLS:
            text = _rebuilt(source, node, receiver, id(node) in statements)
            if text is None:
                skipped.append(
                    f"{path}:{node.lineno}: {receiver}.{node.func.attr} (by hand)"
                )
                continue
            edits.append(
                (
                    _pos(starts, node.lineno, node.col_offset),
                    _pos(starts, node.end_lineno, node.end_col_offset),
                    text,
                )
            )
            continue
        rule = RENAMES[node.func.attr]
        # the method name: from the end of the receiver to the end of the attribute
        name_start = _pos(
            starts, node.func.value.end_lineno, node.func.value.end_col_offset
        )
        name_end = _pos(starts, node.func.end_lineno, node.func.end_col_offset)
        edits.append((name_start, name_end, _dotted(rule)))
        for kw in node.keywords:
            if kw.arg in rule.keywords:
                k = _pos(starts, kw.lineno, kw.col_offset)
                edits.append((k, k + len(kw.arg), rule.keywords[kw.arg]))
        wrapped = (
            node.args[0]
            if node.args
            else next(
                (kw.value for kw in node.keywords if kw.arg in rule.keywords), None
            )
        )
        if rule.wrap_first_in_list and wrapped is not None:
            a = wrapped
            a0 = _pos(starts, a.lineno, a.col_offset)
            a1 = _pos(starts, a.end_lineno, a.end_col_offset)
            edits.append((a0, a0, "["))
            edits.append((a1, a1, "]"))
        if rule.suffix:
            end = _pos(starts, node.end_lineno, node.end_col_offset)
            edits.append((end, end, rule.suffix))
    return edits, skipped


def _rebuilt(
    source: str, node: ast.Call, receiver: str, statement: bool
) -> Optional[str]:
    """The new text of a CALLS call, or None when it can't be rebuilt (a *args or
    **kwargs, an unknown keyword, or a required argument missing)."""
    params, build = CALLS[node.func.attr]
    names = [p for p, _ in params]
    given: Dict[str, Optional[str]] = {p: None for p in names}
    if any(isinstance(a, ast.Starred) for a in node.args) or len(node.args) > len(
        names
    ):
        return None
    for name, arg in zip(names, node.args):
        given[name] = ast.get_source_segment(source, arg)
    for kw in node.keywords:
        if kw.arg not in given:
            return None
        given[kw.arg] = ast.get_source_segment(source, kw.value)
    for name, default in params:
        if given[name] is None and default is not None:
            given[name] = default
    if node.func.attr != "acquire_image":
        if any(given[p] is None for p in names):
            return None
    if any(v is not None and "\n" in v for v in given.values()):
        given = {
            k: (None if v is None else " ".join(v.split())) for k, v in given.items()
        }
    return build(receiver, given, statement)


# `monkeypatch.setattr(microscope, "stable_move", fake)`, `patch.object(...)` and a
# test's own spy helpers, `_spy(microscope, "run_milling")`: a patch of a moved
# method patches it where it is now, `microscope.stage_movement`.
_PATCHED = re.compile(
    r"(?P<head>\b[\w.]+\(\s*)(?P<target>[\w.]+)(?P<sep>\s*,\s*)"
    r"(?P<q>[\"'])(?P<name>\w+)(?P=q)"
)
# A spy or patch of the imaging call, which is the imaging service's now.
_PATCHED_CALLS = {"acquire_image": "imaging.acquire"}


def _patches(source: str, rel: str) -> Tuple[str, List[str]]:
    """*source* with each patch of a moved method aimed at its new place, and the
    patches left for review (a beam method, or a receiver that isn't a microscope)."""
    skipped: List[str] = []

    def aim(match: "re.Match[str]") -> str:
        name, target = match["name"], match["target"]
        if name not in RENAMES and name not in CALLS:
            return match[0]
        if match["head"].rstrip("( \n").endswith(("getattr", "hasattr")):
            return match[0]  # a lookup, not a patch: by hand
        line = source.count("\n", 0, match.start()) + 1
        rule = RENAMES.get(name)
        receiver_ok = RECEIVER.search(target) or target in OTHER_RECEIVERS
        if receiver_ok and name in _PATCHED_CALLS:
            dotted = _PATCHED_CALLS[name]
        elif rule is None or not receiver_ok or rule.suffix or rule.wrap_first_in_list:
            if receiver_ok:
                skipped.append(f"{rel}:{line}: patch of {target}.{name} (by hand)")
            return match[0]
        else:
            dotted = _dotted(rule).lstrip(".")
        owner, _, method = dotted.rpartition(".")
        new_target = f"{target}.{owner}" if owner else target
        return (
            f"{match['head']}{new_target}{match['sep']}{match['q']}{method}{match['q']}"
        )

    return _PATCHED.sub(aim, source), skipped


def convert(path: Path, root: Path) -> Tuple[bool, List[str]]:
    source = path.read_text()
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False, [f"{path}: does not parse"]
    rel = str(path.relative_to(root))
    changed = False
    # A rebuilt call can hold another call that moves (in its arguments): each pass
    # applies the edits that don't overlap and the next pass finds the rest.
    while True:
        edits, skipped = _edits(source, tree, rel)
        if not edits:
            break
        taken: List[Tuple[int, int, str]] = []
        for start, end, text in sorted(edits, key=lambda e: (e[0], -e[1])):
            if any(start < t_end and t_start < end for t_start, t_end, _ in taken):
                continue
            taken.append((start, end, text))
        for start, end, text in sorted(taken, key=lambda e: (e[0], e[1]), reverse=True):
            source = source[:start] + text + source[end:]
        tree = ast.parse(source)
        changed = True
    source, left = _patches(source, rel)
    skipped.extend(left)
    if source != path.read_text():
        changed = True
    if changed:
        path.write_text(source)
    return changed, skipped


def _files(paths: List[Path], root: Path) -> List[Path]:
    found = []
    for p in paths:
        if p.is_file():
            found.append(p)
            continue
        for f in p.rglob("*.py"):
            if SKIP_DIRS.intersection(f.relative_to(root).parts):
                continue
            found.append(f)
    return [f for f in found if str(f.relative_to(root)) not in SKIP_FILES]


def main(argv: Optional[List[str]] = None) -> int:
    root = Path(__file__).resolve().parents[2]
    args = [Path(a).resolve() for a in (argv if argv is not None else sys.argv[1:])]
    changed, skipped = 0, []
    for f in _files(args or [root], root):
        did, left = convert(f, root)
        changed += did
        skipped.extend(left)
    print(f"{changed} files changed")
    if skipped:
        print(f"{len(skipped)} calls left for review (receiver not a microscope):")
        for s in skipped:
            print("  " + s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
