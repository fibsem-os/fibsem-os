"""Simple mode over the App Server: the lamella as one shape, and the guided run.

What the web page's steps read and do. The shape is written to the lamella's
task configs where the session edits the experiment; a step starts an ordinary
run of the protocol's tasks, as the Run button would.
"""

from __future__ import annotations

import logging
import math
import os
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union

from fibsem.api.responses import Refusal, no_experiment, refused
from fibsem.applications.autolamella.run_edits import lamella_edit_refusal
from fibsem.applications.autolamella.simple import steps
from fibsem.applications.autolamella.simple.shape import (
    MILL,
    PLACE,
    POLISH,
    LamellaShape,
    is_customised,
    lamella_point,
    move_shape,
    read_shape,
    shape_stages,
    shaped_copy,
    supports_shape,
    write_shape,
)
from fibsem.applications.autolamella.task_outputs import (
    lamella_images,
    latest_task_image,
)
from fibsem.correlation.history import (
    LamellaCorrelation,
    correlation_dir,
    discover_project,
    recorded_image_basename,
)
from fibsem.milling.patterning.plotting import COLOURS
from fibsem.server.app_context import find_item
from fibsem.structures.attention import Attention
from fibsem.structures.image import FibsemImage
from fibsem.structures.settings import BeamType
from fibsem.workflows.changed import CONFIG
from fibsem.workflows.runner import ITEMS, RunRequest
from fibsem.workflows.task_configs import save_experiment

logger = logging.getLogger(__name__)

# A handle on the lamella: the shape field it changes, which way grows it (+1
# right or up), and how much the field changes per metre dragged.
HANDLES = {
    "left": ("width", -1, 2.0),
    "right": ("width", 1, 2.0),
    "top": ("trench_height", 1, 1.0),
    "bottom": ("trench_height", -1, 1.0),
    "band_top": ("rough_thickness", 1, 2.0),
    "band_bottom": ("rough_thickness", -1, 2.0),
}
SMALLEST = {
    "width": 1e-6,
    "trench_height": 0.5e-6,
    "rough_thickness": 0.2e-6,
    "final_thickness": 5e-9,
}
# The milling angle a lamella can be set to, in degrees.
ANGLES = (0.0, 90.0)
# Fields that are a size or a current: refused below zero.
POSITIVE = ("rough_depth", "polish_depth", "rough_current", "polish_current")

DECISIONS = ("approve", "skip", "clear")
STEPS = ("place", "through", "all")


def _number(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _shape_of(values: Dict[str, Any], start: LamellaShape) -> LamellaShape:
    """*start* with the given fields replaced, kept above the smallest sizes."""
    out = LamellaShape(**start.as_dict())
    for name, value in values.items():
        if name not in out.as_dict():
            raise ValueError(f"a lamella shape has no {name}")
        if isinstance(getattr(out, name), bool):
            if not isinstance(value, bool):
                raise ValueError(f"{name} must be true or false")
            setattr(out, name, value)
        else:
            setattr(out, name, _number(name, value))
    for name in POSITIVE:
        if getattr(out, name) is not None and getattr(out, name) <= 0:
            raise ValueError(f"{name} must be above zero")
    if not ANGLES[0] <= out.milling_angle <= ANGLES[1]:
        raise ValueError(f"milling_angle must be between {ANGLES[0]} and {ANGLES[1]}")
    for name, smallest in SMALLEST.items():
        setattr(out, name, max(smallest, getattr(out, name)))
    return out


def _corners(rect, centre, pixel) -> List[List[float]]:
    """A pattern rectangle's corners in image pixels (x right, y down)."""
    w, h = rect.width / 2, rect.height / 2
    a = float(rect.rotation or 0.0)
    cos, sin = math.cos(a), math.sin(a)
    out = []
    for dx, dy in ((-w, -h), (w, -h), (w, h), (-w, h)):
        x = rect.centre_x + dx * cos - dy * sin
        y = rect.centre_y + dx * sin + dy * cos
        out.append([centre[0] + x / pixel, centre[1] - y / pixel])
    return out


def outlines(configs, shape: LamellaShape, base, image) -> Dict[str, Any]:
    """Where the stages *shape* would write sit on *image*, in its pixels: one
    entry per enabled stage, in milling order, with the handles that resize the
    lamella as one."""
    pixel = float(image.metadata.pixel_size.x)
    height, width = image.data.shape[:2]
    centre = (width / 2, height / 2)
    shaped = shaped_copy(configs, shape, base)
    stages = []
    # Coloured by the stage's place, so turning one off keeps the others' colours.
    for i, stage in enumerate(shape_stages(shaped)):
        if not stage.enabled:
            continue
        rects = [r for r in stage.pattern.define() if hasattr(r, "width")]
        stages.append(
            {
                "name": stage.name,
                "colour": COLOURS[i % len(COLOURS)],
                "polygons": [_corners(r, centre, pixel) for r in rects],
            }
        )
    x, y = lamella_point(shaped)
    first = shape_stages(shaped)[0].pattern
    reach = (first.spacing / 2 + first.upper_trench_height, shape.rough_thickness / 2)
    where = {
        "left": (x - shape.width / 2, y),
        "right": (x + shape.width / 2, y),
        "top": (x, y + reach[0]),
        "bottom": (x, y - reach[0]),
        "band_top": (x, y + reach[1]),
        "band_bottom": (x, y - reach[1]),
    }
    return {
        "width": width,
        "height": height,
        "pixel_size": pixel,
        "point": [centre[0] + x / pixel, centre[1] - y / pixel],
        "stages": stages,
        "handles": [
            {
                "name": name,
                "at": [centre[0] + hx / pixel, centre[1] - hy / pixel],
                "field": HANDLES[name][0],
                "sign": HANDLES[name][1],
                "rate": HANDLES[name][2],
            }
            for name, (hx, hy) in where.items()
        ],
    }


def _fib_image(lamella):
    """The lamella's last FIB image, its patterns are placed on, and its file
    name among the lamella's outputs; or empty and None."""
    listed = [f for f in lamella_images(lamella, "_ib.tif") if "alignment" not in f]
    filename = latest_task_image(lamella, "_ib.tif") or (listed[-1] if listed else "")
    if not filename:
        return "", None
    try:
        return filename, FibsemImage.load(os.path.join(lamella.path, filename))
    except Exception:  # noqa: BLE001 - a broken file: nothing to draw on
        logger.debug("could not load a lamella image", exc_info=True)
        return "", None


def _xy(coordinates) -> List[List[float]]:
    return [[c.point.x, c.point.y] for c in coordinates]


def _xyz(coordinates) -> List[List[float]]:
    return [[c.point.x, c.point.y, c.point.z] for c in coordinates]


def correlation_start(lamella, root: str) -> Dict[str, Any]:
    """What the lamella's correlation starts from: its last run's images and
    points when it has one (the points it kept), else its newest FM stack and
    the FIB image its fiducials would be on (the spot-burn task's final one,
    else the last final one, else its last). Paths are relative to the experiment folder at *root*."""

    def rel(path: Optional[str]) -> Optional[str]:
        return os.path.relpath(path, root) if path else None

    answer: Dict[str, Any] = {
        "fib": None,
        "fm": None,
        "run": None,
        "fib_points": [],
        "fm_points": [],
        "poi_points": [],
        "rms_error_px": None,
    }
    run = LamellaCorrelation.discover(correlation_dir(str(lamella.path))).latest()
    if run is not None:
        found = discover_project(run.path)
        data = run.state.input_data
        result = run.state.result
        # A task's image sits in its run folder, not the lamella's: find the
        # one the run records among the lamella's images.
        for key, recorded, suffixes in (
            ("fib", data.stored_fib_image_filename, ("_ib.tif",)),
            ("fm", data.stored_fm_image_filename, (".ome.tiff", ".ome.tif")),
        ):
            base = recorded_image_basename(recorded)
            if found[key] or not base:
                continue
            names = [n for x in suffixes for n in lamella_images(lamella, x)]
            hit = next((n for n in names if os.path.basename(n) == base), None)
            found[key] = os.path.join(str(lamella.path), hit) if hit else None
        answer.update(
            fib=rel(found["fib"]),
            fm=rel(found["fm"]),
            run=rel(run.path),
            fib_points=_xy(data.fib_coordinates),
            fm_points=_xyz(data.fm_coordinates),
            poi_points=_xyz(data.poi_coordinates),
            rms_error_px=None if result is None else result.rms_error,
        )
        return answer
    fm = lamella_images(lamella, ".ome.tiff") + lamella_images(lamella, ".ome.tif")
    fibs = [f for f in lamella_images(lamella, "_ib.tif") if "alignment" not in f]
    finals = [f for f in fibs if "final" in f.lower()]
    burns = [f for f in finals if "spot burn" in f.lower()]
    fib = (burns or finals or fibs or [None])[-1]
    folder = str(lamella.path)
    answer["fm"] = rel(os.path.join(folder, fm[-1])) if fm else None
    answer["fib"] = rel(os.path.join(folder, fib)) if fib else None
    return answer


class SimpleMode:
    """The simple-mode part of the AutoLamella App Server context."""

    _simple_approvals: Optional[steps.Approvals] = None

    if TYPE_CHECKING:  # given by AppContext, which this mixes into
        _experiment: Any
        _runner: Any
        _microscope: Any
        _session: Any
        _running: bool

        def _agent_call(self, call: Any, timeout: float = 30.0) -> Any: ...
        def _start_run(self, *args: Any, **kwargs: Any) -> Any: ...
        def record_event(self, kind: str, payload: Dict[str, Any]) -> None: ...

    # -- reading ----------------------------------------------------------

    def _approvals(self) -> steps.Approvals:
        if self._simple_approvals is None:
            self._simple_approvals = steps.Approvals()
        return self._simple_approvals.load(self._experiment)

    def simple_state(self) -> Union[Dict[str, Any], Refusal]:
        """The protocol's shape and steps, and every lamella's place in them."""
        experiment = self._experiment
        if experiment is None or experiment.task_protocol is None:
            return no_experiment()
        protocol = experiment.task_protocol
        base = protocol.task_config
        phases = steps.workflow_phases(experiment)
        approvals = self._approvals()
        default = read_shape(base)
        lamellae = []
        for lamella in experiment.positions:
            shape = read_shape(lamella.task_config)
            lamellae.append(
                {
                    "name": lamella.name,
                    "id": lamella.id,
                    "stage": steps.stage_of(lamella, phases),
                    "approved": lamella.id in approvals.approved,
                    "skipped": lamella.id in approvals.skipped,
                    "customised": default is not None
                    and is_customised(lamella.task_config, base),
                    "shape": shape.as_dict() if shape else None,
                    "placement": steps.placement_chip(
                        lamella, phases, approvals.approved, approvals.skipped
                    ).as_dict(),
                    "mill": steps.phase_chip(
                        lamella, phases, MILL, approvals.skipped
                    ).as_dict(),
                    "polish": steps.phase_chip(
                        lamella, phases, POLISH, approvals.skipped
                    ).as_dict(),
                    "review": steps.review_chip(
                        lamella, phases, approvals.skipped
                    ).as_dict(),
                }
            )
        return {
            "protocol": getattr(protocol, "name", "") or "",
            "supported": supports_shape(base),
            "shape": default.as_dict() if default else None,
            "phases": phases,
            "running": self._running,
            "lamellae": lamellae,
        }

    def simple_site(
        self, item_name: str, values: Optional[Dict[str, Any]] = None
    ) -> Union[Dict[str, Any], Refusal]:
        """The lamella's shape drawn on its last FIB image; with *values*, the
        shape they would make, saving nothing."""
        experiment = self._experiment
        lamella, why = find_item(experiment, item_name)
        if why is not None:
            return why
        if experiment.task_protocol is None:
            return no_experiment()
        base = experiment.task_protocol.task_config
        shape = read_shape(lamella.task_config)
        if shape is None:
            return refused("invalid", "This lamella has no rough and polishing trench.")
        try:
            shape = _shape_of(values or {}, shape)
        except (TypeError, ValueError) as error:
            return refused("invalid", str(error))
        filename, image = _fib_image(lamella)
        answer = {"shape": shape.as_dict(), "image": None, "outlines": None}
        if image is not None:
            answer["image"] = filename
            answer["outlines"] = outlines(lamella.task_config, shape, base, image)
        return answer

    def simple_correlation(self, item_name: str) -> Union[Dict[str, Any], Refusal]:
        """The images and points the lamella's Correlate tab opens with."""
        experiment = self._experiment
        lamella, why = find_item(experiment, item_name)
        if why is not None:
            return why
        return correlation_start(lamella, str(experiment.path))

    # -- editing ----------------------------------------------------------

    def _ion_currents(self) -> List[float]:
        """The FIB's currents, for later rough passes one step down; none
        without a microscope (they keep their own)."""
        microscope = self._microscope
        beam = None if microscope is None else microscope.beams.get(BeamType.ION)
        parameter = None if beam is None else beam.parameters.get("current")
        if parameter is None or parameter.choices is None:
            return []
        return [float(c) for c in parameter.choices]

    def _simple_edit(self, item_name: str, edit, what: str):
        """Run *edit(experiment, lamella)* where the session edits the
        experiment, refused while the run is on the lamella."""
        experiment = self._experiment
        lamella, why = find_item(experiment, item_name)
        if why is not None:
            return why
        busy = lamella_edit_refusal(self._runner, experiment, lamella, what)
        if busy:
            return refused("task_running", busy)

        def apply():
            edit(experiment, lamella)
            save_experiment(experiment, what)
            self._session.changed.emit(
                CONFIG, {"level": "item", "item_name": item_name, "simple": what}
            )

        self._agent_call(apply)
        return self.simple_site(item_name)

    def set_simple_shape(
        self, item_name: str, values: Dict[str, Any], dx: float = 0.0, dy: float = 0.0
    ) -> Union[Dict[str, Any], Refusal]:
        """Write the lamella's shape (and move it by *dx*, *dy* metres on its
        image); its approval is taken back, since what was approved changed."""
        experiment = self._experiment
        lamella, why = find_item(experiment, item_name)
        if why is not None:
            return why
        start = read_shape(lamella.task_config)
        if start is None:
            return refused("invalid", "This lamella has no rough and polishing trench.")
        try:
            shape = _shape_of(values, start)
            dx, dy = _number("dx", dx), _number("dy", dy)
        except (TypeError, ValueError) as error:
            return refused("invalid", str(error))
        currents = self._ion_currents()

        def edit(experiment, lamella):
            write_shape(
                lamella.task_config,
                shape,
                experiment.task_protocol.task_config,
                currents,
            )
            if dx or dy:
                move_shape(lamella.task_config, dx, dy)
            self._approvals().clear(lamella.id)

        return self._simple_edit(item_name, edit, "edit the lamella's shape")

    def set_simple_default(
        self, values: Dict[str, Any]
    ) -> Union[Dict[str, Any], Refusal]:
        """Write the protocol's shape: new lamellae, and those not placed and
        not customised, follow it."""
        experiment = self._experiment
        if experiment is None or experiment.task_protocol is None:
            return no_experiment()
        if self._running:
            return refused("task_running", "Change the default when the run ends.")
        base = experiment.task_protocol.task_config
        start = read_shape(base)
        if start is None:
            return refused("invalid", "The protocol has no rough and polishing trench.")
        try:
            shape = _shape_of(values, start)
        except (TypeError, ValueError) as error:
            return refused("invalid", str(error))

        currents = self._ion_currents()

        def apply():
            phases = steps.workflow_phases(experiment)
            follow = [
                lam
                for lam in experiment.positions
                if steps.stage_of(lam, phases) == steps.NEW
                and not is_customised(lam.task_config, base)
            ]
            write_shape(base, shape, base, currents)
            for lamella in follow:
                write_shape(lamella.task_config, shape, base, currents)
            save_experiment(experiment, "simple default", save_protocol=True)
            self._session.changed.emit(
                CONFIG, {"level": "protocol", "simple": "default"}
            )

        self._agent_call(apply)
        return self.simple_state()

    def decide_simple(
        self, item_name: str, decision: str
    ) -> Union[Dict[str, Any], Refusal]:
        """Approve a placement (mill it), skip it (leave it out) or clear either.
        An approval while the hands-off run goes joins that run."""
        if decision not in DECISIONS:
            return refused("invalid", f"decision is one of {', '.join(DECISIONS)}")
        experiment = self._experiment
        lamella, why = find_item(experiment, item_name)
        if why is not None:
            return why
        approvals = self._approvals()
        self._agent_call(lambda: getattr(approvals, decision)(lamella.id))
        if decision == "approve" and self._running:
            self._join_run(lamella)
        return self.simple_state()

    def _join_run(self, lamella) -> None:
        phases = steps.workflow_phases(self._experiment)
        if steps.stage_of(lamella, phases) != steps.PLACED:
            return
        tasks = tuple(phases[MILL]) + tuple(phases[POLISH])
        self._hands_off(tasks)
        request = RunRequest(kind=ITEMS, task_names=tasks, names=(lamella.name,))
        edit = self._agent_call(lambda: self._runner.add(request))
        if not edit.applied:
            # Not this run's kind, or nothing left of it: it runs next time.
            logger.info(
                "approval of %s waits for the next run: %s", lamella.name, edit.reason
            )

    # -- running ----------------------------------------------------------

    def start_simple(self, step: str) -> Union[Dict[str, Any], Refusal]:
        """Start a step: ``place`` runs placing on the lamellae waiting for it;
        ``through`` mills and polishes the approved ones, hands off; ``all``
        places, mills and polishes every lamella not left out, with no stop to
        check placements."""
        if step not in STEPS:
            return refused("invalid", f"step is one of {', '.join(STEPS)}")
        experiment = self._experiment
        if experiment is None or experiment.task_protocol is None:
            return no_experiment()
        phases = steps.workflow_phases(experiment)
        approvals = self._approvals()
        lamellae = list(experiment.positions)
        if step == "place":
            tasks = tuple(phases[PLACE])
            todo = steps.ready_for(PLACE, lamellae, phases, skipped=approvals.skipped)
        elif step == "through":
            tasks, todo = steps.through_todo(lamellae, phases, approvals)
        else:
            # Only lamellae not yet placed: the runner runs every task asked,
            # so one further on would be placed and milled again.
            tasks = tuple(phases[PLACE] + phases[MILL] + phases[POLISH])
            todo = steps.ready_for(PLACE, lamellae, phases, skipped=approvals.skipped)
        if not tasks or not todo:
            return refused("invalid", "No lamella is ready for this step.")
        before = self._hands_off(tasks)
        result = self._start_run(
            RunRequest(kind=ITEMS, task_names=tasks, names=tuple(l.name for l in todo)),
            15.0,
        )
        if isinstance(result, Refusal):
            self._restore_attention(before)
            return result
        self.record_event(
            "workflow_start",
            {"task_names": list(tasks), "item_names": [l.name for l in todo]},
        )
        if step == "all":

            def approve_all():
                for lamella in todo:
                    approvals.approve(lamella.id)

            self._agent_call(approve_all)
        return result

    def _hands_off(self, tasks) -> Dict[str, Attention]:
        """Set the run's tasks automated on this experiment's protocol: simple
        mode places, mills and polishes without stopping (a placement is
        checked after, at Site Setup), and full mode shows it. Answers what
        each changed task was before."""
        experiment = self._experiment
        protocol = experiment.task_protocol

        def apply() -> Dict[str, Attention]:
            before = {}
            for name in tasks:
                was = protocol.get_attention(name)
                if was is not Attention.automated and not protocol.set_attention(
                    name, Attention.automated
                ):
                    before[name] = was
            if before:
                save_experiment(experiment, "simple run", save_protocol=True)
                logger.info("Simple run: %s set to automated", ", ".join(before))
            return before

        return self._agent_call(apply)

    def _restore_attention(self, before: Dict[str, Attention]) -> None:
        """Undo `_hands_off` for a run that did not start."""
        if not before:
            return
        experiment = self._experiment
        protocol = experiment.task_protocol

        def apply():
            for name, attention in before.items():
                protocol.set_attention(name, attention)
            save_experiment(experiment, "simple run not started", save_protocol=True)

        self._agent_call(apply)
