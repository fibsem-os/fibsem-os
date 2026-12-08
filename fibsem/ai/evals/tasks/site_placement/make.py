"""A setup placement eval case from the simulator, keyed from the scene.

One site on a grid of cells, seen by the FIB at the milling angle, as the
Setup task sees it. The agent places the lamella: its centre on the FIB image,
with the trenches above and below it as the protocol sets them.

The key's target is the ok centre nearest the cell's centre (an answer within
the tolerance passes). A centre is ok where the scene runs the lamella's middle
line across a cell for most of its width, with the lamella off the grid bars,
the trenches at most a little onto them, and all of it inside the image; the
ok centres are worked out here only to pick the target, not kept.
"""

import logging
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

from fibsem.ai.evals.core.cases import FORMAT
from fibsem.ai.evals.sim.grid import TIER
from fibsem.ai.evals.tasks.site_correlation.make import _arctis, _FibMap
from fibsem.ai.evals.tasks.site_placement import task as placement_task
from fibsem.applications.autolamella.config import TASK_PROTOCOL_PATH
from fibsem.applications.autolamella.structures import AutoLamellaTaskProtocol
from fibsem.drivers.demo.sim import solid as sim_solid
from fibsem.drivers.demo.sim.scene import SampleScene
from fibsem.geometry.saved_images import stage_projector
from fibsem.structures.settings import BeamType, FibsemStagePosition, ImageSettings

logger = logging.getLogger(__name__)

MILLING_ANGLE = 15.0  # degrees
RESOLUTION = (1536, 1024)
HFW = 80e-6  # m
DWELL = 1e-6  # s
ON_CELL = 0.7  # of the lamella's middle line on a cell, to be ok
TRENCH_ON_BAR = 0.3  # of the trenches that may run onto a bar and still be ok
STEP = 2  # px between the centres the key tests

# as the case holds them; the agent's experiment holds them without
# experiment/, by the names the task's brief gives
IMAGE = placement_task.IMAGE
PATTERNS = placement_task.PATTERNS
TASK_CONFIG = placement_task.TASK_CONFIG
# the lamella tasks a placement case carries the configs of
TASK_TYPES = (
    "SELECT_MILLING_POSITION",
    "MILL_FIDUCIAL",
    "MILL_ROUGH",
    "MILL_POLISHING",
)


def _plain(value: Any) -> Any:
    """*value* without the folders a saved config names (``path``)."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items() if k != "path"}
    if isinstance(value, list):
        return [_plain(v) for v in value]
    return value


def lamella_task_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """A lamella's placement and milling task configs from all its configs
    (saved form, by task name)."""
    return {
        name: _plain(task)
        for name, task in (config or {}).items()
        if isinstance(task, dict) and task.get("task_type") in TASK_TYPES
    }


def shipped_task_config() -> Dict[str, Any]:
    """The shipped AutoLamella protocol's lamella task configs."""

    protocol = AutoLamellaTaskProtocol.load(TASK_PROTOCOL_PATH)
    return lamella_task_config(
        {name: task.to_dict() for name, task in protocol.task_config.items()}
    )


def neighbours_on_image(
    experiment: Dict[str, Any],
    item: str,
    image_path: Path,
    lamella_um: Dict[str, float],
) -> List[Dict[str, float]]:
    """The other lamellae whose milling reaches onto the saved FIB image at
    *image_path*: each one's milling position (its ``MILLING`` pose) projected
    onto the image, as x, y px. *experiment* is the experiment.yaml's data;
    *item* the lamella the case is for (left out). A lamella whose pose
    can't be projected is left out and logged."""

    block, project = stage_projector(str(image_path))
    w, h = int(block["width"]), int(block["height"])
    pixel_um = float(block["pixel_size"]) * 1e6
    # how far past the edge a lamella's milling still reaches onto the image
    reach = (
        max(
            lamella_um.get("micro_expansion_distance", 0.0)
            + lamella_um.get("micro_expansion_width", 0.0),
            lamella_um.get("width", 0.0) / 2,
            lamella_um.get("micro_expansion_height", 0.0) / 2,
        )
        / pixel_um
    )
    found = []
    for lamella in experiment.get("positions") or []:
        name = lamella.get("petname") or lamella.get("name")
        if item in (lamella.get("petname"), lamella.get("name")):
            continue
        pose = (lamella.get("poses") or {}).get("MILLING") or {}
        at = pose.get("stage_position")
        if not at:
            continue
        try:
            point = project(
                FibsemStagePosition(
                    **{k: float(at[k]) for k in ("x", "y", "z", "r", "t")}
                )
            )
        except Exception as e:  # a pose the image's metadata can't project
            logger.info("%s: not placed on %s: %s", name, image_path.name, e)
            continue
        x, y = float(point.x), float(point.y)
        if -reach <= x <= w + reach and -reach <= y <= h + reach:
            found.append({"x": round(x, 1), "y": round(y, 1), "name": name})
    return found


def write_task_config(folder: Path, config: Dict[str, Any]) -> Dict[str, float]:
    """Save the lamella's task configs in the case; its sizes in um."""
    with open(Path(folder) / TASK_CONFIG, "w") as f:
        yaml.safe_dump(config, f, sort_keys=False, width=100)
    return placement_task.lamella_from_task_config(config)


def write_patterns(
    folder: Path, image: np.ndarray, pixel_um: float, lamella_um: Dict[str, float]
) -> None:
    """The FIB image with the protocol's patterns at the image's centre, as
    Setup shows them before the lamella is placed."""
    h, w = image.shape[:2]
    placement_task.pattern_picture(image, lamella_um, pixel_um, w / 2, h / 2).save(
        folder / PATTERNS
    )


def scene_options(seed: int, overrides: Optional[Dict[str, Any]] = None) -> Dict:
    options: Dict[str, Any] = {
        "cell_type": "rpe",
        "coincidence_offset": 0.0,
        "rip_fraction": 0.0,
        "gis_thickness": 0.5e-6,
        "rpe_density": 3.0,
    }
    options.update(overrides or {})
    options["seed"] = int(seed)
    return options


def _pick_cell(rng, scene: SampleScene, nearest: int = 20, clear: float = 25e-6):
    """One of the cell bodies nearest the scene's centre, at random, from
    those with no bar within `clear` along y (where the trenches reach)."""
    bodies = [
        f
        for f in scene.features
        if f.kind == "cell"
        and f.part in ("body", None)
        and max(abs(f.x), abs(f.y)) < 300e-6  # inside the stage's reach
    ]
    reach = np.linspace(-clear, clear, 11)
    bodies = [
        f
        for f in bodies
        if not scene.film_masks(np.full_like(reach, f.x), f.y + reach)[0].any()
    ]
    if not bodies:
        return None
    bodies.sort(key=lambda f: np.hypot(f.x, f.y))
    return bodies[int(rng.integers(min(nearest, len(bodies))))]


def _maps(scene: SampleScene, fib: _FibMap, step: int = STEP):
    """Per image px (every `step`): where the beam ray meets a cell, and
    where it meets the film over a grid bar."""
    w, h = fib.resolution
    cols = np.arange(0, w, step) + step / 2
    rows = np.arange(0, h, step) + step / 2
    vx, vy = np.meshgrid((cols - w / 2) * fib.pixel, (rows - h / 2) * fib.pixel)
    forward = np.linalg.inv(fib.inverse)

    def world(ux, uy):
        x = fib.origin[0] + forward[0, 0] * ux + forward[0, 1] * uy
        y = fib.origin[1] + forward[1, 0] * ux + forward[1, 1] * uy
        return x, y

    x0, y0 = world(vx, vy)
    um = 1e6  # um per m
    bars = scene.film_masks(x0, y0)[0]

    # the surface, without the coat and on an untouched scene, for its material
    plain = deepcopy(scene)
    plain.gis_thickness = 0.0
    plain.milled = []
    s = 0.25
    gx = np.arange(np.floor(x0.min() * um) - 5, np.ceil(x0.max() * um) + 5, s)
    gy = np.arange(np.floor(y0.min() * um) - 5, np.ceil(y0.max() * um) + 5, s)
    # um, z = 0 at the ice top: the frame the view's lift is in
    height, mat = sim_solid.surface(plain, gx, gy)

    def sample(grid, x, y):
        i = np.clip(np.round((y * um - gy[0]) / s).astype(int), 0, len(gy) - 1)
        j = np.clip(np.round((x * um - gx[0]) / s).astype(int), 0, len(gx) - 1)
        return grid[i, j]

    lift = fib.view(0.0, 0.0, 1e-6) - fib.view(0.0, 0.0)  # view m per um of height
    x, y = x0, y0
    for _ in range(4):
        z = np.clip(sample(height, x, y), 0, None)
        x, y = world(vx - lift[0] * z, vy - lift[1] * z)
    cell = sample(mat, x, y) == sim_solid.CELL
    return cell, bars


def _box_sum(table: np.ndarray, r0, r1, c0, c1) -> np.ndarray:
    return table[r1, c1] - table[r0, c1] - table[r1, c0] + table[r0, c0]


def _masks(
    cell: np.ndarray,
    bars: np.ndarray,
    pixel: float,
    lamella_um: Dict[str, float],
    step: int = STEP,
):
    """The ok mask over the lamella centres, on the `step` grid, for a
    lamella of these sizes (um)."""
    rows, cols = cell.shape
    p = pixel * step * 1e6  # um per step
    lam = lamella_um

    def table(a):
        t = np.zeros((rows + 1, cols + 1))
        t[1:, 1:] = a.astype(float).cumsum(0).cumsum(1)
        return t

    tc, tb = table(cell), table(bars)
    half_w = int(round(lam.get("width", 0.0) / 2 / p))
    half_s = int(round(lam.get("spacing", 0.0) / 2 / p))
    up = int(round(lam.get("upper_trench_height", 0.0) / p))
    lo = int(round(lam.get("lower_trench_height", 0.0) / p))
    fid_x = int(round(lam.get("fiducial_offset_x", 0.0) / p))
    fid_h = int(round(lam.get("fiducial_height", 0.0) / 2 / p))
    r, c = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    inside = (
        (c - half_w >= 0)
        & (c + max(half_w, fid_x + 1) < cols)
        & (r - half_s - up >= 0)
        & (r + half_s + lo < rows)
        & (r - fid_h >= 0)
        & (r + fid_h < rows)
    )

    def clip(a, n):
        return np.clip(a, 0, n)

    c0, c1 = clip(c - half_w, cols), clip(c + half_w, cols)
    area = np.maximum((c1 - c0), 1)
    lam_r0, lam_r1 = clip(r - half_s, rows), clip(r + half_s, rows)
    mid = clip(r, rows - 1)
    on_cell = _box_sum(tc, mid, mid + 1, c0, c1) / area
    upper = _box_sum(tb, clip(r - half_s - up, rows), lam_r0, c0, c1)
    lower = _box_sum(tb, lam_r1, clip(r + half_s + lo, rows), c0, c1)
    middle = _box_sum(tb, lam_r0, lam_r1, c0, c1)
    trench_on_bar = (upper + lower) / np.maximum(area * (up + lo), 1)
    lamella_on_bar = middle / np.maximum(area * (lam_r1 - lam_r0), 1)
    ok = (
        inside
        & (on_cell >= ON_CELL)
        & (lamella_on_bar == 0)
        & (trench_on_bar <= TRENCH_ON_BAR)
    )
    return ok


def write_case(
    seed: int,
    out: Path,
    overrides: Optional[Dict[str, Any]] = None,
    milling_angle: float = MILLING_ANGLE,
    resolution: Tuple[int, int] = RESOLUTION,
) -> Optional[Path]:
    """The setup placement case for one seed under ``out/site-placement-static/``,
    or None when no centre is ok."""
    folder = Path(out) / "site-placement-static" / f"sim-{int(seed):04d}"
    config = shipped_task_config()
    lamella_um = placement_task.lamella_from_task_config(config)
    rng = np.random.default_rng([int(seed), 271])
    microscope = _arctis()
    try:
        microscope.stage_movement.move_to_milling_angle(milling_angle)
        scene = SampleScene(**scene_options(seed, overrides))
        scene.anchor(microscope.stage.position.get_value())
        microscope._connection.sample_scene = scene
        target = _pick_cell(rng, scene)
        if target is None:
            logger.warning("seed %s: no cell in the scene, no case", seed)
            return None
        # bring the cell near the beam's centre, a little off so it isn't given
        jitter = rng.uniform(-8e-6, 8e-6, 2)
        tx, ty = target.x + jitter[0], target.y + jitter[1] * 3
        microscope.stage.move_relative(FibsemStagePosition(x=tx, y=-ty, z=0))
        fib = _FibMap(microscope, scene, resolution, HFW)
        cell, bars = _maps(scene, fib)
        ok = _masks(cell, bars, fib.pixel, lamella_um)
        if not ok.any():
            logger.warning("seed %s: no safe placement, no case", seed)
            return None
        image = microscope.imaging.acquire(
            image_settings=ImageSettings(
                resolution=resolution,
                hfw=HFW,
                dwell_time=DWELL,
                save=False,
                beam_type=BeamType.ION,
            )
        )
        # the target: the ok centre nearest the cell's own centre
        cx, cy = fib.px(target.x, target.y, 0.0)
        rows, cols = np.nonzero(ok)
        ys, xs = rows * STEP + STEP / 2, cols * STEP + STEP / 2
        nearest = int(np.argmin((xs - cx) ** 2 + (ys - cy) ** 2))
        target_px = (float(xs[nearest]), float(ys[nearest]))
    finally:
        microscope.disconnect()

    experiment = folder / "experiment"
    experiment.mkdir(parents=True, exist_ok=True)
    image.save(str(experiment / "setup_ib.tif"))
    pixel_um = HFW / resolution[0] * 1e6
    write_task_config(folder, config)
    write_patterns(folder, np.asarray(image.data, dtype=float), pixel_um, lamella_um)
    case = {
        "id": f"sim-{int(seed):04d}-site-placement-static",
        "task": "site-placement-static",
        "tier": TIER,
        "format": FORMAT,
        "sample": "simulated RPE cells, GIS coated",
        "instrument": "Demo Arctis (simulator)",
        "source": {
            "simulator": {
                "seed": int(seed),
                "scene": scene_options(seed, overrides),
                "milling_angle_deg": milling_angle,
            }
        },
        "inputs": {
            "fib_image": "experiment/setup_ib.tif",
            "fib_patterns": PATTERNS,
            "fib_pixel_size_um": round(pixel_um, 4),
            "fib_size_px": list(resolution),
            "milling_angle_deg": milling_angle,
            "task_config": TASK_CONFIG,
        },
        "key": {
            "status": "keyed",
            "keyed_by": "simulator",
            "target_px": {"x": round(target_px[0], 1), "y": round(target_px[1], 1)},
        },
        "traps": [
            "A cell over a bar: the cell looks fine but the lamella would be cut "
            "into metal."
        ],
    }
    with open(folder / "case.yaml", "w") as f:
        yaml.safe_dump(case, f, sort_keys=False, width=100)
    logger.info("setup placement case for seed %s: %.1f %% ok", seed, 100 * ok.mean())
    return folder
