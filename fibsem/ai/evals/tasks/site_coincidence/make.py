"""A coincidence eval case from the simulator, keyed from the scene.

One site over a cell, seen by the SEM and the FIB at the milling angle from
one stage position, with the stage off the height where the two beams meet.
The agent says where the point at the SEM image's centre is on the FIB image.

The key is that point, from the scene: where the SEM's centre ray meets the
sample's surface, projected into the FIB image. An answer within the
tolerance passes (``fibsem.ai.evals.tasks.site_coincidence.task``).
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import yaml

from fibsem.ai.evals.core.cases import FORMAT
from fibsem.ai.evals.sim.grid import TIER
from fibsem.ai.evals.tasks.site_coincidence import task as coincidence_task
from fibsem.ai.evals.tasks.site_correlation.make import _arctis, _FibMap
from fibsem.ai.evals.tasks.site_placement.make import (
    DWELL,
    HFW,
    MILLING_ANGLE,
    RESOLUTION,
    _pick_cell,
    scene_options,
)
from fibsem.drivers.demo.sim import solid as sim_solid
from fibsem.drivers.demo.sim.scene import SampleScene
from fibsem.structures.settings import BeamType, FibsemStagePosition, ImageSettings

logger = logging.getLogger(__name__)

# How far off the height where the beams meet the stage is put (m), either
# way: enough that the FIB sees the SEM's centre well off its own
OFF_Z = (4e-6, 15e-6)
# The key must sit at least this far inside the FIB image (of its size)
MARGIN = 0.1


def _surface_um(scene: SampleScene, x: float, y: float) -> float:
    """The sample's surface height at a world point (um above the film)."""
    um = 1e6
    height, _ = sim_solid.surface(scene, np.array([x * um]), np.array([y * um]))
    return max(float(np.asarray(height).ravel()[0]), 0.0)


def sem_centre(scene: SampleScene, sem: _FibMap) -> Tuple[float, float, float]:
    """Where the SEM's centre ray meets the surface: world x, y (m) and the
    surface's height there (um)."""
    forward = np.linalg.inv(sem.inverse)
    point, z = sem.origin.copy(), 0.0
    for _ in range(6):
        # the point at height z that the SEM sees at its centre
        point = sem.origin - forward @ sem.view(*sem.origin, z * 1e-6)
        z = _surface_um(scene, *point)
    return float(point[0]), float(point[1]), z


def write_case(
    seed: int,
    out: Path,
    overrides: Optional[Dict[str, Any]] = None,
    milling_angle: float = MILLING_ANGLE,
    resolution: Tuple[int, int] = RESOLUTION,
) -> Optional[Path]:
    """The coincidence case for one seed under ``out/site-coincidence-static/``, or
    None when the SEM's centre doesn't land well inside the FIB image."""
    folder = Path(out) / "site-coincidence-static" / f"sim-{int(seed):04d}"
    rng = np.random.default_rng([int(seed), 331])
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
        dz = rng.uniform(*OFF_Z) * rng.choice([-1.0, 1.0])
        microscope.stage.move_relative(
            FibsemStagePosition(x=target.x, y=-target.y, z=dz)
        )
        sem = _FibMap(microscope, scene, resolution, HFW, beam=BeamType.ELECTRON)
        fib = _FibMap(microscope, scene, resolution, HFW)
        x, y, z = sem_centre(scene, sem)
        fx, fy = fib.px(x, y, z * 1e-6)
        w, h = resolution
        if not (
            MARGIN * w <= fx <= (1 - MARGIN) * w
            and MARGIN * h <= fy <= (1 - MARGIN) * h
        ):
            logger.warning("seed %s: the SEM's centre is off the FIB image", seed)
            return None
        images = {
            beam: microscope.imaging.acquire(
                image_settings=ImageSettings(
                    resolution=resolution,
                    hfw=HFW,
                    dwell_time=DWELL,
                    save=False,
                    beam_type=beam,
                )
            )
            for beam in (BeamType.ELECTRON, BeamType.ION)
        }
    finally:
        microscope.disconnect()

    experiment = folder / "experiment"
    experiment.mkdir(parents=True, exist_ok=True)
    images[BeamType.ELECTRON].save(str(folder / coincidence_task.SEM_IMAGE))
    images[BeamType.ION].save(str(folder / coincidence_task.FIB_IMAGE))
    pixel_um = HFW / resolution[0] * 1e6
    case = {
        "id": f"sim-{int(seed):04d}-site-coincidence-static",
        "task": "site-coincidence-static",
        "tier": TIER,
        "format": FORMAT,
        "sample": "simulated RPE cells, GIS coated",
        "instrument": "Demo Arctis (simulator)",
        "source": {
            "simulator": {
                "seed": int(seed),
                "scene": scene_options(seed, overrides),
                "milling_angle_deg": milling_angle,
                "off_z_um": round(dz * 1e6, 2),
            }
        },
        "inputs": {
            "sem_image": coincidence_task.SEM_IMAGE,
            "fib_image": coincidence_task.FIB_IMAGE,
            "sem_pixel_size_um": round(pixel_um, 4),
            "fib_pixel_size_um": round(pixel_um, 4),
            "milling_angle_deg": milling_angle,
        },
        "key": {
            "status": "keyed",
            "keyed_by": "simulator",
            "target_px": {"x": round(fx, 1), "y": round(fy, 1)},
        },
    }
    with open(folder / "case.yaml", "w") as f:
        yaml.safe_dump(case, f, sort_keys=False, width=100)
    logger.info(
        "coincidence case for seed %s: %.1f um off, key at %.0f, %.0f px",
        seed,
        dz * 1e6,
        fx,
        fy,
    )
    return folder
