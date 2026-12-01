# ruff: noqa: E402  (the repo import comes before the fibsem imports on purpose)
"""Render the figures for docs/finding-lamella-sites.md from a simulator run.

The Arctis simulator acquires a FIB overview at the milling angle, and Find
Lamella Sites runs on its tiles as it would on the microscope. The model is a
fake one: the simulator's own labels for each tile, read at the tile's stage
position, so the figures show the task and not a network. Run from the repo
root:

    python docs/developers/render_lamella_sites_examples.py
"""

import contextlib
import os
import sys
import tempfile
from pathlib import Path

# render the code this file lives with, not an installed copy elsewhere
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import cv2
import matplotlib.pyplot as plt
import numpy as np
import yaml

import fibsem.config as cfg
from fibsem import utils
from fibsem.applications.autolamella.structures import (
    AutoLamellaTaskProtocol,
    Experiment,
)
from fibsem.applications.autolamella.workflows import grid_sites
from fibsem.applications.autolamella.workflows.grid_sites import (
    OVERLAY_ROLE,
    SITE_REFERENCE_FILENAME,
    FindLamellaSitesGridTaskConfig,
)
from fibsem.drivers.demo.sim import labels as sim_labels
from fibsem.inference.tools import PALETTE, overlay
from fibsem.structures.image import FibsemImage
from fibsem.structures.settings import (
    BeamType,
    ImageSettings,
    OverviewAcquisitionSettings,
)
from fibsem.workflows.grid import BeamOverviewGridTaskConfig
from fibsem.workflows.grid.manager import GridTaskManager
from fibsem.workflows.grid.sites import read_sites
from fibsem.workflows.outputs import item_outputs

OUT = ROOT / "docs" / "img" / "lamella-sites"
HFW = 100e-6
RES = 1024
TILES = 3
OVERVIEW = "FIB overview"
FIND = "Find sites"
# The simulator's class ids, by the role a model's card would give them.
SIM_CLASSES = {"target": 3, "grid_bar": 2, "contamination": 7, "crack": 6}


class _Card:
    label = "sim-labels@1"

    def class_id(self, key):
        return SIM_CLASSES[key]


class _Segmentation:
    def __init__(self, mask):
        self.mask = mask
        self.warnings = []


class FakeModel:
    """The simulator's labels for a tile, standing in for a model."""

    card = _Card()
    sha256 = "0" * 64

    def __init__(self, microscope):
        self.microscope = microscope

    def segment(self, tile):
        self.microscope.stage_movement.safe_absolute_stage_movement(
            tile.metadata.microscope_state.stage_position
        )
        found = sim_labels.of(self.microscope, BeamType.ION, HFW, (RES, RES))
        return _Segmentation(found.classes)


def _microscope(folder: Path):
    """The Arctis simulator with its grid turned, more cells, and its stage
    error off, so the figures are the same every run."""
    with open(
        os.path.join(cfg.SHIPPED_CONFIG_PATH, "sim-arctis-configuration.yaml")
    ) as f:
        config = yaml.safe_load(f)
    config["sim"]["sample"]["grid_rotation"] = 12
    config["sim"]["stage_error"]["enabled"] = False
    # more cells than the shipped scene, so each tile has sites to show
    config["sim"]["sample"]["rpe_density"] = 8.0
    path = folder / "sim.yaml"
    path.write_text(yaml.safe_dump(config))
    microscope, _ = utils.setup_session(
        manufacturer="Demo",
        ip_address="localhost",
        config_path=str(path),
        setup_logging=False,
    )
    return microscope


def _experiment(folder: Path, microscope) -> Experiment:
    exp = Experiment(path=folder, name="exp")
    (folder / "exp").mkdir()
    exp.task_protocol = AutoLamellaTaskProtocol()
    overview = OverviewAcquisitionSettings(
        image_settings=ImageSettings(
            resolution=(RES, RES), hfw=HFW, beam_type=BeamType.ION, dwell_time=1e-6
        ),
        nrows=1,
        ncols=TILES,
    )
    exp.grid_protocol.add(
        BeamOverviewGridTaskConfig(
            task_name=OVERVIEW, orientation="MILLING", settings=overview
        )
    )
    exp.grid_protocol.add(FindLamellaSitesGridTaskConfig(task_name=FIND, model="fake"))
    exp.sync_grids_from_inventory(microscope.sample_handling)
    return exp


def _save(fig, name: str) -> None:
    # The docs site copies every page's pictures into one folder, so the names
    # carry the page's.
    fig.tight_layout()
    fig.savefig(OUT / f"lamella-sites-{name}.png", dpi=72, facecolor="white")
    plt.close(fig)
    print("wrote", name)


def _segmentation(microscope, tile: FibsemImage) -> None:
    """One tile, and the fake model's classes over it."""
    mask = FakeModel(microscope).segment(tile).mask
    colours = {
        class_id: PALETTE[i] for i, class_id in enumerate(sorted(SIM_CLASSES.values()))
    }
    fig, axs = plt.subplots(1, 2, figsize=(12, 6))
    axs[0].imshow(tile.data, cmap="gray")
    axs[0].set_title("FIB tile at the milling angle", fontsize=11)
    axs[1].imshow(overlay(tile.data, mask, colours))
    axs[1].set_title("The model's classes (cells, bars, contamination)", fontsize=11)
    for ax in axs:
        ax.axis("off")
    _save(fig, "segmentation")


def _sites(pictures) -> None:
    """Each tile's picture from the task, side by side."""
    fig, axs = plt.subplots(1, len(pictures), figsize=(6 * len(pictures), 6))
    for ax, path in zip(np.atleast_1d(axs), pictures):
        ax.imshow(cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB))
        ax.set_title(os.path.basename(path), fontsize=11)
        ax.axis("off")
    _save(fig, "sites")


def _references(exp: Experiment, grid) -> None:
    """The crop saved with each new lamella, that Setup aligns back to."""
    lamellae = exp.get_lamellae_for_grid(grid)[:4]
    fig, axs = plt.subplots(1, len(lamellae), figsize=(3 * len(lamellae), 3.4))
    for ax, lamella in zip(np.atleast_1d(axs), lamellae):
        crop = FibsemImage.load(
            os.path.join(str(lamella.path), SITE_REFERENCE_FILENAME)
        )
        ax.imshow(crop.data, cmap="gray")
        ax.set_title(lamella.name, fontsize=11)
        ax.axis("off")
    _save(fig, "references")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        microscope = _microscope(folder)

        class Runtime:
            @contextlib.contextmanager
            def lease(self, path):
                yield FakeModel(microscope)

        grid_sites.default_runtime = lambda: Runtime()
        exp = _experiment(folder, microscope)
        grid = exp.grids[0]
        GridTaskManager(microscope, exp).run([OVERVIEW, FIND], [grid.name])
        run = grid.task_history[-1]
        print(f"{run.name}: {run.status.name} {run.status_message}")

        tiles = sorted(
            p
            for p in item_outputs(exp, grid, "overview_fib_tiles")
            if p.endswith((".tif", ".tiff"))
        )
        _segmentation(microscope, FibsemImage.load(tiles[len(tiles) // 2]))
        _sites(sorted(item_outputs(exp, grid, OVERLAY_ROLE)))
        _references(exp, grid)
        kept = [s for s in read_sites(exp, grid) if s.item_name]
        print(f"{len(kept)} lamellae from {len(tiles)} tiles")
        print(sorted((s.status.reason or "kept") for s in read_sites(exp, grid)))
        microscope.disconnect()


if __name__ == "__main__":
    main()
