"""What the model tools answer (`fibsem.inference.tools`)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ModelList:
    # The folder read for installed models.
    folder: str
    # Each installed model (`fibsem.inference.library.card_answer`), with
    # ``loaded`` true while it is in memory.
    models: List[Dict[str, Any]] = field(default_factory=list)
    # Labels (name@version) in memory now, installed here or not.
    loaded: List[str] = field(default_factory=list)
    # Subfolders whose card can't be read: path and reason.
    refused: List[Dict[str, str]] = field(default_factory=list)


@dataclass
class ImageSegmented:
    image: str
    # name, version, sha256, task, seconds, warnings
    model: Dict[str, Any]
    # Per class: id, name, role, pixels, fraction of the image.
    classes: List[Dict[str, Any]]
    # The class mask saved beside the image, one class id per pixel (PNG).
    mask: str
    # The mask drawn over the image, and its preview.
    path: str
    plot: Optional[Dict[str, str]] = None
    warnings: List[str] = field(default_factory=list)


@dataclass
class ModelsUnloaded:
    unloaded: List[str] = field(default_factory=list)
    # Still in memory: in use now, or not asked for.
    loaded: List[str] = field(default_factory=list)


@dataclass
class ImageSites:
    image: str
    # name, version, sha256, task, seconds, warnings
    model: Dict[str, Any]
    milling_angle_deg: float
    # How well the rendered grid fits the mask's bars: dice (0-1) and rotation.
    fit: Dict[str, float]
    # Every candidate, best first: pixel, stage_position, score, sub_scores,
    # square, rejection (None when accepted).
    sites: List[Dict[str, Any]]
    accepted: int
    # The picture of the sites over the image, its preview, and the fitted
    # bar mask (255 on a bar) analysis_find_grid_squares reads with ``bars``.
    path: str
    bars: str
    plot: Optional[Dict[str, str]] = None
    warnings: List[str] = field(default_factory=list)
