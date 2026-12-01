"""The model tools over a root folder of saved images: list the installed
models, segment a saved image with one, and free memory.

Every call runs on one runtime (`fibsem.inference.default_runtime` unless
given), so a model a grid task loaded is the one the tools use, and the other
way round. The mask and its picture are saved beside the image, in its
``drawn`` folder; nothing else is written and nothing moves.
"""

from __future__ import annotations

import os
from typing import Callable, Optional

import cv2
import numpy as np

from fibsem.analysis.sites.lamella import (
    ClassIds,
    TargetingConfig,
    find_targets,
    sites_overlay,
)
from fibsem.analysis.tools import ImageRefused, ImageTools
from fibsem.fm.preview import is_fluorescence_image
from fibsem.geometry.saved_images import image_points_to_stage
from fibsem.imaging.marks import drawn_path, image_stem, save_drawn
from fibsem.inference import library
from fibsem.inference.answers import (
    ImageSegmented,
    ImageSites,
    ModelList,
    ModelsUnloaded,
)
from fibsem.inference.backends import BackendUnavailable
from fibsem.inference.card import SEMANTIC_SEGMENTATION, CardError
from fibsem.inference.runtime import Runtime, default_runtime
from fibsem.structures.image import FibsemImage
from fibsem.structures.settings import BeamType, FibsemStagePosition

# Class colours (RGB) in id order, the background role left undrawn.
PALETTE = (
    (230, 160, 40),
    (3, 255, 118),
    (80, 160, 255),
    (255, 80, 200),
    (255, 230, 60),
    (160, 100, 255),
    (0, 220, 220),
    (255, 120, 80),
)
OVERLAY_ALPHA = 0.45


def overlay(image: np.ndarray, mask: np.ndarray, colours) -> np.ndarray:
    """*mask*'s classes in *colours* ({class id: rgb}) over the grey *image*,
    stretched between its 1st and 99th percentiles."""
    data = np.asarray(image, dtype=np.float32)
    lo, hi = np.percentile(data, (1, 99))
    grey = np.clip((data - lo) / max(hi - lo, 1e-6), 0, 1)
    rgb = np.repeat((grey * 255)[..., None], 3, axis=2)
    for class_id, colour in colours.items():
        on = mask == class_id
        rgb[on] = (1 - OVERLAY_ALPHA) * rgb[on] + OVERLAY_ALPHA * np.array(colour)
    return rgb.astype(np.uint8)


class ModelTools:
    def __init__(
        self,
        images: ImageTools,
        folder: Callable[[], str],
        runtime: Optional[Runtime] = None,
        milling_angle: Optional[
            Callable[[FibsemStagePosition], Optional[float]]
        ] = None,
    ):
        self._images = images
        self._folder = folder
        self._runtime = runtime
        # The milling angle a stage position gives, from the connected
        # microscope's geometry; None with no microscope.
        self._milling_angle = milling_angle

    @property
    def runtime(self) -> Runtime:
        return self._runtime or default_runtime()

    def list_models(self) -> ModelList:
        folder = self._folder()
        found = library.scan(folder)
        loaded = self.runtime.loaded()
        models = [
            {**library.card_answer(c), "loaded": c.label in loaded}
            for c in found["models"]
        ]
        return ModelList(folder, models, loaded, found["refused"])

    def segment_image(self, path: str, model: str) -> ImageSegmented:
        target, image = self._beam_image(path)
        try:
            result = self.runtime.segment(self._resolve(model), image)
        except (CardError, BackendUnavailable, KeyError) as exc:
            raise ImageRefused("invalid", str(exc)) from None
        except ValueError as exc:
            # a model of another task, or an image the backend can't take
            raise ImageRefused("invalid", str(exc)) from None
        card = result.card
        mask = result.mask.astype(np.uint8)
        total = float(mask.size)
        classes, colours = [], {}
        for i, c in enumerate(sorted(card.classes, key=lambda c: c.id)):
            pixels = int((mask == c.id).sum())
            classes.append(
                {
                    "id": c.id,
                    "name": c.name,
                    "role": c.role,
                    "pixels": pixels,
                    "fraction": round(pixels / total, 4),
                }
            )
            if c.role != "background" and c.name != "background":
                colours[c.id] = PALETTE[i % len(PALETTE)]
        picture = drawn_path(target, f"{image_stem(target)}-{card.name}")
        mask_path = picture[: -len(".png")] + "-mask.png"
        plot = save_drawn(overlay(image.data, mask, colours), picture, source=target)
        if not cv2.imwrite(mask_path, mask):
            raise ImageRefused("invalid", f"the mask could not be saved at {mask_path}")
        return ImageSegmented(
            image=path,
            model=result.provenance(),
            classes=classes,
            mask=mask_path,
            path=picture,
            plot=plot,
            warnings=list(result.warnings),
        )

    def unload(self, model: Optional[str] = None) -> ModelsUnloaded:
        """Unload *model* (a name or path) or, with none, every model not in use."""
        if model is None:
            unloaded = self.runtime.unload()
        else:
            try:
                path = library.resolve(model, self._folder())
            except CardError:
                # a label of a loaded model from elsewhere
                path = None
                for label, folder in self.runtime.loaded_paths():
                    if label == model:
                        path = folder
                if path is None:
                    loaded = ", ".join(self.runtime.loaded()) or "none"
                    raise ImageRefused(
                        "not_found", f"{model} is not loaded (loaded: {loaded})"
                    ) from None
            unloaded = self.runtime.unload(path)
        return ModelsUnloaded(unloaded, self.runtime.loaded())

    def find_lamella_sites(
        self,
        path: str,
        model: str,
        milling_angle_deg: Optional[float] = None,
        max_per_square: int = 1,
    ) -> ImageSites:
        """Lamella sites on one saved FIB image, as Find Lamella Sites finds
        them on each tile: segmented with *model* (its classes with roles
        target and grid_bar), the grid fitted, each cell checked and scored
        (`fibsem.analysis.sites.lamella`). Records nothing but the pictures."""
        target, image = self._beam_image(path)
        meta = image.metadata
        settings = getattr(meta, "image_settings", None)
        if getattr(settings, "beam_type", None) is BeamType.ELECTRON:
            raise ImageRefused(
                "invalid", f"{path} is an SEM image; sites are found on FIB images."
            )
        pixel = getattr(getattr(meta, "pixel_size", None), "x", None)
        if not pixel:
            raise ImageRefused("invalid", f"{path} carries no pixel size.")
        angle = milling_angle_deg
        position = getattr(meta, "stage_position", None)
        if angle is None and position is not None and self._milling_angle is not None:
            angle = self._milling_angle(position)
        if angle is None:
            raise ImageRefused(
                "invalid",
                "the milling angle the image was taken at is not known here "
                "(no microscope connected, or no stage position in the image): "
                "pass milling_angle_deg.",
            )
        config = TargetingConfig(max_per_square=max(0, int(max_per_square)))
        try:
            with self.runtime.lease(self._resolve(model)) as leased:
                if leased.card.task != SEMANTIC_SEGMENTATION:
                    raise ValueError(
                        f"{leased.card.label} is a {leased.card.task} model"
                    )
                classes = ClassIds.from_card(leased.card)
                seg = leased.segment(image)
            result = find_targets(seg.mask, float(pixel), float(angle), classes, config)
        except (CardError, BackendUnavailable, KeyError, ValueError) as exc:
            raise ImageRefused("invalid", str(exc)) from None
        candidates = sorted(
            result.candidates, key=lambda c: (c.rejection is not None, -c.score)
        )
        try:
            stages = image_points_to_stage(
                target, [(c.pixel.x, c.pixel.y) for c in candidates]
            )
        except Exception:  # noqa: BLE001 - an image with no stage geometry
            stages = [None] * len(candidates)
        sites = [
            {
                "pixel": [round(c.pixel.x, 1), round(c.pixel.y, 1)],
                "stage_position": None if p is None else p.to_dict(),
                "score": round(c.score, 4),
                "sub_scores": {k: round(v, 4) for k, v in c.sub_scores.items()},
                "square": c.square,
                "rejection": c.rejection,
            }
            for c, p in zip(candidates, stages)
        ]
        picture = drawn_path(target, f"{image_stem(target)}-sites")
        bars = picture[: -len(".png")] + "-bars.png"
        rgb = cv2.cvtColor(
            sites_overlay(image.data, result, config, float(pixel)), cv2.COLOR_BGR2RGB
        )
        plot = save_drawn(rgb, picture, source=target)
        if not cv2.imwrite(bars, (result.grid_mask > 0).astype(np.uint8) * 255):
            raise ImageRefused("invalid", f"the bar mask could not be saved at {bars}")
        return ImageSites(
            image=path,
            model=seg.provenance(),
            milling_angle_deg=float(angle),
            fit={
                "dice": round(float(result.fit_dice), 4),
                "rotation_deg": round(float(result.fit_rotation_deg), 2),
            },
            sites=sites,
            accepted=sum(1 for c in candidates if c.rejection is None),
            path=picture,
            bars=bars,
            plot=plot,
            warnings=list(seg.warnings),
        )

    def _resolve(self, model: str) -> str:
        """The folder of *model*, a name or a path, which must be inside the
        models folder: callers here can't load a file from elsewhere on the PC."""
        folder = self._folder()
        found = library.resolve(model, folder)
        root = os.path.realpath(folder)
        try:
            inside = os.path.commonpath([os.path.realpath(found), root]) == root
        except ValueError:  # another drive
            inside = False
        if not inside:
            raise CardError(
                f"{model} is outside the models folder {folder}; models load from "
                "there only."
            )
        return found

    def _beam_image(self, path: str):
        """(file, image) of the saved 2D beam image *path*, or the refusal."""
        target = self._images.image(path)
        if is_fluorescence_image(target):
            raise ImageRefused(
                "invalid", f"{path} is a fluorescence stack; models run on beam images."
            )
        try:
            image = FibsemImage.load(target)
        except Exception as exc:  # noqa: BLE001 - an unreadable file is a data fact
            raise ImageRefused("invalid", f"{path}: {exc}") from None
        if np.asarray(image.data).ndim != 2:
            raise ImageRefused("invalid", f"{path} is not a 2D greyscale image.")
        return target, image
