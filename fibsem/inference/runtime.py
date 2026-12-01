"""Keep loaded models in memory while they are used, and free them after.

A caller leases a model for as long as it needs it (a grid task for its whole
run), so it loads once and is never unloaded mid-run. When the last lease
ends, an idle timer starts; the model is unloaded when it runs out. Loading
past ``max_models`` first unloads the least recently used idle model.
"""

from __future__ import annotations

import contextlib
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np

from fibsem.inference import drawing, library
from fibsem.inference.backends import Backend, get_backend, predict_logits
from fibsem.inference.card import (
    SEMANTIC_SEGMENTATION,
    ModelCard,
    file_sha256,
    load_card,
)

logger = logging.getLogger(__name__)

DEFAULT_IDLE_S = 600.0
DEFAULT_MAX_MODELS = 2


@dataclass
class SegmentationResult:
    """A class mask and where it came from."""

    mask: np.ndarray
    card: ModelCard
    model_sha256: str
    seconds: float
    probabilities: Optional[np.ndarray] = None
    warnings: List[str] = field(default_factory=list)
    # The image that was segmented and its pixel size, for plot.
    image: Optional[np.ndarray] = field(default=None, repr=False)
    pixel_size_m: Optional[float] = None

    def plot(self, ax: Any = None):
        """The mask over the image, with a legend of the class names and a
        scale bar when the pixel size is known. Returns the matplotlib
        figure; *ax* draws into an existing one."""
        if self.image is None:
            raise ValueError("this result holds no image to draw the mask over")
        return drawing.plot(
            self.image, self.mask, self.card, ax=ax, pixel_size_m=self.pixel_size_m
        )

    def mask_for(self, key: str) -> np.ndarray:
        """Boolean mask of the class whose role or name is ``key``."""
        return self.mask == self.card.class_id(key)

    def provenance(self) -> Dict[str, Any]:
        return {
            "model": self.card.name,
            "version": self.card.version,
            "sha256": self.model_sha256,
            "task": self.card.task,
            "seconds": round(self.seconds, 3),
            "warnings": list(self.warnings),
        }


class LoadedModel:
    """A model in memory. Use it only inside the lease that gave it to you."""

    def __init__(self, card: ModelCard, backend: Backend, handle: Any, sha256: str):
        self.card = card
        self.backend = backend
        self.handle = handle
        self.sha256 = sha256
        self.lock = threading.Lock()
        self.leases = 0
        self.last_used = time.monotonic()

    def segment(
        self,
        image: Any,
        pixel_size_m: Optional[float] = None,
        beam: Optional[str] = None,
        probabilities: bool = False,
    ) -> SegmentationResult:
        data, pixel_size_m, beam = _unpack(image, pixel_size_m, beam)
        warnings = _contract_warnings(self.card, pixel_size_m, beam)
        start = time.monotonic()
        with self.lock:
            logits = predict_logits(self.backend, self.handle, self.card, data)
        if logits.shape[0] != len(self.card.classes):
            raise ValueError(
                f"{self.card.label} gives {logits.shape[0]} output channels but its "
                f"card lists {len(self.card.classes)} classes"
            )
        mask = _class_ids(self.card)[np.argmax(logits, axis=0)]
        probs = None
        if probabilities:
            e = np.exp(logits - logits.max(axis=0, keepdims=True))
            probs = (e / e.sum(axis=0, keepdims=True)).astype(np.float32)
        return SegmentationResult(
            mask=mask,
            card=self.card,
            model_sha256=self.sha256,
            seconds=time.monotonic() - start,
            probabilities=probs,
            warnings=warnings,
            image=data,
            pixel_size_m=pixel_size_m,
        )


def _class_ids(card: ModelCard) -> np.ndarray:
    """Output channel i is the class with the i-th smallest id."""
    return np.array(sorted(c.id for c in card.classes), dtype=np.uint8)


def _unpack(
    image: Any, pixel_size_m: Optional[float], beam: Optional[str]
) -> Tuple[np.ndarray, Optional[float], Optional[str]]:
    """Take an array, or anything with ``.data`` and ``.metadata`` like a FibsemImage."""
    data = getattr(image, "data", image)
    meta = getattr(image, "metadata", None)
    if meta is not None:
        if pixel_size_m is None:
            px = getattr(getattr(meta, "pixel_size", None), "x", None)
            pixel_size_m = float(px) if px else None
        if beam is None:
            bt = getattr(getattr(meta, "image_settings", None), "beam_type", None)
            beam = getattr(bt, "name", None)
    return np.asarray(data), pixel_size_m, beam


def _contract_warnings(
    card: ModelCard, pixel_size_m: Optional[float], beam: Optional[str]
) -> List[str]:
    out = []
    if beam and card.input.beams and beam not in card.input.beams:
        out.append(
            f"{card.label} expects {'/'.join(card.input.beams)} images, got {beam}"
        )
    rng = card.input.pixel_size_m
    if pixel_size_m and rng and not rng[0] <= pixel_size_m <= rng[1]:
        out.append(
            f"pixel size {pixel_size_m:.3g} m is outside {card.label}'s range "
            f"{rng[0]:.3g} to {rng[1]:.3g} m"
        )
    return out


class Runtime:
    def __init__(
        self,
        idle_s: float = DEFAULT_IDLE_S,
        max_models: int = DEFAULT_MAX_MODELS,
        device: str = "cpu",
    ):
        self.idle_s = idle_s
        self.max_models = max_models
        self.device = device
        self._models: Dict[str, LoadedModel] = {}
        self._lock = threading.Lock()
        # One lock per model being loaded, so loading one (seconds) never
        # holds up a caller of another.
        self._loading: Dict[str, threading.Lock] = {}
        self._timer: Optional[threading.Timer] = None

    @contextlib.contextmanager
    def lease(self, path: str) -> Iterator[LoadedModel]:
        """Hold a model loaded: ``path`` is a model file, its folder or its
        card, or a model's name in the models folder (its subfolder, or its
        card's name or name@version)."""
        model = self._acquire(path)
        try:
            yield model
        finally:
            self._release(model)

    def segment(self, path: str, image: Any, **kwargs: Any) -> SegmentationResult:
        """One call in its own short lease; the model stays loaded until idle."""
        with self.lease(path) as model:
            if model.card.task != SEMANTIC_SEGMENTATION:
                raise ValueError(f"{model.card.label} is a {model.card.task} model")
            return model.segment(image, **kwargs)

    def loaded(self) -> List[str]:
        with self._lock:
            return [m.card.label for m in self._models.values()]

    def loaded_paths(self) -> List[Tuple[str, str]]:
        """(label, folder) of each model in memory."""
        with self._lock:
            return [(m.card.label, m.card.folder) for m in self._models.values()]

    def unload(self, path: Optional[str] = None) -> List[str]:
        """Unload one idle model, or every idle model. Returns what was unloaded."""
        key = _key(library.locate(path)) if path else None
        with self._lock:
            keys = [
                k for k, m in self._models.items() if m.leases == 0 and key in (None, k)
            ]
            return [self._drop(k) for k in keys]

    def _acquire(self, path: str) -> LoadedModel:
        path = library.locate(path)
        key = _key(path)
        with self._lock:
            loading = self._loading.setdefault(key, threading.Lock())
        with loading:
            with self._lock:
                model = self._models.get(key)
                if model is not None:
                    return self._lease(model)
            loaded = _load(path, self.device)
            with self._lock:
                self._make_room()
                self._models[key] = loaded
                logger.info("Loaded %s (%s)", loaded.card.label, loaded.card.model_path)
                return self._lease(loaded)

    def _lease(self, model: LoadedModel) -> LoadedModel:
        model.leases += 1
        model.last_used = time.monotonic()
        return model

    def _release(self, model: LoadedModel) -> None:
        with self._lock:
            model.leases -= 1
            model.last_used = time.monotonic()
            if model.leases == 0:
                self._schedule_sweep()

    def _make_room(self) -> None:
        idle = sorted(
            (m.last_used, k) for k, m in self._models.items() if m.leases == 0
        )
        while len(self._models) >= self.max_models and idle:
            self._drop(idle.pop(0)[1])

    def _drop(self, key: str) -> str:
        model = self._models.pop(key)
        try:
            model.backend.unload(model.handle)
        except Exception:
            logger.exception("Unloading %s failed", model.card.label)
        logger.info("Unloaded %s", model.card.label)
        return model.card.label

    def _schedule_sweep(self, delay: Optional[float] = None) -> None:
        if self._timer is not None:
            self._timer.cancel()
        self._timer = threading.Timer(
            self.idle_s if delay is None else delay, self._sweep
        )
        self._timer.daemon = True
        self._timer.start()

    def _sweep(self) -> None:
        now = time.monotonic()
        with self._lock:
            for k in [
                k
                for k, m in self._models.items()
                if m.leases == 0 and now - m.last_used >= self.idle_s
            ]:
                self._drop(k)
            idle = [m.last_used for m in self._models.values() if m.leases == 0]
            if idle:
                self._schedule_sweep(max(0.0, self.idle_s - (now - min(idle))))


def _load(path: str, device: str) -> LoadedModel:
    card = load_card(path)
    backend = get_backend(card.backend)
    handle = backend.load(card, device=device)
    return LoadedModel(card, backend, handle, file_sha256(card.model_path))


def _key(path: str) -> str:
    """One key per model, whichever of file, folder or card the caller named."""
    p = os.path.abspath(os.path.expanduser(path))
    return os.path.dirname(p) if os.path.isfile(p) else p


_DEFAULT: Optional[Runtime] = None
_DEFAULT_LOCK = threading.Lock()


def default_runtime() -> Runtime:
    """The process's shared runtime, so two callers share one loaded model."""
    global _DEFAULT
    with _DEFAULT_LOCK:
        if _DEFAULT is None:
            _DEFAULT = Runtime()
        return _DEFAULT
