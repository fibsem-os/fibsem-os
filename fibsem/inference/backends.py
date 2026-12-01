"""Backends run a loaded network on a batch; everything around that is shared.

A backend only loads the model file and turns a float32 ``(N, C, H, W)`` batch
into ``(N, classes, H, W)`` logits. Normalisation, sliding windows and the
argmax are done once here, from the card, so every backend gets the same
pre- and post-processing. ONNX is the one built-in backend; others register in
the ``fibsem.inference.backends`` entry point group.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple, Type

import cv2
import numpy as np

from fibsem.inference.card import ModelCard
from fibsem.plugins.loader import load_entry_point_group

logger = logging.getLogger(__name__)

ENTRY_POINT_GROUP = "fibsem.inference.backends"


class BackendUnavailable(RuntimeError):
    """The backend cannot run here, for example because a package is missing."""


class Backend:
    """Load a model file and run it. Subclass and set ``name``."""

    name: str = ""

    def load(self, card: ModelCard, device: str = "cpu") -> Any:
        raise NotImplementedError

    def run(self, handle: Any, batch: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def unload(self, handle: Any) -> None:
        """Release what ``load`` returned. Dropping the reference is usually enough."""


class OnnxBackend(Backend):
    name = "onnx"

    def load(self, card: ModelCard, device: str = "cpu") -> Any:
        try:
            import onnxruntime
        except ImportError as e:
            raise BackendUnavailable(
                "onnxruntime is not installed (pip install fibsem[inference])"
            ) from e
        providers = ["CPUExecutionProvider"]
        if device == "cuda":
            providers.insert(0, "CUDAExecutionProvider")
        return onnxruntime.InferenceSession(card.model_path, providers=providers)

    def run(self, handle: Any, batch: np.ndarray) -> np.ndarray:
        name = handle.get_inputs()[0].name
        return handle.run(None, {name: batch})[0]


_BUILT_IN: Dict[str, Type[Backend]] = {OnnxBackend.name: OnnxBackend}


def backend_classes() -> Dict[str, Type[Backend]]:
    """Built-in backends, then plugins; a plugin never replaces a built-in."""
    found: Dict[str, Type[Backend]] = dict(_BUILT_IN)
    records = load_entry_point_group(
        ENTRY_POINT_GROUP,
        base_cls=Backend,
        name_of=lambda cls: cls.name,
        kind="backend",
    )
    for record in records:
        if record.obj is not None and record.name not in found:
            found[record.name] = record.obj
    return found


def get_backend(name: str) -> Backend:
    classes = backend_classes()
    if name not in classes:
        raise BackendUnavailable(
            f"no inference backend '{name}' (available: {', '.join(sorted(classes))})"
        )
    return classes[name]()


# -- shared pre- and post-processing --------------------------------------------


def normalise(image: np.ndarray, how: str, clip_std: float = 3.0) -> np.ndarray:
    img = image.astype(np.float32)
    if how in ("zscore", "clip_zscore"):
        mean, std = float(img.mean()), max(float(img.std()), 1e-8)
        if how == "clip_zscore":
            img = np.clip(img, mean - clip_std * std, mean + clip_std * std)
        img = (img - mean) / std
    elif how == "unit":
        if np.issubdtype(image.dtype, np.integer):
            img /= float(np.iinfo(image.dtype).max)
    return img


def to_batch(image: np.ndarray, channels: int) -> np.ndarray:
    """A normalised 2D image as a ``(1, channels, H, W)`` batch."""
    if image.ndim != 2:
        raise ValueError(f"expected a 2D image, got shape {image.shape}")
    return np.repeat(image[None, None], channels, axis=1).astype(np.float32)


def window_starts(size: int, window: int, step: float) -> List[int]:
    """Window start positions along one axis, evenly spread so the last window
    ends at the image edge (the same spacing nnU-Net uses)."""
    if size <= window:
        return [0]
    n = int(np.ceil((size - window) / (window * step))) + 1
    stride = (size - window) / (n - 1)
    return [int(round(stride * i)) for i in range(n)]


def gaussian_weights(window: Tuple[int, int], sigma_scale: float = 1 / 8) -> np.ndarray:
    """Per-pixel blending weights: high in the window's centre, low at its edge."""
    axes = []
    for n in window:
        x = np.arange(n, dtype=np.float32) - n // 2
        axes.append(np.exp(-0.5 * (x / (n * sigma_scale)) ** 2))
    w = np.outer(axes[0], axes[1])
    w /= w.max()
    return np.maximum(w, w[w > 0].min()).astype(np.float32)


def run_whole(backend: Backend, handle: Any, batch: np.ndarray) -> np.ndarray:
    return backend.run(handle, batch)[0]


def run_windows(
    backend: Backend,
    handle: Any,
    batch: np.ndarray,
    window: Tuple[int, int],
    step: float,
    max_batch: int = 4,
) -> np.ndarray:
    """Logits for the whole image from Gaussian-blended overlapping windows."""
    _, c, h, w = batch.shape
    wh, ww = window
    pad_h, pad_w = max(0, wh - h), max(0, ww - w)
    if pad_h or pad_w:
        batch = np.pad(batch, ((0, 0), (0, 0), (0, pad_h), (0, pad_w)))
    H, W = batch.shape[2:]
    weights = gaussian_weights(window)
    total: Optional[np.ndarray] = None
    norm = np.zeros((H, W), dtype=np.float32)
    corners = [
        (y, x) for y in window_starts(H, wh, step) for x in window_starts(W, ww, step)
    ]
    for i in range(0, len(corners), max_batch):
        chunk = corners[i : i + max_batch]
        tiles = np.concatenate([batch[:, :, y : y + wh, x : x + ww] for y, x in chunk])
        logits = backend.run(handle, tiles)
        if total is None:
            total = np.zeros((logits.shape[1], H, W), dtype=np.float32)
        for (y, x), out in zip(chunk, logits):
            total[:, y : y + wh, x : x + ww] += out * weights
            norm[y : y + wh, x : x + ww] += weights
    assert total is not None
    return (total / norm)[:, :h, :w]


def predict_logits(
    backend: Backend, handle: Any, card: ModelCard, image: np.ndarray
) -> np.ndarray:
    """``(classes, H, W)`` logits for one 2D image, following the card."""
    h, w = image.shape[:2]
    long_side = card.plan.resize_long_side
    resized = long_side is not None and long_side != max(h, w)
    if resized:
        scale = long_side / max(h, w)
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        image = cv2.resize(
            image.astype(np.float32), size, interpolation=cv2.INTER_CUBIC
        )
    batch = to_batch(
        normalise(image, card.input.normalise, card.input.clip_std),
        card.input.channels,
    )
    if card.plan.kind == "window":
        assert card.plan.window is not None
        logits = run_windows(backend, handle, batch, card.plan.window, card.plan.step)
    else:
        logits = run_whole(backend, handle, batch)
    if resized:
        logits = np.stack(
            [cv2.resize(c, (w, h), interpolation=cv2.INTER_LINEAR) for c in logits]
        )
    return logits
