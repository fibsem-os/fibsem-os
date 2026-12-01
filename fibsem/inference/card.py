"""A model's card: the ``model.json`` beside its weights.

The card says what the model answers (its task), how to feed it (channels,
normalisation, whole image or sliding windows) and what its output classes
mean. Callers ask for classes by name or role, so a retrained model with its
class ids in a different order needs a new card, not new code.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

CARD_FILENAME = "model.json"
CARD_FORMAT = 1

SEMANTIC_SEGMENTATION = "semantic_segmentation"
TASKS = (SEMANTIC_SEGMENTATION,)

NORMALISATIONS = ("zscore", "clip_zscore", "unit", "none")
PLANS = ("whole", "window")
_COLOR = re.compile(r"#[0-9a-fA-F]{6}")


class CardError(ValueError):
    """The card is missing, unreadable, or asks for something unsupported."""


@dataclass(frozen=True)
class ModelClass:
    id: int
    name: str
    role: Optional[str] = None
    # How the class is drawn, "#rrggbb"; None takes the palette's colour.
    color: Optional[str] = None


@dataclass(frozen=True)
class InputSpec:
    channels: int = 1
    # zscore: subtract the image's mean, divide by its standard deviation.
    # clip_zscore: clip to the mean +/- clip_std standard deviations first,
    # then z-score with the unclipped mean and standard deviation.
    # unit: divide by the dtype's full scale (255 for uint8, 65535 for uint16).
    normalise: str = "zscore"
    clip_std: float = 3.0
    beams: Tuple[str, ...] = ()
    pixel_size_m: Optional[Tuple[float, float]] = None


@dataclass(frozen=True)
class Plan:
    kind: str = "whole"
    window: Optional[Tuple[int, int]] = None
    step: float = 0.5
    # Resize the image (bicubic) so its longer side is this many pixels before
    # it is run, and the logits back to the image's size after; None keeps it.
    resize_long_side: Optional[int] = None


@dataclass(frozen=True)
class ModelCard:
    name: str
    version: str
    task: str
    backend: str
    file: str
    classes: Tuple[ModelClass, ...]
    input: InputSpec = field(default_factory=InputSpec)
    plan: Plan = field(default_factory=Plan)
    description: str = ""
    source: Dict[str, Any] = field(default_factory=dict)
    # The folder the card was read from; ``file`` is relative to it.
    folder: str = ""

    @property
    def model_path(self) -> str:
        return os.path.join(self.folder, self.file)

    @property
    def label(self) -> str:
        return f"{self.name}@{self.version}"

    def class_id(self, key: str) -> int:
        """The id of the class whose role or name is ``key``."""
        for c in self.classes:
            if c.role == key:
                return c.id
        for c in self.classes:
            if c.name == key:
                return c.id
        known = ", ".join(c.role or c.name for c in self.classes)
        raise KeyError(f"{self.label} has no class '{key}' (it has: {known})")

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "format": CARD_FORMAT,
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "task": self.task,
            "backend": self.backend,
            "file": self.file,
            "classes": [
                {
                    "id": c.id,
                    "name": c.name,
                    **({"role": c.role} if c.role else {}),
                    **({"color": c.color} if c.color else {}),
                }
                for c in self.classes
            ],
            "input": {
                "channels": self.input.channels,
                "normalise": self.input.normalise,
                "beams": list(self.input.beams),
            },
            "plan": {"kind": self.plan.kind},
            "source": dict(self.source),
        }
        if self.input.pixel_size_m is not None:
            out["input"]["pixel_size_m"] = list(self.input.pixel_size_m)
        if self.input.normalise == "clip_zscore":
            out["input"]["clip_std"] = self.input.clip_std
        if self.plan.kind == "window":
            out["plan"]["window"] = list(self.plan.window or ())
            out["plan"]["step"] = self.plan.step
        if self.plan.resize_long_side is not None:
            out["plan"]["resize_long_side"] = self.plan.resize_long_side
        return out


def parse_class_spec(spec: str) -> Tuple[str, Optional[str], Optional[str]]:
    """``name[=role][:#rrggbb]``, as the exporters take a class on the command
    line, as (name, role, colour)."""
    head, sep, color = spec.partition(":")
    if sep and not _COLOR.fullmatch(color):
        raise CardError(f"{spec!r}: the colour after ':' must be #rrggbb")
    name, _, role = head.partition("=")
    if not name:
        raise CardError(f"{spec!r} has no class name")
    return name, role or None, color.lower() if sep else None


def _require(d: Dict[str, Any], key: str, where: str) -> Any:
    if key not in d:
        raise CardError(f"{where}: missing '{key}'")
    return d[key]


def card_from_dict(d: Dict[str, Any], folder: str = "") -> ModelCard:
    where = os.path.join(folder, CARD_FILENAME) if folder else "card"
    fmt = d.get("format", CARD_FORMAT)
    if fmt != CARD_FORMAT:
        raise CardError(
            f"{where}: format {fmt} is not supported (expected {CARD_FORMAT})"
        )
    task = _require(d, "task", where)
    if task not in TASKS:
        raise CardError(
            f"{where}: task '{task}' is not supported (supported: {', '.join(TASKS)})"
        )

    classes = []
    for c in _require(d, "classes", where):
        color = c.get("color")
        if color is not None and not _COLOR.fullmatch(str(color)):
            raise CardError(
                f"{where}: class {c.get('name')!r} color {color!r} is not #rrggbb"
            )
        classes.append(
            ModelClass(
                id=int(c["id"]),
                name=str(c["name"]),
                role=c.get("role"),
                color=None if color is None else str(color).lower(),
            )
        )
    ids = [c.id for c in classes]
    if len(set(ids)) != len(ids):
        raise CardError(f"{where}: class ids repeat: {ids}")

    inp = d.get("input", {})
    normalise = inp.get("normalise", "zscore")
    if normalise not in NORMALISATIONS:
        raise CardError(
            f"{where}: normalise '{normalise}' is not one of {NORMALISATIONS}"
        )
    pixel_range = inp.get("pixel_size_m")
    clip_std = float(inp.get("clip_std", 3.0))
    if clip_std <= 0:
        raise CardError(f"{where}: clip_std must be above 0, got {clip_std}")
    input_spec = InputSpec(
        channels=int(inp.get("channels", 1)),
        normalise=normalise,
        clip_std=clip_std,
        beams=tuple(inp.get("beams", ())),
        pixel_size_m=tuple(pixel_range) if pixel_range else None,
    )

    p = d.get("plan", {})
    kind = p.get("kind", "whole")
    if kind not in PLANS:
        raise CardError(f"{where}: plan '{kind}' is not one of {PLANS}")
    window = p.get("window")
    if kind == "window" and (not window or len(window) != 2):
        raise CardError(f"{where}: a window plan needs 'window': [height, width]")
    step = float(p.get("step", 0.5))
    if not 0 < step <= 1:
        raise CardError(f"{where}: plan step must be in (0, 1], got {step}")
    resize = p.get("resize_long_side")
    if resize is not None and int(resize) < 1:
        raise CardError(f"{where}: resize_long_side must be a size in pixels")
    plan = Plan(
        kind=kind,
        window=tuple(int(v) for v in window) if window else None,
        step=step,
        resize_long_side=None if resize is None else int(resize),
    )

    return ModelCard(
        name=str(_require(d, "name", where)),
        version=str(_require(d, "version", where)),
        task=task,
        backend=str(d.get("backend", "onnx")),
        file=str(_require(d, "file", where)),
        classes=tuple(classes),
        input=input_spec,
        plan=plan,
        description=str(d.get("description", "")),
        source=dict(d.get("source", {})),
        folder=folder,
    )


def load_card(path: str) -> ModelCard:
    """Read the card for ``path``: a card file, the folder holding one, or a
    model file with its card beside it."""
    path = os.path.abspath(os.path.expanduser(path))
    if os.path.isdir(path):
        card_path = os.path.join(path, CARD_FILENAME)
    elif os.path.basename(path) == CARD_FILENAME:
        card_path = path
    else:
        card_path = os.path.join(os.path.dirname(path), CARD_FILENAME)
    if not os.path.isfile(card_path):
        raise CardError(f"no {CARD_FILENAME} found for {path}")
    try:
        with open(card_path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        raise CardError(f"{card_path}: cannot be read: {e}") from e
    card = card_from_dict(data, folder=os.path.dirname(card_path))
    if not os.path.isfile(card.model_path):
        raise CardError(f"{card_path}: model file '{card.file}' is missing")
    return card


def save_card(card: ModelCard, folder: str) -> str:
    path = os.path.join(folder, CARD_FILENAME)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(card.to_dict(), f, indent=2)
        f.write("\n")
    return path


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
