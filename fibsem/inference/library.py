"""The models installed on this PC: one folder, each model in a subfolder of
its own with its card (``model.json``) beside its weights.

This is a folder read, not a registry: a model is installed by copying its
folder in, and removed by deleting it. A caller names a model by its subfolder
(``grid-cells``), its card's name (``name@version``, or ``name`` for the
newest version) or any path
`load_card` takes.
"""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Tuple

from fibsem import paths
from fibsem.config import load_user_preferences
from fibsem.inference.card import CARD_FILENAME, CardError, ModelCard, load_card

MODELS_FOLDER_NAME = "models"


def default_folder() -> str:
    """``models`` under this install's state folder (``~/.fibsem/models``)."""
    return os.path.join(str(paths.state_root()), MODELS_FOLDER_NAME)


def models_folder(preferred: Optional[str] = None) -> str:
    """*preferred* (a preference, possibly empty) or the default folder."""
    return os.path.abspath(os.path.expanduser(preferred or default_folder()))


def card_answer(card: ModelCard) -> Dict[str, Any]:
    """What a model is, for a person or an agent choosing one."""
    return {
        "name": card.name,
        "version": card.version,
        "label": card.label,
        "description": card.description,
        "task": card.task,
        "backend": card.backend,
        "path": card.folder,
        "classes": [
            {"id": c.id, "name": c.name, "role": c.role, "color": c.color}
            for c in card.classes
        ],
        "beams": list(card.input.beams),
        "pixel_size_m": (
            None if card.input.pixel_size_m is None else list(card.input.pixel_size_m)
        ),
    }


def scan(folder: str) -> Dict[str, Any]:
    """Every model in *folder*'s subfolders, and each card that can't be read
    with its reason. A missing folder holds no models."""
    models: List[ModelCard] = []
    refused: List[Dict[str, str]] = []
    names = sorted(os.listdir(folder)) if os.path.isdir(folder) else []
    for name in names:
        sub = os.path.join(folder, name)
        if not os.path.isfile(os.path.join(sub, CARD_FILENAME)):
            continue
        try:
            models.append(load_card(sub))
        except CardError as e:
            refused.append({"path": sub, "reason": str(e)})
    return {"folder": folder, "models": models, "refused": refused}


def _version_key(version: str) -> Tuple[Tuple[int, Any], ...]:
    """Versions compared part by part, numbers as numbers: 2026.12.01 is
    newer than 2026.9.30, and 10 newer than 9."""
    parts = re.findall(r"\d+|[^\d.\-_]+", version)
    return tuple((0, int(p)) if p.isdigit() else (1, p) for p in parts)


def _is_path(model: str) -> bool:
    return os.sep in model or "/" in model or model.startswith("~")


def resolve(model: str, folder: str) -> str:
    """The path of the model *model* names: a path to a model folder, card or
    weights file; else the name of a subfolder of *folder* holding a card;
    else the card name of a model in *folder*: ``name@version``, or ``name``
    for its newest version. Raises CardError saying
    what is installed when nothing matches."""
    given = os.path.abspath(os.path.expanduser(model))
    if os.path.exists(given) and _is_path(model):
        return given
    sub = os.path.join(folder, model)
    if not _is_path(model) and os.path.isfile(os.path.join(sub, CARD_FILENAME)):
        return os.path.abspath(sub)
    cards = scan(folder)["models"]
    exact = [c for c in cards if c.label == model]
    if exact:
        return exact[0].folder
    named = [c for c in cards if c.name == model]
    if named:
        return max(named, key=lambda c: _version_key(c.version)).folder
    known = ", ".join(sorted(c.label for c in cards)) or "none"
    raise CardError(f"no model {model!r} in {folder} (installed: {known})")


def locate(model: str, folder: Optional[str] = None) -> str:
    """`resolve` against *folder*, or against the models folder the
    preferences name when none is given. A path is taken as it is."""
    if _is_path(model):
        return os.path.abspath(os.path.expanduser(model))
    if folder is None:
        folder = models_folder(load_user_preferences().shared.models_folder)
    return resolve(model, folder)
