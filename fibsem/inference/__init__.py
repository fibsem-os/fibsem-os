"""Run trained models on images: the model's card says how, callers ask for classes.

Grid tasks call this in-process; nothing here imports the microscope, a server or Qt.
"""

from fibsem.inference.backends import (
    ENTRY_POINT_GROUP,
    Backend,
    BackendUnavailable,
    OnnxBackend,
    backend_classes,
)
from fibsem.inference.card import (
    CARD_FILENAME,
    CardError,
    ModelCard,
    ModelClass,
    load_card,
    save_card,
)
from fibsem.inference.runtime import (
    LoadedModel,
    Runtime,
    SegmentationResult,
    default_runtime,
)

__all__ = [
    "CARD_FILENAME",
    "ENTRY_POINT_GROUP",
    "Backend",
    "BackendUnavailable",
    "CardError",
    "LoadedModel",
    "ModelCard",
    "ModelClass",
    "OnnxBackend",
    "Runtime",
    "SegmentationResult",
    "backend_classes",
    "default_runtime",
    "load_card",
    "save_card",
    "segment",
]


def segment(path: str, image, **kwargs) -> SegmentationResult:
    """Segment ``image`` with the model ``path`` names (a path, or a model's
    name in the models folder), on the shared runtime."""
    return default_runtime().segment(path, image, **kwargs)
