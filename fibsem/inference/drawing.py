"""Drawing a segmentation: one colour per class, over the grey image.

The same colours everywhere a mask is shown (the saved pictures, ``plot``), so
a class looks the same in each.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from fibsem.inference.card import ModelCard
from fibsem.theme.plots import DARK, plot_theme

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


def colours(card: ModelCard) -> Dict[int, Tuple[int, int, int]]:
    """{class id: rgb} for each class but the background: the card's colour
    for the class, else the palette's."""
    out = {}
    for i, c in enumerate(sorted(card.classes, key=lambda c: c.id)):
        if c.role != "background" and c.name != "background":
            out[c.id] = _rgb(c.color) if c.color else PALETTE[i % len(PALETTE)]
    return out


def _rgb(hex_colour: str) -> Tuple[int, int, int]:
    h = hex_colour.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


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


def _scalebar_length(width_m: float) -> float:
    """A round length (1, 2 or 5 times a power of ten) near a fifth of the width."""
    target = width_m / 5
    power = 10 ** np.floor(np.log10(target))
    return max((m * power for m in (1, 2, 5) if m * power <= target), default=power)


def _length_text(metres: float) -> str:
    for unit, scale in (("mm", 1e-3), ("µm", 1e-6), ("nm", 1e-9)):
        if metres >= scale:
            return f"{metres / scale:g} {unit}"
    return f"{metres:g} m"


def plot(
    image: np.ndarray,
    mask: np.ndarray,
    card: ModelCard,
    ax: Optional[Any] = None,
    pixel_size_m: Optional[float] = None,
):
    """The mask over the image on *ax* (a new figure in fibsem's dark plot
    theme when None), with a legend of the class names and, with
    *pixel_size_m*, a scale bar. Returns the figure."""
    if ax is None:
        import matplotlib.pyplot as plt

        with plot_theme(DARK):
            fig, ax = plt.subplots(
                figsize=(8, 8 * mask.shape[0] / mask.shape[1]), layout="constrained"
            )
            _draw(ax, image, mask, card, pixel_size_m)
        return fig
    _draw(ax, image, mask, card, pixel_size_m)
    return ax.figure


def _draw(ax, image, mask, card, pixel_size_m) -> None:
    from matplotlib.patches import Patch
    from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar

    drawn = colours(card)
    ax.imshow(overlay(image, mask, drawn))
    ax.set_axis_off()
    ax.set_title(card.label)
    names = {
        c.id: c.name if c.role in (None, c.name) else f"{c.name} ({c.role})"
        for c in card.classes
    }
    handles = [
        Patch(color=np.array(rgb) / 255, label=names[class_id])
        for class_id, rgb in drawn.items()
    ]
    if handles:
        ax.legend(handles=handles, loc="upper right", framealpha=0.8)
    if pixel_size_m:
        length = _scalebar_length(mask.shape[1] * pixel_size_m)
        bar = AnchoredSizeBar(
            ax.transData,
            length / pixel_size_m,
            _length_text(length),
            "lower right",
            pad=0.6,
            color="white",
            frameon=True,
            size_vertical=max(2, mask.shape[0] // 150),
        )
        bar.patch.set(facecolor="black", alpha=0.5, edgecolor="none")
        ax.add_artist(bar)
