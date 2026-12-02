import logging
import os
from typing import List

import numpy as np
from huggingface_hub import hf_hub_download

from fibsem import config as cfg

logger = logging.getLogger(__name__)


# helper functions
def decode_segmap(image, nc=5):
    """
    Decode segmentation class mask into an RGB image mask
    ref: https://learnopencv.com/pytorch-for-beginners-semantic-segmentation-using-torchvision/
    """

    # 0=background, 1=lamella, 2= needle
    label_colors = np.zeros((8, 3))
    label_colors[1, :] = (255, 0, 0)
    label_colors[2, :] = (0, 255, 0)
    label_colors[3, :] = (0, 255, 255)
    label_colors[4, :] = (255, 255, 0)
    label_colors[5, :] = (255, 0, 255)
    label_colors[6, :] = (0, 0, 255)
    label_colors[7, :] = (128, 0, 0)  # TODO: convert this to use CLASS_COLORS

    r = np.zeros_like(image, dtype=np.uint8)
    g = np.zeros_like(image, dtype=np.uint8)
    b = np.zeros_like(image, dtype=np.uint8)

    # TODO: make this more efficient
    # apply the class label colours to each pixel
    for class_idx in range(1, nc + 1):
        idx = image == class_idx
        r[idx] = label_colors[class_idx, 0]
        g[idx] = label_colors[class_idx, 1]
        b[idx] = label_colors[class_idx, 2]

    rgb_mask = np.stack([r, g, b], axis=-1).squeeze()
    return rgb_mask


def decode_segmap_v2(image, colormap: List[tuple] = None) -> np.ndarray:
    """
    Decode segmentation class mask into an RGB image mask
    ref: https://learnopencv.com/pytorch-for-beginners-semantic-segmentation-using-torchvision/
    """

    if colormap is None:
        from fibsem.segmentation.config import CLASS_COLORS_RGB

        colormap = CLASS_COLORS_RGB

    rgb_mask = np.zeros((image.shape[0], image.shape[1], 3), dtype=np.uint8)
    unique_labels = np.unique(image)

    for class_idx in unique_labels:
        rgb_mask[image == class_idx] = colormap[class_idx]

    return rgb_mask


## Huggingface Utils


def download_checkpoint(checkpoint: str):
    if os.path.exists(checkpoint):
        checkpoint = checkpoint
    else:
        checkpoint = hf_hub_download(repo_id=cfg.HUGGINFACE_REPO, filename=checkpoint)
    return checkpoint
