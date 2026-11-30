"""The model tools: the segmentation models installed on this PC and the one
runtime they run on (`fibsem.inference.tools`). Watch: each reads saved images,
saves its pictures beside them, and moves nothing."""

from typing import Tuple

from fibsem.ai.agent.catalog.spec import ToolSpec, arg

TOOLS: Tuple[ToolSpec, ...] = (
    ToolSpec(
        name="model_list",
        returns="ModelList",
        description=(
            "The segmentation models installed on this PC, from the models folder "
            "(each model in a subfolder with its model.json beside its weights; "
            "~/.fibsem/models unless the preferences name another): per model its "
            "name, version, label (name@version), task, classes (id, name, role: "
            "target, grid_bar, ...), the beams and pixel sizes it was trained on, "
            "its path and whether it is loaded now. loaded lists every model in "
            "memory; refused lists cards that can't be read, with the reason. "
            "Nothing loads."
        ),
        method="GET",
        path="/app/models",
        level="watch",
        router="app",
    ),
    ToolSpec(
        name="model_segment_image",
        returns="ImageSegmented",
        description=(
            "Segment a saved beam image with one model, by its name from "
            "model_list (name@version when several versions are installed) or a "
            "path to its folder: the model loads on first use and stays loaded "
            "while used. Answers per class its pixels and fraction of the image, "
            "the model (name, version, sha256, seconds) and warnings when the "
            "image's beam or pixel size is outside what the model was trained on "
            "(trust the answer less). Saves the class mask (one class id per "
            "pixel, PNG) and a picture of it over the image in drawn/ beside the "
            "image; check the picture before using the mask. Nothing moves."
        ),
        method="POST",
        path="/app/experiment/models/segment",
        level="watch",
        router="app",
        params={
            "path": "a saved image file path inside the experiment folder",
            "model": "the model's name or name@version from model_list, or a path to its folder",
        },
    ),
    ToolSpec(
        name="model_find_lamella_sites",
        returns="ImageSites",
        description=(
            "Lamella sites on one saved FIB image (a tile or a view at the milling "
            "angle), as the Find Lamella Sites grid task finds them on each tile: "
            "segmented with a model whose classes have the roles target and "
            "grid_bar (model_list), the grid fitted to the bars (fit: dice 0-1, "
            "under about 0.6 is a poor fit), each cell checked and scored. Answers "
            "every candidate, best first: pixel, stage_position, score (0-1) and "
            "sub_scores, its square, and rejection (on_grid_bar, near_edge, "
            "too_small, too_large, superseded: another in its square scored "
            "higher; null when accepted). Saves a picture (accepted sites boxed "
            "with their score, refused ones crossed, bars tinted) and the fitted "
            "bar mask (bars, for analysis_find_grid_squares) beside the image; "
            "look at the picture. The milling angle comes from the image's stage "
            "position on the connected microscope, else pass milling_angle_deg. "
            "Records nothing: keep the sites you want with grid_set_sites. Nothing "
            "moves."
        ),
        method="POST",
        path="/app/experiment/models/sites",
        level="watch",
        router="app",
        params={
            "path": "a saved FIB image file path inside the experiment folder",
            "model": "the model's name or name@version from model_list, or a path to its folder",
            "milling_angle_deg": arg(
                "optional: the milling angle the image was taken at, in degrees", float
            ),
            "max_per_square": arg(
                "optional: sites accepted per grid square, best first; 0 keeps all (default 1)",
                int,
            ),
        },
        optional=("milling_angle_deg", "max_per_square"),
    ),
    ToolSpec(
        name="model_unload",
        returns="ModelsUnloaded",
        description=(
            "Free memory: unload one model (its name, label or path), or every "
            "model not in use when none is named. A model a running task is using "
            "stays loaded. Unused models also unload on their own after 10 "
            "minutes. Answers what was unloaded and what is still loaded."
        ),
        method="POST",
        path="/app/models/unload",
        level="watch",
        router="app",
        params={"model": "optional: the model to unload; left out, every idle one"},
        optional=("model",),
    ),
)
