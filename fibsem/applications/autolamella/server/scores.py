"""What the agent's review list scores an AutoLamella run on
(`AppContext.score_kinds`)."""

from fibsem.server.agent.review import ScoreKind

# What the agent's review list scores an AutoLamella run on: a grid's site
# list, a lamella's placement, target and polishing.
SCORE_KINDS = [
    ScoreKind(
        "site-selection",
        "Site",
        "site picked",
        "Say why in the note, and mark a better square if there is one.",
        grid_in_about=True,
        new_items=True,
        old_names=("sites",),
    ),
    ScoreKind(
        "site-coverage",
        "Coverage",
        "grid",
        "Mark the good squares it missed.",
        per_grid=True,
    ),
    ScoreKind(
        "site-setup",
        "Setup",
        "lamella",
        "Mark where the lamella should go.",
        task_types=("SELECT_MILLING_POSITION",),
    ),
    ScoreKind("target", "Target", "lamella", "Mark the right target."),
    ScoreKind(
        "polishing",
        "Polishing",
        "lamella",
        "Say why in the note: too thick, too thin, damaged.",
        # Polishing, with or without the FM between passes.
        task_types=("MILL_POLISHING", "MILL_COINCIDENT"),
    ),
]
