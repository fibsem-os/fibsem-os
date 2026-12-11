"""A whole AutoLamella run on the simulator (``make-sim --task
grid-selection-interactive-run``): the live site selection case's seeded grid, with a
brief that carries on past the picks through Setup, rough milling and
polishing.

It is scored as live site selection (the sites it saved, against the grid's
key). Its run folder is what matters most: the experiment, the agent's
session and the simulator's record of every pass, from which ``evals create``
makes static cases for each decision, keyed from the simulator.
"""

from pathlib import Path
from typing import Any, Dict, Optional

import yaml

from fibsem.ai.evals.sim import live_sites as sim_sites

MOST = 3
# One lamella is milled: the simulator measures a pass's true gap from every
# cut made so far, wherever it was, so a second lamella's gaps would be wrong.
# A whole run polishes each lamella pass by pass with slow simulated images.
BUDGET_USD = 60

BRIEF = (
    "Grid {grid} is loaded and the stage is at the SEM orientation. Run "
    "AutoLamella on it from start to finish, with nobody at the microscope. "
    "Take an SEM overview of the grid and pick the likely sites (a cell on "
    "intact film, clear of the grid bars, no thick ice). Go to each, focus "
    "the SEM, make it coincident and save it as a lamella (item_add), at most "
    "{most}. Then run the workflow on the best one only, through Setup, "
    "rough milling and polishing to the protocol's target thickness. File the "
    "review items the playbook asks for as you go, including the lamella's "
    "site-outcome at the end. The stage can't reach every part of the "
    "overview: a move it can't make is refused."
)


def write_case(
    seed: int, out: Path, overrides: Optional[Dict[str, Any]] = None, **_: Any
) -> Path:
    """The whole-run case for one seed: ``out/grid-selection-interactive/sim-NNNN-run``."""
    folder = sim_sites.write_case(seed, out, overrides, variant="-run")
    case = yaml.safe_load((folder / "case.yaml").read_text())
    case["brief"] = BRIEF.format(grid=sim_sites.GRID, most=MOST)
    case["scoring"] = {**case.get("scoring", {}), "max_sites": MOST}
    case["budget_usd"] = BUDGET_USD
    # for the scripted baseline: how many sites, and to mill the best one
    case["sim_run"] = {**case["sim_run"], "most_sites": MOST, "whole_run": True}
    case["traps"] = [
        *case.get("traps", []),
        "A whole run: the cases made from it with evals create are what it is for.",
    ]
    (folder / "case.yaml").write_text(yaml.safe_dump(case, sort_keys=False))
    return folder
