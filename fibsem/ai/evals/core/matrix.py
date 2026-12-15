"""A matrix run: the same cases, on one commit, under every combination of
model and ablation (`ablations`, each naming its playbook), or of model and
playbook (by name; the base one, fibsem-agent, unless more are asked for),
each combination ("cell") in its own folder. Repeat 1 of every cell runs
before repeat 2 of any, so a matrix stopped part way is still even; run it
again into the same folder to carry on."""

import itertools
import json
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

from fibsem.ai.evals import tasks
from fibsem.ai.evals.core import trace, visual
from fibsem.ai.evals.core.ablations import Ablation
from fibsem.ai.evals.core.cases import Case
from fibsem.ai.evals.core.runner import (
    RESULT,
    RunConfig,
    case_budget,
    run_cases,
    run_dir,
)

MATRIX = "matrix.json"


@dataclass(frozen=True)
class Cell:
    model: str
    playbook: str
    ablation: Optional[Ablation] = None

    @property
    def column(self) -> str:
        """What the cell runs besides its model: its ablation, else its
        playbook."""
        return (self.ablation.name or "") if self.ablation else self.playbook

    @property
    def name(self) -> str:
        return f"{self.model}-{self.column}"

    def config(self, base: RunConfig, out: Path) -> RunConfig:
        return replace(
            base,
            out=Path(out) / self.name,
            model=self.model,
            ablation=self.ablation,
            playbook=self.playbook,
        )


def cells(
    models: Iterable[str],
    playbooks: Iterable[str] = (),
    ablations: Iterable[Ablation] = (),
) -> List[Cell]:
    """Every model with every ablation, when there are any, else with every
    playbook."""
    ablations = list(ablations)
    if ablations:
        return [Cell(m, a.playbook, a) for m, a in itertools.product(models, ablations)]
    return [Cell(m, p) for m, p in itertools.product(models, playbooks)]


class MatrixError(RuntimeError):
    pass


def start(out: Path, grid: List[Cell], version: Dict[str, Any]) -> None:
    """Write the matrix's record, or check that a matrix already in *out*
    ran the same code and ablation files: cells on another commit, skills or
    ablation don't compare."""
    out = Path(out)
    record = out / MATRIX
    setups = {
        c.name: {
            "model": c.model,
            "column": c.column,
            "playbook": c.playbook,
            "ablation_hash": c.ablation.hash if c.ablation else None,
        }
        for c in grid
    }
    if record.is_file():
        before = json.loads(record.read_text())
        old = before.get("version") or {}
        for key in ("commit", "skills", "knowledge"):
            if old.get(key) != version.get(key):
                raise MatrixError(
                    f"{out} ran with {key} {old.get(key)}, this checkout has "
                    f"{version.get(key)}: give a new --out, or check out "
                    "the matrix's commit."
                )
        for name, setup in (before.get("setups") or {}).items():
            then, now = setup.get("ablation_hash"), (setups.get(name) or {})
            if then and now and then != now.get("ablation_hash"):
                raise MatrixError(
                    f"{out} ran {setup.get('column')} from another version of its "
                    "ablation file: give a new --out, or put the file back."
                )
    out.mkdir(parents=True, exist_ok=True)
    record.write_text(
        json.dumps(
            {"cells": [c.name for c in grid], "setups": setups, "version": version},
            indent=2,
        )
    )


def run_matrix(
    cases: List[Case],
    out: Path,
    grid: List[Cell],
    base: RunConfig,
    on_result: Optional[Callable[[Dict[str, Any]], None]] = None,
    on_start: Optional[Callable[[Cell, Case, int], None]] = None,
) -> List[Dict[str, Any]]:
    """Every cell, repeat by repeat; the results in the order they finish.
    *on_start* hears of each run as it starts: its cell, case and repeat."""
    results = []
    for repeat in range(1, base.repeats + 1):
        for cell in grid:
            config = replace(cell.config(base, out), repeats=repeat)
            started = None
            if on_start is not None:
                started = lambda case, r, cell=cell: on_start(cell, case, r)  # noqa: E731
            results += run_cases(cases, config, on_result, started)
    return results


def plan_text(cases: List[Case], out: Path, grid: List[Cell], base: RunConfig) -> str:
    """What a matrix will run, before it starts: a table of models against
    ablations (or playbooks), each with its runs and how many already have
    their result and are kept; then the cases and the spending cap."""
    out = Path(out)
    columns = list(dict.fromkeys((c.ablation, c.playbook) for c in grid))
    models = list(dict.fromkeys(c.model for c in grid))
    one_playbook = len({p for _, p in columns}) == 1
    heads = [
        ((a.name or "") if a else p) + (f", {p}" if a and not one_playbook else "")
        for a, p in columns
    ]
    rows = []
    total = to_run = 0
    cap = 0.0
    for model in models:
        row = []
        for ablation, playbook in columns:
            cell = Cell(model, playbook, ablation)
            if cell not in grid:
                row.append("-")
                continue
            config = cell.config(base, out)
            runs = [(case, r) for case in cases for r in range(1, base.repeats + 1)]
            left = [
                case
                for case, r in runs
                if not (run_dir(config, case, r) / RESULT).is_file()
            ]
            total += len(runs)
            to_run += len(left)
            cap += sum(case_budget(case, config) for case in left)
            kept = len(runs) - len(left)
            row.append(f"{len(runs)} runs" + (f" ({kept} kept)" if kept else ""))
        rows.append([model, *row])
    lines = visual.aligned(["Model", *heads], rows)
    playbook = columns[0][1] if one_playbook else None
    return "\n".join(
        [
            f"Matrix into {out}",
            f"{len(cases)} cases x {base.repeats} repeats per cell"
            + (f", playbook: {playbook}" if playbook else ""),
            "",
            *lines,
            "",
            f"{total} runs: {total - to_run} kept, {to_run} to run, at most "
            f"${base.budget_usd:.2f} each unless a case sets its own "
            f"(${cap:.2f} in all).",
            "Cases: " + ", ".join(c.id for c in cases),
        ]
    )


def _task_skills(case_id: str, items) -> List[str]:
    names = set()
    for _, (result, _) in items:
        names |= {s.get("task") for s in result.get("scores") or []}
        names.add(result.get("task"))
    return sorted({tasks.get(n).skill for n in names if tasks.get(n)})


def skills_table(folders: List[Path], names: Optional[List[str]] = None) -> str:
    """For each case and cell, the repeats that read every skill the case's
    task is decided by."""
    cells_: Dict[str, Dict[int, str]] = defaultdict(dict)
    for n, folder in enumerate(folders):
        for case_id, items in visual.load_runs(folder).items():
            needed = _task_skills(case_id, items)
            read = [
                set(needed) <= set(trace.read_run(run_folder).skills)
                for run_folder, _ in items
            ]
            cells_[case_id][n] = f"{sum(read)}/{len(read)}"
    return _case_table("Case: task skill read", cells_, folders, names)


def code_table(folders: List[Path], names: Optional[List[str]] = None) -> str:
    """For each case and cell, the repeats that ran code (a command or a
    script of their own), how many commands they ran in all, and how many
    calls Claude Code refused them: a refused call can turn a hit into a miss
    for a reason that is neither the model's nor the ablation's."""
    cells_: Dict[str, Dict[int, str]] = defaultdict(dict)
    for n, folder in enumerate(folders):
        for case_id, items in visual.load_runs(folder).items():
            traces = [trace.read_run(run_folder) for run_folder, _ in items]
            ran = [len(t.ran) for t in traces]
            refused = sum(len(t.refused) for t in traces)
            cells_[case_id][n] = (
                f"{sum(r > 0 for r in ran)}/{len(ran)} ({sum(ran)})"
                + (f", {refused} refused" if refused else "")
            )
    return _case_table(
        "Case: ran code (commands), refused calls", cells_, folders, names
    )


def _case_table(title, cells_, folders, names) -> str:
    rows = [
        [case_id] + [cells_[case_id].get(n, "-") for n in range(len(folders))]
        for case_id in sorted(cells_)
    ]
    head = [title, *(names or [Path(f).name for f in folders])]
    return "\n".join(visual.aligned(head, rows))


def matrix_markdown(out: Path, cases_root: Optional[Path] = None) -> str:
    """The matrix's results: hits and cost per case and cell, then how often
    each cell read the task's skill and ran code."""
    out = Path(out)
    record = json.loads((out / MATRIX).read_text())
    names = [n for n in record["cells"] if (out / n).is_dir()]
    if not names:
        return f"# Matrix: {out.name}\n\nNo runs yet."
    folders = [out / n for n in names]
    labels = _labels(names, record.get("setups") or {})
    version = record.get("version") or {}
    runs = [
        r
        for folder in folders
        for items in visual.load_runs(folder).values()
        for _, (r, _) in items
    ]
    spent = sum(float(r.get("spent_usd") or 0) for r in runs)
    setups = record.get("setups") or {}
    playbooks = {(setups.get(n) or {}).get("playbook") for n in names}
    return "\n\n".join(
        [
            f"# Matrix: {out.name}",
            f"{len(runs)} runs, ${spent:.2f} in all. Commit {version.get('commit')}, "
            f"skills {version.get('skills')}"
            + (
                f", playbook {next(iter(playbooks))}"
                if len(playbooks) == 1 and None not in playbooks
                else ""
            )
            + ".",
            "Hits of repeats (mean cost of a run), scored on the keys as they are now:",
            visual.compare_table(folders, cases_root, labels, with_ran=False),
            skills_table(folders, labels),
            code_table(folders, labels),
        ]
    )


def _labels(names: List[str], setups: Dict[str, Dict[str, str]]) -> List[str]:
    """Short column titles: "opus no-skills"; a cell the record doesn't
    describe keeps its folder's name."""
    return [
        f"{setups[n]['model']} {setups[n]['column']}" if n in setups else n
        for n in names
    ]
