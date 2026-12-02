"""A run's results as one table, a row per task: each task is a part of a
run's score (``grid-squares`` is the squares part of grid), so the rows go
grid, site, milling. Each row has its hit rate out of its runs, its costly
mistakes, its misses by kind (a polishing stop early or late), precision and
recall where the answer is a set, how often every repeat of a case was
right, and what it cost. Sim cases get rows of their own, after the real
ones, so they never mix into the real scores."""

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from fibsem.ai.evals.core.runner import RESULT

# The scores a task's name starts with, in a run's order.
SCORES = ("grid", "site", "milling")
# What a set answer is scored on, beside its hit (``details``).
RATES = ("precision", "recall")


def load_results(out: Path) -> List[Dict[str, Any]]:
    return [json.loads(p.read_text()) for p in sorted(Path(out).rglob(RESULT))]


def summarise(results: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """One row per tier and task (and a case's part): runs, hits, costly
    mistakes, misses by kind, invalid or missing answers, live runs that
    filed no review item for the part (not recorded), mean precision and
    recall where the scores have them, cases right in every repeat, mean cost
    and time."""
    rows: Dict[tuple, Dict[str, Any]] = {}
    per_case: Dict[tuple, Dict[str, List[bool]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for result in results:
        for score in result.get("scores", []):
            tier = result.get("tier") or "real"
            key = (
                tier,
                score["task"],
                score.get("part") or "",
                score.get("headline", True),
            )
            row = rows.setdefault(
                key,
                {
                    "tier": tier,
                    "task": score["task"],
                    "part": score.get("part"),
                    "headline": score.get("headline", True),
                    "runs": 0,
                    "hit": 0,
                    "costly": 0,
                    "invalid": 0,
                    "not_recorded": 0,
                    "misses": {},
                    "rates": {name: [] for name in RATES},
                    "cost_usd": 0.0,
                    "seconds": 0.0,
                },
            )
            row["runs"] += 1
            row["hit"] += score["result"] == "hit"
            row["costly"] += bool((score.get("details") or {}).get("costly"))
            row["invalid"] += score["result"] == "invalid"
            details = score.get("details") or {}
            row["not_recorded"] += details.get("review_item") == "not recorded"
            if score["result"] not in ("hit", "invalid"):
                misses = row["misses"]
                misses[score["result"]] = misses.get(score["result"], 0) + 1
            for name in RATES:
                value = (score.get("details") or {}).get(name)
                if isinstance(value, (int, float)):
                    row["rates"][name].append(float(value))
            row["cost_usd"] += float(result.get("spent_usd") or 0.0)
            row["seconds"] += float(result.get("seconds") or 0.0)
            per_case[key][result["case"]].append(score["result"] == "hit")
    for key, row in rows.items():
        cases = per_case[key]
        row["cases"] = len(cases)
        row["all_repeats_right"] = sum(all(hits) for hits in cases.values())
        row["mean_cost_usd"] = round(row.pop("cost_usd") / row["runs"], 3)
        row["mean_seconds"] = round(row.pop("seconds") / row["runs"], 1)
        for name, values in row.pop("rates").items():
            row[name] = round(sum(values) / len(values), 3) if values else None
    order = {"real": 0, "sim": 1}
    return [
        row
        for _, row in sorted(
            rows.items(),
            key=lambda kv: (order.get(kv[0][0], 2), _score_rank(kv[0][1]), kv[0][1:]),
        )
    ]


def _score_rank(task: str) -> int:
    score = task.split("-")[0]
    return SCORES.index(score) if score in SCORES else len(SCORES)


def misses_text(misses: Dict[str, int]) -> str:
    """The misses, by kind where there is more than plain miss."""
    total = sum(misses.values())
    if not total or set(misses) == {"miss"}:
        return str(total)
    kinds = ", ".join(f"{n} {kind}" for kind, n in sorted(misses.items()))
    return f"{total} ({kinds})"


def rate_text(value: Optional[float]) -> str:
    return "-" if value is None else f"{value:.2f}"


def table(rows: List[Dict[str, Any]]) -> str:
    """The rows as a Markdown table."""
    head = (
        "| Tier | Task | Headline | Hit rate | Costly | Misses | Invalid "
        "| Not recorded | Precision | Recall | Cases right every repeat "
        "| Mean cost | Mean time |"
    )
    lines = [head, "|" + "---|" * 13]
    for row in rows:
        name = row["task"] + (f" ({row['part']})" if row["part"] else "")
        lines.append(
            f"| {row.get('tier', 'real')} | {name} "
            f"| {'yes' if row['headline'] else 'no'} | {row['hit']}/{row['runs']} "
            f"| {row['costly']} | {misses_text(row.get('misses') or {})} "
            f"| {row['invalid']} | {row.get('not_recorded', 0)} "
            f"| {rate_text(row.get('precision'))} "
            f"| {rate_text(row.get('recall'))} "
            f"| {row['all_repeats_right']} of {row['cases']} "
            f"| ${row['mean_cost_usd']:.2f} | {row['mean_seconds']:.0f} s |"
        )
    return "\n".join(lines) + "\n"
