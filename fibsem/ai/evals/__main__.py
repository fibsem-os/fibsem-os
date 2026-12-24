"""``python -m fibsem.ai.evals``: check cases, score one answer, run the agent
on cases and report the results, and make cases from the simulator or a real run."""

import argparse
import importlib
import itertools
import json
import os
import shlex
import sys
from pathlib import Path
from typing import List, Optional

import yaml

from fibsem import paths
from fibsem.ai.agent import playbooks, sources
from fibsem.ai.evals import tasks as eval_tasks
from fibsem.ai.evals.core import (
    ablations,
    casebook,
    casesets,
    folders,
    labruns,
    runlog,
    visual,
)
from fibsem.ai.evals.core import matrix as matrix_mod
from fibsem.ai.evals.core import replay as replay_mod
from fibsem.ai.evals.core import report as report_mod
from fibsem.ai.evals.core import serve as serve_mod
from fibsem.ai.evals.core import trace as trace_mod
from fibsem.ai.evals.core.cases import Case, check_case, find_cases, load_case
from fibsem.ai.evals.core.runner import (
    RunConfig,
    RunnerError,
    checkout,
    code_version,
    run_cases,
)
from fibsem.ai.evals.core.scoring import score_case
from fibsem.ai.evals.real import make as real_make
from fibsem.ai.evals.real import record as real_record
from fibsem.ai.evals.real import sites as real_sites


def _add_from_run(sub) -> None:
    """The from-run command's options."""
    from_run = sub.add_parser(
        "from-run",
        help="draft a static case from a real AutoLamella run's decision; with no "
        "task, list what the run holds for cases",
    )
    from_run.add_argument("experiment", type=Path, help="the copied experiment folder")
    from_run.add_argument("task", nargs="?", choices=real_make.TASKS)
    from_run.add_argument(
        "item",
        nargs="?",
        help="the lamella; the grid for grid-selection; a site check for coincidence",
    )
    from_run.add_argument(
        "--out", type=Path, help="a cases folder (needed with a task)"
    )
    from_run.add_argument(
        "--sessions",
        type=Path,
        action="append",
        default=[],
        help="a folder the run's agent sessions were copied to (repeat for more); "
        "this computer's sessions folder and the experiment folder are searched too",
    )
    from_run.add_argument(
        "--sites", action="store_true", help="list the site checks too"
    )
    from_run.add_argument(
        "--target-nm", type=int, help="polishing: the target thickness"
    )
    from_run.add_argument("--name", help="grid: the case's name in place of the grid's")
    from_run.add_argument(
        "--overview",
        type=Path,
        help="grid: this image (relative to the run) in place of its first overview",
    )
    from_run.add_argument(
        "--no-draft",
        action="store_true",
        help="site-check coincidence: leave the key undrafted",
    )
    from_run.add_argument(
        "--reject-site",
        action="store_true",
        help="placement: the review's Reject means the site shouldn't be milled at all",
    )


def _sims() -> list:
    """The simulator generators the tasks name, beside grid (which writes
    square, label and site cases together)."""
    return [sim for task in eval_tasks.all_tasks().values() for sim in task.sims]


def _add_make_sim(sub) -> None:
    """The make-sim command's options."""
    make_sim = sub.add_parser(
        "make-sim",
        help="make grid cases (squares, labels, sites) from the simulator, one per seed",
    )
    make_sim.add_argument("--out", type=Path, required=True, help="the cases folder")
    make_sim.add_argument("--seeds", type=int, nargs="+", required=True)
    make_sim.add_argument(
        "--beam",
        nargs="+",
        choices=("SEM", "FIB"),
        default=["SEM"],
        help="whose overview: the SEM face on, the FIB at the milling angle, or both",
    )
    make_sim.add_argument(
        "--milling-angle",
        type=float,
        default=38.0,
        help="the FIB overview's milling angle in degrees (default 38)",
    )
    make_sim.add_argument(
        "--coated",
        action="store_true",
        help="grid: overviews of a sputtered and GIS coated grid (sim-NNNN-gis)",
    )
    make_sim.add_argument(
        "--task",
        nargs="+",
        choices=["grid"] + sorted(sim.name for sim in _sims()),
        default=["grid"],
        help="grid: squares, labels and sites from an overview; "
        "milling-polishing: a lamella milled pass by pass; site-correlation: "
        "spot burns round an FM target, with the FIB image and FM stack; "
        "site-placement: where the lamella goes on a FIB image at the milling "
        "angle; site-fm-target: whether an FM stack has a target at the site, "
        "and where; milling-rough: a lamella rough milled step by step, some "
        "steps shallow or the lamella broken; milling-fm-check: a lamella "
        "polished through an FM target with a stack each pass, is the target "
        "still there; an -interactive task's case is run on the simulator (default "
        "grid)",
    )
    make_sim.add_argument(
        "--tiles",
        default=None,
        metavar="RxC",
        help="grid: take the overview as R x C tiles with the app's tiled "
        "overview, such as 3x3 (default one image)",
    )
    make_sim.add_argument(
        "--stage-error",
        type=float,
        nargs="+",
        default=None,
        metavar=("SCALE", "JITTER"),
        help="grid, with --tiles: the simulator's stage error between tiles, a "
        "scale (1.05 = moves 5%% long) and an optional jitter (0.01 = each "
        "move off by about 1%% of its length)",
    )
    make_sim.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="a scene option for every seed, such as crack_density=0.5",
    )


def _add_case_choice(common: argparse.ArgumentParser) -> None:
    """Which of the cases a run takes."""
    common.add_argument(
        "--only", default=None, help="only cases whose path holds this text"
    )
    common.add_argument(
        "--tier",
        choices=("real", "sim", "all"),
        default="all",
        help="only real cases, or only sim cases (default: both, scored apart)",
    )
    common.add_argument(
        "--set",
        default=None,
        help="run exactly this pinned case set (a set's name, or its .set.yaml)",
    )
    common.add_argument(
        "--drafts",
        action="store_true",
        help="run draft cases too (default: only cases a person marked ready, "
        "and cases with no status, such as make-sim's)",
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m fibsem.ai.evals")
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check", help="check every case under a folder")
    check.add_argument("root", type=Path)
    score = sub.add_parser("score", help="score one answer against one case")
    score.add_argument("case", type=Path)
    score.add_argument("answer", type=Path)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("root", type=Path)
    common.add_argument(
        "--out", type=Path, required=True, help="a new folder for the runs"
    )
    common.add_argument(
        "--label",
        default=None,
        help="what the run is called on the evals page (default: its folder's name)",
    )
    common.add_argument("--repeats", type=int, default=3)
    common.add_argument("--jobs", type=int, default=1, help="runs at once (default 1)")
    _add_case_choice(common)
    common.add_argument("--effort", default=None)
    common.add_argument(
        "--budget-usd",
        type=float,
        default=1.0,
        help="each run's spending cap, unless the case sets budget_usd (default 1)",
    )
    common.add_argument(
        "--timeout-min",
        type=float,
        default=20.0,
        help="each run's time limit (default 20)",
    )
    common.add_argument(
        "--knowledge",
        type=Path,
        default=None,
        help="the knowledge folder each run starts from (default: the lab's)",
    )
    common.add_argument(
        "--agent",
        default=None,
        help="the command run in place of fibsem-agent, as one string",
    )
    run = sub.add_parser(
        "run",
        parents=[common],
        help="run the agent on every keyed case under a folder, and score it",
    )
    run.add_argument(
        "--ablation",
        default=None,
        help="the ablation each run starts on, by name (a <name>.ablation.yaml "
        "in the listed folders) or file; it names its own playbook",
    )
    run.add_argument(
        "--playbook",
        default=None,
        help=f"the playbook each run starts on, by name (default {playbooks.DEFAULT}), "
        "when no --ablation is given",
    )
    run.add_argument("--model", default=None)
    run.add_argument(
        "--scripted",
        action="store_true",
        help="run the scripted agent (fibsem.ai.evals.sim.scripted) in "
        "fibsem-agent's place, on the live cases it knows: no model, no usage",
    )
    matrix = sub.add_parser(
        "matrix",
        parents=[common],
        help="run the cases under every model x ablation (or x playbook), each "
        "in its own folder, on one commit",
    )
    matrix.add_argument("--models", default="opus,sonnet")
    matrix.add_argument(
        "--ablations",
        default=None,
        help="ablations by name (each a <name>.ablation.yaml in the listed "
        "folders) or file; each adds a cell per model, on its own playbook",
    )
    matrix.add_argument(
        "--playbooks",
        default=None,
        help="playbooks by name, such as fibsem-agent (the default) or "
        "autolamella, when no --ablations are given; each adds a cell per model",
    )
    matrix.add_argument(
        "--allow-changes",
        action="store_true",
        help="run although the checkout has uncommitted changes",
    )
    matrix_report = sub.add_parser(
        "matrix-report", help="a matrix folder's results as tables"
    )
    matrix_report.add_argument("out", type=Path)
    matrix_report.add_argument("--cases", type=Path, default=None)
    _add_make_sim(sub)
    create = sub.add_parser(
        "create",
        help="static cases from a live simulator run's folder, keyed from the "
        "simulator: its grid overview, each Setup placement, the polishing",
    )
    create.add_argument("run", type=Path, help="one repeat's folder (.../r1)")
    create.add_argument("--out", type=Path, required=True, help="a cases folder")
    _add_from_run(sub)
    report = sub.add_parser("report", help="the results of a run folder, as a table")
    report.add_argument("out", type=Path)
    report.add_argument(
        "--html",
        action="store_true",
        help="also write report.html: the key and every answer on each case's images",
    )
    report.add_argument(
        "--cases",
        type=Path,
        default=None,
        help="the cases folder, for runs made before results kept their case's path",
    )
    compare = sub.add_parser(
        "compare",
        help="run folders side by side (such as one per model), scored with "
        "today's keys",
    )
    compare.add_argument("outs", type=Path, nargs="+")
    compare.add_argument("--cases", type=Path, default=None)
    trace = sub.add_parser(
        "trace",
        help="what the agent did in each repeat: skills read, images, tools, "
        "its words and answer",
    )
    trace.add_argument("out", type=Path)
    trace.add_argument("--only", default=None, help="cases whose id contains this")
    trace.add_argument("--write", type=Path, default=None, help="a markdown file")
    replay = sub.add_parser(
        "replay",
        help="a replay page beside each live repeat: its steps, images and the "
        "simulator's true thickness",
    )
    replay.add_argument("out", type=Path)
    replay.add_argument("--only", default=None, help="cases whose id contains this")
    _add_record_parsers(sub)
    return parser


def _add_record_parsers(sub) -> None:
    """import-run (a lab run), rescore (eval runs on today's keys), serve
    (the evals page), folders and sets."""
    _add_sets_parser(sub)
    lab = sub.add_parser(
        "import-run",
        help="a lab run from a real AutoLamella experiment: its sites, how "
        "they turned out and how long they took, for the Lab runs tab",
    )
    lab.add_argument("experiment", type=Path, help="the experiment's folder")
    lab.add_argument("--out", type=Path, required=True, help="the lab runs folder")
    lab.add_argument(
        "--session",
        type=Path,
        default=None,
        help="the agent session's folder, for its review list",
    )
    lab.add_argument(
        "--grades",
        type=Path,
        default=None,
        help='a YAML file of site name to good or "failed: why", for a run '
        "with no agent",
    )
    lab.add_argument("--label", default=None, help="the run's name on the page")
    rescore = sub.add_parser(
        "rescore",
        help="the results whose scores differ on their cases' keys as they are now",
    )
    rescore.add_argument("out", type=Path, help="a run folder, or a folder of them")
    rescore.add_argument("--cases", type=Path, default=None, help="the cases folder")
    rescore.add_argument(
        "--write",
        action="store_true",
        help="write the scores on today's keys into each result.json (the "
        "scores it had are kept under rescored)",
    )
    serve = sub.add_parser(
        "serve",
        help="the evals page on this computer: each case, to view and edit "
        "its key; each run's results against the keys; and scoring a real "
        "run's agent session",
    )
    serve.add_argument(
        "runs",
        type=Path,
        nargs="?",
        help="a run folder, or a folder of them, for this server only "
        "(the saved folder list is always read)",
    )
    serve.add_argument("--cases", type=Path, default=None, help="a cases folder")
    serve.add_argument("--lab", type=Path, default=None, help="a lab runs folder")
    serve.add_argument("--port", type=int, default=8765)
    listed = sub.add_parser(
        "folders",
        help="the folders serve reads (runs, cases and lab runs, found in "
        "each), kept in ~/.fibsem/evals/folders.yaml: list, add or remove",
    )
    listed.add_argument("action", choices=["list", "add", "remove"])
    listed.add_argument("path", nargs="?", type=Path)


def _add_sets_parser(sub) -> None:
    sets = sub.add_parser(
        "sets",
        help="pinned case sets (NAME.set.yaml in a listed folder): list them, "
        "make one, add cases (a ready case's key pinned as it is, a draft's "
        "when it is marked ready) or take cases out; run --set NAME runs "
        "exactly a set",
    )
    sets.add_argument("action", choices=["list", "new", "add", "remove"])
    sets.add_argument("name", nargs="?", help="the set")
    sets.add_argument("cases", nargs="*", help="case ids (add, remove)")
    sets.add_argument(
        "--in",
        dest="folder",
        type=Path,
        default=None,
        help="new: the folder (default: the listed folder named sets)",
    )


def _sets(args) -> int:
    """List the sets, make one, or add or take out cases."""
    roots = folders.Folders().all()
    cases = [c for root in roots for c in find_cases(root)]
    try:
        if args.action == "list":
            for case_set in casesets.find_sets(roots):
                row = casesets.summary(case_set, cases)
                print(
                    f"{row['name']}: {len(row['cases'])} cases, "
                    f"{row['problems']} can't run as pinned  ({row['path']})"
                )
                for r in row["cases"]:
                    if r["problem"]:
                        print(f"    {r['id']}: {r['problem']}")
            return 0
        if not args.name:
            print(f"sets {args.action} needs a set's name")
            return 2
        if args.action == "new":
            folder = casesets.home(roots, str(args.folder or ""))
            print(f"made {casesets.create(roots, folder, args.name).path}")
            return 0
        case_set = casesets.find(roots, args.name)
        for ref in args.cases:
            if args.action == "add":
                casesets.add(case_set, casebook.find(roots, ref))
            else:
                casesets.remove(case_set, ref)
        print(f"{case_set.name}: {len(case_set.cases)} cases")
    except (casesets.SetError, casebook.NotFound) as e:
        print(f"error: {e}")
        return 2
    return 0


def _folders(args) -> int:
    """List the saved folders, or add or remove one."""
    if args.action == "list":
        print(f"# {folders.list_file()}")
        for path in folders.read():
            there = "" if Path(path).expanduser().is_dir() else "  (not found)"
            print(f"{path}{there}")
        return 0
    if args.path is None:
        print(f"folders {args.action} needs a path")
        return 2
    try:
        if args.action == "add":
            print(f"added {folders.add(args.path)}")
        else:
            folders.remove(args.path)
            print(f"removed {args.path}")
    except folders.FolderError as e:
        print(e)
        return 2
    return 0


def _records(args) -> int:
    """rescore, serve, or import-run."""
    if args.command == "serve":
        serve_mod.serve(args.runs, args.cases, args.port, args.lab)
        return 0

    if args.command == "folders":
        return _folders(args)

    if args.command == "sets":
        return _sets(args)

    if args.command == "rescore":
        return _rescore(args)

    try:
        folder = labruns.import_run(
            args.experiment, args.out, args.session, args.grades, args.label
        )
    except (labruns.LabRunError, FileNotFoundError, ValueError) as e:
        print(e)
        return 2
    print(f"Wrote {folder}")
    return 0


def _start_record(args, config, keyed) -> None:
    """The run's run.json, with its one setup."""
    knowledge = config.knowledge or paths.state_root() / "knowledge"
    config.version = code_version(knowledge)
    setup = _setup(
        config.model or "default",
        config,
        config.ablation,
        config.ablation.playbook if config.ablation else config.playbook,
        config.version,
    )
    runlog.start(
        args.out, "run", args.label, [setup], keyed, args.repeats, args.chosen_set
    )


def _setup(model, config, ablation, playbook, version) -> dict:
    """A setup as run.json records it (`runlog.setup_of`)."""
    return {
        "model": model,
        "effort": config.effort,
        "ablation": ablation.name if ablation else None,
        "ablation_hash": ablation.hash if ablation else None,
        "playbook": playbook or playbooks.DEFAULT,
        **{k: version.get(k) for k in runlog.VERSION_KEYS},
    }


def _chosen(args) -> Optional[List[Case]]:
    """The cases a run takes: under its folder, narrowed by --only and
    --tier, drafts left out unless --drafts, or exactly the pinned --set.
    None, having said why, when they can't run."""
    cases = [
        c
        for c in find_cases(args.root)
        if (args.only is None or args.only in c.path.as_posix())
        and args.tier in ("all", c.tier)
    ]
    args.chosen_set = None
    if args.set:
        try:
            case_set = casesets.find(folders.Folders().all(), args.set)
            left = [] if args.drafts else casesets.drafts_in(case_set, cases)
            cases = casesets.choose(case_set, cases, drafts=args.drafts)
        except casesets.SetError as e:
            print(f"error: {e}")
            return None
        args.chosen_set = {"name": case_set.name, "path": str(case_set.path)}
        print(f"The set {case_set.name}: {len(cases)} cases")
        if left:
            print(
                f"Leaving out {len(left)} cases not yet ready (--drafts runs them too)"
            )
    else:
        drafts = [c for c in cases if c.data.get("status") == "draft"]
        if drafts and not args.drafts:
            print(f"Leaving out {len(drafts)} draft cases (--drafts runs them too)")
            cases = [c for c in cases if c not in drafts]
    broken = [c for c in cases if not check_case(c).ok]
    if broken:
        names = ", ".join(c.id for c in broken)
        print(f"Cases with problems (python -m fibsem.ai.evals check): {names}")
        return None
    return cases


def _runnable(cases: List[Case], drafts: bool) -> List[Case]:
    """The keyed cases; with *drafts*, the drafts with no key yet too."""
    return [
        c
        for c in cases
        if c.status == "keyed"
        or (drafts and c.status == "unkeyed" and c.data.get("status") == "draft")
    ]


def _rescore(args) -> int:
    changed = runlog.rescore(args.out, args.cases, write=args.write)
    for one in changed:
        print(
            f"{one['case']} r{one['repeat']} [{one['setup']}]: "
            f"{', '.join(one['then'])} -> {', '.join(one['now'])}"
        )
    print(f"{len(changed)} results score differently on the keys as they are now.")
    if args.write:
        print("Wrote the scores on today's keys into their result.json.")
    return 0


def serve_main(argv=None) -> int:
    """``fibsem-eval-server``: the same as ``python -m fibsem.ai.evals serve``."""
    return main(["serve", *(sys.argv[1:] if argv is None else argv)])


def main(argv=None) -> int:
    args = _parser().parse_args(argv)

    if args.command == "check":
        failed = 0
        for case in find_cases(args.root):
            result = check_case(case)
            rel = case.path.relative_to(args.root)
            print(f"{case.status:8} {'ok' if result.ok else 'PROBLEMS'}  {rel}")
            for problem in result.problems:
                print(f"           - {problem}")
            failed += not result.ok
        return 1 if failed else 0

    if args.command == "score":
        answer = json.loads(args.answer.read_text())
        for s in score_case(load_case(args.case), answer):
            print(json.dumps(s.to_dict()))
        return 0

    if args.command == "make-sim":
        from fibsem.ai.evals.sim import grid as sim_cases

        overrides = {}
        for item in args.set:
            name, _, value = item.partition("=")
            overrides[name.strip()] = yaml.safe_load(value)
        tiles, stage_error = _tiling(args)
        for seed in args.seeds:
            for sim in _sims():
                if sim.name in args.task:
                    module = importlib.import_module(sim.module)
                    folder = module.write_case(seed, args.out, overrides)
                    print(f"Wrote {folder}" if folder else f"Seed {seed}: no case")
            for beam in args.beam if "grid" in args.task else []:
                for folder in sim_cases.write_cases(
                    seed,
                    args.out,
                    overrides,
                    beam=beam,
                    milling_angle=args.milling_angle,
                    coated=args.coated,
                    tiles=tiles,
                    stage_error=stage_error,
                ):
                    print(f"Wrote {folder}")
        return 0

    if args.command == "create":
        return _create(args)

    if args.command == "from-run":
        return _from_run(args)

    if args.command == "compare":
        print(visual.compare_table(args.outs, args.cases))
        return 0

    if args.command == "replay":
        for path in replay_mod.write_replays(args.out, args.only):
            print(f"Wrote {path}")
        return 0
    if args.command == "trace":
        text = trace_mod.trace_markdown(args.out, args.only)
        if args.write:
            args.write.write_text(text, encoding="utf-8")
            print(f"Wrote {args.write}")
        else:
            print(text)
        return 0

    if args.command in ("rescore", "import-run", "serve", "folders", "sets"):
        return _records(args)

    if args.command == "matrix-report":
        print(matrix_mod.matrix_markdown(args.out, args.cases))
        return 0

    if args.command == "report":
        print(report_mod.table(report_mod.summarise(report_mod.load_results(args.out))))
        if args.html:
            print(f"Wrote {visual.write_html(args.out, args.cases)}")
        return 0

    cases = _chosen(args)
    if cases is None:
        return 1
    config = RunConfig(
        out=args.out,
        repeats=args.repeats,
        jobs=args.jobs,
        effort=args.effort,
        budget_usd=args.budget_usd,
        timeout_s=args.timeout_min * 60,
        knowledge=args.knowledge,
    )
    if args.agent:
        # Windows paths keep their backslashes.
        config.agent_command = shlex.split(args.agent, posix=os.name != "nt")
    keyed = _runnable(cases, args.drafts)

    def said(result):
        results = ", ".join(s["result"] for s in result["scores"])
        where = ""
        if args.command == "matrix":
            ablation = (result.get("ablation") or {}).get("name")
            column = ablation or result.get("playbook")
            where = f"[{result.get('model')} {column}] "
        print(
            f"{where}{result['case']} r{result['repeat']}: {result['status']}, {results}"
        )

    if args.command == "matrix":
        return _matrix(args, config, keyed, said)
    if not _choose_ablation(args, config):
        return 1
    config.playbook = args.playbook
    config.model = args.model
    if args.scripted:
        from fibsem.ai.evals.sim import live_runs

        config.agent_command = live_runs.scripted_command()
        keyed = [c for c in keyed if getattr(eval_tasks.get(c.task), "scripted", None)]
        print(f"{len(keyed)} cases x {args.repeats} repeats, scripted, into {args.out}")
    else:
        missing = _missing_playbooks([args.playbook])
        if missing:
            print(f"error: no playbook {', '.join(missing)}")
            return 1
        print(
            f"{len(keyed)} cases x {args.repeats} repeats, at most "
            f"${args.budget_usd:.2f} each, into {args.out}"
        )
    _start_record(args, config, keyed)
    try:
        run_cases(keyed, config, on_result=said)
    except RunnerError as error:
        print(f"error: {error}")
        return 1
    rows = report_mod.summarise(report_mod.load_results(args.out))
    text = report_mod.table(rows)
    (args.out / "report.md").write_text(text)
    print(text)
    print(f"Wrote {visual.write_html(args.out, args.root)}")
    return 0


def _create(args) -> int:
    """Static cases from a simulator run's folder, each checked."""
    from fibsem.ai.evals.sim.create import CreateError, create

    try:
        made = create(args.run, args.out)
    except CreateError as error:
        print(error, file=sys.stderr)
        return 1
    failed = 0
    for folder in made:
        result = check_case(load_case(folder))
        print(f"{result.case.status:8} {'ok' if result.ok else 'BAD'}  {folder}")
        for problem in result.problems:
            print(f"    {problem}")
        failed += not result.ok
    if not made:
        print("No cases: the run left nothing to make one from.")
    return 1 if failed else 0


def _from_run(args) -> int:
    """List a real run's decisions, or draft one case from it and check it."""
    try:
        roots = [*args.sessions, *real_record.default_session_roots()]
        run = real_record.RunRecord(args.experiment, roots)
        if not args.task:
            print(
                "\n".join(
                    real_make.describe(run)
                    + (real_sites.describe(run) if args.sites else [])
                )
            )
            return 0
        if not args.item or not args.out:
            raise real_record.FromRunError("a task needs its item and --out")
        out = args.out.expanduser().resolve()
        if any(
            out == p or p in out.parents
            for p in [run.path, *(s.expanduser().resolve() for s in args.sessions)]
        ):
            raise real_record.FromRunError(
                "--out is inside the run: cases never go in it"
            )
        made = _make_from_run(run, args, out)
    except real_record.FromRunError as error:
        print(error, file=sys.stderr)
        return 1
    for note in made.notes:
        print(f"note: {note}")
    result = check_case(load_case(made.folder))
    print(f"{result.case.status:8} {'ok' if result.ok else 'BAD'}  {made.folder}")
    for problem in result.problems:
        print(f"    {problem}")
    return 0 if result.ok else 1


def _make_from_run(run, args, out):
    if args.task == "site-placement-static":
        return real_make.make_placement(run, args.item, out, args.reject_site)
    if args.task == "milling-polishing-static":
        return real_make.make_polishing(run, args.item, out, args.target_nm)
    if args.task == "grid-selection-static":
        return real_make.make_grid(run, args.item, out, args.name, args.overview)
    if args.item in run.lamellae:
        return real_make.make_coincidence(run, args.item, out)
    return real_sites.make_site_pair(run, args.item, out, not args.no_draft)


def _tiling(args):
    """make-sim's --tiles as (rows, columns) and --stage-error as the
    simulator's stage_error block, each None when not given."""
    tiles = None
    if args.tiles:
        rows, _, cols = args.tiles.lower().partition("x")
        tiles = (int(rows), int(cols))
    stage_error = None
    if args.stage_error:
        scale = args.stage_error[0]
        stage_error = {"scale": [scale, scale]}
        if len(args.stage_error) > 1:
            stage_error["jitter"] = args.stage_error[1]
    return tiles, stage_error


def _missing_playbooks(names) -> list:
    """The playbooks named that this checkout lacks."""
    root = sources.find_root()
    return sorted(n for n in set(names) - {None} if playbooks.find(n, root) is None)


def _ablations(names: List[str]) -> List[ablations.Ablation]:
    """The ablations *names*, each found in the listed folders and built once
    into a scratch folder, so a bad one stops the run before any spends."""
    found = [ablations.find(folders.Folders().all(), n) for n in names]
    seen = [a.name for a in found]
    twice = sorted({n for n in seen if seen.count(n) > 1})
    if twice:
        raise ablations.AblationError(f"{', '.join(twice)} named twice")
    for ablation in found:
        ablations.check(ablation, checkout())
    return found


def _choose_ablation(args, config) -> bool:
    """A run's --ablation onto *config*; False, said why, when it can't run."""
    if args.ablation and args.playbook:
        print(
            "error: an ablation names its own playbook: give --ablation or --playbook"
        )
        return False
    try:
        chosen = _ablations([args.ablation] if args.ablation else [])
    except (ablations.AblationError, RunnerError) as error:
        print(f"error: {error}")
        return False
    config.ablation = chosen[0] if chosen else None
    return True


def _matrix(args, config, keyed, said) -> int:
    if args.ablations and args.playbooks:
        print(
            "error: an ablation names its own playbook: give --ablations or --playbooks"
        )
        return 1
    try:
        chosen = _ablations(args.ablations.split(",") if args.ablations else [])
    except (ablations.AblationError, RunnerError) as error:
        print(f"error: {error}")
        return 1
    grid = matrix_mod.cells(
        args.models.split(","),
        (args.playbooks or playbooks.DEFAULT).split(","),
        chosen,
    )
    missing = _missing_playbooks(c.playbook for c in grid)
    if missing:
        print(f"error: no playbook {', '.join(missing)}")
        return 1
    knowledge = config.knowledge or paths.state_root() / "knowledge"
    version = config.version = code_version(knowledge)
    if version.get("changed") and not args.allow_changes:
        print(
            "error: the checkout has uncommitted changes, so the cells might "
            "not run the same code: commit or stash them, or add "
            "--allow-changes.\n  " + "\n  ".join(version["changed"])
        )
        return 1
    try:
        matrix_mod.start(args.out, grid, version)
    except matrix_mod.MatrixError as error:
        print(f"error: {error}")
        return 1
    runlog.start(
        args.out,
        "matrix",
        args.label,
        [_setup(c.model, config, c.ablation, c.playbook, version) for c in grid],
        keyed,
        args.repeats,
        args.chosen_set,
    )
    print(matrix_mod.plan_text(keyed, args.out, grid, config))
    started = itertools.count(1)

    def starting(cell, case, repeat):
        print(f"[{next(started)}] started {cell.name}: {case.id} r{repeat}", flush=True)

    try:
        matrix_mod.run_matrix(
            keyed, args.out, grid, config, on_result=said, on_start=starting
        )
    except RunnerError as error:
        print(f"error: {error}")
        return 1
    text = matrix_mod.matrix_markdown(args.out, args.root)
    (args.out / "matrix.md").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
