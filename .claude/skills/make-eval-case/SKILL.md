---
name: make-eval-case
description: Make a static eval case from a real AutoLamella run - one decision (a grid's site picks, a lamella's placement, its polishing stop, a coincidence pair) copied out of the experiment and agent session folders with its key from the person's post-hoc answers, written as a draft for the Cases page. Use when asked to make, cut or draft an eval case from a run or experiment.
argument-hint: "[experiment folder] [the decision: task and lamella or grid]"
---

# Make an eval case from a run

A case is one decision, frozen: what the agent saw then, and the right answer. The
run is never changed for it: read the run's folders, and never write, move or
delete anything in them (the Score tab writes into a session's review list, so
not on an archive either).
The reference is `docs/developers/eval-cases-from-runs.md`; read its table for the
task before starting.

## 1. Find the run

- The **experiment folder** the person names. It is all a case needs: the inputs
  come only from it. `fibsem.ai.evals.sim.create.origin(experiment)` answers the
  experiment's id and name and the agent sessions that joined it; it is also the
  case's `source`.
- The **agent session folder**, if the person has it. `origin()` gives its path
  on the microscope computer, which a copied run rarely keeps: find the folder
  by the session's id (`<date>-<time>-<id>`) wherever the sessions were copied,
  a transfer folder or inside the experiment folder. Its **review list**
  (`agent/review-<id>.jsonl`) holds the person's answers for this decision
  (Accept, or Reject with a mark) and the lamella's `site-outcome`, from which
  you draft the key. It is optional. Without it, or when the decision has no
  answer yet, write the key as `{status: "todo: <what to mark>"}`: the person
  marks it on the Cases page, and saving it there (or Mark ready, which takes a
  prefilled answer as it stands) keys the case.

### Older runs

A run's review list names each answer's kind as its playbook did then. Runs
from before 2 Dec 2026 (the Arctis runs, Grid-03) use older names; read them
as today's:

| Older name | Today's | Case |
|---|---|---|
| `sites` (before 24 Nov), `site-selection` | `grid-selection` | grid-selection-static |
| `site-coverage` | `grid-squares` | grid-squares-static |
| `site-setup` | `site-placement` | site-placement-static |
| `target` | `site-fm-target` | site-fm-target-static |
| `polishing` | `milling-polishing` | milling-polishing-static |

Older runs have no `site-outcome`, and may not record which agent sessions
joined the experiment: leave `source.agent_sessions` empty, and where no
answer keys the decision, leave the key to do.

### Without answers

Most runs have none. Make the cases anyway and draft each key from the run so
the person confirms rather than marks from nothing (the reference's "Reading
the answers" has the rules):

- a Setup decision the operator made keys the placement; otherwise prefill
  the agent's decision (`target_px`, `stop_after`) in a to-do key
- the operator's words are in the experiment's `events.jsonl` (`note` and
  `evidence` events by the operator) and newer transcripts ("from the
  operator"): use them for the key (a site moved, one to skip: `reject: true`
  in a to-do key) and quote them in `source.hints`
- only a clean Accept keys a case; an Accept with a note is a to-do key

## 2. Write the case

Start with `python -m fibsem.ai.evals from-run <experiment>` (add `--sessions
<folder>` where the sessions were copied): it lists what the run holds. Then
`from-run <experiment> <task> <item> --out <cases>` writes the case by the
rules below and checks it. Do by hand only what it can't: a key or hints from
the operator's notes, a run laid out its own way, a case it refuses.

Under `<cases>/<task>/<experiment-date>-<grid or lamella>/`, in the cases folder
the person names (any listed folder works: the id is `case.yaml`'s `id:`, and
cases are grouped by sets, not folders):

- `experiment/` holds only what the agent had **before** the decision, copied with
  their own names: the inputs in the task's row of the reference table. Never
  anything from after it: no later images, no notes, nothing the agent wrote about
  the decision.
- `case.yaml`: `id`, `task`, `tier: real`, `format: 0`, `status: draft`, `inputs`,
  `pixel_size_um` (and `foreshortening` on a FIB overview), `source` (experiment,
  agent sessions, item), and `key` in the task's shape. Leave out `brief`: the
  task gives it (the one exception is below, under Coincidence).
- Grid selection: the agent can't know the good cells. Write `key: {good: []}`,
  or prefill the sites the run names (the grid's description, the operator's
  marks, lamellae milled on that grid) in a to-do key, projected with
  `stage_projector` and checked on the image; tell the person to mark the cells
  on the Cases page: a click marks a good cell, an alt-click a second-tier one
  (`key.second_tier`: worth milling if there were time; a pick on one is
  neither right nor wrong). On a FIB overview set `foreshortening` from the image's
  geometry (`surface_foreshortening`). A grid with no good cell makes no case.
- Site placement: the image and the POI are Setup's decision (the last
  `proposal_decided` with a `decided.poi`: its `image`, and the POI in metres
  from the centre, y up). The task config is the protocol's Rough Milling and
  Mill Fiducial with the lamella's pattern sizes at the decision, never its
  final config (its points give the placement away). Leave out neighbours made
  after the decision. A Reject meaning the site shouldn't be milled (no mark,
  or the note says so), or an agent's reject the person accepted, keys
  `reject: true` with no `target_px` or `fiducial_px`. Say so when the key is
  within the tolerance of the image centre. Park a placement that followed a
  fluorescence target the FIB can't show (`key.status: "parked: ..."`).
- Polishing: the passes are the images saved after each pass, in order (an
  experiment may hold only the FIB ones); the image from before the first pass
  is not a pass. The target thickness is the operator's for that grid when the
  run says one (notes, transcript); otherwise say which default you used.
  The key is `stop_after` (the exact pass),
  or `no_stop: true` when it stopped too soon and no saved pass is right. On
  the Cases page: Stop now, Stop before or Stop here set `stop_after`; Run
  another sets `no_stop`.
- Coincidence: a pair not at the milling angle (a site check) takes a case
  `brief:` with its stage tilt.

Copy the shape from a case `evals create` wrote for the same task, and reuse its
helpers (`site_placement.make.neighbours_on_image`, the tile folder beside an
overview) rather than writing them again.

## 3. Check and hand over

- `python -m fibsem.ai.evals check <case folder>` passes.
- Tell the person the case's path and what to look at: add the cases folder
  (`python -m fibsem.ai.evals folders add <cases>`, or Folders on the Evals
  page), check or mark the key on the Cases page, then Mark ready. A case stays a
  draft until a person marks it ready, and it can't be marked ready without a key.
