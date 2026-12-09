---
name: make-eval-case
description: Make a static eval case from a real AutoLamella run - one decision (a grid's site picks, a lamella's placement, its polishing stop, a coincidence pair) copied out of the experiment and agent session folders with its key from the person's post-hoc answers, written as a draft for the Cases page. Use when asked to make, cut or draft an eval case from a run or experiment.
argument-hint: "[experiment folder] [the decision: task and lamella or grid]"
---

# Make an eval case from a run

A case is one decision, frozen: what the agent saw then, and the right answer. The
run is never changed for it. Everything here works on copies of the run's folders.
The reference is `docs/developers/eval-cases-from-runs.md`; read its table for the
task before starting.

## 1. Find the run

- The **experiment folder** the person names. It is all a case needs: the inputs
  come only from it. `fibsem.ai.evals.sim.create.origin(experiment)` answers the
  experiment's id and name and the agent sessions that joined it; it is also the
  case's `source`.
- The **agent session folder** (under `~/.fibsem/agent/sessions/`), if the person
  has it: its **review list** holds the person's answers for this decision
  (Accept, or Reject with a mark) and the lamella's `site-outcome`, from which
  you draft the key. It is optional. Without it, or when the decision has no
  answer yet, write the key as `{status: "todo: <what to mark>"}`: the person
  marks it on the Cases page, and saving it there keys the case.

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

## 2. Write the case

Under `<cases>/<task>/<experiment-date>-<grid or lamella>/`:

- `experiment/` holds only what the agent had **before** the decision, copied with
  their own names: the inputs in the task's row of the reference table. Never
  anything from after it: no later images, no notes, nothing the agent wrote about
  the decision.
- `case.yaml`: `id`, `task`, `tier: real`, `format: 0`, `status: draft`, `inputs`,
  `pixel_size_um` (and `foreshortening` on a FIB overview), `source` (experiment,
  agent sessions, item), and `key` in the task's shape. Leave out `brief`: the
  task gives it.
- Grid selection: the agent can't know the good cells. Write `key: {good: []}` and
  tell the person to mark the cells on the Cases page.
- Site placement: a Reject meaning the site shouldn't be milled (no mark, or
  the note says so), or an agent's reject the person accepted, keys
  `reject: true` with no `target_px` or `fiducial_px`.
- Polishing: the passes are the images saved after each pass, in order (an
  experiment may hold only the FIB ones); the image from before the first pass
  is not a pass.

Copy the shape from a case `evals create` wrote for the same task, and reuse its
helpers (`site_placement.make.neighbours_on_image`, the tile folder beside an
overview) rather than writing them again.

## 3. Check and hand over

- `python -m fibsem.ai.evals check <case folder>` passes.
- Tell the person the case's path and what to look at: add the cases folder
  (`python -m fibsem.ai.evals folders add <cases>`, or Folders on the Evals
  page), check or mark the key on the Cases page, then Mark ready. A case stays a
  draft until a person marks it ready, and it can't be marked ready without a key.
