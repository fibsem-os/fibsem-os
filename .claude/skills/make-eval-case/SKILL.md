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

- The **experiment folder** the person names, and its **agent session folders**:
  `fibsem.ai.evals.sim.create.origin(experiment)` answers the experiment's id and
  name and each session's id and folder (under `~/.fibsem/agent/sessions/`); it is
  also the case's `source`.
- The session's **review list**: the person's answers for this decision (Accept,
  or Reject with a mark) and the lamella's `site-outcome`. These are the key. A
  decision the person hasn't answered has no key yet: say so and stop.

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

Copy the shape from a case `evals create` wrote for the same task, and reuse its
helpers (`site_placement.make.neighbours_on_image`, the tile folder beside an
overview) rather than writing them again.

## 3. Check and hand over

- `python -m fibsem.ai.evals check <case folder>` passes.
- Tell the person the case's path and what to look at:
  `python -m fibsem.ai.evals serve --cases <cases>`, check the key on the Cases page,
  then Mark ready. A case stays a draft until a person marks it ready.
