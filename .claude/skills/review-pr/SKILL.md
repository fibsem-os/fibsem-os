---
name: review-pr
description: Review a branch or pull request before it opens or merges - every changed line read, each new fact searched for its other copies, removed names searched for, the size baseline lowered, and the fast checks run. Run it on your own branch before opening a pull request, and use it when asked to review someone else's.
argument-hint: "[optional: pull request number, or a path to narrow to]"
---

# Review a pull request

A diff shows whether each changed line is right. It does not show that the function it
touches is now the twentieth copy of the same switch, or that a test three folders away
still passes the argument it removed. This review asks both.

## 1. Scope

- Your own branch: `git fetch origin main`, then
  `git diff $(git merge-base origin/main HEAD)...HEAD` (and `git diff` for anything not
  committed yet).
- Someone else's pull request *N*: fetch its head
  (`git fetch origin pull/N/head` or its branch) into a worktree, and diff it against
  its base the same way. Read its body: what it says it does is part of what you check.
- With a path, narrow to it, and say in the report that the rest was not read.

List the changed files. Generated files (`web/src/lib/schema.ts`, `web/openapi.json`) are
checked by regenerating them, not read line by line.

## 2. Read every changed line

All of them: tests, docs, web code and scripts too, not only the risky files. Read
enough around each change to know what it does. For each, ask:

- Is it right? Wrong conditions, missing `None` or empty cases, an error swallowed or
  answered as success, a race, state left half-changed when something fails.
- Does behaviour change for a real run? Follow the path a running app takes, not only
  the one the tests take.
- Does a comment or docstring still say what the code does now?

## 3. Where else does this fact live?

For each new or changed name the code depends on (an event kind, a tool, a route, a
preference key, an error type, a string it branches on, a constant, a list of choices),
search the whole repository for it (`fibsem/`, `tests/`, `docs/`, `web/src/`, `.claude/`,
`scripts/`):

- **A second copy.** The same list, table or rule written again in another file. Name
  both places; one should read the other.
- **A switch that grew.** A new `elif kind == ...` in a function that already has many,
  or a hand-written case beside a registry that could hold it (`fibsem.workflows.events.kinds`
  for event kinds, `fibsem.api.catalog` for tools and routes). Say what the table would be.
- **A wrapper that repeats its target.** A function that only passes its arguments on to
  something that already takes them, such as an MCP tool that retypes its catalog entry.

## 4. What was removed or renamed

For each removed or renamed function, argument, keyword argument, constant, route or
module, search for the old name across the whole repository, tests included, and in any
sibling checkouts beside it (`fibsem-os-private`, `fibsem-plugin-example`,
`fibsem-instrument-sim`). A keyword argument is the easy one to miss: search for
`name=` as well as the name. A moved module keeps its old name as a shim that warns
until the release named in `scripts/codemods/moved_modules.py`.

## 5. The size baseline

For each file or function the change touches that is listed in
`.github/scripts/size_baseline.json`, say whether this change could move something out of
it. The list only gets shorter: when one shrank, run
`python .github/scripts/check_sizes.py --update` in the same pull request.

## 6. Run the fast checks

On the changed files, not the whole tree:

```bash
ruff check <files> && ruff format --check <files>
python .github/scripts/check_sizes.py
python .github/scripts/check_comments.py
pyright <changed library files>                 # see CONTRIBUTING.md, "Types"
QT_QPA_PLATFORM=offscreen python -m pytest <affected tests> -n 4 -q
```

The affected tests are the files that import a changed module, and `tests/test_layering.py`
when an import changed. Do not run the full suite (AGENTS.md). Do not report a pull
request ready until CI is green on its head, the build jobs included: they run the tests
the local run left out.

## 7. Ask before it merges

Say plainly when a change touches sign-in, tokens, pairing, keys or what a remote caller
may reach: those need the maintainer's explicit approval as their own question, whatever
else the pull request does. So does anything the pull request adds beyond what was asked
for.

## 8. Report

1. **Blockers**: wrong behaviour, a broken caller, a failing check. Each with
   `file:line`, what goes wrong, and the fix.
2. **Should fix**: second copies, grown switches and wrappers from step 3; a listed
   function that could have shrunk.
3. **Optional**: smaller points, clearly marked as such.
4. **Read and run**: what was read, what was run and its result, and anything not read
   or not run, named as unfinished.

On your own branch, fix the blockers and the should-fix items before opening, and say in
the pull request body that this review ran and what it found.
