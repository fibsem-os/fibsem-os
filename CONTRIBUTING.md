# Contributing

What reading the code will not tell you. Rules a check can hold are held by one, in CI
and on your machine: the commands are under [Checks](#checks), and this file says only
why they exist and what they cannot see.

## Pull requests

**Aim for about five files in a pull request.** A target to design toward, not a limit
to obey: the constraint is reviewability, which is set by what a person can hold in
their head rather than by a file count. A machine-generated sweep with an AST-level
safety check and a green suite is still too large to review at twenty files.

Go over five when the extra files are **cohesive** (one change rather than a sweep) and
**unavoidable** (they break without it). Say so in the body, and say what they contain:
"six test files, four of them a one-line fixture change" is the sentence that makes
eight files readable. Do not contort the design to hit the number; a forwarding shim
that exists only to keep the count down is worse than the extra file.

For a mechanical change across many files, slice by directory or module and open the
pull requests independently off `main` rather than stacking. Format-on-touch makes every
touched file a full reformat, so file count drives diff size far more than the change
itself does.

**Review your own branch before opening it** with the `review-pr` skill
(`.claude/skills/review-pr`); a reviewer uses the same one.

**Put the reasoning in the pull request body.** Design and planning documents stay local
and untracked. Anything a reviewer needs (the why, the key decisions, follow-ups
deliberately excluded) goes in the body.

**Swapping something in production is two pull requests.** This project drives working
instruments, and a broken intermediate state is an operator mid-session, not a failing
test. The pull request that points production at a new implementation leaves the old one
on disk and unused; a follow-up deletes it once the new one has been exercised, so a
revert stays one click. Before staging such a swap, look for consumers that call
**both** surfaces: those break the moment you swap either one alone.

## Commit messages

Every pull request ends with a `Release-Note:` line as the last paragraph of its body,
which becomes the squash commit. Write it for a user, in one sentence: what they can
now do, or what now behaves differently. A change no user would notice, such as a pure
refactor, says `Release-Note: none`. **Removing a feature flag always needs a real
note**: it shows no user-visible diff and changes behaviour a lot.

The changelog for a release starts from the merges on `main`:

```bash
git log v0.5.3..main --first-parent --format=%B | grep '^Release-Note:' | grep -v '^Release-Note: none'
```

It reads message bodies, not git's trailers: a squash that ends with a
`Co-authored-by:` line hides the note from `%(trailers)`.

This repository is public. Keep user names, site names and instrument identifiers out of
commit messages, pull request bodies and code comments, and add no AI or assistant
attribution (that includes `Co-authored-by` and `Claude-Session` trailers on branch
commits, which a squash appends after the note).

## Comments

A comment says something the code does not: a reason, a unit, a constraint. It does not
restate the next line, and it does not point outside the code (no issue tags, names,
dates, review rounds or history of how the code used to be: those belong in the commit
message). Module docstrings are at most a short paragraph; a function docstring longer
than its body is a sign the function does too much. A test's docstring says what the
test pins, in a line or two.

When a change alters behaviour, delete the comments that described the old behaviour in
the files it touches. Do not reword or reflow comments it does not otherwise need.

## Layers

Code imports only its own layer or lower, and the server and the client meet only
through `fibsem.api`. The order is in `tests/test_layering.py`, with each import that
breaks it today listed in `KNOWN`; never add to that list. Each server answers for one
thing: the App Server for the instrument and its experiment, the Agent Server for the
agent's session, and the gateway for this computer.

## Tests

**Run the files your change affects**, not the whole suite after every edit; run the
suite once before pushing.

**CI is thinner than a development environment.** The build matrix installs `.[test]`,
not `.[ui]`, so Qt tests skip there and run only in the `ui-tests` jobs. Nothing
installs `[labelling]`, and napari cannot start under `QT_QPA_PLATFORM=offscreen` (its
GL canvas aborts with no traceback), so any napari path is tested against a stub or not
at all. A UI test passing locally is not evidence CI ran it.

**Run the application for anything about wiring.** Widget tests assert on the state they
name, so a setup method cut short part-way leaves every named attribute intact and drops
the rest, which no assertion covers. Say plainly when you have not run it.

**Prefer real objects to stand-ins.** A fake encodes the author's assumption about the
collaborator, so the test can only confirm it. The real object is usually constructible,
and it absorbs schema changes that a `SimpleNamespace` breaks on.

## User interface

Colours come from the role-named tokens in `fibsem/theme/tokens.py` (`SURFACE_COLOR`,
`ACCENT_COLOR` and the rest), and buttons and progress bars from the prebuilt stylesheets
in `fibsem/ui/stylesheets.py`. The tokens import without Qt, so a saved figure or an
export uses them too. Render an offscreen screenshot (`widget.grab().save(...)`) to check
a layout before calling a widget done.

The web pages build each shared piece once, and `tests/test_web_conventions.py` holds
the first three:

- Text a person or the agent writes (a message, an answer, a brief, a note) goes through
  `Prose` in `web/src/lib/markdown.tsx`, so its Markdown renders. Text the app writes
  itself stays plain, and a `<pre>` is only for code, a log or a file shown as it is.
- A colour is a token: its CSS variable in a class, or its constant from
  `web/src/lib/tokens.ts` on a canvas or a chart. `scripts/web_theme.py` writes both
  from `fibsem/theme/tokens.py`.
- A call goes through `web/src/lib/api.ts` (`api`, `apiResponse`, `ownApi`).
- Agents on the Hub answer "how do I..." from `.claude/skills/using-the-hub`, which names
  the Hub's buttons. Renaming one fails `tests/agent/test_hub_skill.py` until the skill,
  and `docs/hub.md`, say the new name.
- Tabs are `Tabs` in `web/src/components/ui/tabs.tsx`; times, durations and sizes come
  from `web/src/lib/format.ts`; a part that is loading or failed shows `Reading` or
  `ErrorLine` from `web/src/components/ui/status.tsx`.

## Times

A recorded time is read on other machines, in other zones, years later. Every stored
time goes through `fibsem/util/timestamps.py`, whose docstring has the formats: in
memory an aware `datetime`, on disk ISO 8601 with its UTC offset, converted to the
viewer's zone only to display.

- Name a moment `*_at` (`started_at`, `captured_at`), one field per moment, and derive a
  duration from two of them rather than storing one.
- POSIX only at the edges: a vendor's time or a file's mtime becomes an aware datetime as
  soon as it is read (`from_posix`). Do not add a POSIX field.
- A naive value from an older file stays naive: its zone is unknown, so never give it
  one by guessing.
- A run is shown on the instrument's clock: the replay reads with `wall_time_of`, and a
  report converts into `experiment.session.zone` and says so once in its header.

Filenames and folder names (`overview-21-18-22`) are names on the local clock, and
nothing parses them as times.

## Network access

**Nothing reaches the network unless a user asked it to.** Any feature that does is
opt-in (the preference defaults to `False`), and the enabling check **fails closed**: if
the preference cannot be read, do not call out. Run every request off the interface
thread, with a timeout. fibsemOS runs on instrument computers, often on regulated or
air-gapped networks, and an unannounced connection is a compliance question for the operator.

## Checks

The `lint`, `types` and `PR body` jobs hold these, and each runs locally the same way.
Python is 3.10 and up, and CI builds 3.10 to 3.13; 0.5.3 is the last release for 3.8
and 3.9, and a fix for those is cut from `release/v0.5.x`.

| Rule | Check |
| --- | --- |
| Lint, Qt from `qtpy`, no 3.11+ standard library names, web requests with a timeout | `ruff check .` |
| Format-on-touch: a file is formatted once anything in it is edited | `ruff format <changed files>` |
| Web code formatted (Prettier, 120 columns) | `bun run check` in `web/`; `bun run format` fixes it |
| Comments: no issue tags, names with dates, or session labels | `python .github/scripts/check_comments.py` |
| New library code: times with a zone, no `now()` class default, no hex colours in UI code | `python .github/scripts/check_new_code.py` |
| A file at most 2,000 lines (a test 3,000), a function at most 100 | `python .github/scripts/check_sizes.py` |
| Types: a gate on `fibsem/gateway`, `hub`, `server`, `services`; a report elsewhere | `pyright <files>` |
| The `Release-Note:` line last, no AI attribution | `python .github/scripts/check_pr_body.py` (reads the PR body) |

ruff is pinned; keep the pin in the workflow and the `dev` extra in step. The size
baseline in `.github/scripts/size_baseline.json` only shrinks: when a listed file
shrinks, lower it with `check_sizes.py --update` in the same pull request. When a
file's formatting debt is large, put it in its own `[format]` commit at the bottom of
the branch. The comment and new-code checks read only the lines a pull request adds, so
older code never fails one. `ExceptionGroup` (3.11+) is a builtin the lint cannot ban.

## Releases

See [RELEASE.md](RELEASE.md).
