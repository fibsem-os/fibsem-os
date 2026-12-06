# Contributing

Conventions that are not obvious from reading the code, and that CI will otherwise catch
late or not at all.

## Pull requests

**Aim for about five files in a pull request.** A target to design toward, not a limit
to obey: the constraint is reviewability, which is set by what a person can hold in
their head rather than by a file count. A machine-generated sweep with an AST-level
safety check and a green suite is still too large to review at twenty files — verifying
it well does not buy back the size of the thing someone has to read.

Go over five when the extra files are **cohesive** — one change rather than a sweep —
and **unavoidable**, in the sense that they break without it. Say so in the pull request
body, and say what they contain: "six test files, four of them a one-line fixture
change" is the sentence that makes eight files readable. Do not contort the design to
hit the number; a forwarding shim that exists only to keep the count down is worse than
the extra file.

For a mechanical change across many files, slice by directory or module so each pull
request is one coherent area, and open them independently off `main` rather than
stacking. More pull requests is the accepted cost.

This bites hardest under format-on-touch (below), where editing a file forces a full
reformat of it, so file count drives diff size far more than the change itself does.

**Review your own branch before opening it.** Read every changed line, not only the
risky ones, and ask of each new name, kind, route or setting where else that fact is
written: a second copy, or a switch that just gained one more branch, is the change to
make now. Search all of `tests/` for anything renamed or removed. The `review-pr` skill
(`.claude/skills/review-pr`) is the full list, and a reviewer uses the same one.

**Put the reasoning in the pull request body.** Design and planning documents stay local
and untracked — write one if it helps, but do not add it to the tree. Anything a reviewer
needs (the why, the key decisions, follow-ups deliberately excluded) gets inlined.

**Swapping something in production is two pull requests.** This project drives working
instruments, and a broken intermediate state is an operator mid-session, not a failing
test. The pull request that points production at a new implementation leaves the old one
on disk and unused; a follow-up deletes it once the new one has been exercised. Otherwise
a revert has to resurrect the deleted file, which turns a one-click rollback into a merge.

Before staging such a swap, look for consumers that call **both** surfaces — those break
the moment you swap either one alone.

## Commit messages

### Release notes go in the commit

Every pull request carries a `Release-Note:` trailer, and a change a user would notice
says what changed in it:

```
[ui] Toasts always show, instead of never (FIB-781)

<the usual explanation of what changed and why>

Release-Note: Toasts now appear on the window that raised them, rather than always on the main window.
```

The changelog for a release starts from one command, run from the last release's tag:

```bash
git log v0.5.3..main --first-parent --format=%B | grep '^Release-Note:' | grep -v '^Release-Note: none'
```

It reads the message bodies rather than git's trailers on purpose. A squash merge often
ends with a `Co-authored-by:` line after the `Release-Note:` paragraph, and then git
does not see the note as a trailer: `--format='%(trailers:key=Release-Note)'` missed
more than half the notes between v0.5.3 and v0.6.0. `--first-parent` keeps to the merges
on main, so a release branch's cherry-picks are not counted twice.

The commit is the right home for it because it cannot drift from the code it describes —
it ships in the same commit.

**The trailer must be the last paragraph of the message.** Git does not parse a trailer
with prose after it, and it does not warn: the line is simply invisible to every tool that
reads it. Squash merges take the pull request body verbatim, so in practice the
`Release-Note:` line must be the last thing in the pull request body.

Write it for a user: what they can now do, or what now behaves differently. One sentence.
A change no user would notice, such as a pure refactor, says `Release-Note: none`. The
`PR body` check fails a body with no note at all, so a forgotten note never reads as "nothing
to say".

**Removing a feature flag always needs a real note, never `none`.** It produces no user-visible diff to review
and a very user-visible change in behaviour, which is exactly the combination that goes
unrecorded.

### Housekeeping

- No AI or assistant attribution in commit messages or pull request bodies. That includes
  `Co-authored-by` and `Claude-Session` trailers on branch commits: a squash merge collects
  them and appends them after the body, which pushes the `Release-Note:` out of the last
  paragraph. The `PR body` check fails a pull request whose body has either problem.
- This repository is public. Keep user names, site names and instrument identifiers out of
  commit messages, pull request bodies and code comments.

## Python version

`requires-python = ">=3.10"`, and CI builds 3.10 through 3.13. A green local run on a newer
interpreter proves nothing about the 3.10 job.

`X | Y` unions and builtin generics such as `list[str]` are safe in signatures. What still
bites is the standard library: `tomllib`, `typing.Self`, `enum.StrEnum`, `ExceptionGroup`
and `datetime.UTC` are 3.11+, and `typing.override` is 3.12+. Each passes locally and fails
only on the 3.10 job.

0.5.3 is the last release that supports Python 3.8 and 3.9. A fix for those installs is
cut from `release/v0.5.x`.

## Formatting and lint

The `lint` job runs **two** things, and `ruff check` passing locally is not enough:

```bash
ruff check .
ruff format --check $(git diff --name-only --diff-filter=d $(git merge-base origin/main HEAD) HEAD -- '*.py')
```

The second is **format-on-touch**: the tree converts to `ruff format` file by file rather
than in a flag day, so a file must be formatted once anything in it is edited. `main` stays
mixed for a while, which is the accepted cost. ruff is pinned — keep the pin in the
workflow and the `dev` extra in step.

When the pre-existing formatting debt in a file is large, put it in its own `[format]`
commit at the bottom of the branch rather than mixing it with the change, so the review is
not four hundred lines of whitespace around thirty lines of substance.

## Comments

A comment says something the code does not: a reason, a unit, a constraint. It does not
restate the next line, and it does not point outside the code. No issue tags (the tracker
is private), no names, no "decided on" dates, no session or review-round labels, no
history of how the code used to be: those belong in the commit message. A test's docstring
says what the test pins, in a line or two.

The `lint` job checks the lines a pull request adds:

```bash
python .github/scripts/check_comments.py
```

## Size

A Python file is at most 2,000 lines (a test file 3,000) and a function at most 100. Aim
lower: the `lint` job notes, on the files a pull request changes, a file over 1,000 lines
or a function over 50, without failing.

The files and functions already over a limit are listed in
`.github/scripts/size_baseline.json` with the size they had. Each may shrink, may grow by
ten lines and no more, and nothing new may join the list. To add more than that to one of
them, move something out first. The list is debt that only shrinks: when one of them gets
shorter, or back inside its limit, the check fails until the list is lowered with it, so
nothing grows back into the room a split made.

```bash
python .github/scripts/check_sizes.py            # the check
python .github/scripts/check_sizes.py --update   # lower the baseline, never raise it
```

## Types

The library is type checked with pyright in its standard "basic" mode (`[tool.pyright]` in
`pyproject.toml`). The `types` job runs it on the library files a pull request changes and
writes what it finds to the job summary. That part is a report and does not fail the pull
request. The gateway, the Hub, the server and the services (`fibsem/gateway`,
`fibsem/hub`, `fibsem/server`, `fibsem/services`, outside their Qt windows) are clean,
and there the job is a gate: any finding in them fails the pull request. To run it
yourself:

    pyright fibsem/gateway/server.py     # one file
    pyright                              # the whole library

## Coverage

The `coverage` job runs the tests once more on a pull request and writes to its job summary
which of the lines the pull request adds or changes the tests ran. It is a report and never
fails. The tests marked slow and the Qt windows are not in it. To see the same for your branch:

    pip install pytest-cov diff-cover
    pytest tests/server --cov=fibsem --cov-report=xml
    diff-cover coverage.xml --compare-branch origin/main

## Tests

**Run the files your change affects, not the whole suite.** The full suite takes several
minutes; run it before pushing rather than after every edit.

**Always set `QT_QPA_PLATFORM=offscreen`** for anything touching `tests/ui/`:

```bash
QT_QPA_PLATFORM=offscreen python -m pytest tests/ui/test_something.py -q
```

**CI is thinner than a development environment.** The build matrix installs `.[test]`, not
`.[ui]`, so the Qt tests `importorskip` and are skipped there; only the `ui-tests` jobs
run them, on PySide6. Import Qt from `qtpy`, never from a binding. No job installs `[labelling]`, so nothing that needs napari runs on CI at all. A
UI test passing locally is not evidence CI ran it.

**Prefer real objects to stand-ins.** A fake encodes the author's assumption about the
collaborator, so the test can only confirm that assumption and never contradict it. Before
writing one, check whether the real object is constructible — usually it is, and it absorbs
schema changes that a `SimpleNamespace` breaks on.

**Run the application for anything about wiring.** Widget tests assert on the state they
name, so a setup method truncated part-way leaves every named attribute intact and drops
only the unnamed remainder — which no assertion covers. Changes that looked correct under
hundreds of green tests have been visibly broken on first launch.

## User interface

New widgets use the shared napari-dark palette. **Import the role-named tokens from
`fibsem/theme/tokens.py`** — `SURFACE_COLOR`, `PANEL_COLOR`, `BORDER_COLOR`, `TEXT_COLOR`,
`ACCENT_COLOR` and the rest — rather than pasting hex values into a widget, and reach for
the prebuilt stylesheets in `fibsem/ui/stylesheets.py` for buttons and progress bars.
`fibsem.theme.tokens` imports without Qt, so code outside `fibsem/ui` (a saved figure,
an export) imports it too instead of copying a colour.

Render an offscreen screenshot (`widget.grab().save(...)`) to check layout before calling
a widget done.

## Times

A recorded time is read on other machines, in other zones, years later. Every time
fibsemOS stores goes through `fibsem/util/timestamps.py` and follows these rules
(FIB-1190):

1. **In memory, an aware `datetime`.** Take one with `timestamps.now()`, never
   `datetime.now()`. A naive datetime does not say which instant it is, and comparing
   one with an aware one raises `TypeError`.
2. **On disk, ISO 8601 with the UTC offset:** `2026-09-13T21:19:40.974286-06:00`. Write
   it with `.isoformat()` on an aware datetime (or `now_iso()`); read it with
   `to_datetime`, or `to_aware` for a field that only holds instants. Parsing keeps the
   offset the value was written with, so the site's clock time survives a load and a
   save.
3. **Convert to the viewer's zone only to display,** with `format_time`. Comparing,
   subtracting and sorting aware datetimes goes by the instant, whatever their offsets.
   Displays show no offset. The exception is what keeps a run on the instrument's
   clock (FIB-1196). The replay reads with `wall_time_of`, which drops an offset rather
   than converting it. A report converts into the instrument's zone as the experiment
   recorded it, `experiment.session.zone`, and says so once in its header.
4. **Name the moment `*_at`** (`started_at`, `captured_at`), one field per moment, and
   derive durations from two of them rather than storing one.
5. **Default with `field(default_factory=now)`,** never `= now()` in a class body,
   which runs once when the module is imported (FIB-487).
6. **POSIX only at the edges.** A vendor's time or a file's mtime becomes an aware
   datetime as soon as it is read (`from_posix`). Do not add a POSIX field. The ones
   that existed keep their keys and are written as ISO 8601 with offset (FIB-1197):
   task `start_timestamp`/`end_timestamp`, the experiment's, grid's, overlay's and
   proposal's `created_at`, a decision's `timestamp`, the experiment reference's
   `date`, the session's `recorded_at`, a verdict's and a correlation result's
   `updated_at`. A slot calibration's `captured_at` was ISO already and is now a
   datetime in memory. `microscope_state.timestamp` stays a float.
7. **Old files keep reading as they did.** `to_datetime` reads every older form: a POSIX
   float, AutoScript's `%m/%d/%Y %H:%M:%S` string, a naive ISO string, and it reads
   them where the key is now ISO, so an older file loads and shows the same times. A
   POSIX float is an instant, so it is written back as ISO with this machine's offset
   when the file is next saved. A naive value stays naive, because its zone is
   unknown: never give it one by guessing. Backward compatibility is the goal; an
   older fibsem need not open a newer file.

Filenames and folder names (`overview-21-18-22`, `DATETIME_FILE`) are names, on the
local clock, and nothing parses them as times.

## Network access

**Nothing reaches the network unless a user asked it to.** Any feature that does is
opt-in — the preference defaults to `False` — and the enabling check **fails closed**: if
the preference cannot be read, do not call out. Give every request a timeout and run it off
the interface thread.

This applies to fetching public data as much as to uploading anything. fibsemOS runs on
instrument PCs, often on institutional, regulated or air-gapped networks, and an
unannounced outbound connection at startup is a compliance question for the operator
sitting at the machine.

## Releases

See [RELEASE.md](RELEASE.md).
