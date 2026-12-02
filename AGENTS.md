# AGENTS.md

**Read [CONTRIBUTING.md](CONTRIBUTING.md) first.** Everything in it applies to you: the
five-file target for pull requests, the `Release-Note:` commit trailer and where it must sit,
the Python 3.10 floor, format-on-touch, `QT_QPA_PLATFORM=offscreen`, the
palette tokens, and the rule that nothing reaches the network unless a user asked it to.

This file covers only what is specific to working here as an agent.

## Run review-pr before opening a pull request

Run the `review-pr` skill (`.claude/skills/review-pr`) on your branch before you open a
pull request or push to one, fix what it finds, and say in the body that it ran and what
it found. Use the same skill when asked to review someone else's pull request.

## Do not run the full test suite by default

Run the files your change affects. The full suite takes several minutes, and running it
after every edit spends most of a session waiting. Run it once before pushing, or when
asked.

## Green tests are weaker evidence here than usual

Two reasons, both of which have produced confidently wrong reports:

- **napari cannot be constructed under `QT_QPA_PLATFORM=offscreen`** — its GL canvas
  aborts the process with no traceback. Any test of a napari path is therefore against a
  stub, and proves nothing about the real widget.
- **CI's build matrix installs `.[test]`, not `.[ui]`.** The Qt tests `importorskip` there
  and run only in the `ui-tests` job (PySide6); nothing installs `[labelling]`, so napari paths never
  run on CI. A UI test you watched pass locally may not have run in CI at all.

For anything about wiring, say plainly that you have not run the application, or run it.

## Say what you did not verify

Prefer "I checked X by reading the code, not by running it" over silence. A claim that
turns out to rest on inspection when the reader assumed execution costs more than the
hedge does.

## Comments say what the code does now

A comment says what the code does now, or why a non-obvious choice was made. It never says
what the code used to do, who changed it, or which ticket or pull request asked for it;
that is what `git log` is for. Module docstrings are at most a short paragraph. A function
docstring longer than its body is a sign the function does too much.

When a change alters behaviour, delete the comments that described the old behaviour in
the files the change touches, and nowhere else. Do not rewrite or reflow comments in
files a change does not otherwise need, and do not reword neighbouring comments in files
it does.

## Which layer code goes in

The packages are layered, lowest first: the core, `fibsem.workflows`, `fibsem.api` (what
both ends of the wire share), the server core and the client side by
side, the agent (`fibsem.ai`), the Agent Server (`fibsem.server.agent`), the gateway, the
Hub, then the app session (`fibsem.applications.session`), alerts, apps, windows and
launchers. Code imports only its own layer or lower,
and the server and the client import each other only through `fibsem.api`.
`tests/test_layering.py` checks this, with each import that breaks it today listed in
`KNOWN` next to the change that removes it; never add to that list.

Each server answers for one thing: the App Server for the instrument and its experiment,
the Agent Server for the agent's session, and the gateway for this PC.

## Attribution

Do not add AI or assistant attribution to commit messages or pull request bodies.
