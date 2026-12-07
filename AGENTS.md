# AGENTS.md

**Read [CONTRIBUTING.md](CONTRIBUTING.md) first.** All of it applies to you. This file
covers only what is specific to working here as an agent.

## Run review-pr before opening a pull request

Run the `review-pr` skill (`.claude/skills/review-pr`) on your branch before you open a
pull request or push to one, fix what it finds, and say in the body that it ran and what
it found. Use the same skill when asked to review someone else's pull request.

## Say what you did not verify

Green tests are weaker evidence here than usual (CONTRIBUTING, *Tests*): napari paths
run against stubs, and CI skips the Qt tests outside the `ui-tests` jobs. Both have
produced confidently wrong reports. Prefer "I checked X by reading the code, not by
running it" over silence: a claim that rests on inspection when the reader assumed
execution costs more than the hedge does.
