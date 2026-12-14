"""Which tests cover no line of fibsem that some other test doesn't also cover.

Reads a coverage database recorded with ``--cov-context=test`` and writes a
JSON and a Markdown report: for each test file, its tests, the lines each covers
and how many of those no other test reaches. A test with none is a candidate to
remove; a group of tests covering exactly the same lines keeps one. Candidates
only: a test can pin behaviour (an answer, an error) that line coverage can't see.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from coverage import CoverageData


def _test_name(context: str) -> str:
    # pytest-cov names a context "<nodeid>|setup", "|run" or "|teardown".
    return context.rsplit("|", 1)[0]


def collect(path: str):
    data = CoverageData(basename=path)
    data.read()
    lines_of = defaultdict(set)
    for filename in data.measured_files():
        short = (
            filename[filename.find("fibsem/") :] if "fibsem/" in filename else filename
        )
        for line, contexts in data.contexts_by_lineno(filename).items():
            for context in contexts:
                if context:
                    lines_of[_test_name(context)].add((short, line))
    return lines_of


def analyse(lines_of):
    reach = defaultdict(int)
    for lines in lines_of.values():
        for key in lines:
            reach[key] += 1
    by_lines = defaultdict(list)
    for test, lines in lines_of.items():
        by_lines[frozenset(lines)].append(test)
    tests = {}
    for test, lines in lines_of.items():
        unique = sum(1 for key in lines if reach[key] == 1)
        twins = sorted(t for t in by_lines[frozenset(lines)] if t != test)
        tests[test] = {"lines": len(lines), "unique": unique, "same_lines_as": twins}
    return tests


def report(tests, out: Path) -> None:
    files = defaultdict(list)
    for test, row in tests.items():
        files[test.split("::", 1)[0]].append((test, row))
    out.with_suffix(".json").write_text(json.dumps(tests, indent=1, sort_keys=True))
    total = len(tests)
    none_unique = [t for t, r in tests.items() if r["unique"] == 0]
    lines = [
        "# Tests that cover nothing only they cover",
        "",
        f"{total} tests measured; {len(none_unique)} cover no line of fibsem that "
        "another test does not also cover. Candidates for review, not deletions.",
        "",
        "| Test file | Tests | Tests with no line of their own | Tests with a same-lines twin |",
        "| --- | --- | --- | --- |",
    ]
    rows = []
    for name, entries in files.items():
        no_own = sum(1 for _, r in entries if r["unique"] == 0)
        twins = sum(1 for _, r in entries if r["same_lines_as"])
        rows.append((no_own, name, len(entries), twins))
    for no_own, name, count, twins in sorted(rows, reverse=True):
        lines.append(f"| {name} | {count} | {no_own} | {twins} |")
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("coverage_file")
    parser.add_argument("out", help="report path, without suffix")
    args = parser.parse_args()
    report(analyse(collect(args.coverage_file)), Path(args.out))


if __name__ == "__main__":
    main()
