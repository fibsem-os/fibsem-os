import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "check_comments", ROOT / ".github" / "scripts" / "check_comments.py"
)
check = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(check)

TAG = "FIB-" + "123"


@pytest.mark.parametrize(
    "comment",
    [
        f"# held back ({TAG})",
        "# the key goes on the image (Sam, 2026-10-15)",
        "# decided 2026-10-14: a stop needs Drive",
        "# refused mid-task (sim session 2026-10-19 F2)",
        "# not a plain 5 x 5 (round 11 R3)",
        "# a bare 404 in the 24 Nov rehearsal",
    ],
)
def test_a_comment_that_points_outside_the_code_is_named(comment):
    ((line, why),) = check.problems(f"x = 1\n{comment}\ny = 2\n")
    assert line == 2 and why


def test_a_docstring_is_read_and_a_string_is_not():
    source = f'def f():\n    """Since {TAG}."""\n    return "see {TAG}"\n'
    assert [line for line, _ in check.problems(source)] == [2]


@pytest.mark.parametrize(
    "comment",
    [
        "# 128 px across 80 um: 32 px is 20 um",
        "# '2 Sep 2026 11:24' from the calibration record",
        "# the file's stamp, 2026-09-21T14:00:10, has no offset",
        "# decided here, by an agent, or withdrawn",
    ],
)
def test_a_reason_a_date_format_or_an_example_passes(comment):
    assert check.problems(f"{comment}\nx = 1\n") == []


def test_only_the_lines_asked_for_are_read():
    source = f"# old ({TAG})\nx = 1\n# new ({TAG})\n"
    assert [line for line, _ in check.problems(source, {3})] == [3]
