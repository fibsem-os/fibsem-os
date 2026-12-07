"""The check on the library lines a pull request adds (.github/scripts/check_new_code.py)."""

import importlib.util
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / ".github" / "scripts"
sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location(
    "check_new_code", SCRIPTS / "check_new_code.py"
)
check = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(check)

SOURCE = """from fibsem.util.timestamps import now, now_iso


class Record:
    created_at = now()
    noted_at: str = now_iso()
    count = 1


STYLE = "color: #f44336"  # not this one: #abcdef
LINK = "#agentLink:hover { color: #7bc0ff; }"
FAINT = "#11223344"
# a comment naming #f44336 is prose
"""


def test_a_class_default_of_now_is_named():
    assert check.now_defaults(SOURCE) == {5, 6}


def test_a_hex_colour_in_code_is_named_and_one_in_a_comment_is_not():
    assert check.hex_colours(SOURCE) == {10, 11, 12}


@pytest.mark.parametrize(
    ("path", "interface"),
    [
        ("fibsem/ui/widgets/panel.py", True),
        ("fibsem/applications/autolamella/ui/main.py", True),
        ("fibsem/theme/tokens.py", False),
        ("fibsem/services/milling.py", False),
        ("tests/ui/test_panel.py", False),
    ],
)
def test_colours_are_held_only_in_interface_code(path, interface):
    assert check.is_interface(path) is interface


def test_only_the_added_lines_are_named():
    found = check.problems("fibsem/ui/x.py", SOURCE, only={6, 11}, zoneless=set())
    assert [line for line, _ in found] == [6, 11]


@pytest.mark.skipif(shutil.which("ruff") is None, reason="needs ruff")
def test_ruff_names_a_time_with_no_zone(tmp_path, monkeypatch):
    module = tmp_path / "fibsem" / "clock.py"
    module.parent.mkdir()
    module.write_text(
        "from datetime import datetime, timezone\n"
        "a = datetime.now()\n"
        "b = datetime.now(timezone.utc)\n"
        "c = datetime.fromtimestamp(0)\n"
    )
    monkeypatch.chdir(tmp_path)
    assert check.zoneless_times(["fibsem/clock.py"]) == {"fibsem/clock.py": {2, 4}}
