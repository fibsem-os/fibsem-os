import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "check_sizes", ROOT / ".github" / "scripts" / "check_sizes.py"
)
check = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(check)

NONE = {"files": {}, "functions": {}}


def _function(lines: int, name: str = "f") -> str:
    return f"def {name}():\n" + "    x = 1\n" * (lines - 1)


def test_a_function_is_named_with_its_class_and_measured_whole():
    source = "class A:\n" + "".join(
        "    " + line + "\n" for line in _function(3, "run").splitlines()
    )
    assert list(check.functions(source)) == [("A.run", 3)]


def test_a_new_file_or_function_over_its_limit_is_named():
    files = {
        "fibsem/a.py": check.FILE_LIMIT + 1,
        "tests/test_a.py": check.FILE_LIMIT + 1,
    }
    funcs = {"fibsem/a.py::f": check.FUNCTION_LIMIT + 1, "fibsem/a.py::g": 100}
    found = check.problems(files, funcs, NONE)
    assert len(found) == 2
    assert "fibsem/a.py: 2001 lines" in found[0] and "f is 101 lines" in found[1]


def test_a_listed_one_may_shrink_and_grow_only_a_little():
    baseline = {"files": {"fibsem/a.py": 2500}, "functions": {"fibsem/a.py::f": 300}}
    assert (
        check.problems({"fibsem/a.py": 2400}, {"fibsem/a.py::f": 300}, baseline) == []
    )
    wrapped = check.problems({"fibsem/a.py": 2510}, {"fibsem/a.py::f": 310}, baseline)
    assert wrapped == []
    grown = check.problems({"fibsem/a.py": 2511}, {"fibsem/a.py::f": 311}, baseline)
    assert len(grown) == 2
    # the allowance is for what is listed: a new one meets the plain limit
    assert (
        len(check.problems({"fibsem/b.py": 2001}, {"fibsem/b.py::g": 101}, baseline))
        == 2
    )


def test_an_update_only_lowers_the_baseline_and_drops_what_is_back_inside():
    baseline = {
        "files": {"fibsem/a.py": 2500, "fibsem/b.py": 2100},
        "functions": {"fibsem/a.py::f": 300, "fibsem/a.py::g": 150},
    }
    files = {"fibsem/a.py": 2600, "fibsem/b.py": 1900, "fibsem/c.py": 5000}
    funcs = {"fibsem/a.py::f": 200, "fibsem/a.py::g": 90, "fibsem/c.py::h": 400}
    assert check.shrunk(files, funcs, baseline) == {
        "files": {"fibsem/a.py": 2500},
        "functions": {"fibsem/a.py::f": 200},
    }


def test_a_flag_is_said_only_for_the_files_asked_about():
    files = {"fibsem/a.py": 1200, "fibsem/b.py": 1200}
    funcs = {"fibsem/a.py::f": 60, "fibsem/b.py::g": 60}
    said = check.flags(files, funcs, ["fibsem/a.py"])
    assert len(said) == 2 and all(line.startswith("fibsem/a.py") for line in said)


def test_a_listed_one_that_shrank_or_is_back_inside_must_come_off_the_list():
    baseline = {
        "files": {"fibsem/a.py": 2500},
        "functions": {"fibsem/a.py::f": 300, "fibsem/a.py::g": 150},
    }
    files = {"fibsem/a.py": 2500}
    funcs = {"fibsem/a.py::f": 300, "fibsem/a.py::g": 150}
    assert check.stale(files, funcs, baseline) == []
    # Grown a little is the allowance, not news.
    assert check.stale(files, {**funcs, "fibsem/a.py::f": 305}, baseline) == []
    found = check.stale(
        {"fibsem/a.py": 2400}, {"fibsem/a.py::f": 280, "fibsem/a.py::g": 90}, baseline
    )
    assert found[:3] == [
        "fibsem/a.py: 2400 lines, listed at 2500",
        "fibsem/a.py::f: 280 lines, listed at 300",
        "fibsem/a.py::g: back inside its limit, so off the list",
    ]
    assert "--update" in found[-1]
