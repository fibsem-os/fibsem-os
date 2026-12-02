"""A module that moved keeps its old name for one minor release: importing it
warns and gives the module at its new name."""

import importlib
import importlib.util
import sys
from pathlib import Path

import pytest

_CODEMOD = Path(__file__).parents[1] / "scripts" / "codemods" / "moved_modules.py"
_spec = importlib.util.spec_from_file_location("moved_modules", _CODEMOD)
_codemod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_codemod)
MOVES = _codemod.MOVES


@pytest.mark.parametrize("old, new", sorted(MOVES.items()))
def test_an_old_name_warns_and_is_the_new_module(old, new):
    sys.modules.pop(old, None)
    with pytest.warns(DeprecationWarning, match=new):
        moved = importlib.import_module(old)
    assert moved is importlib.import_module(new)


def test_a_moved_package_keeps_its_submodules_under_the_old_name():
    for name in [m for m in sys.modules if m.startswith("fibsem.ai.agent.catalog")]:
        sys.modules.pop(name)
    with pytest.warns(DeprecationWarning, match="fibsem.api.catalog"):
        old = importlib.import_module("fibsem.ai.agent.catalog.spec")
    assert old is importlib.import_module("fibsem.api.catalog.spec")


def test_the_old_session_name_keeps_its_change_names():
    sys.modules.pop("fibsem.workflows.session", None)
    with pytest.warns(DeprecationWarning):
        from fibsem.workflows.session import CONFIG, GRID_RECORDS, PROTOCOL
    assert (CONFIG, GRID_RECORDS, PROTOCOL) == ("config", "grid_records", "protocol")
