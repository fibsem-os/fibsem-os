"""The recent protocols: kept most-recent-first, files gone from disk left out,
and offered by the protocol dialogs' Recent drop-down."""

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from fibsem import config as fcfg
from fibsem.applications.autolamella import config as cfg


@pytest.fixture(autouse=True)
def no_recent():
    fcfg._recent_state(writable=True).save_section(fcfg.RECENT_PROTOCOLS, [])
    yield
    fcfg._recent_state(writable=True).save_section(fcfg.RECENT_PROTOCOLS, [])


def _file(tmp_path, name: str) -> str:
    path = tmp_path / name
    path.write_text("name: x\n")
    return str(path)


def test_recorded_most_recent_first_without_repeats(tmp_path):
    a, b = _file(tmp_path, "a.yaml"), _file(tmp_path, "b.yaml")
    fcfg.record_recent_protocol(a)
    fcfg.record_recent_protocol(b)
    fcfg.record_recent_protocol(a)
    assert fcfg.recent_protocol_paths() == [os.path.normpath(a), os.path.normpath(b)]


def test_kept_to_the_most_allowed(tmp_path):
    for i in range(fcfg.MAX_RECENT_PROTOCOLS + 3):
        fcfg.record_recent_protocol(_file(tmp_path, f"p{i}.yaml"))
    recent = fcfg.recent_protocol_paths()
    assert len(recent) == fcfg.MAX_RECENT_PROTOCOLS
    assert os.path.basename(recent[0]) == f"p{fcfg.MAX_RECENT_PROTOCOLS + 2}.yaml"


def test_a_file_gone_from_disk_is_left_out(tmp_path):
    a, b = _file(tmp_path, "a.yaml"), _file(tmp_path, "b.yaml")
    fcfg.record_recent_protocol(a)
    fcfg.record_recent_protocol(b)
    os.remove(b)
    assert fcfg.recent_protocol_paths() == [os.path.normpath(a)]


def test_the_drop_down_loads_a_recent_protocol_and_records_it():
    pytest.importorskip("qtpy.QtWidgets")
    from qtpy.QtWidgets import QApplication

    from fibsem.applications.autolamella.ui.protocol.picker import (
        RecentProtocolsButton,
    )

    QApplication.instance() or QApplication(sys.argv)
    shipped = str(cfg.TASK_PROTOCOL_PATH)
    button = RecentProtocolsButton()
    assert [a.isEnabled() for a in button.menu().actions()] == [False]

    fcfg.record_recent_protocol(shipped)
    button.refresh()
    actions = button.menu().actions()
    assert [a.text() for a in actions] == [os.path.basename(shipped)]

    picked = []
    button.picked.connect(lambda path, protocol: picked.append((path, protocol)))
    actions[0].trigger()
    assert picked and picked[0][0] == os.path.normpath(shipped)
    assert picked[0][1].task_config
    assert fcfg.recent_protocol_paths()[0] == os.path.normpath(shipped)
