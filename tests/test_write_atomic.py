"""A file written whole, or not at all."""

import os
from pathlib import Path

import pytest

from fibsem.util import files
from fibsem.util.files import write_atomic


def test_it_writes_the_text_and_leaves_nothing_else(tmp_path):
    path = tmp_path / "experiment.yaml"

    write_atomic(path, "name: one\n")
    write_atomic(path, "name: two\n")

    assert path.read_text() == "name: two\n"
    assert os.listdir(tmp_path) == ["experiment.yaml"]


def test_a_write_cut_short_leaves_the_file_that_was_there(tmp_path, monkeypatch):
    path = tmp_path / "experiment.yaml"
    write_atomic(path, "name: one\n")

    def cut(fd):
        raise OSError("disk full")

    monkeypatch.setattr(files.os, "fsync", cut)
    with pytest.raises(OSError):
        write_atomic(path, "name: two\n")

    assert path.read_text() == "name: one\n"
    assert os.listdir(tmp_path) == ["experiment.yaml"]


def test_a_file_being_read_is_replaced_once_the_reader_lets_go(tmp_path, monkeypatch):
    path = tmp_path / "session.json"
    replace, calls = os.replace, []

    def busy_twice(src, dst):
        calls.append(src)
        if len(calls) < 3:
            raise PermissionError("in use")
        replace(src, dst)

    monkeypatch.setattr(files.os, "replace", busy_twice)
    monkeypatch.setattr(files, "REPLACE_WAIT_S", 0)

    write_atomic(path, "{}")

    assert path.read_text() == "{}" and len(calls) == 3


def test_a_file_that_stays_in_use_raises_and_keeps_the_old_one(tmp_path, monkeypatch):
    path = tmp_path / "session.json"
    path.write_text("old")

    def busy(src, dst):
        raise PermissionError("in use")

    monkeypatch.setattr(files.os, "replace", busy)
    monkeypatch.setattr(files, "REPLACE_FOR_S", 0)

    with pytest.raises(PermissionError):
        write_atomic(path, "new")

    assert path.read_text() == "old"
    assert os.listdir(tmp_path) == ["session.json"]


def test_the_swap_waits_longer_each_time_up_to_its_limit(tmp_path, monkeypatch):
    path = tmp_path / "experiment.yaml"
    now, waits = [0.0], []

    def sleep(seconds):
        waits.append(seconds)
        now[0] += seconds

    def busy(src, dst):
        raise PermissionError("in use")

    monkeypatch.setattr(files.os, "replace", busy)
    monkeypatch.setattr(files.time, "sleep", sleep)
    monkeypatch.setattr(files.time, "monotonic", lambda: now[0])

    with pytest.raises(PermissionError):
        write_atomic(path, "name: one\n")

    assert waits[:5] == [0.05, 0.1, 0.2, 0.4, 0.8]
    assert max(waits) == files.REPLACE_WAIT_MAX_S
    assert sum(waits) <= files.REPLACE_FOR_S < sum(waits) + files.REPLACE_WAIT_MAX_S


def test_a_file_read_whole_is_closed_before_it_is_parsed(tmp_path):
    path = tmp_path / "experiment.yaml"
    write_atomic(path, "name: one\n")

    assert files.read_whole(path) == "name: one\n"
    # A reader holds nothing open, so the next save swaps in at once.
    write_atomic(path, "name: two\n")
    assert files.read_whole(path) == "name: two\n"


def test_a_read_refused_as_the_file_is_swapped_is_tried_again(tmp_path, monkeypatch):
    path = tmp_path / "agent-server.json"
    write_atomic(path, "{}")
    real_open, calls = open, []

    def refused_once(*args, **kwargs):
        # Only this file's opens: other threads in the worker open files too.
        if args and str(args[0]) == str(path):
            calls.append(args[0])
            if len(calls) == 1:
                raise PermissionError("being replaced")
        return real_open(*args, **kwargs)

    monkeypatch.setattr("builtins.open", refused_once)
    monkeypatch.setattr(files, "REPLACE_WAIT_S", 0)

    assert files.read_whole(path) == "{}" and len(calls) == 2


def test_a_mode_is_set_before_the_file_is_swapped_in(tmp_path):
    path = tmp_path / "operator-token.json"
    write_atomic(path, "{}", mode=0o600)

    if os.name != "nt":
        assert path.stat().st_mode & 0o777 == 0o600


def test_unix_line_ends_are_kept_when_asked(tmp_path):
    path = tmp_path / "entry.md"

    write_atomic(path, "one\ntwo\n", newline="\n")

    assert path.read_bytes() == b"one\ntwo\n"


def test_a_file_written_some_other_way_is_moved_into_place(tmp_path):
    path = tmp_path / "thumbnail.png"
    path.write_bytes(b"old")
    staged = tmp_path / ".thumbnail-1.png"
    staged.write_bytes(b"new")

    files.replace_file(staged, path)

    assert path.read_bytes() == b"new"
    assert os.listdir(tmp_path) == ["thumbnail.png"]


# Files that still call `os.replace` themselves, and why. A new save goes
# through `write_atomic` or `replace_file`, which wait out a reader on Windows.
OWN_REPLACE = {
    "fibsem/util/files.py": "the one place that swaps",
    "fibsem/util/app_log.py": "rolls a log over, gives up if it is open",
    "fibsem/util/log_fields.py": "rolls a log over, gives up if it is open",
    "fibsem/session_state.py": "moves an unreadable file aside",
    "fibsem/server/pairing.py": "a key file, written 0600 from creation",
    "fibsem/api/operator_token.py": "a key file, made only where none exists",
}


def test_saves_go_through_the_shared_swap():
    root = Path(__file__).resolve().parents[1]
    found = sorted(
        str(path.relative_to(root)).replace(os.sep, "/")
        for path in (root / "fibsem").rglob("*.py")
        if "os.replace(" in path.read_text(encoding="utf-8")
    )

    assert set(found) <= set(OWN_REPLACE), set(found) - set(OWN_REPLACE)
