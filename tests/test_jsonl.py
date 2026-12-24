"""JSON Lines files: appended whole, read from the end."""

import json

import pytest

from fibsem.util import jsonl


def test_records_are_appended_one_a_line_in_a_folder_made_for_them(tmp_path):
    path = tmp_path / "new" / "history.jsonl"
    jsonl.append(path, [{"a": 1}, {"b": "x"}])
    jsonl.append(path, [{"c": None}])
    lines = path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in lines] == [{"a": 1}, {"b": "x"}, {"c": None}]


def test_the_file_is_utf8_whatever_the_computer_s_encoding(tmp_path):
    path = tmp_path / "t.jsonl"
    jsonl.append(path, [{"who": "Zoë", "arrow": "→"}], ensure_ascii=False)
    assert path.read_bytes() == '{"who": "Zoë", "arrow": "→"}\n'.encode()


def test_a_record_json_cannot_hold_writes_nothing(tmp_path):
    path = tmp_path / "t.jsonl"
    with pytest.raises(TypeError):
        jsonl.append(path, [{"ok": 1}, {"bad": object()}])
    assert not path.exists()
    jsonl.append(path, [{"bad": object()}], default=lambda _: "?")
    assert json.loads(path.read_text()) == {"bad": "?"}


def test_nothing_to_append_makes_no_file(tmp_path):
    jsonl.append(tmp_path / "t.jsonl", [])
    assert not (tmp_path / "t.jsonl").exists()


def test_a_file_that_can_t_be_written_raises(tmp_path):
    (tmp_path / "blocked").write_text("a file, not a folder")
    with pytest.raises(OSError):
        jsonl.append(tmp_path / "blocked" / "t.jsonl", [{"a": 1}])


def test_tail_reads_only_the_last_lines(tmp_path):
    path = tmp_path / "history.jsonl"
    path.write_text("".join(f'{{"n": {i}}}\n' for i in range(5000)))
    assert jsonl.tail(path, 3) == ['{"n": 4997}', '{"n": 4998}', '{"n": 4999}']
    path.write_text("a\nb\n")
    assert jsonl.tail(path, 50) == ["a", "b"]
    path.write_text("x" * 100_000 + "\nlast\n")
    assert jsonl.tail(path, 2) == ["x" * 100_000, "last"]


def test_tail_of_a_missing_file_raises(tmp_path):
    with pytest.raises(OSError):
        jsonl.tail(tmp_path / "missing.jsonl", 3)
