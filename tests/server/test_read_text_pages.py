"""A long text file reads in pages (`fibsem.server.files.read` with offset): a
run's events.jsonl past the first 512 KB, each page ending on a whole line."""

import json

import pytest

from fibsem.server import files
from fibsem.server.files import FileRefusal


@pytest.fixture
def record(tmp_path, monkeypatch):
    monkeypatch.setattr(files, "TEXT_LIMIT", 100)
    lines = [json.dumps({"seq": n, "kind": "note"}) for n in range(20)]
    (tmp_path / "events.jsonl").write_text("\n".join(lines) + "\n")
    return tmp_path, lines


def test_a_long_record_reads_page_by_page_with_no_line_cut(record):
    root, lines = record
    read, offset = [], None
    while True:
        page = files.read(str(root), "events.jsonl", offset=offset)
        assert page["text"].endswith("\n")
        read.append(page["text"])
        if not page["truncated"]:
            assert "next_offset" not in page
            break
        offset = page["next_offset"]
    assert len(read) > 1
    assert "".join(read).splitlines() == lines


def test_a_short_file_is_one_page(record):
    root, _ = record
    (root / "notes.md").write_text("# notes\n")
    page = files.read(str(root), "notes.md")
    assert page["text"] == "# notes\n" and page["truncated"] is False
    assert "offset" not in page and "next_offset" not in page


def test_offset_pages_text_only(record, tmp_path):
    root, _ = record
    (root / "grid").mkdir()
    with pytest.raises(FileRefusal, match="offset pages a text file"):
        files.read(str(root), "grid", offset=10)
    with pytest.raises(FileRefusal, match="byte offset"):
        files.read(str(root), "events.jsonl", offset=-1)
