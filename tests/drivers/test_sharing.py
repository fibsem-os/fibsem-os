"""Other programs on this PC connected to the same microscope: noted, warned
about and reported, never refused."""

import subprocess
import sys

from fibsem.drivers import sharing

KEY = "thermo_192.168.0.1_7520"


def test_the_demo_and_a_remote_microscope_are_never_shared():
    assert sharing.microscope_key("Thermo", "192.168.0.1", 7520) == KEY
    assert sharing.microscope_key("Demo", "localhost", None) is None
    assert sharing.microscope_key("remote", "10.0.0.2", 8010) is None
    assert sharing.microscope_key("Thermo", None, 7520) is None


def _other_program(folder):
    """Another process, connected to KEY until it is killed."""
    script = (
        "import sys, time; from pathlib import Path; "
        "from fibsem.drivers import sharing; "
        f"sharing.Note({KEY!r}, Path(sys.argv[1])).write(); "
        "print('ready', flush=True); time.sleep(60)"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", script, str(folder)], stdout=subprocess.PIPE, text=True
    )
    assert proc.stdout.readline().strip() == "ready"
    return proc


def _end(proc):
    proc.kill()
    proc.wait()
    proc.stdout.close()


def test_another_program_connecting_is_reported_and_so_is_its_leaving(tmp_path):
    mine = sharing.Note(KEY, tmp_path)
    mine.write()
    recorded = []

    def record(kind, payload):
        recorded.append((kind, payload))

    mine.check(record)
    assert recorded == []
    other = _other_program(tmp_path)
    try:
        mine.check(record)
        mine.check(record)  # said once, not on every check
        assert [kind for kind, _ in recorded] == [sharing.SHARED]
        assert recorded[0][1]["programs"][0]["pid"] == other.pid
        assert sharing.beside(other.pid, tmp_path)[0]["pid"] != other.pid
    finally:
        _end(other)
    # Its note stays behind, but a note of a process that ended is ignored.
    assert list((tmp_path / KEY).glob(f"{other.pid}-*.json"))
    mine.check(record)
    assert [kind for kind, _ in recorded] == [sharing.SHARED, sharing.UNSHARED]
    mine.withdraw()
    assert not mine.path.exists()


class _Microscope:
    def __init__(self):
        self._disconnect_cleanups = []
        self.recorded = []

    def record_event(self, kind, payload):
        self.recorded.append(kind)


def test_follow_never_refuses_and_its_note_goes_on_disconnect(
    tmp_path, monkeypatch, caplog
):
    monkeypatch.setattr(sharing, "CONNECTIONS_DIR", tmp_path)
    other = _other_program(tmp_path)
    try:
        microscope = _Microscope()
        note = sharing.follow(microscope, "Thermo", "192.168.0.1", 7520)
        assert note is not None and note.path.exists()
        assert "also connected to" in caplog.text
        note.check(microscope.record_event)
        assert microscope.recorded == [sharing.SHARED]
        for cleanup in microscope._disconnect_cleanups:
            cleanup()
        assert not note.path.exists()
    finally:
        _end(other)
    assert sharing.follow(_Microscope(), "Demo", "localhost", None) is None
