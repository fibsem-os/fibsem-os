"""Other processes: whether one runs, ending one, and the stop file."""

import os
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest

from fibsem.util import process


def test_this_process_is_alive():
    assert process.pid_alive(os.getpid())


def test_a_process_that_has_ended_is_not():
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    assert not process.pid_alive(child.pid)


@pytest.mark.parametrize("pid", [None, "123", 0, -1, 2**32])
def test_a_pid_that_cannot_be_a_process_is_not_alive(pid):
    assert not process.pid_alive(pid)


def test_windows_asks_for_the_exit_code_and_never_signals(monkeypatch):
    # On Windows os.kill(pid, 0) sends a Ctrl-C to the process group.
    def kill(pid, sig):
        raise AssertionError("os.kill on Windows")

    monkeypatch.setattr(process, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(process.os, "kill", kill)
    asked = []
    monkeypatch.setattr(
        process, "_windows_pid_alive", lambda pid: asked.append(pid) or True
    )
    assert process.pid_alive(1234)
    assert asked == [1234]


def test_a_process_that_ignores_terminate_is_killed():
    code = (
        "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "print(1, flush=True); time.sleep(60)"
    )
    child = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE)
    with child.stdout:
        child.stdout.readline()
    killed = process.end(child, 0.5)
    assert child.poll() is not None
    assert killed or sys.platform == "win32"


def test_a_killed_pid_is_gone():
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    process.kill_pid(child.pid)
    child.wait(10)
    process.kill_pid(child.pid)  # gone: nothing happens


def test_the_stop_file_calls_stop_once_it_appears(tmp_path):
    stopped = threading.Event()
    stop_file = tmp_path / "stop"
    process.watch_stop_file(stop_file, stopped.set, poll_s=0.01)
    assert not stopped.wait(0.1)
    stop_file.touch()
    assert stopped.wait(5)


def test_off_windows_a_child_is_left_to_the_process_group(monkeypatch):
    monkeypatch.setattr(process.sys, "platform", "linux")
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    try:
        assert process.ends_with_this_process(child) is False
    finally:
        child.wait()


# A parent that starts a long child, puts it in the job, says its pid and waits.
_PARENT = """
import subprocess, sys, time
from fibsem.util import process
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
assert process.ends_with_this_process(child)
print(child.pid, flush=True)
time.sleep(60)
"""


@pytest.mark.skipif(sys.platform != "win32", reason="Windows job objects")
def test_a_child_ends_when_its_parent_is_killed():
    """A gateway killed without its shutdown left its ssh tunnels running and
    the port held; in the job they end with it."""
    import time

    parent = subprocess.Popen(
        [sys.executable, "-c", _PARENT], stdout=subprocess.PIPE, text=True
    )
    with parent.stdout:
        child = int(parent.stdout.readline())
    assert process.pid_alive(child)

    parent.kill()  # TerminateProcess: no finally, no shutdown
    parent.wait()

    deadline = time.monotonic() + 10
    while process.pid_alive(child) and time.monotonic() < deadline:
        time.sleep(0.1)
    alive = process.pid_alive(child)
    if alive:
        process.kill_pid(child)
    assert not alive
