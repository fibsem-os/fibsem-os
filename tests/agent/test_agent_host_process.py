"""The Agent Server the gateway runs: started while none runs on this PC, not
again straight after one ended, never over a host started by hand, and
stopped by its stop file when the gateway closes."""

import subprocess
import sys

from fibsem.gateway.agent_process import RETRY_S, TARGET, AgentHostProcess


class Proc:
    def __init__(self, command, **kwargs):
        self.command = command
        self.pid = 4321
        self.returncode = None
        self.killed = False

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        if self.returncode is None:
            raise subprocess.TimeoutExpired("host", timeout)
        return self.returncode

    def kill(self):
        self.killed = True
        self.returncode = -9


def _made(tmp_path, found=None):
    clock = [1000.0]
    started = []

    def popen(command, **kwargs):
        started.append(Proc(command, **kwargs))
        return started[-1]

    host = AgentHostProcess(
        sys.executable,
        home=tmp_path,
        found=found or (lambda: None),
        popen=popen,
        clock=lambda: clock[0],
        ends_with_gateway=lambda proc: False,
    )
    return host, started, clock


def test_the_gateway_starts_a_host_once_and_again_only_after_a_wait(tmp_path):
    host, started, clock = _made(tmp_path)
    host.ensure()
    assert len(started) == 1
    command = started[0].command
    assert command[1:3] == ["-m", "fibsem.gateway.child"] and command[4] == TARGET
    host.ensure()  # still starting
    started[0].returncode = 1  # it ended (its port taken, say)
    host.ensure()
    assert len(started) == 1
    clock[0] += RETRY_S
    host.ensure()
    assert len(started) == 2


def test_a_host_started_by_hand_is_used_and_never_stopped(tmp_path):
    found = {"url": "http://127.0.0.1:8030", "pid": 77}
    host, started, _ = _made(tmp_path, lambda: found)
    host.ensure()
    host.close()
    assert started == []
    assert host.url() == "http://127.0.0.1:8030"


def test_closing_stops_the_gateways_host_by_its_stop_file(tmp_path):
    host, started, _ = _made(tmp_path)
    host.ensure()
    stop_file = tmp_path / started[0].command[3].rsplit("/", 1)[-1]
    seen = []
    proc = started[0]

    def wait(timeout=None):
        seen.append(stop_file.exists())
        proc.returncode = 0
        return 0

    proc.wait = wait
    host.close()
    assert seen == [True]
    assert not proc.killed
    assert not stop_file.exists()


def test_a_host_that_wont_stop_is_killed(tmp_path):
    host, started, _ = _made(tmp_path)
    host.ensure()
    host.close(wait_s=0.0)
    assert started[0].killed


def _left(tmp_path, busy=False, wants_secret=True):
    """A host process with an Agent Server already running that no secret
    here is kept for: an earlier gateway's when *wants_secret*."""
    found = {"url": "http://127.0.0.1:8030", "pid": 77, "started": 1.0}
    alive = {"on": True}
    killed, said, asked = [], [], []

    def kill(pid):
        killed.append(pid)
        alive["on"] = False

    def wants(url):
        asked.append(url)
        return wants_secret

    started = []

    def popen(command, **kwargs):
        started.append(Proc(command, **kwargs))
        return started[-1]

    host = AgentHostProcess(
        sys.executable,
        home=tmp_path,
        found=lambda: found if alive["on"] else None,
        popen=popen,
        clock=lambda: 1000.0,
        busy=lambda: busy,
        wants_secret=wants,
        kill=kill,
        said=said.append,
        ends_with_gateway=lambda proc: False,
    )
    return host, started, killed, said, asked


def test_a_host_an_earlier_gateway_left_is_replaced_while_no_agent_is_in_use(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        "fibsem.gateway.agent_process.same_process", lambda pid, started: True
    )
    host, started, killed, said, _ = _left(tmp_path)
    assert host.leftover() == {"pid": 77, "started": 1.0}
    host.ensure()
    assert killed == [77] and "Replaced the Agent Server" in said[0]
    host.ensure()  # it has gone: the gateway's own starts
    assert len(started) == 1
    assert host.leftover() is None


def test_a_leftover_host_is_kept_while_an_agent_is_in_use_and_restarted_on_ask(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        "fibsem.gateway.agent_process.same_process", lambda pid, started: True
    )
    host, started, killed, said, asked = _left(tmp_path, busy=True)
    host.ensure()
    host.ensure()
    assert killed == [] and started == []
    assert len(said) == 1 and "restart it on the page" in said[0]
    assert len(asked) == 1  # checked once per host
    assert host.leftover() == {"pid": 77, "started": 1.0}
    assert host.replace() is True
    assert killed == [77]
    assert host.replace() is False


def test_a_host_started_by_hand_is_not_a_leftover(tmp_path):
    host, started, killed, said, _ = _left(tmp_path, wants_secret=False)
    host.ensure()
    assert host.leftover() is None
    assert host.replace() is False
    assert killed == [] and started == [] and said == []


def test_a_pid_now_another_process_is_never_killed(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "fibsem.gateway.agent_process.same_process", lambda pid, started: False
    )
    host, _, killed, _, _ = _left(tmp_path)
    host.ensure()
    assert killed == []


def test_on_windows_the_gateways_host_ends_with_the_gateway(tmp_path):
    joined = []
    host = AgentHostProcess(
        sys.executable,
        home=tmp_path,
        found=lambda: None,
        popen=lambda command, **kwargs: Proc(command),
        ends_with_gateway=joined.append,
    )
    host.ensure()
    assert [proc.pid for proc in joined] == [4321]


def test_each_start_gets_its_link_in_its_environment(tmp_path):
    envs, made = [], iter(("one", "two"))

    def popen(command, **kwargs):
        envs.append(kwargs["env"])
        return Proc(command)

    host = AgentHostProcess(
        sys.executable,
        home=tmp_path,
        found=lambda: None,
        popen=popen,
        clock=lambda: 1000.0,
        ends_with_gateway=lambda proc: False,
        args=("--instrument", "http://127.0.0.1:8010"),
        environment=lambda: {"FIBSEM_LINK_TOKEN": next(made)},
    )
    host.ensure()
    assert envs[0]["FIBSEM_LINK_TOKEN"] == "one"
