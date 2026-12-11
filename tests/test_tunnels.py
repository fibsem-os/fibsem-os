"""SSH tunnels kept open by name: forwards both ways, for any caller."""

from types import SimpleNamespace

import pytest

from fibsem.util.tunnels import (
    RETRY_MAX_S,
    RETRY_S,
    STABLE_S,
    TunnelDown,
    Tunnels,
    command,
    retry_after,
)


class FakeSsh:
    def __init__(self, command, fails=None):
        self.command = command
        self.code = None if fails is None else 255
        self.stderr = SimpleNamespace(read=lambda: fails or "")

    def poll(self):
        return self.code

    def terminate(self):
        self.code = -15

    def wait(self, timeout=None):
        return self.code

    def kill(self):
        self.code = -9


class Ssh:
    def __init__(self):
        self.started = []
        self.fails = None
        self.now = 0.0
        ports = iter(range(50_000, 60_000))
        self.tunnels = Tunnels(
            spawn=self.spawn,
            port=lambda: next(ports),
            accepts=self.accepts,
            which=lambda name: "/usr/bin/ssh",
            clock=lambda: self.now,
            sleep=self.sleep,
        )

    def sleep(self, seconds):
        self.now += seconds

    def spawn(self, command):
        self.started.append(FakeSsh(command, self.fails))
        return self.started[-1]

    def accepts(self, port):
        return any(
            process.poll() is None and f"127.0.0.1:{port}:127.0.0.1" in forward
            for process in self.started
            for forward, option in zip(process.command[1:], process.command)
            if option == "-L"
        )


@pytest.fixture
def ssh():
    return Ssh()


def test_a_tunnel_forwards_one_port_here_and_lends_ports_there(ssh):
    tunnel = ssh.tunnels.ensure("scope", "user@scope-1", 8010, reverse=[(8031, 40123)])
    said = command(tunnel)
    assert said[-2:] == ["--", "user@scope-1"]
    assert said[said.index("-L") + 1] == "127.0.0.1:50000:127.0.0.1:8010"
    assert said[said.index("-R") + 1] == "127.0.0.1:8031:127.0.0.1:40123"
    assert tunnel.open and tunnel.url == "http://127.0.0.1:50000"


def test_a_tunnel_with_only_reverse_forwards_is_open_once_ssh_has_stayed_up(ssh):
    tunnel = ssh.tunnels.ensure("chat", "user@scope-1", reverse=[(8031, 40123)])
    assert tunnel.open and "-L" not in command(tunnel)
    assert ssh.now >= 1.5


def test_a_reverse_forward_the_other_pc_refuses_says_why(ssh):
    ssh.fails = "Error: remote port forwarding failed for listen port 8031"
    with pytest.raises(TunnelDown, match="remote port forwarding failed"):
        ssh.tunnels.ensure("chat", "user@scope-1", reverse=[(8031, 40123)])


def test_asking_for_other_forwards_reopens_the_tunnel_on_its_port(ssh):
    first = ssh.tunnels.ensure("scope", "user@scope-1", 8010)
    again = ssh.tunnels.ensure("scope", "user@scope-1", 8010)
    assert again is first and len(ssh.started) == 1
    second = ssh.tunnels.ensure("scope", "user@scope-1", 8010, reverse=[(8031, 40123)])
    assert len(ssh.started) == 2 and ssh.started[0].poll() is not None
    assert second.open and second.port == first.port
    back = ssh.tunnels.ensure("scope", "user@scope-1", 8010)
    assert len(ssh.started) == 3 and back.reverse == () and back.port == first.port


def test_a_tunnel_given_nothing_to_forward_starts_no_ssh(ssh):
    with pytest.raises(TunnelDown, match="nothing to forward"):
        ssh.tunnels.ensure("scope", "user@scope-1")
    assert ssh.started == []


def test_a_tunnel_never_rides_on_a_persons_own_ssh_session(ssh):
    said = command(ssh.tunnels.ensure("scope", "user@scope-1", 8010))
    assert "ControlMaster=no" in said and "ControlPath=none" in said


def test_a_port_the_ssh_configuration_also_forwards_says_what_to_do(ssh):
    ssh.fails = "bind [127.0.0.1]:8010: Address already in use"
    with pytest.raises(TunnelDown, match="host name with no forwards"):
        ssh.tunnels.ensure("scope", "user@scope-1", 8010)


def _tries(ssh, seconds, step=1.0):
    """Ask for the tunnel every *step* for *seconds*: how many times ssh ran."""
    before = len(ssh.started)
    until = ssh.now + seconds
    while ssh.now < until:
        try:
            ssh.tunnels.ensure("Scope 1", "lab@scope-1", 8010)
        except TunnelDown:
            pass
        ssh.now += step
    return len(ssh.started) - before


def test_a_tunnel_that_keeps_failing_is_tried_less_and_less_often(ssh):
    ssh.fails = "ssh: connect to host scope-1 port 22: Connection refused"
    assert [retry_after(n) for n in (1, 2, 3, 4)] == [15.0, 30.0, 60.0, 120.0]
    assert retry_after(50) == RETRY_MAX_S
    # Asked every second for an hour: a handful of tries, not one per 15 s.
    tries = _tries(ssh, 3600)
    assert 15 <= tries <= 17
    # Once it has backed off all the way: one try per `RETRY_MAX_S`.
    assert _tries(ssh, 3 * RETRY_MAX_S) == 3
    # While it waits, the answer is still why it is down.
    with pytest.raises(TunnelDown) as down:
        ssh.tunnels.ensure("Scope 1", "lab@scope-1", 8010)
    assert "Connection refused" in str(down.value)


def test_a_tunnel_that_opens_starts_again_from_the_short_wait(ssh):
    ssh.fails = "ssh: connect to host scope-1 port 22: Connection refused"
    _tries(ssh, 600)
    ssh.fails = None
    ssh.now += RETRY_MAX_S
    tunnel = ssh.tunnels.ensure("Scope 1", "lab@scope-1", 8010)
    assert tunnel.open
    # It worked for a while, then dropped: opened again at once.
    ssh.now += STABLE_S + 1
    ssh.started[-1].code = 255
    count = len(ssh.started)
    assert ssh.tunnels.ensure("Scope 1", "lab@scope-1", 8010).open
    assert len(ssh.started) == count + 1
    assert ssh.tunnels.get("Scope 1").failures == 0


def test_a_tunnel_that_keeps_dropping_soon_after_opening_waits_longer_each_time(ssh):
    ask = lambda: ssh.tunnels.ensure("Scope 1", "lab@scope-1", 8010)  # noqa: E731
    ask()
    # The first drop: opened again at once.
    ssh.now += 5
    ssh.started[-1].code = 255
    assert ask().open and len(ssh.started) == 2
    # It drops again soon after: now it waits, 30 s then 1 min.
    ssh.now += 5
    ssh.started[-1].code = 255
    with pytest.raises(TunnelDown) as down:
        ask()
    assert "keeps dropping" in str(down.value) and len(ssh.started) == 2
    ssh.now += RETRY_S
    with pytest.raises(TunnelDown):
        ask()
    ssh.now += RETRY_S
    assert ask().open and len(ssh.started) == 3
    ssh.now += 5
    ssh.started[-1].code = 255
    with pytest.raises(TunnelDown):
        ask()
    ssh.now += 59
    with pytest.raises(TunnelDown):
        ask()
    ssh.now += 1
    assert ask().open


def test_closing_a_tunnel_forgets_its_failures(ssh):
    ssh.fails = "ssh: connect to host scope-1 port 22: Connection refused"
    _tries(ssh, 600)
    ssh.tunnels.close("Scope 1")
    ssh.fails = None
    assert ssh.tunnels.ensure("Scope 1", "lab@scope-1", 8010).open
