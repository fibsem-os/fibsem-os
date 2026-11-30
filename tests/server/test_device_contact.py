"""A Device Server and the App Server that uses it keep their Safety Halts in step,
and the Device Server stops marked work when the App Server has gone quiet."""

import threading
import time

import pytest
from fastapi.testclient import TestClient

from fibsem.devices import Device, command
from fibsem.devices.core import SafetyHalt, SafetyHalted
from fibsem.devices.entries import build_device_entries, resolve_device_entries
from fibsem.drivers.demo.microscope import DemoMicroscope
from fibsem.drivers.remote.link import HaltLink, link_halt
from fibsem.server.device_auth import DeviceAuth
from fibsem.server.device_contact import (
    CONTACT_TIMEOUT_S,
    Contact,
    contact_timeout,
    linked_reason,
)
from fibsem.server.devices import DeviceServer, build_device_app, demo_devices
from fibsem.server.pairing import PairedTokens, Pairing
from fibsem.structures.system import DeviceEntry


class Probe(Device):
    """A part whose work can be stopped, and says when it was."""

    def __init__(self, name: str, policy=False):
        super().__init__(name)
        self.stop_on_lost_contact = policy
        self.stopped = threading.Event()
        self.moves = 0

    @command
    def move(self) -> int:
        self.moves += 1
        return self.moves

    @command(safety=True)
    def stop(self) -> None:
        self.stopped.set()


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def _until(condition, seconds=8.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.05)
    return False


def _probes(**policies):
    return {name: Probe(name, policy).connect() for name, policy in policies.items()}


# -- the Device Server's side ------------------------------------------------------


def test_parts_of_one_server_share_one_halt():
    probes = _probes(a=False, b=False)
    contact = Contact(probes.values())
    contact.halt.set("a test")
    for probe in probes.values():
        with pytest.raises(SafetyHalted):
            probe.move()


def test_the_app_servers_halt_halts_here_and_stops_what_runs():
    probes = _probes(tip=False)
    contact = Contact(probes.values())

    answer = contact.heard("door open")

    assert contact.halted == (
        "door open (on the App Server). Clear it there; if that computer is not "
        "coming back, restart this Device Server."
    )
    assert answer["halt"] is None  # not this computer's own: nothing to send back
    assert probes["tip"].stopped.wait(2)
    with pytest.raises(SafetyHalted):
        probes["tip"].move()


def test_it_lifts_when_the_app_server_is_no_longer_halted():
    probes = _probes(tip=False)
    contact = Contact(probes.values())
    contact.heard("door open")

    contact.heard(None)

    assert contact.halted is None
    assert probes["tip"].move() == 1


def test_a_halt_set_here_is_answered_and_only_cleared_here():
    probes = _probes(tip=False)
    contact = Contact(probes.values())
    contact.halt.set("tip crash", "tip.clear")

    answer = contact.heard(None)

    assert answer["halt"] == "tip crash"
    assert answer["clear_command"] == "tip.clear"
    assert contact.halted == "tip crash"  # an App Server with no halt lifts nothing
    assert contact.heard("door open")["halt"] == "tip crash"  # nor replaces it


def test_the_app_servers_halt_comes_back_after_this_computers_own_is_cleared():
    contact = Contact(_probes(tip=False).values())
    contact.heard("door open")
    contact.halt.set("tip crash")  # its own, on top
    contact.halt.clear()

    contact.heard("door open")

    assert contact.halted == linked_reason("door open")


def test_only_the_caller_that_sent_a_halt_lifts_it():
    contact = Contact(_probes(tip=False).values())
    contact.heard("door open", caller="a1", name="sem-pc")

    contact.heard(None, caller="b2", name="laptop")  # another paired computer

    assert contact.halted == linked_reason("door open", "sem-pc")

    contact.heard(None, caller="a1", name="sem-pc")

    assert contact.halted is None


def test_two_callers_halted_stay_halted_until_both_are_clear():
    probes = _probes(tip=False)
    contact = Contact(probes.values())
    contact.heard("door open", caller="a1", name="sem-pc")
    assert probes["tip"].stopped.wait(2)
    probes["tip"].stopped.clear()

    contact.heard("lid up", caller="b2", name="laptop")
    assert contact.halted == linked_reason("door open", "sem-pc")
    assert not probes["tip"].stopped.wait(0.2)  # halted already: nothing new to stop

    contact.heard(None, caller="a1", name="sem-pc")
    assert contact.halted == linked_reason("lid up", "laptop")

    contact.heard(None, caller="b2", name="laptop")
    assert contact.halted is None


def test_calls_arriving_together_leave_no_halt_behind():
    contact = Contact(_probes(tip=False).values())

    def call(halt):
        for _ in range(200):
            contact.heard(halt)

    threads = [
        threading.Thread(target=call, args=(halt,))
        for halt in ("door open", None, "door open", None)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    contact.heard(None)

    assert contact.halted is None and contact.own_halt is None


def test_nothing_is_stopped_before_an_app_server_has_called():
    clock = Clock()
    probes = _probes(tip=True)
    contact = Contact(probes.values(), clock=clock)
    clock.now = 10 * CONTACT_TIMEOUT_S

    contact.check()

    assert not probes["tip"].stopped.is_set()


def test_marked_work_is_stopped_when_the_app_server_goes_quiet():
    clock = Clock()
    probes = _probes(tip=True, lamp=False)
    contact = Contact(probes.values(), timeout=60, clock=clock)
    contact.heard(None)

    clock.now = 59
    contact.check()
    assert not probes["tip"].stopped.is_set()

    clock.now = 61
    contact.check()
    assert probes["tip"].stopped.wait(2)
    assert not probes["lamp"].stopped.is_set()  # not marked: it carries on
    assert "stopped tip" in contact.lost
    assert contact.halted is None  # lost contact is not a halt


def test_a_part_can_name_a_shorter_time_but_not_a_longer_one():
    clock = Clock()
    probes = _probes(quick=5.0, slow=500.0)
    contact = Contact(probes.values(), timeout=60, clock=clock)
    contact.heard(None)

    clock.now = 6
    contact.check()
    assert probes["quick"].stopped.wait(2)
    assert not probes["slow"].stopped.is_set()

    clock.now = 61
    contact.check()
    assert probes["slow"].stopped.wait(2)


def test_work_is_stopped_once_an_outage_and_again_at_the_next():
    clock = Clock()
    probes = _probes(tip=True)
    contact = Contact(probes.values(), timeout=60, clock=clock)
    contact.heard(None)
    clock.now = 61
    contact.check()
    assert probes["tip"].stopped.wait(2)
    probes["tip"].stopped.clear()

    clock.now = 90
    contact.check()
    assert not probes["tip"].stopped.is_set()

    contact.heard(None)  # back
    assert contact.lost is None
    clock.now = 200
    contact.check()
    assert probes["tip"].stopped.wait(2)


def test_the_file_names_the_time():
    assert contact_timeout({}) == CONTACT_TIMEOUT_S == 60.0
    assert contact_timeout({"server": {"contact_timeout_s": 120}}) == 120.0
    with pytest.raises(ValueError, match="more than 0"):
        contact_timeout({"server": {"contact_timeout_s": 0}})


def test_the_route_and_health():
    app = build_device_app([Probe("tip").connect()])
    with TestClient(app) as http:
        http.headers["Authorization"] = f"Bearer {app.state.auth.token}"
        assert http.post("/contact", json={"halt": None}).json() == {
            "halt": None,
            "clear_command": "",
            "timeout_s": 60.0,
        }
        health = http.get("/health").json()
        assert health["halted"] is None and health["lost_contact"] is None

        http.post("/contact", json={"halt": "door open"})

        assert http.get("/health").json()["halted"] == linked_reason("door open")
        refused = http.post("/devices/tip/commands/move", json={"kwargs": {}})
        assert refused.status_code == 409  # whoever calls, the App Server or not
    assert TestClient(app).post("/contact", json={}).status_code == 401


def test_the_route_tells_paired_computers_apart(tmp_path):
    tokens = PairedTokens(tmp_path / "paired.json")
    _, sem = tokens.add("sem-pc")
    _, laptop = tokens.add("laptop")
    app = build_device_app(
        [Probe("tip").connect()], DeviceAuth("install", Pairing(tokens))
    )

    def call(token, halt):
        headers = {"Authorization": f"Bearer {token}"}
        return http.post("/contact", json={"halt": halt}, headers=headers)

    with TestClient(app) as http:
        call(sem, "door open")
        call(laptop, None)
        call("install", None)  # this computer's own token is a caller of its own
        assert app.state.contact.halted == linked_reason("door open", "sem-pc")

        call(sem, None)
        assert app.state.contact.halted is None


# -- the App Server's side -----------------------------------------------------------


class _Server:
    """A Device Server's /contact and /health, without the network."""

    def __init__(self, halt=None, health=None):
        self.halt, self.sent = halt, []
        self._health = {"halted": None} if health is None else health

    def health(self):
        return self._health

    def request(self, method, path, timeout, json=None):
        assert (method, path) == ("POST", "contact")
        self.sent.append(json["halt"])
        return {"halt": self.halt, "clear_command": "tip.clear" if self.halt else ""}


def test_the_link_sends_this_instruments_halt():
    halt, server = SafetyHalt(), _Server()
    link = HaltLink(server, halt, "pc:8765")
    halt.set("door open")

    link.contact()

    assert server.sent == ["door open"]
    assert link.taken is None


def test_the_link_takes_on_the_device_servers_halt_and_lifts_it():
    halt, server = SafetyHalt(), _Server(halt="tip crash")
    link = HaltLink(server, halt, "pc:8765")

    link.contact()

    assert halt.reason == "tip crash (on the Device Server at pc:8765)"
    assert halt.clear_command == "tip.clear"

    link.contact()
    assert server.sent == [None, None]  # never sent back as this instrument's own

    server.halt = None
    link.contact()
    assert halt.reason is None


def test_clearing_a_halt_set_here_leaves_a_halted_callers_halt_at_once():
    contact = Contact(_probes(tip=False).values())
    contact.halt.set("tip crash", "tip.clear")
    answer = contact.heard("door open", "c1", "sem-pc")
    assert contact.halted == "tip crash"
    assert (answer["halt"], answer["clear_command"]) == ("tip crash", "tip.clear")

    contact.halt.clear()  # no call from the App Server in between

    assert contact.halted == linked_reason("door open", "sem-pc")
    assert contact.own_halt is None
    assert contact.heard(None, "c1", "sem-pc")["halt"] is None
    assert contact.halted is None


def test_a_halt_set_here_is_its_own_whatever_its_text():
    contact = Contact(_probes(tip=False).values())
    contact.heard("door open", "c1")
    contact.halt.set(linked_reason("door open"), "tip.clear")  # the same words

    assert contact.own_halt == linked_reason("door open")
    contact.heard(None, "c1")
    assert contact.halted == linked_reason(
        "door open"
    )  # only clearing it here lifts it


def test_clearing_this_instruments_halt_leaves_the_device_servers_at_once():
    halt, server = SafetyHalt(), _Server(halt="tip crash")
    link = HaltLink(server, halt, "pc:8765")
    halt.set("door open")
    link.contact()
    assert halt.reason == "door open"

    halt.clear()  # no call to the Device Server in between

    assert halt.reason == "tip crash (on the Device Server at pc:8765)"
    assert halt.clear_command == "tip.clear"
    link.contact()
    assert server.sent == ["door open", None]


def test_this_instruments_halt_is_its_own_whatever_its_text():
    halt, server = SafetyHalt(), _Server(halt="tip crash")
    link = HaltLink(server, halt, "pc:8765")
    link.contact()
    halt.set(link.taken)  # set here, in the same words

    link.contact()

    assert server.sent == [None, link.taken]


def test_the_link_leaves_this_instruments_own_halt_alone():
    halt, server = SafetyHalt(), _Server(halt="tip crash")
    link = HaltLink(server, halt, "pc:8765")
    halt.set("door open")

    link.contact()
    server.halt = None
    link.contact()

    assert halt.reason == "door open"


def test_a_halt_taken_on_stands_when_the_link_closes():
    halt, server = SafetyHalt(), _Server(halt="tip crash")
    link = HaltLink(server, halt, "pc:8765")
    link.contact()

    link.close()

    assert halt.reason is not None


def test_no_link_without_a_microscope():
    assert link_halt(_Server(), None, "pc:8765") is None


def test_an_older_device_server_is_linked_once_it_is_updated(caplog):
    old = _Server(health={"ok": True})
    link = HaltLink(old, SafetyHalt(), "pc:8765", every=0.02, recheck=0.02)

    assert link.check() is False
    assert "too old to link its Safety Halt" in caplog.text

    link.start()
    time.sleep(0.2)
    assert old.sent == []  # asked now and then, never called

    old._health = {"halted": None}  # fibsem updated on that computer
    assert _until(lambda: old.sent, 2)
    link.close()


def test_setting_a_halt_never_waits_for_a_device_server():
    class Slow(_Server):
        def request(self, *args, **kwargs):
            time.sleep(1.0)
            return super().request(*args, **kwargs)

    halt = SafetyHalt()
    link = HaltLink(Slow(), halt, "pc:8765").start()
    time.sleep(0.1)  # its first call is under way

    started = time.monotonic()
    halt.set("door open")

    assert time.monotonic() - started < 0.2
    link.close()


# -- both, over the network ------------------------------------------------------------


@pytest.fixture
def linked():
    """A Demo beam served by a Device Server, and a microscope using it."""
    devices = demo_devices()
    server = DeviceServer(devices).start()
    microscope = DemoMicroscope.__new__(DemoMicroscope)
    entry = DeviceEntry.from_dict(
        {
            "name": "electron",
            "driver": "remote",
            "address": "127.0.0.1",
            "port": server.port,
        }
    )
    resolved = resolve_device_entries([], {"electron": entry}, "Demo")
    context_cleanups = []
    built = build_device_entries(resolved, microscope, cleanups=context_cleanups)
    yield microscope.resources.safety_halt, server
    for cleanup in context_cleanups:
        cleanup()
    for client in {device.client for device in built.values()}:
        client.close()
    server.stop()


def test_a_halt_on_the_microscope_reaches_the_device_server_at_once(linked):
    halt, server = linked
    assert _until(lambda: server.contact._last is not None)

    halt.set("door open")  # sent at once, not at the next call two seconds on

    assert _until(lambda: server.contact.halted is not None, 1.0)
    assert server.contact.halted == linked_reason("door open")
    halt.clear()
    assert _until(lambda: server.contact.halted is None, 1.0)


def test_a_halt_on_the_device_server_halts_the_microscope(linked):
    halt, server = linked
    assert _until(lambda: server.contact._last is not None)

    server.contact.halt.set("tip crash")

    assert _until(lambda: halt.reason is not None)
    assert "tip crash (on the Device Server at 127.0.0.1" in halt.reason
    server.contact.halt.clear()
    assert _until(lambda: halt.reason is None)
