"""The gateway's app: starting and stopping its process without a window, a
window a desktop launch claims, the refusals, and the history, with stand-in
apps (tests/gateway/sleeper.py) in real child processes."""

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from fibsem.gateway.gateway import (
    OFF,
    RUNNING,
    Gateway,
    GatewayRefused,
    RecentExperiment,
)
from fibsem.tools.apps import App
from tests.waiting import wait_for

ROOT = Path(__file__).resolve().parents[2]


def _app(serve):
    return App(
        name="Stand-in",
        app_id="test.StandIn",
        command="stand-in",
        target="tests.gateway.sleeper:serve",
        icon=ROOT / "fibsem" / "ui" / "icons" / "fibsemos.svg",
        serve=f"tests.gateway.sleeper:{serve}" if serve else None,
    )


@pytest.fixture(autouse=True)
def _importable(monkeypatch):
    # The child imports the stand-ins from this checkout.
    monkeypatch.setenv(
        "PYTHONPATH", os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")])
    )


CONFIGURATIONS = [
    {"name": "arctis", "path": "/cfg/arctis.yaml", "default": True},
    {"name": "hydra", "path": "/cfg/hydra.yaml", "default": False},
]


class Fakes:
    def __init__(self):
        self.found = None
        self.running = False


@pytest.fixture
def fakes():
    return Fakes()


def _gateway(tmp_path, fakes, serve="serve", stop_wait_s=20.0, connection=None):
    registry = {"stand-in": _app(serve), "window-only": _app(None)}
    return Gateway(
        connection=connection,
        home=tmp_path,
        app_registry=lambda: registry,
        last=lambda: "/experiments/grid3",
        recent=lambda: [RecentExperiment("grid3", "/experiments/grid3", "AutoLamella")],
        new_folder=lambda: "/experiments",
        discovery=lambda: fakes.found,
        running=lambda url: fakes.running,
        configurations=lambda: CONFIGURATIONS,
        stop_wait_s=stop_wait_s,
    )


def _log(state):
    return Path(state.last_exit.log).read_text()


def _headless(gateway, who="operator", via="page", **kwargs):
    return gateway.start_app(who, via, app="stand-in", window=False, **kwargs)


def _experiment(tmp_path, name="exp-1"):
    folder = tmp_path / name
    folder.mkdir()
    (folder / "experiment.yaml").write_text(f"name: {name}\n")
    return str(folder)


def test_without_a_window_it_runs_the_apps_serve_and_stops_it_cleanly(tmp_path, fakes):
    gateway = _gateway(tmp_path, fakes)
    exp = _experiment(tmp_path)
    state = _headless(gateway, experiment=exp)
    assert (state.mode, state.window) == (RUNNING, False)
    assert (state.app, state.experiment) == ("stand-in", exp)
    assert state.who == "operator" and state.pid
    state = gateway.stop("mac-mini", "hub")
    assert state.mode == OFF
    assert state.last_exit.code == 0 and not state.last_exit.killed
    assert f"serving {exp} --no-connect" in _log(state), "the operator connects"
    switches = gateway.history().switches
    assert [(s.to_mode, s.who, s.result, s.window) for s in switches] == [
        (OFF, "mac-mini", "stopped", False),
        (RUNNING, "operator", "started", False),
    ]


def test_a_new_experiment_is_made_with_create(tmp_path, fakes):
    gateway = _gateway(tmp_path, fakes)
    new = str(tmp_path / "grid-4")
    _headless(gateway, experiment=new, create=True)
    assert f"serving {new} --create --no-connect" in _log(
        gateway.stop("operator", "page")
    )


@pytest.mark.parametrize(
    "folder, create, error",
    [
        ("exp-1", True, "exists"),
        ("missing/grid-4", True, "no_parent"),
        ("loose", False, "no_experiment"),
        (None, True, "no_folder"),
    ],
)
def test_an_experiment_the_app_could_not_open_is_refused(
    tmp_path, fakes, folder, create, error
):
    _experiment(tmp_path)
    (tmp_path / "loose").mkdir()
    gateway = _gateway(tmp_path, fakes)
    with pytest.raises(GatewayRefused) as refused:
        _headless(
            gateway,
            experiment=str(tmp_path / folder) if folder else None,
            create=create,
        )
    assert refused.value.error_type == error
    assert gateway.state().mode == OFF


def test_the_gateways_connection_flags_connect_as_it_starts(tmp_path, fakes):
    gateway = _gateway(tmp_path, fakes, connection=["--manufacturer", "Demo"])
    assert gateway.state().connection == ["--manufacturer", "Demo"]
    _headless(gateway, last=True)
    assert "serving --last --manufacturer Demo\n" in _log(
        gateway.stop("operator", "page")
    )


def test_the_state_lists_recent_experiments_and_where_new_ones_go(tmp_path, fakes):
    state = _gateway(tmp_path, fakes).state()
    assert [(r.name, r.folder) for r in state.recent_experiments] == [
        ("grid3", "/experiments/grid3")
    ]
    assert state.experiments_folder == "/experiments"


def test_the_state_says_this_computers_offset_from_utc(tmp_path, fakes):
    # A page in another time zone stamps a new experiment's name with it.
    from datetime import datetime

    offset = datetime.now().astimezone().utcoffset()
    assert _gateway(tmp_path, fakes).state().utc_offset_min == round(
        offset.total_seconds() / 60
    )


def test_the_state_gives_the_running_apps_address(tmp_path, fakes):
    gateway = _gateway(tmp_path, fakes)
    assert gateway.state().app_url is None
    fakes.found = {"url": "http://127.0.0.1:8123", "pid": 4321}
    assert gateway.state().app_url == "http://127.0.0.1:8123"


def test_the_state_lists_the_saved_configurations(tmp_path, fakes):
    listed = _gateway(tmp_path, fakes).state().configurations
    assert [(c.name, c.default) for c in listed] == [("arctis", True), ("hydra", False)]


@pytest.mark.parametrize(
    "configuration, flags",
    [
        (None, "--manufacturer Demo --config /cfg/arctis.yaml"),
        ("hydra", "--manufacturer Demo --config /cfg/hydra.yaml"),
    ],
)
def test_a_start_can_connect_a_saved_configuration(
    tmp_path, fakes, configuration, flags
):
    # The gateway's own flags stay: a Demo gateway keeps the Demo driver.
    gateway = _gateway(tmp_path, fakes, connection=["--manufacturer", "Demo"])
    _headless(gateway, last=True, connect=True, configuration=configuration)
    assert f"serving --last {flags}\n" in _log(gateway.stop("operator", "page"))


@pytest.mark.parametrize(
    "own", [["--config", "/cfg/old.yaml"], ["--config=/cfg/old.yaml"]]
)
def test_a_chosen_configuration_replaces_the_gateways_own(tmp_path, fakes, own):
    connection = [*own, "--manufacturer", "Demo"]
    gateway = _gateway(tmp_path, fakes, connection=connection)
    _headless(gateway, last=True, connect=True, configuration="hydra")
    log = _log(gateway.stop("operator", "page"))
    assert "serving --last --manufacturer Demo --config /cfg/hydra.yaml\n" in log


def test_a_start_can_leave_the_microscope_unconnected(tmp_path, fakes):
    gateway = _gateway(tmp_path, fakes, connection=["--manufacturer", "Demo"])
    _headless(gateway, last=True, connect=False)
    assert "serving --last --no-connect\n" in _log(gateway.stop("operator", "page"))


def test_an_unknown_configuration_refuses_the_start(tmp_path, fakes):
    gateway = _gateway(tmp_path, fakes)
    with pytest.raises(GatewayRefused) as refused:
        _headless(gateway, connect=True, configuration="krios")
    assert refused.value.error_type == "unknown_configuration"
    assert gateway.state().mode == OFF


def test_last_runs_the_most_recent_experiment(tmp_path, fakes):
    gateway = _gateway(tmp_path, fakes)
    assert _headless(gateway, last=True).experiment == "last"
    assert "serving --last" in _log(gateway.stop("operator", "page"))


def test_the_state_names_the_last_experiment(tmp_path, fakes):
    assert _gateway(tmp_path, fakes).state().last_experiment == "/experiments/grid3"


def test_an_app_that_wont_stop_is_killed(tmp_path, fakes):
    gateway = _gateway(tmp_path, fakes, serve="stubborn", stop_wait_s=1.0)
    _headless(gateway, last=True)
    assert gateway.stop("operator", "page").last_exit.killed


def test_a_running_workflow_refuses_a_stop_unless_forced(tmp_path, fakes):
    gateway = _gateway(tmp_path, fakes)
    state = _headless(gateway, last=True)
    fakes.found = {"pid": state.pid, "url": "http://127.0.0.1:8001"}
    fakes.running = True
    with pytest.raises(GatewayRefused) as refused:
        gateway.stop("mac-mini", "hub")
    assert refused.value.error_type == "run_in_progress"
    assert gateway.state().mode == RUNNING
    assert gateway.history().switches[0].result.startswith("refused")
    assert gateway.stop("operator", "page", force=True).mode == OFF


def test_milling_by_hand_refuses_a_stop_and_says_what_runs(tmp_path, fakes):
    gateway = _gateway(tmp_path, fakes)
    state = _headless(gateway, last=True)
    fakes.found = {"pid": state.pid, "url": "http://127.0.0.1:8001"}
    fakes.running = "Milling: rough cut is in progress"
    with pytest.raises(GatewayRefused) as refused:
        gateway.stop("operator", "quit")
    assert refused.value.error_type == "run_in_progress"
    assert "rough cut is in progress" in str(refused.value)
    assert gateway.stop("operator", "page", force=True).mode == OFF


@pytest.mark.parametrize(
    "status, busy",
    [
        ({"workflow": {"running": True}}, "A workflow is running"),
        (
            {"workflow": {}, "progress": {"label": "Milling: rough cut"}},
            "Milling: rough cut is in progress",
        ),
        (
            {"workflow": {}, "progress": {"label": "Milling", "outcome": True}},
            None,
        ),
        (
            {"workflow": {}, "in_control": {"by": "agent", "action": "beam_acquire"}},
            "The agent is beam_acquire",
        ),
        ({"workflow": {"running": False}}, None),
    ],
)
def test_what_counts_as_busy(monkeypatch, status, busy):
    from fibsem.gateway import gateway as module

    monkeypatch.setattr(
        "fibsem.gateway.host.call_host", lambda url, method, path, timeout: status
    )
    assert module.workflow_running("http://x") == busy


def test_a_host_it_didnt_start_blocks_a_start(tmp_path, fakes):
    gateway = _gateway(tmp_path, fakes)
    fakes.found = {"pid": 424242, "url": "http://127.0.0.1:8001"}
    assert gateway.state().other_host.pid == 424242
    with pytest.raises(GatewayRefused) as refused:
        _headless(gateway, last=True)
    assert refused.value.error_type == "held"
    assert gateway.state().mode == OFF


def test_a_refused_restart_leaves_the_running_app_up(tmp_path, fakes):
    """The checks come before the stop (L1); a restart says it stopped."""
    gateway = _gateway(tmp_path, fakes)
    _headless(gateway, last=True)
    fakes.found = {"pid": 424242, "url": "http://127.0.0.1:8001"}
    with pytest.raises(GatewayRefused) as refused:
        _headless(gateway, last=True)
    assert refused.value.error_type == "held"
    assert gateway.state().mode == RUNNING
    fakes.found = None
    _headless(gateway, last=True)
    results = [switch.result for switch in gateway.history().switches]
    assert "stopped" in results
    assert gateway.stop("operator", "page").mode == OFF


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"app": "nope"}, "bad_app"),
        ({"app": "window-only", "window": False}, "no_headless"),
    ],
)
def test_bad_starts_are_refused(tmp_path, fakes, kwargs, error):
    with pytest.raises(GatewayRefused) as refused:
        _gateway(tmp_path, fakes).start_app("operator", "page", **kwargs)
    assert refused.value.error_type == error


def test_an_app_that_ends_on_its_own_goes_back_to_off(tmp_path, fakes):
    gateway = _gateway(tmp_path, fakes, serve="quits")
    _headless(gateway, last=True)
    assert wait_for(
        lambda: (gateway.poll(), gateway.state().mode)[1] == OFF, timeout=20
    )
    assert gateway.state().last_exit.code == 3
    assert gateway.history().switches[0].result == "exited (3)"


def test_a_claimed_window_is_closed_only_by_the_operator(tmp_path, fakes):
    gateway = _gateway(tmp_path, fakes)
    window = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        state = gateway.claim(window.pid, "stand-in", "operator", "desktop launch")
        assert (state.mode, state.window, state.pid) == (RUNNING, True, window.pid)
        fakes.found = {"pid": window.pid, "url": "http://127.0.0.1:8001"}
        assert gateway.state().other_host is None  # its own App Server
        for act in (
            lambda: gateway.stop("mac-mini", "hub", force=True),
            lambda: _headless(gateway, "mac-mini", "hub", last=True),
        ):
            with pytest.raises(GatewayRefused) as refused:
                act()
            assert refused.value.error_type == "window_open"
        with pytest.raises(GatewayRefused):
            gateway.claim(os.getpid(), "stand-in", "operator", "desktop launch")
    finally:
        window.kill()
        window.wait()
    fakes.found = None
    assert wait_for(
        lambda: (gateway.poll(), gateway.state().mode)[1] == OFF, timeout=20
    )
    assert gateway.history().switches[0].result == "closed"


@pytest.mark.skipif(
    sys.platform == "win32", reason="a shell script stands in for python"
)
def test_with_the_window_it_opens_the_apps_desktop_launch(tmp_path, fakes):
    seen = tmp_path / "seen"
    fake_python = tmp_path / "python"
    fake_python.write_text(f'#!/bin/sh\necho "$@ $FIBSEM_GATEWAY" > {seen}\nsleep 60\n')
    fake_python.chmod(0o755)
    gateway = _gateway(tmp_path, fakes, connection=["--manufacturer", "Demo"])
    gateway._python = str(fake_python)
    state = gateway.start_app("operator", "tray", app="stand-in", last=True)
    try:
        assert (state.mode, state.window) == (RUNNING, True)
        # The shell creates the file before it writes the line.
        assert wait_for(lambda: seen.exists() and seen.read_text().strip(), timeout=20)
        assert seen.read_text().split() == [
            "-m",
            "fibsem.tools.desktop_launch",
            "stand-in",
            "--last",
            "--manufacturer",
            "Demo",
            "--host",
            "1",
        ]
    finally:
        os.kill(state.pid, 9)
        wait_for(lambda: (gateway.poll(), gateway.state().mode)[1] == OFF, timeout=20)


def test_the_state_names_newer_code(tmp_path, fakes):
    from fibsem.update_check import Newer

    gateway = Gateway(home=tmp_path, newer=lambda: Newer(behind=3))
    assert gateway.state().newer is None, "nothing known before a check"
    gateway.check_newer()
    assert gateway.state().newer == Newer(behind=3)


def test_a_failed_update_check_shows_nothing(tmp_path):
    def offline():
        raise OSError("offline")

    gateway = Gateway(home=tmp_path, newer=offline)
    gateway.check_newer()
    assert gateway.state().newer is None


WINDOW = """
import os, sys, time
ask = sys.argv[1] + "/gateway-close-%d" % os.getpid()
while not os.path.exists(ask):
    time.sleep(0.05)
"""


def test_the_operator_closes_a_window_as_its_close_button_does(tmp_path, fakes):
    gateway = _gateway(tmp_path, fakes)
    window = subprocess.Popen([sys.executable, "-c", WINDOW, str(tmp_path)])
    # Reaped as it ends, as a window the gateway didn't start is.
    reaper = threading.Thread(target=window.wait)
    reaper.start()
    try:
        gateway.claim(window.pid, "stand-in", "operator", "desktop launch")
        state = gateway.stop("operator", "page", window=True)
    finally:
        window.kill()
        reaper.join()
    assert state.mode == OFF
    assert window.returncode == 0, "it closed itself"
    assert not list(tmp_path.glob("gateway-close-*"))
    assert gateway.history().switches[0].result == "stopped"


def test_a_window_that_doesnt_close_is_left_to_answer_at_the_pc(tmp_path, fakes):
    gateway = _gateway(tmp_path, fakes, stop_wait_s=0.5)
    window = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        gateway.claim(window.pid, "stand-in", "operator", "desktop launch")
        with pytest.raises(GatewayRefused) as refused:
            gateway.stop("operator", "page", window=True)
        assert refused.value.error_type == "window_didnt_close"
        assert window.poll() is None, "never killed"
        assert gateway.state().mode == RUNNING
        assert not list(tmp_path.glob("gateway-close-*"))
    finally:
        window.kill()
        window.wait()


def test_a_restart_reads_as_starting_from_start_to_end(tmp_path, fakes, monkeypatch):
    """Between the old app's end and the new one's start the mode is off, and
    it still reads as a switch: nothing offers a Start then."""
    gateway = _gateway(tmp_path, fakes)
    _headless(gateway)
    seen = []
    start = gateway._start

    def watched(*args, **kwargs):
        state = gateway.state()
        seen.append((state.mode, state.switching, state.switch))
        return start(*args, **kwargs)

    monkeypatch.setattr(gateway, "_start", watched)
    state = _headless(gateway)
    assert seen == [(OFF, True, "starting")]
    assert (state.mode, state.switching, state.switch) == (RUNNING, False, None)
    gateway.stop("operator", "page")


def test_a_stop_reads_as_stopping(tmp_path, fakes):
    gateway = _gateway(tmp_path, fakes)
    _headless(gateway)
    seen = []
    gateway.before_stop.append(
        lambda: seen.append((gateway.state().switching, gateway.state().switch))
    )
    state = gateway.stop("operator", "page")
    assert seen == [(True, "stopping")]
    assert (state.mode, state.switching, state.switch) == (OFF, False, None)


def test_a_recent_experiment_is_read_again_only_when_its_file_changes(
    tmp_path, monkeypatch
):
    import fibsem.config as config
    from fibsem.gateway import gateway as module

    yaml_path = tmp_path / "grid3" / "experiment.yaml"
    yaml_path.parent.mkdir()
    yaml_path.write_text("name: grid3\n")
    gone = str(tmp_path / "gone" / "experiment.yaml")
    monkeypatch.setattr(
        config, "recent_experiment_paths", lambda: [str(yaml_path), gone]
    )
    read = []
    peek = config.peek_experiment
    monkeypatch.setattr(config, "peek_experiment", lambda p: read.append(p) or peek(p))
    monkeypatch.setattr(module, "_recent_kept", {})

    first = module.recent_experiments()
    module.recent_experiments()
    assert [(r.name, r.folder) for r in first] == [("grid3", str(yaml_path.parent))]
    assert read == [str(yaml_path)]

    yaml_path.write_text("name: grid3-renamed\n")
    os.utime(yaml_path, ns=(time.time_ns(), time.time_ns() + 10**9))
    assert module.recent_experiments()[0].name == "grid3-renamed"
    assert len(read) == 2


def test_the_page_gets_the_facts_last_read_and_never_reads_the_drive(tmp_path):
    reads = []
    recent = [RecentExperiment("grid3", "/experiments/grid3", "AutoLamella")]

    def slow_recent():
        reads.append("recent")
        if len(reads) > 1:
            raise OSError("the drive went away")
        return recent

    gateway = Gateway(
        home=tmp_path,
        app_registry=lambda: {},
        last=lambda: None,
        recent=slow_recent,
        new_folder=lambda: "/experiments",
        configurations=lambda: [],
        discovery=lambda: None,
    )
    assert gateway.state().recent_experiments == recent
    gateway.state()
    assert reads == ["recent"]
    # a read that fails keeps the last value
    gateway.refresh_facts()
    assert reads == ["recent", "recent"]
    assert gateway.state().recent_experiments == recent


def test_the_history_reads_only_its_last_lines(tmp_path):
    from fibsem.gateway.gateway import _tail

    path = tmp_path / "history.jsonl"
    path.write_text("".join(f'{{"n": {i}}}\n' for i in range(5000)))
    assert _tail(path, 3) == ['{"n": 4997}', '{"n": 4998}', '{"n": 4999}']
    path.write_text("a\nb\n")
    assert _tail(path, 50) == ["a", "b"]
    path.write_text("x" * 100_000 + "\nlast\n")
    assert _tail(path, 2) == ["x" * 100_000, "last"]


def test_the_history_pages_back_through_older_starts(tmp_path, fakes):
    gateway = _gateway(tmp_path, fakes)
    lines = [
        {
            "at": float(i),
            "to_mode": "running",
            "from_mode": "off",
            "who": "operator",
            "via": "page",
            "result": "started",
        }
        for i in range(120)
    ]
    gateway.history_file.write_text("".join(json.dumps(line) + "\n" for line in lines))
    first = gateway.history()
    assert len(first.switches) == 50 and first.more
    assert first.switches[0].at == 119.0
    older = gateway.history(100)
    assert len(older.switches) == 100 and older.more
    every = gateway.history(500)
    assert len(every.switches) == 120 and not every.more
    assert every.switches[-1].at == 0.0


def _reap(gateway):
    # The first gateway's child: reaped here, as its real parent would be gone.
    proc = gateway._proc
    threading.Thread(target=proc.wait, daemon=True).start()


def test_a_new_gateway_takes_back_the_app_and_stops_it(tmp_path, fakes):
    first = _gateway(tmp_path, fakes)
    exp = _experiment(tmp_path)
    started = _headless(first, experiment=exp)
    _reap(first)
    first.close()
    fakes.found = {"pid": started.pid, "url": "http://127.0.0.1:8001"}
    again = _gateway(tmp_path, fakes)
    state = again.adopt()
    assert (state.mode, state.app, state.pid) == (RUNNING, "stand-in", started.pid)
    assert (state.experiment, state.who) == (exp, "operator")
    assert state.other_host is None
    assert again.history().switches[0].result == "taken back"
    fakes.found = None
    state = again.stop("operator", "page")
    assert state.mode == OFF and not state.last_exit.killed
    assert not again.run_file.exists()
    assert wait_for(
        lambda: f"serving {exp}" in Path(state.last_exit.log).read_text(), timeout=20
    )


def test_a_taken_back_app_that_wont_stop_is_killed(tmp_path, fakes):
    first = _gateway(tmp_path, fakes, serve="stubborn")
    started = _headless(first, last=True)
    _reap(first)
    again = _gateway(tmp_path, fakes, stop_wait_s=1.0)
    assert again.adopt().pid == started.pid
    assert again.stop("operator", "page").last_exit.killed
    assert wait_for(lambda: first._proc.poll() is not None, timeout=20)


def test_a_claimed_window_is_taken_back(tmp_path, fakes):
    window = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        _gateway(tmp_path, fakes).claim(
            window.pid, "stand-in", "operator", "desktop launch"
        )
        state = _gateway(tmp_path, fakes).adopt()
        assert (state.mode, state.window, state.pid) == (RUNNING, True, window.pid)
    finally:
        window.kill()
        window.wait()


@pytest.mark.parametrize("held_by_another", [False, True])
def test_nothing_is_taken_back_when_the_app_is_gone(tmp_path, fakes, held_by_another):
    first = _gateway(tmp_path, fakes)
    started = _headless(first, last=True)
    if held_by_another:
        fakes.found = {"pid": 424242, "url": "http://127.0.0.1:8001"}
    else:
        first._proc.kill()
        first._proc.wait()
    again = _gateway(tmp_path, fakes)
    assert again.adopt().mode == OFF
    assert not again.run_file.exists()
    if held_by_another:
        first.stop("operator", "page")
    assert started.pid


def _other_gateway(tmp_path, fakes):
    """A gateway with an app for an instrument that isn't a FIB-SEM: no
    experiment, no microscope connection, no window, two settings of its own."""
    from dataclasses import replace

    from fibsem.tools.apps import AppSetting

    other = replace(
        _app("serve"),
        name="Other",
        opens_experiments=False,
        connects_microscope=False,
        has_window=False,
        settings=(
            AppSetting("url", "Its server", "http://127.0.0.1:9000"),
            AppSetting("work-dir", "Work folder"),
        ),
    )
    registry = {"other": other}
    return Gateway(
        home=tmp_path,
        app_registry=lambda: registry,
        last=lambda: "/experiments/grid3",
        recent=lambda: [],
        new_folder=lambda: "/experiments",
        discovery=lambda: fakes.found,
        running=lambda url: fakes.running,
        configurations=lambda: CONFIGURATIONS,
    )


def test_an_app_is_passed_only_what_it_takes_and_its_own_settings(tmp_path, fakes):
    gateway = _other_gateway(tmp_path, fakes)
    apps = gateway.state().apps
    assert [
        (a.has_window, a.opens_experiments, a.connects_microscope) for a in apps
    ] == [(False, False, False)]
    assert [s["name"] for s in apps[0].settings] == ["url", "work-dir"]
    # With its window asked for: it has none, so it runs headless.
    state = gateway.start_app(
        "operator",
        "page",
        app="other",
        window=True,
        last=True,
        connect=True,
        settings={"work-dir": "/tmp/w"},
    )
    assert state.window is False
    log = _log(gateway.stop("operator", "page"))
    assert "serving --url http://127.0.0.1:9000 --work-dir /tmp/w" in log
    assert "--last" not in log and "--no-connect" not in log and "--config" not in log


def test_a_setting_an_app_doesnt_take_is_refused(tmp_path, fakes):
    gateway = _other_gateway(tmp_path, fakes)
    with pytest.raises(GatewayRefused) as refused:
        gateway.start_app("operator", "page", app="other", settings={"port": "1"})
    assert refused.value.error_type == "bad_setting"
    assert "takes no setting port" in str(refused.value)


def test_what_the_gateway_notices_itself_is_an_event_in_its_history(tmp_path, fakes):
    gateway = _gateway(tmp_path, fakes)
    gateway.record_event("The Device Server at 127.0.0.1:8765 is up")
    (line,) = gateway.history().switches
    assert line.kind == "event" and line.who == "gateway"
    assert line.result == "The Device Server at 127.0.0.1:8765 is up"
