import gc
import logging
import os
import sys
import tempfile
import time

import pytest

from tests.fixtures.microscopes import demo_microscope

# The Demo microscope and the simulated fluorescence microscope sleep to emulate
# real hardware timing, which otherwise makes the suite spend most of its
# wall-clock asleep. Skip those simulated delays for the whole test run; real
# drivers override the methods and are unaffected (see fibsem._timing.sim_sleep).
# Use FIBSEM_SIM_NO_DELAY=0 to run with the delays enabled.
os.environ.setdefault("FIBSEM_SIM_NO_DELAY", "1")

# A state root of the run's own, so no test writes to ~/.fibsem. Its config folder
# exists already, so the first-start move never takes a checkout's files.
if "FIBSEM_HOME" not in os.environ:
    os.environ["FIBSEM_HOME"] = tempfile.mkdtemp(prefix="fibsem-home-")
    os.makedirs(os.path.join(os.environ["FIBSEM_HOME"], "config"))
# The agent's sessions too, which otherwise stay in ~/.fibsem.
os.environ.setdefault(
    "FIBSEM_AGENT_SESSIONS",
    os.path.join(os.environ["FIBSEM_HOME"], "agent", "sessions"),
)

# The Demo microscope on the default configuration, one per test module. A file
# that needs another declares its own (tests/fixtures/microscopes.py).
microscope = demo_microscope()


# Kinds tests make up to exercise the buffer itself; any other kind written
# must be registered in fibsem.workflows.events.kinds.
_MADE_UP_KINDS = frozenset(
    {"t", "x", "tick", "thing", "news", "unmarked", "inside", "outside"}
    | {"in the first", "in the second", "before any experiment"}
    | {"by_the_task", "by_the_agent"}
)


# A test not marked `slow` fails when its body takes longer than this. Slow tests
# run once per pull request in their own job; one that is not marked lands on both
# build legs, and the suite slows a little with every such test. It catches tests
# that wait out a timeout or simulate far more than they check. 0 turns it off,
# as CI does on Windows: a slow Windows runner takes ordinary tests over any
# fixed budget on load alone, and Linux already holds every test to it.
TIME_BUDGET_S = float(os.environ.get("FIBSEM_TEST_TIME_BUDGET_S", "30"))


# "i/n" runs the i-th of n parts of the suite, so one job can be spread over n
# runners. Files go to parts in turn, sorted, so a test's part depends only on
# the file list and a failure reproduces with the same FIBSEM_TEST_SHARD.
TEST_SHARD = os.environ.get("FIBSEM_TEST_SHARD", "")


def pytest_collection_modifyitems(config, items):
    if not TEST_SHARD:
        return
    part, parts = (int(n) for n in TEST_SHARD.split("/"))
    files = sorted({item.nodeid.split("::")[0] for item in items})
    mine = set(files[part - 1 :: parts])
    kept = [item for item in items if item.nodeid.split("::")[0] in mine]
    config.hook.pytest_deselected(
        items=[item for item in items if item.nodeid.split("::")[0] not in mine]
    )
    items[:] = kept


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    start = time.perf_counter()
    result = yield
    took = time.perf_counter() - start
    if 0 < TIME_BUDGET_S < took and item.get_closest_marker("slow") is None:
        pytest.fail(
            f"took {took:.1f} s, over the {TIME_BUDGET_S:.0f} s budget for a test "
            "not marked slow: make it faster, or mark it @pytest.mark.slow"
        )
    return result


@pytest.fixture(autouse=True)
def _every_event_kind_is_registered(monkeypatch):
    """Fail a test that writes an event of a kind nobody registered, or a
    typed kind's payload with a field its type does not name."""
    from fibsem.workflows.events import EventBuffer
    from fibsem.workflows.events.kinds import KINDS
    from fibsem.workflows.events.payloads import unknown_fields

    unregistered = []
    untyped = set()
    append = EventBuffer.append

    def checked(self, kind, payload, actor=None, envelope=None):
        if kind not in KINDS and kind not in _MADE_UP_KINDS:
            unregistered.append(kind)
        untyped.update(f"{kind}.{name}" for name in unknown_fields(kind, payload))
        return append(self, kind, payload, actor, envelope)

    monkeypatch.setattr(EventBuffer, "append", checked)
    yield
    assert not unregistered, (
        f"events of unregistered kinds {sorted(set(unregistered))}: add them to "
        "fibsem/workflows/events/kinds.py"
    )
    assert not untyped, (
        f"payload fields no type names {sorted(untyped)}: add them to "
        "fibsem/workflows/events/payloads.py"
    )


@pytest.fixture(autouse=True)
def _isolate_sample_holder_config(tmp_path_factory, monkeypatch):
    """Point every test at a private copy of the shipped sample holder config.

    ``fibsem/config/sample-holder.yaml`` is the operator's calibration, written by
    the calibration wizard and ignored by git. Reading it in tests would make the
    suite depend on whichever holder was last calibrated on this machine, and the
    holder widget's auto-save would overwrite that calibration with test data --
    which it did, before this fixture existed. Both readers resolve the path at
    call time, so patching the two module attributes is enough.
    """
    import fibsem.config as cfg
    import fibsem.services.sample_handling as stage_module
    from fibsem.structures.settings import default_sample_holder

    # Its own directory, not the test's tmp_path: tests assert on that staying empty.
    holder_dir = tmp_path_factory.mktemp("sample-holder")
    path = holder_dir / "sample-holder.yaml"
    # Written from the code default rather than copied from a shipped file. The
    # pre-tilt here is irrelevant -- `_resolve_configured_holder` overwrites it from
    # the configuration -- but the field is required, so it has to be stated.
    default_sample_holder(pre_tilt=0.0).save(path)
    monkeypatch.setattr(cfg, "SAMPLE_HOLDER_CONFIGURATION_PATH", str(path))
    monkeypatch.setattr(stage_module, "SAMPLE_HOLDER_CONFIGURATION_PATH", str(path))
    # The file the occupancy lived in before the session state: imported from, so a
    # developer's real one must not be.
    occupancy = holder_dir / "sample-holder-occupancy.yaml"  # absent until written
    monkeypatch.setattr(cfg, "SAMPLE_HOLDER_OCCUPANCY_PATH", str(occupancy))


@pytest.fixture(autouse=True, scope="session")
def _isolate_user_configurations(tmp_path_factory):
    """Pin the default configuration to the copy of the shipped
    `microscope-configuration.yaml`.

    ``fibsem/config/user-configurations.yaml`` is the operator's list of
    configurations and which one is the default, ignored by git and read once at
    import. ``setup_session`` without a ``config_path`` connects with that default,
    so a developer who had switched it to ``sim-iflm-configuration`` saw 44 tests
    fail that pass on CI, where the file does not exist. Every reader looks the
    module attributes up at call time, so patching them is enough; they are set to
    what the module computes when the file is absent. The file path is pointed away
    too, so registering or choosing a configuration in a test never writes to it.

    Session-scoped, unlike the fixtures around it: module-scoped fixtures in
    tests/ui/ connect a microscope once per file, before any function-scoped
    fixture has run.
    """
    import fibsem.config as cfg

    default = cfg.home_configuration(cfg.MICROSCOPE_CONFIGURATION_PATH)
    configurations = {"default-configuration": {"path": default}}
    yaml_state = {"configurations": configurations, "default": "default-configuration"}
    # Absent until written, as in a fresh checkout.
    directory = tmp_path_factory.mktemp("user-configurations")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(cfg, "USER_CONFIGURATIONS_YAML", yaml_state)
        mp.setattr(cfg, "USER_CONFIGURATIONS", configurations)
        mp.setattr(cfg, "DEFAULT_CONFIGURATION_NAME", "default-configuration")
        mp.setattr(cfg, "DEFAULT_CONFIGURATION_PATH", default)
        mp.setattr(
            cfg, "USER_CONFIGURATIONS_PATH", str(directory / "user-configurations.yaml")
        )
        yield


@pytest.fixture(autouse=True, scope="session")
def _default_demo_images_noise():
    """A Demo whose `sim.sample` block is the shipped default's connects without it.

    Users get the synthetic grid; the tests run on the noise images, which are
    faster and hold no sample a test did not ask for. Tests reach the shipped
    `microscope-configuration.yaml` by many routes, copies included, so the block
    is recognised by its content when the Demo is built. A test that wants the
    scene sets the block after connecting, or connects with a configuration whose
    block says more.
    """
    import yaml

    import fibsem.config as cfg
    from fibsem.drivers.demo.microscope import DemoMicroscope

    with open(cfg.MICROSCOPE_CONFIGURATION_PATH) as f:
        shipped = yaml.safe_load(f)["sim"]["sample"]
    build = DemoMicroscope.__init__

    def build_without_the_shipped_scene(self, system_settings):
        if system_settings.sim.get("sample") == shipped:
            del system_settings.sim["sample"]
        build(self, system_settings)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(DemoMicroscope, "__init__", build_without_the_shipped_scene)
        yield


def _point_session_state_at(monkeypatch, directory):
    import fibsem.config as cfg
    import fibsem.session_state as session_state

    monkeypatch.setattr(session_state, "SESSION_STATE_DIRECTORY", str(directory))
    monkeypatch.setattr(
        cfg, "FM_RECENT_CHANNELS_PATH", str(directory / "fm-recent-channels.yaml")
    )
    # and the two files saved positions are imported from
    monkeypatch.setattr(cfg, "POSITION_PATH", str(directory / "saved-positions.yaml"))
    monkeypatch.setattr(cfg, "LEGACY_POSITIONS_PATH", str(directory / "positions.yaml"))


@pytest.fixture(autouse=True, scope="session")
def _isolate_session_state_for_module_fixtures(tmp_path_factory):
    """Session state written outside any test goes to one shared tmp directory.

    The per-test fixture below only starts with the test, so a module-scoped
    fixture that connects a microscope and builds an FM widget used to write to
    `fibsem/config/session/` -- it did, as `sim-iflm-configuration.yaml`, whenever
    that configuration was the default. This catches those writes; each test still
    gets its own directory.
    """
    with pytest.MonkeyPatch.context() as mp:
        _point_session_state_at(mp, tmp_path_factory.mktemp("session-state-shared"))
        yield


@pytest.fixture(autouse=True)
def _isolate_session_state(tmp_path_factory, monkeypatch):
    """Session state goes to a per-test directory, never to `fibsem/config/session/`.

    Any test that connects a microscope and builds an FM widget writes session
    state as the application would. Without this it lands in the checkout -- and in
    the next test's reads. The two files the FM state lived in before are pointed
    away too, and so are the saved-positions files, so nothing is imported from a
    developer's real ones.
    """
    _point_session_state_at(monkeypatch, tmp_path_factory.mktemp("session-state"))


@pytest.fixture(autouse=True)
def _isolate_plain_experiments(tmp_path_factory, monkeypatch):
    """A session's plain experiment (made when the agent is first let act with
    no experiment open) goes to a per-test directory, not the log folder."""
    import fibsem.applications.session as session

    monkeypatch.setattr(
        session, "SESSIONS_PATH", str(tmp_path_factory.mktemp("sessions"))
    )


@pytest.fixture(autouse=True)
def _restore_root_logger():
    """Adopting an experiment points the root logger at its logfile; close the
    handlers a test added and keep the ones it left. A handler the test replaced
    was closed then, and put back it would reopen its file on the next record."""
    root = logging.getLogger()
    saved, level = list(root.handlers), root.level
    yield
    # Under logging's own lock: a server thread still running from the test can
    # call basicConfig(force=True), which takes the same lock. Without it, a
    # handler that thread adds between reading the handlers and putting them
    # back is dropped open, and its file is reported unclosed in a later test.
    with logging._lock:
        current = list(root.handlers)
        root.handlers = [h for h in saved if h in current]
        for handler in current:
            if handler not in root.handlers:
                handler.close()
    root.setLevel(level)


@pytest.fixture(autouse=True)
def _isolate_cwd(tmp_path, monkeypatch):
    """Run every test from its own tmp dir.

    Some code paths write next to the current working directory — e.g. alignment
    plotting creates an ``Alignment/`` directory under the reference image's path
    and falls back to the cwd when it is unset (as it is for the demo images used
    across the alignment and milling tests). Chdir into the test's tmp_path so
    those artifacts land there (auto-cleaned) instead of the repo root, and never
    collide between workers under ``pytest -n``.
    """
    monkeypatch.chdir(tmp_path)


@pytest.fixture(autouse=True)
def _restore_excepthooks(monkeypatch):
    """Put sys.excepthook and threading.excepthook back after every test: a test
    that runs a program's main() installs fibsem.diagnostics' hooks, which would
    otherwise chain into every later test in the process."""
    import threading

    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    monkeypatch.setattr(threading, "excepthook", threading.excepthook)


@pytest.fixture(autouse=True)
def _refuse_downloads(monkeypatch):
    """Refuse ``urllib.request.urlretrieve`` in every test: a test that fetches
    a file passes or fails with the network, and an offline microscope PC is the
    case that matters. (The refractive-index table used to be downloaded on first
    use; it ships in the package now.)
    """
    import urllib.request

    def refuse(url, *args, **kwargs):
        raise RuntimeError(f"tests must not download files: refused {url}")

    monkeypatch.setattr(urllib.request, "urlretrieve", refuse)


@pytest.fixture(autouse=True)
def _no_browser_for_pdfs(monkeypatch):
    """Print no report to a PDF: ``html_to_pdf`` starts the machine's Edge or Chrome,
    and on a page a test stubbed out it waits its full minute for a PDF that never
    comes. Its own tests import it by name and pass a stand-in browser."""
    from fibsem.applications.autolamella.tools import pdf_export

    def refuse(*args, **kwargs):
        raise pdf_export.PdfExportError("tests do not start a browser")

    monkeypatch.setattr(pdf_export, "html_to_pdf", refuse)


@pytest.fixture(scope="module")
def qapp():
    """Shared offscreen QApplication for widget tests.

    Keep CPython's cyclic garbage collector from running while these tests build
    and paint real Qt widgets. Constructing a parameter form ends in widget.show()
    (e.g. AutoLamellaTaskParametersConfigWidget._update_from_config), and Qt's C++
    paint of the qtawesome toolbutton icon re-enters Python; an automatic gen-0
    collection landing in that window finalises objects mid-paint and segfaults the
    interpreter — an intermittent EXC_BAD_ACCESS inside QCommonStyle::drawControl
    that takes the whole `pytest` process down rather than failing one test. It only
    bites when a prior test has left cyclic garbage for that collection to reclaim,
    which is why a single test in isolation always passes.

    This is the single-threaded, re-entrant cousin of the Windows vispy/gloo crash
    (PR #168): the application never lets automatic GC run for this reason and
    collects on the Qt main thread instead (fibsem/ui/qt/gc.py). The tests build
    widgets without that machinery, so adopt the same contract here — disable
    automatic collection while the widgets are alive and drain it once at a safe
    point (no Qt paint on the stack) on teardown. Module scope keeps the disable
    confined to each UI module and restores it in between.

    test_main_thread_gc.py deliberately keeps its own qapp fixture (which shadows
    this one by name) so it can exercise stock GC behaviour.
    """
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    try:
        from qtpy.QtWidgets import QApplication
    except Exception as exc:  # pragma: no cover - environment without Qt
        pytest.skip(f"Qt not available: {exc}")
    app = QApplication.instance() or QApplication([])

    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        yield app
    finally:
        gc.collect()
        if gc_was_enabled:
            gc.enable()


@pytest.fixture
def destroy_widgets_after_test(qapp):
    """Destroy every top-level widget the test creates, once it is over.

    ``close()`` is not destruction -- it hides. A test that builds a window, closes it
    in teardown and drops its reference leaves the window alive for the rest of the
    session, because the Qt object outlives the Python wrapper and nothing has asked
    for it to go. ``tests/ui/`` reaches 2541 live top-level widgets in a full run this
    way, and the files that leak most are the ones that *do* call ``close()``.

    That matters less for memory than for what the next test sees.
    ``QApplication.activeWindow()`` is process-global, so an abandoned window is still
    a candidate answer to it -- which is how three tests in
    test_coincidence_viewer_layering.py came to assert about the window stack rather
    than about the code (#583).

    Two things are needed and neither is obvious. ``deleteLater()`` posts a
    ``DeferredDelete`` event rather than deleting anything, and ``processEvents()``
    does **not** deliver that event -- only ``sendPostedEvents`` with the type named
    explicitly does. Using ``processEvents`` here measures as a complete no-op: the
    widget count does not move, which reads as "the fix does not work" rather than as
    "the deletion never ran".

    Only widgets that appear during the test are touched, so a module-scoped fixture's
    widget built by an earlier test is left alone.
    """
    from qtpy.QtCore import QEvent
    from qtpy.QtWidgets import QApplication

    before = set(QApplication.topLevelWidgets())
    yield
    for widget in QApplication.topLevelWidgets():
        if widget not in before:
            widget.close()
            widget.deleteLater()
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


@pytest.fixture
def no_pyplot(monkeypatch):
    """Fail the test if it makes a pyplot figure or switches matplotlib's backend.

    Figures the server draws must not: with the Qt backend active, a pyplot
    figure made off the main thread raises "Starting a Matplotlib GUI outside of
    the main thread", and switching to Agg takes the live app's backend with it.
    """
    import matplotlib
    import matplotlib.pyplot as plt

    def refused(*args, **kwargs):
        raise AssertionError("drew with pyplot or switched the backend")

    monkeypatch.setattr(plt, "figure", refused)
    monkeypatch.setattr(matplotlib, "use", refused)


@pytest.fixture(autouse=True, scope="session")
def _isolate_device_server_token(tmp_path_factory):
    """Keep every test's Device Server token and pairings out of ~/.fibsem: a
    server and its client on one machine share the token file, and no
    test reads a developer's paired tokens. Session-scoped,
    as module-scoped fixtures start Device Servers."""
    import fibsem.api.operator_token as operator_token
    import fibsem.client.pairing as client_pairing

    directory = tmp_path_factory.mktemp("fibsem-home")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(operator_token, "DEVICE_TOKEN_FILE", directory / "device-token.json")
        mp.setattr(client_pairing, "REMOTE_DIR", directory / "remote")
        mp.setattr(client_pairing, "AGENT_DIR", directory / "agent")
        try:
            import fibsem.server.device_auth as device_auth
        except ImportError:  # no [server] extra: nothing serves
            pass
        else:
            mp.setattr(
                device_auth, "DEVICE_PAIRED_FILE", directory / "device-paired.json"
            )
        yield


@pytest.fixture(scope="module")
def odemis_microscope_cls():
    """Import OdemisThermoMicroscope against stub odemis modules."""
    import sys

    from tests.fm import _odemis_stubs as stubs

    saved = {}
    for name in stubs.ODEMIS_MODULE_NAMES + stubs.FIBSEM_ODEMIS_MODULE_NAMES:
        if name in sys.modules:
            saved[name] = sys.modules.pop(name)

    stubs.install_odemis_stubs()
    from fibsem.drivers.odemis.microscope import OdemisThermoMicroscope

    yield OdemisThermoMicroscope

    stubs.remove_odemis_stubs()
    sys.modules.update(saved)


def pytest_sessionfinish(session, exitstatus):
    session.config.stash[_EXIT_STATUS] = int(exitstatus)


_EXIT_STATUS = pytest.StashKey[int]()


@pytest.hookimpl(trylast=True)
def pytest_unconfigure(config):
    """On PySide, end the process here rather than let Qt be torn down.

    The Qt tests leak thousands of top-level widgets, and taking them down at the
    end -- left to interpreter exit, or deleted here first -- segfaulted now and
    then after every test had passed (a chunk of the second Qt runner did so in
    CI on some runs and not others, never locally). Nothing after this hook needs
    them, so the process exits with pytest's own status, with its output flushed
    and nothing torn down. xdist workers still report back after this, so they
    are left to exit normally.
    """
    qtpy = sys.modules.get("qtpy")
    if qtpy is None or not getattr(qtpy, "PYSIDE6", False):
        return
    if hasattr(config, "workerinput") or _EXIT_STATUS not in config.stash:
        return
    logging.shutdown()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(config.stash[_EXIT_STATUS])


@pytest.fixture(autouse=True)
def _agent_sessions_of_the_test(tmp_path_factory, monkeypatch):
    """Each test's agent sessions keep their own record in a folder of its own:
    tests reuse session ids ("s1"), which would find another test's folder."""
    import fibsem.ai.agent.files as agent_files

    root = tmp_path_factory.mktemp("agent-sessions")
    monkeypatch.setattr(agent_files, "sessions_root", lambda: root)
