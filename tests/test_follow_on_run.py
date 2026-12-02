"""A grid run that asks for the lamella workflow at its end: started only after
a clean grid run, and on the record either way."""

from types import SimpleNamespace

from fibsem.applications.session import AppSession
from fibsem.workflows.runner import GRIDS, RunFailure, RunRequest

REQUEST = RunRequest(
    kind=GRIDS, task_names=("Overview",), options={"lamellae_at_end": True}
)


def _kinds(session):
    return [e["kind"] for e in session.event_buffer.events_since(0)["events"]]


def _payloads(session, kind):
    return [
        e["payload"]
        for e in session.event_buffer.events_since(0)["events"]
        if e["kind"] == kind
    ]


def test_a_grid_run_with_a_failed_task_starts_no_lamella_run():
    session = AppSession()
    runner = session.runner
    runner.line.failures = [RunFailure("G1 › Find lamella sites", "no tiles", 0.0)]
    started = []
    runner.start = lambda *a: started.append(a)
    runner._start_follow_on(SimpleNamespace(experiment=None), REQUEST)
    assert not started
    (refused,) = _payloads(session, "follow_on_refused")
    assert "1 grid task(s) failed" in refused["reason"]
    assert "G1 › Find lamella sites" in refused["reason"]


def test_a_refused_start_is_recorded_and_a_started_one_too(monkeypatch):
    from fibsem.workflows import runner as runner_module

    session = AppSession()
    runner = session.runner
    follow = RunRequest(kind="items", task_names=("Setup",), names=("site-01",))
    monkeypatch.setattr(runner_module, "follow_on_request", lambda *a: follow)
    session.run_edit = lambda call: call()

    runner.start = lambda *a: SimpleNamespace(started=False, reason="no microscope")
    runner._start_follow_on(SimpleNamespace(experiment=None), REQUEST)
    assert _payloads(session, "follow_on_refused") == [{"reason": "no microscope"}]

    runner.start = lambda *a: SimpleNamespace(started=True, reason="")
    runner._start_follow_on(SimpleNamespace(experiment=None), REQUEST)
    assert _payloads(session, "follow_on_started") == [
        {"items": ["site-01"], "tasks": ["Setup"]}
    ]


def test_a_grid_run_without_the_option_records_nothing():
    session = AppSession()
    before = _kinds(session)
    session.runner._start_follow_on(
        SimpleNamespace(experiment=None), RunRequest(kind=GRIDS, task_names=("O",))
    )
    assert _kinds(session) == before
