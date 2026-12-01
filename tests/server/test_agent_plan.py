"""The agent's plan for its session, plan.md: ``/app/agent/plan``."""

import json
from datetime import datetime, timedelta

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from fibsem.ai.agent import watch
from fibsem.ai.agent.levels import AgentLevel
from fibsem.ai.agent.report import MAX_CHECKLIST, MAX_ITEM
from fibsem.server import AuthConfig
from fibsem.server.agent.files import JOINED, LINK, AgentFiles, session_folder
from fibsem.server.agent.plan import (
    PLAN_EDITED,
    SAMPLE_SET,
    PlanStore,
    build_agent_plan_router,
    dated,
    deadline,
    parse,
    render,
    rule_time,
)
from fibsem.server.agent.session import build_agent_session_router

OPERATOR = "operator-token-for-tests"


@pytest.fixture
def server(tmp_path):
    """The plan and session routes, an open experiment, what goes on the record."""
    recorded = []
    experiment = tmp_path / "grid-1"
    experiment.mkdir()
    opened = {"path": str(experiment)}
    app = FastAPI()
    app.state.auth = AuthConfig.generate(level=AgentLevel.WATCH)
    app.state.auth.operator_token = OPERATOR
    app.state.agent_plan = PlanStore(lambda: opened["path"])

    def emit(kind, payload, actor=None):
        recorded.append((kind, payload, actor))

    app.include_router(build_agent_session_router(lambda kind, data: None))
    app.include_router(build_agent_plan_router(lambda: opened["path"], emit))
    agent = TestClient(app, headers={"Authorization": f"Bearer {app.state.auth.token}"})
    operator = TestClient(app, headers={"Authorization": f"Bearer {OPERATOR}"})
    agent.post("/app/agent/session", json={"session_id": "s1"})
    return agent, operator, recorded, experiment, opened


def section(client, name, text):
    return client.post("/app/agent/plan/section", json={"section": name, "text": text})


def test_the_agent_writes_its_plan_a_section_at_a_time_beside_the_experiment(server):
    agent, _, recorded, experiment, _ = server
    assert agent.get("/app/agent/plan").json()["markdown"] == ""
    section(
        agent,
        "steps",
        "### Sites\n- [x] Pick sites\n- [ ] Setup\n\n### Polish\n- [ ] 01",
    )
    brief = "Sample: yeast\nWhere do the granules sit?"
    answer = section(agent, "Brief", brief).json()
    # A write answers the section and the step counts, not the plan.
    assert answer == {
        "session_id": "s1",
        "section": "Brief",
        "length": len(brief),
        "sample": "yeast",
        "done": 1,
        "total": 3,
        "updated": answer["updated"],
        "updated_by": "agent",
    }
    plan = agent.get("/app/agent/plan").json()
    assert [s["name"] for s in plan["sections"]] == ["Steps", "Brief"]
    assert plan["steps"] == [
        {"group": "Sites", "text": "Pick sites", "done": True},
        {"group": "Sites", "text": "Setup", "done": False},
        {"group": "Polish", "text": "01", "done": False},
    ]
    kept = (session_folder("s1") / "plan-s1.md").read_text(encoding="utf-8")
    assert not (experiment / "agent").exists(), "the experiment holds its own data"
    link = json.loads((session_folder("s1") / LINK).read_text())
    assert link["path"] == str(experiment)
    assert kept.index("## Brief") < kept.index("## Steps"), "the default order"
    assert kept == plan["markdown"]
    assert [(k, p["sample"], a) for k, p, a in recorded] == [
        (SAMPLE_SET, "yeast", "agent")
    ]
    # Empty text removes a section; a heading inside one is refused.
    assert section(agent, "Steps", "").json()["length"] == 0
    assert "Steps" not in [
        s["name"] for s in agent.get("/app/agent/plan").json()["sections"]
    ]
    assert section(agent, "Rules", "## Rules\n- x").status_code == 422


def append(client, name, text):
    return client.post("/app/agent/plan/append", json={"section": name, "text": text})


def tick(client, step, **more):
    return client.post("/app/agent/plan/step", json={"step": step, **more})


def test_a_line_is_added_to_a_section_without_sending_it_whole(server):
    agent, operator, recorded, _, _ = server
    answer = append(agent, "progress", "Started.").json()
    assert answer["section"] == "Progress" and answer["length"] == len("Started.")
    assert append(agent, "Progress", "Milled 01.").json()["length"] == len(
        "Started.\nMilled 01."
    )
    append(agent, "Steps", "### Polish\n- [ ] 01")
    assert agent.get("/app/agent/plan").json()["sections"] == [
        {"name": "Progress", "text": "Started.\nMilled 01."},
        {"name": "Steps", "text": "### Polish\n- [ ] 01"},
    ]
    assert append(agent, "Progress", "").status_code == 422
    assert append(agent, "Progress", "## Done").status_code == 422
    # The plan's rules hold: a deadline is dated, the sample named once is
    # recorded, and the operator's line wakes the agent.
    append(agent, "Rules", "- Finish by 07:00")
    rules = agent.get("/app/agent/plan").json()["sections"]
    assert f"Finish by {deadline('07:00'):%Y-%m-%d %H:%M}" in str(rules)
    section(agent, "Brief", "The question.")
    assert append(agent, "Brief", "Sample: yeast").json()["sample"] == "yeast"
    assert [(k, p["sample"]) for k, p, _ in recorded] == [(SAMPLE_SET, "yeast")]
    append(operator, "Rules", "- Stop at 180 nm")
    assert recorded[-1][0] == PLAN_EDITED and recorded[-1][1]["sections"] == ["Rules"]


def test_one_step_is_ticked_by_its_text_or_the_start_of_it(server):
    agent, _, _, _, _ = server
    section(
        agent,
        "Steps",
        "### Sites\n- [ ] Pick sites\n- [ ] Setup 01\n- [ ] Setup 02\n\n"
        "### Polish\n- [ ] 01\n- [ ] Polish 02",
    )
    answer = tick(agent, "pick").json()
    assert answer["step"] == "Pick sites" and answer["checked"] is True
    assert (answer["section"], answer["done"], answer["total"]) == ("Steps", 1, 5)
    assert tick(agent, "Polish 02").json()["done"] == 2
    assert tick(agent, "Polish 02", done=False).json()["done"] == 1
    # Several boxes start with it: refused, naming them.
    refused = tick(agent, "Setup")
    assert refused.status_code == 409
    detail = refused.json()["detail"]
    assert detail["error_type"] == "ambiguous"
    assert "Sites / Setup 01" in detail["message"]
    assert tick(agent, "01").json()["step"] == "01", "its exact text first"
    assert tick(agent, "Setup 0", group="sites").status_code == 409
    assert tick(agent, "Pick", group="Polish").status_code == 404
    missing = tick(agent, "Coat")
    assert missing.status_code == 404
    assert missing.json()["detail"]["error_type"] == "not_found"
    assert tick(agent, "  ").status_code == 422
    assert agent.get("/app/agent/plan").json()["steps"] == [
        {"group": "Sites", "text": "Pick sites", "done": True},
        {"group": "Sites", "text": "Setup 01", "done": False},
        {"group": "Sites", "text": "Setup 02", "done": False},
        {"group": "Polish", "text": "01", "done": True},
        {"group": "Polish", "text": "Polish 02", "done": False},
    ]


def test_the_sample_is_written_once_then_only_the_operator_changes_it(server):
    agent, operator, recorded, _, _ = server
    section(agent, "Brief", "Sample: yeast\nThe question.")
    refused = section(agent, "Brief", "Sample: HeLa\nThe question.")
    assert (
        refused.status_code == 409
        and refused.json()["detail"]["error_type"] == "sample_set"
    )
    assert section(agent, "Brief", "The question, no sample line.").status_code == 409
    assert (
        section(agent, "Brief", "Sample: yeast\nA better question.").status_code == 200
    )

    edited = operator.put(
        "/app/agent/plan",
        json={"markdown": "# Plan\n\n## Brief\n\nSample: HeLa\nA better question.\n"},
    ).json()
    assert edited["sample"] == "HeLa" and edited["updated_by"] == "operator"
    kinds = [(k, a) for k, _, a in recorded]
    assert kinds == [
        (SAMPLE_SET, "agent"),
        (SAMPLE_SET, "operator"),
        (PLAN_EDITED, "operator"),
    ]
    assert recorded[-1][1]["sections"] == ["Brief"]


def test_an_operators_edit_wakes_the_agent_and_the_agents_own_do_not(server):
    agent, operator, recorded, _, _ = server
    section(agent, "Rules", "- Keep the ion beam off between lamellae")
    assert not [k for k, _, _ in recorded if k == PLAN_EDITED]
    section(
        operator, "Rules", "- Keep the ion beam off between lamellae\n- Stop at 180 nm"
    )
    event = {"kind": PLAN_EDITED, "payload": recorded[-1][1], "seq": 1}
    printed = []
    watch._print_events([event], 0, printed.append)
    assert printed == ["PLAN EDITED by the operator: Rules"]


def test_the_sessions_checklist_is_read_from_the_plan(server):
    agent, _, _, _, _ = server
    agent.post(
        "/app/agent/session",
        json={"checklist": [{"text": "old way", "state": "open"}]},
    )
    assert (
        agent.get("/app/agent/session").json()["session"]["checklist"][0]["text"]
        == "old way"
    )
    section(agent, "Rules", "- Stop at 180 nm")
    section(agent, "Steps", "- [x] Sites\n- [ ] Polish")
    assert agent.get("/app/agent/session").json()["session"]["checklist"] == [
        {"text": "Stop at 180 nm", "state": "always"},
        {"text": "Sites", "state": "done"},
        {"text": "Polish", "state": "open"},
    ]


def test_a_long_plan_still_reads_as_the_sessions_checklist(server):
    agent, _, _, _, _ = server
    long = "Mill the trench " + "deeper " * 40
    section(agent, "Rules", f"- {long}")
    boxes = [f"- [x] Done {n}" for n in range(30)]
    boxes += [f"- [ ] Open {n}" for n in range(30)]
    section(agent, "Steps", "\n".join([f"- [ ] {long}"] + boxes))
    answer = agent.get("/app/agent/session")
    assert answer.status_code == 200
    checklist = answer.json()["session"]["checklist"]
    assert len(checklist) == MAX_CHECKLIST
    assert all(len(item["text"]) <= MAX_ITEM for item in checklist)
    assert checklist[0]["text"].startswith("Mill the trench deeper")
    assert checklist[0]["text"].endswith("…")
    assert checklist[0]["state"] == "always" and checklist[1]["state"] == "open"
    # The earliest done steps make room; every open step stays.
    assert [i["text"] for i in checklist if i["state"] == "open"][-1] == "Open 29"
    assert checklist[2]["text"] == "Done 12"
    # The plan itself keeps every word.
    assert long.strip() in agent.get("/app/agent/plan").json()["markdown"]


def test_a_rule_with_a_time_is_a_deadline_saved_with_its_date(server, experiment_s1):
    agent, operator, _, _, _ = server
    section(
        agent,
        "Rules",
        "- Finish by 07:00\n- Don't change the milling currents\n"
        "- Coat by **2026-11-06 21:30**",
    )
    when = deadline("07:00")
    finish = f"Finish by {when:%Y-%m-%d %H:%M}"
    # The bare time is written out with its date, in the plan and its file.
    assert (
        agent.get("/app/agent/plan")
        .json()["sections"][0]["text"]
        .startswith(f"- {finish}\n")
    )
    assert finish in experiment_s1.read_text()
    found = agent.get("/app/agent/session").json()["session"]["deadlines"]
    assert found == [
        {"text": finish, "by": when.isoformat(timespec="minutes")},
        {"text": "Coat by **2026-11-06 21:30**", "by": found[1]["by"]},
    ]
    assert found[1]["by"].startswith("2026-11-06T21:30")
    # The report the harness posts answers with them too, and the operator's
    # edits are dated the same way.
    reported = agent.post("/app/agent/session", json={"turns": 1}).json()["session"]
    assert reported["deadlines"] == found
    operator.put("/app/agent/plan", json={"markdown": "## Rules\n\n- Done by 23:59"})
    last = deadline("23:59")
    assert agent.get("/app/agent/session").json()["session"]["deadlines"] == [
        {
            "text": f"Done by {last:%Y-%m-%d %H:%M}",
            "by": last.isoformat(timespec="minutes"),
        }
    ]
    # Rules without a time give none.
    section(agent, "Rules", "- Stop at 180 nm")
    assert "deadlines" not in agent.get("/app/agent/session").json()["session"]


@pytest.fixture
def experiment_s1(server):
    return session_folder("s1") / "plan-s1.md"


def test_a_clock_time_is_its_next_occurrence():
    now = datetime(2026, 10, 23, 23, 30).astimezone()
    assert deadline("07:00", now) == now.replace(hour=7, minute=0) + timedelta(days=1)
    assert deadline("23:45", now) == now.replace(minute=45)
    assert rule_time("Finish by 7:00", now) == (
        now.replace(hour=7, minute=0) + timedelta(days=1)
    ).isoformat(timespec="minutes")
    assert dated("- Finish by 7:00\n- Coat by **25:00**", now) == (
        "- Finish by 2026-10-24 07:00\n- Coat by **25:00**"
    )
    assert dated("Done by 2026-11-06 07:00", now) == "Done by 2026-11-06 07:00"
    for rule in (
        "Stop at 180 nm",
        "Finish by 25:00",
        "Done by 12:30:15",
        "nearby 07:00",
    ):
        assert rule_time(rule, now) is None


def test_a_restarted_app_reads_the_plan_back_and_none_is_kept_without_a_session(
    server, tmp_path
):
    agent, _, _, experiment, opened = server
    section(agent, "Brief", "Sample: yeast")
    again = PlanStore(lambda: opened["path"])
    assert again.current("s1") == {"Brief": "Sample: yeast"}
    assert again.current("s2") == {}
    agent.post("/app/agent/session", json={"ended": True})
    assert section(agent, "Brief", "x").json()["detail"]["error_type"] == "no_session"

    # No experiment open: kept in the session's own folder all along, so a
    # restarted app reads it back; the first experiment that opens is its.
    opened["path"] = None
    agent.post("/app/agent/session", json={"session_id": "s3"})
    assert section(agent, "Progress", "Started.").status_code == 200
    assert agent.get("/app/agent/plan").json()["sections"] == [
        {"name": "Progress", "text": "Started."}
    ]
    assert PlanStore(lambda: None).current("s3") == {"Progress": "Started."}
    later = tmp_path / "grid-2"
    later.mkdir()
    opened["path"] = str(later)
    section(agent, "Brief", "Sample: yeast")
    kept = (session_folder("s3") / "plan-s3.md").read_text(encoding="utf-8")
    assert "Started." in kept and "Sample: yeast" in kept
    assert not (later / "agent").exists(), "nothing moves into the experiment"
    # The session keeps its experiment when the operator opens another, and
    # a restarted app finds it from the session's link.
    opened["path"] = str(experiment)
    section(agent, "Progress", "Milled 01.")
    assert "Milled 01." in (session_folder("s3") / "plan-s3.md").read_text()
    assert AgentFiles(lambda: str(experiment)).experiment("s3") == str(later)


def test_a_plan_reads_back_as_it_was_written():
    sections = {"Brief": "Sample: yeast\nQ", "Steps": "### A\n- [ ] one", "Notes": "x"}
    assert parse(render(sections)) == sections
    assert list(parse("# Plan\n\n## notes\nx\n## brief\ny\n")) == ["notes", "Brief"]
    own = render({"Summary": "s", "Results": "r", "Brief": "b"})
    assert list(parse(own)) == ["Brief", "Results", "Summary"]


def test_the_experiments_sample_is_the_sessions_and_the_agents_is_saved_on_it(
    tmp_path,
):
    """A sample named when the experiment was made holds from the start; one the
    agent writes is saved on the experiment."""
    kept = {"sample": None}

    def set_sample(value):
        kept["sample"] = value
        return True

    app = FastAPI()
    app.state.auth = AuthConfig.generate(level=AgentLevel.WATCH)
    app.state.agent_plan = PlanStore(
        lambda: str(tmp_path), lambda: kept["sample"], set_sample
    )
    app.include_router(build_agent_session_router(lambda kind, data: None))
    app.include_router(
        build_agent_plan_router(lambda: str(tmp_path), lambda *a, **k: None)
    )
    agent = TestClient(app, headers={"Authorization": f"Bearer {app.state.auth.token}"})
    agent.post("/app/agent/session", json={"session_id": "s1"})

    section(agent, "Brief", "Sample: yeast\nThe question.")
    assert kept["sample"] == "yeast"

    # A new session over the same experiment starts with its sample.
    agent.post("/app/agent/session", json={"session_id": "s2"})
    assert agent.get("/app/agent/plan").json()["sample"] == "yeast"
    assert section(agent, "Steps", "- [ ] Setup").status_code == 200
    refused = section(agent, "Brief", "Sample: HeLa\nThe question.")
    assert refused.status_code == 409 and "Sample: yeast" in str(refused.json())
    assert section(agent, "Brief", "Sample: yeast\nThe question.").status_code == 200
    assert kept["sample"] == "yeast"


def test_a_later_session_reads_an_earlier_sessions_plan_on_the_experiment(server):
    agent, _, _, experiment, _ = server
    # None yet: the running session's own plan is not an earlier one.
    section(agent, "Rules", "- Stop at 200 nm.")
    refused = agent.get("/app/agent/plan", params={"previous": True})
    assert refused.status_code == 404
    assert refused.json()["detail"]["error_type"] == "no_plan"
    # Two earlier sessions left plans; the newest is read first. One is
    # linked from its own folder, one is from before, in the experiment's.
    files = AgentFiles(lambda: str(experiment))
    files.experiment("s0")
    folder = experiment / "agent"
    folder.mkdir()
    (session_folder("s0") / "plan-s0.md").write_text(
        "## Rules\n\n- Stop thicker.\n\n## What worked\n\n- 30 pA, 1 µm passes.\n",
        encoding="utf-8",
    )
    older = folder / "plan-old.md"
    older.write_text("## Steps\n\n- [x] Setup 01\n- [ ] Polish 01\n", encoding="utf-8")
    import os

    os.utime(older, (1_000_000, 1_000_000))
    newest = agent.get("/app/agent/plan", params={"previous": True}).json()
    assert newest["session_id"] == "s0"
    assert [s["name"] for s in newest["sections"]] == ["Rules", "What worked"]
    assert newest["earlier"] == ["s0", "old"]
    named = agent.get("/app/agent/plan", params={"session_id": "old"}).json()
    assert named["steps"] == [
        {"group": "", "text": "Setup 01", "done": True},
        {"group": "", "text": "Polish 01", "done": False},
    ]
    assert named["done"] == 1
    # Reading one leaves the running session's plan as it was.
    mine = agent.get("/app/agent/plan").json()
    assert mine["session_id"] == "s1"
    assert [s["name"] for s in mine["sections"]] == ["Rules"]
    assert (
        agent.get("/app/agent/plan", params={"session_id": "nope"}).status_code == 404
    )


def test_a_session_and_its_experiment_name_each_other_and_nothing_is_copied(
    tmp_path,
):
    """The session's folder names its experiment; the experiment's record
    says the session joined it, once; earlier sessions are found from it."""
    experiment = tmp_path / "grid-1"
    experiment.mkdir()
    joined = []
    files = AgentFiles(
        lambda: str(experiment),
        joined=lambda kind, payload: joined.append((kind, payload)),
        experiment_id=lambda: "exp-1",
    )
    folder = files.folder("s1")
    files.folder("s1")
    link = json.loads((folder / LINK).read_text())
    assert link["path"] == str(experiment) and link["id"] == "exp-1"
    assert link["session_id"] == "s1"
    assert joined == [
        (JOINED, {"session_id": "s1", "folder": str(session_folder("s1").parent)})
    ]
    files.folder("s2")
    assert sorted(s for s, _ in files.sessions(str(experiment))) == ["s1", "s2"]
    assert not (experiment / "agent").exists()


def test_a_box_naming_a_task_reads_with_the_records_count_of_it(server):
    from fibsem.server.responses import (
        ExperimentSummary,
        HistoryRow,
        SummaryRow,
        TaskHistory,
        no_experiment,
    )

    agent, _, _, _, _ = server

    def row(item, failed=False):
        return SummaryRow("grid-1", item, item, is_failure=failed)

    def run(item, task, status):
        return HistoryRow(item, item, task, "t", "Task", status, "")

    class Context:
        summary = ExperimentSummary(
            items=[row("01"), row("02"), row("03"), row("04", failed=True)]
        )

        def experiment_summary(self):
            return self.summary

        def task_history(self):
            return TaskHistory(
                items=[
                    run("01", "Polishing", "Completed"),
                    run("02", "Polishing", "Failed"),
                    run("03", "Polishing", "Skipped"),
                ]
            )

    context = Context()
    agent.app.state.app_context = context
    section(
        agent,
        "Steps",
        "- [ ] Polish 4 lamellae (task: Polishing)\n- [ ] Final images",
    )
    polish, final = agent.get("/app/agent/plan").json()["steps"]
    # Done 01; 02 left; 03 skipped and 04 failed are neither.
    assert polish["task"] == "Polishing"
    assert polish["progress"] == {"done": 1, "left": 1}
    assert "task" not in final and "progress" not in final
    # With no experiment the box reads without a count.
    context.summary = no_experiment()
    (polish, _) = agent.get("/app/agent/plan").json()["steps"]
    assert "progress" not in polish
