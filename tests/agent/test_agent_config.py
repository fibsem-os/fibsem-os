"""The agent's configuration from its playbooks: the skills and subagents a
session loads, the shipped base playbook's defaults, and the words for its
instrument kind."""

import re

import pytest

from fibsem.ai.agent import harness as harness_mod
from fibsem.ai.agent import instruments, library, playbooks


@pytest.fixture
def lab(tmp_path, monkeypatch):
    monkeypatch.setenv("FIBSEM_HOME", str(tmp_path / "home"))
    folder = tmp_path / "home" / "knowledge" / "playbooks"
    folder.mkdir(parents=True)
    return folder


@pytest.fixture
def checkout():
    found = harness_mod.find_checkout()
    assert found is not None
    return found


def _loaded(name, checkout):
    playbook = playbooks.load(name, checkout) if name else None
    return harness_mod.session_names(checkout, playbook)


def test_a_session_loads_what_its_playbooks_name(lab, checkout):
    everything = _loaded(None, checkout)
    assert everything.skills[0] == "fibsem-agent"
    assert {"autolamella", "autolamella-lead", "fibsem-experiment"} <= set(
        everything.skills
    )
    assert "autolamella-verifier" in everything.agents
    # The checkout's developer skills are never loaded.
    assert "review-pr" not in everything.skills
    # The base playbook is a start with no job yet: intake may set any.
    assert _loaded(playbooks.DEFAULT, checkout) == everything

    autolamella = _loaded("autolamella", checkout)
    assert "fibsem-experiment" not in autolamella.skills
    # A playbook built on it comes too, so the session can move on to it.
    assert {"autolamella-correlative", "autolamella-coincidence-milling"} <= set(
        autolamella.skills
    )
    assert autolamella.skills[:3] == [
        "fibsem-agent",
        "fibsem-microscope",
        "autolamella",
    ]
    assert "autolamella-verifier" in autolamella.agents
    # The correlator, which may run in the background: it only reads saved images.
    assert "autolamella-correlator" in autolamella.agents

    experiment = _loaded("fibsem-experiment", checkout)
    assert experiment.skills == [
        "fibsem-agent",
        "fibsem-microscope",
        "fibsem-experiment",
    ]
    assert experiment.agents == []


def test_the_agent_tools_are_the_sessions_subagents(lab, checkout):
    pytest.importorskip("claude_agent_sdk")
    experiment = playbooks.load("fibsem-experiment", checkout)
    options = harness_mod.build_options(checkout, playbook=experiment)
    assert not any(t.startswith("Agent(") for t in options.allowed_tools)
    lead = playbooks.load("autolamella", checkout)
    options = harness_mod.build_options(checkout, playbook=lead)
    assert "Agent(autolamella-verifier)" in options.allowed_tools


def test_playbook_set_refuses_a_playbook_the_session_did_not_load(lab, checkout):
    loaded = _loaded("fibsem-experiment", checkout)
    control = harness_mod.PlaybookControl(
        playbooks.Reminders(), checkout, loaded=loaded
    )
    said = control.set("autolamella", "named by the operator")
    assert said.startswith("Refused:") and "restart the agent" in said
    assert control.reminders.playbook is None
    assert control.set("fibsem-experiment", "named by the operator").startswith(
        "Running"
    )
    # Back to the base is always open: it names only the base skill.
    assert control.set("", "by the agent").startswith("Running")


def test_the_knowledge_window_lists_the_skills_the_playbooks_name(lab, checkout):
    names = library._agent_skills()
    assert names == playbooks.shipped_names(checkout)["skills"]
    assert "fibsem-agent" in names and "screen-grids" in names
    assert "review-pr" not in names


def test_the_defaults_are_the_shipped_base_playbooks(lab, checkout):
    base = playbooks.shipped_base(checkout)
    assert base.instrument == "fibsem"
    for key in harness_mod.REQUIRED:
        assert getattr(base.session, key) is not None, key
    assert harness_mod.Alarm().max_min == base.session.wake_max_min
    assert harness_mod.Deadlines().warn_s == base.session.deadline_warn_min * 60
    # A lab copy of the base without them still gets them.
    (lab / f"{playbooks.DEFAULT}.yaml").write_text(
        "description: Ours.\nsession:\n  max_turns: 7\n", encoding="utf-8"
    )
    ours = playbooks.load(playbooks.DEFAULT, checkout)
    assert ours.session.max_turns == 7
    assert ours.session.quiet_min == base.session.quiet_min
    assert ours.skills == ["fibsem-agent", "fibsem-microscope"]


def test_the_session_settings_show_where_each_comes_from(lab, checkout):
    (lab / "ours.yaml").write_text(
        "extends: autolamella\nsession:\n  max_turns: 7\n", encoding="utf-8"
    )
    session = library.read("playbooks", "ours").session
    assert session["max_turns"] == {"value": 7, "source": "ours"}
    assert session["quiet_min"]["source"] == playbooks.DEFAULT


def test_the_words_come_from_the_instrument_kinds_files(lab, checkout):
    assert instruments.kinds(checkout) == ["cryo-fm", "fibsem", "none"]
    words = harness_mod.texts()
    assert words.kind == "fibsem"
    prompt = harness_mod.harness_prompt(words=words, deadline_warn_min=45)
    assert prompt.startswith("You run a FIB/SEM microscope")
    assert "wakes you 45 min before it" in prompt
    assert "{" not in harness_mod.kickoff(goal="mill {01}")[:20]
    assert "mill {01}" in harness_mod.kickoff(goal="mill {01}")
    assert "<!--" not in harness_mod.kickoff()


def test_an_unknown_instrument_kind_fails_at_load(lab, checkout):
    (lab / "other.yaml").write_text(
        "extends: fibsem-agent\ninstrument: nothing-yet\n", encoding="utf-8"
    )
    with pytest.raises(
        playbooks.PlaybookError, match="no instrument kind 'nothing-yet'"
    ):
        playbooks.load("other", checkout)


def test_an_instrument_kinds_files_are_checked(tmp_path):
    folder = tmp_path / instruments.INSTRUMENT_DIR / "fibsem"
    folder.mkdir(parents=True)
    (folder / "prompt.md").write_text("Hello {tools} {nobody}\n")
    (folder / "intake.md").write_text(
        "## start\n\na\n\n## resumed\n\nb\n\n## goal\n\n{goal}\n"
    )
    (folder / "reread.md").write_text("## proposals\n\na\n\n## plan\n\nb\n")
    with pytest.raises(instruments.InstrumentError, match="nobody"):
        instruments.load("fibsem", tmp_path)
    (folder / "prompt.md").write_text("Hello {tools}\n")
    with pytest.raises(instruments.InstrumentError, match="## level"):
        instruments.load("fibsem", tmp_path)
    (folder / "reread.md").write_text(
        "## proposals\n\na\n\n## plan\n\nb\n\n## level\n\nc\n"
    )
    assert instruments.load("fibsem", tmp_path).reread_level == "c"
    with pytest.raises(instruments.InstrumentError, match="No instrument kind"):
        instruments.load("cryo-fm", tmp_path)


def test_show_config_says_what_it_loads_and_its_timers(lab, capsys):
    import json

    assert (
        harness_mod.main(["--playbook", "fibsem-experiment", "--show-config", "--json"])
        == 0
    )
    config = json.loads(capsys.readouterr().out)
    assert config["skills"] == [
        "fibsem-agent",
        "fibsem-microscope",
        "fibsem-experiment",
    ]
    assert config["specialists"] == []
    assert config["instrument"] == "fibsem"
    assert (
        config["quiet_min"]
        == playbooks.shipped_base(harness_mod.find_checkout()).session.quiet_min
    )
    assert harness_mod.main(["--show-config", "--json"]) == 0
    config = json.loads(capsys.readouterr().out)
    assert "autolamella-verifier" in config["specialists"]


def test_the_base_skills_go_only_to_playbooks_of_its_instrument_kind(tmp_path, lab):
    # A checkout shipping two instrument kinds: the base playbook's and a
    # hypothetical standalone cryo-FM's.
    root = tmp_path / "checkout"
    shipped = root / ".claude" / "fibsem-agent"
    (shipped / "playbooks").mkdir(parents=True)
    (shipped / "playbooks" / "fibsem-agent.yaml").write_text(
        "instrument: fibsem\n"
        "skills: [fibsem-agent, fibsem-microscope]\n"
        "session: {max_turns: 40}\n"
    )
    for kind in ("fibsem", "cryo-fm"):
        (shipped / "instruments" / kind).mkdir(parents=True)
        (shipped / "instruments" / kind / "prompt.md").write_text("words")
    for skill in ("fibsem-agent", "fibsem-microscope", "fibsem-experiment", "cryo-fm"):
        (root / ".claude" / "skills" / skill).mkdir(parents=True)
        (root / ".claude" / "skills" / skill / "SKILL.md").write_text("---\n---\n")
    (lab / "cryo-fm.yaml").write_text(
        "instrument: cryo-fm\nskills: [fibsem-agent, cryo-fm]\n"
    )
    (lab / "fib-work.yaml").write_text("skills: [fibsem-experiment]\n")

    other = playbooks.load("cryo-fm", root)
    assert other.instrument == "cryo-fm"
    assert other.skills == ["fibsem-agent", "cryo-fm"]
    # The base's session settings still hold for every kind.
    assert other.session.max_turns == 40

    fib = playbooks.load("fib-work", root)
    assert fib.instrument == "fibsem"
    assert fib.skills == ["fibsem-agent", "fibsem-microscope", "fibsem-experiment"]


def test_a_reminder_on_another_kinds_tools_is_refused(tmp_path, lab):
    # A hypothetical standalone cryo-FM's playbook: a reminder on any kind's
    # tools loads; one on the FIB-SEM's milling tools would never fire.
    root = tmp_path / "checkout"
    shipped = root / ".claude" / "fibsem-agent"
    (shipped / "playbooks").mkdir(parents=True)
    (shipped / "playbooks" / "fibsem-agent.yaml").write_text("instrument: fibsem\n")
    for kind in ("fibsem", "cryo-fm"):
        (shipped / "instruments" / kind).mkdir(parents=True)
        (shipped / "instruments" / kind / "prompt.md").write_text("words")
    (lab / "cryo-fm.yaml").write_text(
        "instrument: cryo-fm\nreminders: {hardware_error: Stop.}\n"
    )
    assert [h.when for h in playbooks.load("cryo-fm", root).hooks] == ["hardware_error"]

    (lab / "cryo-fm-mill.yaml").write_text(
        "extends: cryo-fm\nreminders: {before_milling: Check the patterns.}\n"
    )
    with pytest.raises(playbooks.PlaybookError, match="before_milling"):
        playbooks.load("cryo-fm-mill", root)

    # The same reminder on a FIB-SEM playbook loads as before.
    (lab / "fib-mill.yaml").write_text("reminders: {before_milling: Check.}\n")
    assert [h.when for h in playbooks.load("fib-mill", root).hooks] == [
        "before_milling"
    ]


POLISHING_PASS = (
    "hooks:\n"
    "  polishing_pass:\n"
    "    label: Deciding a polishing pass\n"
    "    event: before\n"
    "    tools: proposal_decide|request_create\n"
    "    arguments: {task_name: polish}\n"
)


def test_an_apps_hook_is_defined_by_its_playbook(tmp_path, lab):
    root = tmp_path / "checkout"
    shipped = root / ".claude" / "fibsem-agent"
    (shipped / "playbooks").mkdir(parents=True)
    (shipped / "playbooks" / "fibsem-agent.yaml").write_text("instrument: fibsem\n")
    (shipped / "instruments" / "fibsem").mkdir(parents=True)
    (shipped / "instruments" / "fibsem" / "prompt.md").write_text("words")
    # Nothing built in knows an app's tasks.
    (lab / "fib-work.yaml").write_text("reminders: {polishing_pass: Measure.}\n")
    with pytest.raises(playbooks.PlaybookError, match="no hook option"):
        playbooks.load("fib-work", root)

    (lab / "lamellae.yaml").write_text(
        POLISHING_PASS + "reminders: {polishing_pass: Measure.}\n"
    )
    lamellae = playbooks.load("lamellae", root)
    assert list(lamellae.defined) == ["polishing_pass"]
    assert lamellae.defined["polishing_pass"].input_matches == (
        ("task_name", "polish"),
    )
    # One that extends it has the hook too, for an optional skill's reminders.
    (lab / "my-lamellae.yaml").write_text(
        "extends: lamellae\noptional:\n"
        "  - {skill: fibsem-agent, when: always, reminders: {polishing_pass: Look.}}\n"
    )
    (root / ".claude" / "skills" / "fibsem-agent").mkdir(parents=True)
    (root / ".claude" / "skills" / "fibsem-agent" / "SKILL.md").write_text("---\n---\n")
    assert list(playbooks.load("my-lamellae", root).defined) == ["polishing_pass"]

    # The old list form names hooks that are no longer built in.
    (lab / "old.yaml").write_text("hooks: [polishing_pass]\n")
    with pytest.raises(playbooks.PlaybookError, match="no longer built in"):
        playbooks.load("old", root)


@pytest.mark.parametrize(
    "hook, why",
    [
        ("{label: L, event: before, tools: no_such_tool}", "matches no fibsem tool"),
        ("{label: L, event: during, tools: proposal_decide}", "event is one of"),
        ("{event: before, tools: proposal_decide}", "needs a label"),
        ("{label: L, event: before, tools: 'proposal_(decide'}", "isn't a pattern"),
        (
            "{label: L, event: before, tools: proposal_decide, answer_has: x}",
            "event: after",
        ),
        (
            "{label: L, event: before, tools: proposal_decide, gate: true}",
            "unknown field",
        ),
    ],
)
def test_a_playbooks_hook_is_checked_when_it_loads(tmp_path, lab, hook, why):
    """A hook that could never fire, or could do more than remind, is refused
    at load rather than left silently off."""
    root = tmp_path / "checkout"
    shipped = root / ".claude" / "fibsem-agent"
    (shipped / "playbooks").mkdir(parents=True)
    (shipped / "playbooks" / "fibsem-agent.yaml").write_text("instrument: fibsem\n")
    (shipped / "instruments" / "fibsem").mkdir(parents=True)
    (shipped / "instruments" / "fibsem" / "prompt.md").write_text("words")
    (lab / "bad.yaml").write_text(f"hooks:\n  mine: {hook}\n")
    with pytest.raises(playbooks.PlaybookError, match=why):
        playbooks.load("bad", root)
    (lab / "clash.yaml").write_text(
        "hooks:\n  before_milling: {label: L, event: before, tools: proposal_decide}\n"
    )
    with pytest.raises(playbooks.PlaybookError, match="built-in"):
        playbooks.load("clash", root)


def test_a_playbook_names_its_scores_and_second_looks(lab, checkout):
    """What the review list scores and which decisions want a second look are
    the agent's rules, so a playbook says them; one that extends it may
    change a kind by name."""
    shipped = playbooks.load("autolamella", checkout)
    kinds = {k.name: k for k in shipped.scores}
    polishing = kinds["milling-polishing"]
    assert (polishing.score, polishing.part) == ("milling", "polishing")
    assert polishing.task_types == ("MILL_POLISHING",)
    assert [k.score for k in shipped.scores] == [
        "grid",
        "grid",
        "site",
        "site",
        "site",
        "milling",
        "milling",
    ]
    outcome = kinds["site-outcome"]
    assert outcome.task_types == ("MILL_POLISHING", "MILL_COINCIDENT")
    # The correlative playbook adds its FM parts to autolamella's.
    correlative = [
        k.name for k in playbooks.load("autolamella-correlative", checkout).scores
    ]
    assert correlative == list(kinds) + [
        "site-fm-target",
        "site-correlation",
        "milling-fm-check",
    ]
    assert [(look.task, look.kind) for look in shipped.second_look] == [
        ("setup", "alignment_area"),
        ("setup", "site_placement"),
    ]
    assert shipped.second_look[0].wants("Setup Lamella Position", "alignment_area")
    assert not shipped.second_look[0].wants("Rough Milling", "alignment_area")
    (lab / "mine.yaml").write_text(
        "extends: autolamella\nscores:\n  milling-polishing: "
        "{score: milling, label: Thin, item: lamella, on_fail: Why.}\n"
    )
    mine = {k.name: k for k in playbooks.load("mine", checkout).scores}
    assert list(mine) == [k.name for k in shipped.scores]
    thin = mine["milling-polishing"]
    assert thin.label == "Thin" and not thin.task_types
    assert not playbooks.load(playbooks.DEFAULT, checkout).scores


@pytest.mark.parametrize(
    "text, why",
    [
        (
            "scores: {milling-p: {score: milling, label: L, item: lamella}}",
            "needs its on_fail",
        ),
        ("scores: {Polish: {score: m, label: L, item: x, on_fail: y}}", "lower case"),
        (
            "scores: {m-p: {score: m, label: L, item: x, on_fail: y, gate: 1}}",
            "unknown gate",
        ),
        ("scores: {p: {label: L, item: x, on_fail: y}}", "needs its score"),
        ("scores: {p: {score: m, label: L, item: x, on_fail: y}}", "m-<part>"),
        ("scores: {m-p: {score: M, label: L, item: x, on_fail: y}}", "one lower case"),
        ("second_look: [{task: setup, kind: placement}]", "kind 'placement'"),
        ("second_look: [{task: '(', kind: alignment_area}]", "second_look task"),
        ("second_look: [setup]", "is {task, kind}"),
    ],
)
def test_a_playbooks_review_rules_are_checked_when_it_loads(lab, checkout, text, why):
    (lab / "bad.yaml").write_text(text + "\n")
    with pytest.raises(playbooks.PlaybookError, match=re.escape(why)):
        playbooks.load("bad", checkout)


def test_an_autolamella_session_can_move_on_to_correlative_lamellae(lab, checkout):
    loaded = _loaded("autolamella", checkout)
    reminders = playbooks.Reminders()
    reminders.set(playbooks.load("autolamella", checkout), "named at launch")
    control = harness_mod.PlaybookControl(reminders, checkout, loaded=loaded)
    said = control.set("autolamella-correlative", "named by the operator")
    assert not said.startswith("Refused"), said
    assert reminders.playbook.name == "autolamella-correlative"
    # A playbook that doesn't build on autolamella stays out.
    assert control.set("fibsem-experiment", "agent").startswith("Refused")
