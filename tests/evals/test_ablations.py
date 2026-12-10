"""Ablations: a short file naming a playbook and the part it leaves out,
built into each run's own playbook."""

import pytest
import yaml

from fibsem.ai.agent import harness as harness_mod
from fibsem.ai.agent import playbooks
from fibsem.ai.evals.core import ablations

VERIFIER = "autolamella-verifier"


@pytest.fixture
def checkout():
    found = harness_mod.find_checkout()
    assert found is not None
    return found


def _file(folder, name, **data):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}{ablations.SUFFIX}"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def _built(tmp_path, checkout, ablation):
    home, keep = tmp_path / "home", tmp_path / "run" / ablations.KEPT
    record = ablations.build(ablation, home, checkout, keep)
    return record, home / "knowledge" / "playbooks", keep


def test_a_plain_run_writes_the_chain_unchanged_and_keeps_it_flat_too(
    tmp_path, checkout
):
    plain = ablations.Ablation(playbook="autolamella")
    record, lab, keep = _built(tmp_path, checkout, plain)
    assert set(record["files"]) == {"autolamella", "fibsem-agent"}
    assert record["mode"] == "files" and "name" not in record
    shipped = checkout / playbooks.PLAYBOOK_DIR / "autolamella.yaml"
    assert yaml.safe_load((lab / "autolamella.yaml").read_text()) == yaml.safe_load(
        shipped.read_text()
    )
    assert (keep / "autolamella.yaml").read_text() == (
        lab / "autolamella.yaml"
    ).read_text()
    flat = yaml.safe_load((keep / ablations.FLAT).read_text())
    # the base playbook's skills merged in, as the agent loads it
    assert flat["skills"][:2] == ["fibsem-agent", "fibsem-microscope"]
    assert "autolamella" in flat["skills"]


@pytest.mark.parametrize(
    "data, loaded",
    [
        (
            {"remove": ["skills", "optional"]},
            lambda p: (
                p.skills == ["fibsem-agent", "fibsem-microscope"] and not p.optional
            ),
        ),
        (
            {"set": {"session": {"knowledge": "off"}}},
            lambda p: p.session.knowledge == "off",
        ),
        ({"set": {"session": {"mode": "code"}}}, lambda p: p.session.mode == "code"),
        (
            {"remove": {"agents": [VERIFIER]}},
            lambda p: (
                VERIFIER not in p.all_agents()
                and "autolamella-reviewer" in p.all_agents()
            ),
        ),
        (
            {"remove": {"reminders": ["site"], "hooks": ["polishing_pass"]}},
            lambda p: (
                "site" not in [h.when for h in p.hooks]
                and "workflow_start" in [h.when for h in p.hooks]
                and "polishing_pass" not in p.defined
                and "polishing_pass" not in [h.when for h in p.hooks]
                and "setup_placement" in p.defined
            ),
        ),
        (
            {"remove": {"second_look": ["setup/alignment_area"], "skills": "all"}},
            lambda p: (
                [(s.task, s.kind) for s in p.second_look]
                == [("setup", "site_placement")]
                and "autolamella" not in p.skills
            ),
        ),
    ],
)
def test_an_ablation_loads_as_its_playbook_from_the_runs_lab(
    tmp_path, checkout, data, loaded
):
    ablation = ablations.load(
        _file(tmp_path / "ablations", "one", playbook="autolamella", **data)
    )
    _, lab, _ = _built(tmp_path, checkout, ablation)
    assert loaded(playbooks.load("autolamella", checkout, lab=lab))


def test_set_merges_into_the_session_rather_than_replacing_it(tmp_path, checkout):
    ablation = ablations.load(
        _file(
            tmp_path,
            "code",
            playbook="autolamella",
            set={"session": {"mode": "code"}},
        )
    )
    record, lab, keep = _built(tmp_path, checkout, ablation)
    assert record["mode"] == "code"
    data = yaml.safe_load((lab / "autolamella.yaml").read_text())
    assert data["session"]["mode"] == "code"
    flat = yaml.safe_load((keep / ablations.FLAT).read_text())
    assert flat["session"]["mode"] == "code"


def test_removing_a_subagent_reaches_the_whole_chain(tmp_path, checkout):
    ablation = ablations.load(
        _file(
            tmp_path,
            "no-verifier",
            playbook="autolamella-correlative",
            remove={"agents": [VERIFIER]},
        )
    )
    _, lab, _ = _built(tmp_path, checkout, ablation)
    for name in ("autolamella", "autolamella-correlative"):
        data = yaml.safe_load((lab / f"{name}.yaml").read_text())
        named = list(data.get("agents") or [])
        for entry in data.get("optional") or []:
            named += entry.get("agents") or []
        assert VERIFIER not in named


def test_an_ablation_is_found_by_name_and_kept_with_its_run(tmp_path, checkout):
    folder = tmp_path / "evals" / "ablations"
    _file(folder, "no-knowledge", playbook="autolamella", description="No KB.")
    _file(folder, "full", playbook="autolamella")
    found = ablations.find([folder], "no-knowledge")
    assert (found.name, found.description) == ("no-knowledge", "No KB.")
    assert [a.name for a in ablations.find_ablations([folder])] == [
        "full",
        "no-knowledge",
    ]
    by_file = ablations.find([], str(folder / "full.ablation.yaml"))
    assert by_file.name == "full"
    record, _, keep = _built(tmp_path, checkout, found)
    assert (record["name"], record["hash"]) == ("no-knowledge", found.hash)
    assert (keep / "no-knowledge.ablation.yaml").read_bytes() == (
        found.path.read_bytes()
    )
    with pytest.raises(ablations.AblationError, match="no ablation"):
        ablations.find([folder], "no-everything")


@pytest.mark.parametrize(
    "data, said",
    [
        ({"playbook": "autolamella", "without": ["skills"]}, "unknown field"),
        ({"remove": ["skills"]}, "playbook names"),
        ({"playbook": "autolamella", "remove": ["extends"]}, "can change"),
        ({"playbook": "autolamella", "set": {"session": {"speed": 2}}}, "no session"),
        ({"playbook": "autolamella", "remove": "skills"}, "list of names"),
    ],
)
def test_a_bad_file_says_why(tmp_path, data, said):
    with pytest.raises(ablations.AblationError, match=said):
        ablations.load(_file(tmp_path, "bad", **data))


@pytest.mark.parametrize(
    "data, said",
    [
        ({"playbook": "autolamella", "remove": ["plan"]}, "no plan"),
        (
            {"playbook": "autolamella", "remove": {"agents": ["nobody"]}},
            "no agents entry nobody",
        ),
        (
            {"playbook": "autolamella", "remove": {"reminders": ["nope"]}},
            "no reminders entry nope",
        ),
        ({"playbook": "missing"}, "no playbook"),
        (
            {"playbook": "autolamella", "set": {"session": {"mode": "fast"}}},
            "the ablated autolamella",
        ),
    ],
)
def test_a_change_the_playbook_cannot_take_stops_before_a_run(
    tmp_path, checkout, data, said
):
    ablation = ablations.load(_file(tmp_path, "bad", **data))
    with pytest.raises(ablations.AblationError, match=said):
        ablations.check(ablation, checkout)
