"""Ablations: a short file naming a playbook and the part it leaves out,
built into each run's own playbook."""

import pytest
import yaml
from fastapi.testclient import TestClient

from fibsem.ai.agent import harness as harness_mod
from fibsem.ai.agent import playbooks
from fibsem.ai.evals.core import ablations, folders
from fibsem.ai.evals.core.serve import build_app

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
    written = yaml.safe_load((lab / "autolamella.yaml").read_text())
    # isolated: the only change, so the run loads no other playbook's skills
    assert written.pop("session") == {"isolated": True}
    assert written == yaml.safe_load(shipped.read_text())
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
            {"set": {"session": {"mode": "code", "fibsem_tools": "files"}}},
            lambda p: p.session.fibsem_tools == "files",
        ),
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


def test_a_run_loads_only_its_own_chain_not_the_playbooks_built_on_it(
    tmp_path, checkout
):
    _, lab, _ = _built(tmp_path, checkout, ablations.Ablation(playbook="autolamella"))
    loaded = harness_mod.session_names(
        checkout, playbooks.load("autolamella", checkout, lab=lab)
    )
    assert "autolamella" in loaded.skills
    assert "autolamella-correlative" not in loaded.skills
    # unisolated, the same playbook also loads those built on it
    shipped = harness_mod.session_names(
        checkout, playbooks.load("autolamella", checkout)
    )
    assert "autolamella-correlative" in shipped.skills


def test_an_ablation_on_the_base_takes_out_its_skills_and_rules(tmp_path, checkout):
    ablation = ablations.load(
        _file(
            tmp_path,
            "base-model",
            playbook=playbooks.DEFAULT,
            remove=["skills", "rules", "reminders"],
        )
    )
    _, lab, _ = _built(tmp_path, checkout, ablation)
    loaded = playbooks.load(playbooks.DEFAULT, checkout, lab=lab)
    assert loaded.skills == [] and loaded.rules == [] and loaded.hooks == []
    assert loaded.mcp == ["fibsem"] and "beam_acquire_image" in loaded.tools
    assert harness_mod.session_names(checkout, loaded).skills == []


def test_an_ablation_on_autolamella_keeps_the_base_skills(tmp_path, checkout):
    ablation = ablations.load(
        _file(tmp_path, "no-skills", playbook="autolamella", remove=["skills"])
    )
    _, lab, _ = _built(tmp_path, checkout, ablation)
    loaded = playbooks.load("autolamella", checkout, lab=lab)
    assert loaded.skills == ["fibsem-agent", "fibsem-microscope"]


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
        ({"playbook": "autolamella", "remove": {"reminders": None}}, "or is all"),
        ({"playbook": "fibsem-agent", "remove": ["mcp"]}, "a session needs it"),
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


def test_the_tab_routes_list_read_offer_and_save(tmp_path, checkout):
    home = tmp_path / "ablations"
    _file(home, "no-skills", playbook="autolamella", remove=["skills", "optional"])
    folders.add(home)
    client = TestClient(build_app(None, None))

    listed = client.get("/evals/ablations").json()["ablations"]
    assert [a["name"] for a in listed] == ["no-skills"]
    assert {d["field"] for d in listed[0]["differences"]} >= {"skills", "optional"}
    assert listed[0]["runs"] == [] and listed[0]["problem"] is None

    file = client.get("/evals/ablations/no-skills/file").json()
    assert file["data"]["remove"] == ["skills", "optional"]
    assert client.get("/evals/ablations/nope/file").status_code == 404

    offered = client.get("/evals/ablations/options?playbook=autolamella").json()
    assert "agents" in offered["fields"] and VERIFIER in offered["holds"]["agents"]
    assert "site" in offered["holds"]["reminders"]
    assert offered["now"]["mode"] == "files" and offered["now"]["knowledge"] == "on"
    assert offered["now"]["fibsem_tools"] == "all"
    assert offered["session"]["fibsem_tools"] == ["all", "files"]

    saved = client.post(
        "/evals/ablations/save",
        json={
            "name": "no-verifier",
            "was": "",
            "data": {"playbook": "autolamella", "remove": {"agents": [VERIFIER]}},
        },
    )
    assert saved.status_code == 200
    assert (home / f"no-verifier{ablations.SUFFIX}").is_file()

    refused = client.post(
        "/evals/ablations/save",
        json={
            "name": "bad",
            "was": "",
            "data": {"playbook": "autolamella", "remove": {"reminders": ["nope"]}},
        },
    )
    assert refused.status_code == 409 and "nope" in refused.json()["detail"]
    assert not (home / f"bad{ablations.SUFFIX}").exists()

    taken = client.post(
        "/evals/ablations/save",
        json={"name": "no-skills", "was": "", "data": {"playbook": "autolamella"}},
    )
    assert taken.status_code == 409 and "already" in taken.json()["detail"]

    renamed = client.post(
        "/evals/ablations/save",
        json={
            "name": "no-verifier-2",
            "was": "no-verifier",
            "data": {"playbook": "autolamella"},
        },
    )
    assert renamed.status_code == 200
    assert not (home / f"no-verifier{ablations.SUFFIX}").exists()
    assert (home / f"no-verifier-2{ablations.SUFFIX}").is_file()


def test_a_first_save_makes_the_ablations_folder_and_delete_takes_one_out(
    tmp_path, checkout
):
    cases = tmp_path / "evals" / "cases"
    cases.mkdir(parents=True)
    folders.add(cases)
    client = TestClient(build_app(None, None))

    saved = client.post(
        "/evals/ablations/save",
        json={"name": "full", "was": "", "data": {"playbook": "autolamella"}},
    )
    assert saved.status_code == 200
    made = tmp_path / "evals" / "ablations"
    assert (made / f"full{ablations.SUFFIX}").is_file()
    assert made.resolve() in folders.Folders().all()

    assert client.delete("/evals/ablations/full").status_code == 200
    assert not (made / f"full{ablations.SUFFIX}").exists()
    assert client.delete("/evals/ablations/full").status_code == 404


def test_the_base_offers_no_part_a_session_needs(checkout):
    offered = ablations.options(playbooks.DEFAULT, checkout)["fields"]
    assert "skills" in offered and "rules" in offered
    assert not {"instrument", "mcp", "session"} & set(offered)
