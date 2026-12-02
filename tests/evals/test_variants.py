"""Ablation variants: the run's playbook, written fresh with one thing taken out."""

import pytest
import yaml

from fibsem.ai.agent import harness as harness_mod
from fibsem.ai.agent import playbooks
from fibsem.ai.evals.core import variants


@pytest.fixture
def checkout():
    found = harness_mod.find_checkout()
    assert found is not None
    return found


def _written(tmp_path, checkout, variant, playbook="autolamella"):
    home, keep = tmp_path / "home", tmp_path / "run" / variants.KEPT
    record = variants.write(variant, playbook, home, checkout, keep)
    lab = home / "knowledge" / "playbooks"
    return record, lab, keep


def _agents(data):
    named = list(data.get("agents") or [])
    for entry in data.get("optional") or []:
        named += entry.get("agents") or []
    return named


def test_the_base_arm_writes_the_chain_unchanged_and_keeps_a_copy(tmp_path, checkout):
    record, lab, keep = _written(tmp_path, checkout, variants.BASE)
    assert set(record["files"]) == {"autolamella", "fibsem-agent"}
    assert record["mode"] == "files"
    shipped = checkout / playbooks.PLAYBOOK_DIR / "autolamella.yaml"
    assert yaml.safe_load((lab / "autolamella.yaml").read_text()) == yaml.safe_load(
        shipped.read_text()
    )
    assert (keep / "autolamella.yaml").read_text() == (
        lab / "autolamella.yaml"
    ).read_text()


def test_no_verifier_takes_the_verifier_out_of_the_whole_chain(tmp_path, checkout):
    _, lab, _ = _written(tmp_path, checkout, "no-verifier", "autolamella-correlative")
    for name in ("autolamella", "autolamella-correlative"):
        data = yaml.safe_load((lab / f"{name}.yaml").read_text())
        assert variants.VERIFIER not in _agents(data)
    data = yaml.safe_load((lab / "autolamella.yaml").read_text())
    assert "autolamella-reviewer" in _agents(data)  # only the one thing


def test_an_arm_loads_as_a_playbook_from_the_runs_lab(tmp_path, checkout, monkeypatch):
    for variant in variants.VARIANTS:
        # each run has its own home
        monkeypatch.setenv("FIBSEM_HOME", str(tmp_path / variant / "home"))
        _written(tmp_path / variant, checkout, variant)
        found = playbooks.load("autolamella", checkout)
        if variant == "no-verifier":
            assert variants.VERIFIER not in found.all_agents()
        elif variant == "no-workers":
            assert variants.WORKER not in found.all_agents()
        elif variant == "no-skills":
            assert found.skills == ["fibsem-agent", "fibsem-microscope"]
            assert not found.optional
        elif variant == "no-knowledge":
            assert found.session.knowledge == "off"
        elif variant == "code":
            assert found.session.mode == "code"


def test_the_code_arm_starts_in_code_mode(tmp_path, checkout):
    record, _, _ = _written(tmp_path, checkout, "code")
    assert record["mode"] == "code"


def test_an_unknown_arm_or_playbook_says_so(tmp_path, checkout):
    with pytest.raises(variants.VariantError, match="no variant"):
        _written(tmp_path, checkout, "no-everything")
    with pytest.raises(variants.VariantError, match="no playbook"):
        _written(tmp_path, checkout, variants.BASE, "missing")
