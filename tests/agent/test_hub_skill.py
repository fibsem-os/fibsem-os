"""The Hub's how-to skill: who loads it, and that it names only what the pages show."""

import re
from pathlib import Path

from fibsem.ai.agent import harness as harness_mod
from fibsem.ai.agent import playbooks
from fibsem.ai.agent.harness.settings import HUB_SKILL
from fibsem.client.transport import VIA_HUB_ENV

ROOT = Path(__file__).resolve().parents[2]
SKILL = ROOT / ".claude" / "skills" / HUB_SKILL / "SKILL.md"


def _page_text() -> str:
    """Every string the Hub's pages and window could show."""
    files = [
        *(ROOT / "web" / "src").rglob("*.ts*"),
        ROOT / "fibsem" / "hub" / "ui" / "window.py",
    ]
    return "\n".join(path.read_text(encoding="utf-8") for path in files)


def test_every_label_the_skill_names_is_on_a_page():
    """A renamed button fails here until the skill says the new name."""
    labels = {
        " ".join(found.split())
        for found in re.findall(
            r"\*\*(.+?)\*\*", SKILL.read_text(encoding="utf-8"), re.DOTALL
        )
    }
    labels = {label for label in labels if re.search(r"[A-Za-z]", label)}
    assert len(labels) > 20
    pages = _page_text()
    assert sorted(label for label in labels if label not in pages) == []


def test_an_agent_with_no_instrument_loads_it(tmp_path, monkeypatch):
    monkeypatch.setenv("FIBSEM_HOME", str(tmp_path))
    monkeypatch.delenv(VIA_HUB_ENV, raising=False)
    checkout = harness_mod.find_checkout()
    plain = playbooks.load("plain", checkout)
    assert HUB_SKILL in harness_mod.session_names(checkout, plain).skills


def test_an_instruments_agent_loads_it_only_when_the_hub_runs_it(tmp_path, monkeypatch):
    monkeypatch.setenv("FIBSEM_HOME", str(tmp_path))
    monkeypatch.delenv(VIA_HUB_ENV, raising=False)
    checkout = harness_mod.find_checkout()
    assert HUB_SKILL not in harness_mod.session_names(checkout).skills
    monkeypatch.setenv(VIA_HUB_ENV, "1")
    assert harness_mod.session_names(checkout).skills.count(HUB_SKILL) == 1
