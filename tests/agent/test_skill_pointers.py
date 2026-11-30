"""Every pointer from one skill or agent to a section of a skill names a
section that exists: "fibsem-microscope's *Just before a mill*", "(autolamella,
*After every task*)" or a bare "*Setup*". A skill keeps one full rule in one
place and points to it from the others, so a renamed heading must not leave
the agent pointed at nothing."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / ".claude"
SKILLS = {
    p.parent.name: p.read_text(encoding="utf-8") for p in ROOT.glob("skills/*/SKILL.md")
}
AGENTS = {p.stem: p.read_text(encoding="utf-8") for p in ROOT.glob("agents/*.md")}
# Italic words that name something in the app, not a section.
NOT_SECTIONS = {"serve the microscope"}


def _norm(text: str) -> str:
    return text.strip().strip('"“”').rstrip(".:").strip('"“”').lower()


def _sections(text: str) -> set:
    """A skill's section names: its headings, its bold lead-ins and the
    italic labels that open a list item."""
    found = re.findall(r"^#{2,4}\s+(.+?)\s*$", text, re.M)
    found += re.findall(r"\*\*([^*\n]+?)\*\*", text)
    found += re.findall(r"^\s*(?:[-*]|\d+\.)\s+\*([^*\n]+)\*", text, re.M)
    return {_norm(name) for name in found}


def _resolves(name: str, sections: set) -> bool:
    name = _norm(name)
    return name in NOT_SECTIONS or any(
        s == name or s.startswith(name) for s in sections
    )


def test_every_named_pointer_names_a_section_of_that_skill():
    names = "|".join(sorted(map(re.escape, SKILLS), key=len, reverse=True))
    pointer = re.compile(rf"(?<![\w-])({names})(?:'s|,)\s+\*([^*\n]+)\*")
    broken = [
        (source, skill, section)
        for source, text in {**SKILLS, **AGENTS}.items()
        for skill, section in pointer.findall(text)
        if not _resolves(section, _sections(SKILLS[skill]))
    ]
    assert broken == []


def test_every_bare_pointer_names_a_section_of_some_skill():
    every = set().union(*(_sections(text) for text in SKILLS.values()))
    bare = re.compile(r"(?<![\w*])\*([A-Z][^*\n]{3,60})\*(?!\*)")
    broken = [
        (source, section)
        for source, text in {**SKILLS, **AGENTS}.items()
        for section in bare.findall(text)
        if not _resolves(section, every)
    ]
    assert broken == []
