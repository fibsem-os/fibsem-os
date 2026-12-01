"""An app's words stay in the app.

The generic layers (the servers, the agent's harness, the workflow core, the
gateway, the hub and the client) hold mechanisms; an app's workflow facts are
its own code's (its ``AppContext``, its tasks), and the agent's behaviour is
its playbook's, skills' and subagents' files. So no string in the generic
layers names an app's task type, or an app's own subagent or skill, and none
says "lamella" outside the app's own LAMELLAE part. Read from source: the
vocabulary is the apps' task types (``task_type`` on their tasks) and the
subagents and skills named after an app, so a new one is guarded as it lands.
Docstrings and comments may explain with an app's example; code may not use
one. What may stay is listed in ``ALLOWED``, each with its reason.
"""

import ast
import re
from pathlib import Path
from typing import Dict, Iterator, Set, Tuple

import fibsem

FIBSEM = Path(fibsem.__file__).parent
CHECKOUT = FIBSEM.parent

GENERIC = ("server", "ai/agent", "workflows", "gateway", "hub", "client")
# The tools' descriptions name lamellae where an example helps; they are read
# by the agent, so they are left to a pass of their own. The other rules
# still hold there.
WORDS_LEFT = ("ai/agent/catalog",)
WORD = re.compile(r"lamell", re.IGNORECASE)

# (file, the string as it stands) -> why it stays.
LAMELLAE_PART = "the LAMELLAE part's own route, tool or name (fibsem.server.parts)"
REGISTRY = "the built-in apps' registry, which names each app by design"
WIRE = "a run option's wire name, kept for saved runs and clients"
ALLOWED: Dict[Tuple[str, str], str] = {
    ("server/parts.py", "LAMELLAE"): LAMELLAE_PART,
    ("server/parts.py", "Lamellae"): LAMELLAE_PART,
    ("server/parts.py", "lamellae"): LAMELLAE_PART,
    ("server/app_routes.py", "/experiment/protocol/lamella_defaults"): LAMELLAE_PART,
    ("server/app_routes.py", "the lamella to animate"): LAMELLAE_PART,
    ("ai/agent/mcp/server.py", "protocol_set_lamella_defaults"): LAMELLAE_PART,
    ("ai/agent/subagents.py", "protocol_set_lamella_defaults"): LAMELLAE_PART,
    ("workflows/experiment.py", "autolamella"): REGISTRY,
    (
        "workflows/experiment.py",
        "fibsem.applications.autolamella.structures:Experiment",
    ): REGISTRY,
    ("workflows/runner.py", "autolamella"): REGISTRY,
    ("workflows/runner.py", "fibsem.applications.autolamella.workflows.runs:RUNS"): (
        REGISTRY
    ),
    ("workflows/saved_format.py", "autolamella"): (
        "the app every experiment written before the app tag was"
    ),
    ("workflows/runner.py", "lamellae_at_end"): WIRE,
    ("workflows/grid/runs.py", "lamellae_at_end"): WIRE,
}


def _apps():
    return sorted(
        path.name
        for path in (FIBSEM / "applications").iterdir()
        if path.is_dir() and (path / "__init__.py").exists()
    )


def task_types() -> Set[str]:
    """Every app's task types, as its tasks declare them."""
    found = set()
    for path in (FIBSEM / "applications").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (
                isinstance(node, ast.AnnAssign)
                and isinstance(node.target, ast.Name)
                and node.target.id == "task_type"
                and isinstance(node.value, ast.Constant)
            ):
                found.add(node.value.value)
    return found


def app_files() -> Set[str]:
    """The shipped subagents and skills named after an app (``autolamella-lead``)."""
    found = set()
    for kind in ("agents", "skills"):
        for path in (CHECKOUT / ".claude" / kind).iterdir():
            name = path.stem if path.suffix == ".md" else path.name
            if any(name.startswith(f"{app}-") for app in _apps()):
                found.add(name)
    return found


def _strings(path: Path) -> Iterator[Tuple[int, str]]:
    """The file's string constants, but its docstrings."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    docs = set()
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if (
            isinstance(
                node,
                (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef),
            )
            and body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            docs.add(id(body[0].value))
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in docs
        ):
            yield node.lineno, node.value


def found() -> Dict[Tuple[str, str], str]:
    """(file, string) -> the rule it breaks, across the generic layers."""
    types = task_types()
    names = app_files()
    named = re.compile(r"\b(" + "|".join(map(re.escape, sorted(types))) + r")\b")
    hits: Dict[Tuple[str, str], str] = {}
    for folder in GENERIC:
        for path in sorted((FIBSEM / folder).rglob("*.py")):
            rel = path.relative_to(FIBSEM).as_posix()
            words_checked = not rel.startswith(WORDS_LEFT)
            for line, text in _strings(path):
                if named.search(text):
                    rule = f"line {line}: an app's task type"
                elif any(name in text for name in names):
                    rule = f"line {line}: an app's own subagent or skill"
                elif words_checked and WORD.search(text):
                    rule = f"line {line}: an app's word"
                else:
                    continue
                hits.setdefault((rel, text), rule)
    return hits


def test_the_vocabulary_is_read_from_the_apps():
    assert {"MILL_POLISHING", "SELECT_MILLING_POSITION"} <= task_types()
    assert "autolamella-verifier" in app_files()


def test_no_generic_layer_uses_an_apps_words():
    leaks = {key: rule for key, rule in found().items() if key not in ALLOWED}
    assert not leaks, "\n".join(
        f"fibsem/{path} {rule}: {text[:80]!r}" for (path, text), rule in leaks.items()
    )


def test_every_allowed_string_is_still_there():
    stale = set(ALLOWED) - set(found())
    assert not stale, f"no longer found, take them off ALLOWED: {sorted(stale)}"
