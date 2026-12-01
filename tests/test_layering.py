"""The core never imports the UI.

Headless runs, the App Server and the device server use the core with no Qt. A Qt
import inside it (even a guarded one) ties the core to the window, so the rule is
checked from source: no module in the core packages imports ``fibsem.ui``, an app's
``ui`` package, Qt or napari. Two more edges are kept as they are today: the UI reaches
hardware through the microscope, never a driver, an app's App Server routes never
import the UI, and the shared UI (``fibsem.ui``) never imports an app. Imports under ``if TYPE_CHECKING:`` don't run, so they are allowed.

Above that, the packages are layered (``LAYERS``), and no import points up them.
Only ``import`` statements are read: a module named in a string and loaded with
``importlib`` is not seen here (``test_app_words.py`` covers the app registries).
"""

import ast
from pathlib import Path

import pytest

import fibsem

FIBSEM = Path(fibsem.__file__).parent

HEADLESS = [
    "ai",
    "alignment",
    "autofunctions",
    "codec",
    "correlation",
    "detection",
    "devices",
    "drivers",
    "fm",
    "geometry",
    "imaging",
    "milling",
    "server",
    "services",
    "workflows",
]

UI_MODULES = (
    "fibsem.ui",
    "PyQt5",
    "PyQt6",
    "PySide6",
    "qtpy",
    "superqt",
    "napari",
)


def _core_files():
    for package in HEADLESS:
        yield from sorted((FIBSEM / package).rglob("*.py"))
    for app in sorted((FIBSEM / "applications").iterdir()):
        if app.is_dir():
            yield from sorted(
                path
                for path in app.rglob("*.py")
                if "ui" not in path.relative_to(app).parts[:1]
            )


def _is_ui(module: str) -> bool:
    if any(module == name or module.startswith(name + ".") for name in UI_MODULES):
        return True
    parts = module.split(".")
    return parts[:2] == ["fibsem", "applications"] and parts[3:4] == ["ui"]


def _ui_files():
    yield from sorted((FIBSEM / "ui").rglob("*.py"))
    for app in sorted((FIBSEM / "applications").glob("*/ui")):
        yield from sorted(app.rglob("*.py"))


def _is_driver(module: str) -> bool:
    return module == "fibsem.drivers" or module.startswith("fibsem.drivers.")


def _type_checking_only(tree: ast.AST) -> set:
    """The ids of the nodes under ``if TYPE_CHECKING:``, which never run."""
    return {
        id(child)
        for node in ast.walk(tree)
        if isinstance(node, ast.If) and "TYPE_CHECKING" in ast.dump(node.test)
        for child in ast.walk(node)
    }


def _imports(path: Path, banned):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    type_checking = _type_checking_only(tree)
    for node in ast.walk(tree):
        if id(node) in type_checking:
            continue
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names = [node.module]
        else:
            continue
        for name in names:
            if banned(name):
                yield f"{path.relative_to(FIBSEM.parent)}:{node.lineno} imports {name}"


def test_the_core_imports_no_ui():
    found = [line for path in _core_files() for line in _imports(path, _is_ui)]
    assert found == [], "\n".join(found)


def test_the_ui_imports_no_driver():
    found = [line for path in _ui_files() for line in _imports(path, _is_driver)]
    assert found == [], "\n".join(found)


def _is_app(module: str) -> bool:
    return module == "fibsem.applications" or module.startswith("fibsem.applications.")


def test_the_shared_ui_imports_no_app():
    found = [
        line
        for path in sorted((FIBSEM / "ui").rglob("*.py"))
        for line in _imports(path, _is_app)
    ]
    assert found == [], "\n".join(found)


def test_app_servers_import_no_ui():
    servers = sorted((FIBSEM / "applications").glob("*/server"))
    assert servers, "no app server package found"
    found = [
        line
        for server in servers
        for path in sorted(server.rglob("*.py"))
        for line in _imports(path, _is_ui)
    ]
    assert found == [], "\n".join(found)


# The domain code: everything but the App Server, its clients (``ai``, ``client``,
# ``gateway``, ``hub``) and the UI, with each app's code outside its server, UI and launch.
_NOT_DOMAIN = ("ai", "client", "gateway", "hub", "server", "ui", "applications")
_APP_HOSTING = ("server", "server.py", "ui", "launch.py")

# Who may import ``fibsem.server``, and why.
SERVER_IMPORTERS = {
    # AppSession is the composition root: it starts the server it hosts.
    "fibsem/workflows/session.py",
}


def _domain_files():
    yield from sorted(FIBSEM.glob("*.py"))
    for package in sorted(FIBSEM.iterdir()):
        if package.is_dir() and package.name not in _NOT_DOMAIN:
            yield from sorted(package.rglob("*.py"))
    for app in sorted((FIBSEM / "applications").iterdir()):
        if app.is_dir():
            yield from sorted(
                path
                for path in app.rglob("*.py")
                if path.relative_to(app).parts[0] not in _APP_HOSTING
            )


def _is_server(module: str) -> bool:
    return module == "fibsem.server" or module.startswith("fibsem.server.")


def _server_imports(paths):
    for path in paths:
        if path.relative_to(FIBSEM.parent).as_posix() not in SERVER_IMPORTERS:
            yield from _imports(path, _is_server)


def test_the_domain_imports_no_server():
    found = list(_server_imports(_domain_files()))
    assert found == [], "\n".join(found)


def test_the_ui_imports_no_server():
    found = list(_server_imports(_ui_files()))
    assert found == [], "\n".join(found)


def test_every_listed_server_importer_still_imports_it():
    stale = [
        name
        for name in sorted(SERVER_IMPORTERS)
        if not list(_imports(FIBSEM.parent / name, _is_server))
    ]
    assert stale == [], f"no longer import fibsem.server: {stale}"


@pytest.mark.parametrize(
    "module, ui",
    [
        ("fibsem.ui.notification_service", True),
        ("PyQt5.QtCore", True),
        ("PySide6.QtCore", True),
        ("napari", True),
        ("fibsem.applications.autolamella.ui.window", True),
        ("fibsem.uiutils", False),
        ("fibsem.services.milling", False),
    ],
)
def test_what_counts_as_ui(module, ui):
    assert _is_ui(module) is ui


# The layer order. A module may import its own group or a lower rank, never a
# higher one, and never another group of the same rank (the server and the
# client meet only in what both use, ``fibsem.api``). The longest matching
# prefix names a module's layer; anything unlisted is core. The agent may
# import the server core, which sits below it.
LAYERS = {
    "fibsem": ("core", 0),
    "fibsem.workflows": ("workflows", 1),
    "fibsem.api": ("api", 2),
    "fibsem.server": ("server", 3),
    "fibsem.client": ("client", 3),
    "fibsem.ai": ("agent", 4),
    "fibsem.server.agent": ("agent server", 5),
    "fibsem.gateway": ("gateway", 6),
    "fibsem.hub": ("hub", 7),
    # Sessions, alerts, apps, windows and launchers.
    "fibsem.ai.evals": ("top", 8),
    "fibsem.alerts": ("top", 8),
    "fibsem.applications": ("top", 8),
    "fibsem.cli": ("top", 8),
    "fibsem.gateway.ui": ("top", 8),
    "fibsem.hub.ui": ("top", 8),
    "fibsem.tools.desktop_launch": ("top", 8),
    "fibsem.ui": ("top", 8),
}

# Upward imports that are the design.
ALLOWED = {
    # A remote driver is a client of the Device Server it drives.
    ("fibsem/drivers/remote/devices.py", "fibsem.client.events"),
    ("fibsem/drivers/remote/devices.py", "fibsem.client.pairing"),
    ("fibsem/drivers/remote/devices.py", "fibsem.client.transport"),
    ("fibsem/drivers/remote/services.py", "fibsem.client.microscope"),
    # A program's entry point opens its own window when it has one.
    ("fibsem/gateway/launch.py", "fibsem.tools.desktop_launch"),
    ("fibsem/gateway/main.py", "fibsem.gateway.ui.window"),
    ("fibsem/hub/main.py", "fibsem.hub.ui.window"),
}

# Upward imports that exist today, each with the planned change that removes
# it. Remove an entry with the import; a stale entry fails. An entry is per
# file and module, so it also lets that file import more from that module.
_CORE_LEVEL_WORKFLOWS = "core-level modules move out of workflows"
_SESSIONS_FOLDER = "the agent's files module moves to the agent"
_AGENT_HOST = "the agent host's launcher moves to the gateway"
_API = "fibsem.api holds what both ends of the wire share"
_ACCESS = "the access rules and agent views move into the server"
_APP_SESSION = "AppSession moves to fibsem.applications"
_PC_RECORDS = "the list of this PC's sessions moves to the gateway"
_WHICH_SERVER = "design note: which server answers what"
KNOWN = {
    ("fibsem/analysis/tools.py", "fibsem.workflows.evidence"): _CORE_LEVEL_WORKFLOWS,
    (
        "fibsem/codec/upgrades/protocol.py",
        "fibsem.workflows.attention",
    ): _CORE_LEVEL_WORKFLOWS,
    ("fibsem/config.py", "fibsem.workflows.saved_format"): _CORE_LEVEL_WORKFLOWS,
    ("fibsem/milling/tasks.py", "fibsem.workflows.config_patch"): _CORE_LEVEL_WORKFLOWS,
    ("fibsem/ai/agent/session.py", "fibsem.server.agent.files"): _SESSIONS_FOLDER,
    ("fibsem/server/app_context.py", "fibsem.server.agent.files"): _WHICH_SERVER,
    ("fibsem/server/agent/process.py", "fibsem.gateway.child_secrets"): _AGENT_HOST,
    ("fibsem/client/app.py", "fibsem.ai.agent.catalog"): _API,
    ("fibsem/client/app.py", "fibsem.server.responses"): _API,
    ("fibsem/client/pairing.py", "fibsem.server.discovery"): _API,
    ("fibsem/client/pairing.py", "fibsem.server.operator_token"): _API,
    ("fibsem/client/remote_microscope.py", "fibsem.server.discovery"): _API,
    ("fibsem/client/tools.py", "fibsem.ai.agent.calls"): _API,
    ("fibsem/client/tools.py", "fibsem.ai.agent.catalog"): _API,
    ("fibsem/client/transport.py", "fibsem.server.discovery"): _API,
    ("fibsem/client/transport.py", "fibsem.server.images"): _API,
    ("fibsem/client/transport.py", "fibsem.server.leases"): _API,
    ("fibsem/client/transport.py", "fibsem.server.operator_token"): _API,
    ("fibsem/server/app_routes.py", "fibsem.ai.agent.calls"): _ACCESS,
    ("fibsem/server/auth.py", "fibsem.ai.agent.calls"): _ACCESS,
    ("fibsem/server/auth.py", "fibsem.ai.agent.levels"): _ACCESS,
    ("fibsem/server/devices.py", "fibsem.ai.agent.calls"): _ACCESS,
    ("fibsem/server/hosting.py", "fibsem.ai.agent.levels"): _ACCESS,
    ("fibsem/server/responses.py", "fibsem.ai.agent.library"): _ACCESS,
    ("fibsem/server/responses.py", "fibsem.ai.agent.recent"): _ACCESS,
    ("fibsem/server/responses.py", "fibsem.ai.agent.report"): _ACCESS,
    ("fibsem/server/server.py", "fibsem.ai.agent.blocklist"): _ACCESS,
    ("fibsem/server/server.py", "fibsem.ai.agent.calls"): _ACCESS,
    ("fibsem/records.py", "fibsem.ai.agent.manager"): _PC_RECORDS,
    ("fibsem/tools/bug_report.py", "fibsem.ai.agent.manager"): _WHICH_SERVER,
    ("fibsem/server/headless.py", "fibsem.server.agent.setup"): _APP_SESSION,
    ("fibsem/workflows/session.py", "fibsem.ai.agent.levels"): _APP_SESSION,
    ("fibsem/workflows/session.py", "fibsem.ai.agent.session"): _APP_SESSION,
    ("fibsem/workflows/session.py", "fibsem.alerts"): _APP_SESSION,
    ("fibsem/workflows/session.py", "fibsem.server.hosting"): _APP_SESSION,
    ("fibsem/workflows/session.py", "fibsem.server.devices"): _APP_SESSION,
    ("fibsem/server/app_context.py", "fibsem.server.agent.notes"): _WHICH_SERVER,
    ("fibsem/server/app_routes.py", "fibsem.server.agent.record"): _WHICH_SERVER,
    ("fibsem/server/app_routes.py", "fibsem.server.agent.unchecked"): _WHICH_SERVER,
    ("fibsem/server/notifications.py", "fibsem.alerts"): _WHICH_SERVER,
    ("fibsem/server/notifications.py", "fibsem.alerts.service"): _WHICH_SERVER,
    ("fibsem/server/notifications.py", "fibsem.alerts.slack"): _WHICH_SERVER,
    ("fibsem/server/server.py", "fibsem.server.agent.operator"): _WHICH_SERVER,
    ("fibsem/server/server.py", "fibsem.server.agent.requests"): _WHICH_SERVER,
    ("fibsem/server/server.py", "fibsem.server.agent.routes"): _WHICH_SERVER,
}


def layer_of(module: str):
    """The (group, rank) of *module*, by its longest listed prefix."""
    parts = module.split(".")
    for end in range(len(parts), 0, -1):
        found = LAYERS.get(".".join(parts[:end]))
        if found is not None:
            return found
    return None


def _module_of(path: Path) -> str:
    parts = list(path.relative_to(FIBSEM.parent).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _is_module(name: str) -> bool:
    base = FIBSEM.parent.joinpath(*name.split("."))
    return base.with_suffix(".py").is_file() or (base / "__init__.py").is_file()


def _imported(path: Path):
    """``(line, module)`` for each fibsem import in *path* that runs, inside
    functions too, with relative imports resolved and ``from a import b`` read
    as ``a.b`` when ``b`` is a module."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    type_checking = _type_checking_only(tree)
    module = _module_of(path)
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    for node in ast.walk(tree):
        if id(node) in type_checking:
            continue
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                up = package.split(".")[: len(package.split(".")) - node.level + 1]
                base = ".".join(up + ([base] if base else []))
            names = [
                f"{base}.{alias.name}" if _is_module(f"{base}.{alias.name}") else base
                for alias in node.names
            ]
        else:
            continue
        for name in dict.fromkeys(names):
            if name == "fibsem" or name.startswith("fibsem."):
                yield node.lineno, name


def _upward_imports():
    """``(file, module, line)`` for each import that points up the layers."""
    for path in sorted(FIBSEM.rglob("*.py")):
        source = layer_of(_module_of(path))
        name = path.relative_to(FIBSEM.parent).as_posix()
        for line, module in _imported(path):
            target = layer_of(module)
            if target[0] == source[0]:
                continue
            if target[1] < source[1]:
                continue
            yield name, module, line


def test_no_import_points_up_the_layers():
    found = sorted(
        f"{name}:{line} imports {module}"
        for name, module, line in _upward_imports()
        if (name, module) not in KNOWN and (name, module) not in ALLOWED
    )
    assert found == [], "\n".join(found)


def test_every_known_upward_import_is_still_there():
    seen = {(name, module) for name, module, _ in _upward_imports()}
    stale = sorted(
        f"{name} -> {module}" for name, module in KNOWN if (name, module) not in seen
    )
    stale += sorted(
        f"{name} -> {module}" for name, module in ALLOWED if (name, module) not in seen
    )
    assert stale == [], (
        "no longer imported; remove from KNOWN or ALLOWED:\n" + "\n".join(stale)
    )


@pytest.mark.parametrize(
    "module, group",
    [
        ("fibsem.microscope", "core"),
        ("fibsem.workflows.runner", "workflows"),
        ("fibsem.server.auth", "server"),
        ("fibsem.server.agent.routes", "agent server"),
        ("fibsem.ai.agent.levels", "agent"),
        ("fibsem.ai.evals.core.runner", "top"),
        ("fibsem.gateway.server", "gateway"),
        ("fibsem.gateway.ui.window", "top"),
        ("fibsem.applications.autolamella.workflow", "top"),
    ],
)
def test_what_layer_a_module_is_in(module, group):
    assert layer_of(module)[0] == group


def test_the_levels_import_without_fastapi():
    """The windows read the agent's levels, and core installs have no server extra."""
    import subprocess
    import sys

    code = (
        "import sys; import fibsem.ai.agent.levels; "
        "sys.exit(1 if 'fastapi' in sys.modules else 0)"
    )
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
