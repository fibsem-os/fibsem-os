"""What an agent on the hub PC may be given beyond its folder: the data
folders, the allowed sites, connectors and code mode, and every refusal."""

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from fibsem.ai.agent import code_mode, extra_mcp
from fibsem.gateway.gateway import GatewayRefused
from fibsem.hub import agent_settings
from fibsem.hub.hub import Hub
from fibsem.hub.server import build_hub_app, hub_auth
from fibsem.server.pairing import OPERATOR as OPERATOR_ROLE

OPERATOR = {"Authorization": "Bearer operator-token"}


@pytest.fixture
def lab(tmp_path, monkeypatch):
    hub = Hub(file=tmp_path / "hub.yaml", tokens=tmp_path / "hub")
    monkeypatch.setattr(
        extra_mcp, "usable", lambda file=None: ({"notebook": object()}, [])
    )
    monkeypatch.setattr(agent_settings.sys, "platform", "linux")
    data = tmp_path / "data"
    data.mkdir()
    other = tmp_path / "other"
    other.mkdir()
    return SimpleNamespace(data=data, other=other, tmp=tmp_path, hub=hub)


def _ready(lab, sites=("pypi.org",)):
    return agent_settings.save(
        lab.hub,
        {
            "data_folders": [str(lab.data)],
            "allowed_sites": list(sites),
            "offered": True,
        },
    )


def _refused(lab, asked):
    with pytest.raises(GatewayRefused) as refused:
        agent_settings.launch(lab.hub, asked)
    return refused.value


def test_nothing_is_offered_until_it_is_switched_on_at_the_hub_pc(lab):
    shown = agent_settings.read(lab.hub)
    assert shown["offered"] is False and shown["data_folders"] == []
    assert shown["allowed_sites"] == [] and shown["connectors"] == ["notebook"]
    # A start that asks for nothing is as it ever was.
    assert agent_settings.launch(lab.hub, None) == ([], {})
    assert agent_settings.launch(lab.hub, {"code": False, "connectors": []}) == ([], {})
    agent_settings.save(
        lab.hub, {"data_folders": [str(lab.data)], "allowed_sites": ["pypi.org"]}
    )
    for asked in (
        {"folder": str(lab.data)},
        {"connectors": ["notebook"]},
        {"code": True},
        {"code": True, "network": True},
    ):
        assert _refused(lab, asked).error_type == "not_offered"


def test_a_start_is_given_what_it_asked_for_from_the_lists(lab):
    _ready(lab, ["pypi.org", "*.example.org"])
    args, said = agent_settings.launch(
        lab.hub,
        {
            "folder": str(lab.data),
            "connectors": ["notebook"],
            "code": True,
            "network": True,
        },
    )
    assert args == [
        "--code",
        "--allow-site",
        "pypi.org",
        "--allow-site",
        "*.example.org",
        "--read",
        str(lab.data),
        "--connector",
        "notebook",
    ]
    assert said == {
        "code": True,
        "network": True,
        "sites": ["pypi.org", "*.example.org"],
        "folders": [{"path": str(lab.data), "write": False}],
        "connectors": ["notebook"],
    }
    # What the record says starts it the same way again.
    assert agent_settings.launch(lab.hub, said) == (args, said)
    # Without code mode: files in its own folder, and no network.
    args, said = agent_settings.launch(lab.hub, {"folder": str(lab.data)})
    assert args == ["--files", "--read", str(lab.data)]
    assert said == {"folders": [{"path": str(lab.data), "write": False}]}
    # A start before several folders, one named "folder", starts the same way.
    assert agent_settings.launch(lab.hub, {"folder": str(lab.data)})[0] == args
    # Code mode alone has no network.
    assert agent_settings.launch(lab.hub, {"code": True}) == (
        ["--code"],
        {"code": True},
    )


def test_a_folder_outside_the_list_is_refused(lab):
    _ready(lab)
    for folder in (str(lab.other), str(lab.data / "deeper"), str(lab.tmp), "/"):
        refused = _refused(lab, {"folder": folder})
        assert refused.error_type == "folder_not_listed" and refused.status == 403
    # A listed folder that has gone since is said, not passed on.
    lab.data.rmdir()
    assert _refused(lab, {"folder": str(lab.data)}).error_type == "no_folder"


def test_a_site_that_is_not_allowed_is_refused(lab):
    _ready(lab)
    refused = _refused(lab, {"code": True, "network": True, "sites": ["github.com"]})
    assert refused.error_type == "site_not_allowed" and refused.status == 403
    assert "github.com" in str(refused)
    # Network is the sandbox's: never without code mode.
    assert _refused(lab, {"network": True}).error_type == "network_needs_code"
    agent_settings.save(lab.hub, {"allowed_sites": []})
    assert _refused(lab, {"code": True, "network": True}).error_type == "no_sites"


@pytest.mark.parametrize(
    "site",
    [
        "localhost",
        "127.0.0.1",
        "10.0.0.5",
        "192.168.1.20",
        "[::1]",
        "scope-1",
        "microscope.local",
        "hub.internal",
        "nas.lan",
        "app.localhost",
    ],
)
def test_a_local_address_is_never_an_allowed_site(lab, site):
    with pytest.raises(GatewayRefused) as refused:
        agent_settings.save(lab.hub, {"allowed_sites": ["pypi.org", site]})
    assert refused.value.error_type == "local_address"
    assert agent_settings.read(lab.hub)["allowed_sites"] == []
    # One written into the file by hand is refused at the start too.
    lab.hub.set_settings(allowed_sites=[site], offer_agent_settings=True)
    assert _refused(lab, {"code": True, "network": True}).error_type == "local_address"


@pytest.mark.parametrize(
    "site", ["http://pypi.org", "pypi.org:443", "pypi.org/simple", "", "a b.org"]
)
def test_a_site_is_a_host_name(lab, site):
    with pytest.raises(GatewayRefused) as refused:
        agent_settings.save(lab.hub, {"allowed_sites": [site]})
    assert refused.value.error_type == "bad_site"


def test_a_data_folder_is_one_folder_on_this_pc(lab):
    from pathlib import Path

    for folder in (str(lab.tmp / "missing"), "", str(Path.home()), "/"):
        with pytest.raises(GatewayRefused) as refused:
            agent_settings.save(lab.hub, {"data_folders": [folder]})
        assert refused.value.error_type == "bad_folder", folder
    with pytest.raises(GatewayRefused) as refused:
        agent_settings.save(lab.hub, {"anything": 1})
    assert refused.value.error_type == "unknown_field"


@pytest.fixture
def home(lab, monkeypatch):
    """A home folder with keys, and fibsemOS's own folder with its data."""
    from pathlib import Path

    home = lab.tmp / "home"
    for folder in (
        ".ssh",
        ".claude/skills",
        ".fibsem/hub/sessions/s-1/work",
        ".fibsem/agent/sessions",
        ".fibsem/remote",
        ".fibsem/config",
        ".fibsem/experiments/one",
        ".fibsem/log",
        "data/.fibsem",
    ):
        (home / folder).mkdir(parents=True)
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.delenv("FIBSEM_HOME", raising=False)
    return home


@pytest.mark.parametrize(
    "folder",
    [
        ".ssh",
        ".claude",
        ".claude/skills",
        ".fibsem",
        ".fibsem/hub",
        ".fibsem/agent",
        ".fibsem/remote",
        ".fibsem/config",
    ],
)
def test_keys_tokens_and_settings_are_never_a_data_folder(lab, home, folder):
    with pytest.raises(GatewayRefused) as refused:
        agent_settings.save(lab.hub, {"data_folders": [str(home / folder)]})
    assert refused.value.error_type == "bad_folder"


@pytest.mark.parametrize("folder", [".ssh", ".claude/skills", ".fibsem/config"])
def test_fibsem_agent_refuses_them_too(home, folder):
    work = home / "data" / "work"
    work.mkdir()
    for flag in ("read", "write"):
        given = {flag: [str(home / folder)]}
        with pytest.raises(ValueError, match=f"--{flag} "):
            code_mode.grants(
                given.get("read", []), [], work, False, given.get("write", [])
            )


def test_fibsem_agent_reads_fibsemos_own_data_and_never_writes_it(home):
    work = home / "data" / "work"
    work.mkdir()
    log = str(home / ".fibsem" / "log")
    assert code_mode.grants([log], [], work, False).read == (
        (home / ".fibsem" / "log").resolve(),
    )
    with pytest.raises(ValueError, match="only read"):
        code_mode.grants([], [], work, False, [log])


def test_a_link_to_such_a_folder_is_refused_as_the_folder_is(lab, home):
    (home / "data" / "keys").symlink_to(home / ".ssh")
    with pytest.raises(GatewayRefused):
        agent_settings.save(lab.hub, {"data_folders": [str(home / "data" / "keys")]})


@pytest.mark.parametrize(
    "folder",
    [
        ".fibsem/experiments",
        ".fibsem/experiments/one",
        ".fibsem/log",
        ".fibsem/agent/sessions",
        ".fibsem/hub/sessions/s-1",
    ],
)
def test_fibsemos_own_data_is_read_and_never_written(lab, home, folder):
    listed = str(home / folder)
    assert agent_settings.save(lab.hub, {"data_folders": [listed]})["data_folders"] == [
        listed
    ]
    with pytest.raises(GatewayRefused) as refused:
        agent_settings.save(lab.hub, {"writable_folders": [listed]})
    assert refused.value.error_type == "read_only_folder"
    assert agent_settings.read(lab.hub)["writable_folders"] == []


def test_a_folder_elsewhere_by_the_same_name_is_a_data_folder(lab, home):
    listed = str(home / "data" / ".fibsem")
    shown = agent_settings.save(
        lab.hub, {"data_folders": [listed], "writable_folders": [listed]}
    )
    assert shown["writable_folders"] == [listed]


def test_the_state_root_is_guarded_wherever_it_is(lab, home, monkeypatch):
    root = lab.tmp / "state"
    (root / "knowledge").mkdir(parents=True)
    monkeypatch.setenv("FIBSEM_HOME", str(root))
    for folder in (root, lab.tmp):
        with pytest.raises(GatewayRefused):
            agent_settings.save(lab.hub, {"data_folders": [str(folder)]})
    agent_settings.save(lab.hub, {"data_folders": [str(root / "knowledge")]})


def test_a_folder_listed_before_it_was_refused_is_no_longer_given(lab, home):
    lab.hub.set_settings(
        data_folders=[str(home / ".fibsem"), str(lab.data)],
        writable_folders=[str(home / ".fibsem")],
    )
    shown = agent_settings.read(lab.hub)
    assert shown["data_folders"] == [str(lab.data)] and shown["writable_folders"] == []


def test_a_connector_that_is_not_usable_and_a_pc_with_no_sandbox_are_refused(
    lab, monkeypatch
):
    _ready(lab)
    assert _refused(lab, {"connectors": ["nope"]}).error_type == "no_connector"
    monkeypatch.setattr(agent_settings.sys, "platform", "win32")
    assert agent_settings.read(lab.hub)["code_mode"] is False
    assert _refused(lab, {"code": True}).error_type == "no_sandbox"


def test_the_settings_are_changed_only_at_the_hub_pc(lab):
    token_file = lab.tmp / "operator-token.json"
    token_file.write_text('{"token": "operator-token"}')
    auth = hub_auth(token_file, lab.tmp / "paired.json")
    _, paired = auth.pairing.tokens.add("laptop", role=OPERATOR_ROLE)
    browser = {"Authorization": f"Bearer {paired}"}
    client = TestClient(build_hub_app(lab.hub, auth))
    assert client.get("/hub/agent-settings").status_code == 401
    body = {
        "data_folders": [str(lab.data)],
        "allowed_sites": ["PyPI.org"],
        "offered": True,
    }
    refused = client.put("/hub/agent-settings", json=body, headers=browser)
    assert refused.status_code == 403
    assert refused.json()["detail"]["error_type"] == "at_this_pc_only"
    saved = client.put("/hub/agent-settings", json=body, headers=OPERATOR)
    assert saved.status_code == 200
    assert saved.json()["allowed_sites"] == ["pypi.org"] and saved.json()["offered"]
    shown = client.get("/hub/agent-settings", headers=browser).json()
    assert shown["data_folders"] == [str(lab.data)] and shown["at_this_pc"] is False
    local = client.put(
        "/hub/agent-settings", json={"allowed_sites": ["localhost"]}, headers=OPERATOR
    )
    assert local.status_code == 422
    assert local.json()["detail"]["error_type"] == "local_address"
    # Kept in the Hub's own file, beside its list of instruments.
    kept = Hub(file=lab.tmp / "hub.yaml", tokens=lab.tmp / "hub").settings()
    assert kept["allowed_sites"] == ["pypi.org"]
    assert kept["offer_agent_settings"] is True


def test_a_folder_is_read_only_unless_the_hub_says_it_may_be_written(lab):
    _ready(lab)
    assert agent_settings.read(lab.hub)["writable_folders"] == []
    args, said = agent_settings.launch(lab.hub, {"folder": str(lab.data)})
    assert args == ["--files", "--read", str(lab.data)]
    assert said["folders"] == [{"path": str(lab.data), "write": False}]
    # Only a listed folder, and only by the Hub's settings: never by a start.
    with pytest.raises(GatewayRefused) as refused:
        agent_settings.save(lab.hub, {"writable_folders": [str(lab.other)]})
    assert refused.value.error_type == "folder_not_listed"
    args, said = agent_settings.launch(
        lab.hub, {"folder": str(lab.data), "write": True}
    )
    assert "--write" not in args and not said["folders"][0]["write"]
    shown = agent_settings.save(lab.hub, {"writable_folders": [str(lab.data)]})
    assert shown["writable_folders"] == [str(lab.data)]
    args, said = agent_settings.launch(lab.hub, {"folder": str(lab.data), "code": True})
    assert args == ["--code", "--write", str(lab.data)]
    assert said == {"code": True, "folders": [{"path": str(lab.data), "write": True}]}
    # Read only again: a resume is checked against the settings as they are.
    agent_settings.save(lab.hub, {"writable_folders": []})
    args, again = agent_settings.launch(lab.hub, said)
    assert args == ["--code", "--read", str(lab.data)]
    assert not again["folders"][0]["write"]
    # A folder taken off the list is not writable when it is listed again.
    agent_settings.save(lab.hub, {"writable_folders": [str(lab.data)]})
    agent_settings.save(lab.hub, {"data_folders": []})
    shown = agent_settings.save(lab.hub, {"data_folders": [str(lab.data)]})
    assert shown["writable_folders"] == []


def test_the_sandbox_lets_a_folder_given_to_write_be_written(tmp_path):
    work, data, out = (tmp_path / name for name in ("work", "data", "out"))
    for folder in (work, data, out):
        folder.mkdir()
    given = code_mode.grants([str(data)], [], work, True, [str(out)])
    assert given.read == (data.resolve(),) and given.write == (out.resolve(),)
    made = code_mode.settings(work, {}, True, given)
    files = made["sandbox"]["filesystem"]
    assert str(out.resolve()) in files["allowRead"]
    assert files["allowWrite"] == [str(out.resolve())]
    assert str(out.resolve()) not in files["denyWrite"]
    assert str(data.resolve()) in files["denyWrite"]
    # Both are working folders, or the CLI's file tools read neither; the
    # one given only to read is denied to Edit and to the sandbox.
    assert made["permissions"]["additionalDirectories"] == [
        str(data.resolve()),
        str(out.resolve()),
    ]
    deny = made["permissions"]["deny"]
    assert f"Edit({code_mode._rule(data.resolve())})" in deny
    assert f"Edit({code_mode._rule(out.resolve())})" not in deny
    allowed = code_mode.allowed_tools(work, True, given)
    assert f"Edit({code_mode._rule(out.resolve())})" in allowed
    assert f"Read({code_mode._rule(out.resolve())})" in allowed
    assert "read and write" in code_mode.prompt(work, True, False, given)
    assert "reads and writes" in code_mode.describe(work, True, given)
    # With none to write, nothing more is writable.
    plain = code_mode.settings(work, {}, True, code_mode.grants([], [], work, True))
    assert "allowWrite" not in plain["sandbox"]["filesystem"]
    with pytest.raises(ValueError, match="read, or read and written"):
        code_mode.grants([str(data)], [], work, True, [str(data)])
    with pytest.raises(ValueError, match="must be apart"):
        code_mode.grants([], [], work, True, [str(work)])


def test_the_sandbox_gets_the_folder_read_only_and_only_the_sites(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    data = tmp_path / "data"
    data.mkdir()
    given = code_mode.grants([str(data)], ["PyPI.org"], work, True)
    assert given == code_mode.Grants((data.resolve(),), ("pypi.org",))
    made = code_mode.settings(work, {}, True, given)
    sandbox = made["sandbox"]
    assert sandbox["enabled"] and sandbox["failIfUnavailable"]
    assert sandbox["allowUnsandboxedCommands"] is False
    assert sandbox["network"] == {"allowedDomains": ["pypi.org"]}
    assert str(data.resolve()) in sandbox["filesystem"]["allowRead"]
    assert str(data.resolve()) in sandbox["filesystem"]["denyWrite"]
    rule = code_mode._rule(data.resolve())
    assert f"Edit({rule})" in made["permissions"]["deny"]
    # A working folder, or the CLI's file tools refuse to read it; never
    # written all the same.
    assert made["permissions"]["additionalDirectories"] == [str(data.resolve())]
    allowed = code_mode.allowed_tools(work, True, given)
    assert f"Read({rule})" in allowed and f"Edit({rule})" not in allowed
    # With nothing given, no network at all, as before.
    assert code_mode.settings(work, {}, True)["sandbox"]["network"] == {
        "allowedDomains": []
    }
    # Sites are the sandbox's; the folders stay apart.
    with pytest.raises(ValueError, match="add --code"):
        code_mode.grants([], ["pypi.org"], work, False)
    with pytest.raises(ValueError, match="must be apart"):
        code_mode.grants([str(work / "..")], [], work, True)
    with pytest.raises(ValueError, match="local address"):
        code_mode.grants([], ["localhost"], work, True)


def test_folders_and_code_execution_are_switched_on_apart(lab):
    agent_settings.save(
        lab.hub,
        {
            "data_folders": [str(lab.data)],
            "allowed_sites": ["pypi.org"],
            "offered": True,
        },
    )
    # A Hub from before the switch was split offers code with the rest.
    assert agent_settings.read(lab.hub)["code_offered"] is True
    agent_settings.save(lab.hub, {"code_offered": False})
    args, _ = agent_settings.launch(lab.hub, {"folder": str(lab.data)})
    assert args == ["--files", "--read", str(lab.data)]
    assert _refused(lab, {"code": True}).error_type == "not_offered"
    agent_settings.save(lab.hub, {"offered": False, "code_offered": True})
    assert agent_settings.launch(lab.hub, {"code": True})[0] == ["--code"]
    assert _refused(lab, {"folder": str(lab.data)}).error_type == "not_offered"
    with pytest.raises(GatewayRefused):
        agent_settings.save(lab.hub, {"code_offered": "yes"})


def test_the_picker_lists_folders_and_never_opens_keys_or_settings(home):
    (home / "data" / "papers").mkdir(parents=True)
    (home / "notes.txt").write_text("a file")
    found = agent_settings.browse(None)
    assert found["path"] == str(home)
    rows = {row["name"]: row for row in found["folders"]}
    assert "notes.txt" not in rows, "folders only"
    assert rows["data"]["closed"] is None and rows["data"]["refused"] is None
    for name in (".ssh", ".claude", ".fibsem"):
        assert rows[name]["closed"] and rows[name]["refused"]
    # The home folder opens, but is never a data folder itself.
    assert found["refused"]
    labels = [one["label"] for one in found["shortcuts"]]
    assert labels[0] == "Home" and labels[-1] == "Computer"
    assert "Experiments" in labels
    inside = agent_settings.browse(str(home / ".fibsem" / "experiments"))
    assert inside["refused"] is None
    for folder in (".ssh", ".fibsem", ".fibsem/hub"):
        with pytest.raises(GatewayRefused) as refused:
            agent_settings.browse(str(home / folder))
        assert refused.value.error_type == "closed_folder"


def test_only_whoever_may_change_the_list_sees_the_folders(lab):
    token_file = lab.tmp / "operator-token.json"
    token_file.write_text('{"token": "operator-token"}')
    auth = hub_auth(token_file, lab.tmp / "paired.json")
    _, paired = auth.pairing.tokens.add("laptop", role=OPERATOR_ROLE)
    client = TestClient(build_hub_app(lab.hub, auth))
    asked = {"params": {"path": str(lab.tmp)}}
    assert client.get("/hub/folders", **asked).status_code == 401
    browser = client.get(
        "/hub/folders", headers={"Authorization": f"Bearer {paired}"}, **asked
    )
    assert browser.status_code == 403
    shown = client.get("/hub/folders", headers=OPERATOR, **asked).json()
    assert {row["name"] for row in shown["folders"]} >= {"data", "other"}
