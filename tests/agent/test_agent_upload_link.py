"""The upload links an agent without a shell sends files to (`upload_link`)."""

import asyncio
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from fibsem.ai.agent import extra_mcp, upload_link

KEY = "k3y-s3cret"


def _answer(url, key=KEY, page="pg_1"):
    text = (
        f"URL: {url}\n  Key: {key}\n\n"
        f"curl -sS -T fsc.png -H 'X-Upload-Key: {key}' '{url}'\n"
        f"Page: {page}"
    )
    return [{"type": "text", "text": text}]


def _server(url="http://127.0.0.1:1/tools/notebook/mcp", tools=None):
    return extra_mcp.Server(
        "notebook",
        tools if tools is not None else ["search", "request_upload"],
        url=url,
    )


@pytest.fixture
def folder(tmp_path):
    root = tmp_path / "run"
    root.mkdir()
    (root / "fetched").mkdir()
    (root / "fetched" / "fsc.png").write_bytes(b"\x89PNG-bytes")
    return root


def _links(folder, url="http://127.0.0.1:1/tools/notebook/mcp", **kw):
    return upload_link.Links({"notebook": _server(url)}, folder, **kw)


class Stub(BaseHTTPRequestHandler):
    """A notebook that takes one upload, or answers as told."""

    calls = []
    answer = (
        201,
        {
            "message": "Attached fsc.png",
            "attachment": {"markdown": "![](/files/att_1/fsc.png)"},
            "entry": {"id": "ent_1"},
        },
    )
    redirect = None

    def do_PUT(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        type(self).calls.append(
            {"path": self.path, "key": self.headers.get("X-Upload-Key"), "body": body}
        )
        if type(self).redirect:
            self.send_response(307)
            self.send_header("Location", type(self).redirect)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        status, said = type(self).answer
        data = json.dumps(said).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture
def notebook(monkeypatch):
    for name in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        monkeypatch.delenv(name, raising=False)
    Stub.calls, Stub.redirect = [], None
    Stub.answer = (
        201,
        {
            "message": "Attached fsc.png",
            "attachment": {"markdown": "![](/files/att_1/fsc.png)"},
            "entry": {"id": "ent_1"},
        },
    )
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def _keep(links, url="https://notebook.public.example/api/uploads/upl_abc"):
    return links.keep("mcp__notebook__request_upload", _answer(url))


def test_a_servers_links_are_under_its_mcp_address():
    assert (
        upload_link.base("https://h/tools/notebook/mcp") == "https://h/tools/notebook"
    )
    assert upload_link.base("http://h:8080/mcp/") == "http://h:8080"
    assert upload_link.base("https://h/other") == "https://h"


def test_only_a_url_server_that_allows_request_upload_gives_links():
    assert upload_link.issuers({"notebook": _server()}) == {
        "notebook": ["request_upload"]
    }
    assert upload_link.issuers({"notebook": _server(tools=["search"])}) == {}
    every = extra_mcp.Server("notebook", [], url="https://h/mcp", every=True)
    assert upload_link.issuers({"notebook": every}) == {
        "notebook": ["request_upload", "request_paper_upload"]
    }
    command = extra_mcp.Server("notebook", ["request_upload"], command=["nb-mcp"])
    assert upload_link.issuers({"notebook": command}) == {}


def test_the_key_is_kept_from_the_agent_and_the_link_built_from_mcp_yaml(folder):
    links = _links(folder)
    seen = _keep(links)
    text = seen[0]["text"]
    assert KEY not in text
    assert "curl" not in text
    assert "upl_abc" in text and "Page: pg_1" in text
    held = links._held["upl_abc"]
    assert held.key == KEY
    # Sent to the address mcp.yaml gives, not the host the answer named.
    assert held.url == "http://127.0.0.1:1/tools/notebook/api/uploads/upl_abc"


def test_the_hook_replaces_the_answer_and_leaves_other_tools_alone(folder):
    links = _links(folder)
    hook = links.hook("mcp__fibsem_agent__upload_to_link")
    said = asyncio.run(
        hook(
            {
                "tool_name": "mcp__notebook__request_upload",
                "tool_response": _answer("https://x/api/uploads/upl_abc"),
            },
            "t1",
            None,
        )
    )
    out = said["hookSpecificOutput"]
    assert KEY not in json.dumps(out)
    assert "upload_to_link" in out["additionalContext"]
    other = {
        "tool_name": "mcp__notebook__search",
        "tool_response": _answer("https://x/api/uploads/upl_zz"),
    }
    assert asyncio.run(hook(other, "t2", None)) == {}
    assert "upl_zz" not in links._held
    assert links.matcher() == "mcp__(notebook)__(request_upload|request_paper_upload)"


def test_a_link_this_session_didnt_ask_for_is_refused(folder, notebook):
    links = _links(folder, notebook + "/mcp")
    said = asyncio.run(links.upload("upl_other", "fetched/fsc.png"))
    assert said.startswith("Refused") and "not an upload link this session" in said
    assert Stub.calls == []


def test_a_file_is_sent_once_with_its_key_and_the_answer_comes_back(folder, notebook):
    links = _links(folder, notebook + "/mcp")
    _keep(links)
    said = asyncio.run(links.upload("upl_abc", "fetched/fsc.png"))
    assert "Attached fsc.png" in said
    assert "/files/att_1/fsc.png" in said and "ent_1" in said
    (call,) = Stub.calls
    assert call == {
        "path": "/api/uploads/upl_abc",
        "key": KEY,
        "body": b"\x89PNG-bytes",
    }
    # Used: the link is gone.
    again = asyncio.run(links.upload("upl_abc", "fetched/fsc.png"))
    assert "not an upload link this session" in again


def test_a_refused_upload_says_why_and_the_link_can_be_tried_again(folder, notebook):
    links = _links(folder, notebook + "/mcp")
    _keep(links)
    Stub.answer = (
        400,
        {"error": {"code": "image_truncated", "message": "The image is cut short."}},
    )
    said = asyncio.run(links.upload("upl_abc", "fetched/fsc.png"))
    assert said == "Not sent (400 image_truncated): The image is cut short."
    assert "upl_abc" in links._held


def test_a_redirect_is_not_followed(folder, notebook):
    links = _links(folder, notebook + "/mcp")
    _keep(links)
    Stub.redirect = notebook + "/elsewhere"
    said = asyncio.run(links.upload("upl_abc", "fetched/fsc.png"))
    assert "redirect" in said
    assert [call["path"] for call in Stub.calls] == ["/api/uploads/upl_abc"]


def test_a_link_that_ran_out_is_refused(folder):
    now = [0.0]
    links = _links(folder, clock=lambda: now[0])
    _keep(links)
    now[0] = upload_link.LIFETIME_S + 1
    said = asyncio.run(links.upload("upl_abc", "fetched/fsc.png"))
    assert "run out" in said


def test_the_level_is_read_again_when_the_file_is_sent(folder):
    asked = []

    def gate(tool):
        asked.append(tool)
        return "it needs the agent at Drive"

    links = _links(folder, gate=gate)
    _keep(links)
    said = asyncio.run(links.upload("upl_abc", "fetched/fsc.png"))
    assert said == "Refused: it needs the agent at Drive"
    assert asked == ["mcp__notebook__request_upload"]


@pytest.mark.parametrize(
    "path", ["../secret.txt", "/etc/hostname", "fetched/missing.png", "."]
)
def test_only_a_file_in_the_sessions_folder_is_sent(folder, path):
    (folder.parent / "secret.txt").write_text("no")
    target, why = _links(folder).resolve(path)
    assert target is None and why.startswith("Refused")


def test_a_link_out_of_the_folder_is_refused(folder, tmp_path):
    ssh = tmp_path / "home" / ".ssh"
    ssh.mkdir(parents=True)
    (ssh / "id_ed25519").write_text("private")
    try:
        os.symlink(ssh / "id_ed25519", folder / "key.png")
        os.symlink(ssh, folder / "ssh")
    except OSError:
        pytest.skip("no symlinks here")
    links = _links(folder)
    for path in ("key.png", "ssh/id_ed25519", str(folder / "key.png")):
        target, why = links.resolve(path)
        assert target is None and why.startswith("Refused"), path


def test_a_file_too_big_for_a_link_is_refused(folder, monkeypatch):
    monkeypatch.setattr(upload_link, "MAX_BYTES", 4)
    target, why = _links(folder).resolve("fetched/fsc.png")
    assert target is None and "at most" in why


def test_paths_on_different_drives_are_refused(folder, monkeypatch):
    def commonpath(paths):
        raise ValueError("Paths don't have the same drive")

    monkeypatch.setattr(upload_link.os.path, "commonpath", commonpath)
    target, why = _links(folder).resolve("fetched/fsc.png")
    assert target is None and why.startswith("Refused")


def test_the_agent_is_told_only_when_a_server_gives_links():
    line = upload_link.prompt_line(
        {"notebook": _server()}, "mcp__fibsem_agent__upload_to_link"
    )
    assert "request_upload" in line and "upload_to_link" in line
    assert "never raw data" in line and "base64" in line
    assert upload_link.prompt_line({"notebook": _server(tools=["search"])}, "t") == ""


def _options(tmp_path, monkeypatch, tools):
    pytest.importorskip("claude_agent_sdk")
    from fibsem.ai.agent import harness as harness_mod
    from fibsem.ai.agent import playbooks

    monkeypatch.setenv("FIBSEM_HOME", str(tmp_path / "home"))
    (tmp_path / "home" / "agent").mkdir(parents=True)
    (tmp_path / "home" / "agent" / "mcp.yaml").write_text(
        f"notebook:\n  url: https://notebook.example/mcp\n  tools: [{tools}]\n",
        encoding="utf-8",
    )
    playbooks_dir = tmp_path / "home" / "knowledge" / "playbooks"
    playbooks_dir.mkdir(parents=True)
    (playbooks_dir / "with-notebook.yaml").write_text(
        "mcp: [notebook]\n", encoding="utf-8"
    )
    monkeypatch.setattr(extra_mcp, "hidden", lambda extras, secrets: [])
    checkout = harness_mod.find_checkout()
    return harness_mod.build_options(
        checkout,
        alarm=harness_mod.Alarm(),
        playbook=playbooks.load("with-notebook", checkout),
        cwd=tmp_path / "run",
    )


def test_the_tool_and_its_hook_are_on_only_when_a_server_gives_links(
    tmp_path, monkeypatch
):
    from fibsem.ai.agent.harness.settings import UPLOAD_TOOL

    options = _options(tmp_path, monkeypatch, "search, request_upload")
    assert UPLOAD_TOOL in options.allowed_tools
    (matcher,) = options.hooks["PostToolUse"]
    assert matcher.matcher == "mcp__(notebook)__(request_upload|request_paper_upload)"
    assert "upload_to_link" in options.system_prompt["append"]

    without = _options(tmp_path / "b", monkeypatch, "search")
    assert UPLOAD_TOOL not in without.allowed_tools
    assert "PostToolUse" not in (without.hooks or {})
    assert "upload_to_link" not in without.system_prompt["append"]
