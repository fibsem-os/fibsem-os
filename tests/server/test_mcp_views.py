"""The MCP Apps view: which tools name it, and the resource a host reads."""

import asyncio

import pytest

pytest.importorskip("mcp")

from fibsem.ai.agent.mcp import views  # noqa: E402
from fibsem.ai.agent.mcp.server import ALWAYS_LOAD, build_mcp_server  # noqa: E402


class _NoClient:
    def request(self, *args, **kwargs):  # pragma: no cover - never called
        raise AssertionError("listing tools calls nothing")


def _tools(mcp):
    listed = asyncio.run(mcp.list_tools())
    return {t.name: t for t in getattr(listed, "tools", listed)}


def _meta(tool):
    return getattr(tool, "meta", None) or getattr(tool, "_meta", None) or {}


def test_the_view_is_built_and_committed():
    assert views.built(), "run `bun run build:views` in web/"


def test_only_the_viewed_tools_name_the_view():
    tools = _tools(build_mcp_server(_NoClient(), None))
    named = {n for n, t in tools.items() if _meta(t).get("ui")}
    assert named == set(views.VIEWED_TOOLS)
    for name in views.VIEWED_TOOLS:
        meta = _meta(tools[name])
        assert meta["ui"] == {"resourceUri": views.VIEW_URI}
        assert meta["ui/resourceUri"] == views.VIEW_URI


def test_a_viewed_tool_keeps_always_load():
    tools = _tools(build_mcp_server(_NoClient(), None, always_load=("proposal_list",)))
    meta = _meta(tools["proposal_list"])
    assert meta[ALWAYS_LOAD] is True
    assert meta["ui"]["resourceUri"] == views.VIEW_URI


def test_the_view_is_read_as_one_mcp_app_html_resource():
    mcp = build_mcp_server(_NoClient(), None)
    listed = asyncio.run(mcp.list_resources())
    found = [r for r in listed if str(r.uri) == views.VIEW_URI]
    assert len(found) == 1
    assert found[0].mime_type == views.MIME_TYPE
    contents = asyncio.run(mcp.read_resource(views.VIEW_URI))
    (content,) = list(contents)
    assert content.mime_type == views.MIME_TYPE
    assert content.content.lstrip().lower().startswith("<!doctype html>")
    # Everything inlined: a host's default policy loads nothing else.
    assert "<script src=" not in content.content
    assert 'rel="stylesheet" href=' not in content.content


def test_no_view_without_a_viewed_tool():
    class Recording:
        def __init__(self):
            self.added = []

        def add_resource(self, resource):
            self.added.append(resource)

    mcp = Recording()
    assert views.add_view(mcp, {"stage_get_position"}) is False
    assert mcp.added == []


class _Answers:
    """A client whose every call answers *data*."""

    def __init__(self, data):
        self.data = data

    def request(self, method, path, **kwargs):
        import copy

        import httpx

        return httpx.Response(
            200, json=copy.deepcopy(self.data), request=httpx.Request(method, path)
        )


def test_display_images_carry_no_base64_in_their_text():
    """Each preview is an image, and a device's that repeats SEM's is sent
    once: base64 in the text ran past a client's tool output limit."""
    import base64
    import json

    sem, fib, other = (base64.b64encode(b).decode() for b in (b"s", b"f", b"o"))
    data = {
        "sem": {"image_b64_jpeg": sem, "width": 2},
        "fib": {"image_b64_jpeg": fib, "width": 2},
        "fm": None,
        "fm_available": False,
        "devices": {
            "electron": {"image_b64_jpeg": sem},
            "camera": {"image_b64_jpeg": other},
        },
    }
    mcp = build_mcp_server(_Answers(data), None)
    result = asyncio.run(mcp.call_tool("app_get_display_images", {}))
    content = result[0] if isinstance(result, tuple) else result
    content = getattr(content, "content", content)
    text, *images = content
    assert [i.data for i in images] == [sem, fib, other]
    shown = json.loads(text.text)
    assert "image_b64_jpeg" not in text.text
    assert shown["sem"]["beam"] == "sem" and shown["sem"]["image_index"] == 0
    assert shown["devices"]["electron"] == {"same_as": "sem"}
    assert shown["devices"]["camera"] == {"image_index": 2}
