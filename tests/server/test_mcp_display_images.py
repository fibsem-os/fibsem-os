"""app_get_display_images over the MCP server: what the agent is answered."""

import asyncio

import pytest

pytest.importorskip("mcp")

from fibsem.ai.agent.mcp.server import build_mcp_server  # noqa: E402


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
