"""Views for MCP Apps hosts: a tool's answer drawn in the chat, not only read.

A host that renders MCP Apps (``io.modelcontextprotocol/ui``) shows the tools
in `VIEWED_TOOLS` with one HTML view (`VIEW_URI`): the images an image tool
answers, and each pending proposal with its reference image and buttons that
decide it. Every other host ignores the tool's ``_meta`` and reads the same
answer as text, so nothing changes for it.

The view holds no token and reaches nothing itself: its buttons call
``proposal_decide`` through the host, on the caller's own MCP session, so the
gateway and the App Server check the call as any call of that agent's (its
slot and its level). A click is recorded as the agent's decision.

The view is built from ``web/`` (``bun run build:views``) into one file with
everything inlined, ``views/view.html``. Without it, no tool carries a view.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

__all__ = ["MIME_TYPE", "VIEW_URI", "VIEWED_TOOLS", "add_view", "tool_meta"]

VIEW_URI = "ui://fibsem/view.html"
MIME_TYPE = "text/html;profile=mcp-app"
# The view file, built from web/ and committed.
VIEW_FILE = Path(__file__).parent / "views" / "view.html"
# The tools whose answer the view draws.
VIEWED_TOOLS = frozenset(
    {"app_get_display_images", "item_draw_milling", "proposal_list"}
)


def built() -> bool:
    return VIEW_FILE.is_file()


def tool_meta(name: str) -> Optional[dict]:
    """The ``_meta`` naming the view for tool *name*, or None for a tool
    without one. Both spellings: hosts read the nested one, and older ones
    the flat key."""
    if name not in VIEWED_TOOLS or not built():
        return None
    return {"ui": {"resourceUri": VIEW_URI}, "ui/resourceUri": VIEW_URI}


def add_view(mcp, offered) -> bool:
    """Add the view to *mcp* as a resource when any tool in *offered* uses
    it; whether it was added."""
    if not built() or not VIEWED_TOOLS & set(offered):
        return False
    from mcp.server.mcpserver.resources import TextResource

    mcp.add_resource(
        TextResource(
            uri=VIEW_URI,
            name="fibsem-view",
            title="fibsem image and approval view",
            description="Draws a tool's images, and pending proposals with "
            "buttons that decide them.",
            mime_type=MIME_TYPE,
            text=VIEW_FILE.read_text(encoding="utf-8"),
            meta={"ui": {"prefersBorder": True}},
        )
    )
    return True
