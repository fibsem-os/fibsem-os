"""grid_set_sites and grid_get_sites over the App Server, at Watch."""

from tests.server.test_agent_gap_tools import _ok, driving  # noqa: F401
from tests.server.test_grid_tools import _call, arctis  # noqa: F401


def test_the_agent_keeps_and_reads_a_grid_s_sites(driving):  # noqa: F811
    _ok(_call(driving, "grid_add"))
    kept = _ok(
        _call(
            driving,
            "grid_set_sites",
            grid_name="G1",
            sites=[
                {"name": "S1", "metadata": {"grade": "high", "square": "r2c3"}},
                {"name": "S2", "metadata": {"grade": "low"}},
            ],
        )
    )
    assert kept["added"] == ["S1", "S2"] and kept["path"].endswith("sites.yaml")
    _ok(
        _call(
            driving,
            "grid_set_sites",
            grid_name="G1",
            sites=[{"name": "S2", "status": {"state": "dropped", "reason": "crack"}}],
        )
    )
    # a GET's arguments go as its query, as the MCP server sends them
    read = _ok(
        driving.get("/app/experiment/grids/G1/sites", params={"state": "waiting"})
    )
    assert [s["name"] for s in read["sites"]] == ["S1"]
    assert read["sites"][0]["status"]["actor"] == "agent"
    assert read["sites"][0]["metadata"] == {"grade": "high", "square": "r2c3"}
    assert read["by_state"] == {"waiting": 1, "dropped": 1}

    wrong = _call(
        driving,
        "grid_set_sites",
        grid_name="G1",
        sites=[{"name": "S3", "status": {"state": "x"}}],
    )
    assert wrong.status_code == 422, wrong.text
    missing = _call(driving, "grid_get_sites", grid_name="G9")
    assert missing.status_code == 404
