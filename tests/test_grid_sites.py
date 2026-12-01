"""A grid's site list (`fibsem.workflows.grid.sites`): one writer for the
agent's tools and an app task."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from fibsem.workflows.grid.sites import get_sites, set_sites, sites_path


class _Experiment:
    def __init__(self, root: Path):
        self.path = root

    def grid_path(self, grid):
        return Path(self.path) / "grids" / grid.name


@pytest.fixture
def grid_and_experiment(tmp_path):
    return _Experiment(tmp_path), SimpleNamespace(name="grid-02")


def test_sites_are_kept_by_name_and_never_deleted(grid_and_experiment):
    experiment, grid = grid_and_experiment
    first = set_sites(
        experiment,
        grid,
        [
            {"name": "S1", "grade": "medium", "square": "r1c2", "reason": "near a bar"},
            {"name": "S2", "grade": "high", "stage_position": {"x": 1e-4, "y": 2e-4}},
        ],
        source="agent",
    )
    assert first["added"] == ["S1", "S2"] and first["updated"] == []
    assert first["by_status"] == {"waiting": 2}

    again = set_sites(
        experiment,
        grid,
        [{"name": "S1", "status": "dropped", "rejection": "pattern_on_bar"}],
    )
    assert again["added"] == [] and again["updated"] == ["S1"]
    assert again["total"] == 2

    saved = yaml.safe_load(sites_path(experiment, grid).read_text())
    assert saved["grid"] == "grid-02"
    s1 = next(s for s in saved["sites"] if s["name"] == "S1")
    # the fields not given stay
    assert s1["reason"] == "near a bar" and s1["source"] == "agent"
    assert s1["status"] == "dropped" and s1["rejection"] == "pattern_on_bar"

    # null clears a field
    set_sites(experiment, grid, [{"name": "S1", "rejection": None}])
    s1 = next(s for s in get_sites(experiment, grid)["sites"] if s["name"] == "S1")
    assert "rejection" not in s1


def test_sites_read_back_best_first_and_filtered(grid_and_experiment):
    experiment, grid = grid_and_experiment
    set_sites(
        experiment,
        grid,
        [
            {"name": "F1", "source": "auto-targeting", "score": 0.5, "grade": "medium"},
            {"name": "F2", "score": 0.9, "grade": "high", "sub_scores": {"cell": 0.8}},
            {"name": "F3", "score": 0.6, "grade": "medium"},
            {
                "name": "F4",
                "grade": "none",
                "status": "dropped",
                "rejection": "on_grid_bar",
            },
        ],
    )
    # scored best first, the unscored one after, as written
    names = [s["name"] for s in get_sites(experiment, grid)["sites"]]
    assert names == ["F2", "F3", "F1", "F4"]
    waiting = get_sites(experiment, grid, status=["waiting"])
    assert [s["name"] for s in waiting["sites"]] == ["F2", "F3", "F1"]
    # a grade is the finder's own word, filtered without case
    assert [
        s["name"] for s in get_sites(experiment, grid, grade=["MEDIUM"])["sites"]
    ] == ["F3", "F1"]
    # the counts are the whole list's
    assert waiting["total"] == 4 and waiting["by_status"]["dropped"] == 1
    assert get_sites(experiment, grid, grade=["high"])["sites"][0]["sub_scores"] == {
        "cell": 0.8
    }


@pytest.mark.parametrize(
    "site, says",
    [
        ({"grade": "high"}, "name"),
        ({"name": "S1", "status": "gone"}, "status"),
        ({"name": "S1", "score": 2}, "0 to 1"),
        ({"name": "S1", "pixel": [1]}, "pixel"),
        ({"name": "S1", "stage_position": {"z": 1.0}}, "x and y"),
        ({"name": "S1", "colour": "red"}, "unknown"),
    ],
)
def test_a_wrong_site_writes_nothing(grid_and_experiment, site, says):
    experiment, grid = grid_and_experiment
    with pytest.raises(ValueError, match=says):
        set_sites(experiment, grid, [{"name": "S0"}, site])
    assert not sites_path(experiment, grid).exists()


def test_a_name_given_twice_is_refused(grid_and_experiment):
    experiment, grid = grid_and_experiment
    with pytest.raises(ValueError, match="twice"):
        set_sites(experiment, grid, [{"name": "S1"}, {"name": "S1"}])


def test_sites_are_placed_on_an_overview(grid_and_experiment):
    from fibsem.applications.autolamella.server.context import _site_markers

    experiment, grid = grid_and_experiment
    set_sites(
        experiment,
        grid,
        [
            {"name": "S1", "grade": "high", "stage_position": {"x": 1e-6, "y": 2e-6}},
            {"name": "S2", "grade": "low"},  # no position: left out
        ],
    )

    def project(position):
        return SimpleNamespace(x=position.x * 1e6, y=position.y * 1e6)

    placed = _site_markers(experiment, grid, project, 100, 100)
    assert placed == [
        {
            "name": "S1",
            "x": 1.0,
            "y": 2.0,
            "inside": True,
            "grade": "high",
            "status": "waiting",
            "item_name": None,
        }
    ]


def test_a_background_subagent_may_not_change_a_site_list():
    from fibsem.ai.agent.background import off_microscope

    assert off_microscope("mcp__fibsem__grid_get_sites")
    assert not off_microscope("mcp__fibsem__grid_set_sites")
