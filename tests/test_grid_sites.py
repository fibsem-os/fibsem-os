"""A grid's site list (`fibsem.workflows.grid.sites`): one writer for the
agent's tools and an app task."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from fibsem.structures.settings import FibsemStagePosition
from fibsem.workflows.grid.sites import (
    CandidateStatus,
    SiteCandidate,
    get_sites,
    read_sites,
    set_sites,
    sites_path,
)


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
            {
                "name": "S1",
                "status": {"reason": "near a bar"},
                "metadata": {"grade": "medium", "square": "r1c2"},
            },
            {"name": "S2", "stage_position": {"x": 1e-4, "y": 2e-4}},
        ],
        source="agent",
    )
    assert first["added"] == ["S1", "S2"] and first["updated"] == []
    assert first["by_state"] == {"waiting": 2}

    again = set_sites(
        experiment,
        grid,
        [{"name": "S1", "status": {"state": "dropped"}, "metadata": {"grade": "none"}}],
        source="operator",
    )
    assert again["added"] == [] and again["updated"] == ["S1"]
    assert again["total"] == 2

    saved = yaml.safe_load(sites_path(experiment, grid).read_text())
    assert saved["grid"] == "grid-02"
    s1 = next(s for s in saved["sites"] if s["name"] == "S1")
    # status and metadata merge key by key; the keys not given stay
    assert s1["status"]["reason"] == "near a bar"
    assert s1["status"]["state"] == "dropped"
    assert s1["status"]["actor"] == "operator"
    assert s1["metadata"] == {"grade": "none", "square": "r1c2"}
    assert s1["status"]["updated_at"]

    # null clears a key, or a field
    set_sites(experiment, grid, [{"name": "S1", "metadata": {"square": None}}])
    set_sites(experiment, grid, [{"name": "S2", "stage_position": None}])
    s1, s2 = sorted(read_sites(experiment, grid), key=lambda s: s.name)
    assert s1.metadata == {"grade": "none"} and s2.stage_position is None


def test_a_site_reads_back_typed(grid_and_experiment):
    experiment, grid = grid_and_experiment
    position = FibsemStagePosition(
        x=1e-4, y=2e-4, z=0.0, r=0.0, t=0.3, coordinate_system="RAW"
    )
    set_sites(
        experiment,
        grid,
        [
            SiteCandidate(
                name="F1",
                stage_position=position,
                status=CandidateStatus(score=0.8),
                metadata={"tile": "t1"},
            )
        ],
        source="auto-targeting",
    )
    (site,) = read_sites(experiment, grid)
    assert site.stage_position == position
    assert site.status.actor == "auto-targeting" and site.status.score == 0.8
    assert site.metadata == {"tile": "t1"}


def test_a_flat_list_is_read_in_this_shape(grid_and_experiment):
    experiment, grid = grid_and_experiment
    path = sites_path(experiment, grid)
    path.parent.mkdir(parents=True)
    path.write_text(
        yaml.safe_dump(
            {
                "grid": "grid-02",
                "sites": [
                    {
                        "name": "S1",
                        "source": "agent",
                        "grade": "high",
                        "score": 0.9,
                        "status": "dropped",
                        "rejection": "crack",
                        "stage_position": {"x": 1e-4, "y": 2e-4},
                        "updated": "2026-11-30T10:00:00+00:00",
                    }
                ],
            }
        )
    )
    (site,) = read_sites(experiment, grid)
    assert site.status.state == "dropped" and site.status.actor == "agent"
    assert site.status.score == 0.9 and site.status.reason == "crack"
    assert site.metadata == {"grade": "high"}
    assert site.stage_position.x == 1e-4 and site.stage_position.z is None


def test_sites_read_back_best_first_and_filtered(grid_and_experiment):
    experiment, grid = grid_and_experiment
    set_sites(
        experiment,
        grid,
        [
            {"name": "F1", "status": {"actor": "auto-targeting", "score": 0.5}},
            {
                "name": "F2",
                "status": {"score": 0.9},
                "metadata": {"sub_scores": {"cell": 0.8}},
            },
            {"name": "F3", "status": {"score": 0.6}},
            {"name": "F4", "status": {"state": "dropped", "reason": "on_grid_bar"}},
        ],
    )
    # scored best first, the unscored one after, as written
    names = [s["name"] for s in get_sites(experiment, grid)["sites"]]
    assert names == ["F2", "F3", "F1", "F4"]
    waiting = get_sites(experiment, grid, states=["WAITING"])
    assert [s["name"] for s in waiting["sites"]] == ["F2", "F3", "F1"]
    # the counts are the whole list's
    assert waiting["total"] == 4 and waiting["by_state"]["dropped"] == 1
    assert waiting["sites"][0]["metadata"] == {"sub_scores": {"cell": 0.8}}


@pytest.mark.parametrize(
    "site, says",
    [
        ({"status": {"score": 0.1}}, "name"),
        ({"name": "S1", "status": {"state": "gone"}}, "state"),
        ({"name": "S1", "status": {"score": 2}}, "score"),
        ({"name": "S1", "stage_position": {"z": 1.0}}, "x and y"),
        ({"name": "S1", "grade": "high"}, "grade"),
        ({"name": "S1", "status": {"colour": "red"}}, "colour"),
        ({"name": "S1", "metadata": "x"}, "metadata"),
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
            {
                "name": "S1",
                "status": {"score": 0.9},
                "stage_position": {"x": 1e-6, "y": 2e-6},
            },
            {"name": "S2"},  # no position: left out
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
            "state": "waiting",
            "score": 0.9,
            "item_name": None,
        }
    ]


def test_a_background_subagent_may_not_change_a_site_list():
    from fibsem.ai.agent.background import off_microscope

    assert off_microscope("mcp__fibsem__grid_get_sites")
    assert not off_microscope("mcp__fibsem__grid_set_sites")
