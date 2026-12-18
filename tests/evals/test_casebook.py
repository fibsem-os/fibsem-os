"""The cases page: each case's editor, and key edits with undo."""

import json

import numpy as np
import pytest
import tifffile
import yaml
from fastapi.testclient import TestClient

from fibsem.ai.evals.core import casebook, review
from fibsem.ai.evals.core.cases import FORMAT, load_case
from fibsem.ai.evals.core.serve import build_app


def _case(folder, data):
    folder.mkdir(parents=True)
    (folder / "experiment").mkdir()
    (folder / "case.yaml").write_text(
        "# made for a test\n" + yaml.safe_dump(data, sort_keys=False)
    )
    return folder


def _tif(path, shape=(60, 80)):
    tifffile.imwrite(path, np.random.default_rng(0).integers(0, 255, shape, np.uint8))


@pytest.fixture
def root(tmp_path):
    grid = _case(
        tmp_path / "grid-selection-static" / "g1",
        {
            "id": "g1",
            "task": "grid-selection-static",
            "tier": "sim",
            "format": FORMAT,
            "status": "draft",
            "brief": "pick squares",
            "inputs": {"overview": "experiment/overview.tif"},
            "pixel_size_um": 1.0,
            "key": {
                "good": [{"square": 1, "x_px": 10.0, "y_px": 10.0}],
                "tolerance_um": 8,
            },
        },
    )
    _tif(grid / "experiment" / "overview.tif")
    polish = _case(
        tmp_path / "milling-polishing-static" / "p1",
        {
            "id": "p1",
            "task": "milling-polishing-static",
            "tier": "sim",
            "format": FORMAT,
            "brief": "stop where",
            "passes": [
                {"name": "P01", "fib": "experiment/P01-fib.tif"},
                {"name": "P02", "fib": "experiment/P02-fib.tif"},
            ],
            "key": {"stop_after": "P01", "target_nm": 200},
        },
    )
    for name in ("P01", "P02"):
        _tif(polish / "experiment" / f"{name}-fib.tif")
    place = _case(
        tmp_path / "site-placement-static" / "s1",
        {
            "id": "s1",
            "task": "site-placement-static",
            "tier": "sim",
            "format": FORMAT,
            "status": "draft",
            "brief": "place it",
            "inputs": {
                "fib_image": "experiment/setup_ib.tif",
                "fib_pixel_size_um": 0.05,
                "lamella_um": {"width": 1.0, "spacing": 0.5},
            },
            "key": {"target_px": {"x": 40, "y": 30}},
        },
    )
    _tif(place / "experiment" / "setup_ib.tif")
    (place / "experiment" / "task-config.yaml").write_text("Rough Milling: {}\n")
    return tmp_path


def test_every_case_is_listed_with_where_it_stands(root):
    rows = {r["id"]: r for r in casebook.listing(root)}
    assert set(rows) == {"g1", "p1", "s1"}
    assert rows["g1"]["status"] == "draft" and rows["p1"]["status"] == ""
    assert rows["g1"]["folder"] == "grid-selection-static/g1"
    # what a search finds it by: the case's own, else its experiment's
    assert rows["p1"]["instrument"] == "" and rows["g1"]["sample"] == ""


def test_a_real_case_is_found_by_its_experiments_instrument_and_sample(root):
    path = root / "grid-selection-static" / "g1" / "case.yaml"
    data = yaml.safe_load(path.read_text())
    data["source"] = {"experiment": {"instrument": "Arctis", "sample": "RPE"}}
    path.write_text(yaml.safe_dump(data))
    (row,) = [r for r in casebook.listing(root) if r["id"] == "g1"]
    assert (row["instrument"], row["sample"]) == ("Arctis", "RPE")


def test_each_task_gets_its_own_editor(root):
    grid = casebook.editor(casebook.find(root, "g1"))
    assert grid["kind"] == "points" and grid["picture"]["size"] == [80, 60]
    assert grid["tolerance_um"] == 8 and len(grid["good"]) == 1
    assert grid["foreshortening"] == 1.0
    stop = casebook.editor(casebook.find(root, "p1"))
    assert stop["kind"] == "stop" and stop["stop_after"] == ["P01"]
    assert "buffer_passes" not in stop
    assert [p["images"] for p in stop["passes"]][1] == {"fib": "experiment/P02-fib.tif"}
    target = casebook.editor(casebook.find(root, "s1"))
    assert target["kind"] == "target" and "mask" not in target
    files = {f["name"]: f for f in casebook.detail(casebook.find(root, "s1"))["files"]}
    assert files["setup_ib.tif"]["kind"] == "image"
    assert files["task-config.yaml"]["path"] == "experiment/task-config.yaml"


def test_a_key_edit_is_saved_logged_and_undone(root):
    case = casebook.find(root, "g1")
    key = {**case.key, "good": case.key["good"] + [{"x_px": 30.0, "y_px": 30.0}]}
    after = casebook.save_key(case, key, by="Ann")
    assert len(after.key["good"]) == 2
    assert casebook.key_edits(after) == 1
    text = (after.path / "case.yaml").read_text()
    assert text.startswith("# made for a test")  # the rest of the file is kept
    entry = json.loads((after.path / "reference" / "review.jsonl").read_text())
    assert entry["action"] == "edit" and entry["by"] == "Ann"
    assert len(entry["key_before"]["good"]) == 1
    from fibsem.ai.evals.core import review

    back = review.undo(after)
    assert len(back.key["good"]) == 1 and casebook.key_edits(back) == 0


def test_saving_a_draft_key_left_to_do_keys_the_case(root):
    # a case drafted from a run with no answer to key it from
    case = casebook.find(root, "p1")
    review._write_key(case, {"status": "todo: mark the stop"})
    case = load_case(case.path)
    assert case.status == "unkeyed"
    with pytest.raises(casebook.CaseBookError, match="no key yet"):
        casebook.set_status(case, "ready")
    after = casebook.save_key(case, {**case.key, "stop_after": "P02"})
    assert after.status == "keyed" and "status" not in after.key


def test_marking_ready_confirms_a_prefilled_key_left_to_do(root):
    """Mark ready keys a to-do key that already holds an answer, and Undo
    puts the to-do key back with the status."""
    case = casebook.find(root, "p1")
    todo = {"status": "todo: the agent stopped after P02", "stop_after": "P02"}
    review._write_key(case, todo)
    case = load_case(case.path)
    assert case.status == "unkeyed"
    ready = casebook.set_status(case, "ready")
    assert ready.data["status"] == "ready" and ready.status == "keyed"
    assert ready.key == {"stop_after": "P02"}
    back = review.undo(ready)
    assert (
        back.data.get("status", "") == case.data.get("status", "") and back.key == todo
    )


def _placement(root):
    """Case s1 with the whole lamella's sizes, as a real case has them."""
    case = casebook.find(root, "s1")
    case.data["inputs"].update(
        fib_size_px=[80, 60],
        lamella_um={
            "width": 1.0,
            "spacing": 0.5,
            "upper_trench_height": 0.5,
            "lower_trench_height": 0.5,
            "fiducial_height": 0.5,
            "micro_expansion_width": 0.25,
            "micro_expansion_height": 1.0,
            "micro_expansion_distance": 1.0,
        },
    )
    (case.path / "case.yaml").write_text(yaml.safe_dump(case.data, sort_keys=False))
    return casebook.find(root, "s1")


def test_a_placement_key_keeps_a_moved_fiducial_that_keeps_the_rules(root):
    case = _placement(root)
    after = casebook.save_key(case, {**case.key, "fiducial_px": {"x": 72, "y": 30}})
    assert after.key["fiducial_px"] == {"x": 72, "y": 30}
    assert casebook.editor(after)["fiducial_px"] == {"x": 72, "y": 30}
    # on top of the lamella's own milling: refused, the key is kept
    with pytest.raises(casebook.CaseBookError, match="clear of lamella"):
        casebook.save_key(after, {**after.key, "fiducial_px": {"x": 40, "y": 30}})
    assert load_case(after.path).key["fiducial_px"] == {"x": 72, "y": 30}


def test_a_placement_key_can_reject_the_site(root):
    case = _placement(root)
    key = {k: v for k, v in case.key.items() if k not in ("target_px", "fiducial_px")}
    after = casebook.save_key(case, {**key, "reject": True})
    assert after.key["reject"] is True and "target_px" not in after.key
    assert after.status == "keyed" and casebook.check_case(after).ok
    assert casebook.editor(after)["reject"] is True
    assert casebook.editor(case)["reject"] is False
    # a mark left beside the reject is refused
    with pytest.raises(casebook.CaseBookError, match="reject key has no target_px"):
        casebook.save_key(after, {**after.key, "target_px": {"x": 40, "y": 30}})


def test_a_key_the_task_cannot_read_is_refused(root):
    case = casebook.find(root, "g1")
    with pytest.raises(casebook.CaseBookError):
        casebook.save_key(case, {**case.key, "good": "everything"})
    assert load_case(case.path).key == case.key


def test_a_case_is_marked_ready_and_back(root):
    case = casebook.find(root, "g1")
    ready = casebook.set_status(case, "ready", by="Ann")
    assert ready.data["status"] == "ready"
    text = (ready.path / "case.yaml").read_text()
    assert text.startswith("# made for a test")  # the rest of the file is kept
    with pytest.raises(casebook.CaseBookError):
        casebook.set_status(ready, "done")
    from fibsem.ai.evals.core import review

    back = review.undo(ready)
    assert back.data.get("status") == case.data.get("status")
    # a case with problems (s1's lamella sizes are short) can't be ready
    broken = casebook.find(root, "s1")
    with pytest.raises(casebook.CaseBookError, match="not ready"):
        casebook.set_status(broken, "ready")


def test_a_case_is_parked_and_taken_back(root):
    case = casebook.set_status(casebook.find(root, "g1"), "ready")
    with pytest.raises(casebook.CaseBookError, match="why"):
        casebook.park(case, "  ")
    parked = casebook.park(case, "the key needs a second look", by="Ann")
    assert parked.status == "parked"
    assert parked.key["status"] == "parked: the key needs a second look"
    assert parked.data["status"] == "draft"  # runs and sets leave it out
    with pytest.raises(casebook.CaseBookError, match="parked"):
        casebook.set_status(parked, "ready")
    back = casebook.unpark(parked)
    assert back.key == case.key and back.status == "keyed"
    with pytest.raises(casebook.CaseBookError, match="isn't parked"):
        casebook.unpark(back)
    # Undo of a park puts back both the key and the status
    again = review.undo(casebook.park(back, "later"))
    assert again.key == case.key and again.data["status"] == "draft"
    review.undo(review.undo(again))  # the unpark, then the park
    assert load_case(case.path).data["status"] == "ready"


def test_a_polishing_key_can_have_no_stop(root):
    case = casebook.find(root, "p1")
    saved = casebook.save_key(case, {"no_stop": True, "target_nm": 200})
    stop = casebook.editor(saved)
    assert stop["no_stop"] is True and stop["stop_after"] == []
    assert casebook.check_case(saved).problems == []


def test_the_routes(root):
    client = TestClient(build_app(None, root))
    listed = client.get("/evals/cases").json()
    assert listed["root"] == str(root) and len(listed["cases"]) == 3
    image = client.get(
        "/evals/cases/g1/image.png", params={"path": "experiment/overview.tif"}
    )
    assert image.status_code == 200 and image.content[:4] == b"\x89PNG"
    text = client.get(
        "/evals/cases/s1/text", params={"path": "experiment/task-config.yaml"}
    )
    assert text.status_code == 200 and text.text.startswith("Rough Milling")
    assert (
        client.get(
            "/evals/cases/s1/text", params={"path": "experiment/setup_ib.tif"}
        ).status_code
        == 409
    )
    outside = client.get(
        "/evals/cases/g1/image.png",
        params={"path": "../../site-placement-static/s1/case.yaml"},
    )
    assert outside.status_code == 409
    assert client.get("/evals/cases/nope").status_code == 404
    saved = client.post(
        "/evals/cases/p1/key",
        json={"key": {"stop_after": ["P01", "P02"], "target_nm": 200}},
    ).json()
    assert saved["editor"]["stop_after"] == ["P01", "P02"] and saved["edits"] == 1
    undone = client.post("/evals/cases/p1/undo", json={}).json()
    assert undone["editor"]["stop_after"] == ["P01"]
    marked = client.post("/evals/cases/p1/status", json={"status": "ready"})
    assert marked.json()["status"] == "ready"
    assert (
        client.post("/evals/cases/p1/status", json={"status": "x"}).status_code == 409
    )
    parked = client.post("/evals/cases/p1/park", json={"reason": "wait"}).json()
    assert parked["key_status"] == "parked" and parked["status"] == "draft"
    back = client.post("/evals/cases/p1/unpark", json={}).json()
    assert back["key_status"] == "keyed"
    assert client.post("/evals/cases/p1/unpark", json={}).status_code == 409


def test_serve_without_a_cases_folder_says_so(tmp_path):
    client = TestClient(build_app(None, None))
    assert client.get("/evals/cases").json() == {"root": "", "roots": [], "cases": []}
    assert client.get("/evals/cases/x").status_code == 404


def test_an_images_pixel_size_comes_from_its_metadata(tmp_path):
    """A beam image and a fluorescence stack, read as fibsem saves them."""
    from fibsem import utils
    from fibsem.fm.structures import (
        FluorescenceChannelMetadata,
        FluorescenceImage,
        FluorescenceImageMetadata,
    )
    from fibsem.structures.settings import BeamType, ImageSettings

    microscope, _ = utils.setup_session()
    beam = tmp_path / "beam.tif"
    settings = ImageSettings(
        resolution=[30, 20], hfw=60e-9, beam_type=BeamType.ION, save=False
    )
    microscope.imaging.acquire(BeamType.ION, settings).save(str(beam))
    scale = casebook._image_scale(beam)
    assert scale["size"] == [30, 20]
    assert scale["pixel_m"] == pytest.approx([2e-9, 2e-9])
    channel = FluorescenceChannelMetadata(
        name="GFP",
        excitation_wavelength=488.0,
        power=0.5,
        exposure_time=0.1,
        gain=1.0,
        offset=0.0,
        color="gray",
    )
    metadata = FluorescenceImageMetadata(
        acquisition_datetime="2026-01-01T00:00:00",
        pixel_size_x=4e-9,
        pixel_size_y=4e-9,
        resolution=(30, 20),
        channels=[channel],
        z_positions=[0.0, 3e-7],
    )
    stack = tmp_path / "stack.ome.tiff"
    FluorescenceImage(data=np.zeros((1, 2, 20, 30), np.uint16), metadata=metadata).save(
        str(stack)
    )
    scale = casebook._image_scale(stack)
    assert scale["size"] == [30, 20]
    assert scale["pixel_m"] == pytest.approx([4e-9, 4e-9])
    bare = tmp_path / "bare.tif"
    tifffile.imwrite(bare, np.zeros((20, 30), np.uint8))
    assert casebook._image_scale(bare) is None
