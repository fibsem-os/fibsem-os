"""Tests for the preview-rendition endpoints and the downscale helper."""

import base64
import io
import json
import os

import numpy as np
import pytest

PILImage = pytest.importorskip("PIL.Image")

from fastapi.testclient import TestClient  # noqa: E402

from fibsem import utils  # noqa: E402
from fibsem.api.images import preview_jpeg_bytes  # noqa: E402
from fibsem.server import AuthConfig, build_server  # noqa: E402

PREVIEW = "/microscope/devices/ion/commands/acquire"
TOKEN = "test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


@pytest.fixture(scope="module")
def armed_client():
    previous = os.environ.get("FIBSEM_SIM_NO_DELAY")
    os.environ["FIBSEM_SIM_NO_DELAY"] = "1"
    microscope, _ = utils.setup_session(manufacturer="Demo", ip_address="localhost")
    app = build_server(microscope, auth=AuthConfig.generate(level="drive", token=TOKEN))
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client
    if previous is None:
        os.environ.pop("FIBSEM_SIM_NO_DELAY", None)
    else:
        os.environ["FIBSEM_SIM_NO_DELAY"] = previous


def test_preview_downscales_and_normalizes():
    data = (np.random.rand(1024, 1536) * 65535).astype(np.uint16)
    jpeg, width, height = preview_jpeg_bytes(data, max_width=768)
    assert width == 768
    assert height == 512
    decoded = PILImage.open(io.BytesIO(jpeg))
    assert decoded.format == "JPEG"
    assert decoded.size == (768, 512)


def test_preview_flat_image_does_not_divide_by_zero():
    data = np.full((64, 64), 1234, dtype=np.uint16)
    jpeg, _, _ = preview_jpeg_bytes(data)
    assert len(jpeg) > 0


def test_small_image_is_not_upscaled():
    data = np.zeros((100, 200), dtype=np.uint8)
    _, width, height = preview_jpeg_bytes(data, max_width=768)
    assert (width, height) == (200, 100)


def test_a_bare_array_payload_carries_the_source_size():
    # A fluorescence composite has no metadata, so the payload reports the
    # preview and the source dimensions only.
    from fibsem.server.image_payloads import image_payload

    data = (np.random.rand(600, 1600) * 255).astype(np.uint8)
    payload = image_payload(data)
    assert (payload["full_width"], payload["full_height"]) == (1600, 600)
    assert payload["width"] <= 1600 and payload["height"] <= 600
    assert "hfw" not in payload
    assert image_payload(None) is None


def test_acquire_image_preview_endpoint(armed_client):
    resp = armed_client.post(PREVIEW, headers=AUTH, json={"answer": "preview"})
    assert resp.status_code == 200
    answer = resp.json()["result"]
    assert answer["path"] is None  # an acquire saves nothing
    assert answer["summary"]["kind"] == "image"
    assert answer["summary"]["beam_type"] == "ION"
    body = answer["preview"]
    jpeg = base64.b64decode(body["image_b64_jpeg"])
    decoded = PILImage.open(io.BytesIO(jpeg))
    assert decoded.format == "JPEG"
    assert body["width"] <= 768
    assert decoded.size == (body["width"], body["height"])
    assert body["full_width"] >= body["width"]
    assert body["beam_type"] == "ION"
    assert body["hfw"] is not None
    # metres per SOURCE pixel: the scale an agent needs to map coordinates
    # onto the preview without assuming a field of view.
    assert body["pixelsize"]["x"] == pytest.approx(body["hfw"] / body["full_width"])
    # metres per PREVIEW pixel, for measuring on the preview itself.
    assert body["preview_pixelsize"] == pytest.approx(
        body["pixelsize"]["x"] * body["full_width"] / body["width"]
    )
    # The summary is the image's metadata block: where and how it was taken.
    summary = answer["summary"]
    assert summary["pixel_size"] == pytest.approx(body["pixelsize"]["x"])
    assert set(summary["stage_position"]) == {
        "x",
        "y",
        "z",
        "r_deg",
        "t_deg",
        "coordinate_system",
    }
    assert summary["scan_rotation_deg"] is not None
    assert set(summary["beam"]) == {
        "voltage",
        "current",
        "working_distance",
        "dwell_time",
    }
    assert set(summary["detector"]) == {"type", "mode"}
    assert len(json.dumps(summary)) < 1000


def test_preview_needs_the_token(armed_client):
    # The level story is covered in test_server_factory; here just assert the
    # endpoint rejects a missing token so it is provably gated.
    resp = armed_client.post(PREVIEW, json={"answer": "preview"})
    assert resp.status_code == 401


def test_the_preview_tool_images_through_the_imaging_service(armed_client):
    """Acquire_image_preview calls imaging.acquire, with the agent's
    image settings when it gives them."""
    from fibsem.api.catalog import CATALOG, route_call

    spec = next(t for t in CATALOG if t.name == "beam_acquire_image")
    method, path, body = route_call(
        spec,
        {
            "beam_type": "ION",
            "image_settings": {"hfw": 80e-6, "resolution": [384, 256]},
        },
    )
    assert path == "/microscope/services/imaging/commands/acquire"
    resp = armed_client.request(method, path, headers=AUTH, json=body)
    assert resp.status_code == 200, resp.text
    preview = resp.json()["result"]["preview"]
    assert preview["beam_type"] == "ION"
    assert preview["full_width"] == 384
    assert preview["hfw"] == pytest.approx(80e-6)


def test_a_field_left_out_keeps_the_beams_current_value(armed_client):
    """Only the fields sent change: the resolution and dwell time set on the beam
    stay, not ImageSettings' 1536 x 1024 at 1 µs."""
    base = "/microscope/devices/ion"
    for key, value in (("resolution", [768, 512]), ("dwell_time", 2e-7)):
        put = armed_client.put(f"{base}/{key}", headers=AUTH, json={"value": value})
        assert put.status_code == 200, put.text
    resp = armed_client.post(
        "/microscope/services/imaging/commands/acquire",
        headers=AUTH,
        json={"kwargs": {"beam_type": "ION", "image_settings": {"hfw": 90e-6}}},
    )
    assert resp.status_code == 200, resp.text
    assert armed_client.get(f"{base}/resolution", headers=AUTH).json()["value"] == [
        768,
        512,
    ]
    assert armed_client.get(f"{base}/dwell_time", headers=AUTH).json()[
        "value"
    ] == pytest.approx(2e-7)
    assert armed_client.get(f"{base}/hfw", headers=AUTH).json()["value"] == (
        pytest.approx(90e-6)
    )


def test_a_misspelt_field_is_still_refused(armed_client):
    resp = armed_client.post(
        "/microscope/services/imaging/commands/acquire",
        headers=AUTH,
        json={"kwargs": {"beam_type": "ION", "image_settings": {"hwf": 90e-6}}},
    )
    assert resp.status_code == 422, resp.text
    assert "hwf" in resp.text


def test_a_long_frame_waits_long_enough():
    """LI32 at 3072 x 2048 and 2 µs scans for about 400 s: the client's usual 120 s
    gave up while the server went on and saved it."""
    from fibsem.api.catalog import CATALOG

    spec = next(t for t in CATALOG if t.name == "beam_acquire_image")
    asked = []

    def read(path):
        asked.append(path)
        return {
            "value": {"resolution": [3072, 2048], "dwell_time": 2e-6}[
                path.rsplit("/", 1)[1]
            ]
        }

    long = spec.timeout({"image_settings": {"line_integration": 32}}, read)
    assert long == pytest.approx(60 + 2 * 3072 * 2048 * 2e-6 * 32)
    assert asked == [
        "/microscope/devices/electron/resolution",
        "/microscope/devices/electron/dwell_time",
    ]
    given = {"resolution": [1536, 1024], "dwell_time": 1e-6}
    assert spec.timeout({"image_settings": given}, read) is None  # the usual
    assert spec.timeout({}, lambda path: None) is None  # nothing read: the usual


def test_the_tool_call_sends_its_timeout():
    from fibsem.client import tools

    sent = []

    class Transport:
        def request(self, method, path, **kwargs):
            sent.append((method, path, kwargs))
            if method == "GET":
                value = [3072, 2048] if path.endswith("resolution") else 2e-6
                return _Answer({"value": value})
            return _Answer({"result": None})

    tools.send(
        Transport(),
        "beam_acquire_image",
        {"image_settings": {"line_integration": 16}},
    )
    method, path, kwargs = sent[-1]
    assert path == "/microscope/services/imaging/commands/acquire"
    assert kwargs["timeout"].read == pytest.approx(60 + 2 * 3072 * 2048 * 2e-6 * 16)


def test_a_call_never_waits_longer_than_the_longest_wait():
    from fibsem.client import tools

    sent = []

    class Transport:
        def request(self, method, path, **kwargs):
            sent.append((method, path, kwargs))
            if method == "GET":
                # A dwell time in the wrong units: hours of scan time.
                value = [3072, 2048] if path.endswith("resolution") else 2.0
                return _Answer({"value": value})
            return _Answer({"result": None})

    tools.send(Transport(), "beam_acquire_image", {})
    assert sent[-1][2]["timeout"].read == tools.LONGEST_WAIT_S


def test_the_longest_wait_follows_the_harness(monkeypatch):
    from fibsem.client import tools

    monkeypatch.setenv(tools.LONGEST_WAIT_ENV, "3540")
    assert tools.longest_wait_s() == 3540
    monkeypatch.setenv(tools.LONGEST_WAIT_ENV, "nonsense")
    assert tools.longest_wait_s() == tools.LONGEST_WAIT_S


class _Answer:
    status_code = 200

    def __init__(self, data):
        self._data = data

    def json(self):
        return self._data


def test_a_camera_frame_answers_the_same_shape():
    """A chamber camera or FM frame (an array, a Frame, a z-stack) answers an
    agent as an image does: summary, path, preview."""
    from fibsem.api.images import image_answer, is_image_result
    from fibsem.devices.wire import Frame

    frame = np.random.randint(0, 4096, (200, 300), dtype=np.uint16)
    answer = image_answer(frame)
    assert answer["summary"] == {
        "kind": "array",
        "shape": [200, 300],
        "dtype": "uint16",
    }
    assert answer["path"] is None
    assert (answer["preview"]["width"], answer["preview"]["height"]) == (300, 200)

    answer = image_answer(Frame(frame, {"exposure_time": 0.1}))
    assert answer["summary"]["kind"] == "frame"
    assert answer["summary"]["metadata"] == {"exposure_time": 0.1}

    stack = [Frame(frame, {"z": z}) for z in (0.0, 1e-6, 2e-6)]
    answer = image_answer(stack)
    assert answer["summary"]["count"] == 3
    assert answer["summary"]["preview_of"] == "maximum projection"
    assert [m["z"] for m in answer["summary"]["metadata"]] == [0.0, 1e-6, 2e-6]

    assert image_answer(np.stack([frame, frame]))["summary"]["preview_of"]
    assert not is_image_result(np.zeros(3))  # a plain vector is a value
    assert not is_image_result([1, 2])


def test_a_saved_image_answers_its_path(tmp_path):
    from fibsem.api.images import image_answer
    from fibsem.structures.image import FibsemImage

    image = FibsemImage(data=np.zeros((64, 96), dtype=np.uint8), metadata=None)
    written = image.save(path=str(tmp_path / "frame.tif"))
    answer = image_answer(image)
    assert answer["path"] == written
    assert answer["summary"]["shape"] == [64, 96]


def test_reference_images_answer_one_image_answer_each(armed_client):
    """A command that returns several images (the reference pair) answers each in
    its place, None for a beam not asked for; no program format carries a list."""
    resp = armed_client.post(
        "/microscope/services/imaging/commands/acquire_pair",
        headers=AUTH,
        json={
            "kwargs": {
                "image_settings": {"resolution": [96, 64], "save": False},
                "electron": False,
            }
        },
    )
    assert resp.status_code == 200, resp.text
    electron, ion = resp.json()["result"]
    assert electron is None
    assert ion["summary"]["beam_type"] == "ION"
    assert ion["preview"]["image_b64_jpeg"]
