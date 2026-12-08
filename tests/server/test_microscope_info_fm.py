"""GET /microscope answers the FM camera's tilt and where it comes from, so the
agent reads the same value the FM uses rather than working it out."""

import pytest
from fastapi.testclient import TestClient

from fibsem.server import AuthConfig, build_server
from tests.fixtures.microscopes import demo_microscope

TOKEN = "test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}

microscope = demo_microscope("sim-iflm-configuration.yaml")


@pytest.fixture(scope="module")
def client(microscope):
    app = build_server(microscope, auth=AuthConfig(token=TOKEN))
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client


def test_the_fm_camera_tilt_comes_with_its_source(client):
    # The iFLM states no tilt: its objective images in the FIB orientation, so
    # the camera is parallel to the 52 degree ion column.
    body = client.get("/microscope", headers=AUTH).json()
    assert body["fm_camera_tilt"] == {"value": 52.0, "source": "derived"}
