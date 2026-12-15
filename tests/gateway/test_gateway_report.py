"""The operator's bug report on the gateway: built with no app running, with
the app's part (the microscope and the open experiment) when one runs, and the
operator's only."""

import io
import json
import zipfile

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from fibsem.gateway import report  # noqa: E402
from fibsem.gateway.server import GatewayAuth, build_gateway_app  # noqa: E402
from fibsem.server.pairing import AGENT, HUB  # noqa: E402

OPERATOR_TOKEN = "operator-token"
OPERATOR = {"Authorization": f"Bearer {OPERATOR_TOKEN}"}


@pytest.fixture
def auth(tmp_path):
    token_file = tmp_path / "operator-token.json"
    token_file.write_text(json.dumps({"token": OPERATOR_TOKEN}))
    return GatewayAuth.from_disk(token_file, tmp_path / "gateway-paired.json")


def _bundle(answer):
    assert answer.status_code == 200, answer.text
    assert answer.headers["content-type"] == "application/zip"
    assert "bug-report-fibsem-" in answer.headers["content-disposition"]
    bundle = zipfile.ZipFile(io.BytesIO(answer.content))
    return bundle, bundle.namelist()


def test_with_no_app_the_bundle_describes_this_pc(auth):
    client = TestClient(build_gateway_app(object(), auth))

    answer = client.post("/app/report", json={"title": "it stopped"}, headers=OPERATOR)

    bundle, names = _bundle(answer)
    assert "it stopped" in bundle.read("report.md").decode()
    assert "fibsem_version" in json.loads(bundle.read("system_info.json"))
    assert not any(name.endswith("logfile.jsonl") for name in names)


def test_with_an_app_the_bundle_has_its_microscope_and_experiment(auth, tmp_path):
    root = tmp_path / "exp"
    root.mkdir()
    (root / "logfile.jsonl").write_text("the run stopped")
    asked = []

    async def ask_app(path, authorization):
        asked.append((path, authorization))
        system = {"fibsem_version": "0.7", "microscope_model": "Demo"}
        return {"system": system, "experiment": str(root)}

    from fastapi import FastAPI

    app = FastAPI()
    app.state.auth = auth
    app.include_router(report.build_report_router(ask_app))
    client = TestClient(app)

    answer = client.post(
        "/app/report",
        json={"title": "it stopped", "description": "after the second lamella"},
        headers=OPERATOR,
    )

    bundle, names = _bundle(answer)
    assert asked == [(report.CONTEXT, OPERATOR["Authorization"])]
    assert "after the second lamella" in bundle.read("report.md").decode()
    assert json.loads(bundle.read("system_info.json"))["microscope_model"] == "Demo"
    assert "exp/logfile.jsonl" in names
    assert not any(name.endswith((".tif", ".tiff")) for name in names)


def test_an_app_that_doesn_t_answer_is_said_in_the_report(auth):
    async def ask_app(path, authorization):
        return {}

    from fastapi import FastAPI

    app = FastAPI()
    app.state.auth = auth
    app.include_router(report.build_report_router(ask_app))
    answer = TestClient(app).post("/app/report", json={}, headers=OPERATOR)

    bundle, names = _bundle(answer)
    assert report.NO_ANSWER in bundle.read("report.md").decode()
    assert "fibsem_version" in json.loads(bundle.read("system_info.json"))


@pytest.mark.parametrize("who", [None, "nobody", HUB, AGENT])
def test_only_the_operator_gets_one(auth, who):
    client = TestClient(build_gateway_app(object(), auth))
    token = who
    if who in (HUB, AGENT):
        _, token = auth.pairing.tokens.add(f"a {who}", who)
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    assert client.post("/app/report", headers=headers).status_code in (401, 403)
