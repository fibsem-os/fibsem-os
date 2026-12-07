"""The agent's call id crosses to a Device Server: the App Server's client
sends it, and the Device Server tags what the request causes with it, so the
JSON log lines on the device PC name the same call (fibsem.util.log_fields)."""

from fastapi import FastAPI
from fastapi.testclient import TestClient

from fibsem.acting import current_call_id, tagged
from fibsem.api.headers import CALL_HEADER
from fibsem.drivers.remote.devices import DeviceClient
from fibsem.server.devices import _TagsCall


def _client_sending_to(sent):
    client = object.__new__(DeviceClient)
    client.root = ""
    client.base_url = "http://device-pc:8002"
    client.address = ("device-pc", 8002)

    class Transport:
        def fetch(self, method, path, body=None, headers=None, timeout=None):
            sent.append(headers)
            return {}

    client._transport = Transport()
    return client


def test_the_client_sends_the_call_it_serves():
    sent = []
    client = _client_sending_to(sent)
    with tagged("toolu_1"):
        client.request("GET", "devices", 5)
    client.request("GET", "devices", 5)
    assert sent == [{CALL_HEADER: "toolu_1"}, None]


def test_the_device_server_tags_what_a_request_causes():
    app = FastAPI()
    app.add_middleware(_TagsCall)

    @app.get("/who")
    def who():  # a sync route: run in a worker thread
        return {"call_id": current_call_id()}

    with TestClient(app) as http:
        assert http.get("/who", headers={CALL_HEADER: "toolu_2"}).json() == {
            "call_id": "toolu_2"
        }
        assert http.get("/who").json() == {"call_id": None}
        # Not a tool call's id: left off rather than written to the log.
        assert http.get("/who", headers={CALL_HEADER: "x" * 200}).json() == {
            "call_id": None
        }
