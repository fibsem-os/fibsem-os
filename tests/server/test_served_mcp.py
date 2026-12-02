"""The fibsem MCP the gateway serves (`fibsem.ai.agent.mcp.served`): each caller
on its own token, the watch streamed and kept per caller, app_wait, and nothing
read or written on the microscope PC for a caller."""

import asyncio
import base64
import json
import os
import threading
import time

import httpx
import pytest
import uvicorn

pytest.importorskip("mcp")

from fibsem.ai.agent.mcp import served  # noqa: E402
from fibsem.ai.agent.mcp import server as mcp_server  # noqa: E402
from fibsem.client.transport import Transport  # noqa: E402
from tests.waiting import free_port, wait_for  # noqa: E402

AGENT = "agent-token"
OTHER = "other-token"


@pytest.fixture(scope="module")
def app_server():
    """A real App Server with AutoLamella's context, on a port: its url and
    the context, whose event buffer the tests add to."""
    os.environ["FIBSEM_SIM_NO_DELAY"] = "1"
    from fibsem.applications.autolamella.server.context import AutoLamellaAppContext
    from fibsem.applications.session import AppSession
    from fibsem.server import AuthConfig, build_server
    from fibsem.server.access.levels import AgentLevel

    session = AppSession()
    auth = AuthConfig.generate(level=AgentLevel.DRIVE, token=AGENT)
    context = AutoLamellaAppContext(session)
    app = build_server(
        session=session, app_context=context, auth=auth, operator=session.agent
    )
    port = free_port()
    server = uvicorn.Server(uvicorn.Config(app, port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{port}"

    def up():
        try:
            return httpx.get(f"{url}/health", timeout=1).is_success
        except httpx.HTTPError:
            return False

    assert wait_for(up)
    yield url, context
    server.should_exit = True
    thread.join(5)
    session.disconnect()


def _transport(url, token):
    found = Transport(url, token, discover=False)
    found.asks = False
    return found


def test_the_options_come_from_the_query():
    assert served.options({}) == (None, None, ())
    assert served.options(
        {"instrument": "fibsem", "record": "no", "always_load": "b, a,,a"}
    ) == ("fibsem", False, ("a", "b"))
    with pytest.raises(ValueError):
        served.options({"record": "only"})


class _Session:
    """Stands for an MCP session: something a weak reference can hold."""


class _Answering:
    def __init__(self, token):
        self.token = token
        self.user_agent = "fibsem-client"
        self.closed = False

    def request(self, method, path, **kwargs):
        return self.token

    def close(self):
        self.closed = True


def test_each_session_calls_with_its_own_callers_token():
    callers = served.Callers("http://gateway", connect=_Answering)
    first, second = _Session(), _Session()

    reset = callers.bind(first, AGENT)
    assert callers.request("GET", "/capabilities") == AGENT
    callers.set_user_agent("fibsem-mcp claude-code/2")
    named = callers.current().transport
    callers.unbind(reset)

    reset = callers.bind(second, OTHER)
    assert callers.request("GET", "/capabilities") == OTHER
    assert callers.current().transport.user_agent == "fibsem-client"
    callers.unbind(reset)

    # The same session keeps its connection, and its client's name.
    reset = callers.bind(first, AGENT)
    assert callers.current().transport is named
    assert named.user_agent == "fibsem-mcp claude-code/2"
    callers.unbind(reset)

    # No caller bound: never another caller's connection.
    with pytest.raises(ConnectionError):
        callers.request("GET", "/capabilities")


def test_a_session_s_connection_closes_with_it():
    callers = served.Callers("http://gateway", connect=_Answering)
    session = _Session()
    callers.unbind(callers.bind(session, AGENT))
    transport = callers._sessions[session].transport
    del session
    assert wait_for(lambda: transport.closed)


class _Answered:
    """A connection that counts the answers it has had: a watch has read
    the stream's tail once its first request has an answer."""

    def __init__(self, transport):
        self._transport = transport
        self.answers = 0

    def request(self, method, path, **kwargs):
        answer = self._transport.request(method, path, **kwargs)
        self.answers += 1
        return answer

    def close(self):
        self._transport.close()


def _lines(watcher, count, wait_s=10.0):
    got = []
    deadline = time.monotonic() + wait_s
    while len(got) < count and time.monotonic() < deadline:
        line = watcher.next(0.2)
        if line is not None:
            got.append(line)
    return got


def test_a_watch_says_the_lines_and_the_next_carries_on_after_them(app_server):
    url, context = app_server
    buffer = context._event_buffer
    cursors = {}
    key = served._key(AGENT)

    connection = _Answered(_transport(url, AGENT))
    first = served.Watcher(connection, cursors, key, poll_s=0.3).start()
    # Seeded at the tail only once its first read is answered: an event
    # before that is the past, not news.
    assert wait_for(lambda: connection.answers >= 1)
    buffer.append("request_decided", {"request_id": "ab12", "outcome": "approved"})
    assert [str(line) for line in _lines(first, 1)] == ["REQUEST ab12 approved"]
    assert wait_for(lambda: key in cursors)
    first.stop()
    assert first.ended.wait(5)

    # Said while no watch ran: the next one says it, and not the one before.
    buffer.append("request_decided", {"request_id": "cd34", "outcome": "approved"})
    second = served.Watcher(_transport(url, AGENT), cursors, key, poll_s=0.3).start()
    assert [str(line) for line in _lines(second, 1)] == ["REQUEST cd34 approved"]
    assert second.next(0.5) is None
    second.stop()
    assert second.ended.wait(5)


def test_app_wait_answers_what_came_and_says_when_nothing_did(app_server):
    url, context = app_server
    callers = served.Callers(url, connect=lambda token: _transport(url, token))
    waits = served.Waits(callers, {})
    session = _Session()
    reset = callers.bind(session, AGENT)
    try:
        assert waits.wait(0.5).startswith("NOTHING NEW in 0.5 s")
        context._event_buffer.append(
            "request_decided", {"request_id": "ef56", "outcome": "approved"}
        )
        assert wait_for(lambda: "REQUEST ef56 approved" in waits.wait(1.0))
        # Capped, so a client's long timeout can't outlast the call.
        assert waits.wait(0.0).startswith("NOTHING NEW in 0 s")
    finally:
        callers.unbind(reset)
        for found in waits._watches.values():
            found.stop()


def test_a_served_fetch_answers_the_file_itself():
    from mcp.server.mcpserver import Image
    from mcp.types import EmbeddedResource

    about, image = mcp_server._fetched_content(
        "exp", "a/b.png", b"\x89PNG", "image/png"
    )
    assert json.loads(about) == {"experiment": "exp", "path": "a/b.png", "size": 4}
    assert isinstance(image, Image)

    _, text = mcp_server._fetched_content("exp", "p.yaml", b"key: 1\n", "text/plain")
    assert text == "key: 1\n"

    _, blob = mcp_server._fetched_content(
        "exp", "x.tif", b"\xff\xfe\x00", "application/octet-stream"
    )
    assert isinstance(blob, EmbeddedResource)
    assert base64.b64decode(blob.resource.blob) == b"\xff\xfe\x00"

    big = b"x" * (mcp_server.FETCHED_MAX_BYTES + 1)
    assert mcp_server._fetched_content("exp", "big.txt", big, "").startswith("refused")


def test_a_served_mcp_server_never_reads_a_callers_file(monkeypatch, tmp_path):
    monkeypatch.setattr(mcp_server, "SERVED", True)
    monkeypatch.setenv("FIBSEM_AGENT_WORKDIR", str(tmp_path))
    (tmp_path / "mark.png").write_bytes(b"png")

    refused = mcp_server._evidence_body({"file": str(tmp_path / "mark.png")})

    assert "not read through the gateway's MCP" in refused
    # The bytes themselves, or an experiment image, still go.
    assert mcp_server._evidence_body({"upload": "cG5n"}) == {"upload": "cG5n"}


class _Served:
    def __init__(self, url, port, server, thread):
        self.url = url
        self.port = port
        self.server = server
        self.thread = thread


@pytest.fixture
def served_mcp(app_server, monkeypatch):
    """The served MCP on a port, its callers' calls going to the App Server
    (standing in for the gateway's port), with a secret as the gateway adds."""
    url, _ = app_server
    monkeypatch.setattr(mcp_server, "SERVED", True)

    async def admit(token):
        return None if token == AGENT else (401, b'{"detail": "unpaired"}')

    callers = served.Callers(url, connect=lambda token: _transport(url, token))
    app = served.build_app(url, secret="s3cret", callers=callers, admit=admit)
    sock = served._free_socket("127.0.0.1")
    port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", lifespan="on"))
    thread = threading.Thread(target=lambda: server.run(sockets=[sock]), daemon=True)
    thread.start()
    assert wait_for(lambda: server.started)
    yield _Served(f"http://127.0.0.1:{port}{served.SERVED_PATH}", port, server, thread)
    server.should_exit = True
    thread.join(5)


HEADERS = {
    "X-Fibsem-Gateway": "s3cret",
    "Accept": "application/json, text/event-stream",
}
INITIALIZE = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}


def test_a_call_without_the_gateway_s_secret_or_a_token_is_refused(served_mcp):
    no_secret = httpx.post(
        served_mcp.url, json=INITIALIZE, headers={"Authorization": f"Bearer {AGENT}"}
    )
    assert no_secret.status_code == 401
    assert no_secret.json()["detail"]["error_type"] == "through_gateway"

    no_token = httpx.post(served_mcp.url, json=INITIALIZE, headers=HEADERS)
    assert no_token.status_code == 401
    assert no_token.json()["detail"]["error_type"] == "unauthorized"

    unpaired = httpx.post(
        served_mcp.url,
        json=INITIALIZE,
        headers={**HEADERS, "Authorization": "Bearer nobody"},
    )
    assert unpaired.status_code == 401
    assert unpaired.json() == {"detail": "unpaired"}

    bad_option = httpx.post(
        served_mcp.url + "?record=maybe",
        json=INITIALIZE,
        headers={**HEADERS, "Authorization": f"Bearer {AGENT}"},
    )
    assert bad_option.status_code == 400


def test_an_mcp_client_calls_the_tools_with_its_token(served_mcp):
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    async def run():
        async with httpx.AsyncClient(
            headers={**HEADERS, "Authorization": f"Bearer {AGENT}"}, timeout=30
        ) as http:
            async with streamable_http_client(served_mcp.url, http_client=http) as (
                read,
                write,
                *_,
            ):
                async with ClientSession(read, write) as session:
                    init = await session.initialize()
                    names = {t.name for t in (await session.list_tools()).tools}
                    status = await session.call_tool("app_get_status", {})
                    waited = await session.call_tool("app_wait", {"timeout_s": 0.2})
                    return init, names, status, waited

    init, names, status, waited = asyncio.run(run())

    assert "app_watch_link" in init.instructions
    assert "Bearer" not in init.instructions
    assert {"app_wait", "app_get_status", "experiment_fetch_file"} <= names
    assert not status.is_error
    assert "workflow" in json.loads(status.content[0].text)
    assert waited.content[0].text.startswith("NOTHING NEW")


def test_the_watch_streams_lines_until_the_caller_leaves(served_mcp, app_server):
    _, context = app_server
    headers = {**HEADERS, "Authorization": f"Bearer {AGENT}"}
    got = []

    def read():
        with httpx.stream(
            "GET", served_mcp.url + "/watch", headers=headers, timeout=30
        ) as answer:
            got.append(answer.status_code)
            for line in answer.iter_lines():
                got.append(line)
                if "gh78" in line:
                    return

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    wait_for(lambda: got)
    assert got[:1] == [200], got
    time.sleep(1.0)  # the watch seeds at the tail
    context._event_buffer.append(
        "request_decided", {"request_id": "gh78", "outcome": "approved"}
    )
    reader.join(15)
    assert got[-1] == "REQUEST gh78 approved"


def test_each_session_keeps_its_own_answers_and_replays_only_them():
    first, second = served.SessionEvents(kept=3), served.SessionEvents(kept=3)
    sent = []

    async def run():
        primed = await first.store_event("1", None)
        await first.store_event("1", {"answer": "first"})
        # Another session's stream of the same request id: never replayed here.
        await second.store_event("1", {"answer": "other"})
        stream = await first.replay_events_after(primed, _collect(sent))
        missing = await first.replay_events_after("nope", _collect(sent))
        return stream, missing

    stream, missing = asyncio.run(run())

    assert stream == "1"
    assert missing is None
    assert [event.message for event in sent] == [{"answer": "first"}]


def _collect(into):
    async def send(event):
        into.append(event)

    return send


def _sse(text):
    """The (id, data) of each event in an SSE body."""
    events, current = [], {}
    for line in text.splitlines():
        if not line:
            if current:
                events.append((current.get("id"), current.get("data")))
            current = {}
        elif ":" in line:
            field, _, value = line.partition(":")
            current[field] = value.strip()
    if current:
        events.append((current.get("id"), current.get("data")))
    return events


def test_an_answer_whose_stream_dropped_is_picked_up_again(served_mcp):
    headers = {
        **HEADERS,
        "Authorization": f"Bearer {AGENT}",
        "MCP-Protocol-Version": "2025-11-25",
    }
    opened = httpx.post(
        served_mcp.url,
        headers=headers,
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-11-25",
                "capabilities": {},
                "clientInfo": {"name": "test", "version": "1"},
            },
        },
    )
    session = {**headers, "Mcp-Session-Id": opened.headers["mcp-session-id"]}
    httpx.post(
        served_mcp.url,
        headers=session,
        json={"jsonrpc": "2.0", "method": "notifications/initialized"},
    )
    call = {
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {"name": "app_get_status", "arguments": {}},
    }
    events = _sse(httpx.post(served_mcp.url, headers=session, json=call).text)
    primed = events[0][0]
    assert primed is not None, "no event ids: a dropped answer couldn't be resumed"

    # As if the stream had dropped after the first event: ask from there. The
    # replayed stream stays open for what comes next, so read until the answer.
    answer = None
    with httpx.stream(
        "GET",
        served_mcp.url,
        headers={**session, "Last-Event-ID": primed},
        timeout=10,
    ) as resumed:
        for line in resumed.iter_lines():
            if line.startswith("data:") and line[5:].strip():
                said = json.loads(line[5:])
                if said.get("id") == 2:
                    answer = said
                    break

    assert answer is not None and "result" in answer


def test_a_session_answers_only_the_caller_who_opened_it(served_mcp):
    headers = {
        **HEADERS,
        "Authorization": f"Bearer {AGENT}",
        "MCP-Protocol-Version": "2025-11-25",
    }
    opened = httpx.post(
        served_mcp.url,
        headers=headers,
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-11-25",
                "capabilities": {},
                "clientInfo": {"name": "test", "version": "1"},
            },
        },
    )
    session_id = opened.headers["mcp-session-id"]
    other = {**headers, "Authorization": "Bearer another-paired-token"}

    for method in ("GET", "POST", "DELETE"):
        taken = httpx.request(
            method,
            served_mcp.url,
            headers={**other, "Mcp-Session-Id": session_id, "Last-Event-ID": "0"},
            json={"jsonrpc": "2.0", "method": "notifications/initialized"}
            if method == "POST"
            else None,
        )
        assert taken.status_code == 404, method

    unknown = httpx.post(
        served_mcp.url,
        headers={**headers, "Mcp-Session-Id": "not-a-session"},
        json={"jsonrpc": "2.0", "method": "notifications/initialized"},
    )
    assert unknown.status_code == 404

    own = httpx.post(
        served_mcp.url,
        headers={**headers, "Mcp-Session-Id": session_id},
        json={"jsonrpc": "2.0", "method": "notifications/initialized"},
    )
    assert own.status_code == 202


def test_a_changing_call_with_no_answer_says_it_may_have_run():
    from fibsem.client.transport import ServerUnreachable

    lost = ServerUnreachable("POST /microscope/stage/move: no answer", timed_out=True)
    refused = ServerUnreachable("nothing answers", timed_out=False)

    assert mcp_server._unreachable(lost, "POST").endswith(mcp_server.MAY_HAVE_RUN)
    assert mcp_server._unreachable(lost, "GET") == str(lost)
    assert mcp_server._unreachable(refused, "POST") == str(refused)


def _open_session(url, token=AGENT, query=""):
    """An initialized MCP session's headers, over plain HTTP."""
    headers = {
        **HEADERS,
        "Authorization": f"Bearer {token}",
        "MCP-Protocol-Version": "2025-11-25",
    }
    opened = httpx.post(
        url + query,
        headers=headers,
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-11-25",
                "capabilities": {},
                "clientInfo": {"name": "test", "version": "1"},
            },
        },
    )
    if opened.status_code != 200:
        return opened, None
    session = {**headers, "Mcp-Session-Id": opened.headers["mcp-session-id"]}
    httpx.post(
        url + query,
        headers=session,
        json={"jsonrpc": "2.0", "method": "notifications/initialized"},
    )
    return opened, session


def test_a_watch_link_opens_the_callers_watch_without_its_token(served_mcp, app_server):
    _, context = app_server
    _, session = _open_session(served_mcp.url)
    called = httpx.post(
        served_mcp.url,
        headers=session,
        json={
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "app_watch_link", "arguments": {}},
        },
    )
    said = [json.loads(d) for _, d in _sse(called.text) if d]
    text = said[-1]["result"]["content"][0]["text"]
    assert AGENT not in text and "curl -sN" in text
    code = text.split(f"{served.WATCH_CODE}=")[1].split("'")[0]

    ended = httpx.get(
        served_mcp.url + "/watch?w=not-a-code",
        headers={"X-Fibsem-Gateway": "s3cret"},
    )
    assert ended.status_code == 401
    assert ended.json()["detail"]["error_type"] == "watch_link_ended"

    got = []

    def read():
        with httpx.stream(
            "GET",
            served_mcp.url + f"/watch?w={code}",
            headers={"X-Fibsem-Gateway": "s3cret"},
            timeout=30,
        ) as answer:
            got.append(answer.status_code)
            if answer.status_code != 200:
                got.append(answer.read())
            for line in answer.iter_lines():
                got.append(line)
                if "wl99" in line:
                    return

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    wait_for(lambda: got)
    assert got[:1] == [200], got
    time.sleep(1.0)  # the watch seeds at the tail
    context._event_buffer.append(
        "request_decided", {"request_id": "wl99", "outcome": "approved"}
    )
    reader.join(15)
    assert got[-1] == "REQUEST wl99 approved"


def test_a_request_with_no_session_is_checked_whatever_its_method(served_mcp):
    for method in ("GET", "DELETE"):
        refused = httpx.request(
            method,
            served_mcp.url,
            headers={**HEADERS, "Authorization": "Bearer nobody"},
        )
        assert refused.status_code == 401, method
        assert refused.json() == {"detail": "unpaired"}


def test_the_sets_of_options_and_the_watches_are_capped(served_mcp, monkeypatch):
    first, _ = _open_session(served_mcp.url)
    assert first.status_code == 200

    monkeypatch.setattr(served, "MAX_SERVERS", 1)
    other, _ = _open_session(served_mcp.url, query="?record=no")
    assert other.status_code == 429
    assert other.json()["detail"]["error_type"] == "too_many"

    monkeypatch.setattr(served, "MAX_WATCHES", 0)
    watch = httpx.get(
        served_mcp.url + "/watch",
        headers={**HEADERS, "Authorization": f"Bearer {AGENT}"},
    )
    assert watch.status_code == 429


def test_kept_answers_are_capped_by_bytes():
    events = served.SessionEvents(kept=100, max_bytes=50)

    async def run():
        ids = [await events.store_event("1", "x" * 20) for _ in range(5)]
        return ids

    ids = asyncio.run(run())

    kept = list(events._events)
    assert kept == ids[-2:]
    assert events._bytes == 40


def test_a_changed_sdk_is_said_at_once():
    class Manager:
        max_sessions = 10

    with pytest.raises(served.SdkChanged):
        served.keep_answers(Manager())

    class Older:
        max_sessions = 10

        def _admit_session(self, requestor):
            return object()

    manager = Older()
    served.keep_answers(manager)
    assert manager.max_sessions == served.MAX_SESSIONS
    with pytest.raises(served.SdkChanged):
        manager._admit_session(None)


def test_a_served_mcp_server_refuses_every_local_file(monkeypatch):
    monkeypatch.setattr(mcp_server, "SERVED", True)

    with pytest.raises(mcp_server.NoLocalFiles):
        mcp_server._workdir()
