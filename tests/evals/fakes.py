"""Stand-ins for the App Server and fibsem-agent, for the eval runner's tests.

``server --create EXP ...`` makes EXP/experiment.yaml, writes the discovery
file and waits to be ended. ``agent --session-id ID --files WORK ...`` writes
the answer in ``EVAL_FAKE_ANSWER`` (JSON) to WORK/answer.json and stops; with
none, or with ``EVAL_FAKE_KEEPS_GOING``, it waits for its session's stop file.
"""

import argparse
import json
import os
import signal
import socket
import sys
import time
from pathlib import Path


def server(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--create", type=Path)
    parser.add_argument("--experiments", type=Path)
    parser.add_argument("--manufacturer")
    parser.add_argument("--port", type=int)
    parser.add_argument("--discovery", type=Path)
    args = parser.parse_args(argv)
    args.create.mkdir(parents=True)
    (args.create / "experiment.yaml").write_text("app: fake\n")
    found = (
        args.discovery
        or Path(os.environ.get("FIBSEM_HOME") or Path.home() / ".fibsem")
        / "app-server.json"
    )
    found.parent.mkdir(parents=True, exist_ok=True)
    port = args.port
    if port == 0:
        # as the App Server does: bind a free port and keep it while running
        held = socket.socket()
        held.bind(("127.0.0.1", 0))
        port = held.getsockname()[1]
    url = f"http://127.0.0.1:{port or 1}"
    found.write_text(json.dumps({"url": url, "connect_token": "x", "pid": os.getpid()}))
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    while True:
        time.sleep(0.2)


def agent(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--session-id")
    parser.add_argument("--files", type=Path)
    parser.add_argument("--code", type=Path)
    parser.add_argument("--playbook")
    parser.add_argument("--model")
    parser.add_argument("--goal")
    parser.add_argument("--max-budget-usd")
    args, _ = parser.parse_known_args(argv)
    code = args.code is not None
    args.files = args.code if code else args.files
    given = os.environ.get("FIBSEM_AGENT_SESSIONS")
    sessions = (
        Path(given)
        if given
        else Path(os.environ.get("FIBSEM_HOME") or Path.home() / ".fibsem")
        / "agent"
        / "sessions"
    )
    folder = sessions / f"2026-01-01-000000-{args.session_id}"
    folder.mkdir(parents=True)
    task = (args.files / "task.md").read_text()
    record = {
        "session_id": args.session_id,
        "goal": args.goal,
        "task_chars": len(task),
        "code": code,
        "playbook": args.playbook,
        "model": args.model,
        "server": json.loads(Path(os.environ["FIBSEM_DISCOVERY_FILE"]).read_text())[
            "url"
        ],
    }
    answer = os.environ.get("EVAL_FAKE_ANSWER")
    if os.environ.get("EVAL_FAKE_OVER_BUDGET"):
        # Saves part of an answer, then spends its cap as fibsem-agent says.
        if answer is not None:
            (args.files / "answer.json").write_text(answer)
        record["runs"] = [
            {"spent_usd": 1.0, "turns": 9, "reason": "its budget is spent"}
        ]
        (folder / "session.json").write_text(json.dumps(record))
        sys.exit(2)
    if answer is not None:
        (args.files / "answer.json").write_text(answer)
    if answer is None or os.environ.get("EVAL_FAKE_KEEPS_GOING"):
        # Works on (after its answer, checking it) until it is stopped.
        while not (folder / "stop").exists():
            time.sleep(0.2)
    record["runs"] = [{"spent_usd": 0.25, "turns": 3, "reason": "stopped"}]
    (folder / "session.json").write_text(json.dumps(record))


if __name__ == "__main__":
    {"server": server, "agent": agent}[sys.argv[1]](sys.argv[2:])
