"""The Agent Server as a child process (`fibsem.server.agent.host`), started by
the gateway on the microscope computer. There it lets the agent work with no app: it
talks, plans and keeps its review list while the app is off, and reaches the
microscope once the app answers.

The gateway starts ``fibsem-agent-server`` beside itself, with no window
(``python -m fibsem.gateway.child``, stopped by its stop file), and starts it
again if it ends. It passes calls to it while no App Server answers
(`fibsem.gateway.passthrough`). A host already running on this computer, started by
hand, is used as it is and never stopped here. The gateway stops its own when
it closes.
"""

from __future__ import annotations

import logging
import subprocess
import time
from pathlib import Path
from typing import Callable, Dict, Optional

from fibsem.api.discovery import (
    DISCOVERY_DIR,
    HOST_DISCOVERY_FILE,
    read_discovery_file,
)
from fibsem.gateway import child_secrets
from fibsem.server.gateway_secret import REFUSED as THROUGH_GATEWAY
from fibsem.util.process import ends_with_this_process, kill_pid, same_process

logger = logging.getLogger(__name__)

__all__ = ["AgentHostProcess", "TARGET"]

TARGET = "fibsem.server.agent.host:serve_for_gateway"
# The least wait before starting a host again after one ended or never came
# up (its port taken, say), so a host that can't start isn't started every
# second.
RETRY_S = 30.0
STOP_WAIT_S = 5.0


def _host_file() -> Optional[dict]:
    return read_discovery_file(HOST_DISCOVERY_FILE)


def wants_a_secret(url: str, timeout_s: float = 2.0) -> bool:
    """Whether the server at *url* refuses calls without a gateway's secret
    (401 ``through_gateway``), asked with no token: a server started by hand
    answers 401 ``unauthorized`` instead, and one not answering is no leftover."""
    import httpx

    try:
        answer = httpx.get(
            f"{url.rstrip('/')}/capabilities", timeout=timeout_s, trust_env=False
        )
        detail = answer.json().get("detail") if answer.status_code == 401 else None
    except (httpx.HTTPError, ValueError, AttributeError):
        return False
    return isinstance(detail, dict) and detail.get("error_type") == THROUGH_GATEWAY


class AgentHostProcess:
    """The gateway's Agent Server: started by `ensure` (a gateway watcher) while
    none runs on this computer, stopped by `close`."""

    def __init__(
        self,
        python: str,
        home: Optional[Path] = None,
        found: Callable[[], Optional[dict]] = _host_file,
        popen: Callable[..., subprocess.Popen] = subprocess.Popen,
        clock: Callable[[], float] = time.monotonic,
        args: tuple = (),
        target: str = TARGET,
        name: str = "agent-host",
        what: str = "Agent Server",
        busy: Callable[[], bool] = lambda: False,
        wants_secret: Callable[[str], bool] = wants_a_secret,
        kill: Callable[[int], None] = kill_pid,
        said: Callable[[str], None] = lambda what: None,
        ends_with_gateway: Callable[[subprocess.Popen], bool] = ends_with_this_process,
        environment: Callable[[], Dict[str, str]] = dict,
    ) -> None:
        self._python = python
        self._home = Path(home) if home is not None else DISCOVERY_DIR
        self._found = found
        self._popen = popen
        self._clock = clock
        self._args = list(args)
        # The child's serve function, the name of its log and stop files, and
        # what the log calls it: the gateway's MCP is started the same way
        # (`fibsem.gateway.mcp`).
        self._target = target
        self._name = name
        self._what = what
        self._proc: Optional[subprocess.Popen] = None
        self._stop_file: Optional[Path] = None
        self._log: Optional[Path] = None
        self._started = float("-inf")
        self._said_ended = False
        # A leftover host found and not ended: an agent was in use then.
        self._busy = busy
        self._wants_secret = wants_secret
        self._kill = kill
        self._said = said
        self._ends_with_gateway = ends_with_gateway
        # More of the child's environment, made at each start: its link's
        # token (`fibsem.gateway.agent_link`).
        self._environment = environment
        # Each host checked once, by (pid, started): the answer and whether
        # it was said to be kept.
        self._checked: Optional[tuple] = None
        self._is_leftover = False
        self._said_kept = False

    def found(self) -> Optional[dict]:
        """The running host's discovery file (``url``, ``pid``), None while
        none runs."""
        return self._found()

    def url(self) -> Optional[str]:
        """The running host's address (the gateway's own or one started by
        hand), None while none runs."""
        found = self._found()
        return found.get("url") if found else None

    def leftover(self) -> Optional[dict]:
        """The running host when an earlier gateway left it (``{pid,
        started}``), None otherwise: read every time the page asks, its one
        check made once per host."""
        found = self._found()
        if found is None or not self._leftover(found):
            return None
        return {"pid": found.get("pid"), "started": found.get("started")}

    def replace(self) -> bool:
        """End a leftover host, whether or not an agent is in use; the next
        `ensure` starts a new one. Whether there was one."""
        found = self._found()
        if found is None or not self._leftover(found):
            return False
        self._end_leftover(found)
        return True

    def _leftover(self, found: dict) -> bool:
        proc = self._proc
        if proc is not None and proc.poll() is None:
            return False  # this gateway's own
        key = (found.get("pid"), found.get("started"))
        if key != self._checked:
            self._checked, self._said_kept = key, False
            self._is_leftover = child_secrets.for_server(
                found
            ) is None and self._wants_secret(str(found.get("url", "")))
        return self._is_leftover

    def _end_leftover(self, found: dict) -> None:
        pid = found.get("pid")
        if isinstance(pid, int) and same_process(pid, found.get("started")):
            self._kill(pid)
        self._checked = None
        logger.warning(
            "Ended the %s an earlier gateway left running (pid %s)", self._what, pid
        )
        self._said(
            f"Replaced the {self._what} an earlier gateway left running "
            f"(pid {pid}): it refused this gateway's calls."
        )

    def ensure(self) -> None:
        """Start a host when none runs on this computer and the last start was
        `RETRY_S` ago. A leftover host is ended first while no agent is in use."""
        found = self._found()
        if found is not None:
            if not self._leftover(found):
                return
            if self._busy():
                if not self._said_kept:
                    self._said_kept = True
                    self._said(
                        f"The {self._what} an earlier gateway left running "
                        f"(pid {found.get('pid')}) refuses this gateway's calls; "
                        "it is kept while an agent is in use: restart it on the page."
                    )
                return
            self._end_leftover(found)
            return  # started at the next call, once it has gone
        proc = self._proc
        if proc is not None and proc.poll() is None:
            return  # starting: its discovery file comes once it listens
        if proc is not None and not self._said_ended:
            self._said_ended = True
            logger.warning(
                "The gateway's %s ended (%s); its log is %s",
                self._what,
                proc.returncode,
                self._log,
            )
        if self._clock() - self._started < RETRY_S:
            return
        self._start()

    def _start(self) -> None:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        logs = self._home / "logs" / "gateway"
        logs.mkdir(parents=True, exist_ok=True)
        self._log = logs / f"{self._name}-{stamp}.log"
        self._stop_file = self._home / f"{self._name}-stop-{stamp}"
        self._stop_file.unlink(missing_ok=True)
        command = [
            self._python,
            "-m",
            "fibsem.gateway.child",
            str(self._stop_file),
            self._target,
            *self._args,
        ]
        self._started = self._clock()
        self._said_ended = False
        # A new secret for this start, through its environment alone: the
        # host refuses every call without it while the gateway runs.
        secret = child_secrets.make()
        env = child_secrets.environment(secret)
        try:
            env.update(self._environment())
            with open(self._log, "w") as out:
                self._proc = self._popen(
                    command,
                    env=env,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
        except OSError as error:
            self._proc = None
            logger.warning("The gateway couldn't start the %s: %s", self._what, error)
            return
        child_secrets.keep(self._proc.pid, secret)
        # Never left running by a gateway that is killed: no later one could reach it.
        self._ends_with_gateway(self._proc)
        logger.info("Gateway started the %s (pid %d)", self._what, self._proc.pid)

    def close(self, wait_s: float = STOP_WAIT_S) -> None:
        """Stop the host the gateway started, by its stop file, else killed
        after *wait_s*. A host started by hand is left running."""
        proc, stop_file = self._proc, self._stop_file
        self._proc = None
        if proc is None:
            return
        if proc.poll() is None and stop_file is not None:
            stop_file.touch()
            try:
                proc.wait(wait_s)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(2.0)
                except subprocess.TimeoutExpired:
                    pass
        if stop_file is not None:
            stop_file.unlink(missing_ok=True)
