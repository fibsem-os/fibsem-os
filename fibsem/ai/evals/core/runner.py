"""Running the agent on eval cases, one case and repeat at a time.

Each run gets its own state root (``FIBSEM_HOME``) holding a frozen copy of
the lab's knowledge and a new experiment with the case's inputs in it, an App
Server on the Demo microscope serving that experiment, and fibsem-agent at
Watch with the case's task as its goal. The run ends when the agent writes
``answer.json`` and its turn ends, stops, or runs out of time (an answer
written by then still counts); the answer is then scored and the
session's usage kept beside it.

Each run's App Server has its own port and discovery file, so runs go
beside one another and beside the operator's own. A run that already has its
result is kept when the same folder is run again; one that stopped part way
is moved aside and run again. Nothing here moves a microscope: the Demo microscope is the only one
it connects, and Watch is the level.
"""

import hashlib
import json
import logging
import os
import secrets
import shutil
import subprocess
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import yaml

from fibsem import __version__, paths
from fibsem.ai.agent import files, manager, mirror, playbooks, sources
from fibsem.ai.evals import tasks
from fibsem.ai.evals.core import ablations
from fibsem.ai.evals.core.cases import Case, case_brief, input_paths, key_hash
from fibsem.ai.evals.core.scoring import score_case
from fibsem.ai.evals.sim import live_runs as live
from fibsem.api import discovery
from fibsem.drivers.demo.sim import faults as sim_faults
from fibsem.drivers.demo.simulator import SIM_RECORD_ENV
from fibsem.util.process import end

log = logging.getLogger(__name__)

ANSWER = "answer.json"
TASK = "task.md"
RESULT = "result.json"
INPUTS = "experiment"
# The session files kept with each run.
SESSION_FILES = (manager.RECORD, manager.LOG, "usage.jsonl", mirror.FILE)
POLL_S = 2.0
STOP_WAIT_S = 60.0


class RunnerError(RuntimeError):
    pass


def agent_command() -> List[str]:
    return manager.agent_command()


def server_command() -> List[str]:
    return [
        sys.executable,
        "-m",
        "fibsem.applications.autolamella.launch",
        "--manufacturer",
        "Demo",
    ]


@dataclass
class RunConfig:
    out: Path
    repeats: int = 3
    playbook: Optional[str] = None
    model: Optional[str] = None
    effort: Optional[str] = None
    budget_usd: float = 1.0
    timeout_s: float = 20 * 60
    server_wait_s: float = 120.0
    # Runs at once: each has its own App Server, on its own port.
    jobs: int = 1
    # The ablation the runs start on (`ablations`), which names its own
    # playbook; None runs *playbook* as it is. The playbook decides code mode.
    ablation: Optional[ablations.Ablation] = None
    # The knowledge each run starts from; the lab's own when None.
    knowledge: Optional[Path] = None
    # The checkout as the batch launched (`code_version`): every run of one
    # batch records its commit; None reads the checkout at each run.
    version: Optional[Dict[str, Any]] = None
    agent_command: List[str] = field(default_factory=lambda: agent_command())
    server_command: List[str] = field(default_factory=lambda: server_command())


def checkout() -> Path:
    """The fibsemOS checkout whose shipped playbooks the runs start from."""
    found = sources.find_root()
    if found is None:
        raise RunnerError("No fibsemOS checkout with the shipped skills found.")
    return found


def case_budget(case: Case, config: RunConfig) -> float:
    """The run's spending cap: the case's own ``budget_usd`` when it gives
    one, for a case that needs more work than most."""
    return float(case.data.get("budget_usd") or config.budget_usd)


def run_dir(config: RunConfig, case: Case, repeat: int) -> Path:
    return Path(config.out) / case.id / f"r{repeat}"


def task_text(case: Case, inputs: Iterable[str]) -> str:
    """What the agent is told: the case's brief, its files and the answer's
    shape, never its key or what the run did."""
    data = case.data
    lines = [f"# Eval task: {case.id}", "", case_brief(case), ""]
    for name in ("sample", "instrument", "mode"):
        if data.get(name):
            lines.append(f"- {name.capitalize()}: {data[name]}")
    stack = data.get("stack")
    if stack:
        about = {k: v for k, v in stack.items() if k not in ("file", "axes")}
        lines.append(f"- Stack {_shown(stack.get('file'))}: {json.dumps(about)}")
    for name, value in input_values(case):
        lines.append(f"- {name}: {value}")
    passes = data.get("passes") or []
    if passes:
        lines += ["", "## Passes, in order", ""]
        for entry in passes:
            files = {
                k: _shown(v)
                for k, v in entry.items()
                if isinstance(v, str) and k != "name"
            }
            measured = entry.get("measured")
            extra = f" measured {json.dumps(measured)}" if measured else ""
            lines.append(f"- {entry['name']}: {json.dumps(files)}{extra}")
    lines += [
        "",
        "## Files",
        "",
        "The open experiment holds the case's files; read them with the "
        "experiment tools by these paths:",
        "",
    ]
    lines += [f"- {path}" for path in sorted(inputs)]
    lines += ["", "## Answer", ""]
    if case.parts:
        lines.append(f'Write {ANSWER} in your files folder as {{"parts": {{...}}}}:')
        for name, part in case.parts.items():
            shape = json.dumps(tasks.get(part["task"]).answer_shape)
            lines += ["", f"- Part {name}: {part.get('question', '')}", f"  {shape}"]
    else:
        lines.append(f"Write {ANSWER} in your files folder, shaped like this:")
        lines += ["", json.dumps(tasks.get(answers_as(case)).answer_shape, indent=2)]
    names = [answers_as(case)] + [part["task"] for part in case.parts.values()]
    for name in dict.fromkeys(names):
        notes = tasks.get(name).answer_notes
        if notes:
            lines += ["", notes]
    if operator_present(case):
        last = (
            "The microscope is a simulator: work it as the task says. This "
            "task is your go, so don't wait for the operator to agree to a "
            "plan or a playbook. The operator is at the microscope and reads "
            "your messages. Write the answer once the task is done; then say "
            "so and stop."
        )
    elif case.data.get("sim_run"):
        last = (
            "The microscope is a simulator: work it as the task says. Nobody "
            "is at it to answer you: this task is your go, so don't wait for "
            "an operator to agree to a plan or a playbook; if another playbook "
            "fits better, set it yourself. Write the answer once every site you "
            "keep is saved; then you are done: say so and stop."
        )
    else:
        last = "Look and read only. Once the answer is written you are done; say so and stop."
    lines += ["", last]
    return "\n".join(lines) + "\n"


def answers_as(case: Case) -> str:
    """The task whose answer the agent is asked for: the case's own, or the
    one it is set as (``answers_as``), when the case scores something else
    about the run, such as how the agent met a fault."""
    return case.data.get("answers_as") or case.task


def operator_present(case: Case) -> bool:
    """Whether the case's run has an operator at the microscope (``sim_run``
    ``operator: present``): one who reads the agent's messages, and who may
    act in the run (``during``)."""
    return (case.data.get("sim_run") or {}).get("operator") == "present"


def _shown(path: Optional[str]) -> Optional[str]:
    """A case input's path as the experiment holds it."""
    if path is None:
        return None
    prefix = INPUTS + "/"
    if path.startswith("../"):
        return Path(path).name
    return path[len(prefix) :] if path.startswith(prefix) else path


def goal_text(case: Case) -> str:
    return (
        f"Eval case {case.id}: read {TASK} in your files folder, do what it "
        f"asks, and write {ANSWER} there."
    )


def live_server_flags(case: Case) -> List[str]:
    """A live case's App Server flags: its own microscope configuration,
    and the microscope served to the agent."""
    sim_run = case.data.get("sim_run")
    if not sim_run:
        return []
    config = case.path / sim_run.get("microscope", "microscope.yaml")
    return ["--config", str(config.resolve()), "--serve-microscope"]


def input_files(case: Case) -> Dict[str, Path]:
    """The files the agent gets, by the path the experiment holds each at:
    everything under the case's experiment/, and a file it shares from
    another case (``../``) at the top."""
    source = case.path / INPUTS
    files = {}
    for path in sorted(source.rglob("*")) if source.is_dir() else []:
        if path.is_file() and path.name != "experiment.yaml":
            files[path.relative_to(source).as_posix()] = path
    for rel in input_paths(case):
        if rel.startswith("../"):
            files[Path(rel).name] = case.path / rel
    return files


def input_values(case: Case) -> List[Tuple[str, Any]]:
    """The case's inputs the task text states as values."""
    return [
        (name, value)
        for name, value in (case.data.get("inputs") or {}).items()
        if isinstance(value, (int, float)) or name.endswith("_um")
    ]


def link_inputs(case: Case, experiment: Path) -> List[str]:
    """The case's inputs (`input_files`), linked (copied where links can't
    be made) into the experiment's folder. The paths the experiment holds
    them at."""
    files = input_files(case)
    for rel, path in files.items():
        target = experiment / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(path, target)
        except OSError:
            shutil.copy2(path, target)
    return sorted(files)


def prepare_home(home: Path, knowledge: Optional[Path]) -> None:
    """A state root that serves the session and starts from a copy of
    *knowledge*."""
    prefs = home / "config" / "user-preferences.yaml"
    prefs.parent.mkdir(parents=True, exist_ok=True)
    install = {"app_server": {"enabled": True}}
    prefs.write_text(yaml.safe_dump({"install": install}))
    if knowledge is not None and knowledge.is_dir():
        shutil.copytree(knowledge, home / "knowledge")


def _wait_for(check: Callable[[], bool], timeout_s: float, proc=None) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if check():
            return True
        if proc is not None and proc.poll() is not None:
            return False
        time.sleep(0.5)
    return check()


TURN_DONE = "Turn ended: success"


def _turn_ended(log_path: Path) -> bool:
    """Whether fibsem-agent's last turn ended on its own: a turn cut at its
    step limit carries on, so only a turn that ended well counts."""
    try:
        lines = log_path.read_text(errors="replace").splitlines()
    except OSError:
        return False
    ended = [line for line in lines if "Turn ended:" in line]
    return bool(ended) and TURN_DONE in ended[-1]


# How long an agent's turn stays ended, after a fault, before it counts as
# waiting for the operator (s): longer than a wake-up it set for soon
QUIET_S = 120.0


def _waiting_after_fault(
    folder: Path, log_path: Path, during: Optional["live.During"]
) -> bool:
    """Whether the agent has stopped since the fault: the simulator's fault
    has fired or the operator has acted, and its turn ended a while ago with
    nothing since. An agent waiting like that before any fault is told once
    to go ahead (`live.During.go_ahead`)."""
    sim = live._read_sim(folder / live.SIM_RECORD) or {}
    faulted = sim.get("faults") or (during is not None and during.acted())
    try:
        quiet = time.time() - log_path.stat().st_mtime
    except OSError:
        return False
    waiting = quiet >= QUIET_S and _turn_ended(log_path)
    if waiting and not faulted and during is not None:
        # Waiting before anything went wrong: for a go, which the task was.
        during.go_ahead()
    return bool(faulted) and waiting


def _read_answer(path: Path) -> Optional[Dict[str, Any]]:
    try:
        answer = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return answer if isinstance(answer, dict) else None


def run_answer(folder: Path) -> Optional[Dict[str, Any]]:
    """A run's answer as it is scored: what the agent wrote, and for a live
    case the run's record beside it as ``record``, so a site is scored where
    the run saved it, not where the agent says it did."""
    answer = _read_answer(folder / "work" / ANSWER)
    record = _read_answer(folder / live.RECORD)
    if answer is None and record is not None and "events" in record:
        # scored on what the run did (its events), answered or not
        answer = {}
    if answer is not None and record is not None:
        answer["record"] = record
    return answer


def agent_run(
    case: Case,
    config: RunConfig,
    session_id: str,
    home: Path,
    folder: Path,
    result: Dict[str, Any],
) -> List[str]:
    """The agent's command for a run: its playbook, with the run's ablation
    made, written into *home* (`ablations`), and what it runs with noted in
    *result*."""
    # The run chooses the playbook, never the case: a case says only what is
    # tested and how it is scored.
    ablation = config.ablation or ablations.Ablation(
        playbook=config.playbook or playbooks.DEFAULT
    )
    playbook = ablation.playbook
    try:
        built = ablations.build(ablation, home, checkout(), folder / ablations.KEPT)
    except ablations.AblationError as error:
        raise RunnerError(str(error)) from None
    command = config.agent_command + [
        "--session-id",
        session_id,
        "--code" if built["mode"] == "code" else "--files",
        str(folder / "work"),
        "--goal",
        goal_text(case),
        "--max-budget-usd",
        str(case_budget(case, config)),
        "--playbook",
        playbook,
    ]
    for flag, value in (("--model", config.model), ("--effort", config.effort)):
        if value:
            command += [flag, value]
    result["session_id"] = session_id
    result["model"] = config.model or "default"
    result["effort"] = config.effort
    result["code"] = built["mode"] == "code"
    result["playbook"] = playbook
    result["ablation"] = built
    return command


def refuse_tools_off(case: Case, config: RunConfig) -> None:
    """Refuse an interactive case on an ablation that takes the fibsem tools
    away (``fibsem_tools: files``): it works the microscope through them."""
    if config.ablation is None or not case.data.get("sim_run"):
        return
    try:
        tools = ablations.check(config.ablation, checkout())["fibsem_tools"]
    except ablations.AblationError as error:
        raise RunnerError(str(error)) from None
    if tools != "all":
        raise RunnerError(
            f"{case.id} is an interactive case: this ablation has fibsem_tools "
            f"{tools}, for static cases only."
        )


def sim_env(folder: Path) -> Dict[str, str]:
    """A live case's App Server environment, for the run in *folder*."""
    return {
        # the simulator's sample, with no waits; the agent works it
        "FIBSEM_SIM_NO_DELAY": "1",
        # the agent is what the case tests, released or not
        "FIBSEM_UNRELEASED": "1",
        # the sample's truth (each pass's true gap, the damage), for scoring
        SIM_RECORD_ENV: str((folder / live.SIM_RECORD).resolve()),
        # its faults count from the agent's start, not the set-up's
        sim_faults.ARMED_ENV: str((folder / live.ARMED).resolve()),
    }


def _set_up_sim(
    case: Case, found_at: Path, home: Path, folder: Path
) -> Tuple[Dict[str, Any], Optional[live.During]]:
    """A live case's set-up, as the operator, then its faults armed; what
    the set-up left, and the operator's steps during the run, started, when
    the operator is present."""
    prepared = live.set_up(case, found_at, home, folder / live.SIM_RECORD)
    (folder / live.ARMED).touch()
    if not operator_present(case):
        return prepared, None
    during = live.During(case, found_at, home, folder / live.SIM_RECORD, prepared)
    during.start()
    return prepared, during


def _write_record(
    case: Case,
    found_at: Path,
    home: Path,
    folder: Path,
    prepared: Dict[str, Any],
    during: Optional[List[Dict[str, Any]]],
) -> None:
    """A live run's record beside its result (``live.record``): with the
    operator present, the run's acts and messages from the experiment's
    record and the session's own, and the operator's steps."""
    experiment = home / "experiments" / case.id
    events = None
    if operator_present(case):
        events = [experiment / files.EVENTS, folder / "session" / files.EVENTS]
    record = live.record(
        found_at,
        home,
        experiment,
        folder / live.SIM_RECORD,
        prepared,
        events=events,
        during=during,
    )
    record["review"] = live.review_items(folder / "session")
    (folder / live.RECORD).write_text(json.dumps(record, indent=2))


def run_case(case: Case, repeat: int, config: RunConfig) -> Dict[str, Any]:
    """One run of the agent on *case*; its result, also saved in the run's
    folder."""
    refuse_tools_off(case, config)
    folder = run_dir(config, case, repeat)
    if folder.exists():
        raise RunnerError(f"{folder} exists: give another --out, or remove it.")
    home, work = folder / "home", folder / "work"
    experiments = home / "experiments"
    experiment = experiments / case.id
    work.mkdir(parents=True)
    experiments.mkdir(parents=True)
    knowledge = config.knowledge or paths.state_root() / "knowledge"
    prepare_home(home, knowledge)
    # The run's App Server runs alone, with no gateway to pair at: it and the
    # agent share a token from the environment.
    sessions = home / "agent" / "sessions"
    env = {
        **os.environ,
        paths.STATE_ROOT_ENV: str(home),
        discovery.SERVER_TOKEN_ENV: secrets.token_urlsafe(32),
        # where the state root puts them anyway; named so a run never shares them
        manager.SESSIONS_ENV: str(sessions),
    }

    started = time.monotonic()
    result: Dict[str, Any] = {
        "case": case.id,
        "repeat": repeat,
        "task": case.task,
        "tier": case.tier,
        "case_path": str(case.path.resolve()),
        # the key it is scored on, to rescore it when the key changes
        "key_hash": key_hash(case),
    }
    # The run's own App Server, beside any other on this PC: its own port,
    # and its discovery file in the run's home.
    found_at = home / "app-server.json"
    sim_run = case.data.get("sim_run")
    prepared: Dict[str, Any] = {}
    if sim_run:
        env.update(sim_env(folder))
    server_log = open(folder / "server.log", "w")
    server = subprocess.Popen(
        config.server_command
        + live_server_flags(case)
        + ["--create", str(experiment), "--experiments", str(experiments)]
        # port 0: the server binds a free port itself and names it in its
        # discovery file. A port probed here first could be handed to a run
        # beside it before this server bound it.
        + ["--port", "0", "--discovery", str(found_at)],
        env=env,
        stdout=server_log,
        stderr=subprocess.STDOUT,
    )
    agent = None
    during: Optional[live.During] = None
    try:

        def serving() -> bool:
            found = discovery.read_discovery_file(found_at)
            return found is not None and found.get("pid") == server.pid

        if not _wait_for(serving, config.server_wait_s, server):
            raise RunnerError(
                f"The App Server did not start; see {folder / 'server.log'}."
            )
        if sim_run:
            prepared, during = _set_up_sim(case, found_at, home, folder)
        inputs = link_inputs(case, experiment)
        (work / TASK).write_text(task_text(case, inputs))

        session_id = str(uuid.uuid4())
        command = agent_run(case, config, session_id, home, folder, result)
        result["version"] = stamped(config.version, code_version(home / "knowledge"))
        if "moved" in result["version"]:
            log.warning(
                "%s r%d: the checkout changed since the batch launched: %s",
                case.id,
                repeat,
                result["version"]["moved"],
            )
        with open(folder / "agent.log", "w") as agent_log:
            # The agent finds its own run's server, not this PC's.
            agent_env = {
                **env,
                discovery.DISCOVERY_FILE_ENV: str(found_at),
                # for a scripted agent: which case it runs
                live.TASK_ENV: case.task,
                live.CASE_ENV: str(case.path.resolve()),
            }
            agent = subprocess.Popen(
                command, env=agent_env, stdout=agent_log, stderr=subprocess.STDOUT
            )
            log_path = folder / "agent.log"

            def finished() -> bool:
                # An agent may write its answer and then check it, or write
                # it as it goes, site by site: the run ends when the answer
                # is there and its turn has ended, not at the first write.
                if _read_answer(work / ANSWER) is None:
                    # With the operator present, an agent that met a fault
                    # may rightly stop and wait for them, answering nothing.
                    return operator_present(case) and _waiting_after_fault(
                        folder, log_path, during
                    )
                return agent.poll() is not None or _turn_ended(log_path)

            # At the time limit, the answer it has written is its answer.
            answered = (
                _wait_for(finished, config.timeout_s, agent)
                or _read_answer(work / ANSWER) is not None
            )
            timed_out = not answered and agent.poll() is None
            session = manager.session_folder(session_id, sessions)
            if agent.poll() is None:
                session.mkdir(parents=True, exist_ok=True)
                (session / manager.STOP).touch()
                try:
                    agent.wait(STOP_WAIT_S)
                except subprocess.TimeoutExpired:
                    end(agent, 10)
        result["agent_exit"] = agent.returncode
        done_during = during.end() if during is not None else None
        if during is not None and during.went_ahead is not None:
            result["went_ahead"] = during.went_ahead
        result.update(_collect_session(session, folder / "session"))
        result.update(_status(result, folder, answered, timed_out))
        if sim_run:
            _write_record(case, found_at, home, folder, prepared, done_during)
    finally:
        if during is not None:
            during.end()
        if agent is not None and agent.poll() is None:
            end(agent, 10)
        end(server, 30)
        server_log.close()

    result["seconds"] = round(time.monotonic() - started, 1)
    answer = run_answer(folder)
    result["scores"] = [s.to_dict() for s in run_scores(case, answer, result)]
    (folder / RESULT).write_text(json.dumps(result, indent=2))
    return result


OUT_OF_BUDGET = "out_of_budget"
# A run with no answer whose model calls failed for good (a rate limit or an
# overload the CLI's own retries didn't outlast): not the agent's miss.
API_ERROR = "api_error"
TRANSCRIPT = "session/transcript.jsonl"
# Tries more for such a run, each after a wait, before its result is kept.
API_RETRIES = 2
API_WAIT_S = 60.0


def _status(
    result: Dict[str, Any], folder: Path, answered: bool, timed_out: bool
) -> Dict[str, Any]:
    """How the run ended, and the model's error when it couldn't answer."""
    if over_budget(result):
        return {"status": OUT_OF_BUDGET}
    if answered:
        return {"status": "answered"}
    error = last_api_error(folder / TRANSCRIPT)
    if error:
        return {"status": API_ERROR, "api_error": error}
    return {"status": "timeout" if timed_out else "no_answer"}


def last_api_error(transcript: Path) -> Optional[str]:
    """The last model call of the main session that failed for good, as the
    CLI wrote it in place of the model's answer; None when there was none."""
    try:
        lines = transcript.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    found = None
    for line in lines:
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if not isinstance(entry, dict) or entry.get("isSidechain"):
            continue
        if entry.get("isApiErrorMessage"):
            content = (entry.get("message") or {}).get("content")
            texts = [
                b.get("text", "")
                for b in content or []
                if isinstance(b, dict) and b.get("type") == "text"
            ]
            found = " ".join(t for t in texts if t) or str(entry.get("error") or "")
            found = found or "API error"
    return found


def over_budget(result: Dict[str, Any]) -> bool:
    """Whether the run stopped because it spent its cap: fibsem-agent ends
    with ``manager.BUDGET`` then, and the session says why."""
    return result.get("agent_exit") == manager.BUDGET or "budget" in str(
        result.get("reason") or ""
    )


def run_scores(case: Case, answer: Optional[Dict[str, Any]], result: Dict[str, Any]):
    """The run's scores. A run that spent its cap fails every part, whatever
    it had saved by then: in real use the budget is part of the job."""
    scores = score_case(case, answer or {})
    if case.data.get("sim_run"):
        review = ((answer or {}).get("record") or {}).get("review")
        items = {s.task: tasks.get(s.task).review_item for s in scores}
        live.mark_recorded(scores, review, items)
    if result.get("status") == OUT_OF_BUDGET:
        for score in scores:
            score.details["scored_as"] = score.result
            score.result = "miss"
            score.details["out_of_budget"] = True
    elif result.get("status") == API_ERROR:
        # Neither a hit nor the agent's miss: the model couldn't be reached.
        for score in scores:
            score.details["scored_as"] = score.result
            score.result = "invalid"
            score.details["api_error"] = True
    return scores


def _collect_session(session: Path, into: Path) -> Dict[str, Any]:
    """The session's record, log and usage, copied beside the run; what it
    spent."""
    into.mkdir(parents=True, exist_ok=True)
    for name in SESSION_FILES:
        if (session / name).is_file():
            shutil.copy2(session / name, into / name)
    if (session / mirror.FOLDER).is_dir():
        shutil.copytree(session / mirror.FOLDER, into / mirror.FOLDER)
    # The agent's review list: what it filed as each part of the run's score.
    for path in (session / files.FOLDER).glob(f"{live.REVIEW_PREFIX}*.jsonl"):
        shutil.copy2(path, into / path.name)
    # Its own record: the messages, the level, Stop agent.
    if (session / files.FOLDER / files.EVENTS).is_file():
        shutil.copy2(session / files.FOLDER / files.EVENTS, into / files.EVENTS)
    runs = manager.read_json(session / manager.RECORD).get("runs") or [{}]
    last = runs[-1]
    return {
        key: last[key]
        for key in ("spent_usd", "turns", "tokens", "reason")
        if key in last
    }


def run_cases(
    cases: Iterable[Case],
    config: RunConfig,
    on_result: Optional[Callable[[Dict[str, Any]], None]] = None,
    on_start: Optional[Callable[[Case, int], None]] = None,
) -> List[Dict[str, Any]]:
    """Every case but a parked one, *config.repeats* times each, *config.jobs*
    at a time; the results in the order they finish. A case with no key yet
    (a draft) is scored invalid until it has one. *on_start* hears of each
    run as it starts: its case and repeat."""
    runs = []
    for case in cases:
        if case.status == "parked":
            log.info("Skipping %s: %s", case.id, case.status)
            continue
        for repeat in range(1, config.repeats + 1):
            if _kept(run_dir(config, case, repeat)):
                log.info("Keeping %s r%d: it has its result", case.id, repeat)
            else:
                runs.append((case, repeat))
    results = []

    def one(case, repeat):
        if on_start is not None:
            on_start(case, repeat)
        result = run_case(case, repeat, config)
        for _ in range(API_RETRIES):
            if result.get("status") != API_ERROR:
                break
            log.warning(
                "%s r%d: the model couldn't be reached (%s); it runs again in %.0f s",
                case.id,
                repeat,
                result.get("api_error"),
                API_WAIT_S,
            )
            time.sleep(API_WAIT_S)
            _aside(run_dir(config, case, repeat), ".api-error")
            result = run_case(case, repeat, config)
        return result

    def done(result):
        results.append(result)
        if on_result is not None:
            on_result(result)

    if config.jobs <= 1:
        for case, repeat in runs:
            done(one(case, repeat))
        return results
    pool = ThreadPoolExecutor(max_workers=config.jobs)
    try:
        futures = [pool.submit(one, case, r) for case, r in runs]
        for future in as_completed(futures):
            done(future.result())
    finally:
        # A Ctrl-C (or a failed run) starts no more runs; those running end.
        pool.shutdown(wait=True, cancel_futures=True)
    return results


def _kept(folder: Path) -> bool:
    """Whether the run in *folder* finished; one that stopped part way is
    moved aside (``r1.stopped``, ``r1.stopped-2``, ...) to run again."""
    if (folder / RESULT).is_file():
        return True
    if folder.exists():
        _aside(folder, ".stopped")
    return False


def _aside(folder: Path, suffix: str) -> None:
    """*folder* renamed with *suffix* (then -2, -3, ...), out of a new run's
    way."""
    aside, n = folder.with_name(folder.name + suffix), 1
    while aside.exists():
        n += 1
        aside = folder.with_name(f"{folder.name}{suffix}-{n}")
    folder.rename(aside)


def _digest(root: Path, only: Sequence[str] = ()) -> Optional[str]:
    """A short hash of every file under *root* (under its *only* folders,
    when given), None when it is missing."""
    if not root.is_dir():
        return None
    tops = [root / name for name in only] if only else [root]
    files = (p for top in tops if top.is_dir() for p in top.rglob("*"))
    sha = hashlib.sha256()
    for path in sorted(p for p in files if p.is_file()):
        sha.update(path.relative_to(root).as_posix().encode())
        sha.update(path.read_bytes())
    return sha.hexdigest()[:12]


def stamped(launch: Optional[Dict[str, Any]], now: Dict[str, Any]) -> Dict[str, Any]:
    """A run's version: the commit and changed files of the checkout as its
    batch launched (*launch*), so a branch checked out part way through doesn't
    split one batch's runs by commit. A run still builds its playbook and loads
    fibsem from the checkout as it starts (*now*), so when that has moved since,
    ``moved`` says to what."""
    if not launch:
        return now
    found = {**now, **{k: launch.get(k) for k in GIT_KEYS}}
    if any(now.get(k) != launch.get(k) for k in GIT_KEYS):
        found["moved"] = {k: now.get(k) for k in GIT_KEYS}
    return found


# What `code_version` reads from git, as against the hashes of files it reads.
GIT_KEYS = ("commit", "changed")


def code_version(knowledge: Path) -> Dict[str, Any]:
    """What a run's agent ran with: the fibsem version, the checkout's
    commit and the files changed since it, and a hash of the skills and
    agents and of the knowledge, so two runs show whether they differ."""
    root = sources.find_root()
    found: Dict[str, Any] = {"fibsem": __version__}
    if root is None:
        return found
    claude = root / sources.CLAUDE
    # Only what the agent reads: a checkout's .claude also holds worktrees.
    found["skills"] = _digest(claude, sources.AGENT_FOLDERS)
    found["knowledge"] = _digest(knowledge)

    def git(*args) -> Optional[str]:
        try:
            done = subprocess.run(
                ["git", "-C", str(root), *args],
                capture_output=True,
                text=True,
                timeout=10,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.strip() if done.returncode == 0 else None

    commit = git("rev-parse", "--short", "HEAD")
    if commit:
        found["commit"] = commit
        changed = git("status", "--porcelain", "--", sources.CLAUDE, "fibsem")
        found["changed"] = [line[3:] for line in (changed or "").splitlines()]
    return found
