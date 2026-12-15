import json

from fibsem.ai.evals.__main__ import main
from fibsem.ai.evals.core import trace

LOG = """\
13:50:03 Model:    Claude Code's default
13:50:23 Read the fibsem-agent skill
13:50:23 Read task.md
13:50:35 Read the autolamella-polishing skill
13:50:41 Called plan_set_section {"section": "Brief"}
13:50:41 failed: Error executing tool plan_set_section: refused (409)
13:50:41 Called experiment_read_file {"path": "P2b_after_20um_eb.tif"}
13:50:43 Ran python measure.py
13:50:44 agent: The band stops thinning after P2b.
It stays near 340 nm.
13:51:13 Wrote answer.json
"""


def run_folder(tmp_path, repeat=1, result="hit"):
    folder = tmp_path / "out" / "polish" / f"r{repeat}"
    (folder / "work").mkdir(parents=True)
    (folder / "agent.log").write_text(LOG)
    (folder / "work" / "answer.json").write_text(json.dumps({"stop_after": "P2b"}))
    scores = [{"part": None, "result": result, "detail": "stopped after P2b"}]
    record = {"case": "polish", "repeat": repeat, "scores": scores, "spent_usd": 0.4}
    (folder / "result.json").write_text(json.dumps(record))
    return folder


def test_the_log_says_skills_images_tools_and_words(tmp_path):
    got = trace.read_run(run_folder(tmp_path))
    assert got.skills == ["fibsem-agent", "autolamella-polishing"]
    assert got.looked_at == ["task.md", "P2b_after_20um_eb.tif"]
    assert got.tools == {"plan_set_section": 1, "experiment_read_file": 1}
    assert got.said == ["The band stops thinning after P2b.\nIt stays near 340 nm."]
    assert got.failed and "refused" in got.failed[0]
    assert got.ran == ["python measure.py"]
    assert trace.used_text(got) == (
        "skills: fibsem-agent, autolamella-polishing; "
        "tools: plan_set_section x1, experiment_read_file x1; code: 1 command"
    )


def test_the_transcript_gives_the_agents_words_in_full(tmp_path):
    folder = run_folder(tmp_path)
    (folder / "session").mkdir()
    lines = [
        {"type": "user", "message": {"content": "go"}},
        {
            "type": "assistant",
            "message": {"content": [{"type": "text", "text": "All of it."}]},
        },
    ]
    (folder / "session" / "transcript.jsonl").write_text(
        "\n".join(json.dumps(line) for line in lines)
    )
    assert trace.read_run(folder).said == ["All of it."]


def test_trace_puts_repeats_side_by_side(tmp_path, capsys):
    run_folder(tmp_path, 1)
    run_folder(tmp_path, 2, result="late")
    assert main(["trace", str(tmp_path / "out")]) == 0
    text = capsys.readouterr().out
    assert (
        "| r1 | hit | fibsem-agent, autolamella-polishing | 2 | 1 | 2 | $0.40 |" in text
    )
    assert "### r2: late" in text and "> It stays near 340 nm." in text
    assert "- Ran: `python measure.py`" in text
    assert 'Answer: `{"stop_after": "P2b"}`' in text


def test_the_transcript_gives_the_steps_without_the_log(tmp_path):
    """Claude Code's own record: each tool call by name, in the harness's words,
    files named from the folder the agent ran in, refusals from the results."""
    folder = run_folder(tmp_path)
    (folder / "agent.log").unlink()
    work = str(folder / "work")

    def say(kind, *blocks, **extra):
        return {
            "type": kind,
            "cwd": work,
            "message": {"content": list(blocks)},
            **extra,
        }

    def use(name, **arguments):
        return {"type": "tool_use", "id": name, "name": name, "input": arguments}

    lines = [
        say("assistant", use("Skill", skill="fibsem-agent")),
        say("assistant", use("Read", file_path=f"{work}/task.md")),
        say("assistant", use("mcp__fibsem__plan_set_section", section="Brief")),
        say(
            "user",
            {
                "type": "tool_result",
                "tool_use_id": "x",
                "is_error": True,
                "content": [{"type": "text", "text": "refused (409)"}],
            },
        ),
        say("assistant", use("mcp__fibsem__experiment_read_file", path="P2b.tif")),
        say("assistant", use("Bash", command="cd / && ls")),
        say(
            "user",
            {
                "type": "tool_result",
                "tool_use_id": "y",
                "is_error": True,
                "content": "Permission to use Bash has been denied because Claude "
                "Code is running in don't ask mode.",
            },
        ),
        say("assistant", {"type": "text", "text": "It stays near 340 nm."}),
        # A subagent's line is its own, not the run's.
        say("assistant", use("Skill", skill="other"), isSidechain=True),
        "not json",
    ]
    (folder / "session").mkdir()
    (folder / "session" / "transcript.jsonl").write_text(
        "\n".join(line if isinstance(line, str) else json.dumps(line) for line in lines)
    )
    got = trace.read_run(folder)
    assert got.skills == ["fibsem-agent"]
    assert got.looked_at == ["task.md", "P2b.tif"]
    assert got.tools == {"plan_set_section": 1, "experiment_read_file": 1}
    assert got.failed[0] == "refused (409)" and len(got.failed) == 2
    # only Claude Code's own refusal counts as refused, not a tool's answer
    assert len(got.refused) == 1 and "don't ask mode" in got.refused[0]
    assert got.said == ["It stays near 340 nm."]
