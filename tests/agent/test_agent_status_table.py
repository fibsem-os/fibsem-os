"""The /status side answer's table of work done and left, made from the
App Server's record (fibsem.ai.agent.progress)."""

import asyncio

from fibsem.ai.agent import aside, progress


def _reads(**over):
    reads = {
        "summary": {
            "items": [
                {"item_name": "01", "is_failure": False},
                {"item_name": "02", "is_failure": False},
                {"item_name": "03", "is_failure": True},
            ]
        },
        "protocol": {
            "tasks": [{"name": "Setup"}, {"name": "Rough"}, {"name": "Polish"}]
        },
        "history": {
            "items": [
                {"item_name": "01", "task_name": "Setup", "task_status": "Completed"},
                {"item_name": "02", "task_name": "Setup", "task_status": "Completed"},
                {"item_name": "03", "task_name": "Setup", "task_status": "Completed"},
                {"item_name": "01", "task_name": "Rough", "task_status": "Completed"},
                {"item_name": "02", "task_name": "Rough", "task_status": "Failed"},
                {"item_name": "02", "task_name": "Polish", "task_status": "Skipped"},
                {"item_name": "01", "task_name": "Extra", "task_status": "Completed"},
            ]
        },
        "status": {
            "workflow": {
                "running": True,
                "current_task": "Rough",
                "current_item": "02",
                "queue_position": 2,
                "queue_total": 4,
            }
        },
        "plan": {"steps": [{"done": True}, {"done": False}, {"done": False}]},
    }
    reads.update(over)
    return reads


def test_the_table_counts_each_tasks_items_done_and_left():
    text = progress.table(_reads())
    assert text.startswith(progress.HEADING)
    assert "| Task | Done | Left |" in text
    # A failed item is done where it got to and never left; a skipped task
    # is not left.
    assert "| Setup | 3 | 0 |" in text
    assert "| Rough | 1 | 1 |" in text
    assert "| Polish | 0 | 1 |" in text
    # A task the history ran outside the protocol comes after it.
    assert text.index("| Extra | 1 | – |") > text.index("| Polish |")
    assert "3 items in the experiment, 1 failed." in text
    assert "Running Rough on 02, 2 of 4 in the queue." in text
    assert "Plan steps: 1 of 3 done." in text


def test_with_no_experiment_only_the_plan_shows_and_with_nothing_no_table():
    text = progress.table({"plan": {"steps": [{"done": True}]}})
    assert "| Task |" not in text and "Plan steps: 1 of 1 done." in text
    assert progress.table({}) is None


def test_long_protocols_are_cut_and_cells_stay_one_line():
    tasks = [{"name": f"T{i} | x"} for i in range(progress.MOST_ROWS + 3)]
    text = progress.table(_reads(protocol={"tasks": tasks}, history={"items": []}))
    assert "| T0 / x |" in text
    assert "| 3 more tasks | | |" in text


class Server:
    """The App Server as the harness's client sees it."""

    def __init__(self, answers):
        self.answers = answers
        self.posted = []

    def request(self, method, path, json=None, timeout=None):
        if method == "POST":
            self.posted.append((path, json))
        return Reply(self.answers.get(path) if method == "GET" else {})


class Reply:
    def __init__(self, body):
        self.body = body
        self.status_code = 200 if body is not None else 404

    def json(self):
        return self.body


class Answering:
    def __init__(self, answer):
        self.answer = answer
        self.asked = []

    async def side_question(self, question, history, timeout_s):
        self.asked.append(question)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def _server():
    reads = _reads()
    return Server({path: reads[name] for name, path in progress.READS.items()})


def test_status_answers_the_summary_then_the_table():
    server = _server()
    agent = Answering("Rough milling 02 now.")
    asides = aside.Asides(agent, lambda: server)
    asyncio.run(asides.answer("q1", aside.question_of("/status")))
    ((path, body),) = [p for p in server.posted if p[0] == "/app/experiment/messages"]
    assert body["reply_to"] == "q1"
    assert body["text"].startswith(aside.LEAD + "Rough milling 02 now.\n\n")
    assert "| Rough | 1 | 1 |" in body["text"]
    # The model is told the table comes, and its exchange keeps no table.
    assert agent.asked[0].endswith(aside.STATUS_TABLE)
    assert asides.history[0]["response"] == "Rough milling 02 now."


def test_the_table_comes_even_when_the_summary_does_not():
    server = _server()
    asides = aside.Asides(Answering(RuntimeError("no CLI")), lambda: server)
    said = asyncio.run(asides.answer("q1", aside.STATUS))
    assert "no CLI" in said and "| Setup | 3 | 0 |" in said


def test_a_plain_side_question_reads_nothing_and_gets_no_table():
    server = _server()
    agent = Answering("02 is next.")
    said = asyncio.run(aside.Asides(agent, lambda: server).answer("q1", "next?"))
    assert said == "02 is next."
    assert not agent.asked[0].endswith(aside.STATUS_TABLE)


def test_a_long_summary_is_cut_and_the_table_kept_whole():
    table = progress.table(_reads())
    text = aside.message_text("x" * 10000, table)
    assert text.endswith(table)
    assert len(text) <= len(aside.LEAD) + aside.ANSWER_LIMIT
