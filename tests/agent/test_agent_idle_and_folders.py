"""An agent with no instrument on the Hub: it ends once it has waited on a
person too long, and it asks a person for a folder it needs."""

import asyncio

from fibsem.ai.agent import harness as harness_mod
from fibsem.ai.agent import manager as sessions


def test_a_session_waiting_on_a_person_ends_once_and_only_when_still():
    async def main():
        ended = []
        for still, after_s in (
            (lambda: True, 0.05),
            (lambda: False, 0.05),
            (lambda: True, 0),
        ):

            async def check(still=still):
                return still()

            idle = harness_mod.IdleEnd(
                after_s, check, lambda after_s=after_s: ended.append(after_s)
            )
            idle.bind(asyncio.get_running_loop(), lambda line: None)
            idle.restart()
        await asyncio.sleep(0.3)
        assert ended == [0.05]

    asyncio.run(main())


def test_an_agent_asks_for_a_folder_on_its_session_folder(tmp_path):
    session = sessions.SessionFolder.open("s-1", {}, root=tmp_path)
    said = session.ask_folder("/data/papers", "the PDFs")
    assert "/data/papers" in said
    asked = sessions.read_json(session.folder / sessions.FOLDER_ASK)
    assert asked["path"] == "/data/papers" and asked["why"] == "the PDFs"
    assert session.ask_folder("", "").startswith("Refused")
