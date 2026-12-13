"""Keep repository guidance separate from a player's requested game."""
import asyncio
import pytest
from agent import GameAgent


@pytest.mark.parametrize("filename", ["AGENTS.md", "CLAUDE.md", "game_rules.md"])
def test_maintainer_documents_stay_out_of_planning(tmp_path, monkeypatch, filename):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("STUDIO_PLANNING", "0")
    marker = "private-maintainer-instruction-a38161"
    (tmp_path / filename).write_text(marker)
    goal = "A five-stage timed puzzle with a moving finish line."
    agent = GameAgent(model="stub", out_path=tmp_path / "game.html", browser=None,
                      memory_root=str(tmp_path / "memory"))
    turns = []

    async def stream(*args, **kwargs):
        turns.extend(m["content"] for m in agent._messages)
        return ('<plan>Timed puzzle</plan><criteria>Movement</criteria>'
                '<probes>[{"name":"a","expr":"1"},{"name":"b","expr":"1"},'
                '{"name":"c","expr":"1"}]</probes>')

    agent._stream = stream

    async def collect():
        return [ev async for ev in agent.run(goal, plan_only=True)]

    asyncio.run(collect())
    assert goal in "\n".join(turns)
    assert marker not in "\n".join(turns)
