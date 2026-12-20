import asyncio
from unittest.mock import MagicMock

import pytest

from agent import AgentEvent, GameAgent


@pytest.fixture
def agent(tmp_path):
    a = GameAgent(model="stub", out_path=tmp_path / "demo.html", browser=MagicMock(),
                  memory_root=str(tmp_path / "memory"), restart_n=2)
    a.interactive_build_review = True
    return a


def report(*failed):
    return dict(ok=not failed, input_test=dict(ran=True, any_change=True),
                probes=[dict(name=name, ok=name not in failed)
                        for name in ("start", "move", "turn", "score", "jump")])


def test_clean_stops_without_a_polish_turn(agent):
    assert agent._interactive_build_stop(report(), None) == "clean"
    agent._todos_items = [(False, "unfinished")]
    assert agent._interactive_build_stop(report(), None) is None


def test_persistent_mixed_evidence_requires_review(agent):
    before, after = report("move", "score"), report("move")
    for r in (before, after):
        r.update(strict_file_runtime=dict(status="fail", failure_type="asset_path_missing"),
                 errors=["Failed to load resource: 404"])
    assert agent._interactive_build_stop(after, None) is None
    assert agent._interactive_build_stop(after, before) == "check move, missing asset"
    assert after["ok"] is False
    assert agent._interactive_build_stop(report("jump"), before) is None


@pytest.mark.parametrize("change", [
    dict(page_errors=["crash"]), dict(errors=["TypeError"]), dict(test_skipped=True),
    dict(input_test=dict(ran=True, any_change=False)), dict(frozen_canvas=True),
    dict(strict_file_runtime=dict(status="fail", failure_type="startup_crash")),
])
def test_keep_repairing(agent, change):
    assert agent._interactive_build_stop(report("move") | change, report("move")) is None


def test_respect_feedback_wait_and_batch(agent):
    agent.interactive_build_review = False
    assert agent._interactive_build_stop(report(), None) is None
    agent.interactive_build_review = True
    agent.set_step_mode(True)
    assert agent._interactive_build_stop(report(), None) is None
    agent.set_step_mode(False)
    agent._pending_feedback.append("fix the menu")
    assert agent._interactive_build_stop(report(), None) is None


def test_no_restart_or_restore_after_review(agent):
    async def run(goal):
        yield AgentEvent("review", "needs review", {"preserve_build": True})
    agent.run = run
    async def go():
        return [e.kind async for e in agent.run_with_restarts("demo")]
    assert asyncio.run(go()) == ["review"]


@pytest.mark.parametrize("mixed", [False, True])
def test_browser_result_ends_iteration_loop(agent, mixed):
    from unittest.mock import AsyncMock
    agent.set_auto_step_on_failure(False)
    agent.max_iters = 3
    agent._messages = [{"role": "user", "content": "Build a canvas demo"}]
    html = ("<!DOCTYPE html><html><body><canvas width='640' height='480'></canvas>"
            "<script>const ctx=document.querySelector('canvas').getContext('2d');"
            "function draw(){requestAnimationFrame(draw);" +
            "".join(f"ctx.fillRect({i},2,3,4);" for i in range(120)) +
            "}draw();</script></body></html>")
    replies = [f"<html_file>\n{html}\n</html_file>"]
    if mixed:
        replies.append("<patch>\n<<<<<<< SEARCH\nctx.fillRect(5,2,3,4);\n=======\n"
                       "ctx.fillRect(5,3,3,4);\n>>>>>>> REPLACE\n</patch>")
        replies[0] = replies[0].replace("ctx.fillRect(5,2,3,4);", "\nctx.fillRect(5,2,3,4);\n")
    agent._stream = AsyncMock(side_effect=replies + [AssertionError("unexpected polish turn")])
    result = report() | dict(title="demo", errors=[], logs=[], warnings=[], soft_warnings=[],
                             body_sample="demo", body_chars=120, canvas=None, listeners={}, page_errors=[])
    if mixed:
        result.update(report("move"), soft_warnings=["PROBE FAILED [move]: no change"])
    from copy import deepcopy
    agent.browser.load_and_test = AsyncMock(side_effect=[deepcopy(result) for _ in replies])

    async def go():
        return [ev async for ev in agent._run_build_iterate_loop(continuation=False)]

    events = asyncio.run(go())
    assert events[-1].kind == ("review" if mixed else "done"), [(e.kind, e.text[:80]) for e in events]
    assert agent._stream.await_count == len(replies)
    assert agent.best_path.exists() == (not mixed)
