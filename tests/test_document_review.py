import asyncio
import json
from types import SimpleNamespace

import pytest

from agent import GameAgent
import document_refs
import document_review


def fixture_agent(paths, bad=False):
    events, chunks = [], []

    async def stream(messages, **kwargs):
        data = json.loads(messages[-1]["content"])
        chunks.append(data)
        return SimpleNamespace(text=json.dumps({
            "quote": "fabricated" if bad else data["source"].strip()[:24],
            "findings": "Keep the specified values",
        }))

    agent = SimpleNamespace(
        _document_paths=paths, _planning_role=lambda: "coder",
        get_backend=lambda role: SimpleNamespace(stream_chat=stream),
        _keep_alive_for_backend=lambda backend: None, _ensure_stop_event=lambda: None,
        _record=lambda event: event, _trace=events.append, _simulator_mode=False,
        _jmr_png_mode=False, num_ctx=8192, stall_seconds=20, overall_seconds=60,
        _goal="previous task", chunks=chunks, events=events,
    )

    async def plan(*args, **kwargs):
        events.append(dict(kind="plan", evidence=document_refs.preview(agent)))
        if False:
            yield

    async def build(**kwargs):
        messages = [{"role": "user", "content": "repair"}]
        enriched = document_review.with_review(agent, messages)
        assert messages[0]["content"] == "repair"
        assert document_review.with_review(agent, enriched) == enriched
        events.append(dict(kind="build", evidence=enriched[0]["content"]))
        agent._run_session_complete = True
        if False:
            yield

    agent._run_phase_a_and_first_build = plan
    agent._run_build_iterate_loop = build
    return agent


def run(agent, **kw):
    async def collect():
        return [e async for e in GameAgent.run(agent, "use my sources", **kw)]
    return asyncio.run(collect())


def test_all_files_and_sections_before_planning(tmp_path):
    paths = {}
    for i in range(5):
        path = tmp_path / f"part{i}.txt"
        path.write_text(f"Section number {i}\n" + "α values\n" * (1500 if i == 4 else 1))
        paths[path.name] = str(path)
    agent = fixture_agent(paths)
    run(agent)
    for name, path in paths.items():
        parts = [c["source"] for c in agent.chunks if c["file"] == "attached/" + name]
        assert "".join(parts) == document_refs.extract(tmp_path / name)
    assert len(agent.chunks) > 5
    assert [e["kind"] for e in agent.events[-3:]] == ["document_review_complete", "plan", "build"]
    for e in agent.events[-2:]:
        assert "attached/part4.txt" in e["evidence"]
        assert "Keep the specified values" in e["evidence"]


@pytest.mark.parametrize("missing", [False, True])
def test_bad_evidence_or_missing_document_stops_before_plan(tmp_path, missing):
    path = tmp_path / "policy.md"
    if not missing:
        path.write_text("The value must be positive")
    agent = fixture_agent({path.name: str(path)}, bad=True)
    output = run(agent, continuation=True)
    assert output[-1].kind == "error" and "policy.md" in output[-1].text
    assert [e["kind"] for e in agent.events] == ["document_review_failed"]


def test_resume_reloads_sources_and_clear_skips_review(tmp_path):
    path = tmp_path / "rules.md"
    path.write_text("All entries have a date")
    agent = fixture_agent({path.name: str(path)})
    agent.out_path = tmp_path / "output.html"
    run(agent, continuation=True)
    assert "previous task" in agent.chunks[0]["task"]
    assert "All entries have a date" in agent.events[-1]["evidence"]
    path.write_text("All entries have a timestamp")
    run(agent, continuation=True)
    assert "timestamp" in agent.events[-1]["evidence"]
    agent._document_paths.clear()
    run(agent)
    assert len(agent.chunks) == 2
    assert agent.events[-1]["evidence"] == "repair"


def test_retry_rejects_token_quote_then_accepts_source(tmp_path):
    path = tmp_path / "prices.csv"
    path.write_text("Name,Price\nWidget,33")
    agent = fixture_agent({path.name: str(path)})
    replies = iter(["a", "Widget,33"])

    async def stream(messages, **kwargs):
        return SimpleNamespace(text=json.dumps(dict(quote=next(replies), findings="Widget costs 33")))

    agent.get_backend = lambda role: SimpleNamespace(stream_chat=stream)
    run(agent)
    assert "Widget costs 33" in agent.events[-1]["evidence"]
    assert not list(replies)
