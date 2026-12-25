"""Planning-turn retry: when a planning reply parses with no usable
<criteria>/<probes> (a degenerate repetition cut-off truncated the structured
output), run() re-streams ONCE and recovers. Trace-evidenced 2026-05-31
(street-fighter / bomberman plan eval). Deterministic — _stream is scripted,
no model/browser."""
from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from agent import GameAgent  # noqa: E402
from ollama_io import StreamResult  # noqa: E402

_COMPLETE = (
    "<plan>2D fighter</plan>\n"
    "<criteria>Both fighters visible facing each other with health bars; "
    "J punches, K kicks.</criteria>\n"
    '<probes>[{"name":"a","expr":"1"},{"name":"b","expr":"1"},'
    '{"name":"c","expr":"1"}]</probes>'
)
# Truncated by a repetition tail — no </plan>, no <criteria>, no <probes>.
_INCOMPLETE = "<plan>2D fighter, cooldown reset cooldown reset cooldown reset"


def _agent(tmp_path):
    a = GameAgent(model="stub", out_path=tmp_path / "g.html",
                  browser=MagicMock(), max_iters=1,
                  memory_root=str(tmp_path / "mem"))

    async def _no_vlm(role):
        return False
    a._detect_vlm = _no_vlm  # avoid backend capability probe
    return a


def _drive(agent, replies, *, on_stream=None):
    seq = iter(replies)

    async def fake_stream(on_token, **kw):
        if on_stream is not None:
            on_stream(agent._messages[-1]["content"])
        return next(seq)
    agent._stream = fake_stream
    events = []

    async def go():
        async for ev in agent.run("a 2D fighting game with punch and kick",
                                  plan_only=True):
            events.append(ev)
    asyncio.run(go())
    return events


def test_incomplete_plan_triggers_one_retry_and_recovers(tmp_path):
    a = _agent(tmp_path)
    events = _drive(a, [_INCOMPLETE, _COMPLETE])
    # Recovered criteria + probes from the retry.
    assert a._criteria and "health" in a._criteria.lower()
    assert a._probes and len(a._probes) >= 3
    # Two plan events: the incomplete one, then the retry.
    assert [e.kind for e in events].count("plan") == 2
    assert all("Your previous reply was cut off" not in m["content"]
               for m in a._messages)


def test_plan_token_cap_does_not_queue_html_retry_coaching(tmp_path, monkeypatch):
    a = _agent(tmp_path)
    backend = a.get_backend("coder")
    monkeypatch.setattr(backend, "stream_chat", AsyncMock(return_value=StreamResult(
        text="", tokens=0, duration_s=1, stalled=False,
        completion_tokens=12000, max_tokens_hit=True,
    )))
    a._messages = [{"role": "user", "content": "Plan a game."}]
    asyncio.run(a._stream(None, stage="plan"))
    assert not a._pending_coaching
    assert backend.stream_chat.call_args.kwargs["options"]["_stage"] == "plan"
    a._plan_retry_done = True
    asyncio.run(a._stream(None, stage="plan"))
    assert backend.stream_chat.call_args.kwargs["options"]["_stage"] == "plan_retry"
    asyncio.run(a._stream(None, stage="first_build"))
    assert backend.stream_chat.call_args.kwargs["options"]["_stage"] == "first_build"
    assert not backend.stream_chat.call_args.kwargs["options"].get("_planned_browser_build")
    a._criteria = "visible movement"
    a._probes = [{"name":"movement"}]
    a._simulator_mode = False
    asyncio.run(a._stream(None, stage="first_build"))
    assert backend.stream_chat.call_args.kwargs["options"]["_planned_browser_build"]
    a._current_file = "existing project"
    asyncio.run(a._stream(None, stage="first_build"))
    assert not backend.stream_chat.call_args.kwargs["options"].get("_planned_browser_build")


def test_complete_plan_does_not_retry(tmp_path):
    a = _agent(tmp_path)
    # If a second _stream were called, next() would raise StopIteration.
    events = _drive(a, [_COMPLETE])
    assert a._criteria and a._probes
    assert [e.kind for e in events].count("plan") == 1


def test_inline_pixel_plan_retry_does_not_request_sidecar_assets(tmp_path):
    a = _agent(tmp_path)
    a.set_simulator_mode(True)
    a._animation_expected = lambda: True
    prompts = []
    _drive(a, [_INCOMPLETE, _COMPLETE], on_stream=prompts.append)
    retry = next(prompt for prompt in prompts if "previous reply was cut off" in prompt)
    assert "<probes>" in retry
    assert "<assets>" not in retry


def test_retry_is_bounded_to_once(tmp_path):
    a = _agent(tmp_path)
    # Both attempts incomplete -> retry fires once, then proceeds (no loop).
    events = _drive(a, [_INCOMPLETE, _INCOMPLETE])
    assert [e.kind for e in events].count("plan") == 1  # retry reply had nothing parseable -> not re-yielded
    assert a._plan_retry_done is True


def test_oversized_incomplete_plan_is_stubbed_before_retry(tmp_path):
    """Huge CoT without tags must not sit in history during retry prefill."""
    a = _agent(tmp_path)
    huge = "<plan>partial " + ("cooldown reset " * 2000)
    assert len(huge) > GameAgent._INCOMPLETE_PLAN_STUB_MIN_CHARS
    _drive(a, [huge, _COMPLETE])
    planning = [
        m for m in a._messages
        if m.get("role") == "assistant" and m.get("phase") == "planning"
    ]
    assert planning
    # Retry recovered: the planning blob is the complete reply, not CoT.
    assert a._criteria and a._probes
    assert "cooldown reset" not in (planning[-1].get("content") or "")
    assert "<criteria>" in (planning[-1].get("content") or "")


def test_maybe_stub_incomplete_plan_content_threshold():
    small = "x" * 100
    assert GameAgent._maybe_stub_incomplete_plan_content(small) is None
    huge = "y" * (GameAgent._INCOMPLETE_PLAN_STUB_MIN_CHARS + 1)
    stub = GameAgent._maybe_stub_incomplete_plan_content(huge)
    assert stub == GameAgent._INCOMPLETE_PLAN_STUB
    assert len(stub) < 200


def test_stub_incomplete_plan_in_messages_only_planning(tmp_path):
    a = _agent(tmp_path)
    huge = "z" * (GameAgent._INCOMPLETE_PLAN_STUB_MIN_CHARS + 50)
    a._messages = [
        {"role": "user", "content": "plan"},
        {"role": "assistant", "phase": "planning", "content": huge},
    ]
    assert a._stub_incomplete_plan_in_messages() is True
    assert a._messages[-1]["content"] == GameAgent._INCOMPLETE_PLAN_STUB


# ---------------------------------------------------------------------------
# Probe-quality retry: a plan that parses fine but whose probes are ALL
# structural-only gets ONE corrective re-prompt for an input→delta probe.
# 2026-05-31 prompt-library sweep: the passive nudge alone left 24/26
# prompts at probe_quality_ratio 0.0, so this escalates to a re-stream.
# ---------------------------------------------------------------------------

# Parses cleanly (criteria + 3 probes) but every probe is structural-only.
_STRUCTURAL_ONLY = (
    "<plan>top-down mover</plan>\n"
    "<criteria>Player visible; ArrowRight moves the player right.</criteria>\n"
    '<probes>[{"name":"canvas","expr":"!!document.querySelector(\'canvas\')"},'
    '{"name":"state","expr":"!!window.state"},'
    '{"name":"player","expr":"!!state && !!state.player"}]</probes>'
)
# Retry reply: keeps structural probes AND adds an input→delta dynamic probe.
_WITH_DYNAMIC = (
    "<plan>top-down mover</plan>\n"
    "<criteria>Player visible; ArrowRight moves the player right.</criteria>\n"
    '<probes>[{"name":"canvas","expr":"!!document.querySelector(\'canvas\')"},'
    '{"name":"input_moves_player","expr":"(async()=>{const x0=state.player.x;'
    "window.dispatchEvent(new KeyboardEvent('keydown',{code:'ArrowRight'}));"
    'await new Promise(r=>setTimeout(r,250));return state.player.x!==x0;})()"}]'
    "</probes>"
)


def test_all_structural_probes_trigger_probe_quality_retry(tmp_path):
    a = _agent(tmp_path)
    events = _drive(a, [_STRUCTURAL_ONLY, _WITH_DYNAMIC])
    # Retry was adopted: probes now include the dynamic input→delta probe.
    assert a._probe_quality_retry_done is True
    names = [p.get("name") for p in a._probes]
    assert "input_moves_player" in names
    assert GameAgent._classify_probes_dynamic(a._probes)["ratio"] > 0.0
    # Two plan events: the structural-only one, then the recovered retry.
    assert [e.kind for e in events].count("plan") == 2


def test_plan_with_dynamic_probe_does_not_retry(tmp_path):
    a = _agent(tmp_path)
    # A single reply that already has a dynamic probe -> no second _stream.
    events = _drive(a, [_WITH_DYNAMIC])
    assert a._probe_quality_retry_done is False
    assert [e.kind for e in events].count("plan") == 1


def test_probe_quality_retry_keeps_original_when_no_improvement(tmp_path):
    a = _agent(tmp_path)
    # Retry STILL all-structural -> not adopted; original probes kept plus
    # one harness-injected input_moves_player dynamic probe.
    events = _drive(a, [_STRUCTURAL_ONLY, _STRUCTURAL_ONLY])
    assert a._probe_quality_retry_done is True
    assert GameAgent._classify_probes_dynamic(a._probes)["ratio"] > 0.0
    names = [p.get("name") for p in a._probes]
    assert "input_moves_player" in names
    # Original structural probes retained (3 of them) + 1 inject = 4.
    assert len(a._probes) == 4
    # Only the first plan was yielded; the non-improving retry was not.
    assert [e.kind for e in events].count("plan") == 1


def test_offline_3d_plan_keeps_webgl_with_inline_media():
    from prompts_v1 import plan_instruction

    msg = plan_instruction(goal=(
        "Build a 3D Three.js voxel sandbox with colorful textures and save. "
        "Use original procedural assets with no CDN, modules, separate asset or sound generation."
    ))
    assert "three.js library path supplied" in msg
    assert "Create visuals and audio in the game code" in msg
    assert "<assets>" not in msg
    assert "<sounds>" not in msg


def test_syntax_retry_replaces_only_named_bad_probe_and_keeps_plan(tmp_path):
    a = _agent(tmp_path)
    plan = _WITH_DYNAMIC.replace(
        '"name":"canvas","expr":"!!document.querySelector(\'canvas\')"',
        '"name":"canvas","expr":"!!document.querySelector(\'canvas\'"',
    )
    repair = (
        '<probes>[{"name":"canvas","expr":"!!window.document"},'
        '{"name":"input_moves_player","expr":"false"}]</probes>'
    )
    _drive(a, [plan, repair])
    probes = {p["name"]: p["expr"] for p in a._probes}
    assert probes["canvas"] == "!!window.document"
    assert "KeyboardEvent" in probes["input_moves_player"]
    assert "Player visible" in a._criteria


def test_only_empty_reasoning_cap_uses_direct_plan_retry(tmp_path, monkeypatch):
    from backend import BackendInfo
    for name in ("REASONING_EFFORT", "QWEN_REASONING_EFFORT", "QWEN_ENABLE_THINKING"):
        monkeypatch.delenv(name, raising=False)
    a = _agent(tmp_path)
    backend = a.get_backend("coder")
    monkeypatch.setattr(backend, "info", BackendInfo("vllm", "Qwen4-35B-A3B", "test", "stub"))
    a._messages = [{"role": "user", "content": "Plan"}]

    def request(stage, text="", capped=True):
        result = StreamResult(text=text, tokens=0, duration_s=1, stalled=False,
                              max_tokens_hit=capped, thinking_tokens=11000)
        monkeypatch.setattr(backend, "stream_chat", AsyncMock(return_value=result))
        asyncio.run(a._stream(None, stage=stage))
        return backend.stream_chat.call_args.kwargs["options"]

    assert "_disable_thinking" not in request("plan")
    a._plan_retry_done = True
    retry = request("plan", text=_COMPLETE, capped=False)
    assert retry["_stage"] == "plan_retry" and retry["_disable_thinking"]
    assert "_disable_thinking" not in request("first_build")
    assert "_disable_thinking" not in request("plan", text=_INCOMPLETE)
    assert "_disable_thinking" not in request("plan")
    monkeypatch.setenv("REASONING_EFFORT", "high")
    assert "_disable_thinking" not in request("plan")
