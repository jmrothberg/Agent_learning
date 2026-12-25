"""Stream-visibility tests (2026-06-12, trace 20260612_132314).

A coder stream ran 24+ minutes at ~12 tok/s (18K+ tokens) while the TUI
console printed NOTHING for 9+ minutes — a healthy long generation was
indistinguishable from a hang, and the agent's runaway_stream_warning
only went to the trace. These tests pin the display-only fixes:

  * mega-line flush — a huge no-newline buffer flushes as a partial line
  * [stream alive] console line — tokens flowing, nothing printable
  * one-shot console mirror of the 15K runaway floor
  * brevity nudge in the [AUTONOMOUS PLAYTEST] feedback text

Nothing here aborts or truncates a stream (standing no-cutoff rule).
"""

from __future__ import annotations

import inspect
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from chat import CodingBoxApp  # noqa: E402
from agent import GameAgent, AgentEvent  # noqa: E402


def _app_stub() -> CodingBoxApp:
    """CodingBoxApp without Textual init — matches test_auto_staff pattern."""
    app = CodingBoxApp.__new__(CodingBoxApp)
    app.agent = None  # _emit_token resolves role "coder" without an agent
    app._stream_buf = ""
    app._server_usage = {}
    app._previous_server_usage = {}
    app._stream_tokens = 0
    app._stream_think_tokens = 0
    app._stream_started_at = 0.0
    app._last_token_at = 0.0
    app._is_streaming = True
    app._last_console_flush_at = 0.0
    app._last_stream_alive_note_at = 0.0
    app._last_emit_status_at = 0.0
    app._runaway_console_warned = False
    app._raw_lines: list[str] = []
    app._info_lines: list[str] = []
    app._log_raw = lambda line: app._raw_lines.append(line)
    app._log_info = lambda line: app._info_lines.append(line)
    app._model2_stream_tokens = 0
    app._model2_stream_think_tokens = 0
    app._model2_stream_started_at = 0.0
    app._model2_last_token_at = 0.0
    app._model2_is_streaming = False
    app._model3_stream_tokens = 0
    app._model3_stream_think_tokens = 0
    app._model3_stream_started_at = 0.0
    app._model3_last_token_at = 0.0
    app._model3_is_streaming = False
    app._think_buf = ""
    app._show_thinking = False
    return app


# ---------------------------------------------------------------------------
# Mega-line flush
# ---------------------------------------------------------------------------


def test_megaline_flushes_without_newline():
    app = _app_stub()
    app._emit_token("x" * (CodingBoxApp._STREAM_PARTIAL_FLUSH_CHARS + 100))
    assert app._raw_lines, "a huge no-newline buffer must flush as a partial line"
    assert app._stream_buf == ""
    assert app._last_console_flush_at > 0.0


def test_normal_short_pieces_buffer_until_newline():
    app = _app_stub()
    app._emit_token("const x = 1; ")
    assert app._raw_lines == []
    assert app._last_console_flush_at == 0.0
    app._emit_token("const y = 2;\n")
    assert app._raw_lines == ["const x = 1; const y = 2;"]
    assert app._last_console_flush_at > 0.0


# ---------------------------------------------------------------------------
# Runaway console mirror
# ---------------------------------------------------------------------------


def test_runaway_console_warning_fires_once():
    app = _app_stub()
    app._stream_tokens = CodingBoxApp._RUNAWAY_CONSOLE_FLOOR - 1
    app._emit_token("a")  # crosses the floor
    warnings = [l for l in app._info_lines if "long stream" in l]
    assert len(warnings) == 1
    app._emit_token("b")  # past the floor — must NOT repeat
    warnings = [l for l in app._info_lines if "long stream" in l]
    assert len(warnings) == 1
    assert app._runaway_console_warned is True


# ---------------------------------------------------------------------------
# [stream alive] line
# ---------------------------------------------------------------------------


def test_stream_alive_fires_when_tokens_flow_but_nothing_prints():
    app = _app_stub()
    now = time.monotonic()
    app._stream_tokens = 18_000
    app._stream_started_at = now - 1400.0
    app._last_token_at = now - 1.0          # tokens flowing
    app._last_console_flush_at = now - 600.0  # 10 min of silence
    app._maybe_note_stream_alive()
    alive = [l for l in app._info_lines if "stream alive" in l]
    assert len(alive) == 1
    assert "18,000" in alive[0]


def test_stream_alive_rate_limited():
    app = _app_stub()
    now = time.monotonic()
    app._stream_tokens = 18_000
    app._stream_started_at = now - 1400.0
    app._last_token_at = now - 1.0
    app._last_console_flush_at = now - 600.0
    app._maybe_note_stream_alive()
    app._maybe_note_stream_alive()  # immediate second tick — suppressed
    alive = [l for l in app._info_lines if "stream alive" in l]
    assert len(alive) == 1


def test_stream_alive_silent_when_output_is_recent():
    app = _app_stub()
    now = time.monotonic()
    app._stream_tokens = 2_000
    app._stream_started_at = now - 120.0
    app._last_token_at = now - 1.0
    app._last_console_flush_at = now - 5.0  # console is advancing fine
    app._maybe_note_stream_alive()
    assert not any("stream alive" in l for l in app._info_lines)


def test_stream_alive_silent_when_tokens_stalled():
    """Tokens NOT flowing is a stall — the status panel covers that;
    the alive line must stay quiet so the two states are distinct."""
    app = _app_stub()
    now = time.monotonic()
    app._stream_tokens = 18_000
    app._stream_started_at = now - 1400.0
    app._last_token_at = now - 60.0          # no tokens for a minute
    app._last_console_flush_at = now - 600.0
    app._maybe_note_stream_alive()
    assert not any("stream alive" in l for l in app._info_lines)


def test_stream_alive_silent_when_not_streaming():
    app = _app_stub()
    app._is_streaming = False
    app._maybe_note_stream_alive()
    assert app._info_lines == []


# ---------------------------------------------------------------------------
# Brevity nudge in the autonomous-playtest ask
# ---------------------------------------------------------------------------


def test_autonomous_feedback_contains_brevity_nudge():
    src = inspect.getsource(GameAgent._run_autonomous_playtest)
    assert "Keep your reply brief" in src
    assert "no extended analysis" in src
    # The nudge must live INSIDE the feedback text, before the queue call.
    i_nudge = src.index("Keep your reply brief")
    i_queue = src.index("_queue_internal_feedback(feedback_text)")
    assert i_nudge < i_queue


# ---------------------------------------------------------------------------
# Guard-abort events reach the TUI (donkey-kong 20260628)
# ---------------------------------------------------------------------------


def test_stream_ui_events_queue_and_drain():
    a = GameAgent.__new__(GameAgent)
    a._pending_stream_ui_events = []
    ev = AgentEvent(
        "info",
        "Repetition loop detected",
        {"stall_reason": "repetition_loop", "loop_kind": "inline_data_bloat"},
    )
    traced: list[AgentEvent] = []
    a._record = lambda e: traced.append(e) or e  # type: ignore[method-assign]
    a._queue_stream_ui_event(ev)
    assert traced == [ev]
    assert a._pending_stream_ui_events == [ev]
    drained = a._drain_stream_ui_events()
    assert drained == [ev]
    assert a._pending_stream_ui_events == []


def test_repetition_abort_message_matches_loop_kind():
    from agent import _repetition_loop_abort_message

    msg = _repetition_loop_abort_message(
        tokens=31051,
        duration_s=1974.0,
        loop_kind="inline_data_bloat",
        loop_line=None,
    )
    assert "8-line block" in msg
    assert "same 1-2 short lines" not in msg
    assert "reason=inline_data_bloat" in msg


def test_info_stall_reason_sets_last_stall_and_banner():
    app = CodingBoxApp.__new__(CodingBoxApp)
    app.agent = None
    app._last_stall_reason = (
        "repetition loop (inline_data_bloat) after 31051 tok — kept partial output"
    )
    app._activity_label = ""
    app._activity_role = "coder"
    app._is_streaming = False
    app._model2_is_streaming = False
    app._model3_is_streaming = False
    app._stream_tokens = 0
    app._stream_think_tokens = 0
    app._stream_started_at = 0.0
    app._last_token_at = 0.0
    app._model2_stream_tokens = 0
    app._model2_stream_think_tokens = 0
    app._model2_stream_started_at = 0.0
    app._model2_last_token_at = 0.0
    app._model3_stream_tokens = 0
    app._model3_stream_think_tokens = 0
    app._model3_stream_started_at = 0.0
    app._model3_last_token_at = 0.0
    app._session_model = "stub"
    app._session_backend2 = None
    app._session_backend3 = None
    activity = app._render_activity_line()
    assert "Last stall" in activity
    assert "inline_data_bloat" in activity


def test_run_drains_stream_ui_events_after_stream():
    from agent import module_inspect_source
    src = module_inspect_source()
    assert "for _ev in self._drain_stream_ui_events():" in src
    # A coder turn can contain several tool calls. Its UI events drain
    # once the turn returns, just like a single stream.
    calls = src.count("await self._stream(") + src.count("await coder_turn(")
    assert calls == src.count("for _ev in self._drain_stream_ui_events():")


def test_tok_per_s_clock_starts_at_first_token():
    """Prefill wait must not dilute Activity tok/s (decode clock only)."""
    app = _app_stub()
    app._model2_stream_tokens = 0
    app._model2_stream_started_at = 0.0
    app._model2_last_token_at = 0.0
    app._model3_stream_tokens = 0
    app._model3_stream_started_at = 0.0
    app._model3_last_token_at = 0.0
    # Simulate: stream started 60s ago (prefill), then first tokens arrive.
    t_request = time.monotonic() - 60.0
    app._stream_started_at = t_request
    app._emit_token("a")
    # First token resets the decode clock near "now", not request start.
    assert app._stream_started_at > t_request + 50.0
    t_first = app._stream_started_at
    for _ in range(99):
        app._emit_token("x")
    assert app._stream_tokens == 100
    # Subsequent tokens must not move the decode clock.
    assert app._stream_started_at == t_first
    detail = app._format_stream_activity_detail(
        label="streaming coder",
        tokens=app._stream_tokens,
        stream_started_at=app._stream_started_at,
        last_token_at=app._last_token_at,
        is_streaming=True,
    )
    # 100 tok after ~60s prefill would look like ~1.6 tok/s if wall-clock;
    # decode window is tiny → reported rate should be clearly >> 10.
    assert "tok/s" in detail
    # Pull the numeric rate from "… N tok, R tok/s, …"
    import re
    m = re.search(r"([\d.]+) tok/s", detail)
    assert m is not None
    assert float(m.group(1)) > 10.0


def test_heartbeat_tok_per_s_uses_decode_clock():
    """agent_stream heartbeat / stream_done must exclude prefill from tok/s."""
    import agent_stream as asm
    src = inspect.getsource(asm)
    assert '"first_token_at": None' in src
    assert "decode_elapsed" in src
    assert '_ft = hb_state.get("first_activity_at")' in src
    assert "think_tokens" in src
    assert "on_thinking" in src
    assert "thinking_tokens" in src


def test_thinking_tokens_do_not_print_cot():
    """GLM hidden CoT must bump the think counter without dumping text (BATTLEZO)."""
    app = _app_stub()
    app._emit_thinking_token("secret chain of thought")
    assert app._raw_lines == []
    assert app._stream_buf == ""
    # Chunk token estimator counts ~len/3.5 on batched chunks so oMLX MTP tok/s
    # isn't 10x under-reported; single short chunks still count as 1.
    assert app._stream_think_tokens >= 1
    assert app._last_token_at > 0.0
    assert app._stream_tokens == 0


def test_showthinking_prints_cot_prefixed():
    app = _app_stub()
    app._show_thinking = True
    app._emit_thinking_token("hello think\n")
    assert app._stream_think_tokens >= 1
    assert any(l.startswith("[think] ") and "hello think" in l for l in app._raw_lines)


def test_showthinking_toggle_on_off():
    app = _app_stub()
    app._update_status = lambda: None  # type: ignore[method-assign]
    logged: list[str] = []
    app._log_info = lambda line: logged.append(str(line))  # type: ignore[method-assign]
    app._cmd_toggle_showthinking("on")
    assert app._show_thinking is True
    app._cmd_toggle_showthinking("off")
    assert app._show_thinking is False
    assert any("ON" in l for l in logged)
    assert any("OFF" in l for l in logged)


def test_thinking_level_maps_and_sets_env(monkeypatch):
    """/thinking medium is the default; GLM sends high, Qwen sends medium."""
    monkeypatch.setenv("REASONING_EFFORT", "medium")
    app = _app_stub()
    app._update_status = lambda: None  # type: ignore[method-assign]
    app._thinking_level = "medium"
    app._session_model = "GLM-5.3-Flash-MLX-6bit"
    app._next_model = None
    logged: list[str] = []
    app._log_info = lambda line: logged.append(str(line))  # type: ignore[method-assign]
    app._cmd_set_thinking("medium")
    assert app._thinking_level == "medium"
    assert os.environ.get("REASONING_EFFORT") == "medium"
    assert any("high" in l for l in logged)  # GLM native mapping
    logged.clear()
    app._session_model = "Qwen3.8-27B-mxfp8"
    app._cmd_set_thinking("high")
    assert app._thinking_level == "high"
    assert any("xhigh" in l for l in logged)


def test_stream_does_not_double_prepend_echoed_prefill():
    """DIGDUGDI 20260910_162103: oMLX rendered the `<html_file>` prefill as a
    finished turn, the model re-emitted it, and _stream prepended it again →
    reply began with two `<html_file>` openers. The return path must detect
    a reply that already starts with the prefill and skip the prepend."""
    src = inspect.getsource(GameAgent._stream)
    assert "prefill_echo_detected" in src
    assert "result.text.lstrip().startswith(_pf)" in src
    # The normal (non-echo) prepend is still the fallback.
    assert "(prefill + result.text) if prefill_used else result.text" in src


def test_activity_shows_thinking_not_waiting():
    app = _app_stub()
    now = time.monotonic()
    app._stream_started_at = now - 5.0
    app._last_token_at = now
    detail = app._format_stream_activity_detail(
        label="streaming coder",
        tokens=0,
        stream_started_at=app._stream_started_at,
        last_token_at=app._last_token_at,
        is_streaming=True,
        think_tokens=1234,
    )
    assert "waiting" not in detail
    assert "thinking" in detail
    assert "1,234" in detail
    assert "live" in detail


def test_activity_waiting_when_no_think_and_no_content():
    app = _app_stub()
    now = time.monotonic()
    detail = app._format_stream_activity_detail(
        label="streaming coder",
        tokens=0,
        stream_started_at=now - 5.0,
        last_token_at=0.0,
        is_streaming=True,
        think_tokens=0,
    )
    assert "waiting for first token" in detail


def test_activity_content_plus_think_note():
    app = _app_stub()
    now = time.monotonic()
    detail = app._format_stream_activity_detail(
        label="streaming coder",
        tokens=80,
        stream_started_at=now - 2.0,
        last_token_at=now,
        is_streaming=True,
        think_tokens=400,
    )
    assert "80 tok" in detail
    assert "+400 think" in detail


def test_delta_thinking_text_openai_and_omlx_keys():
    from backend import _delta_thinking_text

    assert _delta_thinking_text({"reasoning_content": "hmm"}) == "hmm"
    assert _delta_thinking_text({"reasoning": "plan"}) == "plan"
    assert _delta_thinking_text({"content": "hi"}) == ""
    assert _delta_thinking_text(None) == ""


def test_ttft_captured_and_displayed_with_mtp_chunk_tokens():
    """DONKEYK2 20261128: TTFT must survive token 1 and MTP batches must scale tok/s."""
    app = _app_stub()
    app._stream_ttft_s = None
    app._stream_started_at = time.monotonic() - 4.0
    # 35-char batched oMLX MTP chunk (~10 BPE tokens), vs short 1-token chunk.
    assert app._estimate_chunk_tokens("hi") == 1
    assert app._estimate_chunk_tokens("const player = { x: 100, y: 200 };\n") >= 8
    app._emit_token("const player = { x: 100, y: 200 };\n")
    assert app._stream_ttft_s is not None and 3.5 <= app._stream_ttft_s <= 5.0
    detail = app._format_stream_activity_detail(
        label="iter 1 reply",
        tokens=app._stream_tokens,
        stream_started_at=app._stream_started_at - 1.0,
        last_token_at=app._last_token_at,
        is_streaming=True,
        ttft_s=app._stream_ttft_s,
    )
    assert "ttft " in detail
    assert "tok/s" in detail


def test_ctrl_d_force_done_sets_session_complete_and_stops_restarts():
    """DONKEYK2 20261128: Ctrl+D ship must set _run_session_complete and break
    out of run_with_restarts instead of launching restart attempt 2/2."""
    loop_src = inspect.getsource(GameAgent._run_build_iterate_loop)
    assert "self._run_session_complete = True" in loop_src
    restart_src = inspect.getsource(GameAgent.run_with_restarts)
    assert "if self._user_force_done:" in restart_src

def test_stream_timing_separates_thinking_reply_and_finish(monkeypatch):
    app = _app_stub()
    clock = iter((105.0, 109.0, 111.0))
    monkeypatch.setattr(time, "monotonic", lambda: next(clock))
    app._stream_started_at = 100.0
    app._stream_ttft_s = None
    app._update_status = lambda: None

    app._emit_thinking_token("plan")
    app._emit_token("first")
    app._emit_token("second")
    detail = app._format_stream_activity_detail(
        label="coder timing",
        tokens=app._stream_tokens,
        stream_started_at=app._stream_started_at,
        last_token_at=app._last_token_at,
        is_streaming=False,
        think_tokens=app._stream_think_tokens,
        ttft_s=app._stream_ttft_s,
        first_output_at=app._stream_first_output_at,
        finished_at=114.0,
    )

    assert "ttft 5.0s" in detail
    assert "first reply 9.0s" in detail
    assert "+1 think · 4.0s before reply" in detail
    assert "reply 2 tok · 2.0s · ~1.0 tok/s" in detail
    assert "total 14.0s · finish 3.0s" in detail


def test_completed_timing_stays_in_activity_until_next_stream(monkeypatch):
    app = _app_stub()
    app._completed_stream_timing = {}
    app._activity_label = "generating"
    app._activity_role = "coder"
    app._stream_started_at = 100.0
    app._stream_first_output_at = 100.0
    app._stream_ttft_s = 5.0
    app._stream_tokens = 20
    app._last_token_at = 102.0
    app._session_role2 = "critic"
    app._session_role3 = None
    app._update_status = lambda: None
    monkeypatch.setattr(time, "monotonic", lambda: 103.0)

    app._handle_event(AgentEvent("activity", "idle", {"role": "coder"}))
    completed = app._render_role_activity_line("coder")
    assert "last response" in completed
    assert "~10.0 tok/s" in completed
    assert "total 8.0s" in completed

    monkeypatch.setattr(time, "monotonic", lambda: 130.0)
    assert app._render_role_activity_line("coder") == completed
    app._handle_event(AgentEvent("activity", "streaming", {"role": "coder"}))
    live = app._render_role_activity_line("coder")
    assert "waiting for first token" in live
    assert "last response" not in live


def test_folded_format_hint_after_plan_preserves_document_and_rejects_cutoff():
    from agent_stream import _has_own_html_wrapper, StreamMaterializeMixin as stream

    hint = "<html_file>\n<!DOCTYPE html>\n<html lang"
    reply = ("<plan>Ready</plan>\n<html_file>\n<!DOCTYPE html>\n"
             "<html><body><script></script></body>\n</html_file>")
    assert stream._truncation_diagnosis(hint + reply)
    assert _has_own_html_wrapper(hint, reply)
    assert stream._truncation_diagnosis(reply) is None
    assert stream._extract_html(reply).count("<html>") == 1
    assert not _has_own_html_wrapper("<patch>", reply)
    assert not _has_own_html_wrapper(hint, '<html_file>example</html_file>')
    assert not _has_own_html_wrapper(hint, '<think>' + reply + '</think>continue')
    assert stream._truncation_diagnosis(reply.replace("</script>", ""))
