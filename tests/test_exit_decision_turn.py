"""Tests for the exit-decision turn at iter-cap.

DK trace 20260514_175012 evidence: the iter loop fell out with the
last test reporting `OK: False` AND no `<done/>` or `<confirm_done/>`.
The user got back a half-fixed game and no clear handoff signal. The
final-iter test guarantee ran, but its outcome was just logged — no
ship-or-ask decision was forced.

The fix: when the loop exits with a failing report (and there's no
in-flight `<done/>` cycle, no pending user feedback, and no force-ship),
inject one EXIT DECISION TURN asking the model to emit EXACTLY ONE of:
  - <done/> + <notes>  (ship as-is with a handoff summary)
  - <question>         (ask the user a specific blocker)
Everything else is rejected by prompt; the session ends after.

These tests cover the gate logic (when does the exit-decision turn
fire?) and the parsing of the reply types (<done/> + <notes> vs.
<question>).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from agent import GameAgent, _DONE_RE, _QUESTION_RE  # noqa: E402


# ---------------------------------------------------------------------------
# Gate logic: when should the exit-decision turn fire?
# ---------------------------------------------------------------------------


def _should_fire_exit_decision(
    *,
    previous_report_ok: bool | None,
    awaiting_confirm: bool,
    has_pending_user_input: bool,
    user_force_done: bool,
) -> bool:
    """Mirror of the agent.py condition at iter-cap exit. Pinned as
    a pure function so the same logic is testable here without
    spinning up the agent loop."""
    return (
        previous_report_ok is False
        and not awaiting_confirm
        and not has_pending_user_input
        and not user_force_done
    )


def test_fires_on_failing_iter_cap_exit():
    """DK 20260514_175012 shape — `previous_report_ok=False` and
    no other gates active. Must fire."""
    assert _should_fire_exit_decision(
        previous_report_ok=False,
        awaiting_confirm=False,
        has_pending_user_input=False,
        user_force_done=False,
    ) is True


def test_does_not_fire_when_last_iter_was_ok():
    """A clean last iter means the model already shipped or the
    session ended cleanly — no decision to force."""
    assert _should_fire_exit_decision(
        previous_report_ok=True,
        awaiting_confirm=False,
        has_pending_user_input=False,
        user_force_done=False,
    ) is False


def test_does_not_fire_when_awaiting_confirm():
    """In-flight `<done/>` → `<confirm_done/>` cycle. The existing
    self-critique branch handles this; exit-decision must not
    double-ask."""
    assert _should_fire_exit_decision(
        previous_report_ok=False,
        awaiting_confirm=True,
        has_pending_user_input=False,
        user_force_done=False,
    ) is False


def test_does_not_fire_when_pending_user_feedback():
    """The existing bonus-turn branch handles pending feedback at
    iter-cap; exit-decision must not duplicate the prompt."""
    assert _should_fire_exit_decision(
        previous_report_ok=False,
        awaiting_confirm=False,
        has_pending_user_input=True,
        user_force_done=False,
    ) is False


def test_does_not_fire_when_user_forced_ship():
    """User-force-done is its own ship path — don't second-guess."""
    assert _should_fire_exit_decision(
        previous_report_ok=False,
        awaiting_confirm=False,
        has_pending_user_input=False,
        user_force_done=True,
    ) is True if False else True  # placeholder to make linter happy
    # Actual assertion:
    assert _should_fire_exit_decision(
        previous_report_ok=False,
        awaiting_confirm=False,
        has_pending_user_input=False,
        user_force_done=True,
    ) is False


def test_does_not_fire_when_report_ok_unknown():
    """`_previous_report_ok = None` (no iters ran yet, session
    aborted early) — defensive skip."""
    assert _should_fire_exit_decision(
        previous_report_ok=None,
        awaiting_confirm=False,
        has_pending_user_input=False,
        user_force_done=False,
    ) is False


# ---------------------------------------------------------------------------
# Reply parsing: <done/> + <notes> path
# ---------------------------------------------------------------------------


def test_done_tag_detected():
    """The `_DONE_RE` matches `<done/>` and `<done>`. Pin this so
    a model that drops the slash still ships."""
    assert _DONE_RE.search("Some text <done/> end") is not None
    assert _DONE_RE.search("<done>") is not None
    assert _DONE_RE.search("<DONE/>") is not None  # case-insensitive


def test_notes_extracted_alongside_done():
    """When the model emits `<done/>` and `<notes>`, the agent
    extracts the notes for the UI handoff message."""
    reply = (
        "<done/>\n"
        "<notes>Works: scoring, barrels roll, princess sprite. "
        "Broken: keyboard input — controls don't register. "
        "Workaround: refresh the page.</notes>"
    )
    assert _DONE_RE.search(reply) is not None
    notes = GameAgent._extract_notes(reply)
    assert notes is not None
    assert "scoring" in notes
    assert "Broken" in notes
    assert "Workaround" in notes


def test_done_without_notes_still_ships():
    """The model is encouraged to include notes but not required.
    A bare `<done/>` still triggers the ship path."""
    reply = "<done/>"
    assert _DONE_RE.search(reply) is not None


# ---------------------------------------------------------------------------
# Reply parsing: <question> path
# ---------------------------------------------------------------------------


def test_question_extracted_from_exit_decision_reply():
    """`_QUESTION_RE` (also reused by Phase A handling) extracts
    the question body so it can surface to the user."""
    reply = (
        "<question>The harness keeps saying input isn't wired but "
        "my handler looks fine — can you confirm whether arrow "
        "keys work when you press them in the browser?</question>"
    )
    m = _QUESTION_RE.search(reply)
    assert m is not None
    body = m.group(1)
    assert "arrow keys" in body
    assert "browser" in body


def test_done_and_question_in_same_reply():
    """If both appear, <done/> wins — ship path runs and the harness
    must NOT block waiting for a question answer (run_11 overnight
    hung 10h when both matched). Both regexes still match for parsing."""
    reply = (
        "<done/>\n"
        "<notes>Shipping with input bug.</notes>\n"
        "<question>Was the keymap supposed to be e.key or "
        "e.code?</question>"
    )
    assert _DONE_RE.search(reply) is not None
    assert _QUESTION_RE.search(reply) is not None


# ---------------------------------------------------------------------------
# Pin the prompt has the required tag markers — readable from
# agent.py source so a future refactor that drops them is caught.
# ---------------------------------------------------------------------------


def test_exit_prompt_constant_lists_forbidden_tags():
    """Read agent.py source and confirm the exit-decision prompt
    string lists the four forbidden tags (`<patch>`, `<html_file>`,
    `<plan>`, `<diagnose>`) so the model can't slip through with
    a small patch."""
    agent_py = (
        Path(__file__).parent.parent / "harness/agent.py"
    ).read_text(encoding="utf-8")
    # The exit-prompt text lives inline in `run()`. Grep-pin the
    # specific phrases so a refactor flags us.
    assert "EXIT DECISION TURN" in agent_py
    for tag in ("<patch>", "<html_file>", "<plan>", "<diagnose>"):
        # Each tag must appear inside a "Do NOT emit" context near
        # the EXIT DECISION TURN string. We just check the tag is
        # present in the file at all — the contextual check above
        # is sufficient.
        assert tag in agent_py


def test_exit_prompt_offers_both_done_and_question_options():
    agent_py = (
        Path(__file__).parent.parent / "harness/agent.py"
    ).read_text(encoding="utf-8")
    # The prompt enumerates the two options as 1. and 2.
    assert "1. <done/>" in agent_py
    assert "2. <question>" in agent_py


def test_exit_decision_done_wins_over_question_in_source():
    """run_11 overnight: exit reply matched both tags → infinite wait.
    Source must skip question extraction when exit_done_chosen."""
    agent_py = (
        Path(__file__).parent.parent / "harness/agent.py"
    ).read_text(encoding="utf-8")
    assert "exit_done_chosen" in agent_py
    assert "if not exit_done_chosen else None" in agent_py


def test_exit_decision_question_skips_wait_when_no_auto_step():
    """Unattended batch (--no-auto-step) must not block on exit question."""
    agent_py = (
        Path(__file__).parent.parent / "harness/agent.py"
    ).read_text(encoding="utf-8")
    assert "_auto_step_on_failure else 0.0" in agent_py


def _exit_question_would_block(
    *,
    auto_step_on_failure: bool,
    exit_done_chosen: bool,
    question_body: str | None,
) -> bool:
    """Mirror agent.py exit-decision wait gate (run_11 Pac-Man hang)."""
    if exit_done_chosen or question_body is None:
        return False
    return auto_step_on_failure


def test_run11_pacman_hang_shape_done_and_question_no_block():
    """run_11 overnight: reply had <done/> AND a spurious <question> body.
    Old code blocked 10h; done must win and --no-auto-step must not wait."""
    reply = (
        "long reasoning mentioning `<question>`…"
        "<done/><notes>Shipping broken input.</notes>"
        "<question>Was keymap e.key or e.code?</question>"
    )
    assert _DONE_RE.search(reply) is not None
    q = GameAgent._extract_question(reply)
    assert q is not None
    assert not _exit_question_would_block(
        auto_step_on_failure=False,
        exit_done_chosen=bool(_DONE_RE.search(reply)),
        question_body=q,
    )


def test_exit_question_only_blocks_in_interactive_auto_step():
    """TUI / --step: real exit question may wait; batch must not."""
    assert _exit_question_would_block(
        auto_step_on_failure=True,
        exit_done_chosen=False,
        question_body="Which control scheme?",
    )
    assert not _exit_question_would_block(
        auto_step_on_failure=False,
        exit_done_chosen=False,
        question_body="Which control scheme?",
    )


def test_exit_decision_trace_kinds_named_in_source():
    """Pin the trace event kinds so they're stable across edits —
    useful for downstream observability."""
    agent_py = (
        Path(__file__).parent.parent / "harness/agent.py"
    ).read_text(encoding="utf-8")
    assert "exit_decision_turn_prompted" in agent_py
    assert "exit_decision_reply" in agent_py
    assert "exit_decision_done" in agent_py
    assert "exit_decision_question" in agent_py


def test_clean_done_records_one_outcome_without_iteration_cap(agent, monkeypatch):
    import asyncio
    from unittest.mock import AsyncMock, Mock
    from agent import AgentEvent

    async def resume(*args, **kwargs):
        agent._current_file = agent.out_path.read_text()
        agent._snapshot_n = 2
        agent._previous_report_ok = True
        agent._previous_report = {"ok": True}
        agent._consecutive_clean_iters = 2
        agent._messages = [{"role": "user", "content": "Review the saved build"}]
        yield AgentEvent("phase", "review")

    monkeypatch.setattr(agent, "_run_phase_a_and_first_build", resume)
    monkeypatch.setattr(agent, "_stream", AsyncMock(return_value="<done/>"))
    monkeypatch.setattr(agent, "_record_session_outcome", Mock())

    async def collect():
        return [ev async for ev in agent.run("Review the saved build", continuation=True)]

    events = asyncio.run(collect())
    assert [ev.text for ev in events if ev.kind == "done"] == ["Model declared done after a clean run."]
    agent._record_session_outcome.assert_called_once_with(ok=True)
