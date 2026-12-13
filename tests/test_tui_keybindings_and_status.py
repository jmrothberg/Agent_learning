"""TUI keybinding + status-panel correctness.

Two pre-existing bugs surfaced today:
  1. Ctrl+D never shipped — Textual's `Input` widget has a built-in
     `Binding('delete,ctrl+d', 'delete_right')` that captured the
     key whenever the input box had focus (which is ~all of session
     time in a chat-style TUI). Fix: priority=True on the App's
     ship_it binding.
  2. /help replaced the entire status panel — live activity, mode,
     iter, GPU placement all disappeared while /help text was on
     screen, so a session in flight became invisible. Fix: prepend
     the live activity + mode rows above the manual body.
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from textual.binding import Binding  # noqa: E402

from chat import CodingBoxApp  # noqa: E402


def test_ctrl_d_binding_has_priority_to_beat_input_widget():
    """Without priority=True, Textual's Input widget eats Ctrl+D for
    delete_right before the App's ship_it can fire."""
    ctrl_d_bindings = [
        b for b in CodingBoxApp.BINDINGS
        if (
            (isinstance(b, Binding) and b.key == "ctrl+d")
            or (isinstance(b, tuple) and b[0] == "ctrl+d")
        )
    ]
    assert ctrl_d_bindings, "App must have a Ctrl+D binding"
    b = ctrl_d_bindings[0]
    if isinstance(b, Binding):
        assert b.priority is True, (
            "Ctrl+D must be priority=True so it fires before the "
            "focused Input widget's built-in delete_right binding"
        )
        assert b.action == "ship_it"


def test_help_leaves_live_status_in_place():
    from unittest.mock import MagicMock

    app = CodingBoxApp()
    app._log = MagicMock()
    app._update_status = MagicMock()
    app._last_test_block = "Latest result"
    app._cmd_help()
    assert app._log.call_count == 10
    assert app._last_test_block == "Latest result"
    app._update_status.assert_not_called()


def test_help_during_wait_preserves_enter_and_auto_wakes_the_agent(tmp_path):
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    from agent import GameAgent

    app = CodingBoxApp()
    app._session_done = False
    app._log = app._log_info = app._update_status = app._update_mode_bar = MagicMock()
    app.agent = GameAgent(backend=MagicMock(), out_path=tmp_path / "check.html")

    def enter(text):
        asyncio.run(app.on_input_submitted(SimpleNamespace(input=SimpleNamespace(), value=text)))

    for p800, resume in [(False, "/mode auto"), (True, "/wait off"), (False, "")]:
        app.agent._p800_mode = p800
        app.agent.set_step_mode(True)
        app._awaiting_kind = "step"
        enter("/help")
        assert app._awaiting_kind == "step" and app.agent._step_pause_should_wait()
        enter(resume)
        assert app._awaiting_kind == "feedback"
        assert not app.agent._step_pause_should_wait()
        assert app._effective_step_mode() == (resume == "")


def test_ctrl_d_queues_new_until_session_finishes(tmp_path):
    import asyncio
    from unittest.mock import AsyncMock, MagicMock, patch
    from agent import AgentEvent, GameAgent

    async def exercise(goal):
        app = CodingBoxApp()
        ship_requested = asyncio.Event()
        finish = asyncio.Event()

        async def delayed_run(*args, **kwargs):
            await ship_requested.wait()
            await finish.wait()
            yield AgentEvent("done", "User-requested ship.")

        with patch("chat.backend_mod.detect_backend", side_effect=RuntimeError("offline")):
            async with app.run_test() as pilot:
                agent = GameAgent(backend=MagicMock(), out_path=tmp_path / "check.html")
                agent.run_with_restarts = delayed_run
                agent.request_done = ship_requested.set
                app.agent = agent
                app._session_done = False
                app._awaiting_kind = "step"
                app._start_session = AsyncMock()
                worker = app.run_worker(app._consume_events("first"), exclusive=True)
                await app._cmd_new("too early")
                assert app._queued_new is None
                await pilot.press("ctrl+d")
                assert ship_requested.is_set()
                assert "Finishing" in app.query_one("#user-input").placeholder
                await pilot.press("slash", "n", "e", "w", *(["space", *goal] if goal else []), "enter")
                assert app._queued_new == goal
                assert "/new queued" in app.query_one("#user-input").placeholder
                assert app.agent is agent and not app._session_done
                app._start_session.assert_not_awaited()
                finish.set()
                await worker.wait()
                assert not app._finishing_session and app._queued_new is None
                assert app.agent is None
                if goal:
                    app._start_session.assert_awaited_once_with(goal)
                else:
                    assert app._awaiting_kind == "goal"
                    app._start_session.assert_not_awaited()

    asyncio.run(exercise(""))
    asyncio.run(exercise("next"))
