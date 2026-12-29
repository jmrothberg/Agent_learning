"""Tests for static /help <topic> pages (tui_help.py)."""

from __future__ import annotations

import tui_help


import asyncio

import pytest
from chat import CodingBoxApp


@pytest.mark.parametrize("topic", ["planner", "roles", "architect", "critic", "review", "codecritic",
                                   "playtest", "feedback", "watch", "judge", "solo", "allroles", "vlm_critique"])
def test_old_help_topics_lead_to_the_same_workflow(topic):
    assert tui_help.normalize_help_topic(topic) == "mode"
    lines = tui_help.help_topic_lines(topic)
    assert lines == tui_help.help_topic_lines("mode")
    assert "One model" in lines[0]
    help_text = " ".join(lines)
    for command in ("/plan on", "/plan off", "/mode wait", "/mode auto"):
        assert command in help_text


def test_unknown_topic_returns_none():
    assert tui_help.normalize_help_topic("not-a-topic") is None
    assert tui_help.normalize_help_topic("") is None
    assert "nope" in " ".join(tui_help.format_unknown_topic_message("nope"))


def test_all_topics_are_reachable_and_have_no_obsolete_settings():
    import re

    index = " ".join(tui_help.help_topics_index_lines())
    for topic in tui_help.list_help_topics():
        lines = tui_help.help_topic_lines(topic)
        assert len(lines) >= 3
        assert "/help " + topic in index
        for line in lines:
            for linked in re.findall(r"/help ([a-z0-9-]+)", line):
                assert tui_help.normalize_help_topic(linked), line
            assert not re.search(r"/(?:critic|architect|allroles|model[23]|640|vlm-critique|modelall)", line), line


def app_with_logs():
    app = CodingBoxApp()
    logs = []
    app._log = app._log_info = app._log_error = logs.append
    app._update_status = app._update_mode_bar = lambda: None
    return app, logs


@pytest.mark.parametrize("target", ["chrome", "800png"])
def test_same_help_and_controls_on_both_targets(target):
    app, logs = app_with_logs()
    def send(command):
        asyncio.run(app._handle_slash(command))
    send("/" + target)
    assert app._p800_mode == (target == "800png")
    send("/mode auto")
    assert not app._effective_step_mode()
    send("/help")
    text = "\n".join(logs[-11:])
    assert target in text.lower() and "AUTO" in text.splitlines()[0]
    assert len(text.splitlines()) <= 11
    assert all(key in text for key in ("/mend", "/chrome", "/800png", "/mode wait", "/mode auto", "/games", "/open"))
    send("/mode wait")
    assert app._effective_step_mode()
    send("/wait off")
    assert not app._effective_step_mode()
    send("/wait on")
    assert app._effective_step_mode()
    send("/status")
    assert "WAIT" in logs[-1]
    assert "critic" not in logs[-1].lower()
    send("/chrome")
    assert not app._p800_mode and not app._simulator_mode and not app._jmr_png_mode


@pytest.mark.parametrize("command", ["/critic on", "/architect on", "/model2 x", "/model3 x", "/allroles on",
                                     "/watch", "/modelall x", "/mode local_plus_review with other", "/bestof 3"])
def test_retired_controls_never_enable_another_role(command):
    app, logs = app_with_logs()
    asyncio.run(app._handle_slash(command))
    assert "/mode wait" in logs[-1] and "/mode auto" in logs[-1]
    assert not app._all_roles_enabled and not app._use_architect_split
    assert app._code_critic_mode == "off" and app._profile_review_model is None
    assert not app._next_model2 and not app._next_model3


def test_active_game_keeps_target_until_next_game():
    from types import SimpleNamespace
    app, logs = app_with_logs()
    app.agent = SimpleNamespace(_p800_mode=False, _step_mode=True)
    app._session_done = False
    asyncio.run(app._handle_slash("/800png"))
    assert app._workflow_heading().endswith("Next game 800png")
    assert not app.agent._p800_mode
    app._session_done = True
    assert "800png" in app._workflow_heading() and "Next game" not in app._workflow_heading()


def test_publish_is_in_command_help_and_dispatches(monkeypatch):
    import asyncio
    from unittest.mock import MagicMock

    from chat import CodingBoxApp

    assert "/publish" in "\n".join(tui_help.help_topic_lines("commands"))
    assert tui_help.normalize_help_topic("publish") == "publish"
    app = CodingBoxApp()
    app._log = MagicMock()
    publish = MagicMock()
    monkeypatch.setattr(app, "_cmd_publish", publish)
    asyncio.run(app._handle_slash("/publish regular"))
    publish.assert_called_once_with("regular")


def test_mend_is_one_word_in_the_chat_and_is_remembered(monkeypatch):
    import os

    import first_draft
    from types import SimpleNamespace as N
    monkeypatch.setenv("AGENT_FIRST_DRAFT", "x")          # put back after the test, whatever the command sets
    monkeypatch.delenv("AGENT_FIRST_DRAFT")
    app, logs = app_with_logs()
    ubuntu = N(_backend=N(info=N(name="vllm", model="any/large-model")), _is_local_backend=lambda: True)
    cloud = N(_backend=N(info=N(name="openai", model="x")), _is_local_backend=lambda: False)
    assert first_draft.mode(ubuntu) == ""                 # nobody asked for it
    for command, state, how in (("/mend", "ON", "mend"), ("/mend off", "OFF", ""), ("/mend on", "ON", "mend"), ("/mend auto", "AUTO", "")):
        asyncio.run(app._handle_slash(command))
        assert state in logs[-1] and first_draft.mode(ubuntu) == how and first_draft.mode(cloud) == ""
        os.environ.pop("AGENT_FIRST_DRAFT", None)         # a new start
        first_draft.remembered()
        assert first_draft.mode(ubuntu) == how and state in app._mend_line()
    asyncio.run(app._handle_slash("/mend please"))
    assert "/mend off" in logs[-1] and first_draft.setting() == "auto"
    asyncio.run(app._handle_slash("/help mend"))
    assert any("switches it on" in line for line in logs[-6:])
