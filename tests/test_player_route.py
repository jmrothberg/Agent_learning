"""Check planning and evidence without running inference."""

import asyncio

import pytest

from agent import GameAgent
from eval.paired_play import validate_actions
from p800 import P800_PROBE_RULES
from prompts_v1 import plan_instruction, PLAYER_ROUTE
from tools import LiveBrowser, probe_state_write


def test_player_plan_preserves_delivery_and_skips_unrelated_examples():
    ids = []
    plan = plan_instruction(
        goal="Handle the opening countdown without separate media generation.",
        nudge_ids_out=ids,
        player_plan=True,
    )
    assert ids == ["player-route"]
    assert PLAYER_ROUTE in P800_PROBE_RULES and PLAYER_ROUTE in plan
    assert "Never write game state" in plan
    assert "<assets>" not in plan and "KeyboardEvent" not in plan
    assert "<assets>" in plan_instruction(goal="Illustrated sprites", player_plan=True)
    for option in ("from_seed", "simulator_mode", "jmr_png_mode", "force_minimal_first_build"):
        assert plan_instruction(**{option: True}, player_plan=True) == plan_instruction(
            **{option: True}
        )


@pytest.mark.parametrize(
    "expr",
    [
        "state.score=4242",
        "window.state.player.x += 1",
        "state.pieces[2].active=true",
        "window.gameState['turn']++",
    ],
)
def test_state_writes_rejected_during_planning_and_before_browser_eval(expr):
    (finding,) = GameAgent._lint_probe_syntax([{"name": "progress", "expr": expr}])
    assert finding["kind"] == "probe_state_write"
    ok, message, reason = asyncio.run(LiveBrowser()._run_probe(expr))
    assert not ok and reason == "probe_state_write" and "original controls" in message


@pytest.mark.parametrize(
    "expr",
    [
        "state.score===42",
        "window.state.tiles[0].value >= 2",
        "state.turn != 1",
        "'state.score=4242'",
        "const score = state.score; // state.score=0",
        "other.state.x = 2",
    ],
)
def test_probe_reads_do_not_trigger_write_check(expr):
    assert not probe_state_write(expr)


@pytest.mark.parametrize(
    "action",
    [
        {"keys": ["Alt", "F4"], "ms": 50},
        {"click": [800, 1]},
        {"wait": 20},
        {"keys": ["A"], "ms": False},
        {"click": [1, 2], "script": "ignored"},
    ],
)
def test_playback_only_accepts_validated_inputs(action):
    with pytest.raises(ValueError):
        validate_actions({"goal": "Move", "actions": [action]}, 800, 600)


def test_real_input_sequence_on_board():
    actions = [{"wait": 3200}, {"keys": ["Shift", "ArrowUp"], "ms": 890}, {"click": [799, 599]}]
    assert validate_actions({"goal": "Accelerate", "actions": actions}, 800, 600) == actions


def test_frame_hint_tracks_distinct_detail_without_guessing_identity(tmp_path):
    from PIL import Image
    from player_review import frame_evidence

    a, b = tmp_path / "before.png", tmp_path / "after.png"
    strip = Image.frombytes("RGB", (18, 12), bytes(i % 251 for i in range(18 * 12 * 3)))
    for x, path in [(12, a), (48, b)]:
        frame = Image.new("RGB", (100, 80))
        frame.paste(strip, (x, 24))
        frame.save(path)
    import re

    motion = re.search(r"\((\d+),(\d+)\) to \((\d+),(\d+)\)", frame_evidence(a, b))
    assert motion
    x1, y1, x2, y2 = map(int, motion.groups())
    assert (x2 - x1, y2 - y1) == (36, 0)
    assert "No visible change" in frame_evidence(a, a)
    assert not frame_evidence(a, tmp_path / "missing.png")


def test_inline_art_keeps_media_requests_out_of_both_turns():
    from prompts_v1 import build_system_prompt
    goal = "Animated runner with sprites and music without separate media generation."
    system = build_system_prompt(goal, model_class="small")
    assert goal in system
    for text in (system, plan_instruction(goal=goal, player_plan=True)):
        for keyword in ("<assets>", "<videos>", "<sounds>", "loadAssets()", "_assetsReady"):
            assert keyword not in text


def test_direct_local_build_does_not_replay_an_unrelated_game():
    from modality import camera_brief
    goal = "Build an original first-person maze. Use native drawing without separate media generation."
    task = GameAgent._player_build_instruction(goal)
    assert "<html_file>" in task and "original control" in task
    assert camera_brief(goal) in task
    assert "SEED CODE" not in task and "loadAssets" not in task


def test_progress_check_needs_no_collection_growth_when_a_new_word_appears():
    from tools import fragile_collection_growth_probe
    expr = "var old=state.typed.length;setTimeout(()=>state.currentWord.length>0,80)"
    assert not fragile_collection_growth_probe(expr)
    assert not fragile_collection_growth_probe("var a=state.x.length;setTimeout(()=>state.y.length>a,50)")
    assert fragile_collection_growth_probe("var a=state.x.length;setTimeout(()=>a<state.x.length,50)")


def test_checks_cannot_skip_to_results():
    assert probe_state_write("window.game.win()")
    assert probe_state_write("window.__ROUND_SECONDS=2")
    assert not probe_state_write("window.__ROUND_SECONDS===2")


def test_board_rejects_placeholder_keys_and_preserves_live_text():
    import json
    rows = [
        {"name":"placeholder","controls":["key",1],"expr":"state.started"},
        {"name":"word","type_from":"state.remaining","expr":"state.score>0"},
    ]
    bad, live = GameAgent._extract_probes("<probes>"+json.dumps(rows)+"</probes>",include_controls=True)
    assert bad.get("input_error")
    assert live["type_from"] == "state.remaining" and not live.get("input_error")


def test_start_input_checks_run_before_automatic_menu_dismissal():
    from tools import _tests_start_input
    assert _tests_start_input("space_starts_run", "KeyboardEvent")
    assert _tests_start_input("start_button_begins_play", "button.click()")
    assert not _tests_start_input("restart_game", "KeyboardEvent")
    assert not _tests_start_input("jump_starts_in_air", "KeyboardEvent")
    assert not _tests_start_input("start_button_exists", "state.started")


def test_p800_planning_and_build_share_the_same_optional_start_key():
    from p800 import build_game_task

    rule = "If a start key is needed and the brief leaves it open, show and use Enter."
    assert rule in P800_PROBE_RULES
    assert rule in build_game_task("Start with a briefing", [], [], continuing=False)
    assert rule not in build_game_task("Keep the controls", [], [], continuing=True)


def test_player_checks_share_the_same_page_and_run_in_order(tmp_path):
    page = tmp_path / "form.html"
    page.write_text('<input id="flag" type="checkbox"><script>'
                    'document.onkeydown=e=>{if(e.code==="KeyR")flag.checked=false};'
                    '</script>')
    checks = [
        {"name": "select", "expr": "(flag.click(),flag.checked)"},
        {"name": "observe", "expr": "flag.checked"},
        {"name": "clear", "expr": "(flag.click(),!flag.checked)"},
    ]

    async def check():
        browser = LiveBrowser(headless=True)
        try:
            await browser.start()
            report = await browser.load_and_test(page, probes=checks, player_sequence=True)
            assert [(p["name"], p["ok"]) for p in report["probes"]] == [
                ("select", True), ("observe", True), ("clear", True)
            ]
        finally:
            await browser.close()

    asyncio.run(check())


def test_player_protocol_keeps_exact_goal_and_leaves_design_open():
    from prompts_v1 import player_system_prompt, regression_instruction

    goal = "Keep 42 points & the original controls.\nUse two colors."
    text = player_system_prompt(goal)
    assert text.count(goal) == 1
    assert "SEARCH" in text and "REPLACE" in text and "<html_file>" in text
    assert "visible results" in text and "window.state" in text
    assert "sprite(key)" not in text and "seed" not in text.lower()
    assert len(text) < 2200
    repair = regression_instruction("Event did not occur", "current revision")
    assert "current revision" in repair and "Event did not occur" in repair
    assert "passed all tests" not in repair


def test_browser_inventory_preserves_assets_without_loader_templates(tmp_path):
    from unittest.mock import MagicMock
    from sounds import render_sound_paths_block

    out = tmp_path / "document.html"
    icon = tmp_path / "icon.png"
    icon.touch()
    for model in ("stub", "Qwen4-35B", "example-70b"):
        agent = GameAgent(model=model, out_path=out, browser=MagicMock(),
                          max_iters=2, memory_root=str(tmp_path / "memory"))
        text = agent._render_session_asset_prompt_block({"icon": icon, "gone": tmp_path / "gone.png"})
        assert text.count("./icon.png") == 1 and "gone.png" not in text
        assert "_assetsReady" in text and "function " not in text
        agent.set_lean_prompt(False)
        assert "function sprite(" in agent._render_session_asset_prompt_block({"icon": icon})
    audio = {"theme": tmp_path / "theme.ogg"}
    text = render_sound_paths_block(audio, out, looping_names={"theme"}, pending=True, compact=True)
    assert "pending" in text and "./theme.ogg (loop)" in text
    assert "function " not in text
    assert render_sound_paths_block(audio, out, compact=True) == ""


def test_a_check_that_never_answers_ends(monkeypatch):
    """asteroids 20261227: a callback threw, its promise never settled, the session stood still."""
    import tools

    class Page:
        async def evaluate(self, js):
            await asyncio.sleep(3600)

    monkeypatch.setattr(tools, "PROBE_SECONDS", 0.05)
    browser = LiveBrowser()
    browser._page = Page()
    ok, message, reason = asyncio.run(browser._run_probe("new Promise(() => {})"))
    assert ok is False and "no result within" in message
