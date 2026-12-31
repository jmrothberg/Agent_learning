"""Regression tests for the gameplay-state-global mismatch.

The bug: tools.py's _GAMESTATE_SNAPSHOT_JS was sampling window.gameState
while every system-prompt example, every won-skeleton on disk, and
every agent-generated game uses window.state. This made the input
smoke test silently degenerate to canvas-hash only, which fails on
any auto-animating game. Sessions shipped with broken controls.

Fix (2026-05-16): walk a small candidate list (`state`, `gameState`,
`game`, `GAME`, `world`) and take the first object. `state` is the
documented convention; the others are back-compat.

These tests assert:

  1. The JS source string lists `state` BEFORE `gameState`.
  2. The input_test return shape includes a `summary` and
     `responsive_evidence`.
  3. The format_report_for_model line consumes `summary`.
"""

from __future__ import annotations

import asyncio
import inspect
import sys
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import tools  # noqa: E402


def _smoke_test_src() -> str:
    """The full source of the _input_smoke_test method, for grepping.

    2026-06-10: _GAMESTATE_SNAPSHOT_JS was hoisted to module level so the
    state-timeline sampler (capability-round item 4) shares the exact same
    flattening. The smoke test still evaluates that constant, so include
    it here — the candidate-ordering assertions below now grep the
    module-level JS plus the method body."""
    return tools._GAMESTATE_SNAPSHOT_JS + inspect.getsource(
        tools.LiveBrowser._input_smoke_test
    )


def test_snapshot_walks_window_state_first():
    """The candidate list must put `state` first so the documented
    convention wins. Catches the original bug if it ever regresses."""
    src = _smoke_test_src()
    # `state` must appear in the candidate list BEFORE `gameState`
    # for the first-match-wins loop to pick the right global.
    idx_state = src.find("'state'")
    idx_gs = src.find("'gameState'")
    assert idx_state > -1, "candidate list must include 'state'"
    assert idx_gs > -1, "candidate list must keep 'gameState' for back-compat"
    assert idx_state < idx_gs, (
        f"'state' must come before 'gameState' in the candidates list; "
        f"got state@{idx_state}, gameState@{idx_gs}"
    )


def test_snapshot_includes_back_compat_globals():
    """`game` / `GAME` / `world` are kept as fallbacks for unusual
    naming choices the model might make. Loose match so we don't
    over-constrain the exact ordering."""
    src = _smoke_test_src()
    for name in ("'state'", "'gameState'", "'game'", "'world'"):
        assert name in src, f"snapshot candidate list missing {name}"


def test_input_test_return_has_summary_field():
    """The new `summary` field is the model-facing one-liner that
    names exactly which keys moved which fields. The format_report
    function reads this directly — no fallback to a synthesized
    message anymore."""
    src = _smoke_test_src()
    # The return dict must include `summary` and `responsive_evidence`.
    assert '"summary": summary' in src
    assert '"responsive_evidence": responsive_evidence' in src


def test_format_report_uses_summary():
    """format_report_for_model reads input_test['summary']. If someone
    refactors the test return shape and drops `summary`, the report
    silently goes back to vague messages — guard against that."""
    fmt_src = inspect.getsource(tools.format_report_for_model)
    assert 'it.get("summary")' in fmt_src or "it.get('summary')" in fmt_src


def test_input_evidence_rejects_per_entity_animation_noise():
    """Per-entity array deltas are weak proof of direct key response.

    A held key should not get credit merely because an autonomous object
    or visual effect changed while the key was down.
    """
    assert tools._input_evidence_is_plausible("objects.3.x") is False
    assert tools._input_evidence_is_plausible("effects.0.age") is False


def test_input_evidence_accepts_direct_state_and_collection_length():
    assert tools._input_evidence_is_plausible("player.x") is True
    assert tools._input_evidence_is_plausible("camera.zoom") is True
    assert tools._input_evidence_is_plausible("things.length") is True


def test_prompt_and_smoke_test_agree_on_window_state():
    """End-to-end sanity: the prompt teaches `window.state` and the
    smoke test now samples `window.state`. If either side drifts, the
    gameplay verification path breaks again."""
    import prompts_v1
    prompt_src = inspect.getsource(prompts_v1)
    assert "window.state" in prompt_src
    smoke = _smoke_test_src()
    assert "'state'" in smoke


def test_smoke_test_runs_a_pointer_drag_and_always_names_its_verdict():
    """DOOM3DF3 20260911: "use the mouse to turn the player" failed four
    turns in a row because the smoke test only clicked — it never MOVED the
    mouse, so a dead mouse-look path produced no report line at all. The
    drag smoke must (a) press+move+release with real CDP mouse events,
    (b) credit input-only state leaves exactly like keys, and (c) put a
    Drag verdict into the summary even when every key works and even when
    the drag changed nothing."""
    src = _smoke_test_src()
    assert "mouse.down()" in src and "mouse.up()" in src
    assert "steps=6" in src, "drag must move in steps so Chromium emits mousemove/movementX"
    assert 'tried.append("Drag")' in src
    assert '"pointer_drag": pointer_drag' in src
    # The verdict is appended outside the 4-part cap and names the dead path.
    assert "Drag→NO state change" in src
    # yaw/pitch style leaves are plausible input evidence (not array noise).
    assert tools._input_evidence_is_plausible("player.yaw") is True
    assert tools._input_evidence_is_plausible("camera.rotation.y") is True


@pytest.fixture
def pointer_browser():
    browser = tools.LiveBrowser()
    tab = browser._page = AsyncMock()
    tab.locator = Mock()
    tab.locator.return_value.all = AsyncMock(return_value=[])

    async def evaluate(js):
        if js == tools._CANVAS_HASH_JS:
            return "same"
        if "window.__listenerTypes" in js:
            return {"pointer": 1}
        if "getBoundingClientRect" in js:
            return {"w": 640, "h": 480}
        if js == "!!document.querySelector('canvas')":
            return True

    tab.evaluate.side_effect = evaluate
    return browser


@pytest.mark.parametrize("failure", [None, "click", "snapshot"])
def test_click_sweep_needs_an_observation_at_each_point(pointer_browser, monkeypatch, failure):
    tab = pointer_browser._page
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    if failure == "click":
        tab.mouse.click.side_effect = [None] * 4 + [RuntimeError("last click failed")]
    if failure == "snapshot":
        evaluate = tab.evaluate.side_effect

        async def missing(js):
            if js == tools._CANVAS_HASH_JS and tab.mouse.click.await_count == 5:
                return None
            return await evaluate(js)

        tab.evaluate.side_effect = missing
    report = asyncio.run(pointer_browser._input_smoke_test())
    assert report["click_sweep_complete"] is (failure is None)
    assert "Click0" in report["keys_tried"]


@pytest.mark.parametrize("failure", ["move", "cancel", "cancel_closed", "release", None])
def test_smoke_drag_releases_mouse_and_only_counts_completed_input(pointer_browser, monkeypatch, failure):
    browser = pointer_browser
    tab = browser._page

    async def wait(seconds):
        if tab.mouse.down.await_count and not tab.mouse.up.await_count and failure in ("cancel", "cancel_closed"):
            raise asyncio.CancelledError

    monkeypatch.setattr(asyncio, "sleep", wait)
    if failure == "move":
        tab.mouse.move.side_effect = [None, RuntimeError("drag failed")]
    if failure in ("cancel_closed", "release"):
        tab.mouse.up.side_effect = RuntimeError("page closed")

    if failure in ("cancel", "cancel_closed"):
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(browser._input_smoke_test())
    else:
        report = asyncio.run(browser._input_smoke_test())
        assert ("Drag" in report["keys_tried"]) == (failure is None)
        assert report["pointer_drag"] == ({"ran": True, "leaves": []} if failure is None else None)
    tab.mouse.down.assert_awaited_once()
    tab.mouse.up.assert_awaited_once()


@pytest.mark.parametrize("failure", [None, "cancel", "release"])
def test_recovery_releases_only_pending_actions(pointer_browser, monkeypatch, failure):
    tab = pointer_browser._page
    original = tab.evaluate.side_effect
    held, extra, taps = set(), [], []
    x = 0

    async def evaluate(js):
        if js == tools._GAMESTATE_SNAPSHOT_JS:
            return {"player.x": x, "player.y": 20}
        return await original(js)

    async def down(key):
        nonlocal x
        held.add(key)
        if key == "ArrowRight":
            x += 1
        elif "ArrowRight" in held:
            taps.append(key)
            if failure == "cancel":
                raise asyncio.CancelledError

    async def up(key):
        if failure == "release" and len(taps) == 6 and key == "KeyG" and "ArrowRight" in held:
            raise RuntimeError("interrupted before release")
        if key not in held:
            extra.append(key)
        held.discard(key)

    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    tab.evaluate.side_effect = evaluate
    tab.keyboard.down.side_effect = down
    tab.keyboard.up.side_effect = up
    check = pointer_browser._input_smoke_test(
        criteria="ArrowRight moves. KeyP pauses, KeyF fires and KeyG jumps. KeyH opens the menu."
    )
    if failure == "cancel":
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(check)
        assert taps == ["KeyF"]
    else:
        assert asyncio.run(check)["control_not_recovered"] is None
        assert taps == ["KeyF", "KeyG"] * 3
    assert not held and not extra


@pytest.mark.parametrize("control, playing, expected", [
    ("Space starts the game", False, ["Space"]),
    ("KeyX begins a round", False, ["KeyX"]),
    ("Space starts the next wave", False, ["Space"]),
    ("Space to start the game", False, ["Space"]),
    ("Space starts the game", True, []),
    ("Space restarts the game", False, []),
])
def test_start_control_only_when_waiting(pointer_browser, monkeypatch, control, playing, expected):
    tab = pointer_browser._page
    original = tab.evaluate.side_effect
    key = control.split()[0]
    pressed = []

    async def evaluate(js):
        if js == tools._GAMESTATE_SNAPSHOT_JS:
            return {"player.x": pressed.count("ArrowRight" if playing else key)}
        return await original(js)

    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    tab.evaluate.side_effect = evaluate
    tab.keyboard.down.side_effect = pressed.append
    result = asyncio.run(pointer_browser._input_smoke_test(criteria=f"KeyP pauses. {control}."))
    assert [k for k in pressed if k in (key, "KeyP")] == expected
    assert result["any_change"] == (playing or bool(expected))


def test_parse_action_keys_expands_wasd_prose():
    from tools import _parse_action_keys
    keys = _parse_action_keys("Controls: WASD move, Space shoot")
    assert "KeyW" in keys and "KeyA" in keys and "Space" in keys
