"""The score and player verification must agree with observable evidence."""
import asyncio
import hashlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from agent import GameAgent
import campaign_review as campaign
import studio_workflow as studio
from tools import score_test_report


def green():
    return dict(ok=True, input_listeners={"total": 1}, frozen_canvas=False,
                canvas={"raf_ran": True, "blank": False},
                input_test={"ran": True, "any_change": True},
                probes=[{"ok": True, "name": f"p{i}"} for i in range(6)])


def test_score_requires_evidence_and_respects_conflicts():
    assert score_test_report({"ok": True}) == 0
    assert score_test_report(dict(green(), test_skipped="manual")) == 0
    top = score_test_report(green())
    assert 80 < top < 100
    assert score_test_report(dict(green(), progression={"verified": True})) < top
    for change in (dict(errors=["crash"]), dict(soft_warnings=["unverified"]),
                   dict(frozen_canvas=True), dict(probes=[{"ok": False}]),
                   dict(console_errors=["error"]), dict(progression={"verified": False})):
        report = dict(green(), **change)
        agent = SimpleNamespace(_previous_report_ok=True, _previous_report=green(), _last_test_report=report)
        assert GameAgent._score_attempt(agent) == score_test_report(report) < 60


def test_progression_request_and_route_validation():
    goal = "Verify movement and progression by completing the first level and entering the next."
    assert campaign.needs_route(goal)
    assert not campaign.needs_route("Show a five-level campaign with a level select screen")
    assert not campaign.needs_route(goal + " No live testing.")
    route = campaign.extract_route("<playthrough>key ArrowLeft 300ms; tap 54%,22%</playthrough>")
    assert campaign.actions(route)[0] == ("key", "ArrowLeft", 300)
    for route in ("wait 200ms", "eval window.state.level++", "key X 5001ms", "key X 5000ms;" * 13):
        with pytest.raises(ValueError):
            campaign.actions(route)


@pytest.mark.parametrize("readings,verified", [
    ([1, 1, 1], False), ([1, 2, 2], True), ([1, 2, 1], False), ([1, 3, 3], False),
    ([2, 2, 2], False),
])
def test_only_sustained_player_transition_is_verified(readings, verified):
    page = AsyncMock()
    page.on = Mock()
    page.evaluate.side_effect = [{"level": i, "phase": "playing"} for i in readings]
    browser = AsyncMock()
    context = browser.new_context.return_value
    context.new_page.return_value = page
    result = asyncio.run(campaign.replay(browser, "file:///fixture", "key ArrowUp", ""))
    assert result["verified"] is verified
    page.keyboard.down.assert_awaited_once_with("ArrowUp")
    page.keyboard.up.assert_awaited_once_with("ArrowUp")
    context.close.assert_awaited_once()


def test_reviews_follow_build_and_request(tmp_path, monkeypatch):
    page = tmp_path / "saved.html"
    page.write_text("saved build")
    monkeypatch.setattr(studio, "STUDIO", page)
    monkeypatch.setenv("STUDIO_TOOLS", "1")
    agent = SimpleNamespace(out_path=page, _goal="Verify movement. Up to move. Space to jump.",
                            _trace=Mock(), _studio_evidence="local")
    async def run(agent, page, name, args):
        return dict(html_sha256=hashlib.sha256(page.read_bytes()).hexdigest(), steps=args["steps"],
                    observations="0 errors", images=["sheet"]), b"sheet"
    tool = AsyncMock(side_effect=run)
    monkeypatch.setattr(studio, "run_tool", tool)

    def review():
        report = dict(green(), start_steps="tap 50%,60%")
        asyncio.run(studio.review_saved_build(agent, report))
        return report

    assert review()["studio_checks"][0]["observed"]
    assert "tap 50%,60%; wait 200ms; key ArrowUp" in tool.await_args.args[-1]["steps"]
    assert review()["studio_checks"][0]["observed"]
    assert tool.await_count == 1
    agent._pending_feedback = ["No live testing"]
    page.write_text("changed")
    assert "studio_checks" not in review()
    agent._pending_feedback = []
    tool.side_effect = RuntimeError("failed capture")
    report = review()
    assert not report["studio_checks"][0]["observed"] and report["ok"]
    assert tool.await_count == 2
    monkeypatch.setenv("STUDIO_TOOLS", "0")
    assert "studio_checks" not in review()


def test_game_type_alone_is_not_a_performance_complaint():
    assert not list(studio._checks("Make an FPS", {}))
    assert list(studio._checks("Loading stutters at 20 fps", {"start_steps": "key Enter"})) == [
        ("gamelab_profile", {"seconds": 3, "key": "Enter"})]


def test_profile_replays_start_click():
    checks = dict(studio._checks("Investigate slow loading", {"start_steps": "tap 50%,65%"}))
    assert checks["gamelab_profile"]["tap"] == "50%,65%"
