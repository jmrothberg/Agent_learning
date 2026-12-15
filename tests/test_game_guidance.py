"""Offline contract tests for the shared planner and category libraries."""
import json
from types import SimpleNamespace

import pytest

from game_guidance import ROOT, select
from memory import GameMemory
from prompt_library import load_prompt_library, player_draft
from studio_workflow import choices
from tools import browser_evidence, score_test_report


def test_catalog_and_short_names_share_a_route():
    memory = GameMemory(ROOT)
    for row in load_prompt_library():
        for goal in (row["title"], player_draft(row)):
            plan = select(goal)
            assert "outline-" + plan.mechanic == row["expect"]["outline"], goal[:80]
            assert memory.retrieve_implementation_outline(goal).item.id == row["expect"]["outline"]
            assert plan.advice and plan.checks and plan.helpers


def test_all_helper_references_resolve():
    groups = json.loads((ROOT / "browser_tools.json").read_text())
    components = {x["id"] for x in map(json.loads, (ROOT / "components.jsonl").read_text().splitlines())}
    routes = [k for g in groups for k in g["outlines"]]
    assert len(routes) == len(set(routes))
    for group in groups:
        for helpers in group["outlines"].values():
            assert set(helpers) <= components


def test_mixed_mechanics_and_explicit_limits():
    plan = select("A 3D maze chase with touch controls and physics")
    assert "Three.js" in plan.advice and "Rapier" in plan.advice
    assert "mobile-touch-dpad" in plan.helpers and "bfs-grid-pathfinding" in plan.helpers
    assert len(plan.checks) == 2
    assert select("A 2D voxel puzzle").mechanic == "puzzle-grid"
    for goal in ("A 2D voxel puzzle", "A 3D maze chase with no libraries",
                 "A 3D world in Babylon.js", "Minecraft without Three.js"):
        assert "Three.js" not in select(goal).advice
        assert not select(goal).spatial
        assert GameMemory(ROOT).retrieve_skeleton(goal).name not in (
            "canvas_voxel_minecraft_basic.html", "canvas_3d_basic.html")
    assert select("make Minecraft").spatial
    assert "Phaser" in select("Build a game with ladders and platforms").advice


def test_native_tools_follow_title_and_target(monkeypatch):
    monkeypatch.setattr("studio_workflow.STUDIO", ROOT / "browser_tools.json")
    monkeypatch.delenv("STUDIO_TOOLS", raising=False)
    agent = SimpleNamespace(_goal="Minecraft")
    assert "three_live_scene" in choices(agent, None)
    assert not choices(agent, None, board=True)
    agent._p800_mode = True
    assert not choices(agent, None)


@pytest.mark.parametrize("control", [{"input_registered_without_move": True},
                                     {"control_not_recovered": {"key": "ArrowUp"}},
                                     {"ambient_canvas_motion": True}])
def test_green_summary_cannot_hide_input_failure(control):
    report = dict(ok=True, canvas={"raf_ran": True}, input_listeners={"total": 3},
                  input_test=dict(ran=True, any_change=True, **control),
                  probes=[{"ok": True}] * 6)
    assert browser_evidence(report)["status"] != "checks_observed"
    assert score_test_report(report) <= 69
    assert score_test_report(dict(report, html_changed_during_check=True)) == 0


def test_category_selection_does_not_seed_a_workspace(tmp_path):
    for name in ("visual_playtests.jsonl", "browser_tools.json"):
        (tmp_path / name).write_bytes((ROOT / name).read_bytes())
    before = set(tmp_path.iterdir())
    assert select("A 3D maze chase", tmp_path).spatial
    assert set(tmp_path.iterdir()) == before


def test_native_runtime_is_scoped_to_the_target(tmp_path):
    from agent import GameAgent
    agent = GameAgent(model="stub", out_path=tmp_path / "game.html", memory_root=ROOT)
    for board, goal in [(True, "Minecraft"), (False, "Minecraft without libraries")]:
        agent._p800_mode = board
        block, hits = agent._retrieve_opening_book_block(goal)
        assert hits[0]["id"] == "outline-voxel-sandbox"
        assert "Three.js" not in block and "THREE." not in block
        assert not (tmp_path / "browser-libs").exists()
    block, _ = agent._retrieve_opening_book_block("Minecraft")
    assert "Three.js is supplied at" in block
    assert list((tmp_path / "browser-libs").glob("*.js"))
