"""Regression tests for 3D navigation convention fixes (2026-06-30).

Pins per-modality movement bases in skeletons, playbook cross-modality
suppression, minimap bullet retrieval, FPS-vs-grid playtest routing, and
the _identifier_occurrence_slice agent crash fix.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from agent import GameAgent
from agent_prompts import PromptBuildingMixin
from memory import GameMemory, Playbook, find_best_visual_playtest
from modality import detect_fps_navigation_modality
from prompt_library import effective_prompt, get_prompt
from prompts_v1 import input_moves_player_probe_expr
from tools import _threejs_manual_navigation_basis_risk

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SKELETONS = PROJECT_ROOT / "memory" / "skeletons"


def test_identifier_occurrence_slice_callable_on_instance() -> None:
    """PromptBuildingMixin._identifier_occurrence_slice must accept self."""
    html = "line one\nconst yaw = state.player.yaw;\nline three"
    out = PromptBuildingMixin._identifier_occurrence_slice(html, ["yaw"])
    assert "yaw" in out
    assert "2:" in out or "  2:" in out


def test_canvas_3d_basic_uses_camera_relative_movement() -> None:
    src = (SKELETONS / "canvas_3d_basic.html").read_text()
    assert "applyQuaternion(camera.quaternion)" in src
    assert "window.state" in src
    assert "camera.position.x -=" not in src
    assert "requestPointerLock" in src
    # DOOM3DF3: writing yaw back from the camera every move discards mouse-look.
    assert "state.player.yaw = camera.rotation.y" not in src
    assert "camera.rotation.y = p.yaw" in src


def test_canvas_vector_wireframe_forward_uses_plus_cos_z() -> None:
    src = (SKELETONS / "canvas_vector_wireframe_basic.html").read_text()
    assert "Math.cos(state.player.yaw)" in src
    assert "strokeSeg" in src
    assert "KeyA" in src and "KeyD" in src


def test_canvas_mode7_uses_same_angle_in_update_and_draw() -> None:
    src = (SKELETONS / "canvas_mode7_basic.html").read_text()
    assert "p.angle" in src
    assert "Math.cos(p.angle)" in src
    assert "Math.sin(p.angle)" in src


def test_voxel_skeleton_exposes_window_state() -> None:
    src = (SKELETONS / "canvas_voxel_minecraft_basic.html").read_text()
    assert "window.state" in src
    assert "applyQuaternion" in src


def test_input_moves_player_probe_threejs_for_fps_goal() -> None:
    expr = input_moves_player_probe_expr(goal="first person doom shooter 3d")
    assert "ArrowUp" in expr
    assert "player.x" in expr or "p.x" in expr


def test_input_moves_player_probe_grid_snaps_tx_ty() -> None:
    """DIGDUGD3: default 2D probe must notice tx/ty, not only player.x."""
    expr = input_moves_player_probe_expr(goal="underground tunnel soil grid")
    assert "tx" in expr
    assert "ty" in expr
    assert "ArrowRight" in expr


def test_input_moves_player_probe_wireframe_for_battlezone() -> None:
    expr = input_moves_player_probe_expr(
        goal="battlezone wireframe vector tank first person",
    )
    assert "ArrowLeft" in expr
    assert "yaw" in expr


def test_plan_time_wireframe_probe_from_goal_without_wireframe_word() -> None:
    expr = input_moves_player_probe_expr(goal="battlezone tank vector combat")
    assert "ArrowLeft" in expr
    assert "yaw" in expr


def test_threejs_forward_basis_aligns_with_camera() -> None:
    import math

    yaw = math.pi / 2
    cam_x, cam_z = -math.sin(yaw), -math.cos(yaw)
    old_mx, old_mz = math.sin(yaw), -math.cos(yaw)
    new_mx, new_mz = -math.sin(yaw), -math.cos(yaw)
    assert old_mx * cam_x + old_mz * cam_z < 0
    assert abs(new_mx * cam_x + new_mz * cam_z - 1.0) < 1e-9


def test_modality_detect_fps_navigation_wireframe_goal() -> None:
    assert detect_fps_navigation_modality(goal="battlezone tank vector") == "wireframe"


def test_modality_detect_fps_navigation_threejs_code() -> None:
    assert detect_fps_navigation_modality(
        goal="maze shooter",
        code="new THREE.PerspectiveCamera();",
    ) == "threejs"


def test_modality_detect_fps_navigation_mode7() -> None:
    assert detect_fps_navigation_modality(goal="mode7 racer") == "mode7"


def test_pointer_lock_component_threejs_convention() -> None:
    import json

    line = next(
        ln for ln in (PROJECT_ROOT / "memory" / "components.jsonl").read_text().splitlines()
        if '"id": "pointer-lock-fps-look"' in ln
    )
    obj = json.loads(line)
    code = obj["recipe"]["code"]
    assert "p.x -= Math.sin(p.yaw) * distance" in code
    assert "p.z -= Math.cos(p.yaw) * distance" in code
    assert "Input.down('ArrowLeft')) - Number(Input.down('ArrowRight'))" in code
    assert "Input.down('ArrowUp')) - Number(Input.down('ArrowDown'))" in code
    assert "yaw -= e.movementX" in code
    assert "fz = Math.cos(p.yaw)" not in code


@pytest.mark.parametrize(
    ("number", "collision_tools", "model_loader"),
    [
        (21, True, True),   # Doom
        (55, True, True),   # Doom campaign
        (65, True, True),   # Quake target practice
        (58, True, True),   # Super Mario 64
        (22, False, True),  # Minecraft
        (56, False, True),  # Minecraft campaign
        (23, False, False),  # OutRun
    ],
)
def test_browser_3d_addons_follow_game_class(tmp_path, number, collision_tools, model_loader):
    agent = GameAgent(
        model="stub", out_path=tmp_path / "game.html", memory_root=PROJECT_ROOT / "memory",
    )
    entry = get_prompt(number)
    block, hits = agent._retrieve_opening_book_block(effective_prompt(entry), char_budget=3000)

    assert hits[0]["id"] == entry["expect"]["outline"]
    assert ("Octree" in block) == collision_tools
    assert ("Capsule" in block) == collision_tools
    assert ("GLTFLoader" in block) == model_loader
    if entry["expect"]["outline"] == "outline-3d-first-person":
        assert "Left/Right turn, Up/Down move along/against the heading" in block


@pytest.mark.parametrize("mode", ["_p800_mode", "_simulator_mode", "_jmr_png_mode"])
def test_hardware_prompt_skips_browser_3d_addons(tmp_path, mode):
    agent = GameAgent(
        model="stub", out_path=tmp_path / "game.html", memory_root=PROJECT_ROOT / "memory",
    )
    setattr(agent, mode, True)
    # Even if the goal contains browser wording, target selection gates the tools.
    block, hits = agent._retrieve_opening_book_block(effective_prompt(get_prompt(65)), char_budget=3000)

    assert hits[0]["id"] == "outline-3d-first-person"
    assert "Left/Right turn, Up/Down move along/against the heading" in block
    assert not any(tool in block for tool in ("Octree", "Capsule", "GLTFLoader"))


@pytest.fixture
def playbook() -> Playbook:
    old_cwd = os.getcwd()
    try:
        os.chdir(PROJECT_ROOT)
        return Playbook(root="memory")
    finally:
        os.chdir(old_cwd)


def test_playbook_battlezone_surfaces_wireframe_not_fps_camera(playbook: Playbook) -> None:
    goal = "battlezone wireframe vector tank combat radar"
    hits = playbook.retrieve(goal, k=6, stage="code")
    ids = [h.bullet.id for h in hits]
    assert "wireframe-fps-movement-vectors" in ids
    assert ids.index("wireframe-fps-movement-vectors") < (
        ids.index("fps-camera-and-movement-vectors")
        if "fps-camera-and-movement-vectors" in ids else 999
    )


def test_playbook_minimap_feedback_retrieves_minimap_bullet(playbook: Playbook) -> None:
    goal = "first person maze shooter"
    feedback = (
        "minimap arrow mirrored wrong way when I turn right "
        "the map line goes counter clockwise"
    )
    query = f"{goal} {feedback} {feedback}"
    hits = playbook.retrieve(query, k=6, stage="code")
    ids = [h.bullet.id for h in hits]
    assert "fps-minimap-radar-yaw-arrow" in ids


def test_playbook_suppression_wireframe_blocks_fps_camera() -> None:
    suppressed = GameAgent._playbook_suppressed_bullet_ids(
        goal="battlezone wireframe vector tank",
        active_skeleton="canvas_vector_wireframe_basic.html",
        code="function strokeSeg() {}",
    )
    assert "fps-camera-and-movement-vectors" in suppressed
    assert "fps-minimap-radar-yaw-arrow" in suppressed
    assert "wireframe-fps-movement-vectors" not in suppressed
    assert "jmr-png-sheets" in suppressed


def test_playbook_suppression_plan_time_wireframe_goal() -> None:
    suppressed = GameAgent._playbook_suppressed_bullet_ids(
        goal="battlezone tank vector combat",
        active_skeleton=None,
        code="",
    )
    assert "fps-camera-and-movement-vectors" in suppressed
    assert "jmr-png-sheets" in suppressed


def test_playbook_suppression_threejs_blocks_wireframe_bullet() -> None:
    suppressed = GameAgent._playbook_suppressed_bullet_ids(
        goal="first person doom shooter",
        active_skeleton="canvas_3d_basic.html",
        code="new THREE.PerspectiveCamera()",
    )
    assert "wireframe-fps-movement-vectors" in suppressed
    assert "wireframe-minimap-radar-yaw-arrow" in suppressed


def test_third_person_platforming_excludes_unrelated_view_and_hazard_guidance():
    import memory

    goal = "3D third-person platformer with a follow camera, moving lift, and timed hazard"
    assert "pointer-lock-fps-look" in memory.goal_suppressed_nudges(goal)
    assert "damped-smooth-follow" not in memory.goal_suppressed_nudges(goal)
    suppressed = GameAgent._playbook_suppressed_bullet_ids(
        goal=goal, active_skeleton=None, code="",
    )
    assert "fps-minimap-radar-yaw-arrow" in suppressed
    assert "cascading-hazard-spawn-loop" in suppressed
    assert "cascading-hazard-spawn-loop" not in memory.goal_suppressed_nudges(
        goal + " with cascading barrels and ladders"
    )


def test_playbook_suppression_640png_blocks_inline_pixel_maps() -> None:
    suppressed = GameAgent._playbook_suppressed_bullet_ids(
        goal="TARGET=/640png JMR native: no three.js. Dig Dug maze.",
        active_skeleton="canvas_grid_basic.html",
        code="",
    )
    assert "classic-arcade-pixel-maps" in suppressed
    assert "jmr-png-sheets" not in suppressed


def test_threejs_navigation_basis_risk_detector() -> None:
    bad = (
        "const fx = Math.sin(yaw), fz = -Math.cos(yaw);\n"
        "camera.rotation.y = state.player.yaw;\n"
        "new THREE.WebGLRenderer();"
    )
    good = (
        "move.applyQuaternion(camera.quaternion);\n"
        "camera.rotation.y = state.player.yaw;\n"
        "new THREE.WebGLRenderer();"
    )
    assert _threejs_manual_navigation_basis_risk(bad) is True
    assert _threejs_manual_navigation_basis_risk(good) is False


def test_playbook_suppression_mode7_blocks_all_fps_nav_bullets() -> None:
    suppressed = GameAgent._playbook_suppressed_bullet_ids(
        goal="mode7 racer",
        active_skeleton="canvas_mode7_basic.html",
        code="",
    )
    assert "fps-camera-and-movement-vectors" in suppressed
    assert "wireframe-fps-movement-vectors" in suppressed
    assert "fps-minimap-radar-yaw-arrow" in suppressed
    assert "wireframe-minimap-radar-yaw-arrow" in suppressed


def test_playbook_retrieves_3d_navigation_invariants(playbook: Playbook) -> None:
    query = (
        "movement camera opposite facing walk backwards gun wrong axis "
        "three.js first person"
    )
    hits = playbook.retrieve(query, k=8, stage="code")
    ids = [h.bullet.id for h in hits]
    assert "3d-navigation-modality-invariants" in ids


def test_fps_playtest_routing_prefers_3d_when_code_has_yaw() -> None:
    mem = GameMemory(root=str(PROJECT_ROOT / "memory"))
    recipes = [r for r in mem.load_visual_playtests() if r.id in (
        "canvas-grid-navigation", "canvas-3d-first-person", "canvas-controllable-player",
    )]
    code = (
        "const state = { player: { x:0, z:0, yaw: 0 } };\n"
        "new THREE.PerspectiveCamera();\n"
        "document.requestPointerLock();\n"
    )
    winner, _diag = find_best_visual_playtest(
        recipes,
        goal="maze too dark add map in top right corner",
        plan_text="",
        asset_names=[],
        code=code,
    )
    assert winner is not None
    assert winner.id == "canvas-3d-first-person"


def _make_agent(tmp_path: Path, goal: str) -> GameAgent:
    out = tmp_path / "game.html"
    out.write_text("<html><body>x</body></html>")
    a = GameAgent(
        model="stub:1b",
        out_path=out,
        browser=MagicMock(),
        max_iters=2,
        memory_root=str(PROJECT_ROOT / "memory"),
    )
    a._goal = goal
    return a


def test_continuation_feedback_in_playbook_query(tmp_path: Path) -> None:
    a = _make_agent(tmp_path, "first person doom maze")
    a._last_drained_feedback = []
    a._pending_feedback = []
    a._continuation_feedback = (
        "minimap arrow mirrored when turning right fix the map only"
    )
    events: list[dict] = []
    orig = a._trace
    a._trace = lambda obj: events.append(obj) or orig(obj)
    a._retrieve_playbook_block(a._goal, code="", stage="code")
    fb_evs = [e for e in events if e.get("kind") == "playbook_retrieved"]
    assert fb_evs
    assert fb_evs[-1].get("feedback_in_query") is True


def test_opening_book_repairs_incomplete_browser_runtime(tmp_path: Path) -> None:
    from agent_memory import _THREE_RUNTIME

    goal = "Build an original 3D first-person browser game with mouse look and WASD"
    agent = _make_agent(tmp_path, goal)
    runtime = tmp_path / "browser-libs" / _THREE_RUNTIME.name
    runtime.parent.mkdir()
    runtime.write_bytes(b"incomplete")

    block, hits = agent._retrieve_opening_book_block(goal, stage="plan")

    assert hits[0]["id"] == "outline-3d-first-person"
    assert f"./browser-libs/{runtime.name}" in block
    assert runtime.read_bytes() == _THREE_RUNTIME.read_bytes()


def test_browser_runtime_copy_failure_preserves_opening_book(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import agent_memory

    goal = "Build an original 3D first-person browser game with mouse look and WASD"
    agent = _make_agent(tmp_path, goal)
    events = []
    monkeypatch.setattr(agent, "_trace", events.append)

    def fail_copy(source, destination):
        destination.write(b"incomplete")
        raise OSError("test copy failure")

    monkeypatch.setattr(agent_memory, "copyfileobj", fail_copy)
    block, hits = agent._retrieve_opening_book_block(goal, stage="plan")

    assert hits[0]["id"] == "outline-3d-first-person"
    assert "Three.js is supplied at" not in block
    assert not list((tmp_path / "browser-libs").iterdir())
    assert any(event["kind"] == "browser_runtime_stage_error" for event in events)


def test_explicit_local_three_requirement_distinguishes_canvas_and_local_bundle(tmp_path: Path) -> None:
    from tools import missing_browser_runtime

    goal = "Build a 3D first-person browser shooter using the local Three.js helper."
    agent = _make_agent(tmp_path, goal)
    agent._retrieve_opening_book_block(goal, stage="plan")
    expected = agent._required_browser_runtime

    assert expected == "./browser-libs/three-game-r160.min.js"
    assert missing_browser_runtime("<canvas></canvas>", expected)
    assert missing_browser_runtime(
        '<script src="https://example.invalid/browser-libs/three-game-r160.min.js"></script>', expected,
    )
    assert not missing_browser_runtime(f'<script src="{expected}"></script>', expected)


def test_blocked_build_explains_wait_in_browser(tmp_path):
    import asyncio
    from unittest.mock import AsyncMock
    agent = _make_agent(tmp_path, "Browser checks")
    agent.browser.show_status = AsyncMock()
    agent.set_step_mode(True)
    asyncio.run(agent._show_preflight_failure(1, ["LOCAL_BROWSER_RUNTIME_MISSING: Load the library."]))
    title, message = agent.browser.show_status.await_args.args
    assert "Browser test skipped" in title
    assert "required browser library" in message and "Enter" in message
