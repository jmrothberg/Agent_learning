from __future__ import annotations

import asyncio
import inspect
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import GameAgent  # noqa: E402
from memory import (  # noqa: E402
    ASSET_AUDITS_FILENAME,
    PLAYTESTS_FILENAME,
    GameMemory,
    OpeningBookItem,
    render_opening_book_block,
)
from tools import LiveBrowser, pointclick_opening_book_applicable  # noqa: E402


def test_browser_tracks_new_startup_errors_without_carrying_over_old_errors(tmp_path):
    import asyncio

    from tools import LiveBrowser

    old = tmp_path / "previous.html"
    old.write_text("<script>setInterval(() => console.error('previous build'), 1)</script>")
    new = tmp_path / "current.html"
    new.write_text("<script>console.error('current build startup')</script>")

    async def verify():
        browser = LiveBrowser(headless=True, run_seconds=0)
        await browser.start()
        try:
            await browser.open_url(old.as_uri())
            await asyncio.sleep(0.05)
            assert any("previous build" in error for error in browser._console_errors)
            report = await browser.load_and_test(new)
            assert any("current build startup" in error for error in report["console_errors"])
            assert all("previous build" not in error for error in report["console_errors"])
        finally:
            await browser.close()

    asyncio.run(verify())


def test_browser_uses_the_public_start_control(tmp_path):
    page = tmp_path / "start.html"
    page.write_text(
        """<button data-action="start">Launch</button><script>
        window.state = {intro: {active: true}};
        document.querySelector('button').onclick = () => {
          state.intro.active = false;
        };
        </script>""",
        encoding="utf-8",
    )

    async def run():
        browser = LiveBrowser(headless=True)
        try:
            await browser.start()
            await browser.open_url(page.as_uri())
            assert await browser._dismiss_probe_intro() == "intro"
            assert await browser._safe_eval("state.intro.active") is False
        finally:
            await browser.close()

    asyncio.run(run())


def test_visual_playtest_rows_carry_outline_id() -> None:
    """Phase 4 (4A): every recipe→outline link is now on the data ROW
    (recipe.outline_id), consistent with the _RECIPE_TO_OUTLINE fallback."""
    import memory as memory_module
    mem = GameMemory(root="memory")
    rows = mem.load_visual_playtests()
    for item in rows:
        rec = item.recipe if isinstance(item.recipe, dict) else {}
        expected = memory_module._RECIPE_TO_OUTLINE.get(item.id)
        if expected is None:
            continue
        assert rec.get("outline_id") == expected, item.id


def test_outline_routing_uses_row_outline_id_not_just_dict(monkeypatch) -> None:
    """Proves the row's outline_id is the runtime source: with the
    _RECIPE_TO_OUTLINE fallback emptied, a tower-defense goal STILL routes to
    outline-tower-defense via the data row."""
    import memory as memory_module
    monkeypatch.setattr(memory_module, "_RECIPE_TO_OUTLINE", {})
    mem = GameMemory(root="memory")
    hit = mem.retrieve_implementation_outline(
        "open-field fieldrunners tower defense: place turrets to stop waves"
    )
    assert hit is not None
    assert hit.item.id == "outline-tower-defense"


def test_countdown_recipe_requires_a_player_facing_deadline():
    mem = GameMemory(root="memory")
    timer = "timer-counts-down"
    release = "Ghosts leave their home on staggered timers. Expose state."
    countdown = "Show seconds remaining on the HUD and end when time runs out."
    assert timer not in {hit.item.id for hit in mem.retrieve_playtests(release, k=20)}
    assert timer in {hit.item.id for hit in mem.retrieve_playtests(countdown, k=20)}


def test_opening_book_retrieval_caps_and_prefers_root(tmp_path: Path) -> None:
    mem = GameMemory(root=tmp_path / "memory")
    mem.ensure()

    live = OpeningBookItem(
        id="controllable-movement-delta",
        kind="playtest",
        content="noisy duplicate should not shadow root",
        tags=["input", "movement", "controls"],
        source_tier="live",
        verified=True,
        pass_count=1,
        recipe={"type": "input_delta"},
    )
    assert mem.append_live_opening_book_item(PLAYTESTS_FILENAME, live)

    hits = mem.retrieve_playtests("player moves with arrow keys", k=3)

    assert 0 < len(hits) <= 3
    assert hits[0].item.source_tier == "root"
    assert hits[0].item.id == "controllable-movement-delta"


def test_live_memory_requires_verified_positive_score(tmp_path: Path) -> None:
    mem = GameMemory(root=tmp_path / "memory")
    mem.ensure()
    bad = OpeningBookItem(
        id="live-unverified-asset-check",
        kind="asset_audit",
        content="asset sprite drawImage loader check",
        tags=["asset", "sprite", "drawImage"],
        source_tier="live",
        verified=False,
        pass_count=0,
        recipe={"type": "asset_usage"},
    )
    assert mem.append_live_opening_book_item(ASSET_AUDITS_FILENAME, bad)

    hits = mem.retrieve_asset_audits("use generated sprite assets", k=5)

    assert all(h.item.id != "live-unverified-asset-check" for h in hits)


def test_opening_book_block_is_compact_no_trace_dump(tmp_path: Path) -> None:
    mem = GameMemory(root=tmp_path / "memory")
    mem.ensure()
    block = render_opening_book_block(
        mem.retrieve_implementation_outline("top down player movement", "canvas"),
        mem.retrieve_playtests("top down player movement", "canvas"),
        mem.retrieve_asset_audits("top down player movement", "canvas"),
        mem.retrieve_animation_audits("top down player movement", "canvas"),
    )

    assert "<opening_book>" in block
    assert "Traceback" not in block
    assert "Conversation dump" not in block
    assert len(block) < 3200


def test_agent_retrieves_opening_book_block(tmp_path: Path) -> None:
    agent = GameAgent(
        model="stub",
        out_path=tmp_path / "game.html",
        browser=None,
        memory_root=tmp_path / "memory",
    )

    block, hits = agent._retrieve_opening_book_block(
        "build a player movement game with sprite assets",
        stage="plan",
    )

    assert "<opening_book>" in block
    assert hits
    assert len([h for h in hits if h["kind"] == "playtest"]) <= 3
    # Browser/runtime callers still need executable recipes, but the trace only
    # stores reconstructible retrieval attribution.
    assert any(h.get("recipe") for h in hits)
    rows = [
        json.loads(line)
        for line in agent.trace_path.read_text(encoding="utf-8").splitlines()
    ]
    retrieved = next(
        row for row in rows if row.get("kind") == "opening_book_retrieved"
    )
    assert retrieved["hits"]
    assert all("recipe" not in h for h in retrieved["hits"])
    assert all({"id", "tier", "score"} <= set(h) for h in retrieved["hits"])
    assert retrieved["selected_chars"] > 0
    assert retrieved["rendered_chars"] == len(block)


def test_plan_turn_injects_opening_book_before_plan_contract() -> None:
    src = GameAgent.run_loop_inspect_source()
    assert "plan_opening_book_injected" in src
    assert "Use the opening-book recipes above when choosing your" in src
    assert "adapt them to the user's goal" in src or "them to the user's goal when it specifies" in src
    # B2: plan-turn opening-book budget was raised 1200 -> 3000 so the model
    # sees the full state contract at the moment it writes its <probes>.
    assert "char_budget=3000" in src


def test_pointclick_puzzle_chain_recipe_is_executable() -> None:
    src = inspect.getsource(LiveBrowser._run_opening_book_recipes)
    assert "pointclick_puzzle_chain" in src
    assert "selectedItem" in src
    assert "state.inventory[]" in src
    assert "pointclick_opening_book_applicable" in src


def test_pointclick_opening_book_not_applicable_for_voxel_goal() -> None:
    assert pointclick_opening_book_applicable(
        "first-person voxel sandbox minecraft blocks break place",
        visual_recipe_id="canvas-3d-first-person",
    ) is False


def test_pointclick_opening_book_applicable_for_p_and_c_goal() -> None:
    assert pointclick_opening_book_applicable(
        "monkey island point and click adventure inventory hotspots",
        visual_recipe_id="canvas-point-and-click",
    ) is True


def test_pointclick_skipped_on_non_p_and_c_goal(tmp_path: Path) -> None:
    html = tmp_path / "game.html"
    html.write_text("<script>window.state={player:{x:0}};</script>", encoding="utf-8")
    browser = LiveBrowser(headless=True)

    checks = asyncio.run(browser._run_opening_book_recipes(
        html,
        [{
            "id": "pointclick-puzzle-chain",
            "kind": "playtest",
            "recipe": {"type": "pointclick_puzzle_chain"},
        }],
        input_test={"ran": False},
        canvas_info=None,
        frozen=None,
        goal="first-person voxel sandbox with three.js blocks",
        visual_recipe_id="canvas-3d-first-person",
    ))

    assert len(checks) == 1
    assert checks[0]["ok"] is True
    assert checks[0]["hard"] is False
    assert checks[0].get("skipped") is True


async def _pointclick_hard_fail_when_applicable(tmp_path: Path) -> None:
    html = tmp_path / "game.html"
    html.write_text("<script>window.state={};</script>", encoding="utf-8")
    browser = LiveBrowser(headless=True)

    async def _fake_eval(_js: str):
        return {"ok": False, "missing": ["state.inventory[]", "scene hotspots[]"]}

    browser._safe_eval = _fake_eval  # type: ignore[method-assign]
    checks = await browser._run_opening_book_recipes(
        html,
        [{
            "id": "pointclick-puzzle-chain",
            "kind": "playtest",
            "recipe": {"type": "pointclick_puzzle_chain"},
        }],
        input_test={"ran": False},
        canvas_info=None,
        frozen=None,
        goal="point and click adventure with inventory and hotspots",
        visual_recipe_id="canvas-point-and-click",
    )

    assert len(checks) == 1
    assert checks[0]["ok"] is False
    assert checks[0]["hard"] is True
    assert "inventory" in checks[0]["err"]


def test_pointclick_hard_fails_when_p_and_c_state_missing(tmp_path: Path) -> None:
    asyncio.run(_pointclick_hard_fail_when_applicable(tmp_path))


def test_opening_book_asset_recipe_execution(tmp_path: Path) -> None:
    html = tmp_path / "game.html"
    html.write_text(
        "<script>const ASSETS={}; const ASSET_LIST=[['hero','./x_assets/hero.png']];</script>",
        encoding="utf-8",
    )
    browser = LiveBrowser(headless=True)

    checks = asyncio.run(browser._run_opening_book_recipes(
        html,
        [{"id": "asset-usage", "kind": "asset_audit", "recipe": {"type": "asset_usage"}}],
        input_test={"ran": False},
        canvas_info=None,
        frozen=None,
    ))

    assert checks[0]["ok"] is False
    assert checks[0]["hard"] is True


def test_empty_assets_object_is_not_generated_art(tmp_path: Path) -> None:
    """Vector games stub `const ASSETS = {}`. That is not a PNG sheet.

    ASTEROID 20261013 stroked polygons and was hard-failed for missing drawImage.
    """
    html = tmp_path / "game.html"
    html.write_text(
        "<script>const ASSETS = {}; function draw(){ ctx.beginPath(); ctx.lineTo(1,2); ctx.stroke(); }</script>",
        encoding="utf-8",
    )
    browser = LiveBrowser(headless=True)
    checks = asyncio.run(browser._run_opening_book_recipes(
        html,
        [{"id": "asset-usage", "kind": "asset_audit", "recipe": {"type": "asset_usage"}}],
        input_test={"ran": False},
        canvas_info=None,
        frozen=None,
    ))
    assert checks[0]["ok"] is True
    assert checks[0]["hard"] is False


def test_opening_book_sidecars_architect_backend_no_name_error(tmp_path: Path) -> None:
    """Regression: sidecar path used PLAYTESTS_FILENAME without importing it."""
    from ollama_io import StreamResult

    architect = MagicMock()
    architect.stream_chat = AsyncMock(
        return_value=StreamResult(
            text=(
                '{"id": "live-sidecar-probe", "content": "generic input delta probe", '
                '"tags": ["input", "movement"], "recipe": {"type": "input_delta"}}'
            ),
            tokens=1,
            duration_s=0.1,
            stalled=False,
        )
    )
    coder = MagicMock()

    # Live sidecar writes append to memory_root — must stay isolated from git memory/.
    mem_root = tmp_path / "memory"
    out = tmp_path / "game.html"
    out.write_text("<html></html>")
    agent = GameAgent(
        backend=coder,
        backend2=architect,
        model2_role="architect",
        out_path=out,
        browser=MagicMock(),
        max_iters=2,
        memory_root=str(mem_root),
    )
    agent._goal = "first person maze shooter"
    agent._session_id = "sidecar-test-session"
    traces: list[dict] = []
    agent._trace = lambda obj: traces.append(obj)

    async def _run() -> None:
        report = {
            "ok": True,
            "errors": [],
            "warnings": [],
            "logs": [],
            "title": "Test Game",
            "canvas": {"width": 800, "height": 600, "blank": False, "raf_ran": True},
            "input_listeners": {"total": 1, "document": 0, "window": 1, "body": 0, "other": 0},
            "input_test": {"ran": False, "any_change": None, "keys_tried": []},
            "frozen_canvas": False,
            "body_chars": 0,
            "body_sample": "",
            "probes": [],
        }
        async for _ev in agent._run_opening_book_sidecars(report, iteration=1):
            pass

    asyncio.run(_run())

    proposals = [t for t in traces if t.get("kind") == "opening_book_sidecar_proposal"]
    assert proposals, f"expected sidecar proposal trace, got {traces!r}"
    assert proposals[0]["filename"] == PLAYTESTS_FILENAME
    assert proposals[0].get("stored") is True
    live_path = mem_root / PLAYTESTS_FILENAME
    assert live_path.is_file()
    live_rows = [json.loads(ln) for ln in live_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    sidecar_rows = [r for r in live_rows if r.get("id") == "live-sidecar-probe"]
    assert len(sidecar_rows) == 1
    assert sidecar_rows[0].get("trace_ids") == ["sidecar-test-session"]


def test_shipped_playtests_has_no_sidecar_test_pollution() -> None:
    """Committed playtests.jsonl must not accumulate pytest live-append rows."""
    path = Path(__file__).resolve().parent.parent / "memory" / PLAYTESTS_FILENAME
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        assert rec.get("id") != "live-sidecar-probe", (
            "remove test sidecar rows from memory/playtests.jsonl; "
            "sidecar tests must use tmp_path / 'memory'"
        )
        trace_ids = rec.get("trace_ids") or []
        assert "sidecar-test-session" not in trace_ids, (
            "playtests.jsonl polluted by test_opening_book_sidecars_* — use isolated memory_root"
        )


def test_chess_animation_audit_not_retrieved_for_platformer_goal() -> None:
    """run_vlm10 PoP: chess audit must not rank in plan-stage top-2 (k=2)."""
    mem = GameMemory(root="memory")
    goal = (
        "Build a Prince of Persia game. Side-view platformer: hero walk/run cycle, "
        "running-jump, ledge-hang and pull-up across gaps."
    )
    hits = mem.retrieve_animation_audits(goal, k=2)
    ids = {h.item.id for h in hits}
    assert "chess-path-walk-no-teleport" not in ids
    assert "walk-cycle-advances" in ids


def test_chess_animation_audit_retrieved_for_holochess_goal() -> None:
    mem = GameMemory(root="memory")
    hits = mem.retrieve_animation_audits(
        "Build a holochess board game with animated piece moves", k=2,
    )
    ids = {h.item.id for h in hits}
    assert "chess-path-walk-no-teleport" in ids


def test_follow_camera_platformer_retrieves_3d_landing_guidance():
    mem = GameMemory(root="memory")
    hit = mem.retrieve_implementation_outline(
        "Build a 3D third-person platformer through floating ruins with a moving lift."
    )
    assert hit is not None
    assert hit.item.id == "outline-third-person-platformer"
    assert "platform's frame delta" in hit.item.content
