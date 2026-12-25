"""Tests for the harness changes that make probes ENFORCING (A1)
and require a clean-streak before <done/> ships (A2).

All pure-function — no Chromium, no model. Each test < 5 ms.
"""

from __future__ import annotations

import sys
from pathlib import Path
import inspect
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).parent.parent))

import prompts_v1  # noqa: E402
from agent import GameAgent  # noqa: E402
import tools as tools_module  # noqa: E402
from tools import (  # noqa: E402
    _classify_probe_eval_error,
    _extract_probe_helper_idents,
    _extract_probe_state_paths,
    _format_falsy_probe_diag,
    _format_probe_failure_warning,
    _normalize_probe_expr,
)


def test_visual_probe_requires_measured_evidence():
    measured = "const enemyContrast = difference(readPixels());"
    outline = "window.__visual().planeOutline === true"
    contrast = "window.__visual().enemyContrast >= 3"
    assert "fixed flag" in tools_module._visual_probe_literal_evidence(
        outline, "window.__visual = () => ({ planeOutline: true });",
    )
    assert "fixed value" in tools_module._visual_probe_literal_evidence(
        contrast, "const enemyContrast = hasBullet ? difference(readPixels()) : 190;",
    )
    assert not tools_module._visual_probe_literal_evidence(contrast, measured)
    assert not tools_module._visual_probe_literal_evidence(
        contrast, "const enemyContrast = hasBullet ? difference(readPixels()) : 0;",
    )
    assert not tools_module._visual_probe_literal_evidence(
        outline, "const planeOutline = detectOutline(readPixels());",
    )


# ---------------------------------------------------------------------------
# A1 — probe failures must surface as soft_warnings (gating ok=True via
# the existing formula). We exercise the exact code shape the harness
# uses: build a stub report + probes list, run the helper, assert.
# ---------------------------------------------------------------------------


def _stub_report() -> dict:
    """Mimic what _build_report returns BEFORE the post-step that
    promotes probe failures into soft_warnings."""
    return {
        "ok": True,
        "errors": [],
        "warnings": [],
        "soft_warnings": [],
        "logs": [],
        "title": "test",
        "canvas": {"width": 800, "height": 600, "blank": False, "raf_ran": True},
        "input_listeners": {"total": 1, "document": 0, "window": 1, "body": 0, "other": 0},
        "body_chars": 100,
        "body_sample": "...",
        "screenshot": None,
        "screenshot_before": None,
        "frozen_canvas": False,
        "input_test": {"ran": True, "any_change": True, "first_responsive_key": "ArrowRight"},
        "probes": [],
    }


def _apply_probe_gate(report: dict) -> None:
    """Inline copy of the post-step that lives in
    LiveBrowser.load_and_test (tools.py around line 1057). Test-only
    so we don't need to spin up Chromium to verify A1.
    """
    for p in (report.get("probes") or []):
        if p.get("ok"):
            continue
        report["soft_warnings"].append(_format_probe_failure_warning(p))
    report["ok"] = (
        len(report["errors"]) == 0 and len(report["soft_warnings"]) == 0
    )


def test_a1_no_probes_keeps_ok_true():
    r = _stub_report()
    _apply_probe_gate(r)
    assert r["ok"] is True
    assert r["soft_warnings"] == []


def test_a1_all_probes_pass_keeps_ok_true():
    r = _stub_report()
    r["probes"] = [
        {"name": "canvas_present", "expr": "...", "ok": True, "err": ""},
        {"name": "player_alive",   "expr": "...", "ok": True, "err": ""},
    ]
    _apply_probe_gate(r)
    assert r["ok"] is True


def test_a1_one_probe_fails_flips_ok_to_false():
    """The exact failure mode from the doom-fps trace."""
    r = _stub_report()
    r["probes"] = [
        {"name": "canvas_present",  "expr": "!!document.querySelector('canvas')", "ok": True, "err": ""},
        {"name": "player_alive",    "expr": "window.game.player.health > 0",      "ok": False, "err": ""},
        {"name": "monster_exists",  "expr": "window.game.monsters.length > 0",    "ok": False, "err": ""},
    ]
    _apply_probe_gate(r)
    assert r["ok"] is False
    # Both failed probes get a clear soft_warning so the model can act.
    matching = [w for w in r["soft_warnings"] if "PROBE FAILED" in w]
    assert len(matching) == 2
    assert any("player_alive" in w for w in matching)
    assert any("monster_exists" in w for w in matching)


def test_a1_failed_probe_with_runtime_error_surfaces_message():
    """If a probe threw at evaluate-time, its `err` should appear in
    the soft_warning so the model knows it's a syntax/typo issue."""
    r = _stub_report()
    r["probes"] = [
        {"name": "broken", "expr": "window.gam.player", "ok": False,
         "err": "TypeError: Cannot read properties of undefined"},
    ]
    _apply_probe_gate(r)
    assert r["ok"] is False
    found = [w for w in r["soft_warnings"] if "broken" in w]
    assert found
    assert "TypeError" in found[0]


def test_probe_eval_error_message_blames_probe_not_game():
    r = _stub_report()
    r["probes"] = [
        {
            "name": "move_right",
            "expr": "(()=>{const x0=state.player.x;return new Promise(r=>r(true));});",
            "ok": False,
            "err": "Page.evaluate: SyntaxError: missing ) after argument list",
            "kind": "eval_error",
            "error_class": "syntax_error",
        },
    ]
    _apply_probe_gate(r)
    assert r["ok"] is False
    warning = r["soft_warnings"][0]
    assert "PROBE BROKEN [move_right]" in warning
    assert "This is the probe, not the game" in warning
    assert "fix the game so it evaluates truthy" not in warning


def test_probe_expr_normalization_strips_semicolon_and_invokes_arrow_iife():
    expr = "(()=>{ return Promise.resolve(true); });"
    assert _normalize_probe_expr(expr).endswith("()")
    assert not _normalize_probe_expr(expr).endswith(";")


def test_probe_expr_normalization_leaves_invoked_iife_alone():
    expr = "(()=>true)()"
    assert _normalize_probe_expr(expr) == expr


def test_probe_eval_error_classifier():
    assert _classify_probe_eval_error("SyntaxError: missing ) after argument list") == "syntax_error"
    assert _classify_probe_eval_error("ReferenceError: state is not defined") == "reference_error"
    assert _classify_probe_eval_error("evaluated falsy") is None


def test_extract_probe_state_paths_and_helpers():
    """run_13 Elite Trader probe named state.ship.fuel + bare simulateClick."""
    expr = (
        "(async()=>{if(!window.state||state.mode!=='map')return false;"
        "const f0=state.ship.fuel;simulateClick(target.x,target.y);"
        "return state.ship.fuel<f0;})()"
    )
    paths = _extract_probe_state_paths(expr)
    assert "state.mode" in paths
    assert "state.ship.fuel" in paths
    helpers = _extract_probe_helper_idents(expr)
    assert "simulateClick" in helpers
    # Method calls must not be flagged as bare helpers.
    assert "find" not in helpers


def test_extract_probe_helpers_skips_local_arrow_decls():
    """run_14 Dragon's Lair: `const d=(a,b)=>…; return d(near,hero)<d(cue,hero)`
    must NOT report undefined helper `d` — it is local to the IIFE."""
    expr = (
        "(()=>{return (async()=>{"
        "const d=(a,b)=>Math.hypot((a.x||0)-(b.x||0),(a.y||0)-(b.y||0));"
        "return d(s.nearHit,s.hero)<d(s.cue,s.hero);})()})()"
    )
    helpers = _extract_probe_helper_idents(expr)
    assert "d" not in helpers
    assert "simulateClick" not in helpers  # sanity: not a false positive list


def test_patch_probe_keyboard_bubbles_once_through_document_and_window():
    """One bubbling key event reaches both listener targets."""

    from tools import _patch_probe_keyboard_dispatch

    expr = (
        "(async()=>{ const w = state.target[0].toLowerCase(); "
        "document.dispatchEvent(new KeyboardEvent('keydown',{key:w,bubbles:true})); "
        "await new Promise(r=>setTimeout(r,200)); "
        "return state.typed === w; })()"
    )
    out = _patch_probe_keyboard_dispatch(expr)
    assert "__harnessKeyDispatch" in out
    assert "document.dispatchEvent(new KeyboardEvent" not in out
    assert "bubbles:true" in out
    assert out.count(".dispatchEvent(") == 1
    # Idempotent
    assert _patch_probe_keyboard_dispatch(out) == out


def _assert_probe_wrapper_parses(patched: str) -> None:
    """run_19: patched expr must parse inside the exact _run_probe wrapper."""
    import subprocess

    from tools import _wrap_probe_expr_for_eval

    wrapped = _wrap_probe_expr_for_eval(patched)
    # new Function("return " + wrapped) matches browser/parse check shape.
    script = (
        "try { new Function('return ' + " + repr(wrapped) + "); "
        "console.log('OK'); } catch (e) { console.error(e.message); process.exit(1); }"
    )
    r = subprocess.run(
        ["node", "-e", script],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert r.returncode == 0, (
        f"patched probe does not parse in _run_probe wrapper: "
        f"{(r.stderr or r.stdout or '').strip()[:300]}"
    )


def test_patch_probe_keyboard_single_expr_parses_in_run_probe_wrapper():
    """run_19: bare helper prepend → SyntaxError → every KeyboardEvent probe
    quarantined. Patched output must be one expression for Boolean(await(...))."""
    from tools import _patch_probe_keyboard_dispatch

    expr = (
        "(()=>{ "
        "document.dispatchEvent(new KeyboardEvent('keydown',{key:'ArrowRight',bubbles:true})); "
        "return true; })()"
    )
    out = _patch_probe_keyboard_dispatch(expr)
    assert out.startswith("(async()=>{")
    assert "__harnessKeyDispatch" in out
    _assert_probe_wrapper_parses(out)


def test_patch_probe_pointer_single_expr_parses_in_run_probe_wrapper():
    """run_19: same trap for __harnessPointerClick prepend (SimCity clicks)."""
    from tools import _patch_probe_pointer_board_clicks

    expr = (
        "(()=>{ const c=document.querySelector('canvas'); "
        "const sx=10,sy=10; "
        "c.dispatchEvent(new MouseEvent('click',{clientX:sx,clientY:sy,bubbles:true})); "
        "return true; })()"
    )
    out = _patch_probe_pointer_board_clicks(expr)
    assert out.startswith("(async()=>{")
    assert "__harnessPointerClick" in out
    assert _patch_probe_pointer_board_clicks(out) == out  # idempotent
    _assert_probe_wrapper_parses(out)


def test_format_falsy_probe_diag_surfaces_helpers_and_live():
    msg = _format_falsy_probe_diag(
        {"state.mode": "market", "state.crane.x": 400},
        ["simulateClick"],
    )
    assert "evaluated falsy" in msg
    assert "state.mode" in msg
    assert "simulateClick" in msg
    assert "undefined helpers" in msg


# ---------------------------------------------------------------------------
# A2 — clean-streak counter increments on ok=True, resets on ok=False.
# Default streak threshold is 2; <done/> shouldn't ship at streak=1.
# ---------------------------------------------------------------------------


def _make_agent(tmp_path: Path) -> GameAgent:
    out = tmp_path / "g.html"
    out.write_text("<html></html>")
    return GameAgent(
        model="stub",
        out_path=out,
        browser=MagicMock(),
        max_iters=2,
        memory_root=str(tmp_path / "memory"),
    )


def test_a2_streak_initial_state(tmp_path):
    a = _make_agent(tmp_path)
    assert a._consecutive_clean_iters == 0
    assert a._min_clean_streak_to_ship == 2


def test_a2_streak_increments_on_clean(tmp_path):
    """Simulate the per-iter counter update from agent.run()."""
    a = _make_agent(tmp_path)

    def step(ok: bool):
        if ok:
            a._consecutive_clean_iters += 1
        else:
            a._consecutive_clean_iters = 0

    step(True);  assert a._consecutive_clean_iters == 1
    step(True);  assert a._consecutive_clean_iters == 2
    step(True);  assert a._consecutive_clean_iters == 3
    step(False); assert a._consecutive_clean_iters == 0
    step(True);  assert a._consecutive_clean_iters == 1


def test_a2_streak_threshold_reflects_done_eligibility(tmp_path):
    """The conditional in agent.run() requires
    consecutive_clean_iters >= min_clean_streak_to_ship before honoring
    a model-issued <done/>."""
    a = _make_agent(tmp_path)
    a._consecutive_clean_iters = 1
    streak_ok = a._consecutive_clean_iters >= a._min_clean_streak_to_ship
    assert streak_ok is False  # one clean iter ≠ ship

    a._consecutive_clean_iters = 2
    streak_ok = a._consecutive_clean_iters >= a._min_clean_streak_to_ship
    assert streak_ok is True


# ---------------------------------------------------------------------------
# B1 — 3D intent detector
# ---------------------------------------------------------------------------


def test_b1_3d_keyword_first_person():
    """Two-word phrases like 'first person' detected via word-join."""
    kws = prompts_v1._detect_3d_intent("make a first person shooter")
    assert "firstperson" in kws or "first-person" in kws


def test_b1_3d_genre_title_does_not_fire():
    # Genre/title phrases like "doom like" are NOT 3D modality triggers —
    # no hardcoded genre/title names in Python. Title-level 3D routing is
    # data-driven (visual_playtests.jsonl strong_hooks).
    assert prompts_v1._detect_3d_intent("doom like maze game with monsters") == []
    # A real rendering-modality phrase still fires.
    assert prompts_v1._detect_3d_intent("first person raycaster game") != []


def test_b1_3d_keyword_three_d():
    kws = prompts_v1._detect_3d_intent("3D voxel adventure")
    assert "3d" in kws
    assert "voxel" in kws


def test_b1_3d_negated_threejs_is_not_3d_intent():
    """DIGDUGD2 20260905_153855: /640png TARGET 'no three.js' tokenized to
    three+threejs and seeded canvas_3d_basic. A prohibition is not 3D."""
    from prompt_library import effective_prompt, load_prompt_library
    lib = {g["name"]: g for g in load_prompt_library(
        Path(__file__).resolve().parents[1] / "memory" / "prompt_library.jsonl"
    )}
    png = effective_prompt(lib["dig-dug"], jmr_png_mode=True)
    assert "three.js" not in png.lower()
    assert prompts_v1._detect_3d_intent(png + " No WebGL, no three.js.") == []
    assert prompts_v1._detect_3d_intent(png) == []
    assert prompts_v1._detect_3d_intent(
        "Build a maze. No CDN, no WebGL, no three.js."
    ) == []
    hits = prompts_v1._detect_3d_intent("Build a 3D game with three.js from CDN")
    assert "threejs" in hits or "three" in hits


def test_b1_3d_no_match_for_2d():
    """Plain 2D goals should not trigger the 3D nudge."""
    assert prompts_v1._detect_3d_intent("make a snake game") == []
    assert prompts_v1._detect_3d_intent("calculator app with light theme") == []
    # Importantly — bare 'doom' alone (no 'like' / 'fps' / 'first-person')
    # doesn't fire. We don't hardcode genre names.
    assert prompts_v1._detect_3d_intent("doom") == []


def test_b1_3d_nudge_appears_in_plan_instruction():
    out = prompts_v1.plan_instruction(goal="first person shooter with monsters")
    assert "3D INTENT DETECTED" in out
    assert "three.js" in out
    assert "file://" in out


def test_b1_no_3d_nudge_for_2d_goal():
    out = prompts_v1.plan_instruction(goal="snake game with pixel art")
    assert "3D INTENT DETECTED" not in out


def test_b1_both_nudges_can_fire_together():
    """A '3D first person shooter with sprite art' goal should trigger
    BOTH the ART INTENT and the 3D INTENT callouts — they're additive."""
    out = prompts_v1.plan_instruction(goal="first person shooter with sprite art")
    assert "ART INTENT DETECTED" in out
    assert "3D INTENT DETECTED" in out


def test_b1_hard_rules_require_threejs_file_runtime():
    joined = "\n".join(prompts_v1.HARD_RULES)
    assert "three.js/WebGL" in joined
    assert "file://" in joined


# ---------------------------------------------------------------------------
# B2 — Mixed sprite/procedural guideline appears in system prompt
# ---------------------------------------------------------------------------


def test_b2_sprite_procedural_mix_in_system_prompt():
    sp = prompts_v1.SYSTEM_PROMPT
    # The new guideline says: sprites for static, procedural for
    # destructible/state-rich. Look for the key concept.
    assert "DESTRUCTIBLE" in sp or "destructible" in sp
    assert "procedural" in sp.lower()


# ---------------------------------------------------------------------------
# B3 — Sprite-orientation guidance in the asset paths block
# ---------------------------------------------------------------------------


def test_b3_orientation_block_removed(tmp_path):
    # Sprite orientation/facing guidance is no longer injected by the asset
    # pipeline — it lives in the playbook (directional-art-faces-right). The
    # pipeline must stay free of art-direction policy.
    import assets
    asset_dir = tmp_path / "x_assets"
    asset_dir.mkdir()
    ship_png = asset_dir / "ship.png"
    ship_png.write_bytes(b"\x89PNG\r\n\x1a\n")  # placeholder; filter only checks exists()
    block = assets.render_asset_paths_block(
        {"ship": ship_png},
        tmp_path / "x.html",
    )
    assert "ORIENTATION" not in block
    assert "facing right" not in block


# ---------------------------------------------------------------------------
# Tier 4 — coverage-gap synthetic probes & Phase B probe re-parse
#
# Background: the asteroid_20260510_164857 trace showed that when the
# planning-turn coverage check flagged "Edge"/"Stress" criteria with no
# matching probes, the model ignored the soft-warning form across 4
# iters. The new behavior synthesizes a failing probe per gap and lets
# Phase B re-parse <probes> when the model emits a new block. These
# tests cover the slugifier, the gap detection, and the re-parse
# eligibility logic without needing Chromium or a model.
# ---------------------------------------------------------------------------


def test_slugify_criterion_strips_category_label():
    from tools import _slugify_criterion
    # Slug is capped at 32 chars; the leading category label is stripped.
    assert _slugify_criterion("Edge: pressing space restarts the game") \
        == "pressing_space_restarts_the_game"
    assert _slugify_criterion("Basic: ship visible at startup") == "ship_visible_at_startup"
    # Stress label stripped; lowercase + underscore separators.
    assert _slugify_criterion("Stress: frame rate steady after 20 kills") \
        == "frame_rate_steady_after_20_kills"
    # Cap respected on overlong inputs.
    long_in = "Edge: this is a very long criterion line that runs on past the 32-char cap"
    out = _slugify_criterion(long_in)
    assert len(out) <= 32
    assert out.startswith("this_is_a_very_long")


def test_slugify_criterion_no_label_keeps_text():
    from tools import _slugify_criterion
    # No "Foo:" prefix → entire string is the body.
    assert _slugify_criterion("Player can fire bullets") == "player_can_fire_bullets"


def test_slugify_criterion_empty_falls_back():
    from tools import _slugify_criterion
    # Pure punctuation / empty → safe default.
    assert _slugify_criterion("") == "criterion"
    assert _slugify_criterion("    !@#$    ") == "criterion"


def test_coverage_gap_detection_finds_uncovered_criterion():
    """Sanity: when criteria mention a behavior no probe references,
    _criteria_coverage_gaps returns that criterion line."""
    from tools import _criteria_coverage_gaps
    criteria = (
        "Basic: ship visible at startup.\n"
        "Edge: after game over, pressing space restarts the game."
    )
    probes = [
        {"name": "ship_visible", "expr": "!!window.state.ship"},
        # No probe for the Edge criterion (no mention of "restart" or "game over").
    ]
    gaps = _criteria_coverage_gaps(criteria, probes)
    assert len(gaps) == 1
    assert "Edge" in gaps[0]


def test_coverage_gap_clears_when_probe_added():
    """After the model adds a probe referencing the criterion, the gap
    detector finds no more uncovered lines. This is the path the
    Phase B re-parse exercises — re-emit <probes>, run the gap check
    again, update self._planning_coverage_gaps.

    Note: the gap detector uses lowercased word overlap, so the new
    probe's name/expr must literally contain words from the criterion
    line (e.g. "restarts" or "pressing"). The model is expected to
    use criterion-derived names (the synthetic probe's err message
    tells it to)."""
    from tools import _criteria_coverage_gaps
    criteria = "Edge: pressing space restarts the game after game over."
    probes_before = [{"name": "ship_visible", "expr": "!!window.state.ship"}]
    # New probe whose name reuses words from the criterion ("restarts",
    # "space") → 2 overlapping words → gap closes.
    probes_after = [
        {"name": "ship_visible", "expr": "!!window.state.ship"},
        {"name": "restarts_on_space",
         "expr": "window.state && state.lives === 3 /* after restart */"},
    ]
    assert _criteria_coverage_gaps(criteria, probes_before)  # gap present
    assert _criteria_coverage_gaps(criteria, probes_after) == []  # closed


def _phase_b_reparse_gate(agent, reply: str) -> bool:
    """Inline copy of the Phase B re-parse gate from agent.py so we
    can test the three conditions without running the full async
    iter loop."""
    reply_low = reply.lower()
    has_code = ("<patch>" in reply_low) or ("<html_file>" in reply_low)
    return bool(agent._planning_coverage_gaps) and ("<probes>" in reply_low) and has_code


def test_agent_phase_b_reparse_gate_requires_existing_gap(tmp_path):
    """No gaps → gate closed even when reply has probes AND code."""
    a = _make_agent(tmp_path)
    a._planning_coverage_gaps = []  # no gaps to close
    reply = "<probes>[]</probes>\n<patch>foo</patch>"
    assert _phase_b_reparse_gate(a, reply) is False


def test_agent_phase_b_reparse_gate_opens_when_gaps_and_code_present(tmp_path):
    """Open: unresolved gaps + <probes> + <patch>. The 'doing real
    work' condition is what we just added after the asteroid_173200
    trace: the model has to emit usable code alongside the new
    probes, not just echo the plan shape."""
    a = _make_agent(tmp_path)
    a._planning_coverage_gaps = ["Edge: pressing space restarts the game."]
    reply = "before <probes>[...]</probes>\n<patch>diff</patch> after"
    assert _phase_b_reparse_gate(a, reply) is True

    # html_file form also opens the gate.
    reply2 = "<html_file><!doctype html>...</html_file>\n<probes>[...]</probes>"
    assert _phase_b_reparse_gate(a, reply2) is True


def test_agent_phase_b_reparse_gate_closed_when_no_code(tmp_path):
    """The asteroid_173200 regression: gaps exist, reply has probes,
    but ZERO code. Gate must STAY CLOSED — credit is reserved for
    replies that move the loop forward."""
    a = _make_agent(tmp_path)
    a._planning_coverage_gaps = ["Edge: pressing space restarts the game."]
    # Model emitted plan + probes + assets + sounds and no code.
    reply = (
        "<plan>...</plan>\n"
        "<criteria>Edge: ...</criteria>\n"
        "<probes>[{\"name\":\"x\",\"expr\":\"true\"}]</probes>\n"
        "<assets>[]</assets>\n"
        "<sounds>[]</sounds>"
    )
    assert _phase_b_reparse_gate(a, reply) is False


# ---------------------------------------------------------------------------
# Harness invariant (genre-free): a failing SYNTHETIC coverage_gap probe
# must gate report["ok"] == False — same as a failing model-authored probe.
#
# Bug (battlezone trace 20260622, GLM-5.2): load_and_test synthesized the
# coverage_gap probe and listed it as FAIL in report["probes"], but never
# added the matching PROBE FAILED soft_warning. The final ok-recompute
# (`ok = no errors and no soft_warnings`) therefore left ok=True — the
# report showed "6/7, FAIL coverage_gap__x" yet still shipped GREEN.
#
# These tests exercise the REAL extracted gate `_apply_coverage_gap_gate`
# (the same function load_and_test calls), so a regression that drops the
# soft_warning append turns them RED. No Chromium, no model, no genre.
# ---------------------------------------------------------------------------


def test_synthetic_coverage_gap_probe_fails_report_ok():
    from tools import _apply_coverage_gap_gate
    report = _stub_report()
    # One passing model probe that does NOT cover the second criterion.
    probes = [{"name": "thing_present", "expr": "!!window.state.thing"}]
    report["probes"] = list(probes)
    probe_results = list(probes)
    criteria = (
        "Basic: the thing is present at startup.\n"
        "Behavior: pressing the action key fires a projectile."
    )
    probe_results = _apply_coverage_gap_gate(report, criteria, probes, probe_results)
    # Same ok-recompute formula load_and_test applies after the gate.
    report["ok"] = (
        len(report["errors"]) == 0 and len(report["soft_warnings"]) == 0
    )
    assert report["ok"] is False
    assert any(
        w.startswith("PROBE FAILED [coverage_gap__")
        for w in report["soft_warnings"]
    )
    # The synthetic FAIL is also visible in the probe list.
    assert any(
        p["name"].startswith("coverage_gap__") and not p["ok"]
        for p in probe_results
    )


def test_synthetic_coverage_gap_advisory_when_all_model_probes_pass():
    """Round 1 street-fighter trace: model probes passed but Edge criterion
    had no matching probe — synthetic coverage_gap burned iter 1."""
    from tools import _apply_coverage_gap_gate
    report = _stub_report()
    probes = [{"name": "punch_works", "expr": "state.punching === true"}]
    probe_results = [{"name": "punch_works", "expr": "...", "ok": True}]
    report["probes"] = list(probe_results)
    criteria = (
        "Basic: punch animation fires.\n"
        "Edge: hit-stagger recovers after ~300ms."
    )
    probe_results = _apply_coverage_gap_gate(report, criteria, probes, probe_results)
    report["ok"] = (
        len(report["errors"]) == 0 and len(report["soft_warnings"]) == 0
    )
    assert report["ok"] is True
    assert not any(
        p["name"].startswith("coverage_gap__") for p in probe_results
    )
    assert any("ADVISORY" in w for w in report.get("warnings", []))


def test_clean_report_stays_ok_when_no_coverage_gap():
    """Guard: when every criterion is covered, the gate adds nothing —
    no synthetic probe, no soft_warning — and ok stays True. The
    coverage_gap fix must NOT over-gate clean games."""
    from tools import _apply_coverage_gap_gate
    report = _stub_report()
    probes = [{
        "name": "fires_projectile",
        "expr": "state.bullets.length > 0 /* action key fires a projectile */",
    }]
    report["probes"] = list(probes)
    probe_results = list(probes)
    criteria = "Behavior: pressing the action key fires a projectile."
    before_warnings = len(report["soft_warnings"])
    before_probes = len(probe_results)
    probe_results = _apply_coverage_gap_gate(report, criteria, probes, probe_results)
    report["ok"] = (
        len(report["errors"]) == 0 and len(report["soft_warnings"]) == 0
    )
    assert report["ok"] is True
    assert len(report["soft_warnings"]) == before_warnings
    assert len(probe_results) == before_probes
    assert all(
        not p["name"].startswith("coverage_gap__") for p in probe_results
    )


def test_board_probe_mouseevent_gets_pointer_patch_before_eval():
    """Side-effecting board probes must be patched before _run_probe."""
    src = inspect.getsource(tools_module.LiveBrowser.load_and_test)
    assert "_patch_probe_pointer_board_clicks" in src
    assert 'is_effectful and "MouseEvent" in pexpr' in src


def test_failed_interaction_reports_assertion_and_observed_change(tmp_path):
    import asyncio

    from tools import LiveBrowser, format_report_for_model

    file = tmp_path / "game.html"
    file.write_text(
        "<!doctype html><html><title>Probe test</title><body><canvas></canvas>"
        "<script>window.state = {steps: 0, score: 0};"
        "window.addEventListener('keydown', e => { if (e.code === 'F7') state.steps = 1; });"
        "</script></body></html>",
        encoding="utf-8",
    )
    expr = (
        "(()=>{const s=window.state;"
        "window.dispatchEvent(new KeyboardEvent('keydown',{code:'F7'}));"
        "return s.steps>0 && s.score>0;})()"
    )

    async def run():
        browser = LiveBrowser(headless=True, run_seconds=0.1)
        try:
            return await browser.load_and_test(file, probes=[{
                "name": "move_scores", "expr": expr,
                "fix_hint": "Inspect the scoring handler after movement.",
            }])
        finally:
            await browser.close()

    report = asyncio.run(run())
    probe = report["probes"][0]
    assert probe["name"] == "move_scores"
    assert not probe["ok"]
    assert probe["expr"] == expr
    assert probe["observed_state"] == {
        "state.steps": {"before": 0, "after": 1},
        "state.score": {"before": 0, "after": 0},
    }
    prompt = format_report_for_model(report)
    assert "return s.steps>0 && s.score>0;" in prompt
    assert "state.steps: 0 → 1" in prompt
    assert "state.score: 0 → 0" in prompt
    assert "Check next: Inspect the scoring handler after movement." in prompt
    assert "__harnessKeyDispatch" not in prompt


def test_long_acceptance_probe_is_evaluated_in_full(tmp_path):
    import asyncio
    import json

    from tools import LiveBrowser

    page = tmp_path / "probe.html"
    page.write_text("<title>Probe test</title><p>Ready</p>", encoding="utf-8")
    setup = "const element = document.querySelector('p');" + " " * 2100
    emitted = [
        {"name": "visible_text", "expr": f"(()=>{{{setup}return element.textContent === 'Ready';}})()"},
        {"name": "missing_text", "expr": f"(()=>{{{setup}return element.textContent === 'Missing';}})()"},
    ]
    parsed = GameAgent._extract_probes(f"<probes>{json.dumps(emitted)}</probes>")
    assert parsed == emitted
    assert GameAgent._lint_probe_syntax(parsed) == []

    async def run():
        browser = LiveBrowser(headless=True, run_seconds=0.1)
        try:
            return await browser.load_and_test(page, probes=parsed)
        finally:
            await browser.close()

    report = asyncio.run(run())
    assert [(p["name"], p["ok"]) for p in report["probes"]] == [
        ("visible_text", True), ("missing_text", False),
    ]
    assert report["ok"] is False


def test_probe_normalizes_bare_await_and_return_body():
    body = "await new Promise(r=>setTimeout(r,500)); return window.state.frame > 30"
    assert _normalize_probe_expr(body + ";") == f"(async () => {{{body}}})()"
    expr = "await checkFrame()"
    assert _normalize_probe_expr(expr) == expr


def test_model_report_separates_failed_unverified_and_passed_checks():
    from tools import format_report_for_model, browser_evidence

    report = _stub_report()
    report["probes"] = [
        {"name": "a", "ok": True, "expr": "successful_expression"},
        {"name": "b", "ok": True, "downgraded": "unavailable"},
        {"name": "c", "ok": False, "downgraded": "unknown"},
        {"name": "d", "ok": False, "expr": "observed_failure",
         "observed_state": {"progress": {"before": 0, "after": 0}}},
    ]
    text = format_report_for_model(report)
    assert "1/4 pass" in text and "successful_expression" not in text
    assert "UNVERIFIED b" in text and "UNVERIFIED c" in text
    assert "FAIL d" in text and "progress: 0 → 0" in text
    assert browser_evidence(report)["status"] == "failed"
    report["probes"].pop()
    assert browser_evidence(report)["status"] == "unverified"
