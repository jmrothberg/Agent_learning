#!/usr/bin/env python3
"""Layer-2b eval: seed-EDIT robustness against the local model (opt-in).

Runs real build/iterate turns over a seed HTML fixture (no Chromium: browser
is None, so we measure MATERIALIZATION not gameplay) and asserts the single
thing seed edits kept failing at on slow local models: the model actually
emitted code that CHANGED the file.

PASS for a scenario = the agent materialized a new HTML body whose bytes differ
from the seed (a <patch> applied or an <html_file> rewrite landed). FAIL = the
turn produced no usable code (deliberation / loop / format stall) or left the
seed byte-identical.

This is the regression guard for the Fieldrunners-class failure
(trace 20260626_102307 iters 4-5: feedback produced no saved code) and the
seed-edit hardening generally. It is OPT-IN (needs a real model) — never part
of the pure-pytest suite.

Usage:
    MLX_MODEL=~/MLX_Models/GLM-5.2-MLX-4bit .venv/bin/python eval/eval_seed_edits.py
    .venv/bin/python eval/eval_seed_edits.py --backend ollama
    .venv/bin/python eval/eval_seed_edits.py --only 1
    .venv/bin/python eval/eval_seed_edits.py --max-iters 2
    .venv/bin/python eval/eval_seed_edits.py --patch-only --only 1
"""
from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "harness"))

import backend as backend_mod  # noqa: E402
from agent import GameAgent  # noqa: E402

_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "seed_tower_defense.html"

# Edit goals tailored to the TD fixture. Each is a localized, verifiable edit
# a weak model should be able to land in one or two turns. Genre-free shapes:
# resize, recolor, reposition, add-structure, behavior-tweak.
SCENARIOS: list[dict] = [
    {"name": "bigger_towers", "goal": "make the towers render bigger — draw them as 28x28 squares instead of 20x20"},
    {"name": "recolor_creeps", "goal": "change the creep color from red to bright yellow"},
    {"name": "faster_creeps", "goal": "make the creeps move faster by increasing their speed"},
    {"name": "second_path", "goal": "add a second straight enemy path 64 pixels below the first one and draw it"},
    {"name": "tower_range_ring", "goal": "draw a faint range circle around every placed tower"},
]


_VERIFIED_CORRECTION = (
    "Edit the existing game. Make placed towers 28 by 28 pixels, centered "
    "at the same tile center, and change the tower price from 20 to 25 gold "
    "including the affordability check. Preserve starting gold, lives, "
    "the wave controls, and all other gameplay."
)


async def _check_correction(path: Path) -> dict[str, bool]:
    """Exercise the player controls and check the rendered result."""
    from playwright.async_api import async_playwright

    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True)
        try:
            page = await browser.new_page()
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            await page.goto(path.resolve().as_uri())
            canvas = page.locator("#game")
            initial = await page.evaluate("({gold:state.gold,lives:state.lives,wave:state.wave})")
            for x in (48, 80, 112, 144, 176):
                await canvas.click(position={"x": x, "y": 48})
            await page.evaluate("new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
            placed = await page.evaluate("({gold:state.gold,count:state.towers.length})")
            hud_gold = await page.locator("#gold").inner_text()
            correct_size = await canvas.evaluate("""c => {
                const ctx = c.getContext('2d');
                const pixel = (x,y) => Array.from(ctx.getImageData(x,y,1,1).data).join();
                const center = pixel(48,48);
                return [[34,34],[61,61]].every(([x,y]) => pixel(x,y) === center)
                    && [[33,48],[62,48],[48,33],[48,62]].every(([x,y]) => pixel(x,y) !== center)
                    && center !== pixel(32,32);
            }""")
            # The normal run hits balances of 100, 75, 50, 25 and 0.
            # Exercise 24 separately to catch a stale 20-gold guard.
            await page.evaluate("state.gold = 24")
            await canvas.click(position={"x": 176, "y": 48})
            below_price = await page.evaluate("({gold:state.gold,count:state.towers.length})")
            await page.keyboard.press("Space")
            wave = await page.evaluate("({wave:state.wave,count:state.creeps.length,lives:state.lives})")
            return {
                "starting state preserved": initial == {"gold": 100, "lives": 20, "wave": 0},
                "price and HUD": placed == {"gold": 0, "count": 4} and hud_gold == "0",
                "24 gold cannot buy a tower": below_price == {"gold": 24, "count": 4},
                "centered 28×28 tower rendered": correct_size,
                "Space still starts the wave": wave == {"wave": 1, "count": 6, "lives": 20},
                "no page errors": not errors,
            }
        finally:
            await browser.close()


def _print_generation_timings(trace: Path) -> None:
    if not trace.is_file():
        return
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    for i, row in enumerate((row for row in rows if row.get("kind") == "stream_done"), 1):
        print(
            f"  Model call {i}: {row.get('duration_s', '?')}s total, "
            f"{row.get('ttft_s', '?')}s to first token, "
            f"{row.get('prompt_tokens', '?')} prompt tokens, "
            f"{row.get('completion_tokens', '?')} generated tokens, "
            f"{row.get('cached_prompt_tokens')} cached prompt tokens"
        )


def _select(scenarios, args):
    if args.only is not None:
        return [scenarios[args.only - 1]] if 1 <= args.only <= len(scenarios) else []
    if args.names:
        wanted = {n.strip().lower() for n in args.names.split(",")}
        return [s for s in scenarios if s["name"].lower() in wanted]
    return scenarios


async def _edit_once(backend_inst, goal: str, out_dir: Path, name: str, max_iters: int, *, patch_only: bool = False):
    """Run a real edit turn over the seed fixture. Returns
    (materialized: bool, changed: bool, err: str|None, trace_path)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_text = _FIXTURE.read_text(encoding="utf-8")
    agent = GameAgent(
        backend=backend_inst,
        out_path=out_dir / f"{name}.html",
        browser=None,                 # measure materialization, not gameplay
        max_iters=max_iters,
        prompt_version="v1",
        playbook_top_k=6,
        memory_root="memory",
        seed_file=_FIXTURE,
    )
    err = None
    try:
        async for ev in agent.run(goal, patch_only=patch_only):
            if ev.kind == "error":
                err = ev.text
    except Exception as e:  # noqa: BLE001
        err = f"{type(e).__name__}: {e}"
    cur = agent._current_file or ""
    materialized = bool(cur)
    changed = materialized and cur.strip() != seed_text.strip()
    return materialized, changed, err, getattr(agent, "trace_path", None)


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend", default="mlx", help="mlx | mlx-server | ollama | auto")
    ap.add_argument("--model", default=None, help="override model id/path")
    ap.add_argument("--only", type=int, default=None, help="single scenario number (1-based)")
    ap.add_argument("--names", default=None, help="comma list of scenario names")
    ap.add_argument("--max-iters", type=int, default=2, help="iterations per scenario")
    ap.add_argument(
        "--patch-only",
        action="store_true",
        help="skip Phase A planning + phase_a asset generation (canvas seed edits)",
    )
    ap.add_argument(
        "--verified-correction", action="store_true",
        help="one multi-part edit with browser acceptance and regression checks",
    )
    ap.add_argument("--repeat", type=int, default=1, help="repeat the verified correction on fresh copies")
    args = ap.parse_args()
    if args.repeat < 1 or (args.repeat != 1 and not args.verified_correction):
        ap.error("--repeat must be positive and requires --verified-correction")
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")

    if not _FIXTURE.exists():
        print(f"seed fixture missing: {_FIXTURE}", file=sys.stderr)
        return 2

    if args.verified_correction:
        args.patch_only = True
        scenarios = [
            {"name": f"verified_correction_{i + 1}", "goal": _VERIFIED_CORRECTION}
            for i in range(args.repeat)
        ]
    else:
        scenarios = _select(SCENARIOS, args)
    if not scenarios:
        print("no scenarios selected", file=sys.stderr)
        return 2

    try:
        if args.model and (endpoint := backend_mod.mlx_cluster_endpoint(args.model)):
            info = backend_mod.BackendInfo("mlx", args.model, "configured cluster", endpoint)
        else:
            info = backend_mod.detect_backend(args.backend)
    except Exception as e:  # noqa: BLE001
        print(f"backend resolution failed: {e}", file=sys.stderr)
        return 2
    if args.model:
        info = backend_mod.BackendInfo(
            name=info.name, model=args.model,
            source=f"--model {args.model!r}", endpoint=info.endpoint,
        )
    backend_inst = backend_mod.make_backend(info)
    print(f"backend: {info.name} · model: {info.model} · max_iters={args.max_iters}"
          + (" · patch-only" if args.patch_only else ""))

    out_root = Path("games") / "eval_seed_edits"
    if args.verified_correction:
        out_root.mkdir(parents=True, exist_ok=True)
        out_root = Path(tempfile.mkdtemp(prefix="verified-", dir=out_root))
    passed = 0
    for i, sc in enumerate(scenarios, 1):
        t0 = time.time()
        materialized, changed, err, trace = await _edit_once(
            backend_inst, sc["goal"], out_root / sc["name"], sc["name"],
            args.max_iters, patch_only=args.patch_only,
        )
        ok = changed
        dt = time.time() - t0
        if args.verified_correction and changed:
            browser_start = time.monotonic()
            try:
                checks = await _check_correction(out_root / sc["name"] / f"{sc['name']}.html")
                for check, passed_check in checks.items():
                    print(f"  {'PASS' if passed_check else 'FAIL'} {check}")
                ok = not err and all(checks.values())
            except Exception as exc:
                err = f"Browser verification failed: {exc}"
                ok = False
            print(f"  Browser verification: {time.monotonic() - browser_start:.2f}s")
        if args.verified_correction and trace:
            _print_generation_timings(trace)
        passed += int(ok)
        status = "PASS" if ok else "FAIL"
        detail = "changed" if changed else ("materialized-but-identical" if materialized else "no-code")
        print(f"[{status}] {i:>2} {sc['name']:<18} {detail:<26} {dt:6.0f}s"
              + (f"  err={err}" if err else ""))
        if trace:
            print(f"        trace: {trace}")

    measure = "passed browser verification" if args.verified_correction else "materialized a changed file"
    print(f"\n{passed}/{len(scenarios)} scenarios {measure}")
    return 0 if passed == len(scenarios) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
