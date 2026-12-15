#!/usr/bin/env python3
"""Check a generated arcade game in Chromium without trusting model probes."""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
from pathlib import Path

from playwright.async_api import TimeoutError as BrowserTimeout, async_playwright

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "harness"))

from prompt_library import get_prompt  # noqa: E402


_BARREL_CHECK = """async () => {
    const game = window.state;
    const checks = {
        fiveSlopedFloors: game?.platforms?.length === 5
            && game.platforms.every(floor => floor.y0 !== floor.y1),
        barrelsExposed: Array.isArray(game?.hazards),
        barrelRolls: false,
        sameBarrelFallsOneFloor: false,
        sameBarrelRollsAfterLanding: false,
    };
    if (!checks.barrelsExposed) return checks;

    const isRolling = mode => mode === 'rolling' || mode === 'roll';
    const isFalling = mode => mode === 'falling' || mode === 'fall';
    const cutoff = performance.now() + 6500;
    while (performance.now() < cutoff) {
        const observed = game.hazards.find(barrel => barrel.floor === 0 && isRolling(barrel.mode));
        if (!observed) {
            await new Promise(r => setTimeout(r, 20));
            continue;
        }
        const firstFrame = observed.rollFrame;
        const firstX = observed.x;
        let wasFalling = false;
        let landingX;
        let landingFrame;
        while (performance.now() < cutoff && game.hazards.includes(observed)) {
            await new Promise(r => setTimeout(r, 20));
            const {floor, mode, floorTrail, rollFrame, x} = observed;
            if (floor === 0 && isRolling(mode) && x !== firstX && rollFrame !== firstFrame)
                checks.barrelRolls = true;
            if (isFalling(mode) && floor === 0) wasFalling = true;
            if (wasFalling && floor === 1 && isRolling(mode)
                && floorTrail?.[0] === 0 && floorTrail?.[1] === 1) {
                checks.sameBarrelFallsOneFloor = true;
                if (landingX === undefined) {
                    landingX = x;
                    landingFrame = rollFrame;
                } else if (x !== landingX && rollFrame !== landingFrame) {
                    checks.sameBarrelRollsAfterLanding = true;
                    return checks;
                }
            }
        }
    }
    return checks;
}"""


async def _check_first_person(page) -> dict[str, bool]:
    """Drive the real keyboard bindings in separate fresh initial states."""
    pose = """() => {
        const s = window.state || window.gameState;
        const p = s?.player;
        if (!p || ![p.x, p.z, p.yaw].every(Number.isFinite)) return null;
        return {x: p.x, z: p.z, yaw: p.yaw};
    }"""
    try:
        await page.wait_for_function(pose, timeout=5000)
    except BrowserTimeout:
        return {"playerPoseExposed": False}

    async def movement(key):
        before = await page.evaluate(pose)
        await page.keyboard.down(key)
        await page.wait_for_timeout(200)
        await page.keyboard.up(key)
        after = await page.evaluate(pose)
        return (
            after["x"] - before["x"],
            after["z"] - before["z"],
            math.remainder(after["yaw"] - before["yaw"], math.tau),
        )

    forward = await movement("w")
    await page.reload()
    await page.wait_for_function(pose, timeout=5000)
    yaw = (await page.evaluate(pose))["yaw"]
    strafe = await movement("d")
    turn = await movement("ArrowRight")
    distance = math.hypot(*forward[:2]) * math.hypot(*strafe[:2])
    dot = sum(a * b for a, b in zip(forward[:2], strafe[:2]))
    camera_right = strafe[0] * math.cos(yaw) - strafe[1] * math.sin(yaw)
    return {
        "playerPoseExposed": True,
        "forwardMovesWithoutTurning": math.hypot(*forward[:2]) > 0.02 and abs(forward[2]) < 0.01,
        "strafeMovesPerpendicularWithoutTurning": distance > 0.002 and abs(dot) < 0.25 * distance and abs(strafe[2]) < 0.01,
        "dMovesToCameraRight": camera_right > 0.02,
        "arrowKeyTurnsRightWithoutTranslating": turn[2] < -0.02 and math.hypot(*turn[:2]) < 0.05,
    }


async def check_game(path: Path, contract: str) -> dict[str, bool]:
    errors = []
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True)
        try:
            page = await browser.new_page()
            page.on("pageerror", lambda error: errors.append(str(error)))
            if contract == "first-person":
                def collect_webgl_error(message):
                    if message.type == "error" and any(
                        token in message.text for token in ("WebGL", "texImage2D", "texSubImage2D")
                    ):
                        errors.append(message.text.splitlines()[0])
                page.on("console", collect_webgl_error)
            await page.goto(path.resolve().as_uri())
            if contract == "barrels":
                checks = await page.evaluate(_BARREL_CHECK)
            elif contract == "first-person":
                checks = await _check_first_person(page)
            else:
                board = [line for line in get_prompt(4)["prompt"].splitlines() if line.startswith("#")]
                checks = await page.evaluate(
                    """board => {
                        const game = window.state;
                        const ghosts = game?.ghosts;
                        const homeTiles = Array.isArray(ghosts) && ghosts.length === 4
                            && ghosts.every(ghost => board[ghost.ty]?.[ghost.tx] === 'H')
                            && new Set(ghosts.map(ghost => `${ghost.tx},${ghost.ty}`)).size === 4;
                        return {
                            exactMaze: JSON.stringify(game?.maze) === JSON.stringify(board),
                            distinctGhostStartsInHome: Boolean(homeTiles),
                            playableCanvas: [...document.querySelectorAll('canvas')]
                                .some(canvas => canvas.width > 0 && canvas.height > 0),
                        };
                    }""",
                    board,
                )
            return {**checks, "noPageErrors": not errors}
        finally:
            await browser.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("contract", choices=("barrels", "maze", "first-person"))
    parser.add_argument("html", type=Path)
    args = parser.parse_args()
    checks = asyncio.run(check_game(args.html, args.contract))
    print(json.dumps(checks, indent=2))
    return int(not all(checks.values()))


if __name__ == "__main__":
    raise SystemExit(main())
