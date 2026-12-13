"""Player-only progression checks. No model JS runs in the replay context."""
import re

GUIDE = (
    "For progression, include a separate <playthrough>key ArrowUp 400ms; key Space; "
    "wait 200ms</playthrough> with the actual route through the first exit. "
    "Start is automatic. Use key NAME [duration], wait duration or tap X%,Y%. "
    "Expose the current numeric level and play phase on window.state. "
    "A route alone can be corrected without rewriting the build."
)
_ROUTE = re.compile(r"<playthrough>\s*([^<>]{1,4096}?)\s*</playthrough>", re.I)
_STATE = """() => {
  const s = window.state || window.gameState || window.game?.state || {};
  const level = s.level ?? s.stage ?? (s.levelIndex + 1);
  return {level: Number.isInteger(level) ? level : null,
          phase: String(s.phase ?? s.mode ?? '').toLowerCase().slice(0,40)};
}"""
_PLAYING = {"playing", "play", "active", "running", "game", "gameplay", "in_game", "ingame"}


def needs_route(goal):
    if re.search(r"\b(?:do not|don't|no|skip|without) (?:any |live |browser )*(?:tests?|testing|playtesting|verification|checks?)\b", goal or "", re.I):
        return False
    return bool(re.search(
        r"\b(?:verify|demonstrate|prove|test|confirm|show that)\b[^.!?\n]{0,240}"
        r"\b(?:progression|advanc\w*|enter\w*|reach\w*|complet\w*)\b[^.!?\n]{0,90}"
        r"\b(?:next (?:level|stage)|(?:level|stage) (?:two|2)|(?:first|1st) (?:level|stage))\b",
        goal or "", re.I))


def extract_route(reply):
    match = _ROUTE.search(reply or "")
    return match[1].strip() if match else ""


def actions(route):
    result = []
    elapsed = 0
    for step in re.split(r"[;\n]+", route.strip(" ;\n")):
        step = step.strip()
        if m := re.fullmatch(r"key (Arrow(?:Up|Down|Left|Right)|Space|Enter|Shift|[a-zA-Z0-9])(?: (\d{1,4})ms)?", step):
            action = ("key", m[1], int(m[2] or 80))
        elif m := re.fullmatch(r"wait (\d{1,4})ms", step):
            action = ("wait", None, int(m[1]))
        elif m := re.fullmatch(r"tap (\d{1,2})%,\s*(\d{1,2})%", step):
            action = ("tap", (int(m[1]), int(m[2])), 100)
        else:
            raise ValueError("Invalid player input. " + GUIDE)
        elapsed += action[2]
        if elapsed > 60000 or len(result) >= 120 or not 1 <= action[2] <= 5000:
            raise ValueError("Use at most 120 inputs, 5 seconds per step and 60 seconds total.")
        result.append(action)
    if not any(kind != "wait" for kind, _, _ in result):
        raise ValueError("A route must include player input.")
    return result


async def replay(browser, url, route, start):
    """Read level before and after real input on a clean, isolated page."""
    result = {"verified": False, "steps": 0, "route": route}
    if not route:
        return {**result, "reason": "No player route supplied."}
    context = None
    try:
        steps = actions(route)
        context = await browser.new_context(viewport={"width": 1280, "height": 720})
        page = await context.new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)[:120]))
        await page.goto(url, wait_until="load", timeout=10000)
        await page.wait_for_timeout(450)
        start_steps = actions(start) if start else []
        steps = start_steps + steps
        state = await page.evaluate(_STATE)
        initial = state["level"] if state["phase"] in _PLAYING and state["level"] in (0, 1) else None
        if initial is not None:
            result["first"] = initial
        acted = False
        for kind, value, ms in steps:
            if result["steps"] >= len(start_steps) and kind != "wait":
                acted = True
            if kind == "key":
                await page.keyboard.down(value)
                await page.wait_for_timeout(ms)
                await page.keyboard.up(value)
            else:
                if kind == "tap":
                    await page.mouse.click(value[0] * 12.8, value[1] * 7.2)
                await page.wait_for_timeout(ms)
            result["steps"] += 1
            state = await page.evaluate(_STATE)
            result["last"] = state
            if errors:
                return {**result, "reason": "Browser error during replay: " + errors[0]}
            if state["phase"] not in _PLAYING:
                continue
            if initial is None and state["level"] in (0, 1):
                initial = state["level"]
                result["first"] = initial
            elif acted and initial is not None and state["level"] == initial + 1:
                await page.wait_for_timeout(250)
                if await page.evaluate(_STATE) == state and not errors:
                    return {**result, "verified": True}
        result["reason"] = f"No sustained transition into play on the next level. Last observation: {result.get('last')}."
    except Exception as exc:
        result["reason"] = str(exc)[:380] or type(exc).__name__
    finally:
        if context is not None:
            await context.close()
    return result
