"""A two second look at a page in the open browser: does it start, does it move, what would a player see wrong at once?

The usual browser test needs 15 seconds and up to 70 for a page that is dead; a repair with the page already read
takes the model 4. So the repairs in first_draft.py go by this look and the usual test comes once, at the end.
quiet.js   what a canvas swallows without an error: numbers and colours that are none, sprites with nothing in them
look.js    NaN on the screen, words over words, words cut off, a playfield larger than the window
scene.js   one frame in numbers, and things that hang in the air, stand off the canvas or lie under a panel
space.js   the same for a Three.js world: where the camera is, what it sees, an empty, black or upturned view
"""
from __future__ import annotations

import asyncio
import contextlib
import re
from pathlib import Path

from tools import _STACK_FRAME_RE, extract_crash_source_slices

START = re.compile(r"^\W*(start|play|begin|new game|press start|enter|continue|launch|insert coin)\b", re.I)


def gone(before: str, after: str) -> str:
    """The function whose part of the picture went away with a repair: the road is lost, and the sky it hid looks fine (OutRun 20261229)."""
    def areas(text: str) -> tuple[dict, float]:
        size = re.search(r"canvas (\d+) wide, (\d+) high", text or "")
        wide, high = (int(size[1]), int(size[2])) if size else (0, 0)
        found = {}
        for line in (text or "").splitlines():
            name, colon, rest = line.partition(": x ")
            spots = [[int(v) for v in m] for m in re.findall(r"x (-?\d+)\.\.(-?\d+) y (-?\d+)\.\.(-?\d+)", "x " + rest)] if colon else []
            if spots:
                x0, x1, y0, y1 = (f(s[k] for s in spots) for k, f in enumerate((min, max, min, max)))
                found[name] = max(0, min(x1, wide) - max(x0, 0)) * max(0, min(y1, high) - max(y0, 0))
        return found, wide * high
    old, room = areas(before)
    new, _ = areas(after)
    return next((name for name, area in old.items() if new and room and area > .25 * room and new.get(name, 0) < .08 * room), "")


def listening(page: str, every: bool = False) -> str:
    """The page with the listeners in front, on a line that is already there, so that line numbers stay as they are."""
    script = " ".join(line.strip() for name in ("quiet", "look", "scene", "space")
                      for line in Path(__file__).with_name(f"{name}.js").read_text(encoding="utf-8").splitlines() if not line.lstrip().startswith("//"))
    # a 3D world drawn by hand: scene.js also tells which places in the world go into the projection
    # Constructors can report their arguments, but calling through apply() would erase new.target.
    inputs = r"window.__tg_in&&__tg_in('\2','\3',arguments)"
    if every:
        once = r"if(!new.target&&window.__tg_twice&&__tg_twice('\2'))return __tg_back('\2',\2.apply(this,arguments));" + inputs + ";"
    else:
        # Evaluate the input record before the call, so nested projections keep their own results.
        once = (r"if(new.target){" + inputs + r";}else if(window.__tg_on&&__tg_on('\2'))"
                r"return __tg_out(" + inputs + r",\2.apply(this,arguments));")
    page = re.sub(r"(\bfunction\s+(" + (r"[\w$]+" if every else "proj(?:ect)?") + r")\s*\(([\w\s,$]*)\)\s*\{)", r"\1" + once, page, flags=re.I)
    head = re.search(r"<head[^>]*>|<html[^>]*>|<!doctype[^>]*>", page, re.I)
    at = head.end() if head else 0
    return f"{page[:at]}<script>{'window.__tg_all = true; ' * every}{script}</script>{page[at:]}"


ME = r"(?:player|hero|ship|mario|me|pl|p|P|G|S|state|st|game|g|s|self)"
LESS = r"(?=\s*(?:--|-=|=\s*(?:Math\.max\(\s*0\s*,\s*)?\1\.\2\s*-))"
EARLY = 4.0
FALLS = "He falls and nothing holds him. Compare his place with the ground: either there is no ground under his first place, or the test that lets him land does not see it. Repair that; a safe time or more lives do not help."
HIT = ("Something reaches him too soon. Give him a safe time: most pages have a number for that after a hit (inv, invuln, safe, grace). Set it to 5 seconds where the game starts, also at the very first start, and to 3 after each lost life. "
       "Where there is none, make one, count it down in update() and leave the function that takes the life away while it runs. If something begins beside him, let it begin far away. More lives are no repair. This has nothing to do with pictures, sizes or hit tests: leave them alone.")


def watched(page: str) -> str:
    """The page that tells when the player loses a life or health, and through which functions."""
    page = re.sub(r"(?<![\w$.\]])((?:[\w$]+\.)*[\w$]+)\.(lives)" + LESS, r"__tg_hurt(\1,'\2','\1.\2').\2", page)
    page = re.sub(r"--((?:[\w$]+\.)*[\w$]+)\.(lives)\b", r"--__tg_hurt(\1,'\2','\1.\2').\2", page)
    page = re.sub(r"(?<![\w$.\]])((?:[\w$]+\.)*" + ME + r")\.(hp|health)" + LESS, r"__tg_hurt(\1,'\2','\1.\2').\2", page)
    page = re.sub(r"(\bfunction\s+(?:update|step|tick|loop|frame|draw|render)\w*\s*\([\w\s,$=.]*\)\s*\{)", r"\1window.__tg_ev||(window.__tg_ev=s=>eval(s));", page) if "__tg_hurt" in page else page
    # A bare comma can move the decrement outside a conditional or change its result.
    return re.sub(r"(?<![\w$.\]])lives\s*(?:--|-=\s*\d+)(?=\s*[;}])", r"__tg_hurt(0,'lives','lives',\g<0>)", page)


async def _early(tab, path: Path, page: str, world: bool = False) -> list[dict]:
    """The start as a player gets it, no key touched. Does he lose a life or health although he only stands there? No picture tells it: a third of the first versions hurt within 5 seconds (20261229).
    And world: does a 3D game begin in front of a wall or beside the floor?"""
    text = page if re.search("breakout|pinball|paddle", page, re.I) else watched(page)          # a ball that is not caught is lost: that is the game
    world, hurts, seen = world and "THREE." in page, text != page, []
    if not world and not hurts:
        return []
    text = listening(text)
    mine = text.partition("<script>")[0].count("\n") + 1
    path.write_text(text, encoding="utf-8")
    try:
        await tab.goto(path.as_uri(), wait_until="commit", timeout=8000)
        await tab.wait_for_timeout(500)
        await _start(tab)
        for key in ("Enter", "Space"):
            await tab.keyboard.press(key, delay=60)
        names = [n for row in re.findall(r"^\s{0,4}(?:const|let|var)\s+([^;\n]+)", page, re.M) for n in re.findall(r"(?:^|,)\s*([A-Za-z_$][\w$]*)\s*(?==|,|$)", row)]
        begun, first = await tab.evaluate("names => { window.__tg_names = names; const t = performance.now(); return [t, window.__tg_row(t)]; }", list(dict.fromkeys(names))[:200])
        rows = [(0.0, first)]
        if world:
            await tab.wait_for_timeout(800)
            seen = (await tab.evaluate("window.__tg_space()") or {}).get("faults", [])
        if not hurts:
            return seen
        for n in range(round(EARLY / .4)):
            await tab.wait_for_timeout(400)
            # The world check and slow frames also consume the observation window.
            elapsed, hurt, row = await tab.evaluate("""([from, sample]) => {
                const now = performance.now(), hit = window.__tg_hurts(from);
                return [(now - from) / 1000, hit, sample && !hit ? window.__tg_row(now) : ''];
            }""", [begun, n in (0, 2, 4, 6)])
            if hurt:
                if hurt["seconds"] > EARLY:
                    return seen
                rows = [f"  {s:.1f} s: {row}" for s, row in rows + [(hurt["seconds"], hurt["row"])] if row and s <= hurt["seconds"]]
                high = [float(m[1]) for row in rows if (m := re.search(r"^[^;]*?\by (-?[\d.]+)", row))]
                falls = len(high) > 2 and high[-1] - high[-2] > 150 and high[-2] > high[0]
                measured = ". Measured, and the last line is the moment of it:\n" + "\n".join(rows) + "\n" if rows else ". "
                return seen + [{"kind": "early", "what": f"the page was opened, Enter and Space started the game, and then no key was touched. {hurt['name']} went down {max(.1, hurt['seconds']):.1f} seconds after the start{measured}{FALLS if falls else HIT}",
                         "at": [n for n in hurt["at"] if n != mine], "times": 1, "count": 2}]
            if elapsed >= EARLY:
                break
            if row:
                rows.append((elapsed, row))
        return seen
    except Exception:  # noqa: BLE001 - only one more look
        return seen


async def glance(browser, path: Path, page: str) -> dict:
    """The same keys as in the report of the browser test, as far as this look can fill them, and "quiet": the faults."""
    tab = browser._page
    path.write_text(listening(page), encoding="utf-8")
    for rows in (browser._page_errors, browser._error_stacks):
        rows.clear()
    alive, report, steps = False, {}, []
    try:
        await tab.goto(path.as_uri(), wait_until="commit", timeout=10000)
        await tab.wait_for_timeout(600)
        if not browser._page_errors:
            alive = await asyncio.wait_for(moves(tab), 12)
            await tab.wait_for_timeout(400)
        for key in ("Space", "ArrowLeft", "Space", "ArrowUp") if not browser._page_errors else ():      # a little play: scores and shots show up
            await _hold(tab, key, 220)
        if not browser._page_errors:
            report = await asyncio.wait_for(_faults(tab, path, page), 15)
            if any(x["kind"] == "number" or x["kind"] == "colour" and re.search("NaN|undefined", x["what"]) or x["kind"] == "view" and x.get("at") for x in report["quiet"]):
                report["values"] = await values(tab, path, page, swallowed=True)
        if report and not browser._page_errors and weight(report) < 6:
            seen = list(browser._page_errors)
            try:
                report["quiet"] += await asyncio.wait_for(_early(tab, path, page, not any(x["kind"] == "view" for x in report["quiet"])), 13)
            except (asyncio.TimeoutError, TimeoutError):        # a big 3D world without a graphics card
                pass
            browser._page_errors[:] = seen
        errors = list(dict.fromkeys(browser._page_errors))[:4]
        if errors:
            report = {"broken_values": await asyncio.wait_for(_broken(tab, page), 5)}
            if not any("SyntaxError" in x or "Unexpected" in x for x in errors):
                stacks = list(browser._error_stacks)
                report["values"] = await values(tab, path, page)
                browser._error_stacks[:] = stacks
        mine = path.read_text(encoding="utf-8").partition("<script>")[0].count("\n") + 1          # the line of the listeners
        # Share LiveBrowser's Playwright stacks. Keep the game's callers even
        # when the top frame is in a library or in the injected listeners.
        frames = []
        for stack in browser._error_stacks:
            for match in _STACK_FRAME_RE.finditer(stack):
                line = int(match["line"])
                if line != mine and match.group(0).startswith(path.as_uri() + ":"):
                    frames.append(match.group(0))
                    steps.append(line)
            if steps:
                break
        slices = extract_crash_source_slices(frames + errors, file_filter=path, source_text=page) if errors else []
    except (asyncio.TimeoutError, TimeoutError):
        slices, errors = [], ["The page hangs: a loop in the script never ends."]
        try:                                               # a big 3D world without a graphics card draws 2 pictures a second: slow is not dead (Minecraft 20261228)
            if await asyncio.wait_for(tab.evaluate("1"), 9) and not browser._page_errors:
                errors, alive = [], True
        except Exception:  # noqa: BLE001 - it answers nothing: a loop without an end
            path.write_text(listening(page), encoding="utf-8")
            await fresh(browser)
            told, steps = await loop_at(browser._page, path, page)
            await fresh(browser)
            if steps:
                rows, n = page.splitlines(), steps[0]
                report["values"], errors = told, [f"The page hangs: a loop never ends. It was stopped in the middle, at line {n}. The loop is there or in a line that called it."]
                slices = [{"line": n, "snippet": "\n".join(f"  {'>' if k == n else ' '} {k}: {rows[k - 1][:200]}" for k in range(max(1, n - 5), min(len(rows), n + 5) + 1))}]
    except Exception as exc:  # noqa: BLE001
        errors, slices = ([f"The page cannot be opened: {exc}"[:200]] if "Timeout" in type(exc).__name__ else []), []
        if not errors:
            raise
        await fresh(browser)
    finally:
        path.write_text(page, encoding="utf-8")
    still = not alive and "requestAnimationFrame" in page and "<canvas" in page.lower() and not re.search(r"<input|<textarea", page, re.I)
    return {**report, "page_errors": errors, "errors": errors, "crash_source_slices": slices, "call_path": steps, "alive": alive and not errors, "frozen_canvas": still,
            "soft_warnings": ["The picture never moves, also not after Enter, Space and the arrow keys."] if still and not errors else []}


async def _faults(tab, path: Path, page: str) -> dict:
    quiet = [{**x, "count": 4} if x["kind"] == "beside" else x for x in await tab.evaluate("window.__quiet().found") if x["kind"] in ("empty", "beside", "hidden", "zero", "mixed") or x["times"] >= 5]
    layout = await tab.evaluate("window.__tg_layout()")
    # Sample across the existing visual check so a brief flash needn't fill both frames.
    shot = await tab.screenshot()
    visible = await tab.evaluate("window.__tg_look()")
    later = await tab.screenshot()
    out = {"shot": shot, "later": later, "quiet": quiet + visible + layout["faults"], "scene": layout["text"]}
    if space := await tab.evaluate("window.__tg_space()"):
        out["quiet"], out["scene"] = space["faults"] + out["quiet"], space["text"] + ("\n" + out["scene"] if out["scene"] else "")
    if any(x["kind"] == "bare" for x in out["quiet"]):
        out["scene"] = await _idle(tab, page) + out["scene"]
    for steep in (x for x in layout["faults"] if x.get("high") or x.get("dark")):         # the way of that number through the functions of the page
        # A preview can navigate during measurement. Never use the tab URL as a write target.
        if tab.url.partition("#")[0].partition("?")[0] != path.as_uri():
            continue
        path.write_text(listening(page, every=True), encoding="utf-8")
        await tab.reload(wait_until="commit")
        await tab.wait_for_timeout(900)
        if steep.get("dark"):
            await tab.keyboard.press("Enter", delay=60)
            await tab.keyboard.press("Space", delay=60)
            await tab.wait_for_timeout(300)
            if ran := await tab.evaluate("seen => window.__tg_ran(seen)", steep["dark"]):
                steep["what"] += ". These functions ran, but nothing of theirs is in the picture. The numbers they got, smallest..largest:\n" + ran
        elif way := await tab.evaluate("high => window.__tg_way(high)", steep["high"]):
            steep["what"] += ". The numbers that these functions got since the page was opened, smallest..largest; look where they grow:\n" + way
    if any(x["kind"] in ("number", "nan") for x in out["quiet"]):
        out["broken_values"] = await _broken(tab, page)
    return out


async def _idle(tab, page: str) -> str:
    """Locate skipped blocks inside functions that ran repeatedly during the preview."""
    cdp = await tab.context.new_cdp_session(tab)
    try:
        await cdp.send("Profiler.enable")
        await cdp.send("Debugger.enable")
        await cdp.send("Profiler.startPreciseCoverage", {"callCount": True, "detailed": True})
        await tab.reload(wait_until="commit")               # blocks are counted only in code compiled after the start
        await tab.wait_for_timeout(500)
        for key in ("Enter", "Space"):
            await tab.keyboard.press(key, delay=60)
        await tab.wait_for_timeout(500)
        rows, lines = [], page.splitlines()
        for script in (await cdp.send("Profiler.takePreciseCoverage"))["result"]:
            source = (await cdp.send("Debugger.getScriptSource", {"scriptId": script["scriptId"]}))["scriptSource"]
            if (start := page.find(source)) < 0 or not source.strip():
                continue
            first_line = page.count("\n", 0, start) + 1
            # Chromium counts UTF-16 units. Keep offsets aligned after emoji.
            source = re.sub(r"[\U00010000-\U0010ffff]", "xx", source)
            for f in script["functions"]:
                if f["ranges"][0]["count"] < 10 or not f["functionName"]:
                    continue
                for r in f["ranges"][1:]:
                    if r["count"] == 0 and len(source[r["startOffset"]:r["endOffset"]].strip()) > 20:
                        a, b = (first_line + source.count("\n", 0, r[k]) for k in ("startOffset", "endOffset"))
                        rows.append((b - a, f"  {f['functionName']}(): line {a} is `{lines[a - 1].strip()[:160]}`, and what follows it up to line {b} never runs"))
        rows = [text for _, text in sorted(rows, key=lambda x: -x[0])[:6]]
        return "These blocks were never reached during the preview:\n" + "\n".join(rows) + "\n" if rows else ""
    finally:
        await cdp.detach()


PART = re.compile(r"(?<![\w$.\"'])[A-Za-z_$][\w$]*(?:\.[\w$]+|\[[^\[\]\"']{1,30}\])*")
WORDS = set("const let var function return if else for of in new while do switch case break continue typeof this null undefined true false Math document window Object Array THREE".split())


# A name that a table does not hold, with the names that it does hold. After a dot only in a table of things (pictures, sounds), an unset field is no fault.
ABSENT = ("(() => { const o = TABLE, k = KEY; if (!o || Object.getPrototypeOf(o) !== Object.prototype || k in o) return ''; const all = Object.keys(o); "
          "if (all.length < 2 || !(ANY || all.length > 3 && Object.values(o).every(v => v && typeof v === 'object'))) return ''; "
          "return JSON.stringify(String(k)) + '. It holds: ' + all.slice(0, 60).join(', '); })()")


async def _rows(cdp, frames: list, mine: set, lines: list[str], first: int) -> tuple[list[str], list[int]]:
    """The two inner functions of the game with their values, and the lines of the whole chain."""
    rows, steps = [], []
    for frame in frames:
        n = frame["location"]["lineNumber"] + 1
        if frame["location"]["scriptId"] not in mine or n > len(lines) or n == first:
            continue
        steps.append(n)
        if len(rows) >= 2 and len(steps) > 2:
            continue
        parts = []
        for row in (lines[n - 1], *reversed(lines[max(0, n - 5):n - 1])):           # the line itself first, then what made its values
            for found in PART.findall(re.sub(r"//.*|'[^']*'|\"[^\"]*\"", "", row)):
                pieces = [found[:m.start()] for m in re.finditer(r"[.\[]", found)] + [found] + re.findall(r"\[([A-Za-z_$][\w$.]*)\]", found)
                parts += [x for x in pieces if x not in parts and x not in WORDS and not x.startswith("Math.")]
        told = []
        for part in parts[:26]:
            got = await cdp.send("Debugger.evaluateOnCallFrame", {"callFrameId": frame["callFrameId"], "expression": part, "throwOnSideEffect": True, "silent": True, "generatePreview": True})
            kind = got["result"].get("type")
            if "exceptionDetails" in got or kind == "function":
                continue
            shown = repr(got["result"]["value"]) if kind == "string" else str(got["result"].get("description", got["result"].get("value", kind)))
            if shown == "Object":
                shown = "{" + ", ".join(f"{x['name']}: {x.get('value', '')[:16] or x['type']}" for x in (got["result"].get("preview") or {}).get("properties", [])[:7]) + "}"
            told.append(f"{part} = {shown[:110]}")
        missing = []
        for table, key, name in re.findall(r"(?<![\w$.])([A-Za-z_$][\w$.]*)(?:\[([^\[\]]+)\]|\.([A-Za-z_$][\w$]*)(?![\w$(]))", re.sub(r"//.*", "", lines[n - 1])):
            got = await cdp.send("Debugger.evaluateOnCallFrame", {"callFrameId": frame["callFrameId"], "throwOnSideEffect": True, "returnByValue": True, "expression": ABSENT
                                 .replace("TABLE", table).replace("KEY", key or f"'{name}'").replace("ANY", "true" if key else "false")})
            if "exceptionDetails" not in got and got["result"].get("value"):
                missing.append(f"{table} has no {got['result']['value']}"[:700])
        if missing:                                              # 'idle' was asked for, 'idle0' was there, and three repairs were guesses (Prince of Persia 20261230)
            told = [x for x in told if not re.search(r"\[.* = undefined$", x)]
            rows.append(f"  line {n} asks for something that is not there: " + ". ".join(dict.fromkeys(missing)))
        if told:
            rows.append(f"  line {n} in {frame['functionName'] or 'the script'}(): " + "; ".join(sorted(told, key=lambda x: not re.search(r"= (undefined|NaN|null|-?Infinity)$|: NaN", x))[:14]))
    return rows, steps


async def fresh(browser) -> None:
    """A new browser after a page that hangs. The old tab answers nothing any more, and every later page "cannot be opened"
    (five good games in a row, 20261230)."""
    with contextlib.suppress(Exception):
        await asyncio.wait_for(browser.close(), 10)
    browser._browser = browser._pw = None
    await browser.start(loopback=getattr(browser, "_loopback_preview", False))


async def loop_at(tab, path: Path, page: str) -> tuple[str, list[int]]:
    """Where a page hangs: open it again under the debugger, stop it in the middle of the loop, read the values. Needs a fresh tab and leaves a hanging one."""
    cdp, lines, stop, mine = await tab.context.new_cdp_session(tab), page.splitlines(), asyncio.get_running_loop().create_future(), set()
    cdp.on("Debugger.paused", lambda e: stop.done() or stop.set_result(e))
    cdp.on("Debugger.scriptParsed", lambda e: mine.add(e["scriptId"]) if e["url"].endswith(path.name) else None)
    jobs = []

    async def play():
        await asyncio.sleep(.6)
        await moves(tab)
        for key in ("Space", "ArrowRight", "Space", "ArrowLeft", "ArrowUp"):
            await tab.keyboard.press(key, delay=150)
    try:
        await cdp.send("Debugger.enable")
        jobs = [asyncio.ensure_future(tab.goto(path.as_uri(), wait_until="commit", timeout=20000)), asyncio.ensure_future(play())]
        for _ in range(6):
            await asyncio.sleep(1)
            jobs.append(asyncio.ensure_future(tab.evaluate("1")))
            done, _pending = await asyncio.wait({jobs[-1]}, timeout=2)
            if not done:                                         # it answers nothing: it is in the loop now
                jobs.append(asyncio.ensure_future(cdp.send("Debugger.pause")))
                first = path.read_text(encoding="utf-8").partition("<script>")[0].count("\n") + 1
                rows, steps = await asyncio.wait_for(_rows(cdp, (await asyncio.wait_for(asyncio.shield(stop), 6))["callFrames"], mine, lines, first), 8)
                return "\n".join(rows), steps
    except Exception:  # noqa: BLE001 - only a help for the repair
        pass
    finally:
        for job in jobs:
            job.add_done_callback(lambda task: task.cancelled() or task.exception())
            job.cancel()
    return "", []


async def values(tab, path: Path, page: str, swallowed: bool = False) -> str:
    """What the variables hold at the moment of the crash, as a debugger shows it. From the code alone she blamed the
    length of a list six times; the index was -1 (Mario 20261228). swallowed: at the first drawing call with a broken number."""
    cdp, lines, stop = await tab.context.new_cdp_session(tab), page.splitlines(), asyncio.get_running_loop().create_future()
    cdp.on("Debugger.paused", lambda e: stop.done() or stop.set_result(e))
    keys, mine = None, set()
    cdp.on("Debugger.scriptParsed", lambda e: mine.add(e["scriptId"]) if e["url"].endswith(path.name) else None)
    try:
        await cdp.send("Debugger.enable")
        await cdp.send("Debugger.setPauseOnExceptions", {"state": "uncaught"})
        if swallowed:
            await cdp.send("Page.enable")
            await cdp.send("Page.addScriptToEvaluateOnNewDocument", {"source": "window.__tg_stop = 1"})
        opened = asyncio.ensure_future(tab.reload(wait_until="commit"))
        opened.add_done_callback(lambda task: task.cancelled() or task.exception())

        async def play():
            await asyncio.sleep(.6)
            await moves(tab)
            for key in ("Space", "ArrowRight", "Space", "ArrowLeft", "ArrowUp"):
                await _hold(tab, key, 150)
        keys, first = asyncio.ensure_future(play()), path.read_text(encoding="utf-8").partition("<script>")[0].count("\n") + 1      # first: the line of the listeners
        keys.add_done_callback(lambda task: task.cancelled() or task.exception())
        rows = (await _rows(cdp, (await asyncio.wait_for(asyncio.shield(stop), 7))["callFrames"], mine, lines, first))[0]
        return "\n".join(rows)
    except Exception:  # noqa: BLE001 - only a help for the repair
        return ""
    finally:
        if keys:
            keys.cancel()
        try:
            await asyncio.wait_for(cdp.send("Debugger.disable"), 3)
            await asyncio.wait_for(cdp.detach(), 3)
        except Exception:  # noqa: BLE001
            pass
        if keys:
            # Resume the page before waiting for it to process the key release.
            await asyncio.gather(keys, return_exceptions=True)


async def skipped(browser, path: Path, page: str) -> str:
    """The skipped blocks of a page that is not open now."""
    path.write_text(listening(page), encoding="utf-8")
    try:
        await browser._page.goto(path.as_uri(), wait_until="commit", timeout=10000)
        return await asyncio.wait_for(_idle(browser._page, page), 12)
    except Exception:  # noqa: BLE001 - only a help for the next try
        return ""
    finally:
        path.write_text(page, encoding="utf-8")


async def _broken(tab, page: str) -> list[str]:
    names = list(dict.fromkeys(re.findall(r"^\s{0,4}(?:const|let|var)\s+([A-Za-z_$][\w$]*)", page, re.M)))[:300]
    return await tab.evaluate(BROKEN, names)


def weight(report: dict) -> int:
    return sum(int(x.get("count", 1)) for x in report.get("quiet") or [])


async def _start(tab) -> None:
    controls = tab.get_by_role("button", name=START).or_(
        tab.locator('[onclick]:not(button, [role=button]):visible', has_text=START)
    )
    if not await controls.count():
        return
    # Keep looking while a menu loads. A disabled Continue must not hide New Game.
    ready = tab.locator(':visible:not(:disabled, [aria-disabled="true" i], [aria-disabled="true" i] *)')
    try:
        await controls.and_(ready).first.click(timeout=600)
    except Exception:  # noqa: BLE001 - covered by something: the keys may do it
        pass


async def _hold(tab, key: str, ms: int) -> None:
    """A debugger pause can interrupt down itself, after the page received the key."""
    try:
        await tab.keyboard.down(key)
        await tab.wait_for_timeout(ms)
    except (asyncio.CancelledError, Exception):
        try:
            await asyncio.wait_for(tab.keyboard.up(key), 3)
        except Exception:  # A closed or hung page must not mask the original interruption.
            pass
        raise
    await tab.keyboard.up(key)


async def moves(tab) -> bool:
    """Does the picture change, in full size and after the usual start keys? A title may stand still and wait for
    Enter, and small figures move unseen at the 32 x 32 dots of the browser test (FIVEFLO2 20261227)."""
    await _start(tab)
    changed = False
    for key in ("Enter", "Space", "ArrowRight"):
        # Later keys can still expose crashes even after we have seen movement.
        before = None if changed else await tab.screenshot()
        await _hold(tab, key, 250)
        if before is not None:
            changed = await tab.screenshot() != before
    if not changed and (size := tab.viewport_size):                       # a game for the mouse
        before = await tab.screenshot()
        await tab.mouse.click(size["width"] / 2, size["height"] / 2)
        await tab.wait_for_timeout(300)
        if await tab.screenshot() != before:
            return True
        box = await tab.evaluate("""() => {
            const r = [...document.querySelectorAll('canvas')]
                .filter(c => getComputedStyle(c).visibility === 'visible')
                .map(c => c.getBoundingClientRect())
                .filter(b => b.width > 100 && b.height > 0 && b.right > 0 && b.bottom > 0 &&
                             b.left < innerWidth && b.top < innerHeight)
                .sort((a, b) => b.width * b.height - a.width * a.height)[0];
            return r && [r.left, r.top, r.width, r.height];
        }""")
        if not box:
            return False
        # A later click can clear a selection. Check each square, keeping the
        # longer pause at the end of the row for delayed responses.
        columns = (1, 3, 7, 11)
        for y in (15, 13, 11, 9, 5, 1):
            for x in columns:
                await tab.mouse.click(box[0] + box[2] * x / 16, box[1] + box[3] * y / 16)
                await tab.wait_for_timeout(120 if x == columns[-1] else 30)
                if await tab.screenshot() != before:
                    return True
    return changed


# Where the live game holds numbers that are none, with what stands beside them: the cause is seldom at the line that draws.
BROKEN = """names => { const out = [], seen = new Set(); let steps = 0;
  const near = fields => fields.filter(([, v]) => v === undefined || ["number", "string", "boolean"].includes(typeof v)).slice(0, 12).map(([k, v]) => k + ": " + (typeof v === "string" ? JSON.stringify(v.slice(0, 20)) : typeof v === "number" && !Number.isInteger(v) && v === v ? v.toFixed(2) : v)).join(", ");
  const walk = (o, path, deep) => { if (!o || typeof o !== "object" || seen.has(o) || deep > 5 || ++steps > 20000 || out.length > 5 || o instanceof Node || ArrayBuffer.isView(o)) return; seen.add(o);
    // Skip accessors so an unused getter cannot mask the original page error.
    const keys = Object.keys(o), list = Array.isArray(o);
    const read = k => Object.getOwnPropertyDescriptor(o, k);
    if (keys.some(k => Number.isNaN(read(k)?.value))) {
      const fields = [];
      for (const k of keys) {
        const d = read(k);
        if (d && "value" in d) fields.push([k, d.value]);
      }
      out.push(path + " = {" + near(fields) + "}");
    }
    let n = 0;
    for (const k of keys) {
      if (list && ++n > 3) break;
      try { walk(read(k)?.value, list ? path + "[" + k + "]" : path + "." + k, deep + 1); } catch (e) {}
    }
  };
  for (const name of names) {
    try {
      const v = (0, eval)(name);
      if (Number.isNaN(v)) out.push(name + " = NaN"); else walk(v, name, 0);
    } catch (e) {}
  }
  return out.slice(0, 5); }"""


def changed(before: bytes, after: bytes | None) -> float:
    """The share of dots that differ clearly between two pictures."""
    import io
    from PIL import Image, ImageChops
    if not after:
        return 0.0
    a, b = (Image.open(io.BytesIO(x)).convert("RGB") for x in (before, after))
    if a.size != b.size:
        return 1.0
    count = ImageChops.difference(a, b).convert("L").point(lambda v: 255 * (v > 24)).histogram()[255]
    return count / (a.width * a.height)
