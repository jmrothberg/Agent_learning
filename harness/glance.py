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
import re
from pathlib import Path
from urllib.parse import unquote, urlparse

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
    once = r"if(window.__tg_twice&&__tg_twice('\2'))return __tg_back('\2',\2.apply(this,arguments));" if every else ""      # each function calls itself once more, so that what it returns is seen, too
    page = re.sub(r"(\bfunction\s+(" + (r"[\w$]+" if every else "proj(?:ect)?") + r")\s*\(([\w\s,$]*)\)\s*\{)", r"\1" + once + r"window.__tg_in&&__tg_in('\2','\3',arguments);", page, flags=re.I)
    head = re.search(r"<head[^>]*>|<html[^>]*>|<!doctype[^>]*>", page, re.I)
    at = head.end() if head else 0
    return f"{page[:at]}<script>{'window.__tg_all = true; ' * every}{script}</script>{page[at:]}"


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
            await tab.keyboard.down(key)
            await tab.wait_for_timeout(220)
            await tab.keyboard.up(key)
        if not browser._page_errors:
            report = await asyncio.wait_for(_faults(tab, page), 15)
            if any(x["kind"] == "number" or x["kind"] == "colour" and re.search("NaN|undefined", x["what"]) or x["kind"] == "view" and x.get("at") for x in report["quiet"]):
                report["values"] = await values(tab, path, page, swallowed=True)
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
        slices = extract_crash_source_slices(frames + errors, file_filter=path) if errors else []
    except (asyncio.TimeoutError, TimeoutError):
        slices, errors = [], ["The page hangs: a loop in the script never ends."]
        try:                                               # a big 3D world without a graphics card draws 2 pictures a second: slow is not dead (Minecraft 20261228)
            if await asyncio.wait_for(tab.evaluate("1"), 9) and not browser._page_errors:
                errors, alive = [], True
        except Exception:  # noqa: BLE001 - it answers nothing: a loop without an end
            pass
    except Exception as exc:  # noqa: BLE001
        errors, slices = ([f"The page cannot be opened: {exc}"[:200]] if "Timeout" in type(exc).__name__ else []), []
        if not errors:
            raise
    finally:
        path.write_text(page, encoding="utf-8")
    still = not alive and "requestAnimationFrame" in page and "<canvas" in page.lower() and not re.search(r"<input|<textarea", page, re.I)
    return {**report, "page_errors": errors, "errors": errors, "crash_source_slices": slices, "call_path": steps, "alive": alive and not errors, "frozen_canvas": still,
            "soft_warnings": ["The picture never moves, also not after Enter, Space and the arrow keys."] if still and not errors else []}


async def _faults(tab, page: str) -> dict:
    quiet = [x for x in await tab.evaluate("window.__quiet().found") if x["kind"] == "empty" or x["times"] >= 5]
    layout = await tab.evaluate("window.__tg_layout()")
    later = await tab.screenshot()
    shot = await tab.screenshot()
    out = {"shot": shot, "later": later, "quiet": quiet + await tab.evaluate("window.__tg_look()") + layout["faults"], "scene": layout["text"]}
    if space := await tab.evaluate("window.__tg_space()"):
        out["quiet"], out["scene"] = space["faults"] + out["quiet"], space["text"] + ("\n" + out["scene"] if out["scene"] else "")
    if any(x["kind"] == "bare" for x in out["quiet"]):
        out["scene"] = await _idle(tab, page) + out["scene"]
    for steep in (x for x in layout["faults"] if x.get("high") or x.get("dark")):         # the way of that number through the functions of the page
        path = Path(unquote(urlparse(tab.url).path))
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
                await tab.keyboard.press(key, delay=150)
        keys, rows, first = asyncio.ensure_future(play()), [], path.read_text(encoding="utf-8").partition("<script>")[0].count("\n") + 1      # first: the line of the listeners
        keys.add_done_callback(lambda task: task.cancelled() or task.exception())
        for frame in (await asyncio.wait_for(asyncio.shield(stop), 7))["callFrames"]:
            n = frame["location"]["lineNumber"] + 1
            if frame["location"]["scriptId"] not in mine or n > len(lines) or n == first:
                continue
            parts = []
            for row in (lines[n - 1], *reversed(lines[max(0, n - 5):n - 1])):           # the line itself first, then what made its values
                for found in PART.findall(re.sub(r"//.*|'[^']*'|\"[^\"]*\"", "", row)):
                    pieces = [found[:m.start()] for m in re.finditer(r"[.\[]", found)] + [found]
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
            if told:
                rows.append(f"  line {n} in {frame['functionName'] or 'the script'}(): " + "; ".join(sorted(told, key=lambda x: not re.search(r"= (undefined|NaN|null|-?Infinity)$|: NaN", x))[:14]))
            if len(rows) == 2:
                break
        return "\n".join(rows)
    except Exception:  # noqa: BLE001 - only a help for the repair
        return ""
    finally:
        for task in (keys,):
            if task:
                task.cancel()
        for step in ("Debugger.disable",):
            try:
                await asyncio.wait_for(cdp.send(step), 3)
                await asyncio.wait_for(cdp.detach(), 3)
            except Exception:  # noqa: BLE001
                pass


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


async def moves(tab) -> bool:
    """Does the picture change, in full size and after the usual start keys? A title may stand still and wait for
    Enter, and small figures move unseen at the 32 x 32 dots of the browser test (FIVEFLO2 20261227)."""
    for button in (await tab.query_selector_all("button, a[role=button], [onclick]"))[:12]:
        if await button.is_visible() and START.match((await button.inner_text()).strip()):
            try:
                await button.click(timeout=600)
            except Exception:  # noqa: BLE001 - covered by something: the keys may do it
                pass
            break
    changed = False
    for key in ("Enter", "Space", "ArrowRight"):
        before = await tab.screenshot()
        await tab.keyboard.down(key)
        await tab.wait_for_timeout(250)
        await tab.keyboard.up(key)
        changed = changed or await tab.screenshot() != before
    if not changed and (size := tab.viewport_size):                       # a game for the mouse
        before = await tab.screenshot()
        await tab.mouse.click(size["width"] / 2, size["height"] / 2)
        await tab.wait_for_timeout(300)
        changed = await tab.screenshot() != before
    return changed


# Where the live game holds numbers that are none, with what stands beside them: the cause is seldom at the line that draws.
BROKEN = """names => { const out = [], seen = new Set(); let steps = 0;
  const near = o => Object.entries(o).filter(([, v]) => v === undefined || ["number", "string", "boolean"].includes(typeof v)).slice(0, 12).map(([k, v]) => k + ": " + (typeof v === "string" ? JSON.stringify(v.slice(0, 20)) : typeof v === "number" && !Number.isInteger(v) && v === v ? v.toFixed(2) : v)).join(", ");
  const walk = (o, path, deep) => { if (!o || typeof o !== "object" || seen.has(o) || deep > 5 || ++steps > 20000 || out.length > 5 || o instanceof Node || ArrayBuffer.isView(o)) return; seen.add(o);
    const bad = Object.keys(o).filter(k => typeof o[k] === "number" && o[k] !== o[k]);
    if (bad.length) out.push(path + " = {" + near(o) + "}");
    let n = 0; for (const k of Object.keys(o)) { if (Array.isArray(o) && ++n > 3) break; try { walk(o[k], Array.isArray(o) ? path + "[" + k + "]" : path + "." + k, deep + 1); } catch (e) {} } };
  for (const name of names) { let v; try { v = (0, eval)(name); } catch (e) { continue; } if (typeof v === "number" && v !== v) out.push(name + " = NaN"); else walk(v, name, 0); }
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
