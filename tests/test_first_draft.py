"""AGENT_FIRST_DRAFT: the model repairs the end of a page that cannot start, and may enlarge one that runs."""
from __future__ import annotations

import asyncio
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "harness")]

import first_draft  # noqa: E402
import glance  # noqa: E402
from agent import GameAgent  # noqa: E402
from ollama_io import StreamResult  # noqa: E402

ROWS = [f"let v{i} = {i};" for i in range(60)]
GOOD = {"ok": True, "canvas": {"raf_ran": True}, "input_test": {"ran": True, "any_change": True}, "errors": [],
        "probes": [{"name": "starts", "ok": True}]}


def page(rows, end="</script></body></html>\n</html_file>"):
    return "<html_file>\n<!DOCTYPE html>\n<html><body><canvas></canvas><script>\n" + "\n".join(rows) + "\n" + end


class Backend:
    """Writes the given replies one after another and remembers what it was asked."""
    info = SimpleNamespace(name="mlx", model="fixture", endpoint="in-process", source="test", context_length=None)

    def __init__(self, *replies):
        self.replies, self.asked = list(replies), []

    async def is_vlm(self):
        return False

    async def stream_chat(self, messages, **kwargs):
        self.asked.append([dict(m) for m in messages])
        return StreamResult(self.replies.pop(0), 1, 0.1, False)


def agent_with(tmp_path, *replies, reports=()):
    agent = GameAgent(model="fixture", backend=Backend(*replies), out_path=tmp_path / "game.html", max_iters=1)
    agent._goal, agent._messages = "Draw boxes.", [{"role": "system", "content": "s"}, {"role": "user", "content": "Draw boxes."}]
    left, agent.tested, agent.said = list(reports), [], []

    async def load_and_test(path, **kwargs):
        agent.tested.append(Path(path).read_text())
        return left.pop(0)

    agent.browser = SimpleNamespace(load_and_test=load_and_test)
    trace = agent._trace
    agent._trace = lambda row: (agent.said.append(row), trace(row))
    return agent


def improve(agent, reply):
    before = [dict(m) for m in agent._messages]
    out = asyncio.run(first_draft.improve(agent, reply))
    assert agent._messages == before                       # the session never sees the extra turns
    return out


def test_off_by_default_and_never_for_boards(tmp_path, monkeypatch):
    monkeypatch.delenv("AGENT_FIRST_DRAFT", raising=False)
    agent = agent_with(tmp_path)
    broken = page([*ROWS, "let 5 = 5;"])
    assert improve(agent, broken) == broken and not agent._backend.asked
    monkeypatch.setenv("AGENT_FIRST_DRAFT", "grow")
    agent._simulator_mode = True
    assert first_draft.mode(agent) == ""
    agent._simulator_mode, agent._backend.info = False, SimpleNamespace(name="anthropic")
    assert first_draft.mode(agent) == ""


def edit(old, new):
    return f"{old}\n=======\n{new}\n>>>>>>> REPLACE\n</patch>"


def test_a_finished_page_with_a_syntax_error_gets_small_edits(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_FIRST_DRAFT", "mend")
    agent = agent_with(tmp_path, edit("let a = b ? 1 : ;", "let a = 1;"), edit("let c = [2:3];", "let c = [2, 3];"), reports=[GOOD])
    first = page([*ROWS[:40], "let a = b ? 1 : ;", *ROWS[40:], "let c = [2:3];"]) + "\n<notes>n</notes>"
    out = improve(agent, first)
    asked = [a[-2]["content"] for a in agent._backend.asked]
    assert "Unexpected token ';'" in asked[0] and "  > 43: let a = b ? 1 : ;" in asked[0] and "let c = [2:3];" in asked[1]
    assert out == first.replace("b ? 1 : ;", "1;").replace("[2:3]", "[2, 3]") and len(agent.tested) == 1


def test_a_page_that_stops_in_the_middle_is_finished(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_FIRST_DRAFT", "mend")
    agent = agent_with(tmp_path, "\n</script></body></html>\n</html_file>")
    out = improve(agent, page([*ROWS, "let half = (1 +"], end=""))
    assert "let v59" in out and "half" not in out and first_draft.page_of(out)[2]


def test_a_cut_page_goes_back_further_each_time_and_edits_that_do_not_help_are_dropped(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_FIRST_DRAFT", "mend")
    agent = agent_with(tmp_path, "\nlet w1 = 1;", "\nlet w2 = 1;", "\nlet w3 = 1;", reports=[])
    improve(agent, page([*ROWS, "let half = (1 +"], end=""))
    kept = [int(re.findall(r"let v(\d+)", a[-1]["content"])[-1]) for a in agent._backend.asked]
    assert kept == [59, 53, 23]
    broken = page([*ROWS, "let 5 = 5;"])
    agent = agent_with(tmp_path, *[edit("let v3 = 3;", "let 3 = 3;")] * 3, reports=[dead("SyntaxError"), {}])
    agent._backend.replies += [edit("let v3 = 3;", "let v3 = 33;")] * 2
    assert improve(agent, broken) == broken                    # an error further up is no progress


def test_glance_samples_both_sides_of_the_visual_check(tmp_path):
    from unittest.mock import AsyncMock

    tab = AsyncMock()
    tab.screenshot.return_value = b"flash"

    async def observe(script):
        if script == "window.__tg_look()":
            tab.screenshot.return_value = b"settled"
            return []
        if script == "window.__tg_layout()":
            return {"faults": [], "text": ""}
        return []

    tab.evaluate.side_effect = observe
    report = asyncio.run(glance._faults(tab, tmp_path / "preview.html", ""))
    assert (report["shot"], report["later"]) == (b"flash", b"settled")
    assert tab.screenshot.await_count == 2


@pytest.mark.parametrize("navigated", [True, False])
@pytest.mark.parametrize("detail", [{"high": 1000}, {"dark": ["hud"]}])
def test_glance_only_instruments_its_own_preview(tmp_path, monkeypatch, navigated, detail):
    from unittest.mock import AsyncMock

    preview = tmp_path / "preview #1.html"
    other = tmp_path / "other.html"
    other.write_bytes(b"unrelated document")
    page = "<html><body>preview</body></html>"
    fault = {"kind": "bare" if "dark" in detail else "far", "what": "observed", **detail}
    tab = AsyncMock()
    tab.url = (other if navigated else preview).as_uri() + "?mode=test#section"
    tab.evaluate.side_effect = [[], {"faults": [fault], "text": ""}, [], None, "trace"]
    browser = SimpleNamespace(_page=tab, _page_errors=[], _error_stacks=[])
    monkeypatch.setattr(glance, "moves", AsyncMock(return_value=True))
    monkeypatch.setattr(glance, "_idle", AsyncMock(return_value=""))

    report = asyncio.run(glance.glance(browser, preview, page))

    assert other.read_bytes() == b"unrelated document"
    assert preview.read_text(encoding="utf-8") == page
    assert tab.reload.await_count == (0 if navigated else 1)
    assert ("trace" in report["quiet"][0]["what"]) == (not navigated)


@pytest.mark.parametrize("every", [False, True])
def test_tracing_preserves_constructor_calls(every):
    from tools import LiveBrowser
    page = """<html><script>
window.targets = [];
function Project(x) { targets.push(new.target?.name); this.x = x; }
class Camera extends Project {}
function draw() { new Project(1); new Camera(2); requestAnimationFrame(draw); }
draw();
</script></html>"""

    async def look():
        browser = LiveBrowser(headless=True)
        await browser.start()
        try:
            tab = browser._page
            await tab.set_content(glance.listening(page, every=every))
            await tab.evaluate("window.__tg_layout()")
            return await tab.evaluate("targets")
        finally:
            await browser.close()

    targets = asyncio.run(look())
    assert len(targets) > 2
    assert targets == ["Project", "Camera"] * (len(targets) // 2)


@pytest.mark.parametrize("every", [False, True])
def test_trace_skips_getters_and_keeps_plain_fields(every):
    from tools import LiveBrowser
    page = """<html><script>
window.reads = 0;
const point = {get world() { reads++; }, x: 5};
const result = {get hidden() { reads++; throw Error('unused getter'); }, sx: 7, vis: false};
function project(p) { return result; }
function draw() {
  for (let i = 0; i < 6; i++) if (project(point) !== result) throw Error('changed result');
  requestAnimationFrame(draw);
}
draw();
</script></html>"""

    async def look():
        browser = LiveBrowser(headless=True)
        await browser.start()
        try:
            tab = browser._page
            await tab.set_content(glance.listening(page, every=every))
            layout = await tab.evaluate("window.__tg_layout()")
            detail = await tab.evaluate("window.__tg_ran([])") if every else layout["text"]
            assert not browser._page_errors
            assert await tab.evaluate("reads") == 0
            assert "p.x 5..5" in detail
            assert ("always had vis = false" if every else "gave back sx 7..7") in detail
        finally:
            await browser.close()

    asyncio.run(look())


def test_unused_getter_cannot_mask_the_original_crash(tmp_path):
    from tools import LiveBrowser
    page = """<html><script>
const state = {get unused() { throw Error("diagnostic read"); }, x: 2, y: NaN};
throw Error("real crash");
</script></html>"""

    async def look():
        browser = LiveBrowser(headless=True)
        await browser.start()
        try:
            return await glance.glance(browser, tmp_path / "p.html", page)
        finally:
            await browser.close()

    report = asyncio.run(look())
    assert "real crash" in report["page_errors"][0]
    assert report["broken_values"] == ["state = {x: 2, y: NaN}"]


def test_nested_projections_keep_their_own_return_values():
    from tools import LiveBrowser
    page = """<html><body><canvas width="800" height="600"></canvas><script>
const ctx = document.querySelector('canvas').getContext('2d');
function proj(z) {
  if (z === 60) throw Error('outside');
  return {u: z};
}
function project(x) {
  try { return {sy: 100 + proj(x).u / 10}; }
  catch (e) { return {sy: 110}; }
}
function drawRoad() {
  for (let i = 0; i <= 60; i++) ctx.fillRect(i, project(i).sy, 1, 1);
  requestAnimationFrame(drawRoad);
}
drawRoad();
</script></body></html>"""

    async def look():
        browser = LiveBrowser(headless=True)
        await browser.start()
        try:
            tab = browser._page
            await tab.set_content(glance.listening(page))
            return await tab.evaluate("window.__tg_layout()")
        finally:
            await browser.close()

    report = asyncio.run(look())
    lines = report["text"].splitlines()
    assert "project() got in this frame from drawRoad(), 61 calls: x 0..60; and gave back sy 100..110" in lines
    assert "proj() got in this frame from drawRoad(), 61 calls: z 0..60; and gave back u 0..59" in lines
    assert any("drawRoad() asks project() for 61 points" in fault["what"] for fault in report["faults"])


def test_a_road_that_climbs_into_the_sky_and_a_fight_lost_at_once_are_told(tmp_path):
    from tools import LiveBrowser
    road = ("<!DOCTYPE html><html><body><canvas width=640 height=400></canvas><script>const c = document.querySelector('canvas').getContext('2d'); let t = 0;\n"
            "function project(x, y, z) { return [320 + x * 300 / z, 200 - y * 300 / z]; }\n"
            "function hill(n, h) { return h; }\n"
            "function road() { c.beginPath(); for (let i = 1; i < 60; i++) c.lineTo(...project(5, HEIGHT, i * 10)); c.stroke(); }\n"
            "function f() { t++; c.fillStyle = '#285'; c.fillRect(0, 0, 640, 400); road(); c.fillStyle = '#fff'; c.fillRect(t % 600, 300, 30, 20); requestAnimationFrame(f); } f();</script></body></html>")
    left = road.replace("i * 10)", "t * 5 + i * 10)").replace("HEIGHT", "2")
    lost = road.replace("<script>", "<div>GAME OVER</div><div>BALLS 0</div><script>").replace("HEIGHT", "2")

    async def look():
        browser = LiveBrowser()
        await browser.start()
        try:
            return [await glance.glance(browser, tmp_path / "p.html", x) for x in (road.replace("HEIGHT", "hill(i, i * i * 30)"), road.replace("HEIGHT", "2"), lost, left)]
        finally:
            await browser.close() if hasattr(browser, "close") else None
    steep, flat, dead, behind = asyncio.run(look())
    assert any("so steep a world" in x["what"] for x in steep["quiet"]) and not any("steep" in x["what"] for x in flat["quiet"]), steep["quiet"]
    assert any("hill(): n 1..59, h 30..104430; called from road" in x["what"] for x in steep["quiet"]) and any("does not take the way of the player off z" in x["what"] for x in behind["quiet"]), behind["quiet"]
    assert "project() got in this frame from road(), 59 calls: x 5..5, y 2..2, z 10..590" in flat["scene"], flat["scene"]
    assert [x["kind"] for x in dead["quiet"] if x["kind"] == "over"] == ["over"] and not any(x["kind"] == "over" for x in flat["quiet"])


@pytest.mark.parametrize("check,kind", [("layout", "far"), ("look", "over")])
@pytest.mark.parametrize("stall", [3, 4])
def test_timed_out_frame_discards_old_and_partial_observations(check, kind, stall):
    from tools import LiveBrowser

    html = """<!doctype html><html><body><canvas width="900" height="600"></canvas><script>
const ctx = document.querySelector("canvas").getContext("2d");
function project(z, y) { return z; }
function draw() {
  project(30, 500);
  ctx.fillText("Lives 3", 10, 25);
  ctx.fillText("Game Over", 10, 60);
}
</script></body></html>"""

    async def run():
        browser = LiveBrowser(headless=True)
        await browser.start()
        try:
            tab = browser._page
            await tab.set_content(glance.listening(html))
            # Hold the opening or closing callback of the second observation.
            return await tab.evaluate("""async ([check, stall]) => {
              const raf = requestAnimationFrame.bind(window);
              let calls = 0, pending = false;
              window.requestAnimationFrame = callback => {
                if (++calls === stall) { pending = true; return 0; }
                return raf(t => { callback(t); draw(); });
              };
              window.cancelAnimationFrame = id => { if (id === 0) pending = false; };
              const result = await window["__tg_" + check]();
              return [calls, pending, (result.faults || result).map(f => f.kind)];
            }""", [check, stall])
        finally:
            await browser.close()

    calls, pending, faults = asyncio.run(run())
    assert calls == stall and not pending
    assert kind not in faults


def test_layout_does_not_reuse_geometry_for_unobserved_frames():
    from tools import LiveBrowser

    # putImageData paints pixels without giving the layout listener any boxes.
    html = """<!DOCTYPE html><html><body><canvas id="c" width="500" height="300"></canvas><script>
const ctx = document.querySelector("canvas").getContext("2d"), pixels = ctx.createImageData(500, 300);
function project(z) { return z; }
function drawRoad(step, mode) {
  for (let i = 0; i < 24; i++) project(100 + i + step);
  if (mode === "pixels") ctx.putImageData(pixels, 0, 0);
  else ctx.fillRect(20, 30, 32, 20);
}
function drawHero() { ctx.fillRect(590, 20, 20, 20); }
async function sample(first, second) {
  let id, step = 0;
  function draw() {
    const mode = step ? second : first;
    drawRoad(step++, mode);
    if (mode !== "pixels") drawHero();
    id = requestAnimationFrame(draw);
  }
  const result = window.__tg_layout();
  id = requestAnimationFrame(draw);
  try { return await result; } finally { cancelAnimationFrame(id); }
}
</script></body></html>"""

    async def check():
        browser = LiveBrowser(headless=True)
        await browser.start()
        try:
            tab = browser._page
            await tab.set_content(glance.listening(html))
            for pair in (["pixels", "pixels"], ["shapes", "shapes"], ["shapes", "pixels"], ["pixels", "shapes"]):
                report = await tab.evaluate("([a, b]) => sample(a, b)", pair)
                assert "24 calls" in report["text"]
                kinds = {x["kind"] for x in report["faults"]} & {"off", "far"}
                assert kinds == ({"off", "far"} if "pixels" not in pair else set()), pair
        finally:
            await browser.close()

    asyncio.run(check())


def test_a_repair_that_loses_the_road_is_seen():
    before = "canvas 960 wide, 600 high; x grows to the right, y grows down\ndrawRoad: x -618..1578 y 250..632 (partly off the canvas)\ndrawCar: x 424..536 y 526..600"
    assert glance.gone(before, before.replace("y 250..632", "y 280..300")) == "drawRoad" and not glance.gone(before, before.replace("y 250..632", "y 300..600"))
    assert not glance.gone(before, "") and not glance.gone(None, before)


def test_a_road_that_comes_out_above_the_horizon_is_told_with_what_the_projection_gave_back(tmp_path):
    from tools import LiveBrowser
    page = """<!DOCTYPE html><html><body><canvas id="c" width="960" height="600"></canvas><script>
const c = document.getElementById("c"), g = c.getContext("2d"); let t = 0;
function project(z, camY) { const s = 300 / z; return { sx: 480, sy: 230 SIGN s * camY, sw: s * 400 }; }
function drawRoad() { for (let i = 1; i < 90; i++) { const a = project(i * 40, 60), b = project(i * 40 + 40, 60); g.fillStyle = i & 1 ? "#666" : "#777"; g.beginPath(); g.moveTo(a.sx - a.sw, a.sy); g.lineTo(a.sx + a.sw, a.sy); g.lineTo(b.sx + b.sw, b.sy); g.lineTo(b.sx - b.sw, b.sy); g.fill(); } }
function drawCar() { g.fillStyle = "#d22"; g.fillRect(440 + t % 5, 500, 80, 50); }
function frame() { t++; g.fillStyle = "#024"; g.fillRect(0, 0, 960, 600); drawRoad(); drawCar(); requestAnimationFrame(frame); }
frame();
</script></body></html>"""

    async def look():
        browser = LiveBrowser()
        await browser.start()
        try:
            return [await glance.glance(browser, tmp_path / "p.html", page.replace("SIGN", x)) for x in "-+"]
        finally:
            await browser.close() if hasattr(browser, "close") else None
    wrong, right = asyncio.run(look())
    said = [x["what"] for x in wrong["quiet"] if x["kind"] == "far"]
    assert said and "drawRoad() asks project() for 178 points" in said[0] and "above the horizon" in said[0], wrong["quiet"]
    assert "gave back" in right["scene"] and not [x for x in right["quiet"] if x["kind"] == "far"], right["quiet"]


def test_scalar_lives_probe_preserves_control_flow_and_results():
    from tools import LiveBrowser

    async def check():
        browser = LiveBrowser(headless=True)
        await browser.start()
        try:
            tab = browser._page
            for statement, expected in [
                ("false && lives--;", [3, None, False]),
                ("value = lives--;", [2, 3, True]),
                ("const left = lives -= 2; value = left;", [1, 1, True]),
                ("value = 1\nlives--;", [2, 1, True]),
            ]:
                await tab.goto("about:blank")
                await tab.set_content(glance.listening("<html></html>"))
                code = f"""() => {{
                  let lives = 3, value = null;
                  {statement}
                  return [lives, value, !!window.__tg_hurts(0)];
                }}"""
                assert await tab.evaluate(glance.watched(code)) == expected, statement
        finally:
            await browser.close()

    asyncio.run(check())


def test_damage_clock_includes_the_world_check(tmp_path, monkeypatch):
    from tools import LiveBrowser
    # Use the same clock for the player position, the hit and the browser samples.
    html = """<html><script>
const player = {x: 0, y: 0, lives: 3};
performance.now = () => player.x;
onkeyup = () => { player.x = 0; };
function update(ms) {
  player.x += ms;
  if (player.x === HIT) player.lives--;
}
// THREE.js world check runs before the first poll.
</script></html>"""

    async def look():
        browser = LiveBrowser()
        await browser.start()
        tab = browser._page

        async def advance(ms):
            await tab.wait_for_load_state()
            await tab.evaluate("ms => update(ms)", ms)

        monkeypatch.setattr(tab, "wait_for_timeout", advance)
        try:
            hit = await glance._early(tab, tmp_path / "p.html", html.replace("HIT", "4000"), True)
            calm = await glance._early(tab, tmp_path / "p.html", html.replace("HIT", "4400"), True)
            return hit, calm, await tab.evaluate("performance.now()")
        finally:
            await browser.close()

    hit, calm, elapsed = asyncio.run(look())
    assert "1.2 s: player: x 1200" in hit[0]["what"]
    assert "4.0 s: player: x 4000" in hit[0]["what"]
    assert not calm and elapsed == 4000


def test_one_who_only_stands_there_loses_no_life_at_once(tmp_path):
    from tools import LiveBrowser
    page = """<!DOCTYPE html><html><body><canvas id="c" width="900" height="600"></canvas><script>
const c = document.getElementById("c"), g = c.getContext("2d"), G = {lives: 3, t: 0, enemy: 460};
function loseLife() {
  G.lives--;
}
function update() { G.enemy -= SPEED; if (Math.abs(G.enemy - 100) < 20) { G.enemy = 900; loseLife(); } }
function frame() { G.t++; update(); g.fillStyle = "#235"; g.fillRect(0, 0, 900, 600); g.fillStyle = "#fc4"; g.fillRect(100, 400, 40, 60); g.fillRect(G.enemy, 420, 40, 40); requestAnimationFrame(frame); }
frame();
</script></body></html>"""

    async def look():
        browser = LiveBrowser()
        await browser.start()
        try:
            return [await glance.glance(browser, tmp_path / "p.html", page.replace("SPEED", x)) for x in ("4", "0.1")]
        finally:
            await browser.close() if hasattr(browser, "close") else None
    soon, calm = ([x for x in r["quiet"] if x["kind"] == "early"] for r in asyncio.run(look()))
    assert soon and soon[0]["at"][:3] == [4, 6, 7] and "G.lives went down" in soon[0]["what"] and not calm, soon
    note = first_draft.unseen(page, soon)
    assert "line 4: G.lives--;" in note and "called from line 6" in note


def test_a_figure_painted_beside_its_own_picture_is_named(tmp_path):
    from tools import LiveBrowser
    page = """<!DOCTYPE html><html><body><canvas id="c" width="900" height="600"></canvas><script>
const c = document.getElementById("c"), g = c.getContext("2d"), s = document.createElement("canvas"); s.width = 80; s.height = 120;
const p = s.getContext("2d"); MOVE
p.fillStyle = "#e33"; p.fillRect(-15, -80, 30, 50); p.beginPath(); p.arc(0, -95, 14, 0, 7); p.fill(); p.fillRect(-12, -30, 8, 30); p.fillRect(4, -30, 8, 30);
let t = 0;
function frame() { t++; g.fillStyle = "#235"; g.fillRect(0, 0, 900, 600); g.fillStyle = "#484"; g.fillRect(0, 500, 900, 100); g.drawImage(s, 200 + t % 9, 385); requestAnimationFrame(frame); }
frame();
</script></body></html>"""

    async def look():
        browser = LiveBrowser()
        await browser.start()
        try:
            return [await glance.glance(browser, tmp_path / "p.html", page.replace("MOVE", x)) for x in ("", "p.translate(40, 115);")]
        finally:
            await browser.close() if hasattr(browser, "close") else None
    wrong, right = ([x for x in r["quiet"] if x["kind"] in ("beside", "empty")] for r in asyncio.run(look()))
    assert [x["kind"] for x in wrong] == ["beside"] and "80 x 120 dots" in wrong[0]["what"] and "y -109..0" in wrong[0]["what"] and not right, (wrong, right)
    assert "translate()" in first_draft.unseen(page, wrong)


def test_runtime_repair_preserves_validation_and_uses_reported_frames():
    text = '<script>\nconst c = 640, d = 618;\nif (!(c <= d)) throw new Error("playfield overlaps");\n</script>\n'
    report = {"page_errors": ["UNCAUGHT: playfield overlaps"], "values": "line 3: c = 640; d = 618"}
    note = first_draft.what_is_wrong(text, report)
    assert report["values"] in note and "Keep validation" in note
    assert "Take the check out" not in note and "check that you wrote yourself" not in note

    # An error message can also occur in comments or dead code.
    text = """<script>
    // throw new Error("bad index 7")
    function unused() { throw new Error("bad index 7"); }
    function check(i) {
        if (i >= 4) throw new RangeError("bad index " + i);
    }
    check(7);
    </script>"""
    note = first_draft.what_is_wrong(text, {"page_errors": ["UNCAUGHT: bad index 7"], "call_path": [5, 7]})
    assert "line 5: if (i >= 4)" in note and "called from line 7: check(7)" in note
    assert "Keep validation" in note and "Take the check out" not in note
    assert "// throw" not in note and "unused()" not in note


def test_a_repair_in_circles_is_one_failed_try(tmp_path, monkeypatch):
    agent = agent_with(tmp_path, "x")

    async def stream(*a, **k):
        agent._last_stream_stalled = True
        return "x"
    agent._stream = stream
    asyncio.run(first_draft._ask(agent, prefill="", stage="fix"))
    assert not first_draft._stop(agent)
    # a page that ran and crashes when the picture is taken goes back to the repairs
    monkeypatch.setenv("AGENT_FIRST_DRAFT", "mend")
    agent, given = agent_with(tmp_path, "x"), []
    agent.browser._page = object()

    async def yes(*_): return True
    async def dead(*_): return {**GOOD, "page_errors": ["UNCAUGHT: late"], "shot": b"x"}
    async def revived(_agent, reply, seen=None): given.append(seen); return "mended"
    agent._detect_vlm = yes
    monkeypatch.setattr(first_draft, "_look", dead)
    monkeypatch.setattr(first_draft, "_revived", revived)
    assert asyncio.run(first_draft.eyes(agent, page(ROWS))) == "mended" and given[0]["page_errors"] == ["UNCAUGHT: late"]


def test_a_stretched_canvas_is_told(tmp_path):
    from tools import LiveBrowser
    html = "<html><body><canvas width=400 height=600 style='width:900px;height:600px;FIT'></canvas><script>const x = document.querySelector('canvas').getContext('2d'); let t = 0; function f() { t++; x.fillStyle = '#258'; x.fillRect(0, 0, 400, 600); x.fillStyle = '#fff'; x.fillRect(t % 380, 300, 30, 30); requestAnimationFrame(f); } f();</script></body></html>"

    async def look():
        browser = LiveBrowser()
        await browser.start()
        try:
            return [[x["what"] for x in (await glance.glance(browser, tmp_path / "p.html", html.replace("FIT", fit)))["quiet"] if x["kind"] == "wide"] for fit in ("", "object-fit:contain")]
        finally:
            await browser.close() if hasattr(browser, "close") else None
    bent, whole = asyncio.run(look())
    assert "400 x 600" in bent[0] and "pulled wide" in bent[0] and not whole


def test_a_giant_car_a_black_world_and_a_bar_above_the_window_are_told(tmp_path):
    from tools import LiveBrowser
    base = ("<html><body style='margin:0;STYLE'>TOP<canvas width=960 height=600 style='CSS'></canvas><script>const c = document.querySelector('canvas').getContext('2d'); let t = 0;"
            "function road() { c.fillStyle = '#583'; c.fillRect(0, 0, 960, 600); c.fillStyle = '#777'; c.fillRect(300, 200, 400, 400); }"
            "function drawPlayer() { c.fillStyle = '#d22'; c.fillRect(CAR); } function drawHud() { c.fillStyle = '#fff'; c.font = '20px Arial'; c.fillText('SCORE ' + t, 30, 40); }"
            "function f() { t++; c.fillStyle = '#000'; c.fillRect(0, 0, 960, 600); WORLD drawHud(); requestAnimationFrame(f); } f();</script></body></html>")
    def fill(style="", top="", css="width:1200px;height:750px", car="430 + t % 9, 450, 100, 80", world="road(); drawPlayer();"):
        return base.replace("STYLE", style).replace("TOP", top).replace("CSS", css).replace("CAR", car).replace("WORLD", world)
    column = "height:100vh;display:flex;flex-direction:column;align-items:center;justify-content:center"
    pages = [fill(), fill(car="200 + t % 9, 170, 560, 400"), fill(world=""), fill(column, "<div style='height:70px;flex:none'><p>Score 10</p></div>", "flex:none;width:1264px;height:790px")]

    async def look():
        browser = LiveBrowser()
        await browser.start()
        try:
            return [[(x["kind"], x["what"]) for x in (await glance.glance(browser, tmp_path / "p.html", x))["quiet"]] for x in pages]
        finally:
            await browser.close() if hasattr(browser, "close") else None

    async def one(text):
        browser = LiveBrowser()
        await browser.start()
        try:
            return " ".join(x["what"] for x in (await glance.glance(browser, tmp_path / "q.html", text))["quiet"])
        finally:
            await browser.close() if hasattr(browser, "close") else None
    low = asyncio.run(one(fill(car="430, 970 + t % 3, 40, 60")))
    assert "the player's own figure is outside the picture: drawPlayer" in low and "960 x 600" in low, low
    fine, giant, black, high = asyncio.run(look())
    assert not fine and [k for k, _ in giant] == ["big"] and "drawPlayer paints" in giant[0][1], (fine, giant)
    assert any(k == "bare" and "only signs and numbers" in w for k, w in black), black
    assert any(k == "window" for k, w in high), high
    # who should have painted, and that it never could
    blind = "const seen = { vis: false }; function look(x, z) { seen.vis = seen.vis && z > 1; return seen; } function wall(x, z) { if (!look(x, z).vis) return false; c.fillRect(x, 9, 9, 9); return true; }"
    black = asyncio.run(one(fill(world="for (let i = 0; i < 9; i++) wall(i * 50, 20);").replace("function road", blind + " function road")))
    assert "wall(): x 0..400, z 20..20; called from f; ALWAYS returned false" in black and "always had vis = false" in black, black


def test_a_page_that_lacks_only_its_last_tag_is_closed_without_the_model(tmp_path):
    agent = agent_with(tmp_path, "x")
    page = "<html_file>\n<!DOCTYPE html>\n<html><body><canvas></canvas><script>\nlet a = 1;\n</script>\n</body>"
    done = asyncio.run(first_draft.mend(agent, page))
    assert first_draft.page_of(done)[2] and done.startswith(page) and "</html>" in done


def test_a_missing_bracket_is_told_as_such():
    note = first_draft.unreadable("a\nb\n", "JavaScript syntax error at HTML line 3: Unexpected end of input")
    assert "is not closed" in note and "2: b" in note


EDIT = "let v5 = 5;\n=======\nlet v5 = 5;\nlet boss = 1;\n>>>>>>> REPLACE\n</patch>"


@pytest.mark.parametrize("after, kept", [
    (GOOD, True),
    ({**GOOD, "errors": ["boss is not defined"]}, False),
    ({**GOOD, "probes": [{"name": "starts", "ok": False}]}, False),
    ({**GOOD, "input_test": {"ran": True, "any_change": False}}, False),
    ({**GOOD, "frozen_canvas": True}, True),                # a title screen that stands still
    ({**GOOD, "frozen_canvas": True, "input_test": {}}, False),
    ({**GOOD, "errors": ["Failed to load resource: boss.png"]}, True),
    ({}, False),
])
def test_a_larger_page_counts_only_if_the_browser_finds_nothing_worse(tmp_path, monkeypatch, after, kept):
    monkeypatch.setenv("AGENT_FIRST_DRAFT", "grow")
    agent = agent_with(tmp_path, EDIT, reports=[GOOD, after])
    first = page(ROWS) + '\n<probes>[{"name": "starts", "expr": "true"}]</probes>'
    out = improve(agent, first)
    assert ("let boss = 1;" in out) is kept and out.endswith("</probes>") and len(agent.tested) == 2
    if not kept:
        assert out == first
    assert agent.said[-1]["kind"] == "first_draft_grow" and agent.said[-1]["kept"] is kept


def test_no_larger_page_from_edits_that_do_not_fit(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_FIRST_DRAFT", "grow")
    agent = agent_with(tmp_path, "let nowhere = 0;\n=======\nx\n>>>>>>> REPLACE\n</patch>", reports=[GOOD])
    assert improve(agent, page(ROWS)) == page(ROWS) and len(agent.tested) == 1
    agent = agent_with(tmp_path, EDIT + "\n<patch>\n<<<<<<< SEARCH\nlet nowhere = 0;\n=======\nx\n>>>>>>> REPLACE\n</patch>", reports=[GOOD])
    assert improve(agent, page(ROWS)) == page(ROWS) and len(agent.tested) == 1        # one of two edits does not fit


def dead(error, line=10):
    return {"ok": False, "page_errors": [error], "errors": [error], "canvas": {"raf_ran": False}, "input_test": {"ran": True},
            "probes": [{"name": "starts", "ok": True}], "crash_source_slices": [{"line": line, "snippet": f"  > {line}: here"}]}


def full(old, new):
    """The cause first, then the whole edit."""
    return "it is read too early.\n<patch>\n<<<<<<< SEARCH\n" + edit(old, new)


LATE = "UNCAUGHT: Cannot access 'v7' before initialization"


@pytest.mark.parametrize("step, report", [(first_draft._revived, dead(LATE)), (first_draft.grow, GOOD)])
def test_feedback_during_preview_prevents_a_stale_edit(tmp_path, step, report):
    agent = agent_with(tmp_path, "no edit", "no edit", reports=[report])
    load = agent.browser.load_and_test

    async def preview(*args, **kwargs):
        asyncio.get_running_loop().call_soon(agent.add_user_feedback, "Change the controls")
        await asyncio.sleep(0)
        return await load(*args, **kwargs)

    agent.browser.load_and_test = preview
    first = page(ROWS)
    assert asyncio.run(step(agent, first)) == first
    assert len(agent.tested) == 1 and not agent._backend.asked
    assert agent._pending_feedback == ["Change the controls"]


@pytest.mark.parametrize("succeeds", [False, True])
def test_answer_during_repair_keeps_a_verified_fix_but_stops_retries(tmp_path, succeeds):
    first = page(ROWS)
    agent = agent_with(tmp_path, full("let v7 = 7;", "let v7 = 70;"), "no edit",
                       reports=[dead(LATE), GOOD if succeeds else dead(LATE)])
    stream = agent._backend.stream_chat

    async def reply(*args, **kwargs):
        agent.add_user_answer("Arrow keys")
        return await stream(*args, **kwargs)

    agent._backend.stream_chat = reply
    out = asyncio.run(first_draft._revived(agent, first))
    assert out == (first.replace("let v7 = 7;", "let v7 = 70;") if succeeds else first)
    assert len(agent.tested) == 2 and len(agent._backend.asked) == 1
    assert agent._pending_answer == "Arrow keys"


@pytest.mark.parametrize("how", ["mend", "grow"])
def test_a_page_that_dies_in_the_browser_gets_one_repair_and_then_the_rest(tmp_path, monkeypatch, how):
    monkeypatch.setenv("AGENT_FIRST_DRAFT", how)
    masked = {**GOOD, "soft_warnings": ["ENTITY-NOT-RENDERED [player]"]}         # could not be seen while it was dead
    agent = agent_with(tmp_path, full("let v7 = 7;", "let v7 = 70;"), EDIT, reports=[dead(LATE), masked, masked])
    first = page(ROWS) + "\n<notes>n</notes>"
    out = improve(agent, first)
    note = agent._backend.asked[0][-2]["content"]
    assert LATE in note and "At line 10:\n  > 10: here" in note and "Lines with v7:\n  10: let v7 = 7;" in note
    assert "let v7 = 70;" in out and out.endswith("<notes>n</notes>") and ("let boss = 1;" in out) is (how == "grow")
    assert len(agent.tested) == (3 if how == "grow" else 2)                      # the repaired page is not tested again


def test_the_second_repair_goes_on_from_the_first_if_another_error_shows(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_FIRST_DRAFT", "mend")
    agent = agent_with(tmp_path, full("let v7 = 7;", "let v7 = 70;"), full("let v9 = 9;", "let v9 = 90;"),
                       reports=[dead(LATE), dead("UNCAUGHT: v9.go is not a function"), GOOD])
    out = improve(agent, page(ROWS))
    assert "let v7 = 70;" in out and "let v9 = 90;" in out and "Lines with v9:" in agent._backend.asked[1][-2]["content"]
    assert "These edits are in your page now" in agent._backend.asked[1][-2]["content"] and "without success" not in agent._backend.asked[1][-2]["content"]


@pytest.mark.parametrize("after, asked", [
    ([dead(LATE), dead(LATE)], 2),                                               # nothing helped: two tries, then as it was
    ([{**GOOD, "errors": ["wave is not defined"]}, dead(LATE)], 2),              # it runs, with a new error
    ([{**GOOD, "probes": [{"name": "starts", "ok": False}]}, {}], 2),
])
def test_a_repair_that_does_not_help_changes_nothing(tmp_path, monkeypatch, after, asked):
    monkeypatch.setenv("AGENT_FIRST_DRAFT", "grow")
    agent = agent_with(tmp_path, edit("let v7 = 7;", "let v7 = 70;"), edit("let v7 = 7;", "let v7 = 71;"), reports=[dead(LATE), *after])
    assert improve(agent, page(ROWS)) == page(ROWS) and len(agent._backend.asked) == asked


def test_a_canvas_that_never_starts_is_repaired_and_a_living_one_is_left_alone(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_FIRST_DRAFT", "mend")
    still = {"ok": False, "canvas": {"raf_ran": False}, "input_test": {}, "soft_warnings": ["HEURISTIC: your animation loop is not running."]}
    agent = agent_with(tmp_path, full("let v7 = 7;", "loop();"), reports=[still, GOOD])
    assert "loop();" in improve(agent, page(ROWS)) and "animation loop" in agent._backend.asked[0][-2]["content"]
    agent = agent_with(tmp_path, reports=[GOOD])
    assert improve(agent, page(ROWS)) == page(ROWS) and not agent._backend.asked


def test_an_error_in_here_keeps_the_first_draft(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_FIRST_DRAFT", "grow")
    agent = agent_with(tmp_path, reports=[])               # the browser fails
    assert improve(agent, page(ROWS)) == page(ROWS)


def test_the_build_loop_saves_the_mended_page(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_FIRST_DRAFT", "mend")
    full = page([*ROWS[:50], "const c = document.querySelector('canvas').getContext('2d');", *["c.fillRect(1, 1, 9, 9);"] * 90, "let 5 = 5;"])
    opening = "<html_file>\n<!DOCTYPE html>\n<html"
    backend = Backend(full[len(opening):].replace("><body>", " lang=\"en\"><body>", 1), edit("let 5 = 5;", "c.fill();"))
    agent = GameAgent(model="fixture", backend=backend, out_path=tmp_path / "game.html", max_iters=1)

    async def until_written():
        async for event in agent.run("Draw boxes."):
            if event.kind == "code":
                return

    asyncio.run(asyncio.wait_for(until_written(), 60))
    saved = (tmp_path / "game.html").read_text()
    assert "c.fill();" in saved and "let 5 = 5" not in saved and len(backend.asked) == 2


def test_mend_leaves_full_playtest_to_build_loop(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_FIRST_DRAFT", "mend")
    monkeypatch.setenv("AGENT_EYES", "0")
    agent = agent_with(tmp_path)
    agent.browser._page = object()
    previews = []

    async def preview(browser, path, html):
        previews.append(html)
        return GOOD

    monkeypatch.setattr(glance, "glance", preview)
    reply = page(ROWS)
    assert improve(agent, reply) == reply
    assert len(previews) == 1 and not agent.tested and not agent._backend.asked


def test_mode_from_the_models_own_settings(monkeypatch):
    from types import SimpleNamespace

    import fast_qwen
    import first_draft
    agent = SimpleNamespace(_backend=SimpleNamespace(info=SimpleNamespace(model="/models/x")), _is_local_backend=lambda: True)
    monkeypatch.delenv("AGENT_FIRST_DRAFT", raising=False)
    monkeypatch.setattr(fast_qwen, "marker", lambda m: {"first_draft": "mend"} if m == "/models/x" else None)
    assert first_draft.mode(agent) == "mend"
    monkeypatch.setenv("AGENT_FIRST_DRAFT", "off")
    assert first_draft.mode(agent) == ""
    monkeypatch.delenv("AGENT_FIRST_DRAFT")
    agent._backend.info.model = "/models/other"
    assert first_draft.mode(agent) == ""


def test_a_bad_value_shows_its_line_and_the_clock_not_the_browsers_own_names():
    page = "const COMP = [1, 2];\nlet t = 0, last = performance.now();\nfunction loop(now){\n  ctx.drawImage(COMP[Math.floor(t*3)%2], 0, 0);\n  requestAnimationFrame(loop);\n}\n"
    report = {"page_errors": ["UNCAUGHT: Failed to execute 'drawImage' on 'CanvasRenderingContext2D': The provided value is not of type 'X'."],
              "crash_source_slices": [{"line": 4, "snippet": "  > 4:   ctx.drawImage(COMP[Math.floor(t*3)%2], 0, 0);"}]}
    note = first_draft.what_is_wrong(page, report)
    assert "At line 4" in note and "Where COMP gets its value" in note and "first dt is then negative" in note
    assert "Lines with drawImage" not in note and "Lines with value" not in note
    late = first_draft.what_is_wrong(page, {"page_errors": ["UNCAUGHT: Cannot access 'last' before initialization"]})
    assert "Lines with last" in late and "first dt" not in late and "order in which" in late


UNSEEN = {**GOOD, "quiet": [{"kind": "number", "what": "lineTo(NaN, NaN)", "at": [10, 12], "times": 900}],
          "broken_values": ["state.rocks[0] = {size: 3, r: NaN}"]}


@pytest.mark.parametrize("after", [GOOD, {**GOOD, "quiet": None}])
def test_unverified_repair_keeps_the_last_measured_improvement(tmp_path, after):
    initial = {**UNSEEN, "quiet": UNSEEN["quiet"] * 2}
    agent = agent_with(tmp_path, full("let v7 = 7;", "let v7 = 70;"), full("let v8 = 8;", "let v8 = 80;"),
                       reports=[initial, UNSEEN, after])
    original = page(ROWS)
    out = asyncio.run(first_draft._revived(agent, original))
    assert out == original.replace("let v7 = 7;", "let v7 = 70;")
    assert agent._first_draft_test[1] is UNSEEN
    assert len(agent._backend.asked) == 2
    event = [row for row in agent.said if row["kind"] == "first_draft_unseen"][-1]
    assert not event["kept"] and event["left"] is None and "unavailable" in event["reason"]


def test_unverified_picture_does_not_trigger_a_rewrite(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock

    agent = agent_with(tmp_path, full("let v7 = 7;", "let v7 = 70;"), "purple. CLAIM: TRUE", "none")
    agent.browser._page = object()
    agent._detect_vlm = AsyncMock(return_value=True)
    monkeypatch.setattr(first_draft, "_look", AsyncMock(side_effect=[{**GOOD, "shot": b"before", "quiet": []}, GOOD]))
    monkeypatch.setattr(glance, "skipped", AsyncMock(return_value=""))
    original = page(ROWS)
    assert asyncio.run(first_draft.eyes(agent, original)) == original
    event = next(row for row in agent.said if row["kind"] == "first_draft_eyes")
    assert not event["kept"] and "unavailable" in event["reason"]
    assert len(agent._backend.asked) == 2
    glance.skipped.assert_not_awaited()


def test_a_page_that_draws_nothing_is_told_where_and_which_value(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_FIRST_DRAFT", "mend")
    agent = agent_with(tmp_path, "size 3 is not in the list.\n<patch>\n<<<<<<< SEARCH\n" + edit("let v7 = 7;", "let v7 = 70;"), reports=[UNSEEN, {**GOOD, "quiet": []}])
    out = improve(agent, page(ROWS))
    assert "let v7 = 70;" in out
    note = agent._backend.asked[0][-2]["content"] if agent._backend.asked[0][-1]["role"] == "assistant" else agent._backend.asked[0][-1]["content"]
    assert "lineTo(NaN, NaN)" in note and "size: 3" in note and "called from line 12" in note
    assert agent.said[-1]["kind"] == "first_draft_unseen" and agent.said[-1]["kept"]


@pytest.mark.parametrize("after", [UNSEEN, {**GOOD, "quiet": [], "errors": ["wave is not defined"]}])
def test_a_repair_that_shows_no_more_or_breaks_something_is_not_kept(tmp_path, monkeypatch, after):
    monkeypatch.setenv("AGENT_FIRST_DRAFT", "mend")
    agent = agent_with(tmp_path, *["x.\n<patch>\n<<<<<<< SEARCH\n" + edit("let v7 = 7;", "let v7 = 70;")] * 2, reports=[UNSEEN, after, after])
    reply = page(ROWS)
    assert improve(agent, reply) == reply
    assert agent._first_draft_test[1] is UNSEEN


def test_quiet_js_finds_what_a_canvas_swallows_and_keeps_the_line_numbers(tmp_path):
    sync = pytest.importorskip("playwright.sync_api")
    page = ("<!DOCTYPE html>\n<html><head>\n<title>t</title></head><body><canvas id=c></canvas><script>\nconst x = c.getContext('2d');\n"
            "const s = document.createElement('canvas'); s.width = s.height = 16;\nx.fillStyle = '#59footer';\nx.fillRect(NaN, 0, 5, 5);\nx.drawImage(s, 0, 0);\n"
            "x.fillStyle = 'red'; x.fillRect(0, 0, 5, 5); x.fillStyle = x.createLinearGradient(0, 0, 1, 1);\n</script></body></html>")
    listening = glance.listening(page)
    assert listening.count("\n") == page.count("\n")
    file = tmp_path / "p.html"
    file.write_text(listening)
    with sync.sync_playwright() as p:
        try:
            browser = p.chromium.launch()
        except Exception:  # noqa: BLE001
            pytest.skip("no browser here")
        tab = browser.new_page()
        tab.goto(file.as_uri())
        found = {f["kind"]: f["at"][0] for f in tab.evaluate("window.__quiet().found")}
        browser.close()
    assert found == {"colour": 6, "number": 7, "empty": 8}


@pytest.mark.parametrize("moved", [True, False])
def test_extra_controls_can_crash_even_after_drawing(tmp_path, monkeypatch, moved):
    frozen = {**GOOD, "frozen_canvas": True, "input_test": {"ran": True, "any_change": False},
              "errors": ["earlier console error"], "page_errors": [], "soft_warnings": ["FROZEN-CANVAS: 32x32"]}
    agent = agent_with(tmp_path, reports=[frozen])
    agent.browser._page = object()
    agent.browser._page_errors = ["old exception"]
    error = "UNCAUGHT: input failed"

    async def try_controls(tab):
        agent.browser._page_errors.extend([error, error])
        return moved

    monkeypatch.setattr(glance, "moves", try_controls)
    report = asyncio.run(first_draft._play(agent, "<html></html>", 0, None))
    assert report["page_errors"] == [error]
    assert report["errors"] == ["earlier console error", error]
    assert not report["ok"] and report["frozen_canvas"]
    assert first_draft._fault(report) == error
    assert not first_draft._runs(report) and first_draft.worse(GOOD, report)


def test_debugger_releases_the_key_that_caused_the_crash(tmp_path):
    from tools import LiveBrowser

    path = tmp_path / "input.html"
    html = """<!doctype html><html><body><script>
window.eventsSeen = [];
addEventListener("keyup", e => eventsSeen.push("up"));
addEventListener("keydown", e => {
  eventsSeen.push(e.repeat ? "repeat" : "down");
  if (eventsSeen.length === 1) throw new Error("input failed");
});
</script></body></html>"""
    path.write_text(html, encoding="utf-8")

    async def replay():
        browser = LiveBrowser()
        await browser.start()
        try:
            tab = browser._page
            await tab.goto(path.as_uri())
            await glance.values(tab, path, html)
            await tab.keyboard.press("Enter")
            return await tab.evaluate("window.eventsSeen")
        finally:
            await browser.close()

    assert asyncio.run(replay()) == ["down", "up", "down", "up"]


def test_interrupted_play_releases_the_key_even_if_the_tab_closes(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock

    tab = AsyncMock()
    browser = SimpleNamespace(_page=tab, _page_errors=[], _error_stacks=[])
    monkeypatch.setattr(glance, "moves", AsyncMock(return_value=True))
    tab.wait_for_timeout.side_effect = [None, None, asyncio.CancelledError()]
    tab.keyboard.up.side_effect = RuntimeError("tab closed")
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(glance.glance(browser, tmp_path / "p.html", "<html></html>"))
    tab.keyboard.up.assert_awaited_once_with("Space")


def test_start_controls_in_the_short_browser_check():
    from tools import LiveBrowser

    async def look():
        browser = LiveBrowser(headless=True)
        await browser.start()
        tab = browser._page

        async def clicks(controls):
            await tab.set_content(f"""<body>{controls}<script>
                window.clicked = [];
                document.onclick = e => clicked.push(e.target.closest('[id]')?.id || 'other');
            </script>""")
            await glance._start(tab)
            return await tab.evaluate("clicked")

        try:
            assert await clicks('<button disabled>Continue</button><button id="new">New Game</button>') == ["new"]
            assert await clicks('<button>Help</button>' * 15 + '<button id="go"><b>Begin</b></button>') == ["go"]
            assert await clicks('<button hidden>Play</button><div id="go" onclick="">Start</div>') == ["go"]
            assert await clicks('<div aria-disabled="true"><button>Continue</button></div>'
                                '<button id="go" aria-label="Play">▶</button>') == ["go"]
            assert await clicks('<button disabled>Continue</button><button id="go" disabled>Start</button>'
                                '<script>setTimeout(() => go.disabled = false, 100)</script>') == ["go"]
            assert await clicks('<button id="help">Help</button>') == []
        finally:
            await browser.close()

    asyncio.run(look())


@pytest.mark.parametrize("frames", [2, 4, 6, 8], ids=["Enter", "Space", "ArrowRight", "center click"])
def test_motion_stops_extra_screenshots_but_keeps_all_keys(frames, monkeypatch):
    from unittest.mock import AsyncMock, call

    tab = AsyncMock()
    tab.viewport_size = {"width": 640, "height": 400}
    monkeypatch.setattr(glance, "_start", AsyncMock())
    tab.screenshot.side_effect = [b"still"] * (frames - 1) + [b"moved"]

    assert asyncio.run(glance.moves(tab))
    assert tab.screenshot.await_count == frames
    keys = [call("Enter"), call("Space"), call("ArrowRight")]
    assert tab.keyboard.down.await_args_list == tab.keyboard.up.await_args_list == keys
    assert tab.wait_for_timeout.await_args_list == [call(250)] * 3 + ([call(300)] if frames == 8 else [])
    assert tab.mouse.click.await_args_list == ([call(320, 200)] if frames == 8 else [])
    tab.evaluate.assert_not_awaited()


@pytest.mark.parametrize("extra", ["", "visibility:hidden", "position:absolute;left:2000px"])
def test_mouse_check_sees_a_selection_before_the_next_click_clears_it(extra):
    from tools import LiveBrowser

    async def look():
        browser = LiveBrowser(viewport=(800, 600), headless=True)
        await browser.start()
        try:
            tab = browser._page
            await tab.set_content("""<body style="margin:0;overflow:hidden"><canvas width=480 height=320></canvas>
                <script>
                const c = document.querySelector("canvas"), ctx = c.getContext("2d");
                c.onclick = e => {
                    ctx.clearRect(0, 0, c.width, c.height);
                    if (e.offsetX === 90 && e.offsetY === 300) ctx.fillRect(88, 298, 5, 5);
                };
                </script>""" + (f'<canvas style="{extra}" width=720 height=400></canvas>' if extra else ""))
            moved = await glance.moves(tab)
            return moved, await tab.evaluate("ctx.getImageData(90, 300, 1, 1).data[3]")
        finally:
            await browser.close()

    assert asyncio.run(look()) == (True, 255)


def test_small_figures_that_move_are_not_a_frozen_game(tmp_path, monkeypatch):
    """The usual look has 32 x 32 dots. A second one in full size finds what moves; a picture that stands still stays dead."""
    from unittest.mock import AsyncMock

    class Tab:
        viewport_size = None
        def __init__(self, *shots): self.shots, self.keyboard = list(shots), SimpleNamespace(down=self.wait, up=self.wait)
        async def wait(self, *_): pass
        wait_for_timeout = wait
        async def screenshot(self): return self.shots.pop(0) if len(self.shots) > 1 else self.shots[0]
        async def evaluate(self, *_): return []
    monkeypatch.setattr(glance, "_start", AsyncMock())
    frozen = {**GOOD, "frozen_canvas": True, "input_test": {"ran": True, "any_change": False}, "soft_warnings": ["FROZEN-CANVAS: 32x32", "other"]}
    for shots, runs in ((("a", "b"), True), (("a",), False)):
        agent = agent_with(tmp_path, reports=[dict(frozen)])
        agent.browser._page = Tab(*shots)
        report = asyncio.run(first_draft._play(agent, "<html></html>", 0, None))
        assert first_draft._runs(report) is runs
        assert report["soft_warnings"] == (["other"] if runs else frozen["soft_warnings"])


LAYOUT = """<!DOCTYPE html>
<html><head><title>t</title></head><body style="margin:0;background:#111"><canvas id=c width=600 height=400></canvas><script>
const x = c.getContext('2d'); let t = 0;
function floors() { x.fillStyle = '#c22'; for (let i = 1; i < 5; i++) x.fillRect(20, i * 80, 560, 8); }
function ladder(a, y, h) { x.fillStyle = '#cc2'; x.fillRect(a, y, 12, h); }
function hero() { x.fillStyle = '#28c'; x.fillRect(100, 30, 20, 50); }
function panel() { x.fillStyle = '#000'; x.fillRect(0, 0, 600, 60); x.fillStyle = '#fff'; x.font = '16px sans-serif'; x.fillText('SCORE ' + String(undefined / 2).padStart(5, '0'), 20, 30); x.fillText('LIVES 3', 40, 34); }
function loop() { t++; x.clearRect(0, 0, 600, 400); floors(); ladder(60, 88, 72); ladder(200, 168, 72); ladder(300, 248, 72); ladder(400, 120, 20); hero(); panel(); x.fillRect(t % 600, 390, 9, 9); requestAnimationFrame(loop); }
loop();
</script></body></html>"""


def test_the_short_look_counts_what_a_player_sees_wrong(tmp_path):
    import tools
    async def look(page):
        browser = tools.LiveBrowser(headless=True)
        try:
            await browser.start()
        except Exception:  # noqa: BLE001
            pytest.skip("no browser here")
        try:
            return await glance.glance(browser, tmp_path / "p.html", page)
        finally:
            await browser.close() if hasattr(browser, "close") else None
    report = asyncio.run(look(LAYOUT))
    assert first_draft._runs(report) and {x["kind"] for x in report["quiet"]} == {"nan", "words", "loose", "covered", "small"}
    note = first_draft.unseen(LAYOUT, report["quiet"], report.get("broken_values"), report["scene"])
    assert "3 of 4 things painted by ladder touch what floors paints" in note and "x 400..412 y 120..140" in note
    assert (tmp_path / "p.html").read_text() == LAYOUT                      # the game's file never keeps the listeners
    dead = asyncio.run(look(LAYOUT.replace("hero(); panel()", "hero(); nobody()")))
    assert not first_draft._runs(dead) and dead["crash_source_slices"][0]["line"] == 8


def test_a_function_written_twice_is_named(tmp_path):
    page = "function paint(g, p) {\n}\nfor (const p of [1]) paint(null, p);\nfunction paint() {\n  return G.x;\n}\nconst G = {};\n"
    note = first_draft.what_is_wrong(page, {"page_errors": ["UNCAUGHT: Cannot access 'G' before initialization"], "call_path": [5, 3],
                                            "crash_source_slices": [{"line": 5, "snippet": "  > 5:   return G.x;"}, {"line": 3, "snippet": "  > 3: for (const p of [1]) paint(null, p);"}]})
    assert "written more than once" in note and "paint: lines 1, 4" in note


def test_the_next_try_hears_why_the_last_one_was_not_used():
    talk = first_draft.Talk("<html>p</html>")
    talk.answered("n1", "The cause: the icons have no context. <patch>copy me</patch>")
    talk.result("it does not run", {"page_errors": ["Assignment to constant variable."], "crash_source_slices": [{"line": 3, "snippet": "  > 3: ctx = g;"}]})
    assert "Assignment to constant" in talk.news and "ctx = g" in talk.news and "icons have no context" in talk.news
    assert len(talk.messages) == 1 and "copy me" not in talk.news            # it would write the same edits again
    talk.answered("n2", "a2")
    talk.result("")
    assert talk.messages[1]["content"].endswith("n2") and "Assignment" in talk.messages[1]["content"] and talk.on("x") is talk
    assert "in your page now" in talk.news and len(talk.messages) == 3
    talk.answered("n" * 30000, "a")
    talk.result("")
    assert talk.on("new").messages == [{"role": "assistant", "content": "<html_file>\nnew</html_file>"}]


@pytest.mark.parametrize("when,calls,previews", [
    ("proposal", 1, 1), ("original_checked", 3, 1), ("preview", 3, 2), ("last_check", 6, 2),
])
def test_visual_review_yields_to_queued_input(tmp_path, monkeypatch, when, calls, previews):
    fix = "both sides are purple.\n<patch>\n<<<<<<< SEARCH\n" + edit("let v7 = 7;", "let v7 = 70;")
    agent = agent_with(tmp_path, fix, *["purple. CLAIM: TRUE"] * 2, *["gold. CLAIM: FALSE"] * 3, "none")
    agent.browser._page = object()
    stream = agent._backend.stream_chat

    async def yes(*args):
        return True

    async def seen(_agent, text, *_):
        agent.tested.append(text)
        if when == "preview" and len(agent.tested) == 2:
            agent.add_user_answer("Arrow keys")
        return {**GOOD, "quiet": [], "shot": b"first", "later": b"second"}

    async def respond(*args, **kwargs):
        result = await stream(*args, **kwargs)
        if when != "preview" and len(agent._backend.asked) == calls:
            asyncio.get_running_loop().call_soon(agent.add_user_feedback, "Change the controls")
            await asyncio.sleep(0)
        return result

    agent._detect_vlm = yes
    agent._backend.stream_chat = respond
    monkeypatch.setattr(first_draft, "_look", seen)
    monkeypatch.setattr(glance, "changed", lambda *_: 1)
    original = page(ROWS)
    out = asyncio.run(first_draft.eyes(agent, original))
    assert len(agent._backend.asked) == calls and len(agent.tested) == previews
    assert out == (original.replace("let v7 = 7;", "let v7 = 70;") if when == "last_check" else original)
    if when == "preview":
        assert agent._pending_answer == "Arrow keys"
    else:
        assert agent._pending_feedback == ["Change the controls"]


@pytest.mark.parametrize("first,second,checks", [
    ("CLAIM: FALSE", "CLAIM: TRUE", 1),
    ("unclear", "CLAIM: TRUE", 1),
    ("CLAIM: TRUE", "CLAIM: FALSE", 2),
    ("CLAIM: TRUE", "unclear", 2),
])
def test_visual_claim_needs_every_available_frame(tmp_path, monkeypatch, first, second, checks):
    fix = "both sides are purple.\n<patch>\n<<<<<<< SEARCH\n" + edit("let v7 = 7;", "let v7 = 70;")
    agent = agent_with(tmp_path, fix, first, second)
    agent.browser._page = object()

    async def seen(_agent, text, *_):
        agent.tested.append(text)
        return {**GOOD, "quiet": [], "shot": b"first", "later": b"second"}

    agent._detect_vlm = lambda *_: asyncio.sleep(0, True)
    monkeypatch.setattr(first_draft, "_look", seen)
    original = page(ROWS)
    assert asyncio.run(first_draft.eyes(agent, original)) == original
    assert len(agent.tested) == 1
    queries = agent._backend.asked[1:]
    assert len(queries) == checks
    assert [image for q in queries for m in q for image in m.get("images", [])] == [b"first", b"second"][:checks]


def test_the_picture_of_the_running_game_leads_to_a_repair_that_must_show(tmp_path, monkeypatch):
    """Checkers with one color for both sides (20261227): no counter sees it, the model does."""
    monkeypatch.setenv("AGENT_FIRST_DRAFT", "mend")
    from PIL import Image
    import io

    def png(color):
        data = io.BytesIO()
        Image.new("RGB", (40, 30), color).save(data, "PNG")
        return data.getvalue()

    fix = "both sides are purple.\n<patch>\n<<<<<<< SEARCH\n" + edit("let v7 = 7;", "let v7 = 70;")
    for new, answers, kept, reason in (("gold", ["24 purple. CLAIM: TRUE", "12 gold. CLAIM: FALSE", "upright. CLAIM: FALSE", "on the floor. CLAIM: FALSE", "none"], True, ""),
                                       ("gold", ["24 purple. CLAIM: TRUE", "12 gold. CLAIM: FALSE", "upright. CLAIM: FALSE", "in the sky. CLAIM: TRUE", "on the floor. CLAIM: FALSE", "none"], False, "hang in the air"),
                                       ("gold", ["sky. CLAIM: TRUE", "land. CLAIM: FALSE", "sky below. CLAIM: TRUE", "upright. CLAIM: FALSE", "no idea", "none"], False, ""),
                                       ("gold", ["24 purple. CLAIM: TRUE", "24 purple. CLAIM: TRUE", "none"], False, "still shows"),
                                       ("purple", ["24 purple. CLAIM: TRUE", "none"], False, "same as before"),
                                       ("gold", ["both. CLAIM: FALSE"], False, "it is not so"),
                                       ("gold", ["!both sides are purple.", "24 purple. CLAIM: TRUE", fix, "12 gold. CLAIM: FALSE", "upright. CLAIM: FALSE", "on the floor. CLAIM: FALSE", "none", ""], True, "")):
        agent = agent_with(tmp_path, *(([answers[0][1:]] if answers[0][0] == "!" else [fix, answers[0]]) + answers[1:]))
        agent.browser._page = object()
        async def yes(*_): return True
        async def seen(_agent, text, *_): return {**GOOD, "alive": True, "quiet": [], "shot": png(new if "let v7 = 70;" in text else "purple")}
        agent._detect_vlm = yes
        monkeypatch.setattr(first_draft, "_look", seen)
        out = asyncio.run(first_draft.eyes(agent, page(ROWS)))
        looks = [r for r in agent.said if r["kind"] == "first_draft_eyes"]
        said = looks[len(answers) == 8]                   # only talk and no edit at first
        assert ("let v7 = 70;" in out) is kept and said["kept"] is (kept or said.get("head", False)) and reason in said["reason"]


TREES = """<html><body style="margin:0"><canvas id="c" width="960" height="600"></canvas><script>
const x = c.getContext("2d"), tree = document.createElement("canvas"); tree.width = 40; tree.height = 56;
const g = tree.getContext("2d"); g.fillStyle = "#2a7a2a"; g.beginPath(); g.arc(20, 18, 16, 0, 7); g.fill(); g.fillRect(16, 30, 8, 24);
const here = (i, j) => (i * 7 + j * 5) % 9 === 0;
function loop() { x.fillStyle = "#0a0a14"; x.fillRect(0, 0, 960, 600);
  for (let j = 0; j < 15; j++) for (let i = 0; i < 24; i++) { if (GROUND) { x.fillStyle = "#4a9a3a"; x.fillRect(i * 40, j * 40, 40, 40); } }
  for (let j = 0; j < 15; j++) for (let i = 0; i < 24; i++) if (here(i, j)) x.drawImage(tree, i * 40, j * 40 - 16);
  requestAnimationFrame(loop); }
requestAnimationFrame(loop);
</script></body></html>
"""


def test_trees_on_black_squares_are_found_and_trees_on_grass_are_not(tmp_path):
    """Zelda 20261230: the ground was skipped in every cell that holds a tree or a stone."""
    from tools import LiveBrowser

    async def run():
        browser = LiveBrowser()
        await browser.start()
        try:
            return [(await glance.glance(browser, tmp_path / f"t{n}.html", TREES.replace("GROUND", rule)))["quiet"] for n, rule in enumerate(("!here(i, j)", "true"))]
        finally:
            await browser.close() if hasattr(browser, "close") else None
    bad, good = asyncio.run(run())
    hole = [x for x in bad if x["kind"] == "hole"]
    assert hole and "stand on a black square" in hole[0]["what"] and "rgb(74, 154, 58)" in hole[0]["what"] and hole[0]["count"] == 2
    assert "Paint the ground" in first_draft.unseen(TREES, bad)
    assert not [x for x in good if x["kind"] == "hole"]


def test_a_figure_many_screens_away_from_all_the_rest_is_told(tmp_path):
    """Zelda 20261230: makeHero(tx, ty) took cells and got pixels, so nobody saw the hero."""
    from tools import LiveBrowser
    page = TREES.replace("GROUND", "true").replace("  requestAnimationFrame(loop); }", '  x.fillStyle = "#e04040"; x.fillRect(PLACE, 300, 30, 40);\n  requestAnimationFrame(loop); }')

    async def run():
        browser = LiveBrowser()
        await browser.start()
        try:
            return [(await glance.glance(browser, tmp_path / f"h{n}.html", page.replace("PLACE", x)))["quiet"] for n, x in enumerate(("14864", "464", "-9999"))]
        finally:
            await browser.close() if hasattr(browser, "close") else None
    far, near, parked = asyncio.run(run())
    lost = [x for x in far if x.get("low")]
    assert lost and "x 14864" in lost[0]["what"] and "twice" in lost[0]["what"]
    assert not [x for x in near + parked if x.get("low")]


def test_a_game_painted_into_a_canvas_that_nobody_sees_is_told(tmp_path):
    """Donkey Kong 20261230: the one drawImage of the hidden canvas was missing, and "it does not run" was all she heard."""
    from tools import LiveBrowser
    page = """<html><body><canvas id="cv" width="480" height="320"></canvas><script>
const ctx = document.getElementById("cv").getContext("2d"), off = document.createElement("canvas"); off.width = 480; off.height = 320;
const g = off.getContext("2d"); let t = 0;
function loop() { t++; g.fillStyle = "#123"; g.fillRect(0, 0, 480, 320); g.fillStyle = "#fa3"; for (let i = 0; i < 12; i++) g.fillRect(i * 40 + t % 20, 100, 20, 30); SHOW requestAnimationFrame(loop); }
requestAnimationFrame(loop);
</script></body></html>"""

    async def run():
        browser = LiveBrowser()
        await browser.start()
        try:
            return [(await glance.glance(browser, tmp_path / f"o{n}.html", page.replace("SHOW", x)))["quiet"] for n, x in enumerate(("", "ctx.drawImage(off, 0, 0);"))]
        finally:
            await browser.close() if hasattr(browser, "close") else None
    lost, shown = asyncio.run(run())
    hidden = [x for x in lost if x["kind"] == "hidden"]
    assert hidden and "(#cv) is 480 x 320 and got 0" in hidden[0]["what"]
    assert "never shown" in first_draft.unseen(page, lost)
    assert not [x for x in shown if x["kind"] == "hidden"]


def test_a_figure_that_glides_out_of_a_world_that_fits_is_not_told_to_shrink_the_world(tmp_path):
    """Pac-Man 20261230: the advice to scale the whole maze cost four tries; his step never ended."""
    from tools import LiveBrowser
    page = """<html><body><canvas id="cv" width="800" height="560"></canvas><script>
const c = document.getElementById("cv").getContext("2d"); let t = 0;
function drawMaze() { c.strokeStyle = "#48f"; for (let j = 0; j < 9; j++) for (let i = 0; i < 12; i++) if ((i + j) % 2) c.strokeRect(20 + i * 62, 20 + j * 56, 40, 36); }
function drawPac() { c.fillStyle = "#fd3"; c.fillRect(PLACE, 300, 30, 30); }
function loop() { t++; c.fillStyle = "#000"; c.fillRect(0, 0, 800, 560); drawMaze(); drawPac(); requestAnimationFrame(loop); }
requestAnimationFrame(loop);
</script></body></html>"""

    async def run():
        browser = LiveBrowser()
        await browser.start()
        try:
            return [" ".join(x["what"] for x in (await glance.glance(browser, tmp_path / f"p{n}.html", page.replace("PLACE", x)))["quiet"]) for n, x in enumerate(("900 + 4 * t", "1200", "400"))]
        finally:
            await browser.close() if hasattr(browser, "close") else None
    glides, stands, right = asyncio.run(run())
    assert "leave the view" in glides and "glides on without end" in glides and "setTransform" not in glides
    assert "leave the view" in stands and "It stands still there" in stands
    assert "outside the picture" not in right


def test_the_listener_files_have_no_comment_behind_code():
    """They are joined into one line, so such a comment swallows all that follows (20261230: every check was silent)."""
    for name in ("quiet.js", "look.js", "scene.js", "space.js"):
        for n, line in enumerate((ROOT / "harness" / name).read_text(encoding="utf-8").splitlines(), 1):
            assert line.lstrip().startswith("//") or not re.search(r"[;{})\]]\s+// ", line), f"{name}:{n}"


BOARD = """<html><body><canvas id="cv" width="640" height="640"></canvas><script>
const ctx = document.getElementById("cv").getContext("2d"), pic = document.createElement("canvas"); pic.width = pic.height = 70;
const g = pic.getContext("2d"); g.fillStyle = "#e33"; g.arc(35, 35, 30, 0, 7); g.fill();
const cells = [...Array(64)].map((_, i) => ({ p: (i + (i >> 3)) % 2 && (i < 24 || i > 39) ? 1 : 0 }));
function dark(r, k) { return ((r + k) & 1) === 1; }
function drawPiece(x, y, s) { ctx.drawImage(pic, x + 5, y + 5, 70 * s, 70 * s); }
function loop() { const c = ctx.canvas;
  for (let r = 0; r < 8; r++) for (let k = 0; k < 8; k++) { ctx.fillStyle = dark(r, COLUMN) ? "#864" : "#fec"; ctx.fillRect(k * 80, r * 80, 80, 80); const p = cells[r * 8 + k]; if (!EMPTY) drawPiece(k * 80, r * 80, SIZE); }
  requestAnimationFrame(loop); }
requestAnimationFrame(loop);
</script></body></html>"""


def test_a_board_without_pieces_and_a_board_full_of_them_are_told(tmp_path):
    """Checkers 20261230: size 0 handed over, the canvas c taken for the column, {p: 0} taken for a piece. All three passed as clean."""
    from tools import LiveBrowser
    pages = [BOARD.replace("COLUMN", c).replace("EMPTY", e).replace("SIZE", s) for c, e, s in (("k", "p.p", "1"), ("c", "p.p", "1"), ("k", "p.p", "0"), ("k", "p", "1"))]
    pages = [p.replace("if (!p) drawPiece", "if (p) drawPiece").replace("if (!p.p) drawPiece", "if (p.p) drawPiece") for p in pages]

    async def run():
        browser = LiveBrowser()
        await browser.start()
        try:
            return [(await glance.glance(browser, tmp_path / f"b{n}.html", page))["quiet"] for n, page in enumerate(pages)]
        finally:
            await browser.close() if hasattr(browser, "close") else None
    right, mixed, nought, full = ({x["kind"]: x for x in found} for found in asyncio.run(run()))
    new = {"mixed", "zero", "full"}
    assert not new & set(right)
    assert new & set(mixed) == {"mixed"} and "holds a canvas instead of a number" in mixed["mixed"]["what"]
    assert new & set(nought) == {"zero"} and "0 wide and 0 high" in nought["zero"]["what"]
    assert new & set(full) == {"full"} and "paints 64 pieces" in full["full"]["what"]
    assert "function dark" in first_draft.unseen(pages[1], [mixed["mixed"]])


def test_the_same_error_in_another_function_is_a_step_forward():
    """Metal Slug 20261230: drawEnemy and drawTank were both written twice. Eight right edits for the first were thrown away."""
    page = ("<script>\nfunction drawEnemy(g) {\n  g.fill();\n}\nfunction drawTank(g) {\n  g.fill();\n}\ndrawEnemy(pen);\ndrawTank(pen);\n"
            "const cam = { x: 0 };\nfunction drawEnemy(e) {\n  use(e.x - cam.x);\n}\nfunction drawTank(e) {\n  use(e.x - cam.x);\n}\nfunction once() {}\n</script>\n")
    said = "UNCAUGHT: Cannot access 'cam' before initialization"
    slices = [{"line": 12, "snippet": "  > 12:   use(e.x - cam.x);"}, {"line": 8, "snippet": "  > 8: drawEnemy(pen);"}]
    one = {"page_errors": [said], "crash_source_slices": slices, "values": "  line 12 in drawEnemy(): e.x = undefined\n  line 8 in the script(): pen = 1"}
    two = {**one, "values": "  line 15 in drawTank(): e.x = undefined\n  line 9 in the script(): pen = 1"}
    assert first_draft._fault(one) == first_draft._fault(two) and first_draft._stopped_in(one) != first_draft._stopped_in(two)
    assert first_draft._stopped_in({}) == []
    deep = "<script>\nfunction rr(g) {\n  g.fill();\n}\nfunction picA(g) {\n  rr(g);\n}\nfunction picB(g) {\n  rr(g);\n}\nbake(picA(false));\nbake(picB(true));\n</script>\n"
    assert first_draft._stopped_in({"call_path": [3, 6, 11]}, deep) == ["rr", "picA"] and first_draft._stopped_in({"call_path": [3, 9, 12]}, deep) == ["rr", "picB"]
    note = first_draft.what_is_wrong(page, one)
    assert "drawEnemy: lines 2, 11" in note and "drawTank: lines 5, 14" in note and "once: lines" not in note


def test_an_edit_that_writes_a_function_again_above_the_old_one_is_told():
    page = "<script>\nfunction tile() {\n  one();\n}\nfunction room() {\n  old();\n}\nroom();\n</script>\n"
    tile = "function tile() {\n  one();\n}\n"
    talk = first_draft.Talk(page)
    talk.answered("note", "<patch>\n<<<<<<< SEARCH\n" + tile + "=======\n" + tile + "function room() {\n  ground();\n}\n>>>>>>> REPLACE\n</patch>")
    talk.result("as much stays wrong")
    assert "Your edit wrote room() a second time" in talk.news
    talk = first_draft.Talk(page)
    talk.answered("note", "<patch>\n<<<<<<< SEARCH\n" + tile + "=======\n" + tile.replace("one", "two") + ">>>>>>> REPLACE\n</patch>")
    talk.result("as much stays wrong")
    assert "second time" not in talk.news


def test_a_side_question_is_capped_and_not_coached(tmp_path):
    agent = agent_with(tmp_path, "so it is. CLAIM: TRUE")
    asked = []
    real = agent._backend.stream_chat
    async def stream_chat(*a, **k):
        asked.append(k)
        return await real(*a, **k)
    agent._backend.stream_chat = stream_chat
    assert asyncio.run(first_draft._true(agent, b"x", "both sides are purple")) is True
    assert "250" in str(asked[0]) and not agent._reply_cap and len(agent._messages) == 2


def test_a_list_opened_with_a_brace_is_told_as_such_also_in_the_later_repairs():
    page = '<script>\nconst L = [{ map:{\n  "###"\n ,"#.#"}\n}];\n</script>\n'
    note = first_draft.what_is_wrong(page, {"page_errors": ["UNCAUGHT: Unexpected string"]})
    assert "> 3:" in note and "Line 2 opens a list with {" in note and "SEARCH" in note


FIRST_FRAME = """<html><body><canvas id="c" width="960" height="600"></canvas><script>
const x = c.getContext("2d"), P = [document.createElement("canvas"), document.createElement("canvas")]; let t = 0, last = performance.now();
for (const p of P) { p.width = p.height = 20; p.getContext("2d").fillRect(0, 0, 20, 20); }
function draw() { const f = P[Math.floor(t / .6) % 2]; x.drawImage(f, 50 + t * 90, 50); x.font = "16px Arial"; x.fillText("TALK", 300, 316); x.strokeRect(320, 280, 60, 60); }
function loop(now) { t += (now - last) / 1000; last = now; x.clearRect(0, 0, 960, 600); draw(); requestAnimationFrame(loop); }
requestAnimationFrame(loop);
</script></body></html>
"""


def test_the_early_first_frame_always_shows_and_a_box_over_a_word_counts(tmp_path):
    from tools import LiveBrowser

    async def look(html):
        browser = LiveBrowser()
        await browser.start()
        try:
            return await glance.glance(browser, tmp_path / "p.html", html)
        finally:
            await browser.close() if hasattr(browser, "close") else None
    dead = asyncio.run(look(FIRST_FRAME))
    assert not first_draft._runs(dead) and "Keep dt at 0 or more" in first_draft.what_is_wrong(FIRST_FRAME, dead)
    report = asyncio.run(look(FIRST_FRAME.replace("t += (now - last) / 1000", "t += Math.max(0, now - last) / 1000")))
    assert first_draft._runs(report) and any('the word "TALK"' in x["what"] for x in report["quiet"])


def test_of_several_slips_each_repair_goes_on_from_the_last(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_FIRST_DRAFT", "mend")
    monkeypatch.setattr(first_draft, "_open", lambda agent: True)
    monkeypatch.setattr(first_draft, "mend", lambda agent, reply: asyncio.sleep(0, reply))
    monkeypatch.setattr(first_draft, "_look", lambda agent, new, n, probes: asyncio.sleep(0, GOOD if "let v7 = 7;" in new and "let v9 = 9;" in new else dead("UNCAUGHT: Unexpected string")))
    monkeypatch.setattr(first_draft, "_play", lambda *a: asyncio.sleep(0, GOOD))
    agent = agent_with(tmp_path, full("let v7 = = 7;", "let v7 = 7;"), full("let v9 = = 9;", "let v9 = 9;"))
    agent.browser = SimpleNamespace()
    out = improve(agent, page(ROWS).replace("let v7 = 7;", "let v7 = = 7;").replace("let v9 = 9;", "let v9 = = 9;"))
    assert "let v7 = 7;" in out and "let v9 = 9;" in out


def test_a_pyramid_of_cubes_comes_with_its_shape_and_other_games_and_models_get_nothing(tmp_path, monkeypatch):
    """Q*bert: a flat slab in 12 of 12 games. The outline knew "not flat", but its own formula was the flat one, and a direct build never saw it."""
    agent = GameAgent(model="fixture", backend=Backend(), out_path=tmp_path / "game.html", max_iters=1)
    ask = "Build a Q*bert game. A character hops diagonally across a pyramid of cubes; recolor every cube."
    for request, wanted, asked in ((ask, True, "mend"), ("Build a checkers game.", False, "mend"), ("Build an isometric city builder with tiles.", False, "mend"), (ask, False, "")):
        monkeypatch.setattr(first_draft, "mode", lambda _agent, word=asked: word)
        _, agent._active_opening_book_recipes = agent._retrieve_opening_book_block(request, stage="plan")
        told = agent._player_build_instruction(request, "", first_draft.shape(agent, request))
        assert ("i * (W / 4 + H)" in told) is wanted, request
    W, H = 64, 35
    at = lambda i, j: ((j - i / 2) * W, i * (W / 4 + H))
    assert at(1, 0)[0] == -W / 2 and at(1, 1)[0] == W / 2 and at(1, 0)[1] == at(1, 1)[1] == W / 4 + H        # the two cubes under the top one stand left and right of it


def test_the_road_helper_that_goes_into_the_prompt_draws_a_road(tmp_path, monkeypatch):
    """OutRun 20261230: the same formulas in sentences gave 0 of 3 roads, as tested functions 3 of 3."""
    from tools import LiveBrowser
    monkeypatch.setattr(first_draft, "mode", lambda _agent: "mend")
    agent = GameAgent(model="fixture", backend=Backend(), out_path=tmp_path / "game.html", max_iters=1)
    ask = "Build an OutRun arcade racer. Drive a red car along a coastal road with bends toward the horizon."
    _, agent._active_opening_book_recipes = agent._retrieve_opening_book_block(ask, stage="plan")
    told = first_draft.shape(agent, ask)
    helper = told[told.index("const L = 200"):told.index("\nEach frame:")]
    ask = "Build a Battlezone game. 2D wireframe vector tank game."
    _, agent._active_opening_book_recipes = agent._retrieve_opening_book_block(ask, stage="plan")
    assert "Never divide a point with depth" in first_draft.shape(agent, ask)
    page = ("<canvas id=c width=960 height=600></canvas><script>\n" + helper + "\nconst g = document.getElementById('c').getContext('2d');"
            "g.fillStyle = '#0000ff'; g.fillRect(0, 0, 960, 600); let trees = 0; drawRoad(g, 960, 600, roadRows(9100, 0, 960, 600, i => i > 60 ? 3 : 0), r => trees++);"
            "window.seen = [[480, 200], [300, 590], [20, 330]].map(([x, y]) => [...g.getImageData(x, y, 1, 1).data].slice(0, 3)).concat(trees);</script>")
    (tmp_path / "road.html").write_text(page)

    async def run():
        browser = LiveBrowser()
        await browser.start()
        try:
            await browser._page.goto((tmp_path / "road.html").as_uri())
            return await browser._page.evaluate("window.seen")
        finally:
            await browser.close() if hasattr(browser, "close") else None
    sky, road, grass, trees = asyncio.run(run())
    assert sky == [0, 0, 255] and max(road) - min(road) < 9 and grass[1] > grass[0] and trees == 299


def test_the_block_world_helper_puts_the_right_picture_on_each_face_and_finds_the_aimed_block(tmp_path, monkeypatch):
    """Minecraft 20261230: the side picture lay on top of the blocks, or faces were missing, in about half of the games."""
    from tools import LiveBrowser
    monkeypatch.setattr(first_draft, "mode", lambda _agent: "mend")
    agent = GameAgent(model="fixture", backend=Backend(), out_path=tmp_path / "game.html", max_iters=1)
    ask = "Build a Minecraft game. First-person voxel sandbox: The player explores a 3D world of cube blocks."
    _, agent._active_opening_book_recipes = agent._retrieve_opening_book_block(ask, stage="plan")
    told = first_draft.shape(agent, ask)
    helper = told[told.index("const FACES"):told.index("\nOne texture for")]
    three = (ROOT / "game-helpers" / "three" / "three-game-r160.min.js").as_uri()
    page = (f"<script src='{three}'></script><script>\n" + helper + """
const one = (x, y, z) => x === 0 && y === 0 && z === 0 ? 1 : 0, two = (x, y, z) => (x === 0 || x === 1) && y === 0 && z === 0 ? 1 : 0;
const g = voxelGeometry([0, 0, 0, 2, 1, 1], one, () => false, (id, side) => ({ top: 0, side: 1, bottom: 2 })[side], 4), p = g.attributes.position, n = g.attributes.normal, u = g.attributes.uv, faces = [];
for (let f = 0; f < g.index.count; f += 6) { const [a, b, c] = [0, 1, 2].map(i => new THREE.Vector3().fromBufferAttribute(p, g.index.getX(f + i))), out = b.sub(a).cross(c.sub(a)).normalize(), k = g.index.getX(f);
  faces.push([[n.getX(k), n.getY(k), n.getZ(k)].join() === out.toArray().map(v => v + 0).join(), n.getY(k), Math.floor(u.getX(k) * 4)]); }
const V = (x, y, z) => new THREE.Vector3(x, y, z);
window.seen = { faces, two: voxelGeometry([[0, 0, 0], [2, 1, 1]], two, () => false, () => 0, 1).index.count / 6, down: pickVoxel(V(.5, 4, .5), V(0, -1, 0), 6, one), left: pickVoxel(V(3.5, .5, .5), V(-1, 0, 0), 6, one), none: pickVoxel(V(.5, 4, .5), V(0, 1, 0), 6, one) };
</script>""")
    (tmp_path / "blocks.html").write_text(page)

    async def run():
        browser = LiveBrowser()
        await browser.start()
        try:
            await browser._page.goto((tmp_path / "blocks.html").as_uri())
            return await browser._page.evaluate("window.seen")
        finally:
            await browser.close() if hasattr(browser, "close") else None
    seen = asyncio.run(run())
    assert len(seen["faces"]) == 6 and all(out for out, _, _ in seen["faces"])
    assert all(picture == {1: 0, 0: 1, -1: 2}[up] for _, up, picture in seen["faces"])
    assert seen["two"] == 10 and seen["down"]["place"] == [0, 1, 0] and seen["left"]["place"] == [1, 0, 0] and seen["none"] is None


def test_the_fighter_helper_keeps_feet_on_the_ground_and_reaches_forward(tmp_path, monkeypatch):
    """Street Fighter and Mortal Kombat: legs up to the ceiling, bodies sitting or twisted in about half of the games (20261230)."""
    from tools import LiveBrowser
    monkeypatch.setattr(first_draft, "mode", lambda _agent: "mend")
    agent = GameAgent(model="fixture", backend=Backend(), out_path=tmp_path / "game.html", max_iters=1)
    ask = "Build a Mortal Kombat fighting game. Two fighters face each other on a single stage, one on the left and one on the right."
    _, agent._active_opening_book_recipes = agent._retrieve_opening_book_block(ask, stage="plan")
    told = first_draft.shape(agent, ask)
    helper = told[told.index("// A jointed figure"):told.index("\nlook = {")]
    page = ("<canvas id=c width=600 height=400></canvas><script>\n" + helper + """
const g = document.getElementById('c').getContext('2d'), look = { skin: '#fc9', suit: '#fff', dark: '#ccc', belt: '#c00', hair: '#000' };
const box = (dir, pose) => { g.clearRect(0, 0, 600, 400); const at = paintFigure(g, 300, 350, 200, dir, pose, look), d = g.getImageData(0, 0, 600, 400).data; let x0 = 999, x1 = 0, y0 = 999, y1 = 0; for (let i = 0; i < 240000; i++) if (d[i * 4 + 3] > 200) { const x = i % 600, y = i / 600 | 0; x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); } return { x0, x1, y0, y1, hand: at.hand[0] }; };
window.seen = { poses: Object.fromEntries(Object.keys(POSES).map(k => [k, box(1, POSES[k])])), left: box(-1, POSES.punch), jump: paintFigure(g, 300, 350, 200, 1, POSES.jump, look, 60).body[1] - paintFigure(g, 300, 350, 200, 1, POSES.jump, look).body[1], walk: [0, 1, 2, 3, 4, 5, 6].map(p => box(1, walkPose(p))) };
</script>""")
    (tmp_path / "fight.html").write_text(page)

    async def run():
        browser = LiveBrowser()
        await browser.start()
        try:
            await browser._page.goto((tmp_path / "fight.html").as_uri())
            return await browser._page.evaluate("window.seen")
        finally:
            await browser.close() if hasattr(browser, "close") else None
    seen = asyncio.run(run())
    poses = seen["poses"]
    for name in ("idle", "punch", "kick", "crouch", "block", "throw", "hit"):
        assert 344 <= poses[name]["y1"] <= 358, (name, poses[name])          # the ground is at 350
    assert all(344 <= step["y1"] <= 358 and step["y0"] < 170 for step in seen["walk"])
    assert poses["crouch"]["y0"] > poses["idle"]["y0"] + 25 and poses["down"]["y0"] > 280
    assert round(seen["jump"]) == -60
    assert poses["punch"]["hand"] > 390 and seen["left"]["hand"] < 210


def test_the_platform_and_girder_helpers_jump_land_fall_and_roll(tmp_path, monkeypatch):
    """Mario crashed at first in 6 of 8 games, mostly a first frame time below 0, one name for two functions, or a bare picture (20261230)."""
    from tools import LiveBrowser
    monkeypatch.setattr(first_draft, "mode", lambda _agent: "mend")
    agent = GameAgent(model="fixture", backend=Backend(), out_path=tmp_path / "game.html", max_iters=1)

    def helper(ask, first, end):
        _, agent._active_opening_book_recipes = agent._retrieve_opening_book_block(ask, stage="plan")
        told = first_draft.shape(agent, ask)
        return told[told.index(first):told.index(end)]
    plat = helper("Build a Super Mario game. Side-scrolling platformer: A hero runs and jumps through a scrolling level with floating brick and question blocks.", "// a picture painted once", "\nT is about")
    gird = helper("Build a Donkey Kong arcade game. Guide Mario up five connected sloping girders while Donkey Kong rolls barrels from the top.", "// floors[0]", "\nconst floors =")
    (tmp_path / "a.html").write_text("<canvas id=c width=720 height=780></canvas><script>\n" + plat + "\n" + gird + """
const T = 48, L = newLevel(60, 12, 10), solid = (k, r) => cellAt(L, k, r) !== '.'; L[6][9] = '?'; L[9][14] = '#'; for (const r of [10, 11]) L[r][17] = L[r][18] = '.';
const p = { x: 96, y: 300, w: 34, h: 46, vx: 0, vy: 0 }, go = (secs, each) => { let top = 9999, head = null; for (let i = 0; i < secs * 60; i++) { each(i); p.vy += 50 * T / 60; moveBox(p, 1 / 60, T, solid); top = Math.min(top, p.y); head = head || p.hitHead; } return { x: p.x, y: p.y, ground: p.onGround, wall: p.hitWall, top, head }; }, jump = i => { if (!i) p.vy = -18.5 * T; };
const seen = { land: go(1, () => {}), jump: go(1, jump) }; p.x = 9 * T + 7; seen.head = go(1, jump); p.x = 11 * T; seen.wall = go(1.5, () => { p.vx = 7 * T; }); p.x = 17.2 * T; seen.pit = go(1, () => {}); Object.assign(p, { x: 200, y: 10, vx: 0, vy: 9000 }); moveBox(p, 0.033, T, solid); seen.fast = p.y; Object.assign(p, { x: 200, y: 300, vy: 9000 }); moveBox(p, 0.033, T, solid); seen.floor = p.y;
seen.cam = [cameraX({ x: 0, w: 30 }, 960, 2880), cameraX({ x: 2800, w: 30 }, 960, 2880)];
const g = document.getElementById('c').getContext('2d'); putSprite(g, bakeSprite(20, 20, q => { q.fillStyle = '#f00'; q.fillRect(0, 0, 10, 20); }), 100, 100, -1); seen.pixels = [95, 105].map(x => g.getImageData(x, 90, 1, 1).data[0]);
seen.anchor = [[0, 0], [-10, -10], [-10, -20]].map(([x, y], i) => { putSprite(g, bakeSprite(20, 20, q => { q.fillStyle = '#0f0'; q.fillRect(x, y, 20, 20); }), 200 + 60 * i, 100); return [[191, 81], [209, 99], [188, 90], [200, 103]].map(([a, b]) => g.getImageData(a + 60 * i, b, 1, 1).data[1]).join(); });
const tall = bakeSprite(20, 20, q => { q.fillStyle = '#0f0'; q.fillRect(-10, -30, 20, 30); }); seen.tall = [tall.w, tall.h];
seen.floors = newFloors(5, 720, 780, 170).map(f => f.down); seen.flat = newFloors(5, 720, 780, 170, 1, true).map(f => f.down);
const F = newFloors(5, 720, 780, 170), l = newLadder(F, 1, 300), b = { x: 200, y: floorY(F[4], 200) - 12, vy: 0, floor: 4, r: 12, turn: 0 }; seen.ladder = [l.bottom - floorY(F[1], 300), l.top - floorY(F[2], 300)]; seen.way = [4]; let n = 0; while (rollBarrel(b, 1 / 60, F, 170, 1400) && n++ < 3000) if (seen.way.at(-1) !== b.floor) seen.way.push(b.floor); seen.n = n;
let low = 9; startLoop(dt => { low = Math.min(low, dt); seen.low = low; }, () => {}); window.seen = seen;
</script>""")

    async def run():
        browser = LiveBrowser()
        await browser.start()
        try:
            await browser._page.goto((tmp_path / "a.html").as_uri())
            await browser._page.wait_for_timeout(300)
            return await browser._page.evaluate("window.seen")
        finally:
            await browser.close() if hasattr(browser, "close") else None
    seen = asyncio.run(run())
    assert seen["land"]["y"] == 434 and seen["land"]["ground"] and 3 * 48 < 434 - seen["jump"]["top"] < 3.5 * 48
    assert seen["head"]["head"] == [9, 6] and seen["wall"]["wall"] and seen["wall"]["x"] == 14 * 48 - 34 and seen["pit"]["y"] > 576
    assert seen["floor"] == 434 and seen["cam"] == [0, 1920] and seen["pixels"] == [0, 255] and seen["anchor"] == ["255,255,0,0"] * 3 and seen["tall"] == [20, 30] and seen["low"] >= 0
    assert seen["floors"] == [1, -1, 1, -1, 1] and seen["flat"] == [0, -1, 1, -1, 1]
    assert seen["ladder"] == [0, 0] and seen["way"] == [4, 3, 2, 1, 0] and seen["n"] < 3000


def test_a_direct_3d_build_is_told_of_the_library_beside_it_and_the_look_finds_it(tmp_path):
    agent = GameAgent(model="fixture", backend=Backend(), out_path=tmp_path / "game.html", max_iters=1)
    agent._retrieve_opening_book_block("Build a Minecraft first-person voxel sandbox.", stage="plan")
    path = agent._supplied_runtime
    assert (tmp_path / path).is_file() and f'src="{path}"' in agent._player_build_instruction("", path)
    agent._retrieve_opening_book_block("Build a checkers game.", stage="plan")
    assert agent._supplied_runtime == "" and "THREE" not in agent._player_build_instruction("", "")
    from tools import LiveBrowser

    async def look(html):
        agent.browser = LiveBrowser()
        await agent.browser.start()
        try:
            return await first_draft._look(agent, html, 0, None)
        finally:
            await agent.browser.close() if hasattr(agent.browser, "close") else None
    html = f'<html><body><script src="{path}"></script>\n<script>\nif (!THREE.Scene) throw 1;\nnew THREE.Vector3().copy(null);\n</script></body></html>'
    report = asyncio.run(look(html))
    assert "reading 'x'" in report["page_errors"][0] and report["call_path"] == [4]


def test_figures_that_all_stand_outside_the_canvas_count(tmp_path):
    from tools import LiveBrowser
    html = """<html><body><canvas id="c" width="960" height="600"></canvas><script>
const x = c.getContext("2d"); let t = 0;
function board() { for (let i = 0; i < 8; i++) for (let j = 0; j < 8; j += 2) x.fillRect(200 + i * 60, 60 + j * 60, 58, 58); }
function pieces() { for (let i = 0; i < 6; i++) x.fillRect((200 + i * 60) * 6, 500 * 6 + Math.sin(t) * 3, 40, 40); }
function loop() { t += .1; x.clearRect(0, 0, 960, 600); board(); pieces(); x.fillRect(20 + t * 9 % 90, 20, 30, 30); requestAnimationFrame(loop); }
loop();
</script></body></html>"""

    async def look(page):
        browser = LiveBrowser()
        await browser.start()
        try:
            return await glance.glance(browser, tmp_path / "p.html", page)
        finally:
            await browser.close() if hasattr(browser, "close") else None
    said = [x["what"] for x in asyncio.run(look(html))["quiet"]]
    assert any("not one of the 6 things painted by pieces" in x for x in said), said
    assert not any("not one" in x["what"] for x in asyncio.run(look(html.replace(") * 6", ")").replace("500 * 6", "500")))["quiet"])


SPACE = """<html><body style="margin:0"><script src="./three-game-r160.min.js"></script>
<script>
const r = new THREE.WebGLRenderer(); r.setSize(960, 600); document.body.append(r.domElement);
const s = new THREE.Scene(), cam = new THREE.PerspectiveCamera(70, 1.6, .1, 200); s.background = new THREE.Color(0x88ccff);
s.add(new THREE.HemisphereLight(0xffffff, 0x888888, 2));
const m = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshLambertMaterial({ color: 0x55aa33 }), 400), o = new THREE.Object3D();
for (let i = 0; i < 400; i++) { o.position.set(i % 20 - 10, 0, -(i / 20 | 0)); o.updateMatrix(); m.setMatrixAt(i, o.matrix); } s.add(m);
cam.position.set(0, 3, 6); let t = 0;
function loop() { t += .01; cam.rotation.y = Math.sin(t) * .1; r.render(s, cam); requestAnimationFrame(loop); }
loop();
</script></body></html>"""


def test_a_three_js_world_is_told_in_numbers_and_an_empty_or_upturned_view_counts(tmp_path):
    from tools import LiveBrowser
    (tmp_path / "three-game-r160.min.js").write_bytes((ROOT / "game-helpers/three/three-game-r160.min.js").read_bytes())

    async def look(*pages):
        browser = LiveBrowser()
        await browser.start()
        try:
            return [await glance.glance(browser, tmp_path / "p.html", page) for page in pages]
        finally:
            await browser.close() if hasattr(browser, "close") else None
    good, away, turned, dark = asyncio.run(look(SPACE, SPACE.replace("cam.rotation.y =", "cam.rotation.y = Math.PI +"), SPACE.replace("let t = 0;", "let t = 0; cam.rotation.z = Math.PI;"),
                                                SPACE.replace("0x88ccff", "0x000000").replace("0x888888, 2", "0x888888, .01")))
    said = lambda r: " ".join(x["what"] for x in r["quiet"] if x["kind"] == "view")
    assert not good["page_errors"] and not said(good) and "InstancedMesh of 400" in good["scene"] and "1 in view" in good["scene"]
    assert "no object is in view" in said(away) and "on its head" in said(turned) and "almost black" in said(dark)
    note = first_draft.unseen(SPACE, away["quiet"], None, away["scene"])
    assert "The player cannot see the world" in note and "the camera stands at (0, 3, 6)" in note


def test_a_three_js_fault_names_the_object_and_the_line_of_thought_that_ends_it(tmp_path):
    from tools import LiveBrowser
    (tmp_path / "three-game-r160.min.js").write_bytes((ROOT / "game-helpers/three/three-game-r160.min.js").read_bytes())
    wall = "let t = 0; const w = new THREE.Mesh(new THREE.BoxGeometry(30, 20, 1), MAT); w.position.z = -4; s.add(w);"
    pages = [SPACE.replace("(70, 1.6", "(70 * Math.PI / 180, 1.6"), SPACE.replace("), 400)", "), 300)").replace("s.add(m);", "m.count = 400; s.add(m);"),
             SPACE.replace("let t = 0;", wall.replace("MAT", "new THREE.MeshLambertMaterial({ color: 0x884422, vertexColors: true })")), SPACE.replace("let t = 0;", wall.replace("MAT", "({}).wood")),
             SPACE.replace("(70, 1.6", "(70, 0.5"),
             SPACE.replace("let t = 0;", "const k = document.createElement('canvas'); k.width = k.height = 64; k.getContext('2d').fillRect(0, 0, 64, 64); " + wall.replace("MAT", "new THREE.MeshLambertMaterial({ map: new THREE.CanvasTexture(k) })")),
             SPACE.replace("let t = 0;", "let t = 0; const W = {}, rows = [];\ns.add(new THREE.Mesh(new THREE.PlaneGeometry(W.w * 2, 9)), new THREE.InstancedMesh(new THREE.BoxGeometry(), undefined, rows.length));"),
             SPACE.replace("let t = 0;", "let t = 0; const pics = {};\nconst m9 = new THREE.MeshLambertMaterial({ map: pics.grass });")]
    seen = []

    async def look():
        browser = LiveBrowser()
        await browser.start()
        try:
            for page in pages:
                seen.append(await glance.glance(browser, tmp_path / "p.html", page))
            return [" ".join(x["what"] for x in r["quiet"] if x["kind"] == "view") for r in seen]
        finally:
            await browser.close() if hasattr(browser, "close") else None
    said = asyncio.run(look())
    assert "in degrees, not in radians" in said[0] and "room for only 300" in said[1], said
    assert "Take vertexColors out" in said[2] and "is undefined: look at the line" in said[3] and "stretched" in said[4], said
    assert "holds rgba(0, 0, 0, 255)" in said[5] and "width that is no number" in said[6] and "made for 0 pieces" in said[6], said
    assert "a material is made with map: undefined" in said[7] and "map: undefined" not in " ".join(said[:7]), said
    place = next(x["at"][0] for x in seen[6]["quiet"] if "0 pieces" in x["what"])
    assert "rows.length" in pages[6].splitlines()[place - 1] and f"line {place}" in seen[6]["values"]


def test_a_repair_cannot_run_on_without_an_end_and_a_name_used_twice_shows_where_it_is_called(tmp_path):
    agent = agent_with(tmp_path, "x")
    seen = []

    async def stream(*a, **k):
        seen.append(agent._reply_cap)
        return "x"
    agent._stream = stream
    asyncio.run(first_draft._ask(agent, prefill="", stage="fix"))
    asyncio.run(first_draft._ask(agent, prefill="", stage="first_build"))
    assert seen == [9000, 0]
    from tools import LiveBrowser
    html = "<html><body><canvas></canvas>\n<script>\nfunction frame() {}\nvar frame = 5;\nrequestAnimationFrame(frame);\n</script></body></html>"

    async def look():
        browser = LiveBrowser()
        await browser.start()
        try:
            return await glance.glance(browser, tmp_path / "p.html", html)
        finally:
            await browser.close() if hasattr(browser, "close") else None
    report = asyncio.run(look())
    assert "not of type 'Function'" in report["page_errors"][0] and report["call_path"][0] == 5


def test_a_crash_inside_the_library_names_the_line_and_the_object(tmp_path):
    from tools import LiveBrowser
    (tmp_path / "browser-libs").mkdir()
    (tmp_path / "browser-libs/three-game-r160.min.js").write_bytes((ROOT / "game-helpers/three/three-game-r160.min.js").read_bytes())
    html = SPACE.replace("./three", "./browser-libs/three").replace("let t = 0;", "let t = 0; s.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.MeshLambertMaterial({ map: document.createElement('canvas') })));")

    async def look():
        browser = LiveBrowser()
        await browser.start()
        try:
            return await glance.glance(browser, tmp_path / "p.html", html)
        finally:
            await browser.close() if hasattr(browser, "close") else None
    report = asyncio.run(look())
    note = first_draft.what_is_wrong(html, report)
    assert "Mesh with PlaneGeometry" in note and "HTMLCanvasElement as map" in note and report["call_path"][0] == 9, note


def test_a_start_with_the_face_to_a_wall_and_burnt_out_light_count(tmp_path):
    from tools import LiveBrowser
    (tmp_path / "three-game-r160.min.js").write_bytes((ROOT / "game-helpers/three/three-game-r160.min.js").read_bytes())
    wall = SPACE.replace("cam.position.set(0, 3, 6);", """cam.position.set(0, 2, -5);
const w = new THREE.Mesh(new THREE.BoxGeometry(30, 9, 1), new THREE.MeshLambertMaterial({ color: 0x884422 })), v = w.clone(); w.position.z = -7; v.position.z = 40; s.add(w, v);""")

    async def look(*pages):
        browser = LiveBrowser()
        await browser.start()
        try:
            return [await glance.glance(browser, tmp_path / "p.html", page) for page in pages]
        finally:
            await browser.close() if hasattr(browser, "close") else None
    said = [" ".join(x["what"] for x in r["quiet"] if x["kind"] == "view") for r in asyncio.run(look(
        wall, wall.replace("Math.sin(t) * .1", "Math.PI"), SPACE.replace("0x888888, 2)", "0xffffff, 60)").replace("0x55aa33", "0xffffff")))]
    assert "face to a wall" in said[0] and "the free way is camera yaw" in said[0], said[0]
    assert "face to a wall" not in said[1] and "plain white" in said[2], said


def test_a_shooter_that_starts_in_the_wrong_place_or_has_only_walls_is_told_why(tmp_path):
    from tools import LiveBrowser
    (tmp_path / "three-game-r160.min.js").write_bytes((ROOT / "game-helpers/three/three-game-r160.min.js").read_bytes())
    head, tail = SPACE.partition("const m = ")[0], "\n" + SPACE[SPACE.index("let t = 0;"):].replace("Math.sin(t) * .1", "TURN")
    level = head + """const solid = (x, z) => SOLID, tile = new THREE.BoxGeometry(2, .3, 2), block = new THREE.BoxGeometry(2, 3, 2), o = new THREE.Object3D();
const M = c => new THREE.MeshLambertMaterial({ color: c }), F = new THREE.InstancedMesh(tile, M(0x55aa33), 400), W = new THREE.InstancedMesh(block, M(0x995533), 400); let f = 0, w = 0;
for (let z = 0; z < 20; z++) for (let x = 0; x < 20; x++) { const s = solid(x, z); o.position.set(x * 2 + 1, s ? 1.5 : -.15, z * 2 + 1); o.updateMatrix(); if (s) W.setMatrixAt(w++, o.matrix); else { F.setMatrixAt(INDEX, o.matrix); f++; } }
F.count = f && INDEX + 1; W.count = w; s.add(F, W); cam.position.set(PLACE);""" + tail

    def page(solid="x < 1 || z < 1 || x > 18 || z > 18 || x === 9 && z !== 4", index="f", place="7, 1.6, 30", turn="0"):
        return level.replace("SOLID", solid).replace("INDEX + 1", "f" if index == "f" else index + " + 1").replace("INDEX", index).replace("PLACE", place).replace("TURN", turn)

    async def look(*pages):
        browser = LiveBrowser()
        await browser.start()
        try:
            return [await glance._early(browser._page, tmp_path / "p.html", x, True) for x in pages]
        finally:
            await browser.close() if hasattr(browser, "close") else None
    right, one, full, shut, beside = (" ".join(x["what"] for x in r) for r in asyncio.run(look(
        page(), page(index="0"), page(solid="true"), page(solid="x < 12 && !(x === 3 && z === 15)"), page(place="-.6, 1.6, 30"))))
    assert not right, right
    assert "the index only went from 0 to 0" in one, one
    assert "400 wall pieces fill the whole area" in full, full
    assert "shut in" in shut, shut
    assert "starts beside it" in beside and "this start is good: x " in beside, beside


def test_a_page_that_went_round_in_a_circle_goes_on_from_before_it():
    lines = "\n".join(f"let v{i} = {i};" for i in range(12))
    reply = "<html_file>\n<html><script>\n" + lines + "\nif (a) {}" + "\nelse if (b) {}\n" * 60 + "else if"
    assert first_draft.cut(reply, 0).rstrip().endswith("if (a) {}")
    assert first_draft.cut(reply.split("if (a)")[0], 0).endswith("let v10 = 10;")


def test_an_empty_playfield_tells_which_lines_are_skipped_in_every_frame(tmp_path):
    from tools import LiveBrowser
    html = """<html><body style="margin:0"><canvas hidden width="1920" height="1080"></canvas><canvas id="c" width="960" height="600"></canvas><script>
const icons = "🚀🌎🌌🌟🎯🪐🌠🌍🌙🔥"; const x = c.getContext("2d"), seen = new Uint8Array(100); let t = 0;
for (let i = .5; i < 9; i++) seen[i] = 1;
function render() {
  x.fillStyle = "#06080f"; x.fillRect(0, 0, 960, 600);
  for (let i = 0; i < 100; i++) {
    if (!seen[i]) continue;
    x.fillStyle = "#a80"; x.fillRect(i % 10 * 90, (i / 10 | 0) * 60, 80, 50);
  }
  x.fillStyle = "#fff"; x.fillRect(400 + Math.sin(t += .1) * 9, 300, 14, 14);
}
function loop() { render(); requestAnimationFrame(loop); }
loop();
</script></body></html>"""

    async def look(*pages):
        browser = LiveBrowser()
        await browser.start()
        try:
            return [await glance.glance(browser, tmp_path / "p.html", page) for page in pages]
        finally:
            await browser.close() if hasattr(browser, "close") else None
    empty, full_ = asyncio.run(look(html, html.replace("let i = .5", "let i = 0")))
    note = first_draft.unseen(html, empty["quiet"], None, empty["scene"])
    assert "playfield is empty" in note and "line 7 is `if (!seen[i]) continue;`" in note and "helper whose parameters" not in note, note
    assert not any(x["kind"] == "bare" for x in full_["quiet"])


def test_click_samples_can_move_between_previews():
    def preview(hit, count, complete=None):
        samples = [f"Click{i}" for i in range(count)]
        responses = {"ArrowLeft": ["x"]}
        if hit is not None:
            responses[f"Click{hit}"] = ["selected"]
        check = dict(ran=True, any_change=True, keys_tried=["ArrowLeft", *samples], responsive_evidence=responses)
        if complete is not None:
            check["click_sweep_complete"] = complete
        return dict(GOOD, input_test=check)

    center, corner = preview(0, 1), preview(5, 6)
    assert not first_draft.worse(center, corner)
    assert not first_draft.worse(corner, center)
    assert "Click" in first_draft.worse(corner, preview(None, 5, True))
    assert not first_draft.worse(center, preview(None, 4, False))
    assert not first_draft.worse(center, preview(None, 4))  # older report, unknown coverage
    assert not first_draft.worse(center, preview(None, 0))
    assert "Click5" in corner["input_test"]["responsive_evidence"]


def test_improvement_preserves_each_retested_control(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_FIRST_DRAFT", "grow")

    def played(tried, responses):
        return dict(GOOD, input_test=dict(ran=True, any_change=True, keys_tried=tried,
                                         responsive_evidence=responses))

    keys = ["ArrowLeft", "ArrowRight"]
    before = played(keys, {"ArrowLeft": ["x"], "ArrowRight": ["x"]})
    after = played(keys, {"ArrowRight": ["x"]})
    agent = agent_with(tmp_path, EDIT, reports=[before, after])
    original = page(ROWS)
    assert improve(agent, original) == original
    assert "ArrowLeft" in agent.said[-1]["reason"]
    assert len(agent.tested) == 2
    # A shorter sweep or an older report cannot establish a lost response.
    assert not first_draft.worse(before, played(["ArrowRight"], {"ArrowRight": ["x"]}))
    assert not first_draft.worse(before, GOOD)
    assert not first_draft.worse(before, before)


def test_continuation_preserves_repeated_data_and_closing_braces():
    for row in ['"0000000000",', "[0,0,0,0],", "}", "</div>"]:
        prefix = "<html_file>\n<html>\n<script>\n" + (row + "\n") * 10
        assert first_draft.cut(prefix + "partial", 0) == prefix.rstrip()


def test_crash_feedback_shows_the_original_page_without_browser_probes(tmp_path):
    from tools import LiveBrowser

    path = tmp_path / "preview.html"
    html = """<!doctype html><html><body><script>
function project(v) {
  return v.x; // café
}
project(null);
</script></body></html>"""

    async def look():
        browser = LiveBrowser()
        await browser.start()
        try:
            return await glance.glance(browser, path, html)
        finally:
            await browser.close()

    report = asyncio.run(look())
    assert path.read_text(encoding="utf-8") == html
    assert report["call_path"] == [3, 5]
    note = first_draft.what_is_wrong(html, report)
    assert "> 3:   return v.x; // café" in note and "> 5: project(null);" in note
    assert "__tg_" not in note


def test_a_crash_shows_what_the_variables_held(tmp_path):
    from tools import LiveBrowser
    html = """<html><body><canvas id="c" width="960" height="600"></canvas><script>
const x = c.getContext("2d"), bank = { run: [1, 2, 3, 4] }, G = { time: 0, pose: "run" }; let last = performance.now();
function draw() {
  const list = bank[G.pose];
  const f = Math.floor(G.time * 8) % 4;
  x.fillRect(0, 0, list[f].toFixed(1), 5);
}
function loop(now) { G.time += (now - last) / 1000; last = now; draw(); requestAnimationFrame(loop); }
requestAnimationFrame(loop);
</script></body></html>"""

    async def look():
        browser = LiveBrowser()
        await browser.start()
        try:
            first = await glance.glance(browser, tmp_path / "p.html", html)
            sound = html.replace("G.time += (now - last)", "G.time += Math.max(0, now - last)")
            return first, await glance.glance(browser, tmp_path / "p.html", sound), await glance.glance(browser, tmp_path / "p.html", sound.replace("list[f].toFixed(1)", "list[f] * G.size"))
        finally:
            await browser.close() if hasattr(browser, "close") else None
    report, sound, quiet = asyncio.run(look())
    note = first_draft.what_is_wrong(html, report)
    assert "f = -1" in note and "list = Array(4)" in note and "G.time = -0.0" in note and "in draw()" in note, note
    note = first_draft.unseen(html, quiet["quiet"], None, None, quiet["values"])
    assert "This draws nothing" in note and "G.size = undefined" in note, note
    assert not sound["page_errors"] and "values" not in sound                    # and the browser is free again


def test_a_playfield_too_high_for_the_window_is_told_its_size_and_cards_are_no_fault(tmp_path):
    from tools import LiveBrowser
    html = """<html><body style="margin:0;text-align:center"><h1 style="margin:0">BOARD</h1><canvas id="c" width="900" height="900"></canvas><p style="margin:0">Arrow keys move</p>
<div style="position:absolute;left:5px;top:5px">K</div><div style="position:absolute;left:5px;top:5px">\u2660</div><script>
const x = c.getContext("2d"); let t = 0;
function loop() { t += .1; x.fillStyle = "#a80"; for (let i = 0; i < 9; i++) x.fillRect(i * 100, 90 * i, 90, 90); x.fillStyle = `hsl(${t * 40},80%,50%)`; x.fillRect(300, 100, 200, 200); requestAnimationFrame(loop); }
loop();
</script></body></html>"""

    async def look():
        browser = LiveBrowser()
        await browser.start()
        try:
            return await glance.glance(browser, tmp_path / "p.html", html)
        finally:
            await browser.close() if hasattr(browser, "close") else None
    report = asyncio.run(look())
    assert [x["kind"] for x in report["quiet"]] == ["window"], report["quiet"]
    note = first_draft.unseen(html, report["quiet"], None, report["scene"])
    assert "Leave the canvas' own width and height" in note and "One frame of your game in numbers" not in note


def test_a_page_that_hangs_does_not_take_the_next_pages_with_it(tmp_path):
    """Pac-Man 20261230: a ghost moved by steps of 0. The tab never came back and five good games after it counted as dead."""
    from tools import LiveBrowser
    page = """<!DOCTYPE html><html><body><canvas id="c" width="300" height="200"></canvas><script>
const x = document.getElementById('c').getContext('2d');
let t = 0;
function walk(rest) {
  while (rest > 0) {
    const step = Math.min(rest, STEP);
    rest -= step;
  }
}
function loop() { t++; if (t > 20) walk(5); x.fillStyle = '#123'; x.fillRect(0, 0, 300, 200); x.fillStyle = '#fc0'; x.fillRect(t % 250, 80, 40, 40); requestAnimationFrame(loop); }
loop();
</script></body></html>"""

    async def run():
        browser = LiveBrowser()
        await browser.start()
        try:
            return [await glance.glance(browser, tmp_path / "game.html", page.replace("STEP", x)) for x in ("0", "1")]
        finally:
            await browser.close()
    stuck, good = asyncio.run(run())
    assert "never ends" in stuck["page_errors"][0] and not stuck["alive"]
    told = first_draft.what_is_wrong(page.replace("STEP", "0"), stuck)
    assert "in walk()" in told and "rest = 5" in told and "has to change in every round" in told
    assert good["alive"] and not good["page_errors"]


def test_a_name_that_is_not_in_the_table_is_told_with_the_names_that_are(tmp_path):
    """Prince of Persia 20261230: 'idle' was asked for, 'idle0' was there. Three repairs guessed at the prefix."""
    from tools import LiveBrowser
    page = """<!DOCTYPE html><html><body><canvas id="c"></canvas><script>
const PICS = { g_idle0: { w: 4 }, g_walk0: { w: 5 } };
function pick() { return 'idle'; }
function paint(p) { return p.w; }
function draw() {
  paint(PICS['g_' + pick()]);
}
draw();
</script></body></html>"""

    async def run():
        browser = LiveBrowser()
        await browser.start()
        try:
            return await glance.glance(browser, tmp_path / "game.html", page)
        finally:
            await browser.close()
    told = first_draft.what_is_wrong(page, asyncio.run(run()))
    assert 'PICS has no "g_idle". It holds: g_idle0, g_walk0' in told


def test_a_stop_further_down_in_the_same_function_is_a_step_forward():
    page = "function draw() {\n  put(PICS['g_' + a()]);\n  put(PICS['h_' + b()]);\n}\nfunction a() { return 'idle'; }\nfunction put(p) { return p.w; }\n"
    first, second = {"call_path": [6, 2]}, {"call_path": [6, 3]}
    fixed = page.replace("'idle'", "'idle0'")
    assert first_draft._further(page, first, fixed, second)
    assert not first_draft._further(page, first, fixed, first) and not first_draft._further(page, second, fixed, first)      # the same line, an earlier line
    own = page.replace("put(PICS['g_' + a()])", "put(PICS['x' + a()])")
    assert not first_draft._further(page, first, own, first)                       # the edit only wrote the line in another way
