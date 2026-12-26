"""/quick: a small, tested first version of a game in seconds. Off unless the player types it.

The studio of the fast engine (live.py, repair.py, kit.js beside brain_fast.py) writes the game with the
model that is already loaded: its checker stops the model at a slip and lets several players try the game.
Then the harness runs its own browser test and the session waits for feedback like any other.

The game's page stays small. The studio's library goes beside it as browser-libs/game-kit.js, the place this
harness already uses for three.js, and a comment in the page says how to use it. So every later prompt that
shows the file also shows the library's commands, and patches only ever touch the game.
"""
from __future__ import annotations

import asyncio
import re
import sys
import time
from html import escape
from pathlib import Path
from typing import Any, AsyncIterator, Callable

import fast_qwen
from durable_files import save_text

SECONDS = 45.0
KIT = "game-kit.js"
# What the harness reads from any game: window.state, with a mode for title, play and end.
STATE = """
function repeat_(n, f) { after(n, function () { f(); repeat_(n, f); }); }   // the studio writes this for every() outside update()
;(function () {   // for browser tests: the game's state S under its usual name, and which screen is shown
  function mode() { return __K.on ? 'title' : S.over ? (S.won ? 'won' : 'gameover') : 'playing'; }
  Object.defineProperty(window, 'state', { configurable: true, get: function () {
    if (S && !('mode' in S)) Object.defineProperty(S, 'mode', { configurable: true, get: mode, set: function (v) { Object.defineProperty(this, 'mode', { value: v, writable: true, enumerable: true, configurable: true }); } });
    return S;
  }, set: function (v) { Object.defineProperty(window, 'state', { value: v, writable: true, configurable: true }); } });
})();
"""
GUIDE = """This game uses the library browser-libs/game-kit.js. Keep the line that loads it and the final __run().
The library runs the loop and calls init() once and update() 60 times a second. It draws everything made with
add(), map() and board(), moves it by vx vy, and shows score, lives, start and end. All state lives in S.
Write no loop, no key listeners and no canvas setup. Your own picture for a noun: sprite('hero', (w, h) => ctx.drawImage(img, -w / 2, -h / 2, w, h)).
Free drawing: function draw() { ... } with ctx, on top of the rest."""


class Stopped(Exception):
    """The player ended the session."""


def studio(model: Any) -> Path:
    """The engine folder of a loaded fast model, if the studio's files are in it."""
    if not isinstance(model, fast_qwen.FastQwen) or model.closed:
        raise RuntimeError("/quick needs the model with the fast engine (a folder with fast_engine.json). Use /new.")
    if model.p.poll() is not None:
        raise RuntimeError("the fast engine has stopped. Use /new: it loads the model again.")
    engine = Path(str((fast_qwen.marker(model.model) or {}).get("engine", ""))).expanduser()
    for name in ("live.py", "repair.py", "kit.js", "CHEATSHEET.md", "brain_fast.py"):
        if not (engine / name).is_file():
            raise RuntimeError(f"/quick needs {name} in {engine}. Use /new.")
    return engine


def write(request: str, model: Any, stopped: Callable[[], bool], seconds: float = SECONDS) -> dict:
    """The studio's whole run: write, check, play, mend. Blocks; runs on the thread that owns the model."""
    engine = studio(model)
    if str(engine) not in sys.path:
        sys.path.append(str(engine))          # at the end: the harness's own modules come first
    import live
    from brain_fast import Remote

    class Shared(Remote):
        """The studio's writer on the engine that this session already has."""
        def __init__(self) -> None:
            self.buf: list = []

        def _call(self, name: str, *args: Any) -> Any:
            back, self.buf = sum(x is not None for x in self.buf), []
            if stopped():
                raise Stopped
            return model.studio(name, args, back)

    gen, t = Shared(), time.monotonic()
    try:
        with live.Watch(engine.parent, kit=engine / "kit.js") as watch:
            gen.memorise(live.prompt_parts("x")[0].strip())
            made = live.make(request, gen, watch, seconds=seconds)
    finally:
        if not model.closed and model.p.poll() is None:
            model.studio("end")               # gives the engine's memory of this run back
    return {**made, "seconds": round(time.monotonic() - t, 1)}


def commands(engine: Path) -> str:
    """The studio's sheet without its opening line and its example answers."""
    sheet = (engine / "CHEATSHEET.md").read_text(encoding="utf-8")
    return sheet.split("\n\n", 1)[-1].split("\nTwo shapes of an answer")[0].strip()


def page(code: str, title: str, sheet: str) -> str:
    """The game as the later turns see and patch it."""
    said = re.search(r"\btitle\(\s*(['\"`])(.*?)\1", code)
    code = re.sub(r"(?m)^function repeat_\(n, f\) \{ after\(.*\n?", "", code)      # stands in the library, see STATE
    note = f"{GUIDE}\n\n{sheet}".replace("--", "- -")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(said[2] if said else title)}</title>
<style>
html,body{{margin:0;height:100%;overflow:hidden;background:#0c0e1e;display:grid;place-items:center}}
canvas{{width:min(97vmin,860px);aspect-ratio:1;border-radius:14px}}
</style>
</head>
<body>
<!--
{note}
-->
<canvas id="c" width="480" height="480"></canvas>
<script src="./browser-libs/{KIT}"></script>
<script>
{code.strip().replace("</script", "<" + chr(92) + "/script")}
</script>
<script>__run();</script>
</body>
</html>
"""


def stage_kit(engine: Path, folder: Path) -> None:
    """The library beside the game. Always in its playing form, also in a browser that a test drives."""
    kit = (engine / "kit.js").read_text(encoding="utf-8").replace("!!navigator.webdriver", "false") + STATE
    (folder / "browser-libs").mkdir(parents=True, exist_ok=True)
    save_text(folder / "browser-libs" / KIT, kit)


async def first_version(agent: Any, request: str) -> AsyncIterator[Any]:
    """Version 1 of a session, with the events of an ordinary run. Feedback then continues it as usual."""
    from agent import AgentEvent

    event = lambda *a: agent._record(AgentEvent(*a))
    from backend import MLXBackend
    agent._goal, model = request, MLXBackend._loaded_vlm_model
    yield event("phase", "quick first version")
    yield event("activity", "streaming", {"label": "quick first version"})
    try:
        engine = studio(model)
        made = await asyncio.get_running_loop().run_in_executor(
            MLXBackend._get_mlx_executor(), write, request, model, lambda: agent._user_force_done)
        if broken := [f["saw"] for f in made["result"]["fails"] if "load" in f["rule"]]:
            raise RuntimeError(f"no working game came out of it ({broken[0][:200]})")
    except Stopped:
        yield event("activity", "idle")
        yield event("done", "Stopped before a first version was finished.")
        return
    except Exception as e:  # noqa: BLE001 - the ordinary way is always open
        agent._trace({"kind": "quick_failed", "error": f"{type(e).__name__}: {e}"[:500]})
        yield event("activity", "idle")
        yield event("error", f"No quick version: {e}")
        return
    yield event("activity", "idle")
    n, fails = made["numbers"], made["result"]["fails"]
    agent._trace({"kind": "quick_first_version", "seconds": made["seconds"], "numbers": n, "story": made["story"],
                  "passed": made["result"]["passed"], "fails": [f["saw"] for f in fails]})
    yield event("info", f"written and played by the studio in {made['seconds']:.0f} s ({n['tokens']} tokens): "
                + ("its players found no fault" if made["result"]["passed"] else "it plays, but " + fails[0]["saw"][:200]))

    html = page(made["code"], agent.out_path.stem, commands(engine))
    agent.out_path.parent.mkdir(parents=True, exist_ok=True)
    stage_kit(engine, agent.out_path.parent)
    save_text(agent.out_path, html)
    agent._current_file, snap = html, agent._save_snapshot(html)
    agent._last_materialized_iter = 1
    plan = "\n".join(re.findall(r"^// ?(.+)$", made["code"].split("function ", 1)[0], re.M)[:8])
    agent._messages = [
        {"role": "system", "content": agent._p.build_system_prompt(request, model_class=agent._system_prompt_class())},
        {"role": "user", "content": request},
        {"role": "assistant", "content": f"<plan>\n{plan}\n</plan>\nThe first version is on disk. It uses browser-libs/{KIT}; "
                                         "the comment in the file lists the library's commands."},
    ]
    yield event("code", str(agent.out_path), {"size": len(html), "snapshot": str(snap) if snap else None})

    if agent.browser is not None:
        report = await agent.browser.load_and_test(
            agent.out_path, screenshot_path=snap.with_suffix(".png") if snap else None, goal=request)
        text = agent._format_report_for_model(report)
        agent._previous_report, agent._previous_report_ok = report, bool(report.get("ok"))
        agent._last_test_report, agent._last_report_summary, agent._last_tested_iter = report, text, 1
        if report.get("ok"):
            agent._save_best(html)
        yield event("test", text, report)
    yield event("done", "First version ready. Play it, then type what should change.")
