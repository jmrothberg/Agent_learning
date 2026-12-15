"""P800 uses one board contract through generation, repair and native play."""

import asyncio
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from agent import GameAgent
from chat import CodingBoxApp
from p800 import machine_root, plan_probes, preview_path


def test_versioned_logic_collections_crossing_into_drawing_script():
    from p800 import logic_boundary_warning
    source = '''<script data-ku5p-logic>"use ku5p 1";
    function sizes(k) { if (k) return [1,2]; return [3,4]; }
    function stats() { return {x: 7}; }
    function width() { return sizes(1)[0]; }
    </script>'''
    assert not logic_boundary_warning(source + "<script>draw(width())</script>")
    assert not logic_boundary_warning(source + "<script>/* sizes(1) */ draw(geometry.stats())</script>")
    assert not logic_boundary_warning(source.replace("data-ku5p-logic", "") + "<script>sizes(1)</script>")
    warning = logic_boundary_warning(source + "<script>function play(){draw(stats().x,sizes(1)[1])}</script>")
    assert "sizes" in warning and "stats" in warning and "width" not in warning
    source = """<script data-ku5p-logic>
    function makeList(){var rows=[]; rows.push({x:3}); return rows;}
    function count(){var out=[]; out=out.length; return out;}
    function first(){var a=[4]; return a[0];}
    </script><script>draw(makeList(),count(),first())</script>"""
    warning = logic_boundary_warning(source)
    assert "makeList" in warning and "count" not in warning and "first" not in warning


@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_runtime_follows_agent_learning(platform, tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("JMR_KU5P_ROOT", str(tmp_path / "old checkout"))
    expected = Path(__file__).resolve().parents[1] / "p800_runtime"
    assert machine_root() == expected
    assert (expected / "tools/p800_preview.py").is_file()


@pytest.mark.parametrize("p800_mode", [True, False])
def test_stream_passes_p800_mode_to_backend(tmp_path, p800_mode):
    from ollama_io import StreamResult

    requests = []

    class Backend:
        info = SimpleNamespace(name="vllm", model="fixture", endpoint="http://fixture")

        async def is_vlm(self):
            return False

        async def stream_chat(self, messages, *, options, **kwargs):
            requests.append(options)
            return StreamResult("reply", 1, 0.1, False)

    agent = GameAgent(model="fixture", backend=Backend(), out_path=tmp_path / "test.html")
    agent._p800_mode = p800_mode
    agent._messages = [{"role": "user", "content": "Start the game"}]
    asyncio.run(agent._stream(None, stage="first_build"))
    assert requests[0]["_stage"] == "first_build"
    assert requests[0].get("_p800_mode", False) is p800_mode


@pytest.mark.parametrize("reason", ["looped", "stalled"])
def test_p800_reports_the_stage_and_backend_stop_signal(tmp_path, reason):
    from ollama_io import StreamResult

    class Backend:
        info = SimpleNamespace(name="mlx-server", model="fixture", endpoint="http://fixture")

        async def stream_chat(self, messages, **kwargs):
            return StreamResult("", 0, 37.5, stalled=True, looped=reason == "looped",
                                thinking_tokens=2)

    agent = GameAgent(backend=Backend(), out_path=tmp_path / "CHECK.html")
    agent._p800_mode = True
    trace = []
    agent._trace = trace.append

    async def run():
        return [event async for event in agent.run("Test movement", plan_only=True)]

    events = asyncio.run(run())
    assert events[-1].kind == "error" and f"p800_plan {reason}" in events[-1].text
    assert next(row for row in trace if row["kind"] == "p800_stream_diagnostic") == {
        "kind": "p800_stream_diagnostic", "stage": "p800_plan", "reason": reason, "detail": None,
        "duration_s": 37.5, "content_chunks": 0, "thinking_chunks": 2,
    }


def test_plan_accepts_expanded_canvas_size_and_preserves_input_check():
    plan = """<probes>[
      {"name":"size","expr":"p800.canvas.width === 800 && p800.canvas.height === 600"},
      {"name":"input","controls":["Space",3],"expr":"state.bullets.length > 0"}
    ]</probes>"""
    assert plan_probes(GameAgent, plan) == [
        {"name": "size", "expr": "p800.canvas"},
        {"name": "input", "controls": ["Space", 3], "expr": "state.bullets.length > 0"},
    ]
    other_size = plan_probes(GameAgent, plan.replace("=== 800", "=== 640"))
    assert "=== 640" in other_size[0]["expr"]
    assert other_size[1]["controls"] == ["Space", 3]


@pytest.mark.parametrize("plan_limit", [None, "4096"])
def test_p800_planning_uses_only_the_selected_category_replay_guidance(tmp_path, monkeypatch, plan_limit):
    from p800 import run_game

    if plan_limit is None:
        monkeypatch.delenv("PLAN_MAX_TOKENS", raising=False)
    else:
        monkeypatch.setenv("PLAN_MAX_TOKENS", plan_limit)
    messages = []

    class Backend:
        info = SimpleNamespace(name="ollama", model="fixture")

        async def stream_chat(self, prompt, **kwargs):
            messages.append((prompt[-1]["content"], kwargs["options"].get("max_tokens")))
            return SimpleNamespace(text=('<plan>Play pinball.</plan><probes>'
                                         '[{"name":"launch","expr":"state.launched","controls":["Space",1]}]'
                                         '</probes>'))

    async def plan():
        agent = GameAgent(backend=Backend(), out_path=tmp_path / "PINBALL.html")
        return [event async for event in run_game(agent, "Launch with Space. Game class: pinball.", plan_only=True)]

    assert any(event.kind == "plan" for event in asyncio.run(plan()))
    (task, limit), = messages
    assert limit == (int(plan_limit) if plan_limit else None)
    assert "Launch with Space." in task
    assert "Game class: pinball" not in task
    assert task.endswith("Return only the requested planning tags.")
    assert "Optional category ideas, when relevant" in task
    assert "while its own key is held, and after release" in task
    assert "Reach the lift" not in task
    assert "ctx." not in task


@pytest.mark.parametrize("resume", [False, True])
@pytest.mark.parametrize("closing", ["</probes>", ""])
def test_p800_recovers_only_the_malformed_check_when_other_controls_are_present(tmp_path, resume, closing):
    from p800 import run_game

    stages = []
    saved_plan = (
        '<probes>[{"name":"start","expr":"state.started","controls":["Space",1]},'
        '{"name":"restart","expr":"state.score === 0",'
        '"input":{"before_keys":["R"],"wait_until":"state.score === 0","frames":300}}]' + closing
    )
    replies = iter(([] if resume else [saved_plan]) + [
        '<probes>[{"name":"restart","expr":"state.ready","before":{"state.score":0},"controls":["R",2]},'
        '{"name":"unplanned","expr":"state.alive","controls":["J",1]}]</probes>',
    ])
    seed = tmp_path / "prior.html" if resume else None
    if seed:
        seed.write_text("<html><canvas></canvas></html>")

    class Backend:
        info = SimpleNamespace(name="ollama", model="fixture")

        async def stream_chat(self, prompt, **kwargs):
            stages.append(kwargs["options"]["_stage"])
            if stages[-1] == "p800_probe":
                task = prompt[-1]["content"]
                assert "state.score === 0" in task and "Space starts. R restarts." in task
                assert '"name": "start"' not in task and "<canvas>" not in task
            return SimpleNamespace(text=next(replies))

    async def plan():
        agent = GameAgent(backend=Backend(), out_path=tmp_path / "GAME.html", seed_file=seed)
        if resume:
            agent._p800_resume_plan = saved_plan
        return [event async for event in run_game(agent, "Space starts. R restarts.", plan_only=True)]

    plan = next(event.text for event in asyncio.run(plan()) if event.kind == "plan")
    checks = plan_probes(GameAgent, plan)
    assert plan.count("<probes>") == 1
    assert stages == (["p800_probe"] if resume else ["p800_plan", "p800_probe"])
    assert [(check["name"], check["controls"]) for check in checks] == [
        ("start", ["Space", 1]), ("restart", ["R", 2]),
    ]
    assert checks[1]["expr"] == "state.score === 0"


def test_category_playtest_with_compact_pointer_steps_needs_one_planning_turn(tmp_path):
    from p800 import run_game

    plan = """<probes>[
        {"name":"earn","controls":[["click",400,520,3]],"before":{"balance":"state.balance"},"expr":"state.balance > 0"},
        {"name":"buy","controls":[["tap",600,240,2]],"expr":"state.owned === 1"}
    ]</probes>"""
    calls = []

    class Backend:
        info = SimpleNamespace(name="ollama", model="fixture")

        async def stream_chat(self, messages, **kwargs):
            calls.append(messages[-1]["content"])
            return SimpleNamespace(text=plan)

    async def run():
        agent = GameAgent(backend=Backend(), out_path=tmp_path / "GAME.html")
        return [event async for event in run_game(agent, "Click to earn. Game class: idle-clicker.", plan_only=True)]

    saved = next(event.text for event in asyncio.run(run()) if event.kind == "plan")
    request, = calls
    assert "the displayed cost is affordable" in request and "flipper" not in request
    earn, buy = plan_probes(GameAgent, saved)
    assert earn["controls"] == [{"click": [400, 520]}, 3] and "state.balance" in earn["before"]
    assert buy["controls"] == [{"tap": [600, 240]}, 2]
    invalid = plan_probes(GameAgent, plan.replace("400,520", "810,520"))
    assert invalid[0].get("input_error")


def test_select_and_leave_target():
    app = CodingBoxApp.__new__(CodingBoxApp)
    app.agent = None
    app._log_info = lambda text: None
    app._update_status = lambda: None
    for alias in ("png800", "800png"):
        app._cmd_set_media(alias)
        assert app._p800_mode and not app._jmr_png_mode
        assert "/800png" in app._media_pipeline_status_label()
        app._cmd_set_media("640png")
        assert not app._p800_mode and app._jmr_png_mode
    app._cmd_set_media("on")
    assert not app._p800_mode and not app._simulator_mode


def test_p800_help_and_commands_offer_only_wait_or_auto():
    app = CodingBoxApp.__new__(CodingBoxApp)
    app.agent = None
    app._p800_mode = True
    app._run_profile = "local_manual"
    app._wait_mode_requested = True
    app._update_status = lambda: None
    app._update_mode_bar = lambda: None
    messages = []
    app._log = messages.append
    app._log_info = messages.append
    app._render_help_lines = messages.extend

    app._cmd_help()
    help_text = "\n".join(messages)
    assert "/mode wait" in help_text and "/mode auto" in help_text
    assert all(command not in help_text for command in ("/critic", "/architect", "/model2"))

    app._cmd_set_mode("auto")
    assert not app._wait_mode_requested
    app._cmd_set_mode("wait")
    assert app._wait_mode_requested

    app._cmd_set_model2 = lambda arg: pytest.fail("P800 tried to configure a sidecar")
    asyncio.run(app._handle_slash("/model2 secondary"))
    assert "P800 uses one model" in messages[-1]


def test_compiler_repair_with_native_game(tmp_path, monkeypatch):
    root = machine_root()
    public = tmp_path / "gallery" / "paddle"
    public.mkdir(parents=True)
    accepted = public / "PADDLE.HTML"
    accepted.write_text("previous accepted revision")
    from p800_library import source_record
    link = source_record(public)
    link.parent.mkdir(parents=True)
    link.symlink_to(tmp_path / "prior.html")
    published_preview = public.with_suffix(".p800.html")
    published_preview.write_text("previous accepted preview")
    monkeypatch.setenv("JMR_KU5P_PYTHON", str(tmp_path / "old interpreter"))
    guide = (root / "P800.md").read_text()
    html = re.search(r"```html\n(.*?)\n```", guide, re.S)[1]
    html = re.sub(r"(?m)^<!-- jmr-(?:toolbox|clean-ui):[^\n]+\n", "", html)
    logic = '<script data-ku5p-logic>"use ku5p 1";var tiles=new Uint8Array(400);tiles[399]=7;function tile(){return tiles[399];}</script>'
    metadata = ('<script id="card" type="application/json">{"card":"GAME.HTM"}</script>'
                '<script type="text/plain" id="card-label">GAME.HTM</script>')
    html = html.replace("<script>\nvar ctx", metadata + logic + "<script>\nvar ctx", 1)
    html = html.replace(
        "function frame() {",
        'var initialTime=Date.now(); var atlas=new Image(); atlas.src="jmr:spr:0";\nfunction frame() {\nctx.drawImage(atlas,0,0,4,4,799,100,-4,4);',
    )

    art_calls = []

    def generate(specs, directory, **kwargs):
        art_calls.append([spec["name"] for spec in specs])
        if len(art_calls) == 1:
            kwargs["errors"][specs[0]["name"]] = "fixture diffuser interrupted"
            return {}
        assert specs[0]["art_reference"] == "the requested paddle art"
        assert specs[0]["prompt"] == "red ship"
        assert "extra interface icons" not in specs[0]["prompt"]
        directory.mkdir()
        pose = directory / "ship_idle.png"
        sprite = Image.new("RGBA", (4, 4), "red")
        sprite.putpixel((0, 0), (0, 0, 0, 0))
        sprite.save(pose)
        return {specs[0]["name"]: pose}

    media_calls = []

    def run_media_job(fn, *args, **kwargs):
        media_calls.append(fn)
        return fn(*args, **kwargs)

    monkeypatch.setattr("p800.run_media_job", run_media_job)
    monkeypatch.setattr("p800.generate_assets", generate)
    probes = [
        {"name": "input", "expr": "p800.moveRight"},
        {"name": "tile", "expr": "tile() === 7"},
        {"name": "clock", "expr": "initialTime === 0 && Date.now() > initialTime"},
        {"name": "turn then reverse", "controls": ["ArrowLeft", 2, "ArrowRight", 2],
         "expr": "state.left === 0 && state.right === 1"},
        {"name": "holding left", "expr": "state.left === 1"},
        {"name": "position readout", "expr": "state.player.x"},
        {"name": "resident", "expr": "typeof tbSessionCommand==='function' && strByte('A',0)===65"},
        {
            "name": "sprite",
            "expr": "document.querySelector('canvas').getContext('2d')._b[100*800+797]===2",
        },
    ]
    import json

    plan = (
        "<plan>Paddle</plan><criteria>input moves</criteria><probes>"
        + json.dumps(probes)
        + "</probes>"
    )
    plan += '<assets>[{"name":"ship_idle.png","size":"32x32","view":"overhead, nose toward screen top","visual prompt":"red ship"}]</assets>'
    plan += '<art_reference>Scene with extra interface icons</art_reference>'
    calls = []
    request_options = []

    class Backend:
        info = SimpleNamespace(name="ollama", model="fixture")

        async def stream_chat(self, messages, **kwargs):
            calls.append(messages)
            request_options.append(kwargs["options"])
            replies = [
                plan,
                "<html_file>" + html.replace("ctx.fillRect(0, 22, 800, 578)", "ctx.createPattern(0,0,0,0,0,8)") + "</html_file>",
                "<patch>\n<<<<<<< SEARCH\n"
                + next(line for line in html.splitlines() if "ctx.fillRect(0, 22" in line).replace(
                    "ctx.fillRect(0, 22, 800, 578)", "ctx.createPattern(0,0,0,0,0,8)"
                )
                + "\n=======\n"
                + next(line for line in html.splitlines() if "ctx.fillRect(0, 22" in line)
                + "\n>>>>>>> REPLACE\n</patch>",
            ]
            return SimpleNamespace(text=replies[len(calls) - 1])

    async def run():
        agent = GameAgent(
            model="fixture", backend=Backend(), out_path=tmp_path / "PADDLE.HTML", max_iters=2
        )
        agent._p800_mode = True
        agent._p800_public_folder = public
        goal = "Paddle game.\nReference game: Pong. Art reference: the requested paddle art. Game class: paddle-ball."
        return [ev async for ev in agent.run_with_restarts(goal)]

    events = asyncio.run(run())
    checks = [ev for ev in events if ev.kind == "test"]
    assert [e.data["ok"] for e in checks] == [False, True], [e.text for e in events]
    assert checks[0].data["p800_review"]["failure"] == "board"
    review = checks[-1].data["p800_review"]
    assert (review["preview"], review["board"], review["exported"]) == ("ready", "passed", True)
    assert review["board_first_input"] == "ArrowRight"
    assert (review["passed"], review["unconfirmed"], review["unusable"]) == (6, 1, 1)
    assert [f["label"] for f in review["frames"]] == ["Opening", "input", "turn then reverse"]
    for frame in review["frames"]:
        with Image.open(frame["path"]) as image:
            assert image.size == (800, 600)
            assert image.convert("RGB").getbbox()
    assert "returned a value instead of true or false" in checks[-1].text
    assert media_calls == [generate, generate]
    assert len(art_calls) == 2 and art_calls[0] == art_calls[1]
    assert any(e.kind == "info" and "Retrying missing sprite" in e.text for e in events)
    assert "createPattern" in calls[2][1]["content"]
    assert "function paddleOffset(" not in calls[1][0]["content"]
    assert "PADDLE.HTM on the card and the game's requested name on screen" in calls[1][0]["content"]
    assert all("<!DOCTYPE" not in messages[0]["content"] for messages in calls)
    assert len(calls) == 3
    for call in calls:
        assert "Paddle game." in call[1]["content"]
        assert "Art reference: the requested paddle art." in call[1]["content"]
        assert "Reference game: Pong." in call[1]["content"]
    assert [options.get("_p800_retry", False) for options in request_options] == [False, False, False]
    packed = next(line.split(": ", 1)[1] for line in calls[1][1]["content"].splitlines()
                  if line.startswith("Packed sprites"))
    assert json.loads(packed) == [{"src": "jmr:spr:0", "crops": {"ship_idle_png": [0, 0, 4, 4]}}]
    assert "named pose or scene" in calls[1][1]["content"]
    assert "first playable screen" not in calls[1][1]["content"]
    assert not any("turn then reverse" in note for note in checks[-1].data["soft_warnings"])
    assert any("holding left" in note for note in checks[-1].data["soft_warnings"])
    assert "<probes>" in calls[0][0]["content"]
    assert "<!DOCTYPE html>" not in calls[1][1]["content"]
    assert "<<<<<<< SEARCH, =======, and >>>>>>> REPLACE" in calls[2][1]["content"]
    assert "<patch>, <<<<<<< SEARCH, =======, >>>>>>> REPLACE and </patch>" in calls[2][0]["content"]
    assert "exact original text" not in calls[2][0]["content"]
    assert "For a focused change, return exact <patch> edits" in calls[2][1]["content"]
    assert "For a broader repair, return the complete corrected document in <html_file>" in calls[2][1]["content"]
    assert "\n<<<<<<< SEARCH\n" not in calls[2][1]["content"]
    for messages in calls:
        assert not any(limit in messages[0]["content"] for limit in ("49,152", "2,048", "128 items", "32 fields"))
    assert "rows 22–599" in calls[1][0]["content"]
    assert "tbSessionFrame" not in calls[0][0]["content"]
    assert all("tbSessionFrame" in m[0]["content"] and "<probes>" not in m[0]["content"] for m in calls[1:])
    for messages in calls:
        assert "## Maintainer handoff" not in messages[0]["content"]
    assert events[-1].kind == "done"
    assert preview_path(tmp_path / "PADDLE.HTML").is_file()
    export = tmp_path / "for_storage"
    assert str(public) in events[-1].text
    assert (export / "PADDLE.HTML").read_bytes() == (tmp_path / "PADDLE.HTML").read_bytes()
    exported_source = (export / "PADDLE.HTML").read_text()
    assert "<!-- jmr-toolbox: resident-v2 -->" in exported_source
    assert "<!-- jmr-clean-ui: session-v3-explicit -->" in exported_source
    assert (export / "PADDLE.ARTX").stat().st_size > 0
    assert checks[-1].data["p800_run_status"] == "passed"
    assert accepted.read_text() == exported_source
    assert published_preview.read_bytes() == preview_path(tmp_path / "PADDLE.HTML").read_bytes()
    assert (tmp_path / "p800-improvement-notes.md").is_file()

@pytest.mark.parametrize("wait", [True, False])
def test_partial_source_and_player_feedback(tmp_path, monkeypatch, wait):
    import p800

    guide = (machine_root() / "P800.md").read_text()
    game = re.search(r"```html\n(.*?)\n```", guide, re.S)[1]
    first, separator, rest = game.partition("var state = ")
    assert separator
    prefix = first + separator
    saved = []

    async def validate(source, *args, **kwargs):
        saved.append(source.read_text())
        kwargs["observe"]({"kind": "p800_board_check", "model_status": "passed"})
        kwargs["observe"]({"kind": "p800_browser_ready"})
        return []

    monkeypatch.setattr(p800, "validate", validate)
    replies = iter([
        '<plan>Play with arrows</plan><probes>[{"name":"right","expr":"p800.moveRight"}]</probes>',
        "<html_file>" + prefix,
        "<continuation>var state = " + rest + "</html_file></continuation>",
        "<html_file>" + game + "</html_file>",
    ])
    calls = []

    class Backend:
        info = SimpleNamespace(name="ollama", model="fixture")
        async def stream_chat(self, messages, **kwargs):
            calls.append(messages)
            return SimpleNamespace(text=next(replies))

    async def play():
        agent = GameAgent(model="fixture", backend=Backend(), out_path=tmp_path / "PADDLE.HTML", max_iters=1 if wait else 2)
        agent._p800_mode = True
        agent.set_step_mode(wait)
        events = []
        async for event in agent.run_with_restarts("Paddle game"):
            events.append(event.kind)
            if event.kind == "await_user":
                if events.count("await_user") == 1:
                    agent.add_user_feedback("I would like the score to be easier to read.")
                else:
                    agent.signal_step_continue()
            if not wait and event.kind == "test" and events.count("test") == 1:
                agent.add_user_feedback("I would like the score to be easier to read.")
        return events

    events = asyncio.run(play())
    assert events.count("await_user") == (2 if wait else 0) and events[-1] == "done"
    assert len(saved) == 2 and saved[0] == saved[1]
    assert "var state = " in calls[2][1]["content"]
    assert "I would like the score to be easier to read." in calls[3][1]["content"]
    assert "This revision passed KU5P and opened in Chrome" in calls[3][1]["content"]
    assert "complete corrected document in <html_file>" not in calls[3][1]["content"]


@pytest.mark.parametrize(("failure", "resume"), [
    ("movement", False), ("state", False), ("movement", True), ("sample", True), ("opening", True), ("hold", True),
])
def test_auto_records_failed_controls_on_running_game(tmp_path, failure, resume):
    guide = (machine_root() / "P800.md").read_text()
    fixed = re.search(r"```html\n(.*?)\n```", guide, re.S)[1]
    plan = '<plan>Paddle</plan><probes>[{"name":"Right moves paddle","expr":"p800.moveRight"}]</probes>'
    if failure == "sample":
        broken = fixed
        fixed = fixed.replace("score:0", "score:0, startX:704")
        plan = ('<probes>[{"name":"Right moves paddle","before":"state.startX",'
                '"expr":"state.player.x > before","controls":["ArrowRight",4]}]</probes>')
    elif failure == "state":
        broken = re.sub(r"\bstate\b", "gameState", fixed)
        plan = ('<probes>[{"name":"opening","expr":"state.score === 0"},'
                '{"name":"Right moves paddle","expr":"p800.moveRight"}]</probes>')
    elif failure in ("opening", "hold"):
        broken = fixed.replace("state.score = 0", "state.score = 9")
        plan = ('<probes>[{"name":"Opening score is zero","expr":"state.score === 0"},'
                '{"name":"Right moves paddle","expr":"p800.moveRight"}]</probes>')
    else:
        broken = fixed.replace("8 * (state.right - state.left)", "8 * (0 - state.left)")
    assert fixed != broken
    replies = iter(([] if resume else [plan, "<html_file>" + broken + "</html_file>"])
                   + ["<hold/>" if failure == "hold" else "<html_file>" + fixed + "</html_file>"])
    seed = tmp_path / "prior.html" if resume else None
    if seed:
        seed.write_text(broken)
    requests = []
    destination = tmp_path / "gallery" / "paddle"

    class Backend:
        info = SimpleNamespace(name="ollama", model="fixture")

        async def stream_chat(self, messages, **kwargs):
            requests.append(messages[-1]["content"])
            return SimpleNamespace(text=next(replies))

    async def run():
        agent = GameAgent(backend=Backend(), out_path=tmp_path / "PADDLE.HTML", max_iters=2, seed_file=seed)
        agent._p800_mode = True
        agent._p800_public_folder = destination
        if resume:
            agent._p800_resume_plan = plan
        agent.set_step_mode(False)
        return [event async for event in agent.run_with_restarts("Paddle game")]

    events = asyncio.run(run())
    reports = [event.data for event in events if event.kind == "test"]
    assert all(row["ok"] for row in reports)
    assert len(reports) == 1
    assert len(requests) == (0 if resume else 2)
    assert reports[0]["p800_run_status"] == "passed" and reports[0]["soft_warnings"]
    assert (tmp_path / "p800-improvement-notes.md").is_file()
    assert (destination / "PADDLE.HTML").read_bytes() == (tmp_path / "PADDLE.HTML").read_bytes()
    assert events[-1].kind == "done"


def test_auto_does_not_extend_iterations_for_new_compiler_errors(tmp_path, monkeypatch):
    guide = (machine_root() / "P800.md").read_text()
    html = re.search(r"```html\n(.*?)\n```", guide, re.S)[1]
    diagnostics = iter(["First compiler error", "Different compiler error"])

    async def validate(*args, **kwargs):
        raise ValueError(next(diagnostics))

    monkeypatch.setattr("p800.validate", validate)
    replies = iter([
        '<plan>Paddle</plan><probes>[{"name":"right","expr":"p800.moveRight"}]</probes>',
        "<html_file>" + html + "</html_file>",
        "<html_file>" + html + "</html_file>",
    ])

    class Backend:
        info = SimpleNamespace(name="ollama", model="fixture")

        async def stream_chat(self, messages, **kwargs):
            return SimpleNamespace(text=next(replies))

    async def run():
        agent = GameAgent(backend=Backend(), out_path=tmp_path / "PADDLE.HTML")
        agent._p800_mode = True
        agent.max_iters = 2
        return [event async for event in agent.run_with_restarts("Paddle game")]

    events = asyncio.run(run())
    assert [event.data["iteration"] for event in events if event.kind == "test"] == [1, 2]
    assert events[-1].kind == "error"
    assert "Different compiler error" in events[-1].text


@pytest.mark.parametrize(("wrapper", "oversized"), [("{}", False), ("```json\n{}\n```", False), ("{}", True)])
def test_roster_only_retry_accepts_json_without_asset_tags(tmp_path, wrapper, oversized):
    import json

    plan = '<plan>Paddle</plan><probes>[{"name":"right","expr":"p800.moveRight"}]</probes>'
    roster = '[{"name":"ship_idle","size":"32x32","view":"overhead, nose up","prompt":"red ship"}]'
    large = [{"name": f"bg_room_{i}", "size": "1024x1024", "prompt": f"Room {i}"} for i in range(17)]
    first = plan + "<assets>" + json.dumps(large) + "</assets>" if oversized else plan
    replies = iter([first, wrapper.format(roster)])
    requests = []

    class Backend:
        info = SimpleNamespace(name="ollama", model="fixture")

        async def stream_chat(self, messages, **kwargs):
            requests.append(messages[-1]["content"])
            return SimpleNamespace(text=next(replies))

    async def run():
        agent = GameAgent(backend=Backend(), out_path=tmp_path / "PADDLE.HTML")
        agent._p800_mode = True
        return [event async for event in agent.run(
            "Paddle game. Artwork method: generated PNGs.", plan_only=True
        )]

    events = asyncio.run(run())
    recovered = next(event.text for event in events if event.kind == "plan")
    assert plan in recovered and "<assets>" in recovered and roster in recovered
    assert not any(event.kind == "error" for event in events)
    if oversized:
        assert "17,825,792 pixels" in requests[1] and "16,776,448" in requests[1]
        assert "bg_room_16" in requests[1] and "bg_room" not in recovered


@pytest.mark.parametrize(("game_class", "camera"), [
    ("racing-perspective", "rear bumper"),
    ("3d-first-person", "behind it"),
])
def test_missing_image_view_is_completed_for_its_game_camera(tmp_path, game_class, camera):
    import json
    import p800
    from p800_sprites import drawing_prompt
    from assets import parse_assets_block

    rosters = [
        {"name": "idle", "prompt": "blue subject", "view": "rear view"},
        {"name": "moving", "prompt": "blue subject", "from_image": "idle"},
    ]
    plan = ('<probes>[{"name":"move","expr":"state.moved","controls":["ArrowUp",2]}]</probes>'
            '<assets>' + json.dumps(rosters) + '</assets>')
    requests = []

    class Backend:
        info = SimpleNamespace(name="ollama", model="fixture")

        async def stream_chat(self, messages, **kwargs):
            requests.append(messages)
            return SimpleNamespace(text=plan if len(requests) == 1 else '{"moving":"rear three-quarter view"}')

    async def run():
        agent = GameAgent(backend=Backend(), out_path=tmp_path / "GAME.html")
        return [event async for event in p800.run_game(agent, "Game class: " + game_class + ".", plan_only=True)]

    saved = next(event.text for event in asyncio.run(run()) if event.kind == "plan")
    assert len(requests) == 2
    for messages in requests:
        assert camera in messages[0]["content"]
    assert '"moving"' in requests[1][-1]["content"] and '"idle"' not in requests[1][-1]["content"]
    idle, moving = parse_assets_block(saved)
    assert idle["view"] == "rear view" and moving["from_image"] == "idle"
    for kind in ("scene", "tile", "sprite"):
        assert drawing_prompt(dict(moving, _p800_art=kind), white=True).startswith("rear three-quarter view.")


def test_p800_pose_and_control_requests_preserve_the_plan():
    import json
    from assets import parse_assets_block
    poses = [{"name": f"frog_hop{i}", "prompt": f"frog hop at angle {i}"} for i in range(70)]
    assert len(parse_assets_block("<assets>" + json.dumps(poses) + "</assets>", max_assets="all")) == 70
    action = {"name":"tile", "click":[220,215], "wait_until":"state.ready", "before":"state.buildings.length",
              "expr":"state.buildings.length > before"}
    typing = {"name":"word", "type_from":"state.target", "expr":"state.score > 0"}
    compact = {"name":"keys", "controls":["X", "Y", 3], "expr":"state.ready"}
    assert plan_probes(GameAgent, "<probes>" + json.dumps([action, typing, compact]) + "</probes>") == [
        action, typing, {**compact, "controls":["X", 3, "Y", 3]}]

def test_p800_recovers_complete_atlas_requests_without_list_punctuation():
    from assets import parse_assets_block
    from p800 import clean_asset_roster

    reply = ('<probes>[{"name":"opening","expr":"state.ready"}]</probes>\n<assets>\n'
             '{name:"idle",size:[32,48],prompt:"Standing pose with the words } { on a sign"}\n'
             '{name:"run",size:[32,48],prompt:"Running pose",from_image:"idle",}\n</assets>')
    fixed = clean_asset_roster(reply)
    idle, run = parse_assets_block(fixed, max_assets="all")
    assert fixed.split("<assets>")[0] == reply.split("<assets>")[0]
    assert idle["prompt"] == "Standing pose with the words } { on a sign"
    assert run["size"] == (32, 48) and run["from_image"] == "idle"
    xml = '<assets><asset name="run" size="32x48" from_image="idle" prompt="Running pose"/></assets>'
    assert parse_assets_block(clean_asset_roster(xml), max_assets="all") == [run]


def test_catalog_p800_class_examples_compile_on_target():
    import json
    import subprocess
    from prompt_library import load_prompt_library

    memory = Path(__file__).resolve().parents[1] / "memory" / "implementation_outlines.jsonl"
    recipes = {row["id"]: row["p800"] for line in memory.read_text().splitlines()
               if "p800" in (row := json.loads(line))}
    selected = {row["expect"]["outline"] for row in load_prompt_library()}
    assert selected <= recipes.keys()
    source = "\n".join(recipes[key]["example"] for key in sorted(selected))
    subprocess.run([sys.executable, "-c",
                    "from functional_model.compiler import compile_source; import sys; compile_source(sys.stdin.read())"],
                   input=source, text=True, cwd=machine_root(), check=True)

def test_continuation_can_echo_verified_function_without_duplicating_it():
    from p800 import join_continuation
    saved = "<html>\nfunction score(x) {\n  return x + "
    repeated = "function score(x) {\n  return x + 7;\n}\n</html>"
    assert join_continuation(saved, "<continuation>" + repeated + "</continuation>") == "<html>\n" + repeated
    with pytest.raises(ValueError):
        join_continuation(saved, repeated.replace("return x", "return y"))


def test_p800_repairs_missing_art_plan_before_code_generation(tmp_path):
    from prompt_library import get_prompt, effective_prompt
    current = []
    options = []
    responses = iter(["", "<plan>Maze and controls.</plan><assets>[]</assets>",
                      '<probes>[{"name":"unrequested","expr":"state.won"}]</probes>'
                      '<assets>[{name:"hero",size:"32x32",view:"overhead",prompt:"yellow hero, prompt: unchanged",},]</assets>',
                      '<probes>[{"name":"idle","expr":"state.ready"}]</probes>',
                      '<probes>[{"name":"move", "controls":["ArrowLeft", 4],'
                      ' "before":"state.player.x", "expr":"state.player.x < before"}]</probes>'])

    class Backend:
        info = SimpleNamespace(name="ollama", model="fixture")
        async def stream_chat(self, messages, **kwargs):
            current.append(messages)
            options.append(kwargs["options"])
            return SimpleNamespace(text=next(responses))

    async def play():
        import p800
        agent = GameAgent(model="fixture", backend=Backend(), out_path=tmp_path / "MAZE.html")
        agent._p800_mode = True
        return [e async for e in p800.run_game(agent, effective_prompt(get_prompt(4), p800_mode=True),
                                               plan_only=True)]

    events = asyncio.run(play())
    plan = next(e.text for e in events if e.kind == "plan")
    assert "Maze and controls" in plan and "yellow hero, prompt: unchanged" in plan and "unrequested" not in plan
    assert "ArrowLeft" in plan and "Return only the missing player checks" in current[3][1]["content"]
    assert [p["name"] for p in plan_probes(GameAgent, plan)] == ["idle", "move"]
    assert "Return only the missing sprite roster" in current[2][0]["content"]
    assert "<probes>" not in current[2][0]["content"]
    assert options[3]["_stage"] == options[4]["_stage"] == "p800_probe"
    assert not options[3].get("_p800_retry") and options[4]["_p800_retry"]
    for call in current[:3]:
        assert get_prompt(4)["p800_art_reference"] in call[0]["content"]
        assert get_prompt(4)["p800_art_reference"] not in call[1]["content"]
    assert all(get_prompt(4)["prompt"] in call[1]["content"] for call in current)


def test_recovered_p800_plan_keeps_opening_checks_and_unresolved_controls(tmp_path):
    from p800 import run_game

    recovered = ('<probes>[{"name":"opening","expr":"state.score === 0"},'
                 '{"name":"left","controls":["ArrowLeft",4],"expr":"state.x < 120"},'
                 '{"name":"right","controls":["ArrowRight",4],"before":{"x":120},'
                 '"expr":"state.x > before.x"}]</probes>')
    replies = iter(["<plan>Move across the screen.</plan>", recovered, "<probes>[]</probes>"])

    class Backend:
        info = SimpleNamespace(name="ollama", model="fixture")

        async def stream_chat(self, messages, **kwargs):
            return SimpleNamespace(text=next(replies))

    async def plan():
        agent = GameAgent(backend=Backend(), out_path=tmp_path / "GAME.html")
        return [e async for e in run_game(agent, "Move left and right.", plan_only=True)]

    saved = next(e.text for e in asyncio.run(plan()) if e.kind == "plan")
    assert plan_probes(GameAgent, saved) == plan_probes(GameAgent, recovered)


def test_p800_reports_a_disconnected_planner_without_crashing(tmp_path):
    class Backend:
        info = SimpleNamespace(name="mlx", model="fixture", endpoint="http://127.0.0.1:8000")

        async def stream_chat(self, messages, **kwargs):
            return SimpleNamespace(crashed=True, error_message="Server disconnected without a response.")

    async def run():
        agent = GameAgent(model="fixture", backend=Backend(), out_path=tmp_path / "MAZE.html")
        agent._p800_mode = True
        return [event async for event in agent.run("Make a maze game")]

    events = asyncio.run(run())
    assert events[-1].kind == "error"
    assert "Server disconnected" in events[-1].text
    assert events[-2].kind == "activity" and events[-2].text == "idle"
    assert not (tmp_path / "MAZE.html").exists()


def test_p800_native_art_mode_skips_unsolicited_pngs(tmp_path, monkeypatch):
    import p800

    replies = iter([
        '<plan>Clear the paths.</plan><probes>[{"name":"move","controls":["ArrowLeft",4],"expr":"state.ready"}]</probes>'
        '<assets>[{"name":"extra","size":"32x32","prompt":"wall"}]</assets>',
        "No document was produced.",
    ])

    class Backend:
        info = SimpleNamespace(name="ollama", model="fixture")

        async def stream_chat(self, messages, **kwargs):
            return SimpleNamespace(text=next(replies))

    def unexpected_assets(*args, **kwargs):
        pytest.fail("Native drawing unexpectedly requested PNG generation")

    monkeypatch.setattr(p800, "generate_assets", unexpected_assets)

    async def run():
        agent = GameAgent(backend=Backend(), out_path=tmp_path / "MAZE.HTML", max_iters=1)
        return [event async for event in p800.run_game(agent, "A maze. Artwork method: native drawing.")]

    events = asyncio.run(run())
    assert "<assets>" not in next(event.text for event in events if event.kind == "plan")
    assert any(event.kind == "test" for event in events)


def test_counted_sheet_bindings_check_the_actual_atlas(tmp_path):
    import subprocess

    Image.new("RGBA", (4, 4), "red").save(tmp_path / "DEMO-0.png")
    program = r'''from pathlib import Path
import sys
from tools.p800_preview import prepare_preview, loop_sheet_indices
root = Path(sys.argv[1])
loop = 'for (var i=0; i<2; i+=1) { var a=new Image(); a.src="jmr:spr:"+i; }'
assert loop_sheet_indices(loop) == {0, 1}
assert loop_sheet_indices(loop.replace('i+=1','i++')) == {0, 1}
assert not loop_sheet_indices(loop.replace('i<2','i<n'))
assert not loop_sheet_indices(loop.replace('a.src=', 'i++;a.src='))
assert not loop_sheet_indices(loop.replace('+i;', '+j;'))
source = root / 'input.html'
source.write_text('<canvas width="800" height="600"></canvas><script>'+loop+'</script>')
try:
    prepare_preview(source, root / 'DEMO.HTML', ['DEMO-0.png'])
except ValueError as exc:
    assert "Sheet handle 1" in str(exc), str(exc)
else:
    raise AssertionError("Accepted an out-of-range sheet")
source.write_text(source.read_text().replace('i<2','i<1'))
assert prepare_preview(source, root / 'DEMO.HTML', ['DEMO-0.png'])[1]
'''
    subprocess.run([sys.executable, "-B", "-c", program, str(tmp_path)], cwd=machine_root(), check=True)


def test_compact_logic_preserves_evaluation_order_and_exceptions():
    import subprocess
    import shutil

    if not shutil.which("node"):
        pytest.skip("Node is required to compare JavaScript behavior")
    program = '''"use ku5p 1";
var count=0, x=4;
function inc(){count++;return count;}
function pair(a,b){return a*10+b;}
function stop(){throw 12;}
function calc(){var local;local=pair(x,++x);return pair(local,inc());}
var result=calc();
try{pair(stop(),inc());}catch(e){result+=e;}finally{result+=1;}
var a=[1,2];a.push(inc());var answer=pair(a[2],count);
'''
    lowered = subprocess.check_output(
        [sys.executable, "-B", "-c", "import sys; from functional_model.modern_source import lower_source; "
         "print(lower_source(sys.stdin.read()))"], input=program, cwd=machine_root(), text=True)
    # The lowered array helpers check the desktop capability bits on startup.
    for code in (program, "function toolbox(){return 28672;}\n" + lowered):
        output = subprocess.check_output(["node", "-"], text=True, input=code + "\nconsole.log(result,answer,x);")
        assert output.strip() == "464 22 5"


def test_generated_png_filenames_bind_only_known_card_sheets(tmp_path):
    import subprocess

    Image.new("RGBA",(4,4),"red").save(tmp_path / "GAME-0.png")
    program = '''import sys
from pathlib import Path
from tools.p800_preview import prepare_preview

root = Path(sys.argv[1])
source = root / "SOURCE.html"
source.write_text('<canvas width="800" height="600"></canvas><script>'
                  'var atlas = new Image(); atlas.src = "GAME-0.png";</script>')
prepare_preview(source, root / "GAME.HTML", ["GAME-0.png"])
assert '"jmr:spr:0"' in (root / "GAME.HTML").read_text()
assert '"GAME-0.png"' in source.read_text()

source.write_text('<canvas width="800" height="600"></canvas><script>'
                  '/* The supplied handle is "jmr:spr:0". */ var AC = window.AudioContext || window.webkitAudioContext;'
                  'function load(path) { var atlas = new Image(); atlas.src = path; return atlas; }'
                  'var atlas = load("assets/jmr_spr_0.png");</script>')
try:
    prepare_preview(source, root / "GAME.HTML", ["GAME-0.png"])
except ValueError as error:
    assert "no card handles" in str(error) and "assets/jmr_spr_0.png" in str(error)
    assert str(error).count("is a browser API") == 1 and "window.AudioContext" in str(error)
else:
    raise AssertionError("An invented PNG path passed for a card sprite handle")
'''
    subprocess.run([sys.executable, "-c", program, str(tmp_path)], cwd=machine_root(), check=True)


def test_failed_versioned_script_reports_independent_card_errors(tmp_path):
    import subprocess

    game = tmp_path / "GAME.html"
    game.write_text("""<canvas width="800" height="600"></canvas>
<script data-ku5p-logic>
"use ku5p 1";
(function(){ return 1; })();
var AC = window.AudioContext || window.webkitAudioContext;
</script>
<script data-host="chrome">var worker = new Worker('player.js');</script>""")
    result = subprocess.run([sys.executable, "tools/p800_preview.py", str(game), str(tmp_path / "preview.html"),
                             "--stem", "GAME"], cwd=machine_root(), capture_output=True, text=True)
    assert result.returncode == 1
    assert "cannot immediately invoke" in result.stderr
    assert "Source HTML line 5: window.AudioContext" in result.stderr
    assert result.stderr.count("is a browser API") == 1 and "Worker" not in result.stderr


@pytest.mark.parametrize("request_kind", ["unused", "unconfirmed", "wrong_path", "retry"])
def test_card_preview_reports_unloaded_packed_art_after_play(tmp_path, request_kind):
    from p800 import validate

    root = machine_root()
    starter = re.search(r"```html\n(.*?)\n```", (root / "P800.md").read_text(), re.S)[1]
    loader = 'var address="jmr:spr:0";var image=new Image();'
    if request_kind in ("wrong_path", "retry"):
        loader += 'image.src="spr_"+0+".png";'
    if request_kind == "retry":
        loader += "image.src=address;"
    source = tmp_path / "PADDLE.HTML"
    source.write_text(starter.replace("var state =", loader + "\nvar state =", 1))
    sheet = tmp_path / "PADDLE-0.png"
    Image.new("RGBA", (2, 2), "red").save(sheet)
    events = []
    probe = {"name": "move", "expr": "p800.moveRight"}
    if request_kind == "unconfirmed":
        probe = {"name": "move", "expr": "false", "controls": ["ArrowRight", 4]}
    warnings = asyncio.run(validate(source, "PADDLE", [probe], root, [sheet.name], observe=events.append))
    unloaded = ["None of the supplied artwork loaded during the replayed controls."]
    expected = {
        "unused": unloaded,
        "unconfirmed": unloaded,
        "wrong_path": ["The game requested spr_0.png, but none of its image requests loaded from the packed artwork."],
        "retry": ["Artwork loaded, but no sprite pixels were drawn directly to the display before or during the replay."],
    }[request_kind]
    if request_kind == "unconfirmed":
        assert unloaded[0] in warnings
        assert any(e.get("input_sent") and not e["passed"] for e in events if e["kind"] == "p800_player_check")
    else:
        assert warnings == expected
    assert [e["observation"] for e in events if e["kind"] == "p800_missing_art"] == expected


@pytest.mark.parametrize("versioned", [False, True])
def test_standard_p800_exports_float32_and_sprite_metadata(tmp_path, versioned):
    from p800 import P800_BUILD_RULES, validate

    root = machine_root()
    guide = (root / "P800.md").read_text()
    html = re.search(r"```html\n(.*?)\n```", guide, re.S)[1]
    script_tag = '<script data-ku5p-logic>\n"use ku5p 1";\n' if versioned else '<script>\n'
    logic = (script_tag + "var values = new Float32Array(40); values[39] = -1.25;\n"
             "function decimalSample() { return values[39] + values[0]; }\n</script>\n")
    html = html.replace("<script>\nvar ctx", logic + "<script>\nvar ctx")
    html = html.replace("var state =", 'var sheet = new Image(); sheet.src = "jmr:spr:0";\nvar state =')
    source = tmp_path / "PADDLE.HTML"
    source.write_text(html)
    Image.new("RGBA", (4, 5), "red").save(tmp_path / "PADDLE-0.png")
    evidence = []
    probes = [
        {"name": "sprite fields", "expr": "decimalSample() === -1.25 && sheet.complete === true"
         " && sheet.naturalWidth === 4 && sheet.naturalHeight === 5"},
        {"name": "movement", "expr": "p800.moveRight"},
    ]

    assert "Float32Array" in P800_BUILD_RULES and "naturalWidth" in P800_BUILD_RULES
    # This metadata-only fixture loads the image but never displays it.
    assert asyncio.run(validate(source, "PADDLE", probes, root, ["PADDLE-0.png"], observe=evidence.append)) == [
        "Artwork loaded, but no sprite pixels were drawn directly to the display before or during the replay."]
    board = next(e for e in evidence if e["kind"] == "p800_board_check")
    assert board["model_status"] == "passed"
    assert all(e["passed"] for e in evidence if e["kind"] == "p800_player_check")
    assert sum(e.get("input_sent") is True for e in evidence) == 1
    assert (tmp_path / "for_storage/PADDLE.HTML").is_file()
    assert source.read_text() == html


def test_standard_p800_replays_and_exports_long_lists(tmp_path):
    import json

    from p800 import validate

    root = machine_root()
    guide = (root / "P800.md").read_text()
    html = re.search(r"```html\n(.*?)\n```", guide, re.S)[1]
    values = json.dumps(list(range(255)))
    html = html.replace("var state =", f"var values = {values};\nvar state =")
    source = tmp_path / "PADDLE.HTML"
    source.write_text(html)
    evidence = []
    probes = [{"name": "last index", "expr": "values.length === 255 && values[254] === 254"},
              {"name": "movement", "expr": "p800.moveRight"}]

    assert asyncio.run(validate(source, "PADDLE", probes, root, observe=evidence.append)) == []
    board = next(e for e in evidence if e["kind"] == "p800_board_check")
    assert board["model_status"] == "passed"
    assert all(e["passed"] for e in evidence if e["kind"] == "p800_player_check")
    assert sum(e.get("input_sent") is True for e in evidence) == 1
    assert (tmp_path / "for_storage/PADDLE.HTML").is_file()
    assert source.read_text() == html


def test_native_canvas_arc_to_draws_a_rounded_corner_in_chrome(tmp_path):
    from p800 import validate

    root = machine_root()
    html = re.search(r"```html\n(.*?)\n```", (root / "P800.md").read_text(), re.S)[1]
    html = html.replace('  ctx.fillStyle = "#FFFF00";', '''  ctx.strokeStyle = "#FFFFFF"; ctx.lineWidth = 5;
  ctx.beginPath(); ctx.moveTo(100, 150); ctx.arcTo(150, 150, 150, 210, 30);
  ctx.lineTo(150, 220); ctx.stroke();
  ctx.fillStyle = "#FFFF00";''')
    source = tmp_path / "PADDLE.HTML"
    source.write_text(html)
    evidence = []

    assert asyncio.run(validate(source, "PADDLE", [{"name": "screen", "expr": "p800.canvas"}],
                                root, observe=evidence.append)) == []
    assert next(e for e in evidence if e["kind"] == "p800_board_check")["model_status"] == "passed"
    with Image.open(next(tmp_path.glob("play-*/00-*.png"))) as screen:
        rgb = screen.convert("RGB")
        assert rgb.getpixel((110, 150)) == (255, 255, 255)
        assert rgb.getpixel((141, 159)) == (255, 255, 255)
        assert rgb.getpixel((150, 190)) == (255, 255, 255)
        assert rgb.getpixel((150, 150)) == (0, 0, 0)
    assert source.read_text() == html


def test_p800_partial_model_edits_can_be_reanchored_as_one_transaction():
    from p800 import candidate, UnmatchedModelEdits
    original = "<html>\nbase\nrepeat\nnext\nrepeat\n</html>"
    first = "<patch>\n<<<<<<< SEARCH\nbase\n=======\nchanged\n>>>>>>> REPLACE\n</patch>"
    ambiguous = "<patch>\n<<<<<<< SEARCH\nrepeat\n=======\nselected\n>>>>>>> REPLACE\n</patch>"
    with pytest.raises(UnmatchedModelEdits) as pending:
        candidate(first + ambiguous, original)
    assert "changed" in pending.value.draft and "selected" not in pending.value.draft
    assert "SEARCH block matched 2 places" in str(pending.value)
    assert "selected" not in str(pending.value)
    fixed = ambiguous.replace("SEARCH\nrepeat", "SEARCH\nnext\nrepeat").replace("=======\nselected", "=======\nnext\nselected")
    assert "changed\nrepeat\nnext\nselected" in candidate(fixed, pending.value.draft)
    unchanged = "<patch>\n<<<<<<< SEARCH\nabsent\n=======\nabsent\n>>>>>>> REPLACE\n</patch>"
    assert candidate(first + first + unchanged, original).endswith(original.replace("base", "changed"))
    with pytest.raises(ValueError, match="no source changes"):
        candidate(unchanged, original)


def test_original_native_array_location_excludes_versioned_storage():
    from p800 import named_array_locations
    html = ('<script data-ku5p-logic>"use ku5p 1"; var packed = [1,2,3];</script>\n'
            '<script>\nvar mapCells = [1,2,3];\n</script>')
    assert named_array_locations(html, 3) == ["mapCells at HTML line 3"]


def test_linked_math_helper_can_be_declared_after_a_caller():
    import subprocess
    # Math.sin now compiles directly to hardware jmr_math64 native ID 71
    # without needing any injected _ku_mathSin JS shim.
    source = """
from functional_model.compiler import compile_source
from functional_model.bytecode import Op
chunk = compile_source('function render(x){return Math.sin(x);} var y=render(3);')
assert any(ins[0] == Op.CALL_NATIVE and chunk.names[ins[1]] == 'Math.sin' for ins in chunk.code)
"""
    subprocess.run([sys.executable, "-c", source], cwd=machine_root(), check=True)


def test_short_script_math_aliases_and_indexed_caches_on_ku5p():
    import subprocess

    # Both short-script triggers must survive the layout fast path independently.
    source = '''import math
from functional_model.game_layout import layout
from functional_model.jsb_format import ProgramImage
from hardware_model.js_vm import JsHwVm
from tools.compile_js import compile_html_text, encode_html_chunk

cache = "var table={};function read(n){var k=n|0;table[k]=n;return table[k];}"
alias = "var tangent=Math.tan;var a=tangent(0.25);"
assert "_ku_index_table" in layout(cache)
assert "Math.tan(0.25)" in layout(alias)
script = cache + alias + "var b=Math.asin(-.5), c=Math.acos(.5), d=Math.atan(read(1)), e=true?.5:0;"
# Keys outside the FPGA array slots must still round-trip as record keys.
script += "var last=read(1023), high=read(1024), negative=read(-1);"
model = JsHwVm()
model.load_image(ProgramImage(encode_html_chunk(compile_html_text("<script>" + script + "</script>"))))
model.frame_tick()
assert model.error is None, model.error
assert [model.globals[n] for n in ("last", "high", "negative")] == [1023, 1024, -1]
for name, expected in zip("abcde", [math.tan(.25), math.asin(-.5), math.acos(.5), math.atan(1), .5]):
    assert math.isclose(model.globals[name], expected, abs_tol=1e-12), name
'''
    subprocess.run([sys.executable, "-c", source], cwd=machine_root(), check=True)


def test_foreground_transparency_keeps_white_detail_and_cache(tmp_path):
    import os
    from PIL import ImageDraw
    from p800_sprites import prepare_pose

    path = tmp_path / "pose.png"
    image = Image.new("RGBA", (48, 48))
    draw = ImageDraw.Draw(image)
    draw.rectangle((3, 3, 44, 44), fill="white")
    draw.rectangle((13, 12, 34, 37), fill="red")
    draw.rectangle((17, 20, 20, 23), fill="white")
    image.save(path)
    cache = tmp_path / "cache.png"
    os.link(path, cache)
    prepare_pose(path)
    with Image.open(path) as result:
        assert result.size == image.size
        assert result.getpixel((5, 5))[3] == 0
        assert result.getpixel((18, 21)) == (255, 255, 255, 255)
    with Image.open(cache) as original:
        assert original.getpixel((5, 5))[3] == 255
    opaque = tmp_path / "opaque.png"
    Image.new("RGB", (16, 16), "blue").save(opaque)
    with pytest.raises(ValueError, match="opaque backdrop"):
        prepare_pose(opaque)
    prepare_pose(opaque, background=True)


def test_public_folder_matches_top_level_preview_across_rebuilds(tmp_path):
    from p800_library import new_game, publish

    source, folder = new_game(tmp_path / "games", "Build a Moon Race!")
    assert folder.name == "moon-race"
    source.write_text("source")
    preview_path(source).write_text("preview one")
    packed = source.parent / "board"
    packed.mkdir()
    board = packed / (source.stem + ".HTML")
    board.write_bytes(source.read_bytes())
    (packed / "SFX.WAV").write_bytes(b"sound")
    sheet = source.with_name(source.stem + "-0.png")
    Image.new("RGBA", (4, 4), "blue").save(sheet)
    publish(packed, folder, source)
    assert folder.with_suffix(".p800.html").read_text() == "preview one"
    assert (folder / sheet.name).read_bytes() == sheet.read_bytes()
    (packed / "SFX.WAV").unlink()
    preview_path(source).write_text("preview two")
    publish(packed, folder, source)
    assert folder.with_suffix(".p800.html").read_text() == "preview two"
    assert not (folder / "SFX.WAV").exists()
    assert not list((tmp_path / "games/source").rglob("SFX.WAV"))


def test_chat_batch_passes_game_numbers_and_single_endpoint(tmp_path, monkeypatch):
    from eval import p800_batch_chat as batch

    calls = []
    monkeypatch.setattr(batch.subprocess, "Popen", lambda command, **opts: calls.append(command))
    games = tmp_path / "games"
    msg, folder = batch.batch_command("4 9 21 --parallel 8", games, "http://localhost:5555")
    assert folder.parent == games / "source"
    assert "Started 3 games" in msg
    command, = calls
    assert command[-3:] == ["4", "9", "21"]
    assert command[command.index("--parallel") + 1] == "8"
    assert command[command.index("--endpoint") + 1] == "http://localhost:5555"
    assert "--auto-finish" in command
    msg, _ = batch.batch_command("4", games, "http://localhost:8082", wait=True, model="selected-cluster")
    assert "WAIT" in msg and "--auto-finish" not in calls[-1]
    assert calls[-1][calls[-1].index("--model") + 1] == "selected-cluster"
    for selection in ("66", "all", "missing"):
        batch.batch_command(selection, games, "http://localhost:5555")
        assert calls[-1][-1] == ("66" if selection == "66" else "67")
    review = folder / "04-pac-man"
    review.mkdir()
    (review / "review.json").write_text("{}")
    batch.batch_command("feedback 4 The ghosts stop after I lose a life.", games, "", folder)
    assert (review / "reply.txt").read_text() == "The ghosts stop after I lose a life."
    (folder / "harness-progress.md").touch()
    assert batch.batch_status(folder).startswith("Running.")
    (review / "review.json").unlink()
    (review / "events.jsonl").write_text(
        '{"kind":"done"}\n{"kind":"storage_package","data":{"ready":false}}\n'
    )
    assert "0 ready for storage, 1 held" in batch.batch_status(folder)


def test_p800_batch_uses_the_served_identifier_for_the_thunderbolt_model(monkeypatch):
    from io import StringIO
    from eval import p800_catalog as catalog

    endpoint = "http://127.0.0.1:8082"
    name = "DeepSeek-V4.1-Flash-1017-Lossless"
    served = "DeepSeek-V4.1-Flash-1017-MLX-Serve-Lossless"
    monkeypatch.setenv("MLX_DEEPSEEK_CLUSTER_MODEL", name)
    monkeypatch.setenv("MLX_DEEPSEEK_CLUSTER_URL", endpoint)
    monkeypatch.setenv("MLX_DEEPSEEK_CLUSTER_CHECKPOINT", served)

    from backend import p800_batch_parallelism
    assert p800_batch_parallelism(name, endpoint) == 6
    assert p800_batch_parallelism(served, endpoint) == 6
    assert p800_batch_parallelism(None, endpoint + "/") == 6
    assert p800_batch_parallelism("other", endpoint) == 3

    def models(url):
        assert url == endpoint + "/v1/models"
        return StringIO('{"data":[{"id":"other"},{"id":"' + served + '","max_model_len":131072}]}')

    monkeypatch.setattr(catalog, "urlopen", models)
    assert catalog.live_backend(endpoint, name).model == served
    assert catalog.live_backend(endpoint, served).model == served
    with pytest.raises(ValueError, match="did not advertise"):
        catalog.live_backend(endpoint, "different-model")


@pytest.mark.parametrize("source", [
    '<script src="toolbox.js"></script>',
    '<script src="./browser-libs/three-game-r160.min.js"></script>',
    '<script>const renderer = new THREE.WebGLRenderer();</script>',
    '<script>canvas.getContext("webgl2");</script>',
])
def test_native_validation_rejects_browser_renderer_before_compile(tmp_path, source):
    from p800 import validate

    html = tmp_path / "game.html"
    html.write_text(source)
    with pytest.raises(ValueError, match="native Canvas 2D"):
        asyncio.run(validate(html, "GAME", [], tmp_path))


def test_native_canvas_check_allows_2d_and_ignores_comments():
    from tools import native_canvas_runtime_error

    html = """<!-- <script src="test.js"></script> -->
    <script>
    // canvas.getContext("webgl");
    canvas.getContext("2d");
    </script>"""
    assert not native_canvas_runtime_error(html)
    external = '<!--\n<script src="comment.js"></script> -->\n<script src="first.js"></script>\n\n<script src="last.js"></script>'
    assert "HTML lines 3, 5" in native_canvas_runtime_error(external)


def test_opaque_tiling_material_can_pack_without_exempting_foreground(tmp_path):
    from assets import is_repeating_surface
    from p800_sprites import check_poses

    path = tmp_path / "opaque.png"
    Image.new("RGBA", (16, 16), (30, 40, 50, 255)).save(path)
    floor = {"name": "stone_floor", "prompt": "seamless stone floor texture"}
    pickup = {"name": "stone_pickup", "prompt": "stone pickup with repeating surface texture on a transparent background"}
    assert is_repeating_surface(floor)
    assert not is_repeating_surface(pickup)
    assert is_repeating_surface({"prompt": "Seamless lattice and diamond card back, tileable continuous fill"})
    errors = {}
    assert check_poses(
        {floor["name"]: path, pickup["name"]: path}, errors,
        opaque_surfaces={floor["name"]},
    ) == {floor["name"]: path}
    assert "opaque backdrop" in errors[pickup["name"]]


def test_conditional_check_needs_to_observe_the_behavior():
    import subprocess
    from p800 import require_observed_branch

    expr = require_observed_branch("state.dead ? (state.finalScore >= 0) : true")
    # Reuse the exact check across a missed precondition, a failure and a pass.
    js = f"""for (const state of [{{dead:false}}, {{dead:true,finalScore:-1}}, {{dead:true,finalScore:0}}]) {{
        try {{ console.log({expr}); }} catch (e) {{ console.log(e.message); }}
    }}"""
    assert subprocess.check_output(["node", "-e", js], text=True).splitlines() == [
        "The replay did not reach the condition for this check.", "false", "true"]
    for ordinary in ("state.active ? false : true", "state.phase === ':true'", "state.x > 0"):
        assert require_observed_branch(ordinary) == ordinary


def test_native_probe_recovers_escaped_comparison_and_trailing_semicolon():
    from p800 import check_probe

    class Realm:
        async def evaluate(self, expression, *args):
            if expression == "state.yaw":
                return 0
            assert expression == "before => (state.yaw > before)"
            assert args == (0,)
            return True

    probe = {"before": "state.yaw;", "expr": "state.yaw &gt; before;"}
    assert asyncio.run(check_probe(None, Realm(), probe)) is True
    probe["before"] = "(function(){ state.yaw; })()"
    assert asyncio.run(check_probe(None, Realm(), probe)) is True


def test_p800_repair_reports_the_sample_at_the_actual_input():
    from p800 import check_probe, repair_observation

    calls = []

    class Realm:
        async def evaluate(self, expression, *args):
            if expression.startswith("async n"):
                calls.append(("wait", args[0]))
            elif expression == "state.lap":
                calls.append("sample")
                return 1
            else:
                assert args == (1,)
                return False

    class Keyboard:
        async def down(self, key):
            calls.append(("down", key))

        async def up(self, key):
            calls.append(("up", key))

    probe = {"name": "restart_resets_lap", "controls": [None, 5, "KeyR", 2],
             "before": "state.lap", "expr": "state.lap !== before"}
    evidence = {"probe": probe}
    assert asyncio.run(check_probe(SimpleNamespace(keyboard=Keyboard()), Realm(), probe, evidence)) is False
    assert calls == [("wait", 5), "sample", ("down", "KeyR"), ("wait", 2), "sample", ("up", "KeyR")]
    assert evidence["sent_actions"] == ["R"]
    assert "Replayed R" in repair_observation(evidence)
    assert "lap reading was 1 before and 1 after" in repair_observation(evidence)
    assert "state.lap" not in repair_observation(evidence)


def test_failed_sequence_reports_only_the_delivered_click():
    from p800 import repair_observation
    event = {"probe": {"name": "buy then restart", "expr": "state.ready",
                       "controls": [{"click": [300, 300]}, 1, "KeyR", 1]},
             "input_sent": True, "sent_actions": ["click at (300, 300)"], "error": "frame stopped"}
    assert repair_observation(event) == (
        "Chrome replayed click at (300, 300). The browser check could not verify buy then restart."
    )


@pytest.mark.parametrize("letters_typed", [0, 1])
def test_p800_replays_the_displayed_letter_as_a_key(letters_typed):
    from p800 import check_probe, repair_observation

    class Realm:
        async def evaluate(self, expression, *args):
            if expression == "state.word[0]":
                return "p"
            if expression.endswith(")(state.lettersTyped)"):
                assert "value === 1" in expression
                return [letters_typed, letters_typed == 1]

    sent = []

    class Keyboard:
        async def down(self, key):
            sent.append(("down", key))

        async def up(self, key):
            sent.append(("up", key))

    probe = {"name": "type letter", "controls": ["${state.word[0]}", 1],
             "expr": "state.lettersTyped === 1"}
    evidence = {"probe": probe}
    assert asyncio.run(check_probe(SimpleNamespace(keyboard=Keyboard()), Realm(), probe, evidence)) is (letters_typed == 1)
    assert sent == [("down", "p"), ("up", "p")]
    assert evidence["input_sent"]
    if letters_typed == 0:
        assert repair_observation(evidence) == "After p, letters typed was 0. The type letter check expected 1."
    else:
        assert "numeric_outcome" not in evidence


def test_p800_keeps_chord_keys_held_for_the_same_frames():
    from p800 import check_probe

    plan = ('<probes>[{"name":"focused movement","expr":"state.slow",'
            '"controls":[{"keys":["Shift","Left"],"frames":12}]}]</probes>')
    probe, = plan_probes(GameAgent, plan)
    sent = []

    class Realm:
        async def evaluate(self, expression, *args):
            if expression.startswith("async n"):
                sent.append(("wait", args[0]))
            return True

    class Keyboard:
        async def down(self, key):
            sent.append(("down", key))

        async def up(self, key):
            sent.append(("up", key))

    page = SimpleNamespace(keyboard=Keyboard())
    assert asyncio.run(check_probe(page, Realm(), probe)) is True
    assert sent == [("down", "Shift"), ("down", "ArrowLeft"), ("wait", 12),
                    ("up", "ArrowLeft"), ("up", "Shift")]


@pytest.mark.parametrize("field,value", [
    ("expr", "(()=>{state.timeLeft = 0; return state.phase === 'results';})()"),
    ("before", "state.player.x++"),
    ("expr", "state = {}"),
    ("before", "state = snapshot(); before.exit = state.exit"),
    ("wait_until", "(window.state.combo += 1, state.ready)"),
])
def test_p800_rejects_game_state_writes_before_any_player_input(field, value):
    from p800 import check_probe

    probe = {"expr": "state.ready", "controls": ["Space", 1], field: value}
    with pytest.raises(ValueError, match="must read gameplay"):
        asyncio.run(check_probe(None, None, probe))


def test_catalog_storage_shelf_contains_only_passing_board_files(tmp_path):
    from eval.p800_catalog import select_games, stage_storage_package

    assert select_games([66])[0]["name"] == "quake"
    case = tmp_path / "work"
    export = case / "for_storage"
    export.mkdir(parents=True)
    (export / "GAME.HTML").write_text("compiled output")
    (export / "GAME.ARTX").write_bytes(b"art")
    (case / "request.txt").write_text("working file")
    shelf = tmp_path / "ready"
    destination = shelf / "quake"

    assert not stage_storage_package(case, destination, {"ok": True, "soft_warnings": ["startup unverified"]})
    assert not destination.exists()
    from p800 import release_name_check
    capability = {"source_commit": "d5668a2ab34d", "limits": {"names": 1024}}
    assert release_name_check({"usage": {"names": 1024}}, capability) is None
    excess = release_name_check({"usage": {"names": 1045}}, capability)
    assert "1,024" in excess and "1,045" in excess
    runtime_excess = release_name_check({"usage": {"names": 1024}, "model_native_names": 1026}, capability)
    assert "1,026 during startup and input checks" in runtime_excess
    passing = {"ok": True, "p800_review": {"board": "passed", "browser_ready": True, "exported": True}, "soft_warnings": ["Score is clipped."]}
    rejected = {"ok": True, "p800_review": {"board": "rejected", "exported": False}}
    assert not stage_storage_package(case, destination, {**passing, "soft_warnings": [excess]})
    assert not stage_storage_package(case, destination, rejected)
    assert not shelf.exists()
    assert stage_storage_package(case, destination, passing)
    assert sorted(path.name for path in destination.iterdir()) == ["GAME.ARTX", "GAME.HTML"]
    assert (export / "GAME.HTML").is_file()
    with pytest.raises(FileExistsError):
        stage_storage_package(case, destination, passing)


def test_catalog_counts_verified_chrome_startup_from_events(tmp_path):
    import json
    from eval.p800_catalog import write_report

    for name, review in (
        ("board-rejected", {"preview": "draft", "board": "rejected"}),
        ("draft-opened", {"preview": "draft", "board": "rejected", "chrome_draft_startup": "opened"}),
        ("controls-failed", {"preview": "draft", "browser_ready": True}),
    ):
        case = tmp_path / name
        case.mkdir()
        (case / "GAME-failed.p800.html").touch()
        (case / "events.jsonl").write_text(json.dumps({
            "kind": "test", "text": "Check failed", "data": {"p800_review": review},
        }) + "\n")

    report = write_report(tmp_path, [{"n": 66, "name": "quake"}]).read_text()
    assert "Chrome startup verified 2" in report
    assert "[draft-opened](draft-opened/events.jsonl) | In progress | Yes | Chrome draft opened |" in report
    assert "| 66-quake | Not started |" in report
    assert "[board-rejected](board-rejected/events.jsonl) | In progress | — |" in report
    assert "[controls-failed](controls-failed/events.jsonl) | In progress | Yes |" in report


def test_reports_follow_a_withdrawn_storage_package(tmp_path):
    import json
    from eval.p800_batch_chat import batch_status
    from eval.p800_catalog import write_report

    case = tmp_path / "01-racer"
    case.mkdir()
    shelf = tmp_path / "storage" / "racer"
    shelf.mkdir(parents=True)
    game = shelf / "RACER.HTML"
    game.touch()
    event = {"kind": "storage_package", "data": {"ready": True}, "text": str(shelf)}
    error = {"kind": "exception", "text": "Storage parent missing"}
    log = case / "events.jsonl"
    log.write_text(json.dumps(error) + "\n" + json.dumps(event) + "\n")
    report = write_report(tmp_path).read_text()
    assert "Ready for storage 1" in report and error["text"] not in report
    assert "1 ready for storage" in batch_status(tmp_path)
    game.unlink()
    assert "Staged package unavailable 1" in write_report(tmp_path).read_text()
    assert "0 ready for storage" in batch_status(tmp_path)
    with log.open("a") as recorded:
        recorded.write(json.dumps(error) + "\n")
    assert "Stopped on error 1" in write_report(tmp_path).read_text()
    assert "P800 execution unverified: 01-racer" in batch_status(tmp_path)
    with log.open("a") as recorded:
        recorded.write(json.dumps({"kind": "error", "text": "Startup stopped",
                                  "data": {"p800_run_status": "failed"}}) + "\n")
    assert "Failed games: 01-racer" in batch_status(tmp_path)


@pytest.mark.parametrize("storage_ready", [True, False])
def test_final_player_feedback_records_notes_without_an_extra_build(tmp_path, monkeypatch, storage_ready):
    from eval import p800_catalog as catalog
    from eval.p800_batch_chat import batch_status

    report = {"iteration": 2, "ok": True, "soft_warnings": [],
              "p800_review": {"board": "passed", "browser_ready": True, "exported": True}}

    class ReviewedGame:
        _last_test_report = report

        def __init__(self, **kwargs):
            pass

        def set_step_mode(self, enabled):
            assert enabled

        def set_token_callback(self, *args):
            pass

        async def run_with_restarts(self, goal):
            yield SimpleNamespace(kind="test", text="Checked", data=report)
            yield SimpleNamespace(kind="await_user", text="Review", data={})
            yield SimpleNamespace(kind="done", text="P800 ready", data={})

        def signal_step_continue(self):
            pass

    monkeypatch.setattr(catalog, "GameAgent", ReviewedGame)
    monkeypatch.setattr(catalog, "make_backend", lambda info: None)
    row, = catalog.select_games([62])
    case = tmp_path / f"{row['n']:02d}-{row['name']}"
    case.mkdir()
    games = tmp_path / "public"
    games.mkdir()
    note = "The instructions cover the playfield."
    (case / "reply.txt").write_text(note)
    asyncio.run(catalog.build(row, asyncio.Semaphore(1), None, tmp_path, False, games, False, storage_ready, 2))
    events = catalog.read_case_events(case / "events.jsonl")
    assert [e["text"] for e in events if e["kind"] == "player_feedback"] == [note]
    assert note in (case / "p800-improvement-notes.md").read_text()
    assert not next(e for e in events if e["kind"] == "done")["data"].get("held")
    if storage_ready:
        assert not events[-1]["data"]["ready"]  # This mock emitted no storage package.
        assert events[-1]["data"]["p800_run_status"] == "passed"


def test_catalog_reuses_the_playable_snapshot_only_for_the_same_brief(tmp_path):
    import json
    from eval.p800_catalog import held_revision

    batch = tmp_path / "batch-01"
    case = batch / "01-test"
    snapshot = case / "snapshots" / "session" / "iter_01.html"
    snapshot.parent.mkdir(parents=True)
    snapshot.touch()
    snapshot.with_name("iter_02.html").touch()
    snapshot.with_name("iter_03.html").touch()
    snapshot.with_name("iter_04.html").touch()
    chrome_only = snapshot.with_name("iter_05.html")
    chrome_only.touch()
    for name in ("right.png", "left.png"):
        Image.new("RGB", (800, 600), "black").save(case / name)
    frames = [{"path": str(case / name)} for name in ("right.png", "left.png")]
    (case / "request.txt").write_text("Same brief")
    plan = "Original player replay"
    review = {"board": "passed", "browser_ready": True, "inputs_passed": 2}
    rows = [
        {"kind": "plan", "text": plan},
        {"kind": "code"}, {"kind": "test", "data": {"ok": True, "p800_review": review}},
        {"kind": "code"}, {"kind": "test", "data": {"ok": False}},
        {"kind": "code"}, {"kind": "test", "data": {
            "ok": True, "p800_review": {**review, "inputs_passed": 3},
            "soft_warnings": ["Visual check: repeated scenery around sprites"],
        }},
        {"kind": "code"}, {"kind": "test", "data": {
            "ok": True, "p800_review": {**review, "inputs_passed": 4, "frames": frames},
        }},
        {"kind": "code"}, {"kind": "test", "data": {
            "ok": False, "p800_review": {**review, "board": "rejected", "inputs_passed": 8,
                                         "board_diagnostic": "Float32Array is unavailable"},
        }},
        {"kind": "done"},
    ]
    (case / "events.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n")
    assert held_revision(tmp_path, case.name, "Same brief", "TEST") == (snapshot, case / "TEST.html", plan)
    assert held_revision(tmp_path, case.name, "New brief", "TEST") is None
    newer = tmp_path / "batch-02" / case.name
    newer_snapshot = newer / "snapshots" / "session" / "iter_01.html"
    newer_snapshot.parent.mkdir(parents=True)
    newer_snapshot.touch()
    (newer / "request.txt").write_text("Same brief")
    timeout = {"kind":"test", "data":{"ok":True, "p800_review":{**review, "board":"inconclusive"}}}
    (newer / "events.jsonl").write_text("\n".join(map(json.dumps, [rows[0], rows[1], timeout, rows[-1]]))+"\n")
    assert held_revision(tmp_path, case.name, "Same brief", "TEST")[0] == snapshot
    (newer / "request.txt").write_text("Different brief")
    rows[2]["data"]["ok"] = False
    (case / "events.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n")
    assert held_revision(tmp_path, case.name, "Same brief", "TEST")[0] == snapshot.with_name("iter_03.html")
    for index in (6, 8):
        rows[index]["data"]["ok"] = False
    (case / "events.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n")
    assert held_revision(tmp_path, case.name, "Same brief", "TEST") == (chrome_only, case / "TEST.html", plan)

    (newer / "request.txt").write_text("Same brief")
    failed = {"kind": "test", "data": {"ok": False, "errors": ["KU5P stopped"],
              "p800_review": {"failure": "board", "board": "rejected", "chrome_draft_startup": "opened"}}}
    (newer / "events.jsonl").write_text("\n".join(map(json.dumps, [rows[0], rows[1], failed, rows[-1]])) + "\n")
    assert held_revision(newer.parent, case.name, "Same brief", "TEST")[0] == newer_snapshot
    assert held_revision([newer.parent, batch], case.name, "Same brief", "TEST")[0] == chrome_only
    failed["data"]["p800_review"]["failure"] = "reply"
    (newer / "events.jsonl").write_text("\n".join(map(json.dumps, [rows[0], rows[1], failed, rows[-1]])) + "\n")
    assert held_revision(newer.parent, case.name, "Same brief", "TEST") is None


def test_p800_candidate_keeps_one_complete_document_after_stream_restarts():
    from p800 import candidate

    prefix = '<!DOCTYPE html>\n<html><body><canvas width="800" height="600"></canvas>\n'
    final = prefix + '<script>var finalDraft = true;</script></body></html>'
    html = candidate("<html_file>" + prefix + prefix + final + "</html_file>", None)
    assert html.count("<canvas") == 1
    assert html.endswith(final)


def test_blank_playfield_ignores_the_menu_and_checks_player_pixels():
    from io import BytesIO
    from p800 import blank_playfield

    frame = Image.new("RGB", (800, 600), "black")
    frame.paste("white", (0, 0, 800, 22))
    png = BytesIO()
    frame.save(png, "PNG")
    assert blank_playfield(png.getvalue())
    frame.putpixel((177, 111), (255, 255, 255))
    png = BytesIO()
    frame.save(png, "PNG")
    assert not blank_playfield(png.getvalue())


def test_p800_screens_movement_checks_and_opening_inputs_separately():
    from p800 import checks_visible_movement

    controls = [None, 2, "ArrowUp", 12]
    assert checks_visible_movement({"before": "state.player.z", "controls": controls})
    assert checks_visible_movement({"before": "state.paddle.x", "controls": [{"keys": ["ArrowLeft"]}, 18]})
    assert checks_visible_movement({"before": "state.paddle.x", "controls": [{"drag": [[768, 560], [200, 560]]}, 1]})
    assert checks_visible_movement({"before": "window.state.playerX", "controls": controls})
    assert not checks_visible_movement({"before": "state.scene", "controls": controls})
    assert not checks_visible_movement({"before": "state.player.z", "controls": ["Enter", 1]})


@pytest.mark.parametrize("body_close", ["</body>", ""])
@pytest.mark.parametrize("wrapper_open", ["<html_file>", ""])
def test_p800_keeps_a_finished_model_document_with_optional_end_tags(body_close, wrapper_open):
    from p800 import candidate, unfinished_document

    document = ("<!DOCTYPE html>\n<html><body><canvas></canvas>"
                "<script>var ready = true;</script>" + body_close)
    reply = wrapper_open + document + "</html_file>"
    assert not unfinished_document(reply)
    assert candidate(reply, None).endswith(document)
    assert unfinished_document(reply.removesuffix("</html_file>"))


def test_p800_candidate_reads_complete_edits_inside_a_non_document_wrapper():
    from p800 import candidate

    source = "<html>\n<body>\n<p>Before</p>\n</body>\n</html>"
    reply = ('<html_file>\n<svg width="0" height="0"></svg>\n<patch>\n'
             '<<<<<<< SEARCH\n<p>Before</p>\n=======\n<p>After</p>\n>>>>>>> REPLACE\n'
             '</patch>\n</html_file>')
    assert candidate(reply, source).endswith(source.replace("Before", "After"))


def test_p800_candidate_reads_a_complete_local_model_document_result():
    from p800 import candidate

    original = "<html><body>old</body></html>"
    replacement = "<html><body>new</body></html>"
    reply = ("""<patch>\n<<<<<<< SEARCH\nmissing\n=======\nunused\n>>>>>>> REPLACE\n</patch>\n"""
             f"""<result>\n<name>GAME.HTM</name>\n<content>'{replacement}'</content>\n</result>""")
    assert candidate(reply, original).endswith(replacement)
    with pytest.raises(ValueError):
        candidate(reply.replace("</html>", ""), original)


def test_p800_decodes_a_complete_html_file_from_the_local_model_json_wrapper():
    import json
    from p800 import candidate, unfinished_document

    document = '<!DOCTYPE html>\n<html><canvas width="800" height="600"></canvas>\n</html>'
    protocol = ('<|im_start|>assistant\n'
                '<|channel|>commentary to=output_format<|constrain|>json\n')
    encoded = json.dumps({"html_file": document})
    model_reply = protocol + encoded[:-1] + '\n<|im_end|>'
    assert not unfinished_document(model_reply)
    assert candidate(model_reply, "old source").endswith(document)
    assert candidate(encoded, None).endswith(document)
    with pytest.raises(ValueError):
        candidate(encoded[:-1], None)
    invalid = protocol + json.dumps({"html_file": document, "extra": "trailing"})
    with pytest.raises(ValueError):
        candidate(invalid, None)


def test_p800_reads_complete_tagged_edits_without_applying_an_incomplete_reply():
    from p800 import extract_p800_edits

    wrapped = "<patch>\n<SEARCH>\n  Before\n</SEARCH>\n<REPLACE>\n  After\n</SEARCH>\n</patch>"
    standalone = "<search>Earlier</search>\n<replace>Later</replace>"
    edits = extract_p800_edits(wrapped + "\n" + standalone)
    assert [(edit.search, edit.replace) for edit in edits] == [
        ("  Before", "  After"), ("Earlier", "Later"),
    ]
    assert extract_p800_edits(wrapped + "\n<patch><SEARCH>Incomplete") == []
    assert extract_p800_edits("<search>Before</search><replace>After</search>") == []
    body = "<<<<<<< SEARCH\nBefore\n=======\nAfter\n>>>>>>> REPLACE"
    fenced = f"One change.\n```html\n{body}\n```\nEnd of reply."
    assert extract_p800_edits(fenced) == extract_p800_edits(body)
    assert extract_p800_edits(fenced + "\n<<<<<<< SEARCH\nUnfinished") == []
    assert extract_p800_edits(fenced + "\n" + fenced) == []
    loose = "<SEARCH>\nBefore\n=======\nAfter\n>>>>>>> REPLACE"
    edit, = extract_p800_edits(loose)
    assert (edit.search, edit.replace) == ("Before", "After")
    assert extract_p800_edits(loose + "\n>>>>>>> REPLACE") == [edit]
    raw = loose.replace("<SEARCH>", "<<<<<<< SEARCH")
    assert extract_p800_edits(raw.replace(">>>>>>>", "</=======\n>>>>>>>")) == [edit]
    group = "Two edits.\n<patches>\n" + raw + "\n" + raw.replace("Before", "Earlier") + "\n</patches>\nDone."
    assert [p.search for p in extract_p800_edits(group)] == ["Before", "Earlier"]
    deletion = raw.replace("After\n", "")
    assert extract_p800_edits("<toolbox>\n" + raw + "\n</toolbox>") == [edit]
    assert extract_p800_edits(("<toolbox>\n" + raw + "\n</toolbox>\n") * 3) == [edit] * 3
    assert extract_p800_edits("<toolbox>\n" + raw + "\n</toolbox>\n" + raw) == []
    assert extract_p800_edits("<toolbox>\n" + raw) == []
    for first in (True, False):
        edits = extract_p800_edits(group.replace(raw if first else raw.replace("Before", "Earlier"), deletion))
        assert len(edits) == 2
        assert edits[0 if first else 1].replace == ""
        assert edits[1 if first else 0].replace == "After"
    assert extract_p800_edits(deletion.replace(">>>>>>> REPLACE", "") + raw) == []
    assert extract_p800_edits(group.replace("</patches>", "<<<<<<< SEARCH\nincomplete\n</patches>")) == []
    assert extract_p800_edits(group + "\n<<<<<<< SEARCH\nincomplete") == []
    named = "<patch>\n<filename>GAME.HTM</filename>\n" + raw + "\n</patch>"
    assert extract_p800_edits(named, stem="GAME") == [edit]
    assert extract_p800_edits(named + named.replace("GAME.HTM", "OTHER.HTM"), stem="GAME") == []
    assert extract_p800_edits(named + named.removesuffix("</patch>"), stem="GAME") == []
    closed = "<patch>\n<<<<<<< SEARCH\nBefore\n=======\nAfter\n</patch>"
    pair = closed + "\n" + closed.replace("Before", "Earlier")
    assert extract_p800_edits(pair) == [edit, type(edit)("Earlier", "After")]
    echoed = pair.replace("</patch>", "=======\n</patch>")
    assert extract_p800_edits(echoed) == extract_p800_edits(pair)
    assert not extract_p800_edits(echoed.removesuffix("</patch>"))
    assert not extract_p800_edits(echoed.replace("After", ""))
    assert not extract_p800_edits(echoed.replace("After", "After\n=======\nOther"))
    assert extract_p800_edits("A brief explanation.\n" + pair) == extract_p800_edits(pair)
    assert not extract_p800_edits("<<<<<<< SEARCH\npartial\n" + pair)
    assert not extract_p800_edits(pair.removesuffix("</patch>"))
    assert not extract_p800_edits(closed.replace("After", ""))
    assert not extract_p800_edits(closed.replace("After", "After\n>>>>>>> REP"))
    assert not extract_p800_edits(closed + "\nstray text\n" + closed)
    assert extract_p800_edits(raw + "\n" + raw.replace("Before", "Earlier") + "\n</patch>") == [
        edit, type(edit)("Earlier", "After"),
    ]
    assert extract_p800_edits(loose + "\n<SEARCH>\nIncomplete") == []
    model_envelope = ('A focused edit follows.\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="patch">\n'
                      '<<<<<<< SEARCH\nBefore\n=======\nAfter\n>>>>>>> REPLACE\n'
                      '</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>')
    assert extract_p800_edits(model_envelope) == [edit]
    assert extract_p800_edits(model_envelope.replace('name="patch"', 'name="other"')) == []
    first_record = model_envelope.split("<｜DSML｜ calls>\n", 1)[1].split("</｜DSML｜ calls>", 1)[0]
    second_record = first_record.replace("Before", "Earlier").replace("After", "Later")
    multi_record = model_envelope.replace(first_record, first_record + second_record)
    assert [(p.search, p.replace) for p in extract_p800_edits(multi_record)] == [
        ("Before", "After"), ("Earlier", "Later"),
    ]
    assert extract_p800_edits(multi_record.replace(second_record, second_record.replace('name="patch"', 'name="other"'))) == []


def test_p800_ordinary_packed_array_above_record_limit(tmp_path):
    from p800 import validate

    root = machine_root()
    starter = re.search(r"```html\n(.*?)\n```", (root / "P800.md").read_text(), re.S)[1]
    source = tmp_path / "PADDLE.HTML"
    source.write_text(starter.replace("var ctx", "var tiles = new Uint8Array(400); tiles[399]=7;\nvar ctx", 1))
    warnings = asyncio.run(validate(source, "PADDLE", [{"name":"map", "expr":"tiles[399]===7 && tiles[32]===0"}], root))
    assert not warnings, warnings
    assert preview_path(source).is_file()


def test_chrome_draft_survives_artwork_preflight(tmp_path):
    from p800 import P800ValidationError, failed_preview_path, validate

    root = machine_root()
    starter = re.search(r"```html\n(.*?)\n```", (root / "P800.md").read_text(), re.S)[1]
    source = tmp_path / "PADDLE.html"
    sheet = tmp_path / "PADDLE-0.png"
    Image.new("RGBA", (4, 4), "blue").save(sheet)
    original = starter.replace("var ctx", 'var i=0; var img=new Image(); img.src="jmr:spr:"+i;\nvar ctx', 1)
    source.write_text(original)
    events = []
    with pytest.raises(P800ValidationError, match="quoted literal") as rejected:
        asyncio.run(validate(source, "PADDLE", [], root, sheets=[sheet.name], observe=events.append))
    assert rejected.value.preview == failed_preview_path(source)
    assert {"kind": "p800_draft_startup", "status": "opened"} in events
    assert "KU5P validation failed" in rejected.value.preview.read_text()
    assert source.read_text() == original
    assert not (tmp_path / "for_storage").exists()
    assert not preview_path(source).exists()


def test_failed_native_build_remains_playable_in_chrome(tmp_path):
    from p800 import P800ValidationError, failed_preview_path, playtest, validate

    root = machine_root()
    starter = re.search(r"```html\n(.*?)\n```", (root / "P800.md").read_text(), re.S)[1]
    literals = "\n".join(f'var entry = "literal-{i:04d}";' for i in range(2080))
    html = starter.replace("var ctx", literals + "\nvar ctx", 1)
    source = tmp_path / "PADDLE.HTML"
    source.write_text(html)
    startup = []
    with pytest.raises(P800ValidationError, match=r"name count \d+ > NAME_CAP 2048") as rejected:
        asyncio.run(validate(source, "PADDLE", [], root, observe=startup.append))

    preview = failed_preview_path(source)
    assert rejected.value.preview == preview
    assert {"kind": "p800_draft_startup", "status": "opened"} in startup
    assert not any(e["kind"] == "p800_board_export" for e in startup)
    assert "KU5P validation failed" in preview.read_text()
    assert source.read_text() == html
    assert not preview_path(source).exists()
    assert not (tmp_path / "for_storage").exists()

    async def ready():
        pass

    warnings = []
    probes = [{"name": "move", "before": "state.player.x", "controls": ["ArrowLeft", 8],
               "expr": "state.player.x < before"}]
    probes.append({"name": "label gap", "expr": "MISSING_POSITION > 4"})
    evidence = []
    asyncio.run(playtest(preview, probes, "PADDLE", ready, warnings, evidence.append))
    assert evidence[0]["passed"]
    assert "ReferenceError" in evidence[1]["error"]
    assert warnings == ["Could not verify label gap. The check looked for MISSING_POSITION, which the game does not expose."]


def test_saved_game_checks_read_published_fields_and_preserve_missing_results(tmp_path):
    from p800 import playtest, validate

    root = machine_root()
    source = tmp_path / "PADDLE.HTML"
    starter = re.search(r"```html\n(.*?)\n```", (root / "P800.md").read_text(), re.S)[1]
    source.write_text(starter)
    asyncio.run(validate(source, "PADDLE", [], root))

    async def ready():
        pass

    evidence = []
    probes = [{"name": "original movement", "controls": ["ArrowLeft", 8], "before": "player.x",
               "wait_until": "typeof score === 'number'", "expr": "player.x < before"},
              {"name": "no added points", "expr": "score > 0"},
              {"name": "missing statistic", "expr": "nonexistent_points > 0"}]
    asyncio.run(playtest(preview_path(source), probes, "PADDLE", ready, [], evidence.append))
    checks = [event for event in evidence if event["kind"] == "p800_player_check"]
    assert [check["passed"] for check in checks] == [True, False, False]
    assert checks[0]["sent_actions"] == ["ArrowLeft"]
    assert "ReferenceError" in checks[2]["error"]

    evidence.clear()
    blocked = [{"name": "unavailable position", "before": "state.absent", "expr": "false",
                "controls": ["ArrowLeft", 8]}]
    blocked.extend([dict(blocked[0], name="second left check"),
                    dict(blocked[0], name="blocked right", controls=["ArrowRight", 4]),
                    {"name": "working right", "expr": "p800.moveRight"},
                    {"name": "no points for left", "controls": ["ArrowLeft", 2], "expr": "score > 0"},
                    dict(blocked[0], name="blocked pair", controls=["ArrowUp", 4, "ArrowDown", 4])])
    asyncio.run(playtest(preview_path(source), blocked, "PADDLE", ready, [], evidence.append,
                         capture_root=tmp_path, camera=True))
    checks = [e for e in evidence if e["kind"] == "p800_player_check"]
    assert all(not check["passed"] and not check.get("input_sent") for check in checks[:3])
    assert checks[3]["sent_actions"] == ["ArrowRight"]
    replay, pair = [e for e in evidence if e["kind"] == "p800_controls_only"]
    assert replay["sent_actions"] == ["ArrowLeft"] and "passed" not in replay
    assert pair["sent_actions"] == ["ArrowUp", "ArrowDown"] and "passed" not in pair
    held = [e for e in evidence if e["kind"] == "p800_held_frame"]
    assert [frame["sent_actions"] for frame in held[-2:]] == [["ArrowUp"], ["ArrowDown"]]
    assert all(Path(frame["path"]).is_file() for frame in held)
    sequence = [e for e in evidence if e["kind"] in ("p800_before_key", "p800_held_frame")]
    assert [e["label"] for e in sequence[-4:]] == ["Before ArrowUp", "Holding ArrowUp",
                                                   "Before ArrowDown", "Holding ArrowDown"]
    from player_review import p800_feedback_frames
    assert p800_feedback_frames({"play_sequence": sequence}, ["ArrowDown turned the view."]) == sequence[-2:]
    frames = {e["label"]: e for e in evidence if e["kind"] == "p800_frame"}
    for label in ("Played ArrowLeft", "no points for left"):
        assert frames[label]["sent_actions"] == ["ArrowLeft"] and not frames[label]["confirmed_actions"]
    assert frames["working right"]["confirmed_actions"] == ["ArrowRight"]


def test_vm_startup_fault_keeps_board_and_browser_diagnostics(tmp_path):
    from p800 import P800ValidationError, validate

    root = machine_root()
    starter = re.search(r"```html\n(.*?)\n```", (root / "P800.md").read_text(), re.S)[1]
    source = tmp_path / "PADDLE.HTML"
    source.write_text(starter.replace("function frame() {", """function frame() {
        var target = 7;
        target.save();"""))
    events = []
    with pytest.raises(P800ValidationError, match="Compiled KU5P game fault") as failure:
        asyncio.run(validate(source, "PADDLE", [], root, observe=events.append))
    assert failure.value.stage == "board"
    assert "Chrome startup:" in str(failure.value) and "save" in str(failure.value)
    assert failure.value.preview.is_file()
    assert not any(event["kind"] in ("p800_board_export", "p800_browser_ready", "p800_player_check")
                   for event in events)


@pytest.mark.parametrize(("startup_only", "unbound"), [(False, False), (True, False), (False, True)])
def test_pending_startup_fault_precedes_browser_ready(tmp_path, startup_only, unbound):
    from p800 import PlayerStartupFault, playtest

    preview = tmp_path / "preview.html"
    preview.write_text("""<div id="status">Running</div><iframe></iframe><script>
    const realm = document.querySelector('iframe').contentWindow;
    realm._tbSRole = 8;
    realm._tbSViewport = 0;
    realm._tbSProgram = "PADDLE.HTM";
    realm.tbCopyBits = () => {};
    realm.toolbox = () => 0x17fff;
    const canvas = realm.document.createElement('canvas');
    canvas.width = 800;
    canvas.height = 600;
    realm.document.body.appendChild(canvas);
    realm._ku_error = {name: 'TypeError'};
    realm._ku_pending = true;
    </script>""" + ("""<script>
    realm._ku_error = {name: 'ReferenceError'};
    canvas.getContext('2d')._unboundReads = new WeakMap([[realm._ku_error, {name: 'COLS', line: 5}]]);
    </script>""" if unbound else ""))
    async def ready():
        pytest.fail("The failed preview was reported ready")

    expected = 'ReferenceError: versioned script line 5 read "COLS"' if unbound else 'TypeError'
    with pytest.raises(PlayerStartupFault, match=f"stopped in Chrome with {expected}"):
        asyncio.run(playtest(preview, [], "PADDLE", ready, [], startup_only=startup_only))


def test_replay_reports_only_persistent_clipped_control_labels(tmp_path):
    from p800 import validate

    root = machine_root()
    starter = re.search(r"```html\n(.*?)\n```", (root / "P800.md").read_text(), re.S)[1]
    source = tmp_path / "PADDLE.HTML"
    source.write_text(starter.replace("function frame() {", """var scroll = 0;
    function frame() {
        scroll = (scroll + 1) % 32;
        ctx.font = "8px monospace";
        ctx.fillText("R RESTART", 760, 50);
        ctx.fillText("SPACE JUMP", 720, 70);
        ctx.fillText("PRESS R", -12 - scroll, 90);
        ctx.fillText("MARKER", 780, 110);
        ctx.fillText("SHARDS " + Math.floor(scroll / 12), 100, 27);
        ctx.fillText("COINS 0", 24, 16);
        ctx.fillText("    PAD", 4, 16);
        ctx.fillText("CLEAR", 32, 16);
        ctx.fillText("\\u25C0", 80, 360);
        ctx.fillText("\\u25B6", 120, 360);
        ctx.fillText("oo", 200, 28);"""))
    probe = {"name": "move", "before": "state.player.x", "controls": ["ArrowLeft", 24],
             "expr": "state.player.x < before"}
    events = []
    warnings = asyncio.run(validate(source, "PADDLE", [probe], root, observe=events.append))
    assert len(warnings) == 4 and warnings[0] == 'Part of the control label "R RESTART" was outside the screen.'
    hud = warnings[1:3]
    assert any(re.fullmatch(r'The label "SHARDS \d" crosses into the menu bar\.', note) for note in hud)
    assert [e["observation"] for e in events if e["kind"] == "p800_clipped_control"] == warnings[:1]
    assert 'The system menu icon covers lettering in "COINS 0".' in hud
    assert [e["observation"] for e in events if e["kind"] == "p800_hud_label"] == hud
    assert [e["observation"] for e in events if e["kind"] == "p800_control_glyphs"] == [
        "Different direction arrows rendered as identical question marks."
    ]


def test_capacity_feedback_distinguishes_resources():
    from p800 import board_headroom, capacity_feedback

    certification = {"usage": {"variables": 1018, "names": 1618, "code_bytes_including_trailers": 181148},
                     "limits": {"variables": 1024, "names": 2048, "code_bytes_including_trailers": 196608}}
    warning = board_headroom(certification)
    assert "6 variable slots left" in warning and "15460 program bytes left" in warning
    assert "names" not in warning and not board_headroom({})
    assert "2 over the 1024 limit" in capacity_feedback("n_vars 1026 > MAX_VARS 1024")

    feedback = capacity_feedback("name count 2083 > NAME_CAP 2048")
    assert "35 over" in feedback and "2048" in feedback
    assert "compiled names" in feedback
    dynamic = capacity_feedback("string table overflow (2049 > 2048) at IP 10477. The next string was part of an RGB color.")
    assert "1 over" in dynamic and "fixed palette" in dynamic and "compiled names" not in dynamic
    assert "string bytes" in capacity_feedback("name bytes 61441 > NAME_BYTES 61440")
    size = capacity_feedback("KU5P compile/model: executable 59047 words > CODE_WORDS 49152")
    assert "9895 over the 49152 limit" in size and "compiled program words" in size
    assert "object fields" in capacity_feedback("object slots 33 > 32 writing key 'status'")
    heap = capacity_feedback("object heap overflow (961 > 960)")
    assert "full at 960" in heap and "961 was the first to fail" in heap
    assert "1 over" not in heap
    assert "indexed collection" in capacity_feedback("object slots 33 > 32 writing key '32'")
    assert "array elements" in capacity_feedback("array length 136 > 128")
    assert not capacity_feedback("Compilation succeeded")


def test_export_preserves_plain_records_used_by_an_ordinary_script():
    import subprocess
    from textwrap import dedent
    source = r"""
    from tools.game_export import prepare_game
    from tools.compile_js import lower_game_logic

    record = '<script data-ku5p-logic>var entry = {count: 12}, values = [1];</script>'
    for use in ("entry.count", "values[0]"):
        plain = prepare_game(record + f"<script>var observed = {use};</script>", "CHECK", [])
        assert 'use ku5p 1' not in plain and 'data-ku5p-logic' not in plain
        assert "_ku_set(" not in lower_game_logic(plain)
    explicit = record.replace(">var", '>"use ku5p 1"; var')
    assert explicit in prepare_game(explicit + '<script>var observed = entry.count;</script>', "CHECK", [])
    for unrelated in ('<script>var label = "entry.count";</script>',
                      '<script data-host="chrome">var observed = entry.count;</script>',
                      '<script>var observed = table.entry.count;</script>'):
        assert '"use ku5p 1";' in prepare_game(record + unrelated, "CHECK", [])
    """
    subprocess.run([sys.executable, "-c", dedent(source)], cwd=machine_root(), check=True)


def test_versioned_call_diagnostic_reports_the_original_html_line():
    import subprocess

    source = r"""from functional_model.compiler import CompileError
from tools.compile_js import lower_game_logic

for tag in ('<script data-ku5p-logic>', '<script id="logic" data-ku5p-logic>'):
    html = '\n'.join((
        '<!DOCTYPE html>',
        '<html><body>',
        tag,
        '"use ku5p 1";',
        '(function () {})();',
        '</script>',
        '</body></html>',
    ))
    try:
        lower_game_logic(html)
    except CompileError as error:
        assert error.line == 5, error.line
        assert "cannot immediately invoke a function expression" in error.message
        assert "named functions at the script's top level" in error.message
    else:
        raise AssertionError("The unsupported call passed")

enumeration = '<html>\n<script data-ku5p-logic>\n"use ku5p 1";\nfor (var field in {x: 1}) {}\n</script></html>'
try:
    lower_game_logic(enumeration)
except CompileError as error:
    assert error.line == 4, error.line
    assert 'Object.keys or Object.entries' in error.message
else:
    raise AssertionError('The unsupported versioned enumeration passed')

for tag in ('<script title="data-ku5p-logic">', '<script data-host="chrome" data-ku5p-logic>'):
    html = tag + 'window.init();</script>'
    assert lower_game_logic(html) == html

body = '\n"use ku5p 1";\n(function () {})();\n'
canvas = '<script data-ku5p-canvas>' + body + '</script>'
ordinary = lower_game_logic(canvas)
assert 'use ku5p 1' not in ordinary and '(function () {})();' in ordinary
assert len(ordinary) == len(canvas) and ordinary.splitlines()[2:] == canvas.splitlines()[2:]
for tag in ('<script>', '<script data-ku5p-logic data-ku5p-canvas>'):
    try:
        lower_game_logic(tag + body + '</script>')
    except CompileError as error:
        assert error.line == 3 and "cannot immediately invoke" in error.message
    else:
        raise AssertionError("Versioned logic bypassed validation")

invalid = '<html>\n<script data-ku5p-logic>\n"use ku5p 1";\nvar x = :;\n</script></html>'
try:
    lower_game_logic(invalid)
except CompileError as error:
    assert error.line == 4 and error.message == 'Unexpected token :', vars(error)
else:
    raise AssertionError("The syntax error was accepted")
"""
    subprocess.run([sys.executable, "-c", source], cwd=machine_root(), check=True)


def test_resident_session_diagnostics_distinguish_about_and_input_faults():
    import subprocess

    source = """from tools.p800_preview import check_browser_services, enumeration_diagnostic, resident_session_fault, heap_observation
from tools.toolbox_linker import WORDS, compile_linked
from types import SimpleNamespace

heap = SimpleNamespace(_value_strings=["x", "y", "next", "unknown value"],
                       _value_objects=[None, {}] + [{0: 42, 2: 17, 1: 0}, {1: 8, 2: 7, 0: 4}] * 8
                                      + [{3: 777}, {55: 456}] * 20)
assert heap_observation(heap) == " Live objects at failure: 16 with fields next, x, y."
assert heap_observation(SimpleNamespace()) == ""

chunk = compile_linked('var ready = true;')
about = chunk.functions['tbSessionProperty'][0]
missing = 'ERROR: HM VALUE64: VM software fault 3'
assert resident_session_fault(chunk, missing, checkpoint_ip=about) == f'{missing} at IP {about}'
assert resident_session_fault(chunk, missing, checkpoint_ip=-1) == missing
assert resident_session_fault(chunk, missing + ' at IP 1', checkpoint_ip=about) == missing + ' at IP 1'
controls = chunk.functions['_tbSessionList'][0]
transform = chunk.functions['tbSessionTransform'][0]
port = chunk.functions['tbPortPush'][0]
assert 'About box' in resident_session_fault(chunk, f'array length 129 > 128 at IP {about}')
assert 'non-text event name' in resident_session_fault(chunk, f'CALL_NATIVE requires a string Value at IP {controls}')
assert 'canvas drawing context' in resident_session_fault(chunk, f'unsupported CALL_METHOD kind 1.setTransform at IP {transform}')
assert 'canvas drawing context' in resident_session_fault(chunk, f'unsupported CALL_METHOD setTransform for Value kind 4 at IP {transform}')
assert 'canvas drawing context' in resident_session_fault(chunk, f'unsupported CALL_METHOD kind None.save at IP {port}')
gradient = f'unsupported CALL_METHOD kind 1.addColorStop at IP {WORDS + 50}'
assert gradient in resident_session_fault(chunk, gradient)
assert 'named 2D screen context' in resident_session_fault(chunk, gradient)
try:
    check_browser_services('tbSessionProperty(0, 8);')
except ValueError as error:
    assert 'in place of the canvas drawing context' in str(error)
else:
    raise AssertionError('The session property call was missing its drawing context')
try:
    check_browser_services("var ctx=canvas.getContext('2d'); ctx.fillStyle='hsla('+hue+')';")
except ValueError as error:
    assert 'drawing color uses HSL' in str(error)
else:
    raise AssertionError('The game used an unsupported drawing color')
try:
    check_browser_services('Object.defineProperty(window, "state", {get: function(){return live;}});')
except ValueError as error:
    assert 'does not support property descriptors' in str(error)
else:
    raise AssertionError('The board state getter should be reported before execution')
try:
    check_browser_services('tbSessionProgram("STACKING-TOWER.HTML");', expected_card='STACKING.HTM')
except ValueError as error:
    assert 'STACKING-TOWER.HTML' in str(error) and 'STACKING.HTM' in str(error)
else:
    raise AssertionError('The card name mismatch should be reported before execution')
check_browser_services('tbSessionProgram("STACKING.HTM");', expected_card='STACKING.HTM')
canvas = "var ctx = canvas.getContext('2d');"
for draw in ["ctx.drawImage('jmr:spr:2', 0, 0);",
             "var sky = 'jmr:spr:2'; ctx.drawImage(sky, 0, 0);"]:
    try:
        check_browser_services(canvas + draw)
    except ValueError as error:
        assert "sheet name as text" in str(error)
    else:
        raise AssertionError("The sprite source was text")
check_browser_services(canvas + "var sky = 'jmr:spr:2'; sky = load(sky); ctx.drawImage(sky, 0, 0);")
check_browser_services(canvas + "var sky = 'jmr:spr:2'; function paint(sky){ ctx.drawImage(sky, 0, 0); }")
check_browser_services(canvas + "var sky = new Image(); sky.src = 'jmr:spr:2'; ctx.drawImage(sky, 0, 0);")
scripts = '\\n'.join([
    '<script data-ku5p-logic>Object.entries(a)</script>',
    '<script type="data-ku5p-logic">Object.entries(b)</script>',
    '<script data-host="chrome">Object.entries(c)</script>',
    '<script type="application/json">"Object.entries(d)"</script>',
    '<script>var a="Object.entries(e)"; other.Object.entries(f);</script>',
    '<script>Object.entries(g); Object.entries(h);</script>',
    '<script>Object.keys(i);</script>',
])
assert 'HTML line 6.' in enumeration_diagnostic(scripts, 'entries', failed_line=6)
assert enumeration_diagnostic(scripts, 'entries', failed_line=1) == ''
assert 'HTML line 7.' in enumeration_diagnostic(scripts, 'keys')
loops = scripts + '\\n<script>for (var k in o) {} for (v of a) {}</script>'
assert 'for-in at HTML line 8.' in enumeration_diagnostic(loops, 'entries', failed_line=6)
assert 'for-in at HTML line 8.' in enumeration_diagnostic(loops, 'keys', failed_line=8)
assert enumeration_diagnostic(loops, 'entries', failed_line=8) == ''
for code, conflict in [
    ('function tbSessionFrame(fn){}', True),
    ('function custom(){function tbSessionFrame(fn){} }', False),
    ('var old = function tbSessionFrame(fn){};', False),
]:
    try:
        check_browser_services(code + ' window.AudioContext;', artwork_errors=['Missing artwork'])
    except ValueError as error:
        assert 'Missing artwork' in str(error) and 'browser API' in str(error)
        assert ('redefines resident Toolbox functions: tbSessionFrame' in str(error)) == conflict
    else:
        raise AssertionError('A known artwork error should still reject the program.')
try:
    check_browser_services('var p = new Promise(done); img.src = sheet.toDataURL("image/png");')
except ValueError as error:
    assert 'new Promise' in str(error) and 'cannot turn a canvas into a PNG' in str(error)
else:
    raise AssertionError('The two independent board incompatibilities should be reported together')
for declaration, diagnostic in (
    ('window.tbSessionProgram({filename:"STACKING.HTM"});', 'card filename STACKING.HTM as text'),
    ('window.tbSessionProperty(ctx, 1, 8);', 'role 8 in session property 0'),
    ('tbSessionProperty(ctx, 0, "Asteroids");', 'role 8 in session property 0'),
    ('var audio = new (window.AudioContext || window.webkitAudioContext)();',
     'window.AudioContext is a browser API'),
    ('var clip = URL.createObjectURL(new Blob([bytes]));', 'URL.createObjectURL is a browser API'),
    ('var inputKeys = Object.create(parent);', 'KU5P does not support Object.create'),
    ("img.src = sheetCanvas.toDataURL('image/png');", 'cannot turn a canvas into a PNG'),
):
    try:
        check_browser_services(declaration, expected_card='STACKING.HTM')
    except ValueError as error:
        assert diagnostic in str(error), error
    else:
        raise AssertionError('The malformed session setup was accepted')
check_browser_services('tbSessionProperty(ctx,0,8); tbSessionProperty(ctx,1,0);', expected_card='STACKING.HTM')
try:
    check_browser_services('tbSessionProperty(ctx,0,8);\\nwindow.tbSessionProperty(ctx,1,8);', expected_card='STACKING.HTM')
except ValueError as error:
    assert 'line 2' in str(error) and 'property 1 sets the viewport' in str(error)
else:
    raise AssertionError('The added game role masked an invalid viewport')
try:
    check_browser_services('tbSessionProperty(ctx,0,"Asteroids"); tbSessionFrame();', expected_card='ASTEROID.HTM')
except ValueError as error:
    assert 'role 8 in session property 0' in str(error) and 'tbSessionFrame needs the function' in str(error)
else:
    raise AssertionError('The missing frame callback should be diagnosed with the wrong role')
game_fault = f'array length 129 > 128 at IP {WORDS}'
assert resident_session_fault(chunk, game_fault) == game_fault
native = f'native ID 57 argument error at IP {WORDS}: tagged Value is not a Number'
assert resident_session_fault(chunk, native) == native.replace('native ID 57', 'Math.ceil')
from functional_model.bytecode import Op
direct = compile_linked('registerPad("left", 2);')
call = next(ip for ip in range(WORDS, len(direct.code)) if direct.code[ip][0] == Op.CALL_VAL)
fault = f'CALL_VAL requires a function handle at IP {call}'
assert "'registerPad' was not callable" in resident_session_fault(direct, fault)
direct.code.append((Op.JUMP, call))
assert 'was not callable' not in resident_session_fault(direct, fault)
try:
    compile_linked('function tbSessionProgram() {}')
except ValueError as error:
    assert str(error).endswith('tbSessionProgram')
else:
    raise AssertionError('The application redefined a resident function')
"""
    subprocess.run([sys.executable, "-c", source], cwd=machine_root(), check=True)


def test_versioned_logic_with_a_null_literal_uses_normal_lowering():
    import subprocess

    source = '''from functional_model.modern_source import lower_source

lowered = lower_source('"use ku5p 1"; var pending = null; function ready() {return pending === null;}')
assert "function ready(" in lowered
assert "_ku_" in lowered
numeric = '\\nvar elapsed = 0; elapsed += 16;'
assert lower_source('"use ku5p 1"' + numeric) == numeric
'''
    subprocess.run([sys.executable, "-c", source], cwd=machine_root(), check=True)


def test_unbound_source_locations_are_only_emitted_for_the_diagnostic_player():
    import subprocess

    source = r'''from tools.compile_js import lower_game_logic
html = '<script data-ku5p-logic>\n"use ku5p 1";\nvar value = missingName;\n</script>'
for options in ({}, {"chrome_float32": True}):
    emitted = lower_game_logic(html, **options)
    assert '_ku_fail("ReferenceError")' in emitted and '_ku_noteUnbound' not in emitted
preview = lower_game_logic(html, chrome_float32=True, trace_unbound_reads=True)
assert '_ku_noteUnbound(_ku_fail("ReferenceError"),_ku_error,"missingName",3)' in preview
'''
    subprocess.run([sys.executable, "-c", source], cwd=machine_root(), check=True)


def test_ordinary_canvas_reads_typed_coordinates_returned_from_versioned_logic():
    import subprocess

    source = """from tools.compile_js import lower_game_logic, compile_html_text, encode_html_chunk
from functional_model.jsb_format import ProgramImage
from hardware_model.js_vm import JsHwVm
logic = '''<script data-ku5p-logic>"use ku5p 1";
var points=null;
function setup(){points=new Int16Array(3);points[1]=-18;}
function coords(){return points;}
</script>'''
draw = '''<script data-ku5p-canvas>
var result=0;
function sample(){var points=null; points=coords(); var i=0; result=points[i+1]/2;}
setup();sample();
</script>'''
for chrome in (True,False):
    out=lower_game_logic(logic+draw,chrome_float32=chrome)
    assert '_ku_get(points,(i+1))' in out
    for shadow in ('var points=[10,20];','var points=null;', 'var points=other();',
                   'var points=coords();points[1]=3;'):
        other=draw.replace('var points=null; points=coords();',shadow)
        assert lower_game_logic(logic+other,chrome_float32=chrome).endswith(other)
model=JsHwVm()
model.load_image(ProgramImage(encode_html_chunk(compile_html_text(logic+draw))))
assert not model.error, model.error
assert model.globals['result']==-9
"""
    subprocess.run([sys.executable, "-c", source], cwd=machine_root(), check=True)


def test_integer_lookup_uses_array_pool_without_changing_record_semantics():
    import subprocess

    source = """from functional_model.compiler import compile_source
from functional_model.game_layout import layout
from functional_model.jsb_format import ProgramImage
from hardware_model.js_vm import JsHwVm

program = '''var table={};
function mark(x){var index=x|0; var old=table[index]; table[index]=x+1; return old;}
for(var i=0;i<300;i++)mark(i);
var ok=mark(214)===215 && mark(1023)===undefined && mark(1024)===undefined
    && mark(-1)===undefined && mark(1023)===1024 && mark(1024)===1025 && mark(-1)===0;'''
lowered = layout(program)
assert '_ku_index_table' in lowered
model = JsHwVm()
model.load_image(ProgramImage.from_chunk(compile_source(lowered), v2=True, value64=True))
assert not model.error, model.error
assert model.globals['ok'] is True
for other in (program+'var alias=table;', program+'var keys=Object.keys(table);',
              program.replace('x|0','x'),program.replace('return old','index++; return old'),
              program+'var z=table[0];',program.replace('var old','delete table[index];var old')):
    assert layout(other)==other
"""
    subprocess.run([sys.executable, "-c", source], cwd=machine_root(), check=True)


def test_short_p800_scripts_stably_sort_copied_records():
    import subprocess

    source = """from functional_model.compiler import compile_source
from functional_model.game_layout import layout
from functional_model.jsb_format import ProgramImage
from hardware_model.js_vm import JsHwVm

program = '''function sortedCopy(a){var v=a.slice(0);v.sort(function(x,y){return y.z-x.z;});return v;}
var data=[{z:1},{z:3},{z:2},{z:3},{z:0}];var a=sortedCopy(data);
var ok=a[0]===data[1]&&a[1]===data[3]&&a[2].z===2&&a[3].z===1&&a[4].z===0;'''
lowered = layout(program)
assert '_jmr_order_down_z' in lowered
model = JsHwVm()
model.load_image(ProgramImage.from_chunk(compile_source(lowered), v2=True, value64=True))
assert not model.error, model.error
assert model.globals['ok'] is True
"""
    subprocess.run([sys.executable, "-c", source], cwd=machine_root(), check=True)


def test_versioned_logic_prepends_multiple_items_on_ku5p():
    import subprocess

    source = '''from functional_model.jsb_format import ProgramImage
from hardware_model.js_vm import JsHwVm
from tools.compile_js import compile_html_text, encode_html_chunk

program = """<script data-ku5p-logic>"use ku5p 1";
var items = [3];
var length = items.unshift(1,2);
var emptyLength = items.unshift();
var outcome = length * 10000 + emptyLength * 1000 + items[0] * 100 + items[1] * 10 + items[2];
</script>"""
for html in (program, program.replace('script data-ku5p-logic', 'script type="data-ku5p-logic"')):
    model = JsHwVm()
    model.load_image(ProgramImage(encode_html_chunk(compile_html_text(html))))
    model.frame_tick()
    assert model.error is None, model.error
    assert model.globals['outcome'] == 33123, model.globals
'''
    subprocess.run([sys.executable, "-c", source], cwd=machine_root(), check=True)


def test_versioned_to_string_preserves_numbers_and_custom_receivers():
    import subprocess

    source = '''from functional_model.jsb_format import ProgramImage
from hardware_model.js_vm import JsHwVm
from tools.compile_js import compile_html_text, encode_html_chunk

program = """<script data-ku5p-logic>"use ku5p 1";
var calls = 0;
function score() { calls++; return -12; }
var record = {value: 5, toString: function() { return this.value; }};
var ok = score().toString() === "-12" && calls === 1 && record.toString() === 5
    && true.toString() === "true" && ("a" + "b").toString() === "ab";
</script>"""
model = JsHwVm()
model.load_image(ProgramImage(encode_html_chunk(compile_html_text(program))))
model.frame_tick()
assert model.error is None, model.error
assert model.globals['ok'] is True
'''
    subprocess.run([sys.executable, "-c", source], cwd=machine_root(), check=True)


def test_versioned_do_while_checks_after_the_body_on_ku5p():
    import subprocess

    source = '''from functional_model.jsb_format import ProgramImage
from hardware_model.js_vm import JsHwVm
from tools.compile_js import compile_html_text, encode_html_chunk

program = """<script data-ku5p-logic>"use ku5p 1";
var i = 0, tests = 0, visits = 0, once = 0;
function again() { tests++; return i < 4; }
do { i++; if (i === 1) continue; if (i === 3) break; visits++; } while (again());
do { once++; } while (false);
function leave() { do { return 7; } while (again()); return 0; }
var result = leave();
</script>"""
model = JsHwVm()
model.load_image(ProgramImage(encode_html_chunk(compile_html_text(program))))
model.frame_tick()
assert model.error is None, model.error
assert [model.globals[k] for k in ('i', 'tests', 'visits', 'once', 'result')] == [3, 2, 1, 1, 7]
'''
    subprocess.run([sys.executable, "-c", source], cwd=machine_root(), check=True)


def test_call_inlining_respects_future_slots_in_a_spilled_frame():
    import subprocess

    source = '''from functional_model.bytecode import VM
from functional_model.compiler import compile_source

bindings = ', '.join(f'slot{i}={i}' for i in range(16))
program = f"""
function small(extra) {{ return extra + 1; }}
function wide() {{
  var {bindings};
  var result = small(3);
  var later = 2;
  return result + later + later + result;
}}
var output = wide();
"""
vm = VM()
vm.run(compile_source(program))
assert vm.globals['output'] == 12, vm.globals
'''
    subprocess.run([sys.executable, "-c", source], cwd=machine_root(), check=True)


def test_versioned_packed_buffers_copy_initial_values_on_ku5p():
    import subprocess

    source = '''from functional_model.jsb_format import ProgramImage
from hardware_model.js_vm import JsHwVm
from tools.compile_js import compile_html_text, encode_html_chunk

program = """<script data-ku5p-logic>"use ku5p 1";
var positions = new Int16Array([150, 640, -300]);
var copy = new Int16Array(positions);
positions[0] = 5;
var heights = new Float32Array([0.25, -6.5]);
var indices = new Int32Array(240);
indices.fill(-9);
indices[64]=2147483648;
indices[239]=123456789;
var unsigned = new Uint32Array(indices);
var packedOK = indices[64]===-2147483648 && unsigned[64]===2147483648 &&
    unsigned[63]===4294967287 && indices[239]===123456789 &&
    indices.byteLength===960 && indices[240]===undefined;
var result = copy[0] + copy[1] + copy[2] + positions[0] + heights[0] + heights[1];
</script>"""
model = JsHwVm()
model.load_image(ProgramImage(encode_html_chunk(compile_html_text(program))))
model.frame_tick()
assert model.error is None, model.error
assert model.globals['result'] == 488.75
assert model.globals['packedOK']
'''
    subprocess.run([sys.executable, "-c", source], cwd=machine_root(), check=True)


def test_control_release_precedes_idle_frames():
    from p800 import check_probe
    events = []

    class Keys:
        async def down(self, key):
            events.append(("down", key))

        async def up(self, key):
            events.append(("up", key))

    class Realm:
        async def evaluate(self, expression, *args):
            if args:
                events.append(("frames", args[0]))
            return True

    plan = '<probes>[{"controls":["J",2,null,16,"j",2],"wait_frames":2,"expr":"p800.canvas"}]</probes>'
    probe, = plan_probes(GameAgent, plan)
    evidence = {}
    assert asyncio.run(check_probe(SimpleNamespace(keyboard=Keys()), Realm(), probe, evidence))
    assert evidence["input_sent"] is True
    assert events == [
        ("down", "KeyJ"), ("frames", 2), ("up", "KeyJ"), ("frames", 16),
        ("down", "KeyJ"), ("frames", 2), ("up", "KeyJ"), ("frames", 2),
    ]


def test_board_replay_sends_uppercase_letters_only_with_shift():
    import subprocess

    source = '''from types import SimpleNamespace
from tools.p800_preview import exercise_first_input

keys = []
model = SimpleNamespace(input=SimpleNamespace(key_event=lambda *event: keys.append(event)),
                        error=False, frame_tick=lambda: None)
assert exercise_first_input(model, 'R')
assert exercise_first_input(model, {'keys': ['Shift', 'KeyH']})
assert keys == [(82, 'r', True), (82, 'r', False), (16, 'Shift', True),
                (72, 'H', True), (72, 'H', False), (16, 'Shift', False)]
'''
    subprocess.run([sys.executable, "-c", source], cwd=machine_root(), check=True)


def test_full_board_check_waits_for_each_frame_and_stops_on_stall():
    from p800 import full_model_output

    async def run():
        stdout, stderr = asyncio.StreamReader(), asyncio.StreamReader()
        proc = SimpleNamespace(stdout=stdout, stderr=stderr, wait=lambda: asyncio.sleep(0))
        stdout.feed_data(b"board report")
        stdout.feed_eof()

        async def frames():
            for _ in range(5):
                await asyncio.sleep(0.06)
                stderr.feed_data(b"KU5P model advanced across 100 new scanlines.\n")
            stderr.feed_data(b"KU5P model completed a frame.\n")
            stderr.feed_data(b"actual diagnostic\n")
            stderr.feed_eof()

        result, _ = await asyncio.gather(full_model_output(proc, idle_seconds=0.2), frames())
        assert result == (b"board report", b"actual diagnostic")
        proc.stderr = asyncio.StreamReader()
        with pytest.raises(asyncio.TimeoutError):
            await full_model_output(proc, idle_seconds=0.01)

    asyncio.run(run())


def test_ku5p_raster_progress_requires_new_valid_rows_per_frame():
    import subprocess
    import sys

    program = """
from functional_model.jsb_format import ProgramImage
from hardware_model.js_vm import JsHwVm
from tools.compile_js import compile_html_text, encode_html_chunk
from tools.p800_preview import VerificationMedia
vm = JsHwVm()
m = vm._m
m._media_factory = VerificationMedia
image = ProgramImage(encode_html_chunk(compile_html_text("<script>var first = toolbox(16,0,0,0);</script>")))
vm.load_image(image)
media = m._media
assert isinstance(media, VerificationMedia)
for _ in range(2):
    for y in range(100):
        media.execute(m, 24, y << 16, 1, 0xff000001)
    for y in range(100):
        media.execute(m, 24, y << 16, 1, 0xff000001)
    for y in range(600, 800):
        media.execute(m, 24, y << 16, 1, 0xff000001)
    media.next_frame()
"""
    result = subprocess.run([sys.executable, "-c", program], cwd=machine_root(), check=True,
                            capture_output=True, text=True)
    assert result.stderr.splitlines() == ["KU5P model advanced across 100 new scanlines."] * 2


def test_plan_normalizes_nested_actions_and_excludes_constant_checks():
    plan = """<probes>[
      {"name":"placeholder","expr":"true"},
      {"name":"turn","expr":"state.turn > before","before":"state.turn",
       "controls":[["Right",12],["",4]]},
      {"name":"start","expr":"state.started","controls":[{"key":"Enter","frames":2}]},
      {"name":"bad","expr":"state.started","controls":[[12,2]]}
    ]</probes>"""
    turn, start, bad = plan_probes(GameAgent, plan)
    assert turn["controls"] == ["ArrowRight", 12, None, 4]
    assert start["controls"] == ["Enter", 2]
    assert "input_error" in bad


def test_passive_timing_and_invalid_starting_samples_are_not_player_actions():
    from p800 import player_action

    plan = """<probes>[
      {"name":"timer","expr":"state.tick > before","before":"state.tick","controls":[null,120]},
      {"name":"move","expr":"state.x > before.x","before":{"state":"playing"},"controls":["Right",4]}
    ]</probes>"""
    timing, malformed = plan_probes(GameAgent, plan)
    assert timing["controls"] == [None, 120] and "input_error" not in timing
    assert "starting sample" in malformed["input_error"]
    assert not player_action(timing) and not player_action(malformed)


def test_literal_opening_position_is_required_before_replaying_movement():
    plan = """<probes>[
      {"name":"move","expr":"state.player.x > 130","before":{"x":120},"controls":["ArrowRight",20]},
      {"name":"flap","expr":"state.player.vy < 0","before":{"vy":0},"controls":["Space",2]},
      {"name":"other","expr":"state.player.x > 130","before":{"y":120},"controls":["ArrowRight",20]}
    ]</probes>"""
    move, flap, other = plan_probes(GameAgent, plan, fresh=True)
    assert (move["wait_until"], move["controls"], move["expr"]) == (
        "state.player.x === 120", ["ArrowRight", 20], "state.player.x > 130")
    assert flap["wait_until"] == "state.player.vy === 0" and flap["expr"] == "state.player.vy < 0"
    assert "input_error" in other


def test_replay_keeps_compact_pointer_positions_and_timed_pauses():
    from p800 import player_action

    plan = """<probes>[
      {"name":"move","expr":"state.moved","controls":["click@400,300",4,"R",4,"drag@680,220->580,220",10]},
      {"name":"pause","expr":"state.ready","controls":["wait_frames",60]},
      {"name":"outside","expr":"state.ready","controls":["click@800,0",2]},
      {"name":"incomplete","expr":"state.ready","controls":["drag@400,300",4,"R",2]}
    ]</probes>"""
    move, pause, outside, incomplete = plan_probes(GameAgent, plan)
    assert move["controls"] == [{"click":[400,300]},4,"R",4,{"drag":[[680,220],[580,220]]},10]
    assert pause["controls"] == [None, 60] and not player_action(pause)
    assert "input_error" in outside and "input_error" in incomplete


def test_p800_replays_explicit_input_lists_and_single_key_presses():
    from p800 import player_action

    plan = """<probes>[
      {"name":"move","inputs":[{"key":"Right","frames":12},{"key":null,"frames":10}],"expr":"state.ready"},
      {"name":"drop","key":"space","wait_frames":3,"expr":"state.falling"},
      {"name":"idle","key":null,"wait_frames":30,"expr":"state.ready"},
      {"name":"turn","controls":{"keys":["ArrowLeft"],"frames":3},"expr":"state.ready"},
      {"name":"wait","controls":{"key":null,"frames":20},"expr":"state.ready"},
      {"name":"drop_and_wait","controls":{"key":"Space","wait_frames":90},"expr":"state.ready"},
      {"name":"wait_only","controls":{"key":null,"wait_frames":12},"expr":"state.ready"},
      {"name":"chord","controls":{"keys":["ArrowLeft","Shift"],"frames":3},"expr":"state.ready"},
      {"name":"duplicate","controls":{"keys":["ArrowLeft","Left"],"frames":3},"expr":"state.ready"},
      {"name":"singular","control":{"key":"z","frames":2},"expr":"state.ready"},
      {"name":"singular_idle","control":{"key":null,"frames":2},"expr":"state.ready"}
    ]</probes>"""
    move, drop, idle, turn, wait, drop_and_wait, wait_only, chord, duplicate, singular, singular_idle = plan_probes(GameAgent, plan)
    assert move["controls"] == ["ArrowRight", 12, None, 10] and player_action(move)
    assert drop["controls"] == ["Space", 1] and drop["wait_frames"] == 3 and player_action(drop)
    assert idle["wait_frames"] == 30 and not player_action(idle)
    assert turn["controls"] == ["ArrowLeft", 3] and player_action(turn)
    assert wait["controls"] == [None, 20] and not player_action(wait)
    assert drop_and_wait["controls"] == ["Space", 1] and drop_and_wait["wait_frames"] == 90
    assert wait_only["wait_frames"] == 12 and not player_action(wait_only)
    assert chord["controls"] == [{"keys": ["ArrowLeft", "Shift"]}, 3] and player_action(chord)
    assert "input_error" in duplicate
    assert singular["controls"] == ["z", 2] and player_action(singular)
    assert singular_idle["wait_frames"] == 2 and not player_action(singular_idle)


def test_p800_fresh_probes_use_the_state_object_across_all_samples():
    plan = """<probes>[{"name":"turn","controls":["Right",4],"before":"game.heading",
      "wait_until":"game.ready", "expr":"game && game.heading !== before && state.game !== 'game.done'"}]</probes>"""
    fresh, = plan_probes(GameAgent, plan, fresh=True)
    existing, = plan_probes(GameAgent, plan)
    assert fresh["before"] == "state.heading" and fresh["wait_until"] == "state.ready"
    assert fresh["expr"] == "state && state.heading !== before && state.game !== 'game.done'"
    assert existing["before"] == "game.heading" and existing["controls"] == fresh["controls"]
    function_spelling = plan.replace("game.heading", "state().heading").replace("game.ready", "state().ready")
    updated, = plan_probes(GameAgent, function_spelling, fresh=True)
    assert updated == fresh
    scoped = plan.replace("game && game.heading", "window.game && window.game.heading")
    assert plan_probes(GameAgent, scoped, fresh=True) == [fresh]
    assert "window.game.heading" in plan_probes(GameAgent, scoped)[0]["expr"]
    assert plan_probes(GameAgent, function_spelling)[0]["before"] == "state().heading"


def test_opening_check_only_samples_a_baseline_for_a_comparison():
    plan = """<probes>[
      {"name":"opening","before":"idle","expr":"state.move === 'idle'"},
      {"name":"progress","before":"state.frames","wait_frames":2,"expr":"state.frames > before"},
      {"name":"input","before":"state.x","controls":["ArrowLeft",2],"expr":"state.ready"}
    ]</probes>"""
    opening, progress, action = plan_probes(GameAgent, plan)
    assert opening == {"name": "opening", "expr": "state.move === 'idle'"}
    assert progress["before"] == "state.frames"
    assert action["before"] == "state.x"


def test_change_checks_need_a_step_between_the_samples():
    import json
    from p800 import corrected_player_check

    def parse(expr, field, **kwargs):
        probe = dict(name="change", before=field, expr=expr, **kwargs)
        return plan_probes(GameAgent, "<probes>" + json.dumps([probe]) + "</probes>", fresh=True)[0]

    start = "state().screen === 'play' && before === 'title'"
    assert "no replay step" in parse(start, "state().screen")["input_error"]
    assert "input_error" not in parse(start, "state().screen", controls=["Space", 2])
    assert "input_error" in parse("state.lives < before", "state.lives")
    assert "input_error" not in parse("state.lives < before", "state.lives", wait_frames=30)
    assert "input_error" not in parse("state.target > before", "state.score")
    original = parse(start, "state().screen")
    proposal = {"name": "change", "expr": "state.ready", "controls": ["Space", 2]}
    corrected = corrected_player_check(original, proposal, True)
    assert corrected == parse(start, "state().screen", controls=["Space", 2])
    assert corrected_player_check(original, {"name": "change", "expr": "state.ready"}, True) is None
    opening_plan = {"name": "place", "expr": "state.grid[3][4].type === 'commercial'"}
    added_click = {"name": "place", "expr": "state.buildings.length > before",
                   "before": "state.buildings.length", "click": [192, 226]}
    assert corrected_player_check(opening_plan, added_click, False) == {**opening_plan, "click": [192, 226]}


def test_p800_recovers_a_starting_sample_from_a_repeated_expression_field():
    plan = ('<probes>[{"name":"move","expr":"state.x","controls":["ArrowRight",10],'
            '"expr":"state.x > before"}]</probes>')
    check, = plan_probes(GameAgent, plan)
    assert check["before"] == "state.x" and check["expr"] == "state.x > before"
    assert "before" not in GameAgent._extract_probes(plan)[0]


def test_p800_recovers_a_wrapped_player_input_without_overriding_explicit_controls():
    plan = ('<probes>[{"name":"move","expr":"state.player.x > before","before":"state.player.x",'
            '"input":{"controls":["ArrowRight",30],"expr":"false"}}]</probes>')
    check, = plan_probes(GameAgent, plan)
    assert check["controls"] == ["ArrowRight", 30]
    assert check["expr"] == "state.player.x > before"
    explicit = plan.replace('"input":', '"controls":["ArrowLeft",10],"input":')
    assert plan_probes(GameAgent, explicit)[0]["controls"] == ["ArrowLeft", 10]
    incomplete = plan.replace('"controls":["ArrowRight",30],"expr":"false"',
                              '"wait_until":"state.player.x > 100","frames":600')
    assert "frames without an action" in plan_probes(GameAgent, incomplete)[0]["input_error"]


def test_p800_replays_nested_keyboard_actions_and_reads_fresh_game_state():
    from p800 import player_action

    plan = '''<probes>[
        {"name":"steer","input":{"keys":["ArrowLeft"],"frames":1},
         "expr":"(()=>{const s=window.__snakeState;return s.direction.x===-1;})()"},
        {"name":"focus","input":{"keys":["Shift","ArrowLeft"],"frames":12},
         "wait_after_input":"window.__bossState.ready",
         "expr":"window.__bossState.focused && state.title !== 'window.__bossState'"},
        {"name":"recover","input":{"keys":[],"frames":1},"wait_frames":40,"expr":"state.move === 'idle'"},
        {"name":"advance and fire","controls":[["ArrowUp",10,null,3],["Space",4,null,2]],"expr":"state.fired"}
    ]</probes>'''
    steer, focus, recover, fire = plan_probes(GameAgent, plan, fresh=True)
    assert steer["controls"] == ["ArrowLeft", 1]
    assert steer["expr"] == "(()=>{const s=state;return s.direction.x===-1;})()"
    assert focus["controls"] == [{"keys": ["Shift", "ArrowLeft"]}, 12]
    assert focus["wait_after_input"] == "state.ready"
    assert focus["expr"] == "state.focused && state.title !== 'window.__bossState'"
    assert recover["controls"] == [None, 1] and recover["wait_frames"] == 40
    assert fire["controls"] == ["ArrowUp", 10, None, 3, "Space", 4, None, 2] and player_action(fire)
    assert not player_action(recover)
    assert "window.__snakeState" in plan_probes(GameAgent, plan)[0]["expr"]


def test_p800_preserves_ordered_pointer_actions_and_waits():
    from p800 import opening_input, player_action

    plan = """<probes>[
        {"name":"move cards","expr":"state.moves === 2","controls":[
            {"tap":{"x":80,"y":120}}, {"wait_frames":10}, {"type":"click","x":300,"y":520,"frames":2},
            {"drag":{"from":[200,180],"to":[280,180]}},
            {"key":"R","frames":2}]},
        {"name":"press start","expr":"state.started","tap":[89,100]},
        {"name":"wait","expr":"state.ready","controls":[{"wait_frames":20}]}]
        </probes>"""
    move, start, idle = plan_probes(GameAgent, plan)
    assert move["controls"] == [{"tap": [80, 120]}, 1, None, 10, {"click": [300, 520]}, 2,
                                {"drag": [[200, 180], [280, 180]]}, 1, "R", 2]
    assert player_action(move) and player_action(start) and not player_action(idle)
    assert opening_input([move]) == {"click": [80, 120]}
    assert opening_input([start]) == {"click": [89, 100]}
    bad = plan_probes(GameAgent, plan.replace('"x":80', '"x":800'))[0]
    assert not player_action(bad) and "input_error" in bad
    bad_click = plan_probes(GameAgent, plan.replace('"y":520', '"y":600'))[0]
    assert not player_action(bad_click) and "input_error" in bad_click


def test_mixed_replay_steps_keep_the_original_click_and_simultaneous_keys():
    import json
    from p800 import player_action

    def parse(controls):
        plan = [{"name": "advance", "expr": "state.scene === 'playing'", "controls": controls}]
        return plan_probes(GameAgent, "<probes>" + json.dumps(plan) + "</probes>")[0]

    click = {"click": [712, 566]}
    chord = {"keys": ["ArrowRight", "Space"]}
    assert parse([click, [None, 12]])["controls"] == [click, 1, None, 12]
    assert parse([{**chord, "frames": 14}, [None, 46]])["controls"] == [chord, 14, None, 46]
    assert parse([{**click, "frames": 3}, {"key": None, "frames": 45}])["controls"] == [click, 3, None, 45]
    assert parse([{"click": [900, 600], "frames": 3}])["input_error"]
    assert parse([{"controls": ["Space", 120]}, {"controls": ["KeyR", 2]}, {"wait_frames": 30}])["controls"] == [
        "Space", 120, "KeyR", 2, None, 30]
    assert parse([{"controls": ["R", 2], "other": 1}])["input_error"]
    invalid = parse([[None, 12], {"click": [800, 566]}, ["R", 2]])
    assert invalid["input_error"] and not player_action(invalid)


def test_complete_p800_replay_array_can_end_at_the_last_bracket():
    reply = '<probes>[{"name":"turn","expr":"state.turned","controls":["ArrowLeft",3]}]'
    assert plan_probes(GameAgent, reply) == plan_probes(GameAgent, reply + "</probes>")
    assert plan_probes(GameAgent, reply)[0]["controls"] == ["ArrowLeft", 3]
    assert not plan_probes(GameAgent, reply[:-1])
    assert not plan_probes(GameAgent, reply + " trailing text")


def test_grouped_p800_checks_share_one_input_and_require_every_outcome():
    import json
    from p800 import player_action

    def parse(checks):
        group = {"name": "select", "controls": [{"type": "click", "x": 720, "y": 100}, 2],
                 "checks": checks}
        return plan_probes(GameAgent, "<probes>" + json.dumps([group]) + "</probes>", fresh=True)[0]

    selection = {"name": "selected", "expr": "game.selected === 1"}
    probe = parse([selection, {"name": "paid", "expr": "game.started ? game.paid : true"}])
    assert probe["controls"] == [{"click": [720, 100]}, 2]
    assert "state.selected === 1" in probe["expr"] and "state.paid" in probe["expr"]
    assert "The replay did not reach the condition" in probe["expr"]
    for bad in ({"expr": "true"}, {"expr": "state.paid", "key": "R"}, {"name": "missing"}):
        rejected = parse([selection, bad])
        assert rejected["input_error"] and not player_action(rejected)


def test_p800_preserves_the_keys_and_waits_in_recorded_tap_and_pointer_formats():
    from p800 import player_action

    plan = '''<probes>[
        {"name":"jab","controls":["ArrowRight",24,null,2,"j",null,10],"wait_after_input":4,"expr":"state.score > 0"},
        {"name":"choose","controls":["click",null,null,null],"click":[400,300],"wait_after_input":8,"expr":"state.selected"},
        {"name":"reset","controls":["R",null],"wait_after_input":20,"expr":"state.score === 0"},
        {"name":"idle","controls":[],"expr":"state.ready"},
        {"name":"incomplete","click":[400,300],"input_error":"Invalid controls in the planned player action.","expr":"state.ready"}
    ]</probes>'''
    jab, choose, reset, idle, incomplete = plan_probes(GameAgent, plan)
    assert jab["controls"] == ["ArrowRight", 24, None, 2, "j", 1, None, 10]
    assert jab["wait_frames"] == 4
    assert choose["click"] == [400, 300] and choose["wait_frames"] == 8 and player_action(choose)
    assert reset["controls"] == ["R", 1] and reset["wait_frames"] == 20
    assert not player_action(idle) and "input_error" not in idle
    assert not player_action(incomplete) and "input_error" in incomplete


def test_p800_separates_an_embedded_control_from_its_result_expression():
    plan = """<probes>[{"name":"launch","before":"state.ball.y",
        "expr":"(controls:{key:'Space',frames:20}), state.ball.y < before"}]</probes>"""
    assert plan_probes(GameAgent, plan) == [{
        "name": "launch", "before": "state.ball.y", "expr": "state.ball.y < before",
        "controls": ["Space", 20],
    }]
    plan = """<probes>[
        {"name":"steer","before":"state.angle","expr":"(controls: [{key:'ArrowLeft', frames:8}], state.angle !== before)"},
        {"name":"hit","before":"state.hp","expr":"(click:{x:400,y:300}, state.hp < before || state.done === true)"},
        {"name":"select","click":{"x":110,"y":200},"expr":"state.selected"},
        {"name":"outside","click":{"x":800,"y":200},"expr":"state.selected"}]
        </probes>"""
    steer, hit, select, outside = plan_probes(GameAgent, plan)
    assert steer == {"name": "steer", "before": "state.angle", "expr": "state.angle !== before",
                     "controls": ["ArrowLeft", 8]}
    assert hit == {"name": "hit", "before": "state.hp", "expr": "state.hp < before || state.done === true",
                   "click": [400, 300]}
    assert select["click"] == [110, 200]
    assert "click" not in outside and "Invalid click" in outside["input_error"]


def test_p800_samples_a_model_comparison_before_the_input():
    plan = '''<probes>[{"name":"move","controls":["ArrowRight",24],
        "expr":"(() => { const before = state.playerX; return Math.abs(state.playerX - before) > 0.01; })()"}]</probes>'''
    probe, = plan_probes(GameAgent, plan)
    assert probe["before"] == "state.playerX"
    assert probe["expr"] == "Math.abs(state.playerX - before) > 0.01"
    bare = '<probes>[{"name":"accelerate","controls":["ArrowUp",45],"expr":"state.speed > before"}]</probes>'
    assert plan_probes(GameAgent, bare)[0]["before"] == "state.speed"


def test_p800_samples_an_explicit_before_map_from_live_fields():
    plan = """<probes>[
      {"name":"run","before":{"state.player.x":0},"controls":["ArrowRight",12],
       "expr":"state.player.x > before['state.player.x']"},
      {"name":"start","before":null,"controls":["Enter",1],"expr":"state.playing"}
    ]</probes>"""
    run, start = plan_probes(GameAgent, plan)
    assert run["before"] == '({"state.player.x": state.player.x})'
    assert "input_error" not in run
    assert "before" not in start and "input_error" not in start


def test_p800_samples_named_fields_together_before_moving():
    import json
    import subprocess

    item = {"name": "hop", "before": {"row": "state.frog.row", "col": "state.frog.col"},
            "controls": [["ArrowUp", 3]], "expr": "state.frog.row === before.row - 1 && state.frog.col === before.col"}
    def parse():
        return plan_probes(GameAgent, "<probes>" + json.dumps([item]) + "</probes>")[0]

    check = parse()
    assert check["controls"] == ["ArrowUp", 3] and check["expr"] == item["expr"]
    js = "const state={frog:{row:3,col:0}}; console.log(JSON.stringify(" + check["before"] + "));"
    assert json.loads(subprocess.check_output(["node", "-e", js])) == {"row": 3, "col": 0}
    assert subprocess.check_output(["node", "-e", js.replace("row:3,col:0", "row:3")]).strip() == b"undefined"
    item["before"]["col"] = "state.frog.reset()"
    assert "input_error" in parse()


def test_p800_passes_checked_state_labels_with_the_live_field_names():
    from p800 import probe_state_contract

    checks = [{"expr": "state.phase === 'aiming' && state.shots > 0"},
              {"expr": 'state.phase === "won" || state.phase === "lost"',
               "wait_until": "state.phase === 'aiming'"},
              {"expr": "typeof state.objective === 'string' && state.objective.includes('aim')"}]
    assert probe_state_contract(checks) == "state.objective, state.phase (aiming/lost/won), state.shots"
    aliased = {"expr": "(()=>{const s=state;return s.direction.x===1 && s.direction.y===0;})()"}
    assert probe_state_contract([aliased]) == "state.direction.x, state.direction.y"
    assert "const s=state" in aliased["expr"]



def test_missing_probe_field_is_reported_before_input():
    from p800 import check_probe

    class Realm:
        async def evaluate(self, expression):
            return True if expression.startswith("typeof") else None

    evidence = {}
    with pytest.raises(ValueError, match="Missing starting value for state.selection"):
        asyncio.run(check_probe(None, Realm(), {"before": "state.selection", "expr": "true",
                                               "controls": ["ArrowLeft", 2]}, evidence))
    assert evidence["missing_start_value"]
    assert "input_sent" not in evidence


def test_pointer_action_in_controls_keeps_the_original_coordinates():
    plan = '<probes>[{"name":"tile","controls":["click",160,288],"expr":"state.selected"}]</probes>'
    assert plan_probes(GameAgent, plan) == [{"name": "tile", "click": [160, 288], "expr": "state.selected"}]
    assert "input_error" in plan_probes(GameAgent, plan.replace("160", "800"))[0]
    nested = plan.replace("160,288", "[160,288]")
    assert plan_probes(GameAgent, nested) == plan_probes(GameAgent, plan)
    assert "input_error" in plan_probes(GameAgent, nested.replace("288", "600"))[0]
    point = plan.replace('["click",160,288]', '[{"x":160,"y":288},null]')
    assert plan_probes(GameAgent, point) == plan_probes(GameAgent, plan)
    assert "input_error" in plan_probes(GameAgent, point.replace('"x":160', '"x":800'))[0]
    missing_point = plan.replace('["click",160,288]', '["click",1,null,10]')
    assert "input_error" in plan_probes(GameAgent, missing_point)[0]
    timed_point = plan.replace('["click",160,288]', '[[160,288],2,null,4]')
    assert plan_probes(GameAgent, timed_point) == [
        {"name": "tile", "click": [160, 288], "controls": [None, 2, None, 4], "expr": "state.selected"},
    ]
    idle = plan.replace('["click",160,288]', '["null",12]')
    assert plan_probes(GameAgent, idle)[0]["controls"] == [None, 12]


@pytest.mark.parametrize("quote", ["'", '"'])
def test_secondary_canvas_copy_is_rejected_but_inspectable(tmp_path, quote):
    from p800 import P800ValidationError, validate, failed_preview_path

    root = machine_root()
    starter = re.search(r"```html\n(.*?)\n```", (root / "P800.md").read_text(), re.S)[1]
    source = tmp_path / "PADDLE.HTML"
    source.write_text(starter.replace("function frame() {",
        f"var surface = document.createElement({quote}canvas{quote});\n"
        "function frame() { ctx.drawImage(surface, 0, 22);"))
    with pytest.raises(P800ValidationError, match="cannot copy the canvas surface") as rejected:
        asyncio.run(validate(source, "PADDLE", [], root))
    assert rejected.value.stage == "board"
    assert rejected.value.preview == failed_preview_path(source)
    assert rejected.value.preview.is_file()
    assert not (tmp_path / "for_storage").exists()


def test_repeated_scenery_panels_warn_without_changing_the_atlas(tmp_path):
    from p800_sprites import backdrop_warnings

    path = tmp_path / "POSE-0.png"
    layout = [{"names": ["pilot_idle", "pilot_run"], "file": path.name, "cell_w": 64, "cell_h": 64}]
    atlas = Image.new("RGBA", (128, 64))
    for x in (0, 64):
        atlas.paste("red", (x + 24, 28, x + 40, 60))
        for i in range(48):
            atlas.paste((i * 5, 10, 40, 255), (x + 8 + i, 4, x + 9 + i, 33))
        atlas.save(path)
        saved = path.read_bytes()
        warnings = list(backdrop_warnings(layout, tmp_path))
        assert path.read_bytes() == saved
        assert bool(warnings) is (x == 64)
    assert "pilot_idle, pilot_run" in warnings[0]
    layout[0]["names"] = ["bg_road", "bg_hills"]
    assert not list(backdrop_warnings(layout, tmp_path))


def test_closed_patch_blocks_with_intervening_protocol_markers():
    from p800 import extract_p800_edits
    block = "<<<<<<< SEARCH\nold\n=======\nnew\n>>>>>>> REPLACE"
    reply = block + "\n=======\n" + block + "\n<ctrl2>" + block
    edits = extract_p800_edits(reply)
    assert [(p.search, p.replace) for p in edits] == [("old", "new")] * 3
    assert not extract_p800_edits(reply.removesuffix(">>>>>>> REPLACE"))


def test_pose_grid_review_excludes_stripes_and_backgrounds(tmp_path):
    from p800_sprites import backdrop_warnings
    atlas = Image.new("RGBA", (144, 48))
    for y in range(2, 48, 12):
        atlas.paste("red", (0, y, 48, y + 8))
        for x in range(50, 144, 12):
            atlas.paste("blue", (x, y, x + 8, y + 8))
    atlas.save(tmp_path / "sheet.png")
    layout = [dict(names=["striped", "flap", "bg_pattern"], file="sheet.png", cell_w=48, cell_h=48)]
    warning, = backdrop_warnings(layout, tmp_path)
    assert "flap" in warning and "grid" in warning
    assert not list(backdrop_warnings(layout, tmp_path, opaque_surfaces={"flap"}))


def test_p800_assets_keep_the_scene_out_of_repeating_materials_and_cutouts():
    from p800 import describe_asset
    tile = {"name": "brick", "prompt": "seamless red brick tile"}
    figure = {"name": "pilot", "prompt": "pilot facing left in blue"}
    scene = "A coastal road at sunset with a bright red sky, distant sailboats, palms and a row of cars along the shoreline."
    describe_asset(tile, scene, surface=True)
    describe_asset(figure, scene, surface=False)
    from p800_sprites import drawing_prompt
    assert drawing_prompt(tile, white=True) == "seamless red brick tile, opaque edge to edge"
    assert drawing_prompt(figure, white=True) == "pilot facing left in blue, isolated, solid pure white background"
    for spec in (figure, tile):
        assert "sailboats" not in spec["prompt"]
        assert spec["art_reference"] == scene


def test_p800_keeps_stage_frames_opaque_and_checks_character_cutouts(tmp_path):
    from p800 import describe_asset
    from p800_sprites import check_poses, drawing_prompt, scene_frames

    specs = [
        dict(name="sequence_end", from_image="sequence_start", prompt="Cinematic aftermath frame on the shore"),
        dict(name="sequence_start", from_image="bg_shore", prompt="Cutscene frame on a moonlit stage"),
        dict(name="pilot", from_image="bg_shore", prompt="Cinematic figure, running left"),
        dict(name="spark", from_image="sequence_start", prompt="Cutscene frame with a transparent background"),
        dict(name="pilot_hit", from_image="pilot", prompt="Cinematic reaction frame"),
    ]
    scenes = scene_frames(specs)
    assert scenes == {"sequence_start", "sequence_end"}
    image = tmp_path / "painting.png"
    Image.new("RGB", (32, 32), "navy").save(image)
    errors = {}
    for spec in specs:
        name = spec["name"]
        describe_asset(spec, "", surface=False, scene=name in scenes)
        if name in scenes:
            assert drawing_prompt(spec, white=True) == spec["prompt"]
        else:
            assert "isolated" in drawing_prompt(spec, white=True)
    assert set(check_poses({spec["name"]: image for spec in specs}, errors, opaque_surfaces=scenes)) == scenes
    assert set(errors) == {"pilot", "spark", "pilot_hit"}


def test_guarded_canvas_probe_keeps_other_conditions():
    import json
    def plan(expr):
        return plan_probes(GameAgent, "<probes>" + json.dumps([{"name": "screen", "expr": expr}]) + "</probes>")[0]["expr"]

    size = 'typeof p800 !== "undefined" && !!p800.canvas && p800.canvas.width === 800 && p800.canvas.height === 600'
    assert plan(size) == "p800.canvas"
    assert plan("!!p800.canvas") == "p800.canvas"
    assert "state.ready" in plan(size + " && state.ready")
    assert "640" in plan(size.replace("800 &&", "640 &&"))


def test_start_action_precedes_its_own_outcome_and_preserves_later_prerequisites():
    from p800 import check_probe

    plan = """<probes>[
      {"name":"screen","expr":"p800.canvas"},
      {"name":"start","controls":["Enter",4],"before":"state.phase",
       "wait_until":"state.phase === 'race'","expr":"state.phase === 'race' && state.speed === 0"},
      {"name":"accelerate","controls":["ArrowUp",10],"before":"state.speed",
       "wait_until":"state.phase === 'race'","expr":"state.speed > before"}
    ]</probes>"""
    _, start, accelerate = plan_probes(GameAgent, plan)
    assert start["wait_after_input"] == "state.phase === 'race'" and "wait_until" not in start
    assert accelerate["wait_until"] == start["wait_after_input"]
    events = []

    class Keys:
        async def down(self, key):
            events.append("press")

        async def up(self, key):
            events.append("release")

    class Realm:
        async def evaluate(self, expr, *args):
            if expr == "state.phase":
                return "title"
            if expr.startswith("before =>"):
                assert args == ("title",)
                events.append("verify")
                return True

        async def wait_for_function(self, expr):
            assert expr == start["wait_after_input"]
            events.append("wait")

    assert asyncio.run(check_probe(SimpleNamespace(keyboard=Keys()), Realm(), start))
    assert events == ["press", "release", "wait", "verify"]
    independent = plan.replace("state.phase === 'race'", "state.phase === 'ready'", 1)
    assert "wait_until" in plan_probes(GameAgent, independent)[1]


@pytest.mark.parametrize("prerequisite,expected_start", [
    ("state.turn > before", ["sample", "baseline wait"]),
    ("state.phase === 'before'", ["independent wait", "sample"]),
    ("state.before === 2", ["independent wait", "sample"]),
])
def test_p800_waits_share_the_original_observation(prerequisite, expected_start):
    import json
    from p800 import check_probe

    source = {"name": "turn", "before": "state.turn", "wait_until": prerequisite,
              "wait_after_input": "state.turn > before", "expr": "state.finished"}
    probe, = plan_probes(GameAgent, "<probes>" + json.dumps([source]) + "</probes>")
    assert probe["before"] == "state.turn"
    calls = []

    class Realm:
        async def evaluate(self, expression, *args):
            if expression == "state.turn":
                calls.append("sample")
                return 0
            assert args == (0,)
            calls.append("result")
            return True

        async def wait_for_function(self, expression, **kwargs):
            if kwargs:
                assert expression == "before => (state.turn > before)" and kwargs == {"arg": 0}
                calls.append("baseline wait")
            else:
                assert expression == prerequisite
                calls.append("independent wait")

    assert asyncio.run(check_probe(None, Realm(), probe))
    assert calls == [*expected_start, "baseline wait", "result"]


def test_p800_render_prompt_and_alpha_survive_cache_and_packing(tmp_path):
    from assets import generate_assets, materialize_jmr_png_sheets
    from p800 import describe_asset
    from p800_sprites import check_poses

    calls = []

    class Flux2KleinMfluxGenerator:
        def generate(self, prompt):
            calls.append(prompt)
            image = Image.new("RGB", (64, 64), "white")
            image.paste("blue" if "running" in prompt else "red", (8, 8, 56, 56))
            image.paste("white", (25, 25, 39, 39))
            path = tmp_path / "render.png"
            image.save(path)
            return str(path)

    specs = [
        dict(name="pilot_idle", prompt="pixel art gold pilot, standing idle, transparent background"),
        dict(name="pilot_run", prompt="running left, white background", from_image="pilot_idle"),
        dict(name="bg_sky", prompt="cloudy sky"),
        dict(name="floor", prompt="seamless sand texture"),
    ]
    for spec in specs:
        spec["size"] = (32, 32)
        describe_asset(spec, "bright ladders and brick scenery", surface=spec["name"] == "floor")
    for n in range(2):
        folder = tmp_path / str(n)
        poses = generate_assets(specs, folder, image_generator=Flux2KleinMfluxGenerator(),
                                cache_dir=tmp_path / "cache")
        assert len(poses) == 4
        assert check_poses(poses, {}, opaque_surfaces={"floor"}) == poses
        packed = materialize_jmr_png_sheets(poses, folder, "CHECK")
        with Image.open(packed["pilot_idle"]) as atlas:
            assert atlas.size == (64, 32)
            for x in (0, 32):
                assert atlas.getpixel((x, 0))[3] == 0
                assert atlas.getpixel((x+16, 16)) == (255, 255, 255, 255)
        for name in ("bg_sky", "floor"):
            with Image.open(packed[name]) as surface:
                assert surface.convert("RGBA").getchannel("A").getextrema() == (255, 255)
    assert len(calls) == 4
    for call in calls:
        if "pilot" in call:
            assert call.count("background") == call.count("pixel art") == 1
            assert "transparent" not in call
            assert "ladders" not in call and "brick" not in call
        else:
            assert "background" not in call
    run = next(call for call in calls if "running" in call)
    assert "gold pilot" in run and "idle" not in run


def test_p800_keeps_native_alpha_and_replaces_the_matte_on_retry():
    from assets import _resize_and_chroma_sprite
    from p800_sprites import drawing_prompt

    image = Image.new("RGBA", (32, 32), (255, 255, 255, 0))
    image.paste((255, 255, 255, 255), (8, 8, 24, 24))
    clean, _ = _resize_and_chroma_sprite(image, image.size, edge_only=True)
    assert clean.tobytes() == image.tobytes()
    spec = {"prompt": "pilot with transparent visor, transparent background", "_p800_art": "sprite"}
    for white in (True, False):
        initial = drawing_prompt(spec, white=white)
        retry = drawing_prompt(dict(spec, _p800_retry_art=True), white=white)
        assert initial != retry
        for prompt in (initial, retry):
            assert prompt.count("background") == 1 and "transparent visor" in prompt
            assert ("transparent background" in prompt) is not white


def test_p800_opaque_sprite_with_a_clear_pinhole_needs_retry(tmp_path):
    from p800_sprites import check_poses
    path = tmp_path / "pose.png"
    image = Image.new("RGBA", (48, 48), "blue")
    image.putpixel((0, 0), (0, 0, 0, 0))
    image.save(path)
    errors = {}
    assert not check_poses({"pilot": path}, errors)
    assert "opaque backdrop" in errors["pilot"]
    assert check_poses({"bg_sky": path}, {}) == {"bg_sky": path}


@pytest.mark.parametrize("binding,nested", [
    ("literal", False), ("embedded", False), ("literal", True), ("image_record", False), ("atlas_record", False),
    ("versioned_atlas", False), ("crop_record", False),
])
def test_export_binds_image_and_session(tmp_path, binding, nested):
    import base64
    from p800 import validate
    root = machine_root()
    sheet = tmp_path / "SHEET-0.png"
    Image.new("RGBA", (7, 3), "red").save(sheet)
    src = "./SHEET-0.png"
    if binding == "embedded":
        src = "data:image/png;base64," + base64.b64encode(sheet.read_bytes()).decode()
    load = f'var atlas=new Image();atlas.src="{src}";'
    if binding == "image_record":
        load = f'var sheet={{src:"{src}",img:new Image()}};var atlas=sheet.img;atlas.src=sheet.src;'
    if binding in ("atlas_record", "crop_record"):
        crop = "crops:{idle:[0,0,7,3]}" if binding == "atlas_record" else "crop:[0,0,7,3]"
        load = f'var sheet={{file:"{src}",{crop}}};var atlas=new Image();atlas.src=sheet.file;'
    html = re.search(r"```html\n(.*?)\n```", (root / "P800.md").read_text(), re.S)[1]
    html = "\n".join(line for line in html.splitlines() if not line.startswith(
        ("<!-- jmr-", "tbSessionProgram(", "tbSessionProperty(ctx, 0,", "tbSessionProperty(ctx, 1,")))
    if binding == "versioned_atlas":
        record = f'var sheet={{file:"{src}",crops:{{idle:[0,0,7,3]}}}};'
        record += "function sheetFile(){return sheet.file;}"
        html = html.replace("<script>", f'<script data-ku5p-logic>{record}</script>\n<script>', 1)
        load = "var atlas=new Image();atlas.src=sheetFile();"
    html = html.replace("function frame() {", f"""
{load}
var pixels=atlas.complete && atlas.naturalWidth===7 && atlas.naturalHeight===3;
var positions=new Float32Array(300);positions[275]=-1.25;
function frame() {{""")
    if nested:
        html = html.replace("<script>", "<script>\n(function () {", 1)
        html = html.replace("</script>", "})();\n</script>", 1)
        html = html.replace("var pixels=", "window.pixels=")
        html = html.replace("var atlas=new", "window.atlas=new")
        html = html.replace("var positions=new", "window.positions=new")
    source = tmp_path / "LOOK.HTML"
    source.write_text(html)
    checks = [{"name":"image", "expr":"pixels && atlas.width===7 && atlas.height===3 && positions[275]===-1.25"}]
    assert not asyncio.run(validate(source,"LOOK",checks,root,[] if binding == "embedded" else [sheet.name]))
    exported = (tmp_path / "for_storage/LOOK.HTML").read_text()
    assert 'tbSessionProgram("LOOK.HTM")' in exported
    assert binding == "embedded" or '"jmr:spr:0"' in exported
    assert source.read_text() == html


def test_unknown_sheet_reports_source_line():
    from p800_runtime.tools.game_export import prepare_game
    with pytest.raises(ValueError, match="line 3.*unknown sheet wrong.png"):
        prepare_game('<script>\nvar a=new Image();\na.src="wrong.png";</script>',"LOOK",["SHEET-0.png"])
    frame_only = '<script>function frame() { var ctx = canvas.getContext("2d"); }</script>'
    assert prepare_game(frame_only, "LOOK", []) == frame_only


@pytest.mark.parametrize("lookup", ["getElementById('display')", "querySelector('canvas')"])
def test_export_registers_the_visible_canvas_when_art_uses_another_context(lookup):
    from p800_runtime.tools.game_export import prepare_game

    html = f"""<canvas id="display"></canvas><script>
    const surface = document.{lookup};
    const screen = surface ? surface.getContext('2d') : null;
    (function() {{
        const tile = document.createElement('canvas');
        const paint = tile.getContext('2d');
    }})();
    </script>"""
    exported = prepare_game(html, 'DISPLAY', [])
    assert 'if (screen) {' in exported
    assert 'tbSessionProperty(screen,0,8)' in exported
    assert 'tbSessionProperty(paint' not in exported


def test_capacity_layout_export(tmp_path):
    from p800 import validate
    root = machine_root()
    starter = re.search(r"```html\n(.*?)\n```", (root / "P800.md").read_text(), re.S)[1]
    params = ",".join(f"arg{i}" for i in range(17))
    args = ",".join(str(i) for i in range(17))
    props = ",".join(f"k{i}:{i}" for i in range(36))
    body = f"""
function wide({params}){{return arg16;}}
var actor={{{props}}};actor.isJump=true;
var answer=wide({args})+actor.k35;
var cells=[];for(var i=0;i<300;i++)cells.push({{x:i,y:i+1}});
var result=cells[299].y;
"""
    label = "Move left and right. " * 7
    source = tmp_path / "PADDLE.HTML"
    source.write_text(starter.replace("function frame() {",body+"function frame() {")
                      .replace("Paddle Run|Touch the yellow pad. Enter restarts.", "Paddle Run: " + label))
    probes=[{"name":"layout","expr":"answer===51 && actor.isJump && result===300"}]
    assert not asyncio.run(validate(source,"PADDLE",probes,root))
    exported = (tmp_path/"for_storage/PADDLE.HTML").read_text()
    assert "Paddle Run|" in exported and label not in exported


def test_ada_batch_defaults_are_local(tmp_path, monkeypatch):
    from eval import p800_batch_chat as batch
    import backend

    calls = []
    monkeypatch.setattr(batch.subprocess, "Popen", lambda cmd, **kwargs: calls.append(cmd))
    monkeypatch.setenv("AGENT_MANAGE_ADA_QWEN4", "1")
    monkeypatch.setattr(backend.sys, "platform", "linux")
    for platform, endpoint, arg, expected in [
        ("linux", "http://127.0.0.1:8014", "4", "8"),
        ("linux", "http://127.0.0.1:8014", "4 --parallel 2", "2"),
        ("linux", "http://localhost:8082", "4", "3"),
        ("darwin", "http://127.0.0.1:8014", "4", "3"),
    ]:
        monkeypatch.setattr(backend.sys, "platform", platform)
        batch.batch_command(arg, tmp_path / "games", endpoint)
        cmd = calls[-1]
        assert cmd[cmd.index("--parallel") + 1] == expected


def test_original_batch_prompts_and_feedback(tmp_path, monkeypatch):
    from eval import p800_batch_chat as batch, p800_catalog as catalog
    from prompt_library import effective_prompt
    import pytest

    calls = []
    monkeypatch.setattr(batch.subprocess, "Popen", lambda cmd, **kwargs: calls.append(cmd))
    games = tmp_path / "games"
    prompts = ["Ice racer with a timer.\nKeep the controls simple.", "Ice racer with drifting"]
    msg, folder = batch.batch_command("new " + " | ".join(prompts) + " --wait --parallel 2", games, "")
    assert "WAIT" in msg and calls[0][-2:] == ["1", "2"]
    rows = catalog.select_games([1, 2], folder)
    assert [effective_prompt(r, p800_mode=True) for r in rows] == prompts
    assert rows[0]["name"] != rows[1]["name"]
    assert catalog.select_games([2], folder) == rows[1:]
    for row in rows:
        case = folder / f"{row['n']:02d}-{row['name']}"
        case.mkdir()
        (case / "review.json").write_text("{}")
    assert prompts[1] in batch.batch_command("status", games, "", folder)[0]
    batch.batch_command("feedback 2 Reduce drift", games, "", folder)
    assert (case / "reply.txt").read_text() == "Reduce drift"
    assert not list(folder.glob("01-*/reply.txt"))
    batch.batch_command("accept 1", games, "", folder)
    assert next(folder.glob("01-*/reply.txt")).read_text() == ""
    with pytest.raises(ValueError):
        batch.batch_command("new ice | | snow", games, "")


def test_batch_status_reports_active_games(tmp_path):
    from eval.p800_batch_chat import batch_status
    case = tmp_path / "01-racer"
    case.mkdir()
    (case / "events.jsonl").write_text(
        '{"kind":"activity","text":"streaming","data":{"label":"Controls and art"}}\n'
        '{"kind":"batch_stream","text":"Writing"}\n'
    )
    assert "01-racer · Controls and art · Writing" in batch_status(tmp_path)
    (case / "review.json").write_text("{}")
    assert "Waiting for you: 01-racer" in batch_status(tmp_path)
    assert "Writing" not in batch_status(tmp_path)


def test_repair_frames_show_the_reported_action_before_restart():
    from player_review import p800_feedback_frames

    frames = [{"label": label} for label in ("Opening", "launch_ball_upward", "steer_left", "Played R")]
    review = {"frames": frames}
    assert p800_feedback_frames(review, ["I cannot launch the ball."]) == [frames[0], frames[1]]
    assert p800_feedback_frames(review, ["After restart the ball stays put."]) == [frames[0], frames[3]]
    review["empty_world_frames"] = frames[1:3]
    assert p800_feedback_frames(review, ["The corridor is blank."]) == frames[1:3]


def test_parallel_retest_uses_only_spare_batch_and_exact_revision(tmp_path, monkeypatch):
    import json
    import hashlib
    from player_review import p800_player_retest, saved_p800_retest

    seed = tmp_path / "snapshots" / "run" / "iter_01.html"
    seed.parent.mkdir(parents=True)
    seed.write_text("saved first revision")
    digest = hashlib.sha256(seed.read_bytes()).hexdigest()
    folder = tmp_path / "play-example"
    folder.mkdir()
    frames = [folder / "earlier.png", folder / "after-input.png"]
    for path in frames:
        Image.new("RGB", (16, 16)).save(path)
    entered = asyncio.Event()
    release = asyncio.Event()

    class Backend:
        info = SimpleNamespace(endpoint="http://localhost")

        async def stream_chat(self, messages, **kwargs):
            assert "ArrowRight" in messages[0]["content"]
            assert len(messages[0]["images"]) == 2
            entered.set()
            await release.wait()
            return SimpleNamespace(text="Tap Right and watch where the player lands.")

    monkeypatch.setenv("MLX_DEEPSEEK_CLUSTER_STARTUP_LOG", str(tmp_path / "startup.log"))
    props = {"batching": {"supported": True}, "settings": {"max_concurrent": 1}}
    monkeypatch.setattr("backend._http_get_json", lambda *args: props)

    async def run():
        async def review():
            return await p800_player_retest(Backend(), "Move right.", frames, ["ArrowRight"], digest, None)

        assert await review() == ""
        props["settings"]["max_concurrent"] = 6
        active = asyncio.create_task(review())
        await asyncio.wait_for(entered.wait(), 2)
        try:
            assert await review() == ""
        finally:
            release.set()
        return await active

    note = asyncio.run(run())
    assert note and saved_p800_retest(seed) == note
    from player_review import p800_art_digest
    sheet = tmp_path / "sheet.png"
    sheet.write_bytes(b"original art")
    receipt = folder / "player-retest.json"
    data = json.loads(receipt.read_text())
    data["art_sha256"] = p800_art_digest([sheet])
    receipt.write_text(json.dumps(data))
    assert saved_p800_retest(seed, [sheet]) == note
    sheet.write_bytes(b"redrawn art")
    assert saved_p800_retest(seed, [sheet]) == ""
    seed.write_text("new revision")
    assert saved_p800_retest(seed) == ""


def test_p800_duplicate_wrapper_in_script_keeps_literal_html():
    from p800 import candidate

    reply = "<patch>\n<<<<<<< SEARCH\nBefore\nContext\n=======\nAfter\nContext\n</patch>\n>>>>>>> REPLACE\n</patch>"
    script = "<script>\nBefore\nContext\n</script>"
    assert candidate(reply, script).endswith("<script>\nAfter\nContext\n</script>")
    markup = "<patch>\nBefore\nContext\n"
    assert candidate(reply, markup).endswith("<patch>\nAfter\nContext\n</patch>\n")

def test_p800_advisory_control_keeps_runtime_pass_and_preserves_real_faults():
    from p800 import repair_observation
    from p800_library import p800_run_status

    review = {"board": "passed", "browser_ready": True}
    report = {"ok": True, "p800_review": review, "soft_warnings": ["The picture did not move."]}
    assert p800_run_status(report) == "passed"
    assert p800_run_status({**report, "p800_review": {"board": "passed"}}) == "unverified"
    assert p800_run_status({**report, "p800_review": {**review, "board": "inconclusive"}}) == "unverified"
    assert p800_run_status({**report, "p800_review": {**review, "failure": "gameplay"}}) == "failed"
    assert p800_run_status({**report, "p800_review": {**review, "runtime_stopped": True}}) == "failed"
    probe = {"name": "block action", "expr": "state.blocking", "controls": ["l", 2]}
    note = repair_observation({"probe": probe, "waiting_for": probe["expr"]})
    assert "before sending l" in note and "unverified" in note


def test_next_heap_and_ordinary_calls_execute_in_ku5p_model():
    import subprocess

    source = """
from functional_model.compiler import compile_source
from functional_model.jsb_format import ProgramImage
from hardware_model.js_vm import JsHwVm

def execute(source):
    model = JsHwVm()
    model.load_image(ProgramImage.from_chunk(compile_source(source), v2=True, value64=True))
    return model

def read(model, name):
    index = model.program_image.var_names.index(name)
    return model._value64_host_value(model._value_vars[index])

fields = ','.join('p%d:%d' % (i,i) for i in range(64))
model = execute('var record={'+fields+'};' + '''
var a=[], b=[], alias=a;
for (var i=0;i<1024;i++){ a.push(i); b.push(1023-i); }
var last=alias[1023], neighbor=b[1023]; alias.length=255; a.push(17);
var boundary=alias[255];
var pairs=Object.entries(record), fieldCount=pairs.length;
var highest=record.p63, label=String(highest).padStart(4,'0');
var table={0:5,3:13},key=3;var mapped=table[key];
var queue=[4,9];var first=queue.shift(), remaining=queue[0];
var names=Object.create(null); names.score=highest.toString();
var mask=1;mask<<=7;var flags={mask:mask};flags.mask^=3;var bitList=[flags.mask];bitList[0]>>>=1;var bitResult=bitList[0];
''')
assert not model.error, model.error
assert [read(model,key) for key in ('last','neighbor','boundary','fieldCount','highest',
    'label','mapped','first','remaining')] == [1023,0,17,64,63,'0063',13,4,9]
assert read(model, 'mask') == 128
assert read(model, 'bitResult') == 65
# Objects >64 props now seamlessly spill into HyperRAM (up to 1,024 props).
# new Array(N) >1024 allocates directly in HyperRAM (up to 65,535 elems).
assert '1025' in execute('var a=[];a.length=1025;').error
big_arr = execute('var a=new Array(1025);a[1024]=77;var v=a[1024],n=a.length;')
assert not big_arr.error and read(big_arr, 'v') == 77 and read(big_arr, 'n') == 1025
from hardware_model.js_vm import MAX_OBJECTS
fill = 'var table=new Array(1100);for(var i=0;i<' + str(MAX_OBJECTS) + ';i++){table[i]={n:i};}'
assert 'capacity exhausted before Image' in execute(fill+'var im=new Image();').error
assert not execute('var im=new Image();'+fill).error
big_obj = execute('var record={'+fields+',extra:64};var keys=Object.keys(record);var kn=keys.length,ev=record.extra;')
assert not big_obj.error and read(big_obj, 'kn') == 65 and read(big_obj, 'ev') == 64
assert execute('var a=new Array(70000);').error
"""
    subprocess.run([sys.executable, "-c", source], cwd=machine_root(), check=True)


def test_exporter_preserves_local_session_wrapper_and_current_card():
    from p800_runtime.tools.game_export import prepare_game
    html = """<canvas id="screen"></canvas><script>
var ctx = document.getElementById("screen").getContext("2d");
function tbSessionProgram(){ tbSessionProperty(ctx,0,8); }
tbSessionProgram();
</script>"""
    exported = prepare_game(html, "CHECK", [])
    assert 'tbSessionProgram("CHECK.HTM")' in exported
    assert 'function _jmrCardStartup()' in exported
    assert '_jmrCardStartup();' in exported
    assert prepare_game(exported, "CHECK", []) == exported

def test_auto_delivers_player_feedback_once_for_a_runnable_saved_game(tmp_path, monkeypatch):
    from eval import p800_catalog as catalog

    seed = tmp_path / "saved.html"
    seed.touch()
    feedback = []
    note = "After I turn, the same wall stays in front of me."

    class SavedGame:
        def __init__(self, **kwargs):
            assert kwargs["seed_file"] == seed

        def set_step_mode(self, enabled):
            assert not enabled

        def set_token_callback(self, *args):
            pass

        def add_user_feedback(self, text):
            feedback.append(text)

        async def run_with_restarts(self, goal):
            for iteration in (1, 2):
                report = {"iteration": iteration, "ok": True, "p800_review": {"board": "passed", "browser_ready": True}}
                yield SimpleNamespace(kind="test", text="Passed startup", data=report)
                assert feedback == [note]
                assert self._next_image_bytes == b"player capture"

    monkeypatch.setattr(catalog, "GameAgent", SavedGame)
    monkeypatch.setattr(catalog, "make_backend", lambda info: None)
    row = {"n": 1, "name": "corridor", "prompt": "Walk down the corridor."}
    asyncio.run(catalog.build(row, asyncio.Semaphore(1), None, tmp_path, False, tmp_path / "storage",
                              True, True, 2, prepared=(seed, seed, "Saved controls"), seed_feedback=note,
                              seed_feedback_image=b"player capture"))


def test_art_only_feedback_changes_the_named_pose_and_preserves_the_old_build(tmp_path, monkeypatch):
    import json
    import p800

    seed = tmp_path / "PADDLE.html"
    seed.write_text(re.search(r"```html\n(.*?)\n```", (machine_root() / "P800.md").read_text(), re.S)[1])
    sheet = tmp_path / "PADDLE-0.png"
    Image.new("RGBA", (128, 64), "blue").save(sheet)
    layout = [{"file": sheet.name, "names": ["ball", "paddle"], "cell_w": 64, "cell_h": 64}]
    seed.with_suffix(".p800-atlas.json").write_text(json.dumps(layout))
    work = tmp_path / "review" / seed.name
    note = "The paddle is invisible when I move."
    class Backend:
        info = SimpleNamespace(name="ollama", model="fixture")
        async def stream_chat(self, messages, **kwargs):
            assert note in messages[-1]["content"]
            return SimpleNamespace(text='<redraw>[{"name":"paddle","view":"front","prompt":"red paddle"}]</redraw>')

    def generate(specs, directory, **kwargs):
        assert [s["name"] for s in specs] == ["paddle"]
        directory.mkdir()
        art = Image.new("RGBA", (64, 64))
        art.paste("red", (8, 8, 56, 56))
        art.save(directory / "paddle.png")
        return {"paddle": directory / "paddle.png"}

    async def validate(*args, observe, **kwargs):
        for status in ({"kind":"p800_board_check", "model_status":"passed"},
                       {"kind":"p800_browser_ready"}, {"kind":"p800_board_export"}):
            observe(status)
        return []

    monkeypatch.setattr(p800, "generate_assets", generate)
    monkeypatch.setattr(p800, "validate", validate)
    agent = GameAgent(backend=Backend(), out_path=work, seed_file=seed, max_iters=2)
    agent._p800_mode = True
    agent._p800_resume_plan = '<probes>[{"name":"right","expr":"p800.moveRight"}]</probes>'
    agent.set_step_mode(False)
    async def run():
        async for event in agent.run_with_restarts("Move the paddle."):
            if event.kind == "test" and event.data["iteration"] == 1:
                agent.add_user_feedback(note)
            if event.kind == "test" and event.data["iteration"] == 2:
                assert event.data["p800_review"]["redrawn_images"] == ["paddle"]
            if event.kind == "error":
                pytest.fail(event.text)
    asyncio.run(run())
    assert work.read_text() == seed.read_text()
    with Image.open(work.parent / sheet.name) as updated:
        assert updated.getpixel((12, 12)) == (0, 0, 255, 255)
        assert updated.getpixel((100, 20)) == (255, 0, 0, 255)
    archive = agent.snapshots_dir / "iter_01.p800-art"
    assert (archive / sheet.name).read_bytes() == sheet.read_bytes()
    assert not agent.best_path.with_suffix(".p800-art").exists()


def test_single_sheet_copy_preserves_crop_and_cannot_read_neighboring_cells(monkeypatch):
    import subprocess
    monkeypatch.syspath_prepend(str(machine_root()))
    from functional_model.canvas_source import extended_canvas

    fixture = """
var main = display.getContext('2d');
function surface(w,h){
    var s=document.createElement('canvas'); s.width=w; s.height=h; return s;
}
function crop(image){
    var tile=surface(12,16);
    var paint=tile.getContext('2d');
    paint.drawImage(image,24,8,12,16,0,0,12,16);
    return tile;
}
main.scale(1,1);
main.drawImage(tile,20,40);
"""
    out = extended_canvas(fixture)
    assert "_ku_stageSheet(paint,tile,image" in out and "_ku_sheetImage(main,tile" in out
    for invalid in (fixture.replace("return tile", "paint.fillRect(0,0,4,4);return tile"),
                    fixture.replace("return tile", "tile.width=16;return tile"),
                    fixture.replace("surface(12,16)", "getDisplay(12,16)")):
        assert "_ku_stageSheet(" not in extended_canvas(invalid)
    runtime = (machine_root() / "functional_model/media_canvas.js").read_text()
    probe = """
    const assert = require("node:assert/strict");
    const draws = [];
    function _ku_image(...args){ draws.push(args); }
    const sheet = {width:48,height:32,src:'jmr:spr:1'}, tile={width:12,height:16};
    _ku_stageSheet(1,tile,sheet,24,8,12,16,0,0,12,16);
    _ku_sheetImage(2,tile,20,40);
    _ku_sheetImage(2,tile,20,40,6,8);
    _ku_sheetImage(2,tile,2,3,8,9,20,40,80,90);
    _ku_sheetImage(2,tile,10,3,8,9,20,40,80,90);
    assert.deepEqual(draws.slice(1), [
        [2,sheet,24,8,12,16,20,40,12,16],
        [2,sheet,24,8,12,16,20,40,6,8],
        [2,sheet,26,11,8,9,20,40,80,90]]);
    const scaled={width:24,height:32};
    _ku_stageSheet(1,scaled,sheet,24,8,12,16,0,0,24,32);
    assert.equal(scaled._kuSheet,undefined);
    """
    subprocess.run(["node", "-e", runtime + probe], check=True)


def test_p800_canvas_palette_and_gradient_hsl_colors(monkeypatch):
    import subprocess

    monkeypatch.syspath_prepend(str(machine_root()))
    from functional_model.canvas_source import extended_canvas

    fixture = """var ctx=surface.getContext('2d');
var colors=['hsl(120,100%,50%)','hsla(240, 100%, 50%, 50%)'];
ctx.fillStyle=colors[0];
ctx.fillRect(25,40,6,8);
var ramp=ctx.createLinearGradient(0,0,1,1);
ramp.addColorStop(0,colors[1]);"""
    lowered = extended_canvas(fixture, explicit=True)
    library, _, _ = lowered.partition("var ctx=surface")
    checks = """
const assert=require('node:assert/strict');
function strByte(s,i){return s.charCodeAt(i);}
const ctx={};
assert.equal(_ku_paint(ctx,'hsl(120,100%,50%)').value,0xff00ff00);
const ramp=_ku_gradient(ctx,0,0,1,1);
ramp.addColorStop(0,'hsla(240, 100%, 50%, 50%)');
assert.equal(ramp.stops.rgba,0x800000ff);
assert.equal(_ku_rgba('#ff00ff'),0xffff00ff);
"""
    subprocess.run(["node", "-e", library + checks], check=True)
    assert "_ku_hslString" not in extended_canvas(fixture.replace("hsl", "rgb"), explicit=True)


def test_rgb_table_avoids_interning_partial_colors_only_when_used_as_ink(monkeypatch):
    monkeypatch.syspath_prepend(str(machine_root()))
    from functional_model.canvas_source import extended_canvas

    source = """var ctx=surface.getContext('2d');
var palette={};
palette[i]=[];
palette[i][j]='rgb('+red+','+green+','+blue+')';
ctx.fillStyle=palette[i][j];
ctx.fillRect(0,0,20,20);"""
    def lowered(text):
        return extended_canvas(text, explicit=True)

    assert "palette[i][j]=_ku_rgb(" in lowered(source)
    assert "_ku_solidColor(style)" in lowered(source)
    for other_use in ("var copy=palette;", "var s=palette[i][j];",
                      "var previous=ctx.fillStyle;", "palette[i]=external;"):
        assert "palette[i][j]='rgb('" in lowered(source + other_use)
    assert "palette[i][j]='rgb('" in lowered(source.replace("palette={}", "palette=external"))


def test_translucent_palette_preserves_highlight_opacity(monkeypatch):
    import subprocess

    monkeypatch.syspath_prepend(str(machine_root()))
    from functional_model.canvas_source import extended_canvas

    source = """var ctx=surface.getContext('2d');
var ink={background:'rgba(255,204,68,0.13)',label:'#ffcc44'};
ctx.fillStyle=ink.background;
ctx.fillRect(0,0,30,30);"""
    library, _, lowered = extended_canvas(source, linked=True).partition("var ctx=surface")
    assert "_ku_fillRect(ctx," in lowered
    checks = """
function strByte(s,i){return s.charCodeAt(i);}
const paint=_ku_paint({},'rgba(255,204,68,0.13)');
require('node:assert/strict').equal(paint.value,0x21ffcc44);
"""
    subprocess.run(["node", "-e", library + checks], check=True)
    opaque = source.replace("rgba(255,204,68,0.13)", "#ffcc44")
    assert extended_canvas(opaque, linked=True) == opaque


def test_canvas_helper_uses_callers_path_and_leaves_other_receivers_alone(monkeypatch):
    monkeypatch.syspath_prepend(str(machine_root()))
    from functional_model.canvas_source import extended_canvas

    drawing = """
var ctx = surface.getContext('2d');
function shape(brush) { brush.beginPath(); brush.rect(1, 2, 3, 4); }
function unrelated(brush) { brush.beginPath(); }
ctx.createLinearGradient(0, 0, 20, 20);
ctx.beginPath(); ctx.rect(0, 0, 600, 400);
shape(ctx); ctx.fill();
unrelated(recorder);
"""
    lowered = extended_canvas(drawing)
    assert "_ku_begin(brush)" in lowered and "_ku_pathRect(brush,1, 2, 3, 4)" in lowered
    assert "_ku_fill(ctx)" in lowered and "function unrelated(brush) { brush.beginPath(); }" in lowered
    mixed = drawing + "var tile = offscreen.getContext('2d'); shape(tile);"
    # Each receiver owns its geometry. Only the caller paints the result.
    assert "_ku_begin(brush)" in extended_canvas(mixed)
    paints = mixed.replace("brush.beginPath();", "brush.beginPath(); brush.fill();")
    assert "_ku_begin(brush)" not in extended_canvas(paints)
    assert "_ku_fill(brush)" not in extended_canvas(paints)
    assert "_ku_begin(brush)" not in extended_canvas(mixed + "shape(recorder);")
    aliased = mixed.replace("shape(ctx);", "var pen = ctx; shape(pen);")
    assert "_ku_pathRect(brush," in extended_canvas(aliased)
    forwarded = mixed + "function paint(other) { shape(other); other.fill(); } paint(tile);"
    assert "_ku_begin(brush)" not in extended_canvas(forwarded)


@pytest.mark.parametrize(("finding", "attached", "manual"), [
    ("p800_screen_static", False, ""), ("p800_missing_art", True, ""),
    ("p800_missing_art", True, "While climbing I only see a green oval."),
])
def test_auto_repairs_observed_screen_problem_once_within_budget(tmp_path, monkeypatch, finding, attached, manual):
    import p800

    note = "The requested artwork never appeared." if finding == "p800_missing_art" else "The screen stayed frozen."
    game = re.search(r"```html\n(.*?)\n```", (machine_root() / "P800.md").read_text(), re.S)[1]
    seed = tmp_path / "seed.html"
    seed.write_text(game)
    requests = []

    pictures = []
    frame = tmp_path / "observed.png"
    frame.write_bytes(b"recorded Chrome pixels")

    class Backend:
        info = SimpleNamespace(name="vllm", model="DeepSeek-V4.1-Flash-1017-MLX-Serve-Lossless", endpoint="http://localhost:0")
        async def stream_chat(self, messages, **kwargs):
            assert agent.best_path.read_text() == game.strip()
            requests.append(messages[-1]["content"])
            pictures.append(messages[-1].get("images"))
            return SimpleNamespace(text="<html_file>" + game + "</html_file>")

    async def validate(*args, observe, **kwargs):
        observe({"kind": "p800_board_check", "model_status": "passed"})
        observe({"kind": "p800_browser_ready"})
        observe({"kind": "p800_frame", "label": "After ArrowRight", "path": str(frame)})
        observe({"kind": finding, "observation": note})
        observe({"kind": "p800_board_export"})
        return [note]

    agent = GameAgent(backend=Backend(), out_path=tmp_path / "PADDLE.html", seed_file=seed, max_iters=3)
    if attached:
        agent._next_image_bytes = b"player capture"

    async def run():
        agent._p800_mode = True
        agent._p800_resume_plan = '<probes>[{"name":"right","expr":"p800.moveRight"}]</probes>'
        agent.set_step_mode(False)
        events = []
        async for event in agent.run_with_restarts("Keep the full paddle game."):
            events.append(event)
            if manual and event.kind == "test" and event.data["iteration"] == 1:
                agent.add_user_feedback(manual)
        return events

    monkeypatch.setattr(p800, "validate", validate)
    events = asyncio.run(run())
    assert [e.text for e in events if e.kind == "player_feedback"] == ([] if manual else [note])
    assert len(requests) == 1 and requests[0].count(note) == 1
    if manual:
        assert manual in requests[0]
    assert pictures == [[b"player capture" if attached else frame.read_bytes()]]
    assert ("Attached image from the player" if attached else "After ArrowRight") in requests[0]
    assert agent._next_image_bytes is None
    assert events[-1].kind == "done"


def test_export_registers_a_single_screen_before_deferred_startup():
    from p800_runtime.tools.game_export import prepare_game

    screen = '<canvas id="display" width="800" height="600"></canvas>'
    script = "<script>function openViewer(){return document.getElementById('display').getContext('2d');}</script>"
    exported = prepare_game(screen + script, "DISPLAY", [])
    assert exported.startswith(screen) and exported.endswith(script)
    assert exported.count('tbSessionProgram("DISPLAY.HTM")') == 1
    assert 'tbSessionProperty(document.getElementById("display").getContext("2d"),0,8)' in exported
    assert prepare_game(exported, "DISPLAY", []) == exported
    assert prepare_game(script + screen, "DISPLAY", []) == script + screen
    assert prepare_game(screen + '<canvas id="other"></canvas>' + script, "DISPLAY", []) == screen + '<canvas id="other"></canvas>' + script


def test_static_screen_past_capture_limit_keeps_the_actual_frame_clock(tmp_path):
    from p800 import validate

    root = machine_root()
    starter = re.search(r"```html\n(.*?)\n```", (root / "P800.md").read_text(), re.S)[1]
    source = tmp_path / "PADDLE.html"
    source.write_text(starter.replace("  tbSessionFrame(frame);", ""))
    probes = [{"name": f"original-input-{i}", "controls": ["ArrowRight", 2], "expr": "p800.canvas"}
              for i in range(10)]
    events = []
    asyncio.run(validate(source, "PADDLE", probes, root, observe=events.append))
    assert len([e for e in events if e["kind"] == "p800_frame"]) == 9
    static, = (e for e in events if e["kind"] == "p800_screen_static")
    assert static["stopped_frame_clock"] == 1


def test_redraw_tool_accepts_writer_preamble_and_skips_requests_inside_documents():
    from p800_sprites import split_redraw

    layout = [{"cell_w": 16, "cell_h": 24, "names": ["sail"]}]
    action = '<redraw>[{"name":"sail","view":"side","prompt":"billowing sail"}]</redraw>'
    specs, body = split_redraw("The sail faces the wrong direction.\n\n" + action, layout)
    assert [s["name"] for s in specs] == ["sail"] and not body
    assert split_redraw(action.replace('"view"', '"camera"'), layout) == (specs, body)
    assert split_redraw("The scene is too dark.\n\n<redraw>\n[]\n</redraw>\n<patch>edit</patch>", layout) == ([], "<patch>edit</patch>")
    document = "<html_file><html>\n" + action + "\n</html></html_file>"
    assert split_redraw(document, layout) == ([], document)
    bad_art = action.replace('"side"', '[0,0,16,24]')
    warnings = []
    edits = "<patch>writer edits</patch>"
    assert split_redraw(bad_art + "\n" + edits, layout, warnings=warnings) == ([], edits)
    assert len(warnings) == 1 and "camera view in words" in warnings[0]
    with pytest.raises(ValueError, match="camera view in words"):
        split_redraw(bad_art, layout, warnings=[])
    change = "<patch>\n<<<<<<< SEARCH\nfirst\n=======\nsecond\n>>>>>>> REPLACE\n</patch>"
    assert split_redraw("<redraw>\n[]\nPlayer repair follows.\n" + change, layout) == ([], "Player repair follows.\n" + change)
    with pytest.raises(ValueError, match="Close the artwork request"):
        split_redraw("<redraw>\n[]\nThe reply ended here.", layout)


def test_artwork_view_can_explicitly_request_a_screen_backdrop():
    from p800 import describe_asset

    for view, expected in [("opening-screen backdrop silhouette of a mountain", "scene"),
                           ("full-screen background viewed from the coast", "scene"),
                           ("side view of a horse against a mountain backdrop", "sprite")]:
        spec = {"name": "mountain_view", "view": view}
        describe_asset(spec, "", surface=False)
        assert spec["_p800_art"] == expected


def test_board_compiler_preserves_full_string_patterns():
    import subprocess
    import sys

    driver = r"""
from functional_model.jsb_format import ProgramImage
from hardware_model.js_vm import JsHwVm
from tools.compile_js import compile_html_text, encode_html_chunk
program = r'''<script>
var label = String("  launch  ").replace(/^\s+|\s+$/g, "");
var end = String("walk_ref").replace(/_ref$/, "");
var middle = "walk_ref_2".replace(/_ref$/, "");
var ok = label === "launch" && end === "walk" && middle === "walk_ref_2";
</script>'''
model = JsHwVm()
model.load_image(ProgramImage(encode_html_chunk(compile_html_text(program))))
model.frame_tick()
assert model.error is None and model.globals["ok"] is True
try:
    encode_html_chunk(compile_html_text('<script>var p=/abc.ef/;</script>'))
except ValueError as error:
    assert "two pattern bytes" in str(error)
else:
    raise AssertionError("An unsupported pattern was silently truncated.")
"""
    subprocess.run([sys.executable, "-c", driver], cwd=machine_root(), check=True)


def test_resumed_player_repair_gets_only_the_partial_edits_for_its_tested_seed(tmp_path, monkeypatch):
    import json
    import p800
    from p800_library import pending_repair_key, read_pending_repair

    plan = '<probes>[{"name":"right","expr":"p800.moveRight"}]</probes>'
    goal = "Move the paddle."
    base = re.search(r"```html\n(.*?)\n```", (machine_root() / "P800.md").read_text(), re.S)[1]
    source = tmp_path / "seed.html"
    source.write_text(base.replace("</html>", "<!-- checked -->\n</html>"))
    first = tmp_path / "first" / "PADDLE.html"
    second = tmp_path / "second" / "PADDLE.html"
    observed = []

    async def validate(path, *args, observe, **kwargs):
        observed.append(path.read_text())
        for event in ({"kind": "p800_board_check", "model_status": "passed"},
                      {"kind": "p800_browser_ready"}, {"kind": "p800_board_export"}):
            observe(event)
        return []

    monkeypatch.setattr(p800, "validate", validate)

    class Writer:
        info = SimpleNamespace(name="ollama", model="fixture")
        async def stream_chat(self, messages, **kwargs):
            prompt = messages[-1]["content"]
            if "Your unpublished draft" in prompt:
                assert "<!-- first edit -->" in prompt and "missing second anchor" in prompt
                return SimpleNamespace(text="<patch>\n<<<<<<< SEARCH\n<!-- first edit -->\n=======\n<!-- completed -->\n>>>>>>> REPLACE\n</patch>")
            edits = [("<!-- checked -->", "<!-- first edit -->"), ("missing second anchor", "second edit")]
            return SimpleNamespace(text="\n".join(f"<patch>\n<<<<<<< SEARCH\n{old}\n=======\n{new}\n>>>>>>> REPLACE\n</patch>" for old, new in edits))

    async def run(seed, dest):
        agent = GameAgent(backend=Writer(), out_path=dest, seed_file=seed, max_iters=2)
        agent._p800_mode = True
        agent._p800_resume_plan = plan
        agent.set_step_mode(False)
        async for event in agent.run_with_restarts(goal):
            if event.kind == "test" and event.data["iteration"] == 1:
                agent.add_user_feedback("I cannot see the paddle when I move.")
        return agent._last_test_report

    assert not asyncio.run(run(source, first))["ok"]
    record = first.with_suffix(".p800-repair.json")
    assert "<!-- first edit -->" in json.loads(record.read_text())["draft"]
    assert not read_pending_repair(record, pending_repair_key(first.read_text(), "Another game", plan, None))
    assert first.read_text() == source.read_text()
    assert asyncio.run(run(first, second))["ok"]
    assert "<!-- completed -->" in second.read_text()
    assert observed == [source.read_text(), source.read_text(), second.read_text()]
    assert not second.with_suffix(".p800-repair.json").exists()


def test_feedback_prefers_actual_input_over_a_probe_name():
    from player_review import p800_feedback_frames

    frames = [
        {"label": "Opening"}, {"label": "Right", "sent_actions": ["Enter"]},
        {"label": "First turn", "sent_actions": ["ArrowRight"]},
        {"label": "Second turn", "sent_actions": ["ArrowLeft"]},
        {"label": "Restart", "sent_actions": ["R"]},
    ]
    review = {"frames": frames}
    assert p800_feedback_frames(review, ["Press Enter", "I turned right."]) == frames[1:3]
    review["empty_world_frames"] = frames[2:4]
    assert p800_feedback_frames(review, ["The view went blank."]) == frames[1:3]


@pytest.mark.parametrize(("failure", "wait"), [("reply", False), ("stream", False), ("runtime", False), ("runtime", True)])
def test_failed_repair_keeps_verified_package_and_distinct_latest_verdict(tmp_path, monkeypatch, failure, wait):
    import p800
    from eval import p800_catalog as catalog
    from p800_library import read_case_events

    game = re.search(r"```html\n(.*?)\n```", (machine_root() / "P800.md").read_text(), re.S)[1]
    seed = tmp_path / "seed.html"
    seed.write_text(game)
    output = tmp_path / "round"
    case = output / "01-paddle"
    storage = tmp_path / "storage"
    plan = '<probes>[{"name":"right","expr":"p800.moveRight"}]</probes>'

    class Writer:
        info = SimpleNamespace(name="ollama", model="fixture")

        async def stream_chat(self, *args, **kwargs):
            if wait:
                (case / "reply.txt").write_text("The game stopped after I moved.")
            (case / "PADDLE.p800.html").write_bytes(b"later preview")
            (case / "for_storage/PADDLE.HTML").write_bytes(b"later export")
            return SimpleNamespace(stalled=failure == "stream",
                                   text="<html_file>" + game + "</html_file>" if failure == "runtime" else "")

    async def validate(path, *args, observe, **kwargs):
        if (case / "for_storage").exists():
            observe({"kind": "p800_browser_ready"})
            error = p800.P800ValidationError("Game stopped")
            error.runtime_stopped = True
            raise error
        (case / "for_storage").mkdir()
        (case / "for_storage/PADDLE.HTML").write_bytes(b"verified export")
        path.with_suffix(".p800.html").write_bytes(b"verified Chrome")
        observe({"kind": "p800_board_check", "model_status": "passed"})
        observe({"kind": "p800_browser_ready"})
        observe({"kind": "p800_board_export"})
        return []

    monkeypatch.setattr(p800, "validate", validate)
    monkeypatch.setattr(catalog, "make_backend", lambda info: Writer())
    row = {"n": 1, "name": "paddle", "prompt": "Move the paddle."}
    asyncio.run(catalog.build(row, asyncio.Semaphore(1), None, output, True, storage,
                              not wait, True, 2, prepared=(seed, seed, plan), seed_feedback="I lost sight of the paddle."))
    events = read_case_events(case / "events.jsonl")
    tests = [event["data"] for event in events if event["kind"] == "test"]
    assert [t["p800_run_status"] for t in tests] == ["passed", "failed" if failure == "runtime" else "unverified"]
    last = events[-1]["data"]
    assert last["ready"] and last["retained_iteration"] == 1
    assert last["latest_status"] == tests[-1]["p800_run_status"]
    catalog.write_report(output)
    assert "Kept verified build 1" in (output / "harness-review.md").read_text()
    if wait:
        assert "stopped after I moved" in (case / "p800-improvement-notes.md").read_text()
    assert Path(last["retained_source"]).with_suffix(".p800.html").read_bytes() == b"verified Chrome"
    assert (storage / "paddle/PADDLE.HTML").read_bytes() == b"verified export"
    resumed = catalog.held_revision(output, case.name, (case / "request.txt").read_text(), "PADDLE")
    assert resumed[:2] == (Path(last["retained_source"]),) * 2


def test_p800_play_sequence_records_holds_before_release_and_keeps_chords():
    from p800 import check_probe
    from player_review import p800_feedback_frames

    down = set()
    observations = [{"label": "Opening"}]

    class Keys:
        async def down(self, key):
            down.add(key)

        async def up(self, key):
            down.remove(key)

    class Realm:
        async def evaluate(self, *args):
            return True

    async def held(keys):
        assert {key.removeprefix("Key") for key in down} == set(keys)
        observations.append({"sent_actions": list(keys), "held": True})

    check = {"expr": "true", "controls": ["ArrowUp", 4, None, 1, {"keys": ["Shift", "KeyK"]}, 4]}
    assert asyncio.run(check_probe(SimpleNamespace(keyboard=Keys()), Realm(), check, observe_hold=held))
    assert not down
    assert [o.get("sent_actions") for o in observations] == [None, ["ArrowUp"], ["Shift", "K"]]
    review = {"frames": [observations[0], {"label": "Replay"}], "play_sequence": observations}
    assert p800_feedback_frames(review, ["I pressed K while holding Shift."]) == observations[1:]


def test_drag_review_shows_pointer_before_release_and_clicks_match_the_target():
    from p800 import check_probe
    from player_review import p800_feedback_frames
    from unittest.mock import AsyncMock

    mouse = AsyncMock()
    screen = SimpleNamespace(scroll_into_view_if_needed=AsyncMock(),
                             bounding_box=AsyncMock(return_value=dict(x=0, y=0, width=400, height=300)))
    page = SimpleNamespace(mouse=mouse, locator=lambda selector: screen)
    observations = [{"label": "Opening"}]

    async def held(keys):
        mouse.move.assert_awaited_with(23, 250, steps=8)
        mouse.up.assert_not_awaited()
        observations.append({"label": "Holding", "sent_actions": list(keys), "held": True})

    asyncio.run(check_probe(page, AsyncMock(), {"expr": "true", "drag": [[100, 450], [46, 500]]},
                            observe_hold=held))
    mouse.up.assert_awaited_once()
    frames = [observations[0], {"label": "target", "sent_actions": ["click at (300, 260)"]},
              {"label": "score", "sent_actions": ["click at (300, 300)"]}]
    report = {"frames": frames, "play_sequence": observations + frames[1:]}
    assert p800_feedback_frames(report, ["After I drag back, keep the score."]) == observations
    assert p800_feedback_frames(report, ["I clicked the target."]) == frames[:2]
    assert p800_feedback_frames(report, ["I clicked at 300,260."]) == frames[:2]


def test_player_evidence_follows_the_reported_chord_or_primary_press():
    from player_review import p800_feedback_frames

    sequence = [{"label": "Opening"}]
    for keys in (["ArrowUp"], ["J"], ["K"], ["C"], ["ArrowUp", "ArrowLeft"], ["ArrowUp", "ArrowRight"]):
        sequence.extend([{"label": "Before"}, {"held": True, "sent_actions": keys}])
    review = {"play_sequence": sequence, "frames": [sequence[0], {"label": "Finish", "sent_actions": ["C"]}]}
    assert p800_feedback_frames(review, ["Holding Up and Left I lose the car."]) == sequence[9:11]
    assert p800_feedback_frames(review, ["When I hold Up the block splits. Keep C working."]) == sequence[1:3]
    assert p800_feedback_frames(review, ["When I press J my arm vanishes. Keep both J and K."]) == sequence[3:5]


def test_player_review_uses_only_the_requested_turn_and_preserves_visible_input(tmp_path):
    from eval.p800_player_batch import review
    import json

    logs = []
    frame = tmp_path / "held.png"
    frame.touch()
    turn = {"iteration": 2, "p800_review": {"play_sequence": [
        {"label": "Holding J", "path": str(frame), "sent_actions": ["J"], "held": True}
    ]}}
    (tmp_path / "play-1.txt").write_text("Previous attempt.")
    (tmp_path / "play-2.txt").write_text("After pressing J the screen went black.")
    note = asyncio.run(review(None, {"title": "Test"}, turn, tmp_path, lambda *args: logs.append(args)))
    assert note == "After pressing J the screen went black."
    assert json.loads((tmp_path / "play-2.json").read_text())["frames"][0]["held"]
    assert logs[-1][0] == "player_observation"
    from PIL import Image
    agent = SimpleNamespace(_next_image_bytes=None)
    capture = tmp_path / "play-2.png"
    Image.new("RGB", (800, 600)).save(capture)
    asyncio.run(review(agent, {"title": "Test"}, turn, tmp_path, lambda *args: logs.append(args)))
    assert agent._next_image_bytes == capture.read_bytes()
    assert logs[-1][2]["player_capture"] == str(capture)
    agent._next_image_bytes = None
    capture.rename(tmp_path / "play-1.png")
    asyncio.run(review(agent, {"title": "Test"}, turn, tmp_path, lambda *args: logs.append(args)))
    assert agent._next_image_bytes is None


def test_p800_fault_names_only_live_managed_fields_without_running_getters():
    import subprocess

    runtime = (machine_root() / "web/native.js").read_text()
    check = runtime[runtime.index("function recordReadHint"):runtime.index("function fault(")] + r"""
    const buckets = [{key:"other", next:{key:"value", value:"private"}}];
    const item = {kind:2, buckets};
    const win = {item, get stale() { throw Error("getter called"); }};
    const prog = {name:"TEST.HTM", code:"stale.value\nitem.value\n", frame:{contentWindow:win}};
    const read = line => recordReadHint(prog, "at load (jmr/TEST.HTM:" + line + ":4)");
    const assert = require('node:assert/strict');
    assert.equal(read(1), "");
    assert.match(read(3), /item\.value exists only inside a versioned record/);
    assert.doesNotMatch(read(3), /private/);
    item.value = undefined;
    assert.equal(read(3), "");
    delete item.value;
    buckets[0].next = buckets[0];
    assert.equal(read(3), "");
    """
    subprocess.run(["node", "-e", check], check=True)


def test_p800_sprite_review_counts_only_packed_pixels_written_on_display():
    import subprocess

    runtime = (machine_root() / "web/native.js").read_text()
    start = runtime.index("  drawImage(img,")
    check = """
    const bundle = true;
    const display = {_w:2, _h:2, _b:new Uint8Array(4), _clip:()=>[0,0,2,2],
                     _sx:1, _sy:1, _tx:0, _ty:0, _packedImageDrawn:false,
    """ + runtime[start:runtime.index("  save()", start)] + """
    };
    const sprite = {_s:{w:2,h:1,pix:[0,5]}};
    display.drawImage(sprite, 1, 0);
    display.drawImage(sprite, 0, 0, 1, 1, 0, 0, 2, 2);
    display.drawImage({_ctx:{_w:1,_h:1,_b:[7]}}, 0, 0);
    console.log(display._packedImageDrawn);
    display.drawImage(sprite, 2, 1, -2, 1);
    console.log(display._packedImageDrawn, display._b.join());
    """
    assert subprocess.check_output(["node", "-e", check], text=True).splitlines() == [
        "false", "true 7,0,5,0"]


def test_p800_hud_review_requires_stable_overlapping_text_runs():
    import subprocess

    runtime = (machine_root() / "web/native.js").read_text()
    method = runtime[runtime.index("  _reviewText("):runtime.index("  fillText(", runtime.index("  _reviewText("))]
    check = """
    const M = {prog:{frameNumber:0}};
    const display = {_w:800, _h:600, _controlLabelReview:new Map(),
    """ + method + """
    };
    for (let i = 0; i < 12; i++) {
      M.prog.frameNumber++;
      display._reviewText("SCORE", 20, 32, 3);
      display._reviewText(String(i), 100, 32, 3);
      display._reviewText("LIVES", 260, 32, 3);
      display._reviewText("LIVES", 261, 33, 3);
      display._reviewText("3", 390, 32, 3);
      display._reviewText("MOVING", 500, 60, 2);
      display._reviewText("12", 524 + i, 60, 2);
      display._reviewText("COVER", 520, 24, 2);
      display._reviewText("EXIT", 560, 32, 2);
      display._reviewText("SOUTH", 200, 540, 2);
      display._reviewText("WEST", 224, 556, 2);
    }
    display._reviewText("Press Enter to restart", 260, 240, 2);
    if (display._openingKey) throw Error("Restart isn't a title");
    display._reviewText("Press Enter to start", 260, 240, 2);
    if (display._openingKey !== "Enter") throw Error("Missed start key");
    console.log([...display._controlLabelReview.values()].filter(row => row.confirmed)
      .map(row => [row.label, row.width, row.height].join(" ")).join());
    """
    assert subprocess.check_output(["node", "-e", check], text=True).strip() == "SCORE / 7 24 24,COVER / EXIT 40 8"


def test_alignment_note_uses_actual_clear_space_on_the_requested_pose(tmp_path):
    from PIL import Image
    from scene_review import sprite_padding
    atlas = Image.new("RGBA", (16, 8))
    atlas.paste("white", (9, 2, 13, 7))
    path = tmp_path / "pose.png"
    atlas.save(path)
    saved = path.read_bytes()
    layout = [dict(cell_w=8, cell_h=8, file=path.name, names=["hero_idle", "hero_walk"])]
    assert sprite_padding(tmp_path, layout, "Walking on air").endswith("hero_walk 1/2/3/1")
    assert not sprite_padding(tmp_path, layout, "Score cut off")
    assert saved == path.read_bytes()
    path.unlink()
    assert not sprite_padding(tmp_path, layout, "Hero feet")


def test_scene_guide_uses_the_recorded_atlas_cell_and_screen_position():
    from scene_review import needs_guide, stage_crop

    sheet = dict(names=["bg_woods", "bg_port", "actor"], cell_w=600, cell_h=520, file="stage.png")
    recorded = [0, 605, 5, 590, 500, 7, 22, 780, 440]
    assert stage_crop([sheet], recorded) == ("stage.png", "bg_port", recorded[1:])
    assert stage_crop([sheet], [1, *recorded[1:]]) is None
    assert stage_crop([sheet], [0, 599, *recorded[2:]]) is None
    assert stage_crop([sheet], [0, 1200, *recorded[2:]]) is None
    assert needs_guide("Timed reactions in an illustrated world", [])
    assert needs_guide("A point-and-click adventure", [])
    assert needs_guide("Platform game", ["The feet float above the floor"])
    assert not needs_guide("A racing game with a score overlay", [])


def test_scene_guide_does_not_guess_a_background_without_replay_evidence(tmp_path):
    from scene_review import scene_reference

    layout = [dict(names=["bg_woods"], cell_w=640, cell_h=420, file="stage.png")]
    assert asyncio.run(scene_reference(tmp_path, layout, [{"label": "Played"}])) is None


def test_player_capture_only_uses_the_matching_scene(tmp_path, monkeypatch):
    import scene_review
    from unittest.mock import AsyncMock
    image = tmp_path / "frame.png"
    image.write_bytes(b"jump")
    frames = [{"path": str(image), "backdrop": [1]}]
    background = AsyncMock(return_value=(b"bridge", "Bridge"))
    ruler = AsyncMock(return_value=b"grid")
    monkeypatch.setattr(scene_review, "scene_reference", background)
    monkeypatch.setattr(scene_review, "ruler_view", ruler)
    assert asyncio.run(scene_review.capture_reference(tmp_path, [], frames, b"run"))[0] == b"grid"
    ruler.assert_awaited_once_with(b"run")
    background.assert_not_awaited()
    assert asyncio.run(scene_review.capture_reference(tmp_path, [], frames, b"jump"))[0] == b"bridge"
    background.assert_awaited_once_with(tmp_path, [], frames)


def test_compact_canvas_boxes_preserve_edges_winding_and_continuation():
    """Compare native fill spans and stroke edges with the explicit closed path."""
    import subprocess

    media = (machine_root() / "functional_model/media_canvas.js").read_text()
    checks = """
    const assert = require("assert");
    function _ku_view(){ return [1,1,0,0]; }
    let spans, edges;
    _ku_span = (paint,y,x,end) => spans.push([y,x,end]);
    _ku_paint = () => ({active:true});
    _ku_outline = (c,a,b,p,w) => edges.push([a.x,a.y,b.x,b.y,w]);
    function sample(explicit, rule, matrix) {
        const ctx = {};
        _ku_begin(ctx);
        _ku_canvas(ctx).m = matrix;
        for (const [x,y,w,h] of [[2,3,18,12],[11,10,-4,-5],[12,4,4,8],[10,8,2,0]]) {
            if (explicit) {
                _ku_move(ctx,x,y); _ku_line(ctx,x+w,y); _ku_line(ctx,x+w,y+h);
                _ku_line(ctx,x,y+h); _ku_close(ctx);
            } else _ku_pathRect(ctx,x,y,w,h);
        }
        const first = _ku_canvas(ctx).path;
        if (!explicit && matrix[1]===0) assert.strictEqual(first.head,first.tail);
        _ku_line(ctx,9,4); _ku_line(ctx,14,9); _ku_close(ctx);
        spans=[]; edges=[];
        _ku_fill(ctx,rule); _ku_stroke(ctx);
        assert(spans.length && edges.length);
        return [spans, edges];
    }
    for (const rule of ["nonzero","evenodd"]) {
        for (const matrix of [[1,0,0,1,0,0],[-1,0,0,-1,26,19],[1,0.5,0,1,0,2]]) {
            assert.deepStrictEqual(sample(false,rule,matrix),sample(true,rule,matrix));
        }
    }
    """
    subprocess.run(["node", "-e", media + checks], check=True)


def test_ergo_batch_keeps_cluster_alias_and_checks_checkpoint(monkeypatch):
    import json
    from io import StringIO
    from eval import p800_catalog as catalog
    endpoint = "http://127.0.0.1:8083"
    model = "Amazon-Ergo-1.1T-MXFP4"
    checkpoint = "/models/Ergo-mlx-mxfp4"
    monkeypatch.setenv("MLX_ERGO_CLUSTER_MODEL", model)
    monkeypatch.setenv("MLX_ERGO_CLUSTER_URL", endpoint)
    monkeypatch.setenv("MLX_ERGO_CLUSTER_CHECKPOINT", checkpoint)
    advertised = {"data": [{"id": checkpoint}]}
    monkeypatch.setattr(catalog, "urlopen", lambda url: StringIO(json.dumps(advertised)))
    info = catalog.live_backend(endpoint, model)
    assert (info.name, info.model, info.endpoint) == ("mlx", model, endpoint)
    advertised["data"][0]["id"] = "/models/other"
    with pytest.raises(ValueError):
        catalog.live_backend(endpoint, model)


def test_probe_baseline_keeps_text_and_returns_requested_record():
    from p800 import probe_baseline
    value = '{"pos":{"x":4},"score":7}'
    query = {"before": "JSON.stringify({pos: state.pos, score: state.score})",
             "expr": "state.score > before.score", "wait_until": "state.pos.x !== before.pos.x"}
    assert probe_baseline(value, query) == {"pos": {"x": 4}, "score": 7}
    for expr in ("before !== state.text", "JSON.parse(before).pos.x === 4", "before.missing"):
        assert probe_baseline(value, {**query, "expr": expr}) == value
    assert probe_baseline(value, {**query, "before": "state.text"}) == value


def test_p800_complete_roster_in_named_container():
    from p800 import clean_asset_roster
    from assets import parse_assets_block
    import json
    poses = [{"name": "idle", "prompt": "Standing", "size": [48, 48]},
             {"name": "walk", "from_image": "idle", "prompt": "Moving", "size": [48, 48]}]
    roster = json.dumps({"base": {}, "images": poses})
    for suffix in ("", "\n}"):
        cleaned = clean_asset_roster("<assets>" + roster + suffix + "</assets>")
        parsed = parse_assets_block(cleaned, max_assets="all")
        assert [spec["name"] for spec in parsed] == ["idle", "walk"]
        assert parsed[1]["from_image"] == "idle"
    ambiguous = "<assets>" + roster + '{"other":1}</assets>'
    assert clean_asset_roster(ambiguous) == ambiguous


def test_nested_timed_inputs_are_not_a_chord():
    reply = ('<probes>[{"name":"start","input":{"keys":["Enter",1,null,10]},'
             '"expr":"state.started === true"}]</probes>')
    probe, = plan_probes(GameAgent, reply, fresh=True)
    assert probe["controls"] == ["Enter", 1, None, 10]


def test_single_nested_action_preserves_timing():
    reply = ('<probes>[{"name":"open","inputs":[{"type":"click","at":[200,310],'
             '"wait_until":"state.ready","wait_after_input":"state.open"}],'
             '"expr":"state.open === true"}]</probes>')
    probe, = plan_probes(GameAgent, reply, fresh=True)
    assert probe["click"] == [200, 310]
    assert probe["wait_until"] == "state.ready"
    assert probe["wait_after_input"] == "state.open"


def test_planned_input_and_wait_compare_the_preceding_sample():
    move, grow, other = plan_probes(GameAgent, """<probes>[
        {"controls":["ArrowUp",4],"before":"window.state.y","expr":"window.state.y < _before",
         "wait_after_input":"window.state.y < _before"},
        {"wait_frames":10,"expr":"state.items.length > 0 && state.items[0].r > _before"},
        {"controls":["Space",1],"expr":"state.name === '_before' && state._before"}
    ]</probes>""", fresh=True)
    assert move["expr"] == move["wait_after_input"] == "window.state.y < before"
    assert grow["before"] == "state.items[0].r" and grow["expr"].endswith(" > before")
    assert other["expr"] == "state.name === '_before' && state._before"


def test_action_wrapper_and_flat_drag():
    plan = """<probes>[
        {"action":{"click":[12,40]},"wait_after_input":15,"expr":"s.ready"},
        {"action":{"drag":[10,50,60,70]},"before":"s.x","expr":"s.x!==before"},
        {"action":{"controls":["KeyR",1]},"expr":"s.rows.every(s=>s.ready)"},
        {"action":{"click":[10,10]},"key":"KeyR","expr":"s.ready"},
        {"action":{"drag":[10,50,800,0]},"expr":"s.ready"}
    ]</probes>"""
    click, drag, reset, conflict, outside = plan_probes(GameAgent, plan, fresh=True)
    assert click["click"] == [12, 40] and click["wait_frames"] == 15 and click["expr"] == "state.ready"
    assert drag["drag"] == [[10, 50], [60, 70]] and drag["before"] == "state.x"
    assert drag["expr"] == "state.x!==before"
    assert reset["controls"] == ["KeyR", 1] and reset["expr"] == "s.rows.every(s=>s.ready)"
    assert "input_error" in conflict and "input_error" in outside


def test_probe_body_checks_are_wrapped_before_side_effect_checks():
    from p800 import probe_expression, probe_writes_game
    body = "var s=window.state||{}; return [s.total,s.ready];"
    assert probe_expression(body) == "(() => {\n" + body + "\n})()"
    assert probe_writes_game(probe_expression("let s=state;return ++s.total;"))
    for unchanged in ("state.x", "const s=state;", "return", "return }"):
        assert probe_expression(unchanged) == unchanged
    # A statement loop must not become executable through this adapter.
    loop = "var s=state; while(s.live){} return s.done"
    assert probe_expression(loop) == loop


def test_numbered_probe_sample_must_match_one_supplied_field():
    from p800 import bind_probe_sample
    probe = dict(before="window.state.px", expr="window.state.px > b2 && state.b2 !== 'b2'",
                 wait_after_input="window.state.px>b2")
    bind_probe_sample(probe)
    assert probe["expr"] == "window.state.px > before && state.b2 !== 'b2'"
    assert probe["wait_after_input"] == "window.state.px>before"
    delta = dict(before="state.x", expr="Math.abs(state.x - $before) > 0.02")
    bind_probe_sample(delta)
    assert delta["expr"] == "Math.abs(state.x - before) > 0.02"
    for expr in ("state.x>b0 && state.x<b1", "state.y>b0", "a.some(b0 => state.x>b0)",
                 "other.state.x>b0", "'state.x>b0'"):
        probe = dict(before="state.x", expr=expr)
        bind_probe_sample(probe)
        assert probe["expr"] == expr


def test_sustained_action_uses_the_planned_key_and_avoids_unrelated_controls():
    from p800 import sustained_action
    probes = [{"name": "Space jumps", "controls": ["Space", 2]},
              {"name": "select shot", "click": [12, 18]},
              {"name": "accelerate_forward", "controls": ["ArrowUp", 12]}]
    assert sustained_action(probes[:2]) is None
    assert sustained_action(probes) == "ArrowUp"
    assert sustained_action([{"name": "fire", "controls": ["Space", 2]}]) == "Space"


def test_bare_edits_can_close_each_complete_block_with_a_tag():
    from p800 import extract_p800_edits
    block = "<<<<<<< SEARCH\nfirst\n=======\nsecond\n>>>>>>> REPLACE</patch>"
    pair = block + "\n\n" + block.replace("first", "third")
    assert [edit.search for edit in extract_p800_edits(pair)] == ["first", "third"]
    assert extract_p800_edits(pair + "\n<<<<<<< SEARCH\nincomplete") == []
    assert extract_p800_edits(pair.replace("second", "second\n=======")) == []
