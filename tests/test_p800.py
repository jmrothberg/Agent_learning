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


def test_compiler_repair_with_native_game(tmp_path, monkeypatch):
    root = machine_root()
    monkeypatch.setenv("JMR_KU5P_PYTHON", str(tmp_path / "old interpreter"))
    guide = (root / "P800.md").read_text()
    html = re.search(r"```html\n(.*?)\n```", guide, re.S)[1]
    logic = '<script data-ku5p-logic>"use ku5p 1";var tiles=new Uint8Array(400);tiles[399]=7;function tile(){return tiles[399];}</script>'
    html = html.replace("<script>\nvar ctx", logic + "<script>\nvar ctx", 1)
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
        assert "Match the requested paddle art" in specs[0]["prompt"]
        directory.mkdir()
        pose = directory / "ship_idle.png"
        sprite = Image.new("RGBA", (4, 4), "red")
        sprite.putpixel((0, 0), (0, 0, 0, 0))
        sprite.save(pose)
        return {specs[0]["name"]: pose}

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
    plan += '<assets>[{"name":"ship_idle","size":"32x32","prompt":"red ship"}]</assets>'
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
        return [ev async for ev in agent.run_with_restarts("Paddle game. Art reference: the requested paddle art. Game class: paddle-ball.")]

    events = asyncio.run(run())
    checks = [ev for ev in events if ev.kind == "test"]
    assert [e.data["ok"] for e in checks] == [False, True], [e.text for e in events]
    assert checks[0].data["p800_review"]["failure"] == "board"
    review = checks[-1].data["p800_review"]
    assert (review["preview"], review["board"], review["exported"]) == ("ready", "passed", True)
    assert (review["passed"], review["unconfirmed"], review["unusable"]) == (6, 1, 1)
    assert [f["label"] for f in review["frames"]] == ["Opening", "input", "turn then reverse"]
    for frame in review["frames"]:
        with Image.open(frame["path"]) as image:
            assert image.size == (800, 600)
            assert image.convert("RGB").getbbox()
    assert "returned a value instead of true or false" in checks[-1].text
    assert len(art_calls) == 2 and art_calls[0] == art_calls[1]
    assert any(e.kind == "info" and "Retrying missing sprite" in e.text for e in events)
    assert "createPattern" in calls[2][1]["content"]
    assert "PADDLE-0.png" in calls[1][1]["content"]
    import json
    memory = Path(__file__).resolve().parents[1] / "memory" / "implementation_outlines.jsonl"
    recipe = next(row["p800"] for line in memory.read_text().splitlines()
                  if (row := json.loads(line))["id"] == "outline-paddle-ball")
    assert recipe["playtest"] in calls[0][1]["content"]
    assert "function paddleOffset(" in calls[1][0]["content"]
    assert "function paddleOffset(" not in calls[2][0]["content"]
    assert all("function localCell(" not in messages[0]["content"] for messages in calls)
    assert len(calls) == 3
    assert all("Paddle game. Art reference: the requested paddle art." in call[1]["content"] for call in calls)
    assert [options.get("_p800_retry", False) for options in request_options] == [False, False, False]
    assert "jmr:spr:0" not in calls[1][1]["content"]
    assert '"ship_idle": [0, 0, 4, 4]' in calls[1][1]["content"]
    assert not any("turn then reverse" in note for note in checks[-1].data["soft_warnings"])
    assert any("holding left" in note for note in checks[-1].data["soft_warnings"])
    assert "<probes>" in calls[0][0]["content"]
    assert "<!DOCTYPE html>" in calls[1][0]["content"]
    assert "<!DOCTYPE html>" not in calls[2][0]["content"]
    assert "<<<<<<< SEARCH" in calls[2][1]["content"]
    for messages in calls:
        assert not any(limit in messages[0]["content"] for limit in ("49,152", "2,048", "128 items", "32 fields"))
    assert "rows 22–599" in calls[0][0]["content"]
    assert "tbSessionFrame" not in calls[0][0]["content"]
    assert all("fillText" in m[0]["content"] and "<probes>" not in m[0]["content"] for m in calls[1:])
    for messages in calls:
        assert "## Maintainer handoff" not in messages[0]["content"]
    assert events[-1].kind == "done"
    assert preview_path(tmp_path / "PADDLE.HTML").is_file()
    export = tmp_path / "for_storage"
    assert str(export) in events[-1].text
    assert (export / "PADDLE.HTML").read_bytes() == (tmp_path / "PADDLE.HTML").read_bytes()
    assert (export / "PADDLE.ARTX").stat().st_size > 0

def test_partial_source_and_wait_feedback(tmp_path, monkeypatch):
    import p800

    guide = (machine_root() / "P800.md").read_text()
    game = re.search(r"```html\n(.*?)\n```", guide, re.S)[1]
    first, separator, rest = game.partition("var state = ")
    assert separator
    prefix = first + separator
    saved = []

    async def validate(source, *args, **kwargs):
        saved.append(source.read_text())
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
        agent = GameAgent(model="fixture", backend=Backend(), out_path=tmp_path / "PADDLE.HTML", max_iters=1)
        agent._p800_mode = True
        agent.set_step_mode(True)
        events = []
        async for event in agent.run_with_restarts("Paddle game"):
            events.append(event.kind)
            if event.kind == "await_user":
                if events.count("await_user") == 1:
                    agent.add_user_feedback("I would like the score to be easier to read.")
                else:
                    agent.signal_step_continue()
        return events

    events = asyncio.run(play())
    assert events.count("await_user") == 2 and events[-1] == "done"
    assert len(saved) == 2 and saved[0] == saved[1]
    assert "var state = " in calls[2][1]["content"]
    assert "I would like the score to be easier to read." in calls[3][1]["content"]


def test_auto_repairs_a_failed_control_and_replays_it(tmp_path):
    guide = (machine_root() / "P800.md").read_text()
    fixed = re.search(r"```html\n(.*?)\n```", guide, re.S)[1]
    broken = fixed.replace("8 * (state.right - state.left)", "8 * (0 - state.left)")
    assert fixed != broken
    replies = iter([
        '<plan>Paddle</plan><probes>[{"name":"Right moves paddle","expr":"p800.moveRight"}]</probes>',
        "<html_file>" + broken + "</html_file>",
        "<html_file>" + fixed + "</html_file>",
    ])
    requests = []

    class Backend:
        info = SimpleNamespace(name="ollama", model="fixture")

        async def stream_chat(self, messages, **kwargs):
            requests.append(messages[-1]["content"])
            return SimpleNamespace(text=next(replies))

    async def run():
        agent = GameAgent(backend=Backend(), out_path=tmp_path / "PADDLE.HTML", max_iters=2)
        agent._p800_mode = True
        agent.set_step_mode(False)
        return [event async for event in agent.run_with_restarts("Paddle game")]

    events = asyncio.run(run())
    reports = [event.data for event in events if event.kind == "test"]
    assert [row["p800_review"]["unconfirmed"] for row in reports] == [1, 0]
    assert all(row["ok"] for row in reports)
    assert "browser replayed these player actions" in requests[-1]
    assert "Right moves paddle" in requests[-1]
    assert not any(event.kind == "await_user" for event in events)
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


@pytest.mark.parametrize("wrapper", ["{}", "```json\n{}\n```"])
def test_roster_only_retry_accepts_json_without_asset_tags(tmp_path, wrapper):
    plan = '<plan>Paddle</plan><probes>[{"name":"right","expr":"p800.moveRight"}]</probes>'
    roster = '[{"name":"ship_idle","size":"32x32","prompt":"red ship"}]'
    replies = iter([plan, wrapper.format(roster)])

    class Backend:
        info = SimpleNamespace(name="ollama", model="fixture")

        async def stream_chat(self, messages, **kwargs):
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
    responses = iter(["", "<plan>Maze and controls.</plan><assets>[]</assets>",
                      '<assets>[{"name":"hero","size":"32x32","prompt":"yellow hero"}]</assets>',
                      '<probes>[{"name":"move", "controls":["ArrowLeft", 4], "expr":"true"}]</probes>'])

    class Backend:
        info = SimpleNamespace(name="ollama", model="fixture")
        async def stream_chat(self, messages, **kwargs):
            current.append(messages)
            return SimpleNamespace(text=next(responses))

    async def play():
        import p800
        agent = GameAgent(model="fixture", backend=Backend(), out_path=tmp_path / "MAZE.html")
        agent._p800_mode = True
        return [e async for e in p800.run_game(agent, effective_prompt(get_prompt(4), p800_mode=True),
                                               plan_only=True)]

    events = asyncio.run(play())
    plan = next(e.text for e in events if e.kind == "plan")
    assert "Maze and controls" in plan and "yellow hero" in plan
    assert "ArrowLeft" in plan and "missing a playable control check" in current[3][1]["content"]
    assert get_prompt(4)["p800_art_reference"] in current[2][1]["content"]
    assert all(get_prompt(4)["prompt"] in call[1]["content"] for call in current)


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


def test_p800_partial_model_edits_can_be_reanchored_as_one_transaction():
    from p800 import candidate, UnmatchedModelEdits
    original = "<html>\nbase\nrepeat\nnext\nrepeat\n</html>"
    first = "<patch>\n<<<<<<< SEARCH\nbase\n=======\nchanged\n>>>>>>> REPLACE\n</patch>"
    ambiguous = "<patch>\n<<<<<<< SEARCH\nrepeat\n=======\nselected\n>>>>>>> REPLACE\n</patch>"
    with pytest.raises(UnmatchedModelEdits) as pending:
        candidate(first + ambiguous, original)
    assert "changed" in pending.value.draft and "selected" not in pending.value.draft
    fixed = ambiguous.replace("SEARCH\nrepeat", "SEARCH\nnext\nrepeat").replace("=======\nselected", "=======\nnext\nselected")
    assert "changed\nrepeat\nnext\nselected" in candidate(fixed, pending.value.draft)


def test_original_native_array_location_excludes_versioned_storage():
    from p800 import named_array_locations
    html = ('<script data-ku5p-logic>"use ku5p 1"; var packed = [1,2,3];</script>\n'
            '<script>\nvar mapCells = [1,2,3];\n</script>')
    assert named_array_locations(html, 3) == ["mapCells at HTML line 3"]


def test_linked_math_helper_can_be_declared_after_a_caller():
    import subprocess
    source = """
from functional_model.compiler import compile_source
from functional_model.bytecode import Op
chunk = compile_source('function render(x){return Math.sin(x);} function _ku_mathSin(x){return x;} var y=render(3);')
assert any(ins[0] == Op.CALL_USER and ins[1] == chunk.functions['_ku_mathSin'][0] for ins in chunk.code)
"""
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
    assert next((tmp_path / "build-history").glob("previous-*/*/SFX.WAV")).is_file()


def test_chat_batch_passes_game_numbers_and_single_endpoint(tmp_path, monkeypatch):
    from eval import p800_batch_chat as batch

    calls = []
    monkeypatch.setattr(batch.subprocess, "Popen", lambda command, **opts: calls.append(command))
    games = tmp_path / "games"
    msg, folder = batch.batch_command("4 9 21 --parallel 8", games, "http://localhost:5555")
    assert folder.parent == tmp_path / "build-history"
    assert "Started 3 games" in msg
    command, = calls
    assert command[-3:] == ["4", "9", "21"]
    assert command[command.index("--parallel") + 1] == "8"
    assert command[command.index("--endpoint") + 1] == "http://localhost:5555"
    assert "--auto-finish" in command
    for selection in ("66", "all", "missing"):
        batch.batch_command(selection, games, "http://localhost:5555")
        assert calls[-1][-1] == "66"
    review = folder / "04-pac-man"
    review.mkdir()
    (review / "review.json").write_text("{}")
    batch.batch_command("feedback 4 The ghosts stop after I lose a life.", games, "", folder)
    assert (review / "reply.txt").read_text() == "The ghosts stop after I lose a life."


@pytest.mark.parametrize("source", [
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


def test_opaque_tiling_material_can_pack_without_exempting_foreground(tmp_path):
    from assets import is_repeating_surface
    from p800_sprites import check_poses

    path = tmp_path / "opaque.png"
    Image.new("RGBA", (16, 16), (30, 40, 50, 255)).save(path)
    floor = {"name": "stone_floor", "prompt": "seamless stone floor texture"}
    pickup = {"name": "stone_pickup", "prompt": "stone pickup with repeating surface texture on a transparent background"}
    assert is_repeating_surface(floor)
    assert not is_repeating_surface(pickup)
    errors = {}
    assert check_poses(
        {floor["name"]: path, pickup["name"]: path}, errors,
        opaque_surfaces={floor["name"]},
    ) == {floor["name"]: path}
    assert "opaque backdrop" in errors[pickup["name"]]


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
    shelf.mkdir()
    destination = shelf / "quake"

    assert not stage_storage_package(case, destination, {"ok": True, "soft_warnings": ["startup unverified"]})
    assert not destination.exists()
    assert stage_storage_package(case, destination, {"ok": True, "soft_warnings": []})
    assert sorted(path.name for path in destination.iterdir()) == ["GAME.ARTX", "GAME.HTML"]
    assert (export / "GAME.HTML").is_file()
    with pytest.raises(FileExistsError):
        stage_storage_package(case, destination, {"ok": True})


def test_p800_candidate_keeps_one_complete_document_after_stream_restarts():
    from p800 import candidate

    prefix = '<!DOCTYPE html>\n<html><body><canvas width="800" height="600"></canvas>\n'
    final = prefix + '<script>var finalDraft = true;</script></body></html>'
    html = candidate("<html_file>" + prefix + prefix + final + "</html_file>", None)
    assert html.count("<canvas") == 1
    assert html.endswith(final)


def test_p800_candidate_reads_complete_edits_inside_a_non_document_wrapper():
    from p800 import candidate

    source = "<html>\n<body>\n<p>Before</p>\n</body>\n</html>"
    reply = ('<html_file>\n<svg width="0" height="0"></svg>\n<patch>\n'
             '<<<<<<< SEARCH\n<p>Before</p>\n=======\n<p>After</p>\n>>>>>>> REPLACE\n'
             '</patch>\n</html_file>')
    assert candidate(reply, source).endswith(source.replace("Before", "After"))


def test_p800_ordinary_packed_array_above_record_limit(tmp_path):
    from p800 import validate

    root = machine_root()
    starter = re.search(r"```html\n(.*?)\n```", (root / "P800.md").read_text(), re.S)[1]
    source = tmp_path / "PADDLE.HTML"
    source.write_text(starter.replace("var ctx", "var tiles = new Uint8Array(400); tiles[399]=7;\nvar ctx", 1))
    warnings = asyncio.run(validate(source, "PADDLE", [{"name":"map", "expr":"tiles[399]===7 && tiles[32]===0"}], root))
    assert not warnings, warnings
    assert preview_path(source).is_file()


def test_failed_native_build_remains_playable_in_chrome_without_replacing_board_release(tmp_path):
    from p800 import P800ValidationError, failed_preview_path, playtest, validate

    root = machine_root()
    starter = re.search(r"```html\n(.*?)\n```", (root / "P800.md").read_text(), re.S)[1]
    literals = "\n".join(f'var entry = "literal-{i:04d}";' for i in range(2080))
    html = starter.replace("var ctx", literals + "\nvar ctx", 1)
    source = tmp_path / "PADDLE.HTML"
    source.write_text(html)
    folder = tmp_path / "games" / "paddle"
    folder.mkdir(parents=True)
    board_game = folder / "PADDLE.HTML"
    board_game.write_text("previous board game")
    released_preview = folder.with_suffix(".p800.html")
    released_preview.write_text("previous accepted preview")

    with pytest.raises(P800ValidationError, match=r"name count \d+ > NAME_CAP 2048") as rejected:
        asyncio.run(validate(source, "PADDLE", [], root, public_folder=folder))

    preview = failed_preview_path(source)
    assert rejected.value.preview == preview
    assert "KU5P validation failed" in preview.read_text()
    assert source.read_text() == html
    assert not preview_path(source).exists()
    assert not (tmp_path / "for_storage").exists()
    assert board_game.read_text() == "previous board game"
    assert released_preview.read_text() == "previous accepted preview"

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


def test_game_reference_only_selects_requested_features():
    from p800 import game_reference

    guide = (machine_root() / "P800.md").read_text()
    assert not game_reference(guide, "Jump over the platforms")
    assert not game_reference(guide, "A dragon jumps over a castle")
    assert "Uint8Array" in game_reference(guide, "Find a route across a grid")
    assert "pointerdown" in game_reference(guide, "Click a tile")
    assert not game_reference(guide, "Set a timer and collect a set of tiles")
    for request in ("new Set(items)", "queue.shift()", "array spread"):
        hints = game_reference(guide, request)
        assert "data-ku5p-logic" in hints and "splice" in hints and "Object.entries" not in hints
    records = game_reference(guide, "Object.keys(record)")
    assert "data-ku5p-logic" in records and "Object.entries" in records and "flatMap" not in records
    glow = game_reference(guide, "Drag the glowing pieces")
    assert "setPointerCapture" in glow and "lighter" in glow
    assert "WAV" not in glow and "localStorage" not in glow
    assert "currentTime" in game_reference(guide, "Use a local WAV clip")


def test_capacity_feedback_distinguishes_resources():
    from p800 import capacity_feedback

    feedback = capacity_feedback("name count 2083 > NAME_CAP 2048")
    assert "35 over" in feedback and "2048" in feedback
    assert "string bytes" in capacity_feedback("name bytes 61441 > NAME_BYTES 61440")
    assert "object fields" in capacity_feedback("object slots 33 > 32 writing key 'status'")
    assert "array elements" in capacity_feedback("array length 136 > 128")
    assert not capacity_feedback("Compilation succeeded")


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

    plan = '<probes>[{"controls":["j",2,null,16,"j",2],"wait_frames":2,"expr":"true"}]</probes>'
    probe, = plan_probes(GameAgent, plan)
    assert asyncio.run(check_probe(SimpleNamespace(keyboard=Keys()), Realm(), probe))
    assert events == [
        ("down", "j"), ("frames", 2), ("up", "j"), ("frames", 16),
        ("down", "j"), ("frames", 2), ("up", "j"), ("frames", 2),
    ]


def test_missing_probe_field_is_reported_before_input():
    from p800 import check_probe

    class Realm:
        async def evaluate(self, expression):
            return True if expression.startswith("typeof") else None

    with pytest.raises(ValueError, match="Missing starting value for state.selection"):
        asyncio.run(check_probe(None, Realm(), {"before": "state.selection", "expr": "true",
                                               "controls": ["ArrowLeft", 2]}))


def test_pointer_action_in_controls_keeps_the_original_coordinates():
    plan = '<probes>[{"name":"tile","controls":["click",160,288],"expr":"state.selected"}]</probes>'
    assert plan_probes(GameAgent, plan) == [{"name": "tile", "click": [160, 288], "expr": "state.selected"}]
    assert "input_error" in plan_probes(GameAgent, plan.replace("160", "800"))[0]
    nested = plan.replace("160,288", "[160,288]")
    assert plan_probes(GameAgent, nested) == plan_probes(GameAgent, plan)
    assert "input_error" in plan_probes(GameAgent, nested.replace("288", "600"))[0]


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


def test_p800_camera_guidance_is_selective():
    from p800 import game_reference
    guide = (machine_root() / "P800.md").read_text()
    for request in ("first-person corridor", "scrolling hills", "3D race", "camera turns"):
        assert "framebuffer persists" in game_reference(guide, request)
    assert "framebuffer persists" not in game_reference(guide, "match the cards")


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
       "wait_until":"state.phase === 'race'","expr":"state.phase === 'race'"},
      {"name":"accelerate","controls":["ArrowUp",10],"before":"state.speed",
       "wait_until":"state.phase === 'race'","expr":"state.speed > before"}
    ]</probes>"""
    _, start, accelerate = plan_probes(GameAgent, plan)
    assert start["wait_after_input"] == start["expr"] and "wait_until" not in start
    assert accelerate["wait_until"] == start["expr"]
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
            assert expr == start["expr"]
            events.append("wait")

    assert asyncio.run(check_probe(SimpleNamespace(keyboard=Keys()), Realm(), start))
    assert events == ["press", "release", "wait", "verify"]
    independent = plan.replace("state.phase === 'race'", "state.phase === 'ready'", 1)
    assert "wait_until" in plan_probes(GameAgent, independent)[1]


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
        dict(name="pilot_idle", prompt="gold pilot, standing idle, transparent background"),
        dict(name="pilot_run", prompt="running left, white background", from_image="pilot_idle"),
        dict(name="bg_sky", prompt="cloudy sky"),
        dict(name="floor", prompt="seamless sand texture"),
    ]
    for spec in specs:
        spec["size"] = (32, 32)
        describe_asset(spec, "pixel art", surface=spec["name"] == "floor")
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


@pytest.mark.parametrize("embedded", [False, True])
def test_export_binds_image_and_session(tmp_path, embedded):
    import base64
    from p800 import validate
    root = machine_root()
    sheet = tmp_path / "SHEET-0.png"
    Image.new("RGBA", (7, 3), "red").save(sheet)
    src = ("data:image/png;base64," + base64.b64encode(sheet.read_bytes()).decode()
           if embedded else "./SHEET-0.png")
    html = re.search(r"```html\n(.*?)\n```", (root / "P800.md").read_text(), re.S)[1]
    html = "\n".join(line for line in html.splitlines() if not line.startswith(
        ("<!-- jmr-", "tbSessionProgram(", "tbSessionProperty(ctx, 0,", "tbSessionProperty(ctx, 1,")))
    html = html.replace("function frame() {", f"""
var atlas=new Image();atlas.src="{src}";
var pixels=atlas.complete && atlas.naturalWidth===7 && atlas.naturalHeight===3;
var positions=new Float32Array(300);positions[275]=-1.25;
function frame() {{""")
    source = tmp_path / "LOOK.HTML"
    source.write_text(html)
    checks = [{"name":"image", "expr":"pixels && atlas.width===7 && atlas.height===3 && positions[275]===-1.25"}]
    assert not asyncio.run(validate(source,"LOOK",checks,root,[] if embedded else [sheet.name]))
    exported = (tmp_path / "for_storage/LOOK.HTML").read_text()
    assert 'tbSessionProgram("LOOK.HTM")' in exported
    assert embedded or 'atlas.src="jmr:spr:0"' in exported
    assert source.read_text() == html


def test_unknown_sheet_reports_source_line():
    from p800_runtime.tools.game_export import prepare_game
    with pytest.raises(ValueError, match="line 3.*unknown sheet wrong.png"):
        prepare_game('<script>\nvar a=new Image();\na.src="wrong.png";</script>',"LOOK",["SHEET-0.png"])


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
                      .replace("Touch the yellow pad. Enter restarts.",label))
    probes=[{"name":"layout","expr":"answer===51 && actor.isJump && result===300"}]
    assert not asyncio.run(validate(source,"PADDLE",probes,root))
    exported = (tmp_path/"for_storage/PADDLE.HTML").read_text()
    assert "Paddle Run|" in exported and label not in exported
