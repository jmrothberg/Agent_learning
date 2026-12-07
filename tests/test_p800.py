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

    class Backend:
        info = SimpleNamespace(name="ollama", model="fixture")

        async def stream_chat(self, messages, **kwargs):
            calls.append(messages)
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


def test_p800_ordinary_packed_array_above_record_limit(tmp_path):
    from p800 import validate

    root = machine_root()
    starter = re.search(r"```html\n(.*?)\n```", (root / "P800.md").read_text(), re.S)[1]
    source = tmp_path / "PADDLE.HTML"
    source.write_text(starter.replace("var ctx", "var tiles = new Uint8Array(400); tiles[399]=7;\nvar ctx", 1))
    warnings = asyncio.run(validate(source, "PADDLE", [{"name":"map", "expr":"tiles[399]===7 && tiles[32]===0"}], root))
    assert not any("Failed game probe map" in str(note) for note in warnings), warnings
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
    asyncio.run(playtest(preview, probes, "PADDLE", ready, warnings))
    assert warnings == []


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

    probe = {"controls": ["ArrowLeft", 5], "wait_frames": 2, "expr": "true"}
    assert asyncio.run(check_probe(SimpleNamespace(keyboard=Keys()), Realm(), probe))
    assert events == [("down", "ArrowLeft"), ("frames", 5), ("up", "ArrowLeft"), ("frames", 2)]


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
