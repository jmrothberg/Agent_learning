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

    def generate(specs, directory):
        directory.mkdir()
        pose = directory / "ship_idle.png"
        Image.new("RGB", (4, 4), "red").save(pose)
        return {specs[0]["name"]: pose}

    monkeypatch.setattr("p800.generate_assets", generate)
    probes = [
        {"name": "input", "expr": "p800.moveRight"},
        {"name": "tile", "expr": "tile() === 7"},
        {"name": "clock", "expr": "initialTime === 0 && Date.now() > initialTime"},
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
                "<html_file>" + html.replace("ctx.fillRect(0, 22, 800, 578)", "ctx.createRadialGradient(0,0,0,0,0,8)") + "</html_file>",
                "<patch>\n<<<<<<< SEARCH\n"
                + next(line for line in html.splitlines() if "ctx.fillRect(0, 22" in line).replace(
                    "ctx.fillRect(0, 22, 800, 578)", "ctx.createRadialGradient(0,0,0,0,0,8)"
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
        return [ev async for ev in agent.run_with_restarts("Paddle game")]

    events = asyncio.run(run())
    checks = [ev for ev in events if ev.kind == "test"]
    assert [e.data["ok"] for e in checks] == [False, True], [e.text for e in events]
    assert "createRadialGradient" in calls[2][1]["content"]
    assert "PADDLE-0.png" in calls[1][1]["content"]
    assert len(calls) == 3
    assert any("holding left" in note for note in checks[-1].data["soft_warnings"])
    assert "<probes>" in calls[0][0]["content"]
    assert "<!DOCTYPE html>" in calls[1][0]["content"]
    assert "<!DOCTYPE html>" not in calls[2][0]["content"]
    assert "<<<<<<< SEARCH" in calls[2][1]["content"]
    for messages in calls:
        assert "Math.cos" in messages[0]["content"]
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
        "<plan>Play with arrows</plan><probes>[]</probes>",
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
    action = {"name":"tile", "click":[220,215], "before":"state.buildings.length",
              "expr":"state.buildings.length > before"}
    assert plan_probes(GameAgent, "<probes>" + json.dumps([action]) + "</probes>") == [action]
