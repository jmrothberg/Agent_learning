"""Run with unittest in a temporary checkout. Never starts a client or browser."""
import ast
import asyncio
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

import studio_workflow as studio
import session_progress as progress


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.page = self.root / "fixture.html"
        self.page.write_text("first\nsecond\nthird")
        for p in (patch.object(studio, "STUDIO", self.page),
                  patch.object(studio, "STATE", self.root),
                  patch.object(progress, "CHECKPOINTS", self.root / "sessions"),
                  patch.dict(os.environ, {"STUDIO_TOOLS": "1"})):
            p.start()
            self.addCleanup(p.stop)
        self.agent = SimpleNamespace(_goal="3D motion", _snapshot_n=2, _session_assets={"art": self.page},
            _current_file=self.page.read_text(), out_path=self.page, trace_path=self.root / "trace",
            _messages=[{"role": "user", "content": "request", "images": [b"private"]}],
            _todos_items=[(False, "check motion")], _criteria="criteria", _probes=[{"name": "test"}],
            _token_cb_wrapper=None, _trace=Mock(), _prune_messages=Mock(),
            _stop_event=None, _next_image_bytes=None, model="DeepSeek", has_pending_user_input=lambda: False)

    def test_tool_opportunity_tracks_current_feedback(self):
        self.agent._current_file = ""
        self.agent._goal = "A bright 3D level with a right turn"
        self.agent._stream = AsyncMock(return_value="normal")
        def prefill():
            asyncio.run(studio.coder_turn(self.agent, "<html_file>", True, "build"))
            return self.agent._stream.call_args.kwargs["prefill"]
        self.assertEqual(prefill(), "<html_file>")
        self.agent._continuation_feedback = "Check the layout"
        self.assertEqual(prefill(), "")
        self.agent._current_file = "saved"
        self.agent._continuation_feedback = "Check movement"
        self.assertEqual(prefill(), "")
        self.agent._continuation_feedback = "Check movement without tests"
        self.assertEqual(prefill(), "<html_file>")
        self.assertEqual(self.agent._messages[0]["content"], "request")

    def test_reuse_only_matching_staged_media_in_new_project(self):
        from agent_assets import AssetGenerationMixin
        agent = AssetGenerationMixin()
        folder = self.root / "sample"
        folder.mkdir()
        agent.out_path = folder / "sample.html"
        agent.seed_file, agent._simulator_mode = None, False
        agent._trace = Mock()
        agent._session_looping = set()
        (folder / "sprite.png").write_bytes(b"unchanged")
        (folder / "music.ogg").write_bytes(b"audio")
        (folder / "outside.png").symlink_to(self.page)
        inventory = agent._project_media_inventory()
        self.assertIn("music.ogg", inventory)
        self.assertIn("sprite.png", inventory)
        self.assertNotIn("outside.png", inventory)
        selected = {}
        missing = agent._reuse_staged_media([{"name":"sprite"}, {"name":"new"}], ".png", selected)
        self.assertEqual(missing, [{"name":"new"}])
        self.assertEqual(selected, {"sprite": folder / "sprite.png"})
        self.assertEqual(agent._reuse_staged_media([{"name":"music","loop":True}], ".ogg", {}), [])
        self.assertIn("music", agent._session_looping)
        agent.out_path = self.page
        self.assertEqual(agent._project_media_inventory(), "")
        agent.out_path = folder / "sample.html"
        agent.out_path.touch()
        self.assertEqual(agent._project_media_inventory(), "")
        self.assertEqual(agent._staged_media, {})

    def test_visible_tool_calls_and_grouped_source_arguments(self):
        reads = """<think>Ignore <studio>{"tool":"read_source","line":99}</studio></think>
Check `draw()` first.
<tool_call><function=studio>
<parameter=tool>read_source</parameter>
<parameter=line>2</parameter></function></tool_call>
<tool_call>{"name":"read_source","arguments":{"find":"third"}}</tool_call>"""
        follow = AsyncMock(side_effect=[
            '<studio>{"tool":"read_source","argument":{"line":"1"}}</studio>',
            "finished",
        ])
        result = asyncio.run(studio.resolve(self.agent, self.page, {"read_source": "inspect"},
                                            reads, follow, Mock()))
        self.assertEqual(result, "finished")
        self.assertEqual(follow.await_count, 2)
        request, evidence, _ = follow.await_args_list[0].args
        self.assertNotIn("99", request)
        self.assertIn('"first": 2', evidence)
        self.assertIn('"matches": [3]', evidence)
        self.assertIn('"first": 1', follow.await_args.args[1])

    def test_registry_lookup_from_function_request(self):
        request = """analysis</think><tool_call>
        <function=studio>
        <parameter=tool>browser_ai_models</parameter>
        <parameter=key>example-MLC</parameter>
        </function></tool_call>"""
        follow = AsyncMock(return_value="finished")
        with patch.object(studio, "invoke", AsyncMock(return_value={"example": {}})) as invoke:
            asyncio.run(studio.resolve(self.agent, self.page, {"browser_ai_models": "list"},
                                       request, follow, Mock()))
        invoke.assert_awaited_once_with(self.page.parent, "browser_ai_models", {})
        self.assertIn("example", follow.await_args.args[1])

    def test_read_envelope_does_not_execute_examples_or_writes(self):
        read = '<tool_call>{"name":"read_source","arguments":{"line":2}}</tool_call>'
        for mixed in ("<think>" + read, read + "</think>finished", "<patch>" + read,
                      read + "<html_file>", read + " prose", "<html_file>" + read + "</html_file>",
                      read.replace("read_source", "configure_browser_ai")):
            follow = AsyncMock()
            result = asyncio.run(studio.resolve(self.agent, self.page, studio.choices(self.agent, self.page),
                                                mixed, follow, Mock()))
            follow.assert_not_awaited()
            self.assertEqual(result, mixed)

    def test_read_then_patch(self):
        request = '<studio>{"tool":"read_source","find":"second"}</studio>'
        self.agent._stream = AsyncMock(side_effect=[request, "focused reply"])
        answer = asyncio.run(studio.coder_turn(self.agent, "<patch>", False, "fix"))
        self.assertEqual(answer, "focused reply")
        self.assertIn('"matches": [2]', self.agent._messages[-1]["content"])
        self.assertEqual(self.agent._messages[0]["content"], "request")
        self.assertEqual(self.agent._stream.call_args.kwargs["stage"], "studio_direct")
        self.assertEqual(self.agent._snapshot_n, 2)

    def test_read_source_accepts_sole_argument_wrapper(self):
        request = '<studio>{"tool":"read_source","argument":{"find":"second"}}</studio>'
        self.agent._stream = AsyncMock(side_effect=[request, "finished"])
        answer = asyncio.run(studio.coder_turn(self.agent, "<patch>", False, "fix"))
        self.assertEqual(answer, "finished")
        self.assertIn('"matches": [2]', self.agent._messages[-1]["content"])

    def test_grouped_source_reads_only_follow_once(self):
        requests = ['<studio>{"tool":"read_source","find":"' + word + '"}</studio>'
                    for word in ("first", "third")]
        reply = "I'll inspect those sections first.\n\n" + "\n".join(requests)
        follow = AsyncMock(return_value="patch here")
        result = asyncio.run(studio.resolve(self.agent, self.page, studio.choices(self.agent, self.page),
                                            reply, follow, Mock()))
        self.assertEqual(result, "patch here")
        follow.assert_awaited_once()
        for index in (1, 3):
            self.assertIn(f'"matches": [{index}]', follow.await_args.args[1])
        diagnosed = "<diagnose>Check `draw()`.</diagnose>" + reply
        self.assertEqual(studio._source_queries(diagnosed), studio._source_queries(reply))
        for mixed in (diagnosed + "<patch>", reply + "\n<patch>", "<html_file>" + reply, reply * 2,
                      reply.replace("read_source", "render_ltx", 1)):
            self.assertEqual(studio._source_queries(mixed), [])

    def test_model_tool_evidence(self):
        request = '<studio>{"tool":"playproof_frames","steps":"key Enter"}</studio>'
        self.agent._stream = AsyncMock(side_effect=[request, "reviewed"])
        async def fake(work, name, args):
            self.assertEqual(name, "playproof_frames")
            self.assertEqual((work / args["html"]).read_text(), self.agent._current_file)
            image = work / "evidence/motion-01/motion.png"
            image.parent.mkdir(parents=True)
            image.write_bytes(b"fake")
            return {"images": [str(image)], "notes": "observation"}
        with patch.object(studio, "invoke", side_effect=fake), patch.object(studio, "_media"):
            asyncio.run(studio.coder_turn(self.agent, "", False, "fix"))
        self.assertEqual(self.agent._next_image_bytes, b"fake")
        data = json.loads(Path(self.agent._studio_evidence).read_text())
        self.assertTrue(Path(data["images"][0]).exists())

    def test_stages_webgl_dependencies_without_sibling_projects(self):
        (self.root / "browser-libs").mkdir()
        runtime = self.root / "browser-libs/three-game-r160.min.js"
        runtime.write_text("runtime")
        assets = self.root / "fixture_assets"
        assets.mkdir()
        (assets / "fixture-textures.js").write_text("textures")
        (assets / "other-textures.js").write_text("sibling")
        stage = self.root / "staged"
        stage.mkdir()
        studio._media(self.agent, stage)
        self.assertEqual((stage / "browser-libs" / runtime.name).read_text(), "runtime")
        self.assertEqual((stage / "fixture_assets/fixture-textures.js").read_text(), "textures")
        self.assertFalse((stage / "fixture_assets/other-textures.js").exists())
        runtime.unlink()
        runtime.symlink_to(self.page)
        other = self.root / "second"
        other.mkdir()
        studio._media(self.agent, other)
        self.assertFalse((other / "browser-libs" / runtime.name).exists())

    def test_rig_and_scene(self):
        async def fake(work, name, args):
            if name == "three_live_scene":
                self.assertEqual((work / args["scene"]).read_text(), "fixture")
                return {"validation": "{}"}
            folder = work / "rig-xyz"
            folder.mkdir()
            outputs = []
            for item in ("rig.obone", "sheet.png", "sheet.json"):
                path = folder / item
                path.write_text('{"image":"sheet.png"}')
                outputs.append(str(path))
            return {"project": outputs[0], "atlas": outputs[1:]}
        with patch.object(studio, "invoke", side_effect=fake), patch.object(studio, "_media", return_value=self.root):
            result, _ = asyncio.run(studio.run_tool(self.agent, self.page, "openbone_rig", {"recipe": {}}))
            self.assertEqual(json.loads((self.root / result["atlas"][1]).read_text())["image"], result["atlas"][0])
            result, _ = asyncio.run(studio.run_tool(self.agent, self.page, "three_live_scene", {"scene":"fixture"}))
            self.assertEqual(result["validation"], "{}")

    def test_mlx_media_tools_only_for_web_media(self):
        self.agent._goal = "Use SenseNova for a keyframe and LTX for the cutscene."
        with patch.object(studio, "media_choices", return_value=studio.MEDIA_TOOLS):
            self.assertTrue(studio.MEDIA_TOOLS.keys() <= studio.choices(self.agent, self.page).keys())
            self.assertFalse(studio.MEDIA_TOOLS.keys() & studio.choices(self.agent, self.page, board=True).keys())
            self.agent._simulator_mode = True
            self.assertFalse(studio.MEDIA_TOOLS.keys() & studio.choices(self.agent, self.page).keys())

    def test_mlx_media_paths(self):
        self.agent._session_videos = {}

        async def fake(work, name, args):
            if name == "render_ltx":
                self.assertEqual((work / args["image"]).read_bytes(), b"png")
            output = work / args["output"]
            output.write_bytes(output.suffix[1:].encode())
            return str(output)

        with patch.object(studio, "invoke", side_effect=fake):
            for name, filename, extra in [
                    ("render_sensenova", "scene.png", {}),
                    ("render_ltx", "movie.mp4", {"image": "scene.png"})]:
                args = {"prompt": "test", "output": filename, **extra}
                result, _ = asyncio.run(studio.run_tool(self.agent, self.page, name, args))
                self.assertTrue((self.root / result["file"]).is_file())
                for bad in (filename, "../" + filename):
                    with self.assertRaises(ValueError):
                        asyncio.run(studio.run_tool(self.agent, self.page, name, dict(args, output=bad)))
            self.assertIn("scene", self.agent._session_assets)
            self.assertIn("movie", self.agent._session_videos)

    def test_bounds(self):
        self.assertEqual(set(studio.choices(self.agent, self.page)),
                         {"read_source", *studio.TOOLS} - {"openbone_rig"})
        self.assertEqual(set(studio.choices(self.agent, self.page, extra="articulated joints")),
                         {"read_source", *studio.TOOLS})
        self.assertEqual(set(studio.choices(self.agent, self.page, board=True)),
                         {"read_source", "playproof_frames", "gamelab_profile"})
        for note in ("no live testing", "skip checks", "don't run tests"):
            self.assertEqual(set(studio.choices(self.agent, self.page, extra=note)), {"read_source"})
        request = '<studio>{"tool":"render_video"}</studio>'
        follow = AsyncMock(return_value="normal")
        with patch.object(studio, "run_tool") as run:
            asyncio.run(studio.resolve(self.agent, self.page, studio.choices(self.agent, self.page),
                                       request, follow, Mock()))
            run.assert_not_called()
        self.assertIn("Unverified", follow.call_args.args[1])

    def test_no_duplicate_retry_or_tool(self):
        self.agent._stream = AsyncMock(return_value="")
        self.agent._last_stream_tokens = 123
        self.assertEqual(asyncio.run(studio.coder_turn(self.agent, "", False, "fix")), "")
        self.assertEqual(self.agent._stream.call_count, 1)
        request = '<studio>{"tool":"gamelab_profile"}</studio>'
        follow = AsyncMock(side_effect=[request, "normal"])
        with patch.object(studio, "run_tool", return_value=({}, None)) as run:
            asyncio.run(studio.resolve(self.agent, self.page, studio.choices(self.agent, self.page),
                                       request, follow, Mock()))
            run.assert_called_once()

    def test_coder_reads_document_beyond_preview(self):
        rules = self.root / "rules.md"
        rules.write_text("Initial heading\n" + "instructions\n" * 700 + "Finish with a trumpet.")
        self.agent._document_paths = {"rules.md": str(rules)}
        calls = []
        async def stream(*args, **kwargs):
            calls.append(self.agent._messages[-1]["content"])
            if len(calls) == 1:
                return '<studio>{"tool":"read_reference","file":"attached/rules.md","find":"trumpet"}</studio>'
            return "ready"
        self.agent._stream = stream
        answer = asyncio.run(studio.coder_turn(self.agent, "", False, "first_build"))
        self.assertEqual(answer, "ready")
        self.assertIn("Initial heading", calls[0])
        self.assertNotIn("trumpet", calls[0])
        self.assertIn("Finish with a trumpet.", calls[1])
        self.assertNotIn(str(self.root), calls[0])
        with self.assertRaises(ValueError):
            asyncio.run(studio.run_tool(self.agent, self.page, "read_reference", {"file":"../rules.md"}))

    def test_checkpoint(self):
        self.agent._document_paths = {"fixture.html": str(self.page)}
        self.agent._required_browser_runtime = "./browser-libs/three-game-r160.min.js"
        feedback = [{"status": "queued", "text": "remaining request"}]
        key = progress.save(self.agent, "testing", feedback, report="observation")
        with self.assertRaisesRegex(ValueError, "active"):
            progress.verify(progress.load(key))
        progress.save(self.agent, "stopped", feedback, active=False)
        data = progress.load()
        self.assertIn("observation", progress.describe(data))
        self.assertNotIn("images", data["messages"][0])
        other = SimpleNamespace(out_path=self.page)
        self.assertIn("remaining request", progress.restore(other, data))
        self.assertEqual(other._document_paths, self.agent._document_paths)
        self.assertEqual(other._required_browser_runtime, self.agent._required_browser_runtime)
        self.assertEqual(other._probes, self.agent._probes)
        self.assertEqual(other._current_file, self.agent._current_file)
        with self.assertRaisesRegex(ValueError, "active"):
            progress.verify(data)
        progress.release(other)
        self.page.write_text("changed")
        with self.assertRaisesRegex(ValueError, "changed"):
            progress.restore(other, data)
        with self.assertRaises(ValueError):
            progress.load("../unsafe")

    def test_chat_wiring(self):
        module = ast.parse((Path(__file__).resolve().parents[1] / "chat.py").read_text())
        methods = {node.name: ast.unparse(node) for node in ast.walk(module) if isinstance(node, ast.AsyncFunctionDef)}
        self.assertIn("restore(self.agent, checkpoint)", methods["_start_session"])
        self.assertNotIn("checkpoint", methods["_cmd_retry"])
        self.assertIn("_save_progress", methods["_consume_events"])
