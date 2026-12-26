"""/quick: the studio's calls on the loaded engine, the page it leaves, and feedback afterwards. No weights, no browser."""

from __future__ import annotations

import asyncio
import io
import json
import sys
import threading
import time
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "harness")]

import backend  # noqa: E402
import fast_qwen  # noqa: E402
import quick_build  # noqa: E402
from memory import GameMemory  # noqa: E402
from agent import GameAgent  # noqa: E402

GAME = """// Game: a cat catches fish
// Things: cat = S.player
function init() { title('Cat & Fish', 'Arrows'); add('player', 'cat', 200, 400); }
function update() { move(S.player, 4); if (a <b) text('</script>', 1, 1); }"""


class Brain:
    """brain_fast.Brain without a model."""
    def __init__(self, s, words, temperature=0.0):
        self.s, self.said, self.started = s, [], False

    def start(self, prompt, head=""):
        self.said.append(("start", prompt, self.s.loose, self.s.top_k, self.s.presence))
        self.started = True
        return [head]

    def memorise(self, text):
        self.said.append(("memorise", text))

    def unhand(self, n):
        self.said.append(("unhand", n))

    def more(self):
        return ["a", "b"]


def _writer(monkeypatch):
    module = types.ModuleType("brain_fast")
    module.Brain = Brain
    monkeypatch.setitem(sys.modules, "brain_fast", module)
    s = types.SimpleNamespace(loose=None, e=types.SimpleNamespace(reader=None), d=None, cand=1, pre={1: 1}, top_k=20, presence=1.5)
    s.loosen = lambda word: setattr(s, "loose", "loose")
    return fast_qwen.Writer(s, types.SimpleNamespace(bytes=None), {1}, 2), s


def test_studio_calls_leave_the_chat_settings_alone(monkeypatch):
    w, s = _writer(monkeypatch)
    w.studio("memorise", ["sheet"])
    w.studio("memorise", ["sheet"])                                   # known already
    assert w.loose is None                                            # what every chat answer starts from
    assert w.studio("start", ["make pong", "// Game:"]) == ["// Game:"]
    assert w.studio("more", [], back=1) == ["a", "b"]
    assert w.brain.said == [("memorise", "sheet"), ("start", "make pong", "loose", 0, 0.0), ("unhand", 1)]
    assert w.studio("end", []) is None and not w.brain.started and w.texts == []
    with pytest.raises(ValueError):
        w.studio("fork", [])


def test_serve_answers_both_kinds(monkeypatch):
    class Writer:
        w = types.SimpleNamespace(encode=lambda text: [1])
        studio = staticmethod(lambda name, args, back: {"rewind": None, "more": ["x", None]}[name])

        def write(self, ids, tell, halt, max_tokens):
            return {"done": "stop", "n": 0, "p": 1, "cached": 0}

    out, left = io.StringIO(), []
    lines = [json.dumps(m) for m in ({"id": 1, "studio": ["more", [], 0]}, {"id": 2, "studio": ["nonsense", [], 0]},
                                     {"id": 3, "studio": ["rewind", [2], 1]}, {"id": 4, "prompt": "a", "max_tokens": 5})]
    threading.Thread(target=fast_qwen.serve, args=(Writer, lines, out, left.append), daemon=True).start()
    until = time.monotonic() + 5
    while '"done"' not in out.getvalue() and time.monotonic() < until:
        time.sleep(0.01)
    got = [json.loads(x) for x in out.getvalue().splitlines()][1:]
    assert got[0] == {"id": 1, "r": ["x", None]} and "KeyError" in got[1]["error"]
    assert got[2] == {"id": 3, "r": None} and got[3]["done"] == "stop"


def test_studio_over_the_pipe():
    child = (
        "import json, sys\nprint(json.dumps({'ready': True}), flush=True)\n"
        "for line in sys.stdin:\n    m = json.loads(line); name, args, back = m['studio']\n"
        "    print(json.dumps({'id': m['id'], 'r': [name, args, back]} if name != 'bad' else {'id': m['id'], 'error': 'no'}), flush=True)\n"
    )
    f = fast_qwen.FastQwen("m", Path("e"), Path("d"), command=[sys.executable, "-c", child])
    try:
        assert f.studio("push", ["\u2665\n"], 3) == ["push", ["\u2665\n"], 3]
        with pytest.raises(RuntimeError):
            f.studio("bad")
        assert f.studio("more") == ["more", [], 0]
    finally:
        f.close()


@pytest.fixture
def made(tmp_path, monkeypatch):
    """A session of /quick with a finished studio run. Yields (agent, events, prompts of the model)."""
    engine = tmp_path / "engine/fast"
    engine.mkdir(parents=True)
    for name, text in (("live.py", ""), ("repair.py", ""), ("brain_fast.py", ""), ("kit.js", "var TEST = !!navigator.webdriver; KITBODY"),
                       ("CHEATSHEET.md", "This library is in the page.\n\nadd('ufos','ufo',{}) is a list -- so\n\nTwo shapes of an answer; A\nfunction init() {}")):
        (engine / name).write_text(text)
    folder = tmp_path / "model"
    folder.mkdir()
    (folder / fast_qwen.MARKER).write_text(json.dumps({"engine": str(engine)}))
    model = fast_qwen.FastQwen.__new__(fast_qwen.FastQwen)
    model.model, model.closed, model.dropped = str(folder), False, False
    model.p = types.SimpleNamespace(poll=lambda: None)
    monkeypatch.setattr(backend.MLXBackend, "_loaded_vlm_model", model)
    result = {"passed": True, "fails": []}
    monkeypatch.setattr(quick_build, "write", lambda request, m, stopped: dict(
        code=GAME, result=result, numbers={"tokens": 70}, story=[(1.0, "written")], seconds=7.0, asked=request))
    prompts = []

    class Backend:
        info = types.SimpleNamespace(name="mlx", model="fixture", endpoint="in-process", source="test", context_length=None)

        async def is_vlm(self):
            return False

        async def stream_chat(self, messages, **kwargs):
            from ollama_io import StreamResult
            prompts.append("\n".join(str(m["content"]) for m in messages))
            return StreamResult("<patch>\n<<<<<<< SEARCH\nmove(S.player, 4)\n=======\nmove(S.player, 9)\n>>>>>>> REPLACE\n</patch>", 1, 0.1, False)

    class Browser:
        shown = []

        async def load_and_test(self, path, **kwargs):
            self.shown.append((path, kwargs))
            return {"ok": True, "title": "t", "canvas": None, "body_chars": 0, "body_sample": "", "errors": [], "warnings": [], "soft_warnings": [], "page_errors": [], "console_errors": [], "probes": [], "logs": []}

    agent = GameAgent(model="fixture", backend=Backend(), out_path=tmp_path / "CAT/CAT.html", max_iters=1)
    agent.browser = Browser()
    yield types.SimpleNamespace(agent=agent, prompts=prompts, result=result, folder=tmp_path / "CAT")
    model.closed = True


def _events(source, until=""):
    async def go():
        out = []
        async for e in source:
            out.append(e)
            if e.kind == until:
                break
        return out
    return asyncio.run(asyncio.wait_for(go(), 60))


def test_first_version_then_feedback(made):
    a = made.agent
    said = _events(quick_build.first_version(a, "A cat catches fish."))
    assert [e.kind for e in said if e.kind not in ("activity", "info")] == ["phase", "code", "test", "done"]
    html = (made.folder / "CAT.html").read_text()
    assert html == a._current_file and (made.folder / "CAT.best.html").read_text() == html
    assert "move(S.player, 4); if (a <b) text('<\\/script>', 1, 1);" in html and "<title>Cat &amp; Fish</title>" in html
    note = html.split("<!--")[1].split("-->")[0]
    assert "add('ufos'" in note and "--" not in note and "Two shapes" not in note
    kit = (made.folder / "browser-libs" / quick_build.KIT).read_text()
    assert "TEST = false" in kit and "KITBODY" not in html and "'state'" in kit
    assert a._goal == "A cat catches fish." and a._messages[1]["content"] == "A cat catches fish."

    said = _events(a.run("The cat should be faster.", continuation=True), until="code")
    assert "move(S.player, 9)" in (made.folder / "CAT.html").read_text()
    assert "The cat should be faster." in made.prompts[0] and "add('ufos'" in made.prompts[0] and "KITBODY" not in made.prompts[0]


def test_a_quick_game_is_no_template_for_later_games(tmp_path):
    memory = GameMemory(tmp_path / "memory")
    for name, body in (("quick", f'<script src="./browser-libs/{quick_build.KIT}"></script>'), ("plain", "<script>let a</script>")):
        page = tmp_path / f"{name}.html"
        page.write_text(body)
        assert memory.record_outcome(name, "a cat game", "m", 1, True, page, "ok") is not None
        assert bool(list(tmp_path.rglob(f"won_{name}.html"))) == (name == "plain")


def test_no_game_or_no_fast_engine_ends_with_an_error(made, monkeypatch):
    made.result["fails"] = [{"rule": "The code must load and define init() and update().", "saw": "init is not defined"}]
    assert _events(quick_build.first_version(made.agent, "x"))[-1].kind == "error"
    backend.MLXBackend._loaded_vlm_model.p.poll = lambda: 1
    assert "stopped" in _events(quick_build.first_version(made.agent, "x"))[-1].text
    monkeypatch.setattr(backend.MLXBackend, "_loaded_vlm_model", object())
    last = _events(quick_build.first_version(made.agent, "x"))[-1]
    assert last.kind == "error" and "/new" in last.text and not (made.folder / "CAT.html").exists()


def test_slash_quick_marks_only_its_own_session():
    import chat
    app = chat.CodingBoxApp.__new__(chat.CodingBoxApp)
    app._log = app._log_info = app._log_error = lambda *a: said.append(str(a[0]))
    app._p800_workflow = lambda: False
    app._next_seed, app.agent, app._session_done, said, asked = None, None, True, [], []

    async def new_session(goal):
        asked.append(goal)
        app.agent, app._session_done = types.SimpleNamespace(), False

    app._new_session = new_session
    asyncio.run(app._handle_slash("/quick"))
    assert not asked and "/quick" in said[-1]
    asyncio.run(app._handle_slash("/quick A cat catches fish. Three lives!"))
    assert asked == ["A cat catches fish. Three lives!"] and app.agent.quick is True
    asyncio.run(app._handle_slash("/quick another"))
    assert len(asked) == 1 and "running" in said[-1]
