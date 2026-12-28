"""fast_engine.json folders: marker, plumbing, cancel, fallback. No Metal, no weights.

A small child process stands in for the engine and speaks the real pipe protocol;
fake `mlx_vlm` modules stand in for the standard path. Real output of the engine is
checked on the Mac by running the model, not here.
"""

from __future__ import annotations

import asyncio
import io
import json
import sys
import time
import types
from pathlib import Path

from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "harness")]

import backend  # noqa: E402
import fast_qwen  # noqa: E402

NAME = "Qwen4-35B-A3B-Games-4bit"
PAD = "<|vision_start|><|image_pad|><|vision_end|>"
CHILD = r'''
import json, sys, threading, queue
q, stopped = queue.Queue(), set()
def tell(**m): print(json.dumps(m), flush=True)
def listen():
    for line in sys.stdin:
        m = json.loads(line)
        stopped.add(m["stop"]) if "stop" in m else q.put(m)
    import os; os._exit(0)
threading.Thread(target=listen, daemon=True).start()
if "noload" in sys.argv: tell(error="ValueError: weights do not fit"); sys.exit()
tell(ready=True)
import time
while True:
    m = q.get(); i, n = m["id"], 0; words = ["Hi ", "\U0001f3ae", " <think>", "caf\u00e9", " end"]
    tell(id=i, read=100, of=120)
    if "echo" in m["prompt"]: words = [json.dumps({k: v for k, v in m.items() if k not in ("id", "prompt")}, sort_keys=True)]
    if m.get("images"):
        files = [open(p, "rb").read().decode() for p in m["images"]]
        if "broken" in files: tell(id=i, note="answering without a picture: bad file"); files.remove("broken")
        words = ["saw " + "+".join(files) + " in " + m["prompt"]]
        if "die" in m["prompt"]: words = ["Hi ", "there", "x"]
    if "long" in m["prompt"]: words = ["w%d " % k for k in range(100000)]
    why = "stop"
    for w in words:
        if i in stopped: why = "cancel"; break
        n += 1; tell(id=i, text=[[w, n]], p=120, cached=64)
        if "die" in m["prompt"] and n == 2: print("[metal] out of memory", file=sys.stderr, flush=True); sys.exit(3)
        if "long" in m["prompt"]: time.sleep(.002)
    tell(id=i, done=why, n=n, p=120, cached=64)
'''


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A marked model folder, a fake engine and a fake mlx_vlm. Yields what they saw."""
    folder = tmp_path / NAME
    folder.mkdir()
    engine = tmp_path / "engine"
    engine.mkdir()
    (engine / "brain_fast.py").write_text("")
    (engine / "config.json").write_text("{}")
    (folder / "config.json").write_text('{"model_type": "qwen4_moe"}')
    (folder / "model.safetensors").write_text("")
    (folder / fast_qwen.MARKER).write_text(json.dumps({"engine": str(engine), "drafters": ["/nowhere", str(engine)]}))
    child = tmp_path / "child.py"
    child.write_text(CHILD)
    seen = types.SimpleNamespace(folder=folder, loads=[], standard=[], images=[], args=[], engines=[])

    def template(processor, config, messages, num_images=0, **kwargs):
        seen.images.append(num_images)
        flat = lambda c: c if isinstance(c, str) else "".join(p.get("text") or PAD for p in c)
        return "|".join(flat(m["content"]) for m in messages) + "|" + str(kwargs.get("reasoning_effort")) + ">"

    def stream_generate(model, processor, prompt, image=None, **kwargs):
        seen.standard.append((prompt, image, kwargs))
        for n, w in enumerate(["st", "andard"], 1):
            yield types.SimpleNamespace(text=w, prompt_tokens=7, generation_tokens=n)

    def load(path, adapter_path=None):
        seen.loads.append(path)
        return object(), object()

    top = types.ModuleType("mlx_vlm")
    top.load, top.stream_generate = load, stream_generate
    utils = types.ModuleType("mlx_vlm.utils")
    utils.load_config = lambda path: {"model_type": "qwen4_moe"}
    prompts = types.ModuleType("mlx_vlm.prompt_utils")
    prompts.apply_chat_template = template
    for m in (top, utils, prompts):
        monkeypatch.setitem(sys.modules, m.__name__, m)
    monkeypatch.setattr(fast_qwen, "_template_parts", lambda model: (object(), {}))
    real = fast_qwen.FastQwen

    class Fake(real):
        def __init__(self, model, engine, drafter, accept="exact", vision=""):
            seen.vision = vision
            super().__init__(model, engine, drafter, accept, vision, command=[sys.executable, str(child), *seen.args])
            seen.engines.append(self)

    monkeypatch.setattr(fast_qwen, "FastQwen", Fake)
    for name in ("MLX_ADAPTER", "FAST_QWEN", "MLX_MAX_TOKENS", "REASONING_EFFORT", "QWEN_REASONING_EFFORT", "QWEN_ENABLE_THINKING"):
        monkeypatch.delenv(name, raising=False)
    fast_qwen._off.clear()
    backend.MLXBackend.release_weights()
    yield seen
    backend.MLXBackend.release_weights()
    fast_qwen._off.clear()


def _chat(seen, text, **kwargs):
    b = backend.MLXBackend(backend.BackendInfo(name="mlx", model=str(seen.folder), source="test", endpoint="in-process"))
    messages = kwargs.pop("messages", [{"role": "user", "content": text}])
    return asyncio.run(b.stream_chat(messages, **kwargs))


def test_ordinary_folders_never_reach_the_engine(world):
    (world.folder / fast_qwen.MARKER).unlink()
    assert fast_qwen.marker(str(world.folder)) is None
    assert fast_qwen.marker("qwen3.6:27b") is None and fast_qwen.marker(None) is None
    assert fast_qwen.no_vision(str(world.folder)) is False
    out = _chat(world, "hi", messages=[{"role": "user", "content": "hi", "images": [b"png"]}])
    assert out.text == "standard" and not world.engines
    assert world.images == [1] and world.standard[0][1].endswith(".png")
    assert out.cached_prompt_tokens is None


def test_marked_folder_streams_text_counts_and_progress(world):
    steps, pieces = [], []
    out = _chat(world, "hi", on_token=pieces.append, on_progress=lambda *a: steps.append(a))
    assert out.text == "Hi 🎮 <think>café end" == "".join(pieces)
    assert (out.tokens, out.completion_tokens, out.prompt_tokens, out.cached_prompt_tokens) == (5, 5, 120, 64)
    assert not out.stalled and not out.crashed
    assert ("mlx_load", 0, 1) in steps and ("mlx_load", 1, 1) in steps and ("prompt_eval", 100, 120) in steps
    assert not world.loads and not world.standard
    _chat(world, "again")
    assert len(world.engines) == 1  # the loaded engine is kept between turns


def test_sampling_options_and_limits_reach_the_engine(world):
    given = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5,
             "repetition_penalty": 1.0, "max_tokens": 77, "num_ctx": 9}
    sent = json.loads(_chat(world, "echo", options=given).text)
    assert sent == {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5, "max_tokens": 77}


def test_images_are_dropped_and_not_advertised(world, monkeypatch, capsys):
    b = backend.MLXBackend(backend.BackendInfo(name="mlx", model=str(world.folder), source="t", endpoint="e"))
    assert asyncio.run(b.is_vlm()) is False
    out = _chat(world, "x", messages=[{"role": "user", "content": "x", "images": [b"png"]}])
    assert out.text.startswith("Hi") and world.images == [0]
    assert "1 image(s) not sent" in capsys.readouterr().err
    other = world.folder.parent / "Qwen3.6-27B-mxfp8"
    monkeypatch.setattr(backend, "list_mlx_inventory", lambda: ([str(world.folder), str(other)], None))
    assert backend.discover_local_vlm() == str(other)


def test_assistant_prefill_keeps_the_harness_rules(world):
    messages = [{"role": "user", "content": "die"}, {"role": "assistant", "content": "<patch>"}]
    _chat(world, "", messages=messages)
    assert world.standard[0][0].startswith("die|") and "<patch>Hi 🎮" in world.standard[0][0]


def test_cancel_stops_the_child_and_the_next_turn_works(world):
    async def run():
        b = backend.MLXBackend(backend.BackendInfo(name="mlx", model=str(world.folder), source="t", endpoint="e"))
        stop, n = asyncio.Event(), []

        def token(piece):
            n.append(piece)
            if len(n) == 20:
                stop.set()
        first = await b.stream_chat([{"role": "user", "content": "long"}], on_token=token, cancel_event=stop)
        return first, await b.stream_chat([{"role": "user", "content": "hi"}])
    t = time.monotonic()
    first, second = asyncio.run(run())
    assert first.stalled and not first.crashed and 20 <= first.tokens < 5000
    assert second.text.startswith("Hi") and len(world.engines) == 1 and time.monotonic() - t < 20
    assert not world.loads


def test_engine_that_does_not_load_falls_back(world, capsys):
    world.args.append("noload")
    out = _chat(world, "hi")
    assert out.text == "standard" and not out.crashed and world.loads == [str(world.folder)]
    assert "weights do not fit" in capsys.readouterr().err
    _chat(world, "hi")
    assert world.loads == [str(world.folder)]  # not tried again, not loaded twice


def test_missing_engine_folder_falls_back(world):
    (world.folder / fast_qwen.MARKER).write_text('{"engine": "/nowhere", "drafters": []}')
    assert _chat(world, "hi").text == "standard"
    assert asyncio.run(backend.MLXBackend(backend.BackendInfo(
        name="mlx", model=str(world.folder), source="t", endpoint="e")).is_vlm()) is False


def test_engine_that_dies_in_the_middle_is_continued(world, capsys):
    out = _chat(world, "die", options={"max_tokens": 50})
    assert out.text == "Hi 🎮standard" and not out.crashed
    prompt, image, kwargs = world.standard[0]
    assert prompt.endswith("Hi 🎮") and image is None and kwargs["max_tokens"] == 48
    assert out.completion_tokens == 4 and world.engines[0].p.poll() is not None
    assert "failed after 2 tokens" in capsys.readouterr().err


def test_release_weights_ends_the_child(world):
    _chat(world, "hi")
    child = world.engines[0].p
    assert child.poll() is None
    assert backend.MLXBackend.release_weights(wait_for_metal=True) == str(world.folder)
    assert child.poll() is not None


def test_switch_and_adapter_use_the_standard_path(world, monkeypatch):
    monkeypatch.setenv("FAST_QWEN", "0")
    assert _chat(world, "hi").text == "standard"
    backend.MLXBackend.release_weights()
    monkeypatch.delenv("FAST_QWEN")
    monkeypatch.setenv("MLX_ADAPTER", "/some/lora")
    assert _chat(world, "hi").text == "standard" and not world.engines


def test_serve_reports_errors_and_goes_on():
    class Writer:
        w = types.SimpleNamespace(encode=lambda text: [1, 2])

        def write(self, ids, tell, halt, max_tokens):
            if max_tokens == 0:
                raise ValueError("bad request")
            tell(text=[("é", 1)], p=2, cached=0)
            return {"done": "stop", "n": 1, "p": 2, "cached": 0}

    out, left = io.StringIO(), []
    lines = [json.dumps({"id": 1, "prompt": "a", "max_tokens": 0}), json.dumps({"id": 2, "prompt": "a", "max_tokens": 5})]
    import threading
    threading.Thread(target=fast_qwen.serve, args=(Writer, lines, out, left.append), daemon=True).start()
    until = time.monotonic() + 5
    while '"done"' not in out.getvalue() and time.monotonic() < until:
        time.sleep(0.01)
    got = [json.loads(x) for x in out.getvalue().splitlines()]
    assert got[0] == {"ready": True} and got[1] == {"id": 1, "error": "ValueError: bad request"}
    assert got[2]["text"] == [["é", 1]] and got[3]["done"] == "stop" and left == [0]


def test_marked_folder_never_goes_to_omlx(world, tmp_path, monkeypatch):
    """Picked by path or by the bare name that oMLX lists, it stays in-process with its full path."""
    import chat
    home = tmp_path / "home"
    (home / "MLX_Models").mkdir(parents=True)
    (home / "MLX_Models" / NAME).symlink_to(world.folder)
    monkeypatch.setattr(Path, "home", lambda: home)
    app = chat.CodingBoxApp.__new__(chat.CodingBoxApp)
    app._mlx_via_server, app._mlx_force_inprocess = True, False
    for name in (str(world.folder), NAME):
        assert app._mlx_uses_omlx(name) is False
        assert Path(app._normalize_mlx_model_name(name)).samefile(world.folder)
    # An explicit path or hosted model ID must never be redirected by basename.
    assert fast_qwen.folder(str(tmp_path / "other" / NAME)) is None
    assert fast_qwen.folder("organization/" + NAME) is None
    assert app._mlx_uses_omlx("Qwen4-35B-A3B-oQ8e-mtp") is True
    assert fast_qwen.folder("") is None and fast_qwen.folder("Qwen4-35B-A3B-oQ8e-mtp") is None


def test_marker_sets_sampling_for_its_own_folder_only(world):
    path = world.folder / fast_qwen.MARKER
    usual = backend.coding_sampling("Qwen4-35B-A3B-oQ8e-mtp", thinking=False)
    assert backend.coding_sampling(str(world.folder), thinking=False) == usual
    path.write_text(json.dumps({**json.loads(path.read_text()), "sampling": {"plain": {"temperature": 0.4}}}))
    assert backend.coding_sampling(str(world.folder), thinking=False) == {"temperature": 0.4}
    assert backend.coding_sampling(str(world.folder), thinking=True)["temperature"] == 1.0
    assert backend.coding_sampling("Qwen4-35B-A3B-oQ8e-mtp", thinking=False) == usual


# ---- pictures

def _see(world, **more):
    """Gives the folder a vision tower (a file that only the child would open)."""
    (world.folder / "vision.safetensors").write_text("")
    path = world.folder / fast_qwen.MARKER
    path.write_text(json.dumps({**json.loads(path.read_text()), "vision": True, "vision_weights": "vision.safetensors", **more}))
    return backend.MLXBackend(backend.BackendInfo(name="mlx", model=str(world.folder), source="t", endpoint="e"))


def test_pictures_reach_the_engine_on_their_own_messages(world):
    assert asyncio.run(_see(world).is_vlm()) is True
    chat = [{"role": "user", "content": "one", "images": [b"red", b"blue"]}, {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "two", "images": [b"green"]}]
    out = _chat(world, "", messages=chat)
    assert out.text.startswith(f"saw red+blue+green in {PAD}{PAD}one|ok|{PAD}two|") and world.images == [3]
    assert world.vision == str(world.folder / "vision.safetensors") and not world.loads
    assert _chat(world, "hi").text.startswith("Hi")  # a text request afterwards has no pictures
    assert chat[0]["content"] == "one"               # the caller's messages are left alone


def test_a_bad_picture_costs_one_line_and_no_second_model(world, capsys):
    _see(world)
    out = _chat(world, "", messages=[{"role": "user", "content": "x", "images": [b"red", b"broken"]}])
    assert out.text.startswith("saw red in") and not out.crashed and not world.loads
    assert capsys.readouterr().err.count("answering without a picture") == 1


def test_pictures_need_the_tower_and_the_fast_engine(world, monkeypatch):
    b = _see(world, vision_weights="nowhere.safetensors")
    assert asyncio.run(b.is_vlm()) is False
    _see(world, vision=False)
    assert asyncio.run(b.is_vlm()) is False
    _see(world)
    assert asyncio.run(b.is_vlm()) is True
    for name, value in (("FAST_QWEN", "0"), ("MLX_ADAPTER", "/some/lora")):
        monkeypatch.setenv(name, value)
        assert asyncio.run(b.is_vlm()) is False
        monkeypatch.delenv(name)
    world.args.append("noload")
    out = _chat(world, "", messages=[{"role": "user", "content": "x", "images": [b"red"]}])
    assert out.text == "standard" and world.standard[0][1] is None and PAD not in world.standard[0][0]
    assert asyncio.run(b.is_vlm()) is False


def test_engine_that_dies_with_a_picture_goes_on_as_text(world, capsys):
    _see(world)
    out = _chat(world, "", messages=[{"role": "user", "content": "die", "images": [b"red"]}])
    prompt, image, _ = world.standard[0]
    assert out.text == "Hi therestandard" and image is None and PAD not in prompt and prompt.startswith("die|")
    assert "pictures of this request are left out" in capsys.readouterr().err


def test_marked_folder_is_never_picked_as_a_separate_judge(world, monkeypatch):
    _see(world)
    monkeypatch.setattr(backend, "list_mlx_inventory", lambda: ([str(world.folder)], None))
    monkeypatch.setattr(backend, "_default_mlx_search_dirs", lambda: [str(world.folder.parent)])
    assert backend.discover_local_vlm() is None


class _Words:
    ids = {"<|vision_start|>": 1, "<|image_pad|>": 2, "<|vision_end|>": 3}

    def encode(self, text):
        return [self.ids[text]]


def _writer(look):
    w = fast_qwen.Writer.__new__(fast_qwen.Writer)
    w.w, w.eyes = _Words(), types.SimpleNamespace(look=look)
    w.e = types.SimpleNamespace(f=types.SimpleNamespace(ratio=4))
    return w


def test_places_are_filled_and_two_pictures_never_look_alike():
    def look(path):
        if path == "bad":
            raise ValueError("bad file")
        return {"a": -7, "b": -8}[path], 2, 3, None

    notes, w = [], _writer(look)
    tell = lambda **k: notes.append(k["note"])
    ids = [9, 1, 2, 3, 9, 1, 2, 3, 9, 1, 2, 3, 9]
    real, keys, seen = w._pictures(ids, ["a", "bad", "b"], tell)
    assert real == [9, 1, *[2] * 6, 3, 9, 9, 1, *[2] * 6, 3, 9]
    assert keys == [9, 1, *[-7] * 6, 3, 9, 9, 1, *[-8] * 6, 3, 9]
    assert [(p.at, p.end) for p in seen] == [(2, 8), (12, 18)] and len(notes) == 1
    assert w._pictures(ids, ["a"], tell)[:2] == ([9] * 4, [9] * 4) and len(notes) == 2


def test_pieces_with_pictures_end_where_an_index_block_ends():
    w, seen = _writer(None), [fast_qwen.Seen(at, 1, n, None) for at, n in ((5, 6), (13, 2), (30, 10))]
    assert [(a, b, len(p)) for a, b, p in w._spans(seen, 0)] == [(5, 12, 1), (13, 16, 1), (30, 40, 1)]
    seen[1].at, seen[1].end = 11, 14
    assert [(a, b, len(p)) for a, b, p in w._spans(seen, 0)] == [(5, 16, 2), (30, 40, 1)]
    assert [(a, b) for a, b, _ in w._spans(seen, 16)] == [(30, 40)]


def test_turned_positions_are_those_of_mlx():
    mx = pytest.importorskip("mlx.core")
    z, base = mx.random.normal((1, 2, 5, 16)), 10000.0
    inv = 1 / base ** (mx.arange(0, 8, 2) / 8)
    want = mx.fast.rope(z, 8, traditional=False, base=base, scale=1.0, offset=11)
    there = fast_qwen.turn(z, (mx.arange(5) + 7)[:, None] * inv)
    assert mx.allclose(fast_qwen.turn(there, inv * 4), want, atol=1e-4).item()


# ---- the end of the answer inside an open file

class _Bytes(_Words):
    table = {1: b"<|im_start|>assistant\n", 2: b"<think>", 3: b"</think>", 4: b"<html_file>", 5: b"</html_file>", 6: b"x", 7: b"y", 9: b""}

    def bytes(self, i):
        return self.table[i]


@pytest.mark.parametrize("ids, open_", [
    ([1, 2, 3, 6], False), ([1, 2, 3, 4, 6], True), ([1, 2, 3, 4, 6, 5], False), ([1, 2, 4, 6], False),
    ([1, 2, 4, 3, 6], False), ([1, 2, 4, 3, 4, 6], True), ([1, 4], True), ([1, 4, 5, 4], True),
])
def test_what_counts_as_an_open_file(ids, open_):
    w = fast_qwen.Writer.__new__(fast_qwen.Writer)
    w.w = _Bytes()
    assert w._unfinished(ids) is open_


@pytest.mark.parametrize("prompt, stops, text, end", [
    ([1, 2, 3, 4], 2, "xyxyyy", "length"),                        # ended twice inside the file: drawn again twice
    ([1, 2, 3, 4], 9, "xyxyxyx", "stop"),                         # the fourth time it is believed
    ([1, 2, 3], 9, "x", "stop"),                                  # no file: never touched
])
def test_stop_inside_an_open_file_is_drawn_again(monkeypatch, prompt, stops, text, end):
    pytest.importorskip("mlx.core")
    engine = types.ModuleType("brain_fast")
    engine.spell = lambda tail, b: (b.decode(), b"")
    monkeypatch.setitem(sys.modules, "brain_fast", engine)
    left, asked, notes, got = [stops], [], [], []

    class S:
        cand, pre, rounds, kept, ask, lookup, loose, stood = None, {}, 1, 0, {}, None, None, 1
        penal = lambda self: False
        _zero = lambda self: None
        seed = lambda self, n: None

        def turn(self, ids, T, room, stop):
            left[0] -= 1
            return [6, 9] if left[0] >= 0 else [7]                # 9 = the stop token, after a guess that stood

        def again(self, ids, k, T, forbidden):
            asked.append((ids[-k:], set(forbidden)))
            return 7

    e = types.SimpleNamespace(st=None, snap=lambda: "s", restore=lambda s: None, reader=None)
    w = fast_qwen.Writer.__new__(fast_qwen.Writer)
    w.s, w.e, w.d, w.w, w.stop, w.mark, w.loose, w.texts = S(), e, None, _Bytes(), {9}, 1, None, []
    t = fast_qwen.Text()
    w._find = lambda keys, ids, first: w.texts.append(t) or t
    w._read = lambda *a: True
    w._out = lambda t, ids: setattr(t, "ids", ids)

    def tell(**k):
        got.extend(p for p, _ in k.get("text", []))
        notes.extend([k["note"]] if "note" in k else [])

    r = w.write(list(prompt), tell, lambda: False, max_tokens=6 if end == "length" else 20, temperature=0.5)
    assert "".join(got) == text and r["done"] == end and len(notes) == len(asked) == min(3, stops if 4 in prompt else 0)
    assert all(kept[-1] == 6 and bad == {9, 1} for kept, bad in asked)


def test_a_past_answer_is_found_again_in_the_tokens_it_was_written_in():
    """The template cuts old answers anew, not always at the same places. Only the cut may change, never the text."""
    import random
    import fast_qwen as F
    V = [bytes([c]) for c in range(256)] + [bytes([a, b]) for a in range(97, 123) for b in range(97, 123)]
    two, rng = {v: i for i, v in enumerate(V)}, random.Random(1)
    w = object.__new__(F.Writer)
    w.w, w.stop, w.mark = SimpleNamespace(bytes=lambda i: V[i] if i < len(V) else b""), {5000}, 5001
    text = lambda n: bytes(rng.choice(range(97, 123)) for _ in range(n))
    said = lambda ids: b"".join(V[i] if i < len(V) else b"<%d>" % i for i in ids)

    def cut(b):
        out, i = [], 0
        while i < len(b):
            n = 2 if rng.random() < .5 and b[i:i + 2] in two else 1
            out.append(two[b[i:i + n]])
            i += n
        return out

    for _ in range(100):
        a, b, c, t = text(80), text(300), text(50), F.Text()
        t.ids = cut(a) + [5001] + cut(b) + [5000]
        w.texts = [F.Text(), t]
        prompt = cut(a) + [5001] + cut(b) + [5000] + cut(c)
        assert w._as_written(prompt)[:len(t.ids)] == t.ids and said(w._as_written(prompt)) == said(prompt)
        prompt = cut(a) + [5001] + cut(b[:200] + b"!" + b[200:]) + [5000] + cut(c)
        new = w._as_written(prompt)
        same = next(k for k in range(len(new)) if new[k] != t.ids[k])
        assert said(new) == said(prompt) and len(said(new[:same])) >= 270
        assert w._as_written(prompt := cut(text(300))) == prompt
