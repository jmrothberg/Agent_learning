"""live_check: syntax errors are found while a page is written, and taken back. Real Node (Playwright's), no weights.

acorn.js comes with the fast engine, not with this repository: without it these tests are skipped.
"""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "harness")]

import fast_qwen  # noqa: E402
import live_check  # noqa: E402

ENGINE = next((p for p in (os.environ.get("FAST_ENGINE", ""), str(Path.home() / "fast_engine")) if p and (
    (Path(p) / "acorn.js").is_file() or (Path(p).parent / "acorn.js").is_file())), None)
HEAD = "<html_file>\n<!DOCTYPE html>\n"


@pytest.fixture(scope="module")
def checker():
    if ENGINE is None:
        pytest.skip("no acorn.js; set FAST_ENGINE to the engine's folder")
    c = live_check.Checker(ENGINE)
    yield c
    c.close()


def found(checker, body):
    """The first fault, with the text line by line: (line of the page, text in front of the wrong piece)"""
    text = HEAD + body
    checker.ask(new=True, text="")
    checker.answer()
    for line in text.encode().decode("latin-1").splitlines(keepends=True):
        checker.ask(text=line)
        r = checker.answer()
        assert "lost" not in r
        if "bad" in r:
            assert r["safe"] <= r["bad"]["cut"]
            return r["bad"]["line"], text.encode()[:r["bad"]["cut"]].decode().rsplit("\n", 1)[-1]
    return None


@pytest.mark.parametrize("body, at", [
    ("<script>\nlet a = [[0, '#1'], [1:'#2']];\n", (3, "let a = [[0, '#1'], [1")),
    ("<script>\nfunction f() {\n  const a = 1;\n  const a = 2;\n", (5, "  const ")),
    ("<script>\nlet a;\n</script>\n<script>\nlet b;\nclass a {}\n", (7, "class ")),
    ("<script>\nlet top = 1;\n", (3, "let ")),
    ("<script>\nlet s = 'it's';\n", (3, "let s = 'it'")),
    ("<script>\nlet s = 'never closed;\nx();\n", (3, "let s = 'never closed;")),
    ("<script>\nf(function () {\n  g();\n</script>\n", (5, "")),                      # closed too early
    ("<script>\nf();\n</body>\n", (4, "</")),                                          # "</script>" was meant
    ("<script type=module>\nimport { a } from 'x';\nlet a = 1;\n", (4, "let ")),
])
def test_faults_are_found_at_the_right_place(checker, body, at):
    assert found(checker, body) == at


@pytest.mark.parametrize("body", [
    "<script>\nlet s = `a\n${f(`b`)}\n</p>`;\nlet r = /[/]\\//.test('x') / 2;\nlet q = a\n/ 2 / 3;\n</script>\n",
    "<script>\n[{ a = 1 }]\n= [{}];\nlet\nb = 2;\nlabel: for (;;) { break label; }\n/* two\nlines */\n</script>\n",
    "<script>\nvar x; var x; function x() {}\n{ let x; }\nfunction f(x) { var x; }\n</script>\n<script>\nvar x;\n</script>\n",
    "<script>\nlet é = 1, è = 2;\nconst r = /(?i:a)[\\p{L}--[a-z]]/v;\n</script>\n",
    "<script type='importmap'>\n{ \"imports\": {} }\n</script>\n<script src='x.js'>\n}}}\n</script>\n<style>\na { b: c }\n</style>\n",
    "<script type='module'>\nimport * as T from 'x';\nawait f();\nclass A { #p = 1; static { this.x = 1; } }\nexport { y };\nlet y;\n</script>\n",
    "<p title='<script>'>\n<!-- <script>\n}}}\n</script> -->\n<textarea><script>}</textarea>\n",
    "</html_file>\n<notes>In the <script>\n}}} part\n</notes>",
])
def test_pages_that_browsers_accept_are_left_alone(checker, body):
    assert found(checker, body) is None


def test_prose_and_patches_are_not_looked_at(checker):
    global HEAD
    head, HEAD = HEAD, ""
    try:
        assert found(checker, "Put it in <html_file> as <script>\n}}} here\n<patch>\n=======\n<script>\n)))\n</patch>\n") is None
    finally:
        HEAD = head


# ---- the writer goes back

def write(monkeypatch, says, *, prompt="<|im_start|>\n" + HEAD, live=True, top=60, room=400):
    """A stand-in for the model: says(text so far, forbidden words) -> the next words. Its words are characters."""
    pytest.importorskip("mlx.core")
    engine = types.ModuleType("brain_fast")
    engine.spell = lambda tail, b: (b.decode("latin-1"), b"")
    monkeypatch.setitem(sys.modules, "brain_fast", engine)
    text = lambda ids: "".join(map(chr, ids[1:])).replace("\0", "")

    class Words:
        encode = staticmethod(lambda s: [ord(c) for c in s])
        bytes = staticmethod(lambda i: b"" if i in (0, 1) else bytes([i]) if i < 256 else b"")

    class S:
        cand, pre, rounds, kept, ask, lookup, loose, stood = None, {}, 1, 0, {}, None, None, 0
        lm = types.SimpleNamespace(args=types.SimpleNamespace(vocab_size=256))
        penal = lambda self: False
        _zero = lambda self: None
        seed = lambda self, n: None

        def turn(self, ids, T, room, stop):
            new = [ord(c) for c in says(text(ids), set())][:room + 1]
            state["read"] = len(ids) - 1 + len(new)
            return new

        def again(self, ids, k, T, ban):
            assert state["read"] + k == len(ids) and 1 <= k <= 16       # every word is read once
            state["read"] = len(ids)
            return ord(next(c for c in says(text(ids), {chr(i) for i in ban}) if ord(c) not in ban))

    state = {"read": 0}
    e = types.SimpleNamespace(st=None, snap=lambda: state["read"], restore=lambda n: state.update(read=n), reader=None)
    w = fast_qwen.Writer.__new__(fast_qwen.Writer)
    w.s, w.e, w.d, w.w, w.stop, w.mark, w.loose, w.texts, w.engine = S(), e, None, Words(), {0}, 1, None, [], ENGINE or ""
    t = fast_qwen.Text()
    w._find = lambda keys, ids, first: w.texts.append(t) or t

    def read(t, ids, *a):
        state["read"] = len(ids) - 1
        t.moments.append((len(ids) - 1, len(ids) - 1, 0))
        return True

    w._read, w._out = read, lambda t, ids: setattr(t, "ids", ids)
    shown, notes = [], []

    def tell(**k):
        shown.extend(k.get("text", []))
        notes.extend([k["note"]] if "note" in k else [])

    ids = [1, *map(ord, prompt[len("<|im_start|>"):])]
    r = w.write(ids, tell, lambda: False, max_tokens=room, temperature=0.5, live_check=live)
    if w.checker:
        w.checker.close()
    return "".join(p for p, _ in shown), [n for _, n in shown], r, notes


def script(goal, wrong, right, size=5):
    """Writes `goal`, but `wrong` in place of `right` until its first letter is forbidden there."""
    def says(text, ban):
        done = text.split(HEAD, 1)[1]
        for full in (goal.replace(right, wrong, 1), goal):
            if full.startswith(done) and not (full is not goal and full[len(done):len(done) + 1] in ban):
                return full[len(done):len(done) + size] or "\0"
        raise AssertionError(done)
    return says


GOAL = "<script>\nlet a = [[0, 1], [2, 3]];\nf(a);\n</script></html>\n</html_file>\n"


@pytest.mark.parametrize("size", [1, 5, 16])
def test_a_wrong_sign_is_drawn_again_and_never_shown(monkeypatch, checker, size):
    text, counts, r, notes = write(monkeypatch, script(GOAL, "[2:3]", "[2, 3]", size))
    assert text == GOAL and r["done"] == "stop" and r["n"] == len(GOAL) + 1 and counts == sorted(counts)
    assert r["faults"] == [(3, "Unexpected token", ":")] and "1 times" in notes[-1]


def test_far_back_in_a_long_line(monkeypatch, checker):
    goal = GOAL.replace("f(a);", "f(a, " + "'xyz', " * 30 + "0);")
    text, _, r, _ = write(monkeypatch, script(goal, "[2:3]", "[2, 3]", 16), room=900)
    assert text == goal and len(r["faults"]) == 1
    # found 200 words later, long after the last 12 rounds
    text, _, r, _ = write(monkeypatch, script(goal, "f(a; ", "f(a, ", 5), room=900)
    assert text == goal and r["faults"][0][2] == ";"


def test_it_lets_go_when_the_model_insists(monkeypatch, checker):
    def says(text, ban):
        done = text.split(HEAD, 1)[1]
        if done == "<script>\nx = [1":
            return next(c for c in ":;=}){abcdefgh" if c not in ban)
        if done.startswith("<script>\nx = [1") and len(done) < 60:
            return "\nmore();\n"
        return "<script>\nx = [1"[len(done):][:4] or ("\0" if "\0" not in ban else " ")
    text, _, r, _ = write(monkeypatch, says)
    assert r["done"] == "stop" and len(r["faults"]) == live_check.PLACE and "more();" in text


def test_without_the_check_or_without_node_nothing_changes(monkeypatch, checker):
    bad = script(GOAL, "[2:3]", "[2, 3]")
    text, _, r, _ = write(monkeypatch, bad, live=False)
    assert "[2:3]" in text and "faults" not in r
    monkeypatch.setattr(live_check, "_node", lambda: "")
    monkeypatch.setitem(sys.modules, "live_check", live_check)
    text, _, r, notes = write(monkeypatch, bad)
    assert "[2:3]" in text and "not checked" in notes[0]
    monkeypatch.undo()


def test_a_check_that_dies_only_ends_the_check(monkeypatch, checker):
    real = live_check.Checker.answer
    monkeypatch.setattr(live_check.Checker, "answer", lambda self, seconds=3.0: real(self) if self.p.poll() is None and not self.p.kill() else real(self))
    text, _, r, notes = write(monkeypatch, script(GOAL, "[2:3]", "[2, 3]"))
    assert text.startswith("<script>") and r["done"] == "stop" and any("stopped" in n for n in notes)


def test_only_the_marker_turns_it_on():
    sent = []
    for live in (False, True):
        fast = fast_qwen.FastQwen.__new__(fast_qwen.FastQwen)
        fast.count, fast.live, fast.closed = 0, live, True
        fast._send = lambda **m: sent.append(m)
        fast._get = lambda s: {"id": 1, "done": "stop", "n": 0, "p": 1, "cached": 0}
        list(fast.write("p", None, lambda: False, max_tokens=1))
    assert "live_check" not in sent[0] and sent[1]["live_check"] is True
