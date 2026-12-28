"""Syntax check while the fast engine writes a page. Off unless fast_engine.json says "live_check": true.

One wrong character in 60 KB and the page does not start. After every finished line inside a <script> the
text goes to a small Node process (live_check.js: acorn finds the fault, V8 has to agree), which looks at it
while the next words are being written. If no continuation could cure what it finds, the model goes back to
just before the wrong word and draws again without it. Six tries at one place, then the line stands and the
normal repair takes over. The harness writes nothing here: it only forbids the word that broke the page.

The chat never shows a line before it has been looked at, so nothing shown is taken back.
Used by fast_qwen.py's child process only. Needs acorn.js (beside the engine, the studio brings it) and the
Node that Playwright brings along. If either is missing, writing goes on without the check.
"""
from __future__ import annotations

import bisect
import json
import queue
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Callable

PLACE, ANSWER, NEAR = 6, 40, 80     # tries at one place, in one answer; bytes within which it is the same place


def _node() -> str:
    try:
        from playwright._impl._driver import compute_driver_executable
        node = str(compute_driver_executable()[0])
        if Path(node).is_file():
            return node
    except Exception:  # noqa: BLE001
        pass
    return shutil.which("node") or ""


class Checker:
    """The Node process. One question at a time, answered while the caller does something else."""

    def __init__(self, engine: str | Path) -> None:
        engine = Path(engine)
        acorn = next((p for p in (engine / "acorn.js", engine.parent / "acorn.js") if p.is_file()), None)
        node = _node()
        if acorn is None or not node:
            raise FileNotFoundError("acorn.js beside the engine" if acorn is None else "Node (it comes with Playwright)")
        self.p = subprocess.Popen([node, "--experimental-vm-modules", "--no-warnings", str(Path(__file__).with_name("live_check.js")), str(acorn.resolve())],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="ascii")
        self.said: queue.Queue = queue.Queue()
        self.signs: dict[bytes, list[int]] = {}      # first sign -> the words that begin with it
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self) -> None:
        for line in self.p.stdout:
            self.said.put(json.loads(line))
        self.said.put(None)

    def family(self, sign: bytes, word: Callable[[int], bytes], size: int) -> list[int]:
        if not self.signs:
            for i in range(size):
                self.signs.setdefault(word(i).lstrip()[:1], []).append(i)
        return self.signs.get(sign, []) if sign else []

    def ask(self, **message: Any) -> None:
        self.p.stdin.write(json.dumps(message) + "\n")
        self.p.stdin.flush()

    def answer(self, seconds: float = 3.0) -> dict:
        r = self.said.get(timeout=seconds)
        if r is None:
            raise RuntimeError("Node stopped")
        return r

    def close(self) -> None:
        self.p.kill()


class Watch:
    """One answer: which tokens may be shown, and where to draw again."""

    def __init__(self, checker: Checker, word: Callable[[int], bytes], begun: list[int], size: int) -> None:
        """begun: the tokens of the answer that stand in the prompt already; size: words in the vocabulary"""
        self.c, self.word, self.size = checker, word, size
        self.ids: list[int] = []            # the answer so far, begun included
        self.ends = [0]                     # bytes before token i
        self.first = len(begun)             # tokens before this one cannot be taken back
        self.shown = self.first
        self.asked, self.sent = False, 0    # tokens that Node knows
        self.place, self.tries, self.all, self.banned = -NEAR, 0, 0, {}
        text = b"".join(map(word, begun))
        self.thinks = b"<think>" in text.rpartition(b"</think>")[2]
        self.skip = 0                       # Node sees the text from this byte on (thoughts are left out)
        self.new = True
        self.add(begun)

    def add(self, tokens: list[int]) -> None:
        for t in tokens:
            self.ids.append(t)
            self.ends.append(self.ends[-1] + len(self.word(t)))

    def _bytes(self, a: int, b: int) -> bytes:
        return b"".join(self.word(t) for t in self.ids[a:b])

    def look(self, end: bool = False) -> None:
        """Sends what is new. The answer is fetched by wrong()."""
        n = len(self.ids)
        text = self._bytes(self.sent, n)
        if self.thinks:
            head, tag, tail = (self._bytes(max(0, self.sent - 8), self.sent) + text).rpartition(b"</think>")
            if not tag:
                self.sent, self.shown = n, n
                return
            self.thinks, text = False, tail
            self.skip = self.ends[n] - len(tail)
        keep = self.ends[self.sent] - self.skip if not self.new else 0
        self.c.ask(keep=max(0, keep), text=text.decode("latin-1"), end=end, **({"new": True} if self.new else {}))
        self.new, self.asked, self.sent = False, True, n

    def wrong(self) -> dict | None:
        """What Node found in the text it was sent last -> None, or {"at": token to draw again, "ban": words, "msg", "line"}"""
        if not self.asked:
            return None
        self.asked, r = False, self.c.answer()
        self.shown = max(self.shown, self._token(r["safe"]))
        bad = r.get("bad")
        if not bad:
            return None
        at = self._token(bad["cut"])
        near = abs(bad["cut"] - self.place) < NEAR
        self.tries = self.tries + 1 if near else 1
        self.all += 1
        if not near:
            self.place, self.banned = bad["cut"], {}
        if at < self.first or at < self.shown or at >= len(self.ids) or self.tries > PLACE or self.all > ANSWER:
            self.c.ask(mute=True)
            self.shown = max(self.shown, self._token(self.c.answer()["safe"]))
            return None
        token, free = self.ids[at], self.tries == 4
        if free:                            # the word before it may be the wrong one: the whole line again
            line = self._bytes(0, at).rfind(b"\n") + 1
            at = min(at, max(self.first, self.shown, self._first_from(line)))
        else:
            self.banned.setdefault(self.ends[at], set()).add(token)
        ban = set() if free else set(self.banned[self.ends[at]])
        if self.tries in (3, 6):            # every word that begins with the same sign
            ban.update(self.c.family(self.word(token).lstrip()[:1], self.word, self.size))
        return {"at": at, "ban": ban, "msg": bad["msg"], "line": bad["line"], "try": self.tries}

    def look_on(self, end: bool) -> dict | None:
        """One step after each round: what Node found in the text before this round, else the new text goes
        to it. At the end of the answer nothing more follows, so its verdict is awaited."""
        fault = self.wrong()
        if fault is None:
            self.look(end)
            fault = self.wrong() if end else None
        return fault

    def back(self, at: int) -> None:
        """Tokens from at on are gone."""
        del self.ids[at:], self.ends[at + 1:]
        self.sent = min(self.sent, at)

    def _token(self, byte: int) -> int:
        """How many tokens lie whole before this byte of Node's text."""
        return bisect.bisect_right(self.ends, byte + self.skip) - 1

    def _first_from(self, byte: int) -> int:
        """The first token that begins at or after this byte of the answer."""
        return bisect.bisect_left(self.ends, byte)
