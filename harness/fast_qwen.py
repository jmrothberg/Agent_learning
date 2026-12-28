"""Fast engine for one local Qwen4 model, used only when its folder says so.

A model folder that holds `fast_engine.json` is served by the engine named in that
file (block-wise guess and check, about 3x mlx_vlm) in place of mlx_vlm's
`stream_generate`. Every other folder never reaches this module's engine code.

    {"engine": "/path/to/engine/fast",          folder with brain_fast.py, spec.py, ...
     "drafters": ["/path/a", "/path/b"],        the first one that exists is used
     "accept": "exact",                         "exact" = the model's own distribution
                                                "loose" = faster, a little less random
     "vision": true,                            pictures may be sent (needs the next line)
     "vision_weights": "/path/vision.safetensors",  the vision tower, loaded with the first picture
     "live_check": true}                        a syntax error in a page is taken back while it is written (live_check.py)

Shape: MLXBackend keeps a `FastQwen` in its VLM slot. That object is a pipe to a child
process (this same file, `serve`) which owns the weights and the Metal context, so
closing it returns all memory, and a Metal abort cannot take the TUI down.
If the child fails, `stream` goes on with the standard mlx_vlm path from the last
character that was shown, and the folder stays on that path until a restart.

Pictures: the child gets the paths of the temp files that MLXBackend writes anyway. Each is
scaled down to at most 1,048,576 pixels (about 1,000 tokens; one token is 32 x 32 pixels), at
most 16 per request. The language weights stay loaded once. A picture that cannot be used
costs one log line and is left out. Only the fast engine sees: on the standard path (after a
failure, FAST_QWEN=0, a LoRA) pictures are not sent, because the folder has no vision tower.

Env: FAST_QWEN=0 turns it off (standard path, images still not sent).
"""
from __future__ import annotations

import collections
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterator

MARKER = "fast_engine.json"
LOAD_SECONDS = 420.0      # weights + kernels; the first start after a reboot reads 44 GB from disk
SILENT_SECONDS = 180.0    # a block of prompt or text takes well under 2 s
PICTURE = re.compile(r"<\|vision_start\|><\|image_pad\|><\|vision_end\|>")  # one per picture, from the chat template
_off: dict[str, str] = {}  # model folder -> why the fast engine is not used any more


def say(text: str) -> None:
    print(f"fast_qwen: {text}", file=sys.stderr, flush=True)


def marker(model: str | None) -> dict[str, Any] | None:
    """The folder's fast_engine.json, or None for every ordinary model."""
    if not model:
        return None
    try:
        data = json.loads((Path(model).expanduser() / MARKER).read_text(encoding="utf-8"))
    except (OSError, ValueError, RuntimeError):
        return None
    return data if isinstance(data, dict) else None


def folder(model: str | None) -> str | None:
    """Full path of a marked folder, given its path or the bare name that oMLX lists; else None."""
    name = str(model or "").strip().rstrip("/")
    if not name:
        return None
    # Only a bare server ID can be resolved by name. Respect explicit paths.
    path = Path(name).expanduser()
    if path.name == name:
        path = Path.home() / "MLX_Models" / name
    return str(path) if path.is_absolute() and marker(str(path)) is not None else None


def sampling(model: str | None, thinking: bool) -> dict[str, float | int] | None:
    """The marker's own sampling settings, {"sampling": {"thinking": {...}, "plain": {...}}}, or None."""
    m = marker(folder(model)) or {}
    return dict((m.get("sampling") or {}).get("thinking" if thinking else "plain") or {}) or None


def vision_weights(model: str | None) -> Path | None:
    """The file with the vision tower, if the marker allows pictures and the file is there."""
    m = marker(model) or {}
    if not m.get("vision") or not m.get("vision_weights"):
        return None
    path = Path(str(model)).expanduser() / Path(str(m["vision_weights"])).expanduser()  # an absolute path stays as it is
    return path if path.is_file() else None


def no_vision(model: str | None) -> bool:
    """True when a marked folder cannot see pictures: no tower, or not on the fast engine."""
    if marker(model) is None:
        return False
    return bool(vision_weights(model) is None or model in _off or os.environ.get("FAST_QWEN", "1").strip() == "0"
                or (os.environ.get("MLX_ADAPTER") or "").strip())


def placed(history: list[dict], messages: list[dict]) -> list[dict]:
    """Puts every picture on the message it came with (mlx_vlm puts all on the last one), so that
    the beginning of the chat stays the same from turn to turn and need not be read again."""
    out = []
    for clean, m in zip(history, messages):
        n = sum(isinstance(b, (bytes, bytearray)) for b in m.get("images") or [])
        parts = [{"type": "image"}] * n + [{"type": "text", "text": clean.get("content") or ""}]
        out.append({**clean, "content": parts} if n and clean.get("role") == "user" else clean)
    return out


def _give_up(model: str, why: str) -> None:
    _off[model] = why
    say(f"{why.strip()[-600:]} -> using the standard mlx_vlm path for {Path(model).name}")


def open_engine(model: str, fork_guard: Callable) -> tuple[Any, Any, Any] | None:
    """(FastQwen, processor, config) for a marked folder, else None (= load as always)."""
    m = marker(model)
    if m is None or model in _off or os.environ.get("FAST_QWEN", "1").strip() == "0":
        return None
    fast = None
    try:
        engine = Path(str(m.get("engine", ""))).expanduser()
        if not engine.is_absolute() or not (engine / "brain_fast.py").is_file():
            raise FileNotFoundError(f"no engine in {engine}")
        names = [Path(str(d)).expanduser() for d in m.get("drafters") or []]
        drafter = next((d for d in names if (d / "config.json").is_file()), None)
        if drafter is None:
            raise FileNotFoundError("none of the drafter folders exists")
        with fork_guard():
            processor, config = _template_parts(model)
            fast = FastQwen(model, engine, drafter, str(m.get("accept", "exact")), vision=str(vision_weights(model) or ""))
            fast.live = m.get("live_check") is True
        return fast, processor, config
    except Exception as e:  # noqa: BLE001 - any failure means the standard path
        close(fast)
        _give_up(model, f"the fast engine did not start ({type(e).__name__}: {e})")
        return None


def _template_parts(model: str) -> tuple[Any, Any]:
    """Processor and config as mlx_vlm.load returns them, without any weights."""
    from mlx_vlm.utils import get_model_and_args, load_config, load_processor  # type: ignore
    config = load_config(model)
    get_model_and_args(config)  # importing the architecture registers its processor
    return load_processor(Path(model), True, eos_token_ids=config.get("eos_token_id")), config


def close(fast: Any) -> None:
    """Ends the child if `fast` is one of ours; anything else is left alone."""
    if isinstance(fast, FastQwen):
        fast.dropped = True
        fast.close()


class FastQwen:
    """The parent's end of the pipe. One request at a time (MLXBackend's MLX thread)."""

    def __init__(self, model: str, engine: Path, drafter: Path, accept: str = "exact",
                 vision: str = "", command: list[str] | None = None) -> None:
        self.model, self.closed, self.dropped, self.count, self.stats = model, False, False, 0, {}
        self.live = False                       # check the scripts of a page while it is written
        self.inbox: queue.Queue = queue.Queue()
        self.errors: collections.deque = collections.deque(maxlen=30)
        cmd = command or [sys.executable, str(Path(__file__).resolve()), "serve",
                          str(model), str(engine), str(drafter), accept, vision]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, text=True, encoding="utf-8", bufsize=1)
        threading.Thread(target=self._pump, daemon=True).start()
        threading.Thread(target=self._listen, daemon=True).start()
        try:
            self.info = self._get(LOAD_SECONDS)
            if not self.info.get("ready"):
                raise RuntimeError(" | ".join([self.info.get("error") or "it did not report ready", *list(self.errors)[-3:]]))
        except Exception:
            self.close()
            raise

    def _pump(self) -> None:
        for line in self.p.stdout:
            try:
                self.inbox.put(json.loads(line))
            except ValueError:
                self.errors.append(line.strip())
        self.inbox.put(None)

    def _listen(self) -> None:
        for line in self.p.stderr:
            self.errors.append(line.strip())

    def _get(self, seconds: float) -> dict:
        try:
            m = self.inbox.get(timeout=seconds)
        except queue.Empty:
            raise TimeoutError(f"nothing heard from the engine for {seconds:.0f} s") from None
        if m is None:
            self.inbox.put(None)
            time.sleep(0.2)  # let the last lines of its error output arrive
            raise RuntimeError("the engine stopped: " + " | ".join(list(self.errors)[-4:]))
        return m

    def _send(self, **message: Any) -> None:
        self.p.stdin.write(json.dumps(message) + "\n")
        self.p.stdin.flush()

    def studio(self, name: str, args: Any = (), back: int = 0) -> Any:
        """One call to the writer behind /quick (quick_build.py), on the weights that are loaded here."""
        self.count += 1
        self._send(id=self.count, studio=[name, list(args), back])
        while (m := self._get(SILENT_SECONDS)).get("id") != self.count:
            pass
        if "error" in m:
            raise RuntimeError(m["error"])
        return m["r"]

    def write(self, prompt: str, progress: Callable[[int, int], None],
              cancelled: Callable[[], bool], **options: Any) -> Iterator[SimpleNamespace]:
        """Text pieces with running counts, one per token that completes a character."""
        self.count += 1
        me, over, asked, heard = self.count, False, False, time.monotonic()
        self._send(id=me, prompt=prompt, **options, **({"live_check": True} if self.live else {}))
        try:
            while not over:
                if cancelled() and not asked:
                    asked = True
                    self._send(stop=me)
                try:
                    m = self._get(0.1)
                except TimeoutError:
                    if time.monotonic() - heard > SILENT_SECONDS:
                        raise TimeoutError(f"nothing heard from the engine for {SILENT_SECONDS:.0f} s") from None
                    continue
                heard = time.monotonic()
                if m.get("id") != me:
                    continue
                if "error" in m:
                    over = True
                    raise RuntimeError(m["error"])
                if "note" in m:
                    say(m["note"])
                if "read" in m:
                    progress(m["read"], m["of"])
                for piece, n in () if asked else m.get("text", ()):
                    yield SimpleNamespace(text=piece, prompt_tokens=m["p"], generation_tokens=n, kv_reused=m["cached"])
                if "done" in m:
                    over, self.stats = True, m
                    yield SimpleNamespace(text="", prompt_tokens=m["p"], generation_tokens=m["n"], kv_reused=m["cached"])
        finally:
            if not over and not self.closed:
                self._settle(me)

    def _settle(self, me: int) -> None:
        """The caller went away in the middle: the child must be idle before the next request."""
        try:
            self._send(stop=me)
            until = time.monotonic() + 15
            while time.monotonic() < until:
                m = self._get(max(0.1, until - time.monotonic()))
                if m.get("id") == me and ("done" in m or "error" in m):
                    return
        except Exception:  # noqa: BLE001
            pass
        self.close()

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            self.p.stdin.close()  # the child leaves at once when its input ends
        except OSError:
            pass
        try:
            self.p.wait(3)
        except subprocess.TimeoutExpired:
            self.p.kill()
            self.p.wait(10)


def stream(fast: FastQwen, prompt: str, options: dict[str, Any], *, progress: Callable[[int, int], None],
           cancelled: Callable[[], bool], standard: Callable[[str, int], Iterator[Any]]) -> Iterator[Any]:
    """Same items as mlx_vlm.stream_generate. If the engine breaks, `standard(prompt so far,
    tokens left)` (the mlx_vlm path, which loads its own weights) writes the rest."""
    shown: list[str] = []
    n, prompt_tokens, most = 0, None, int(options["max_tokens"])
    try:
        for gen in fast.write(prompt, progress, cancelled, **options):
            shown.append(gen.text)
            n, prompt_tokens = gen.generation_tokens, gen.prompt_tokens
            yield gen
        return
    except Exception as e:  # noqa: BLE001
        fast.close()  # the weights must be gone before mlx_vlm loads its own
        if fast.dropped or cancelled():
            return    # taken down from outside (model switch), or nobody wants the text any more
        _give_up(fast.model, f"the fast engine failed after {n} tokens ({type(e).__name__}: {e})")
    if n >= most:
        return
    if options.get("images"):
        prompt = PICTURE.sub("", prompt)  # the standard path has no vision tower
        say("the pictures of this request are left out")
    for gen in standard(prompt + "".join(shown), most - n):
        yield SimpleNamespace(text=gen.text, prompt_tokens=prompt_tokens or gen.prompt_tokens,
                              generation_tokens=n + (gen.generation_tokens or 0), kv_reused=None)


# =====================================================================================
# The child process. Nothing below runs inside Agent_learning's own process.
# =====================================================================================
CONTEXT = 20    # mlx_vlm looks this many tokens back for presence and repetition penalties
SMALL_K = 64    # up to here top_k is taken with two small sorts; beyond it mlx_vlm's filters run


def own_spec(spec: Any) -> type:
    """spec.Spec with this program's sampling: penalties, top_p, min_p, top_k and temperature in
    mlx_vlm's order. The guesses are accepted so that the text keeps exactly that distribution."""
    import mlx.core as mx
    import numpy as np

    class Own(spec.Spec):
        top_k, top_p, min_p, presence, repetition = 20, 0.8, 0.0, 1.5, 1.0  # what warm() compiles

        def __init__(self, *a: Any, **k: Any) -> None:
            k["bias"] = None  # every token may be written: thinking tags, emoji, other languages
            self.before: list[int] = []
            super().__init__(*a, **k)

        # ---- what a verdict needs to know
        def penal(self) -> bool:
            return self.presence != 0.0 or self.repetition != 1.0

        def last(self, G: list[int]) -> np.ndarray:
            """The last CONTEXT tokens in front of every place of the block."""
            b = self.before[-CONTEXT:] or [0]
            b = [b[0]] * (CONTEXT - len(b)) + b + list(G)
            return np.array([b[i:i + CONTEXT] for i in range(len(G) + 1)], np.int32)

        def plan(self, ids, T, room):
            """spec.Spec.plan, except that the drafter's guesses are drawn from its scores after the
            same penalties and top_p as the model's: it would lose those guesses anyway."""
            self.before = ids[-CONTEXT:]
            if self.cand is None or T <= 0:
                return super().plan(ids, T, room)
            ck, tr = self.clock, self.trust
            most = min(room, spec.SIZES[-1] - 1 if self.fixed is None else self.fixed)
            G, C, QS, QD, S, W = [], [], [], [], [], []
            if most <= 0:
                return G, C, QS, QD, S, W
            look, each = self.asked(ids, (), most)
            c, u, first, pair = self.cand
            K, prev, follow, agree, all_, more = c.shape[1], -1, True, 0, 1.0, bool(self.ask) and self.can_go_on
            while len(G) < most:
                j, pd, pl = len(G), None, None
                if j < len(c) and prev is not None:
                    s = u[j] + (first if j == 0 else pair[j - 1][prev])
                    if self.penal():
                        near = np.isin(c[j], (self.before + G)[-CONTEXT:])
                        r = np.where(s < 0, s * self.repetition, s / self.repetition)
                        s = np.where(near, r - self.presence, s)
                    p1 = spec.soft(s)
                    if 0 < self.top_p < 1:
                        o = np.argsort(-p1)
                        out = o[np.cumsum(p1[o]) - p1[o] >= self.top_p]
                        s = s.copy()
                        s[out] = -1e9
                    pd = tr("dflash", j, float(p1.max()))
                if follow and j < len(look):
                    who = "both" if agree >= 2 and agree == j else "look"
                    pl = tr(who, j, each[j])
                if pd is None and pl is None:
                    if not more or j != len(c) or j == 0:
                        break
                    more, follow = False, True
                    l2, e2 = self.asked(ids, G, most - j)
                    look, each = G + l2, [0.0] * j + e2
                    continue
                p = max(pd or 0, pl or 0)
                if self.fixed is None and all_ * p / ck.b < self.rate:
                    break
                all_ *= p
                if pl is not None and (pd is None or pl > pd):
                    t = look[j]
                    C.append([t] + [0] * (K - 1))
                    QS.append([1.0] + [0.0] * (K - 1))
                    QD.append(1.0)
                    S.append(each[j])
                    W.append(who)
                    at = np.flatnonzero(c[j] == t) if pd is not None else ()
                    agree += bool(len(at) and int(s.argmax()) == at[0])
                    prev = int(at[0]) if len(at) else None
                else:
                    q = spec.soft(s / T)
                    i = min(K - 1, int(np.searchsorted(np.cumsum(q), self.rng.random(), side="right")))
                    while q[i] <= 0:
                        i -= 1
                    t = int(c[j][i])
                    C.append(c[j])
                    QS.append(q)
                    QD.append(float(q[i]))
                    S.append(float(p1.max()))
                    W.append("dflash")
                    prev, follow = i, follow and j < len(look) and look[j] == t
                    agree += follow
                G.append(t)
            n = max(x for x in spec.SIZES if x <= len(G) + 1) - 1 if self.fixed is None else len(G)
            return G[:n], C[:n], QS[:n], QD[:n], S[:n], W[:n]

        def asked(self, ids, after, most):
            if self.lookup is None:
                return [], []
            g = list(self.lookup.propose(ids, **self.ask, **(dict(after=list(after)) if after else {})))[:most]
            own = list(getattr(self.lookup, "conf", None) or [])
            if len(own) < len(g):
                return g, [0.7] * len(g)
            return g, [min(1.0, own[i] / max(1e-9, own[i - 1] if i else 1.0)) for i in range(len(g))]

        def plan_loose(self, ids, room):
            self.before = ids[-CONTEXT:]
            return super().plan_loose(ids, room)

        def facts(self, G, C, QS, QD, T):
            kind, A = super().facts(G, C, QS, QD, T)
            return kind, ([self.last(G)] if self.penal() else []) + list(A)

        def _next(self, T, L, plan):
            """As in spec.py; only the list of arrays has the tokens for the penalties in front."""
            import copy
            self.pre = {}
            self.recent = ([L] + [x for x in self.recent if x != L])[:self.forecasts]
            st, t0 = self.e.st, time.perf_counter()
            mark = st.S, st.pos, self.d.pos
            for L_ in self.recent:
                if time.perf_counter() - t0 > 0.3 * self.clock.check(L):
                    break
                k, i, x = L_ - 1, lambda *s: np.zeros(s, np.int32), lambda *s: np.zeros(s, np.float32)
                kind = "none" if k == 0 else "greedy" if T <= 0 else "loose" if self.loose is not None else "exact"
                A = {"none": [], "greedy": [i(k)], "loose": [i(k), x(k)],
                     "exact": [i(k), x(k), i(L_, 16), x(L_, 16)]}[kind]
                A = [mx.array(a) for a in ([i(L_, CONTEXT)] if self.penal() else []) + A]
                toks = mx.array(np.zeros(L_, np.int32))
                e, d = self.e.ahead(), copy.copy(self.d)
                d.known += L
                self.pre[L_, kind, float(T)] = mark, toks, A, e, d, self._graph(e, d, toks, kind, A, T)

        def loosen(self, word, share=None):
            """Loose accepting is for ordinary words. What ends a message, a thought or the file stands only
            as the model's own first choice; otherwise the model draws, and may draw it."""
            super().loosen(word, share)
            for i in range(len(self.loose.lim)):
                try:
                    b = word(i)
                except Exception:  # noqa: BLE001 - spec.Loose passes over these too
                    continue
                if not b or b"</" in b or b.strip() in (b"html", b"_file", b"html_file") or b[:1] == b"<" and b[-1:] == b">" and len(b) > 2:
                    self.loose.lim[i] = 0

        def again(self, ids, k, T, forbidden):
            """Reads the last k tokens of ids, all of them sure, and draws the next one, but none of the forbidden."""
            ban = np.zeros(self.lm.args.vocab_size, np.float32)
            ban[list(forbidden)] = -np.inf
            self.before = ids[-CONTEXT:]
            size, at = next(x for x in spec.SIZES if x >= k), len(ids) - k
            guesses = ids[at + 1:] + [ids[0]] * (size - k)           # the rest is filling
            return self.round(ids[:at + 1], T, (guesses, [], [], [], [], []), sure=k, ban=mx.array(ban))[1]

        # ---- the verdict, on the GPU
        def judge(self, z, kind, A, T, ban=None):
            f = mx.float32
            z = z.astype(f) if ban is None else z.astype(f) + ban
            if self.penal():
                near, A = A[0], A[1:]
                v = mx.take_along_axis(z, near, axis=-1)
                v = mx.where(v < 0, v * self.repetition, v / self.repetition) - self.presence
                z = mx.put_along_axis(z, near, v, axis=-1)
            none = mx.array(0, dtype=mx.int32)
            count = lambda ok: mx.cumprod(ok.astype(mx.int32)).sum().astype(mx.int32)
            if T <= 0:
                y = mx.argmax(z, axis=-1).astype(mx.int32)
                n = none if kind == "none" else count(y[:-1] == A[0])
                return n, y[n]
            words, P = self.allowed(z, T)  # words None: the columns are the words
            draw = lambda W, r: (lambda i: i if W is None else W[i])(
                mx.random.categorical(mx.log(r), key=self.key())).astype(mx.int32)
            row = lambda n: (None if words is None else words[n], P[n])
            if kind == "none":
                return none, draw(*row(0))
            g, k = A[0], A[0].shape[0]
            pg = P[mx.arange(k), g] if words is None else mx.where(words[:k] == g[:, None], P[:k], 0).sum(-1)
            if kind == "loose":
                n = count((pg > 0) & (z[:k].max(axis=-1) - z[mx.arange(k), g] <= A[1]))
                W, p = row(n)
                bad = mx.concatenate([g, g[:1]])[n]
                own = mx.concatenate([A[1], A[1][:1]])[n] <= 0       # see loosen(): refused as a guess, but still in the draw
                r = mx.where((n < k) & ~own & ((mx.arange(p.size) if W is None else W) == bad), 0, p)
            else:
                qd, c, q = A[1:]
                n = count(mx.random.uniform(shape=(k,), key=self.key()) * qd < pg)
                W, p = row(n)
                r = p.at[c[n]].add(-q[n]) if W is None else p - mx.where(W[:, None] == c[n][None], q[n][None], 0).sum(-1)
                r = mx.maximum(r, 0)
            return n, draw(W, mx.where(r.sum() > 0, r, p))

        def allowed(self, z, T):
            """scores [L, V] -> (words [L, k] or None, their chances after top_p, min_p, top_k, temperature)"""
            V, K = z.shape[1], int(self.top_k)
            if not 0 < K <= SMALL_K:
                from mlx_vlm.sample_utils import apply_min_p, apply_top_k, apply_top_p
                if 0 < self.top_p < 1 or self.min_p > 0:
                    z = z - mx.logsumexp(z, axis=-1, keepdims=True)
                if 0 < self.top_p < 1:
                    z = apply_top_p(z, self.top_p)
                if self.min_p > 0:
                    z = apply_min_p(z, self.min_p)
                if 0 < K < V:
                    z = apply_top_k(z, K)
                return None, mx.softmax(z / T, axis=-1)
            K = min(K, V)
            L, size, sub, at = z.shape[0], 256, z, None
            if V % size == 0 and V // size > 4 * K:  # the K best lie in the K pieces with the best maxima
                parts = z.reshape(L, -1, size)
                b = mx.argpartition(parts.max(-1), kth=-K, axis=-1)[:, -K:]
                sub = mx.take_along_axis(parts, b[..., None], axis=1).reshape(L, -1)
                at = (b[..., None] * size + mx.arange(size)).reshape(L, -1)
            i = mx.argpartition(sub, kth=-K, axis=-1)[:, -K:] if K < sub.shape[1] else mx.broadcast_to(mx.arange(K), (L, K))
            v = mx.take_along_axis(sub, i, axis=-1)
            o = mx.argsort(-v, axis=-1)
            v, i = mx.take_along_axis(v, o, axis=-1), mx.take_along_axis(i, o, axis=-1)
            words = (i if at is None else mx.take_along_axis(at, i, axis=-1)).astype(mx.int32)
            keep = mx.ones(v.shape, dtype=mx.bool_)
            if 0 < self.top_p < 1:
                p = mx.exp(v - mx.logsumexp(z, axis=-1, keepdims=True))
                keep = mx.cumsum(p, axis=-1) - p < self.top_p
            if self.min_p > 0:
                keep = keep & (v >= v[:, :1] + float(np.log(self.min_p)))
            return words, mx.softmax(mx.where(keep, v / T, -mx.inf), axis=-1)

    return Own


class Unseen(Exception):
    """Something about the pictures failed; the text can still be answered."""


class Seen:
    """One picture: where it stands among the tokens, its size in tokens, its embeddings."""
    def __init__(self, at: int, rows: int, cols: int, rows_of: Any) -> None:
        self.at, self.rows, self.cols, self.embeds, self.end = at, rows, cols, rows_of, at + rows * cols


class Eyes:
    """The vision tower. Loaded with the first picture; keeps what it saw in the last few."""
    PIXELS, KEEP = 1 << 20, 24

    def __init__(self, model: str, weights: str) -> None:
        self.model, self.file, self.tower, self.cache = Path(model), weights, None, {}
        self.why = ""                                                # why the tower cannot be used

    def _open(self) -> None:
        import mlx.core as mx
        from mlx_vlm.models.qwen3_vl.processing_qwen3_vl import Qwen3VLImageProcessor, _qwen_vl_image_kwargs
        from mlx_vlm.utils import get_model_and_args, load_config
        config = load_config(self.model)
        arch = get_model_and_args(config)[0]
        c = arch.VisionConfig.from_dict(config["vision_config"])
        tower, w = arch.VisionModel(c), {}
        for k, v in mx.load(self.file).items():
            k = k.removeprefix("model.").removeprefix("vision_tower.").removeprefix("visual.")
            if k == "patch_embed.proj.weight" and v.shape[-1] != c.in_channels:
                v = v.transpose(0, 2, 3, 4, 1)                       # PyTorch's order of axes
            w[k] = v
        tower.load_weights(list(w.items()), strict=True)
        mx.eval(tower.parameters())
        self.sizer = Qwen3VLImageProcessor(**_qwen_vl_image_kwargs(self.model, 16))
        self.sizer.max_pixels = min(self.sizer.max_pixels, self.PIXELS)
        self.tower = tower

    def look(self, path: str) -> tuple[int, int, int, Any]:
        """-> a number that stands for this very picture (negative: no token has it), rows, columns, embeddings"""
        import hashlib
        import mlx.core as mx
        from PIL import Image
        if self.why:
            raise RuntimeError(self.why)
        key = -1 - int.from_bytes(hashlib.sha256(Path(path).read_bytes()).digest()[:7], "big")
        if key in self.cache:
            self.cache[key] = self.cache.pop(key)
            return key, *self.cache[key]
        with Image.open(path) as im:
            im = im.convert("RGB")
        if self.tower is None:
            try:
                self._open()
            except Exception as e:  # noqa: BLE001
                self.why = f"no vision tower ({type(e).__name__}: {e})"[:300]
                raise RuntimeError(self.why) from e
        got = self.sizer(images=[im])
        grid = mx.array(got["image_grid_thw"])
        x = mx.array(got["pixel_values"]).astype(self.tower.patch_embed.proj.weight.dtype)
        y = self.tower(x, grid)[0]
        mx.eval(y)
        mx.clear_cache()
        m = self.tower.spatial_merge_size
        rows, cols = (int(n) // m for n in grid[0].tolist()[1:])
        if y.shape[0] != rows * cols:
            raise ValueError(f"{y.shape[0]} embeddings for {rows} x {cols} places")
        while len(self.cache) >= self.KEEP:
            del self.cache[next(iter(self.cache))]
        self.cache[key] = rows, cols, y
        return key, rows, cols, y


def turn(z: Any, angle: Any) -> Any:
    """Rotary positions, given as angles [..., half] that fit z's leading axes."""
    import mlx.core as mx
    half = angle.shape[-1]
    a, b, c, s = z[..., :half].astype(mx.float32), z[..., half:2 * half].astype(mx.float32), mx.cos(angle), mx.sin(angle)
    return mx.concatenate([(a * c - b * s).astype(z.dtype), (a * s + b * c).astype(z.dtype), z[..., 2 * half:]], axis=-1)


def shift(S: list, layers: list, by: int) -> list:
    """The state as if every token read so far stood `by` places later. Attention only sees
    distances, so this moves the past instead of giving all later tokens an extra offset."""
    out = []
    for p, s in zip(layers, S):
        if not p.linear:
            K, V, raw, blocks = s
            angle = p.a.layer.rotary_emb.inv_freq * by
            s = turn(K, angle), V, raw, turn(blocks, angle)
        out.append(s)
    return out


def seeing_attention(f: Any, spots: Any, starts: Any) -> Callable:
    """fastqwen.Fast.attention with a (time, row, column) position per token instead of a running number.
    spots [3, L]: of the tokens; starts [3, n]: of the first token of each block of the index they touch."""
    import mlx.core as mx
    from fastqwen import _norm

    def attention(p: Any, x: Any, st: tuple, pos: Any, mask: Any, sparse: bool) -> tuple:
        K, V, raw, blocks = st
        F, L, r, cap, rot = mx.float32, x.shape[0], p.ratio, K.shape[2], p.layer.rotary_emb
        angles = lambda P: P[rot.position_selector].T.astype(F) * rot.inv_freq
        now, y = angles(spots), p.proj(x)
        q, k, v, i = (p.proj.cut(y, j) for j in range(4))
        heads = lambda z, n: z.reshape(1, L, n, -1).transpose(0, 2, 1, 3)
        q = q.reshape(1, L, p.H, 2 * p.hd)
        gate = q[..., p.hd:].reshape(L, -1)
        q = turn(_norm(q[..., :p.hd], p.nq, f.eps).transpose(0, 2, 1, 3), now)
        k = turn(_norm(heads(k, p.KV), p.nk, f.eps), now)
        K, V = mx.slice_update(K, k, pos[None], (2,)), mx.slice_update(V, heads(v, p.KV), pos[None], (2,))
        i = i.reshape(L, p.ih + 1, p.idim)
        raw = mx.slice_update(raw, i[:, p.ih], pos[None], (0,))
        at, n = pos // r, starts.shape[1]
        b = mx.slice(raw, (at * r)[None], (0,), (n * r, p.idim)).reshape(n, r, p.idim)
        b = _norm(b.astype(F).mean(1).astype(raw.dtype), p.ik, f.eps)
        blocks = mx.slice_update(blocks, turn(b, angles(starts)).astype(F), at[None], (0,))
        if sparse:                                                   # from here on it is fastqwen's own text
            B = blocks.shape[0]
            iq = turn(_norm(i[:, :p.ih].transpose(1, 0, 2)[None], p.iq, f.eps), now)[0]
            score = mx.maximum(iq.astype(F) @ blocks.T, 0).sum(0)
            here = pos + mx.arange(L)[:, None]
            full = (here + 1) // r
            score = mx.where(mx.arange(B)[None] < full, score, -mx.inf)
            best = mx.argpartition(score, kth=-p.top, axis=-1)[:, -p.top:]
            on = mx.put_along_axis(mx.zeros((L, B), dtype=mx.bool_), best, mx.array(True), axis=-1)
            t = mx.arange(cap)[None]
            on = mx.broadcast_to(on[..., None], (L, B, r)).reshape(L, cap)
            mask = mx.logical_and(t <= here, mx.logical_or(full <= p.top, mx.logical_or(on, t >= full * r)))[None, None]
        o = mx.fast.scaled_dot_product_attention(q, K, V, scale=p.scale, mask=mask).transpose(0, 2, 1, 3).reshape(L, -1)
        return p.out(o * mx.sigmoid(gate)), (K, V, raw, blocks)
    return attention


class Text:
    """What the model has read of one conversation, and moments to which it can go back.
    ids: its tokens, with a picture's own number in the places of that picture. shifted: how far behind
    the count of tokens the true positions are (a picture has more tokens than positions)."""
    def __init__(self) -> None:
        self.ids: list[int] = []
        self.st = self.draft = None
        self.shifted = 0
        self.moments: list[tuple[int, Any, int]] = []                # tokens read, state, shifted


class Writer:
    """Prompts in, text out, on a loaded engine. Keeps three conversations, so that side questions
    (critic, feedback routing, two pictures compared both ways round) do not cost the main chat its memory."""
    BLOCK, KEEP, FAR, MOMENTS = 1024, 3, 4096, 12
    engine, checker = "", None                                       # live_check.py: started with the first page, False = not here

    def __init__(self, s: Any, words: Any, stop: set[int], mark: int, eyes: Eyes | None = None) -> None:
        self.s, self.w, self.stop, self.mark = s, words, stop, mark  # mark: the token that begins a message
        self.eyes = eyes
        self.e, self.d, self.reader = s.e, s.d, s.e.reader
        self.loose = s.loose                                         # None: exact accepting
        self.texts: list[Text] = []                                  # the last used one is at the end
        self.brain, self.quick_loose, self.known = None, None, ""    # only /quick uses these

    # ---- /quick: the studio's writer (brain_fast.Brain) on the same engine
    def studio(self, name: str, args: list, back: int = 0) -> Any:
        """The studio steers token by token: start, more, rewind, push, ban, say. It has its own text and its own
        way of drawing words. A chat's memory stays in its Text, and write() sets its own way each time."""
        s = self.s
        if self.brain is None:
            from brain_fast import Brain
            old = s.loose
            s.loosen(self.w.bytes)                                   # good guesses may stand here, also where chats are exact
            self.quick_loose, s.loose, self.brain = s.loose, old, Brain(s, self.w, 0.4)
        b = self.brain
        if name in ("start", "memorise"):
            s.top_k, s.top_p, s.min_p, s.presence, s.repetition = 0, 1.0, 0.0, 0.0, 1.0
            s.loose, s.cand, s.pre = self.quick_loose, None, {}
        if back:
            b.unhand(back)
        if name == "end":
            b.ids, b.tails, b.snaps, b.anchors, b.started = [], [], [], [], False
            return None
        if name == "memorise":
            if args[0] != self.known:
                b.memorise(*args)
                self.known = args[0]
            return None
        if name not in ("start", "more", "rewind", "push", "ban", "say"):
            raise ValueError(f"no call named {name}")
        return getattr(b, name)(*args)

    # ---- one conversation in, another out: only references move
    def _in(self, t: Text) -> None:
        self.e.st = t.st
        if self.d is not None:
            self.d.K, self.d.V, self.d.pos, self.d.known = t.draft
        self.s.cand, self.s.pre = None, {}

    def _out(self, t: Text, ids: list[int]) -> None:
        t.ids, t.st, self.s.pre = ids, self.e.st, {}
        if self.d is not None:
            t.draft = self.d.K, self.d.V, self.d.pos, self.d.known

    def _back(self, t: Text, moment: tuple[int, Any, int]) -> None:
        self.e.restore(moment[1])
        if t.shifted != moment[2]:                                   # a picture has been read since
            self.e.st.S = shift(self.e.st.S, self.e.f.L, t.shifted - moment[2])
            t.shifted = moment[2]
        if self.d is not None:
            self.d.cut(moment[0])

    def _as_written(self, ids: list[int]) -> list[int]:
        """The same prompt with a past answer in the tokens it was written in. The template cuts an old answer into
        tokens anew and not always at the same places; from the first other cut on, all would be read again."""
        best, special = (0, 0), {*self.stop, self.mark}
        for t in self.texts:
            i = j = 0
            a, b, mine = b"", b"", t.ids
            while i < len(mine) and j < len(ids):
                if not a and not b and mine[i] == ids[j]:
                    i, j = i + 1, j + 1
                    if i > best[0]:
                        best, whole = (i, j), mine
                    continue
                left = len(a) <= len(b)
                if (mine[i] if left else ids[j]) in special or left and mine[i] < 0:
                    break
                if left:
                    a, i = a + self.w.bytes(mine[i]), i + 1
                else:
                    b, j = b + self.w.bytes(ids[j]), j + 1
                k = min(len(a), len(b))
                if a[:k] != b[:k]:
                    break
                a, b = a[k:], b[k:]
                if not a and not b and i > best[0]:
                    best, whole = (i, j), mine
        i, j = best
        return ids if i < 64 or ids[:j] == whole[:i] or j >= len(ids) else whole[:i] + ids[j:]

    def _find(self, ids: list[int], real: list[int], first: int) -> Text:
        """The conversation that shares most with this prompt, wound back to where they part.
        ids: as Text.ids; real: the tokens themselves; first: where the first picture begins."""
        best, at = None, 0
        for t in self.texts:
            k, most = 0, min(len(t.ids), len(ids) - 1)
            while k < most and t.ids[k] == ids[k]:
                k += 1
            here = k if k == len(t.ids) else max((m[0] for m in t.moments if m[0] <= k), default=0)
            if here > at:
                best, at = t, here
        if at < 64:                                                  # nothing to go on from
            self.texts = self.texts[-(self.KEEP - 1):]
            t, k = Text(), min(64, len(ids) - 1, first)
            _, f = self.e.start(real[:k])
            if self.d is not None:
                self.d.start()
                self.d.read(f)
            self.s.cand, self.s.pre = None, {}
            self._out(t, ids[:k])
            self.texts.append(t)
            return t
        t, self.texts = best, [x for x in self.texts if x is not best]
        self._in(t)
        if len(t.ids) - at > self.FAR:                               # the old end may be wanted again: go on with a copy
            self.texts, old, t = [t], t, Text()
            t.moments, t.shifted = [m for m in old.moments if m[0] <= at], old.shifted
            self.e.st = self.e.copy().st
            if self.d is not None:
                d = self.d.copy()
                self.d.K, self.d.V = d.K, d.V
        if at < len(best.ids):
            self._back(t, next(m for m in t.moments if m[0] == at))
            t.moments = [m for m in t.moments if m[0] <= at]
        self._out(t, ids[:at])
        self.texts.append(t)
        return t

    def _moment(self, t: Text, at: int) -> None:
        if t.moments and t.moments[-1][0] >= at:
            return
        t.moments.append((at, self.e.snap(), t.shifted))
        if len(t.moments) > self.MOMENTS:
            del t.moments[3]                                         # the first ones and the last ones are the useful ones

    def _spans(self, seen: list[Seen], at: int) -> list[tuple[int, int, list[Seen]]]:
        """Pieces that hold pictures. Each ends where a block of the attention index ends, so that no
        block with a picture's positions is left open for the text that follows."""
        r, out = self.e.f.ratio, []
        for p in seen:
            if p.at < at:
                continue
            end = -(-p.end // r) * r
            if out and p.at < out[-1][1]:
                a, _, more = out.pop()
                out.append((a, end, [*more, p]))
            else:
                out.append((p.at, end, [p]))
        return out

    def _see(self, t: Text, real: list[int], a: int, b: int, seen: list[Seen], tell: Callable) -> list:
        """Reads tokens a..b with the pictures in them, in the reader's own blocks -> the drafter's taps"""
        import copy
        import mlx.core as mx
        import numpy as np
        f, r = self.e.f, self.e.f.ratio
        spot, rows, at, now = [], [], a, a                           # now: the position of the next token
        for p in [*seen, None]:
            to = b if p is None else p.at
            if to > at:                                              # plain text
                spot.append(np.broadcast_to(np.arange(now, now + to - at), (3, to - at)))
                rows.append(f.embed(mx.array(real[at:to], dtype=mx.int32)))
                now += to - at
            if p is not None:
                y, x = np.divmod(np.arange(p.rows * p.cols), p.cols)
                spot.append(np.stack([0 * y, y, x]) + now)
                rows.append(p.embeds)
                now, at = now + max(p.rows, p.cols), p.end
        spot = np.concatenate(spot, axis=1)
        rows = mx.concatenate([x.astype(f.dtype) for x in rows])
        head = np.broadcast_to(np.arange(a // r * r, a), (3, a % r))  # the open block in front is text: tokens are positions
        first, spot = a - a % r, np.concatenate([head, spot], axis=1)
        st, taps, at = self.reader.close(self.e.st), [], a
        for size, k in self.reader.pieces(b - a):
            pad = lambda n: np.minimum(n, b - 1) - first
            here = spot[:, pad(np.arange(at, at + size))]
            starts = spot[:, pad((at // r + np.arange((size + r - 2) // r + 1)) * r)]
            E = mx.concatenate([rows[at - a:at - a + k], mx.broadcast_to(rows[-1:], (size - k, rows.shape[1]))])
            g, reader = copy.copy(f), copy.copy(self.reader)
            g.embed, reader.f = (lambda _, E=E: E), g
            g.attention = seeing_attention(f, mx.array(here.astype(np.int32)), mx.array(starts.astype(np.int32)))
            f.grow(st, st.n + size + f.room)
            sparse, S, st.S = (st.n + size) // r > f.top, st.S, None
            toks = mx.array(real[at:at + k] + [real[b - 1]] * (size - k), dtype=mx.int32)
            tap, S, pos = reader.body(toks, S, st.pos, mx.array(k, dtype=mx.int32), sparse, self.e.taps)
            st = type(st)(**{**vars(st), "S": S, "pos": pos, "n": st.n + k})
            mx.eval(tap, st.S, st.pos)
            taps.append([x[:k] for x in tap])
            at += k
            tell(read=at, of=len(real))
        st.S = shift(st.S, f.L, b - now)                             # from here on tokens are positions again
        t.shifted += now - b
        self.e.st = st
        return [mx.concatenate(x) for x in zip(*taps)]

    def _read(self, t: Text, ids: list[int], real: list[int], seen: list[Seen], tell: Callable, halt: Callable) -> bool:
        """Everything but the last token, in blocks. Keeps a moment where messages begin."""
        import mlx.core as mx
        at, end = len(t.ids), len(ids) - 1
        spans = self._spans(seen, at)
        if spans and spans[-1][1] > end:
            raise Unseen("no text follows the picture")
        marks = [i for i in range(at + 1, end) if ids[i] == self.mark and not any(a < i < b for a, b, _ in spans)]
        some, wide = [], at
        for i in marks[:-1]:
            if i - wide >= 64:
                some.append(i)
                wide = i
        keep = {*some[:3], *some[-5:], *marks[-1:], *(b for _, b, _ in spans), end} - {at}
        stops = sorted(keep | {a for a, _, _ in spans} - {at})
        while at < end:
            if halt():
                return False
            span = next((x for x in spans if x[0] == at), None)
            if span:
                to = span[1]
                try:
                    f = self._see(t, real, *span, tell)
                except Exception as e:  # noqa: BLE001
                    raise Unseen(f"{type(e).__name__}: {e}") from e
            else:
                to = min(at + self.BLOCK, next(x for x in stops if x > at))
                f, self.e.st = self.reader.read(real[at:to], self.e.st, self.e.taps)
            if self.d is not None:
                self.d.feed(f)
            mx.eval(self.e.st.S, self.e.st.pos, *([self.d.K, self.d.V] if self.d is not None else []))
            at = to
            self._out(t, ids[:at])
            if at in keep:
                self._moment(t, at)
            tell(read=at, of=len(ids))
        return True

    def _pictures(self, ids: list[int], images: list[str], tell: Callable) -> tuple[list[int], list[int], list[Seen]]:
        """Makes room for every picture -> tokens, the same with a picture's number in its places, pictures.
        A picture that cannot be used is taken out, with a note."""
        a, pad, z = (self.w.encode(x)[0] for x in ("<|vision_start|>", "<|image_pad|>", "<|vision_end|>"))
        places = [i for i in range(1, len(ids) - 1) if ids[i - 1:i + 2] == [a, pad, z]]
        note = lambda why: tell(note=f"answering without a picture: {why}"[:500])
        if len(places) != len(images):
            note(f"{len(images)} pictures for {len(places)} places")
            images = []                                              # nobody knows which is which: none of them
        real, keys, seen, at = [], [], [], 0
        for n, i in enumerate(places):
            real += ids[at:i - 1]
            keys += ids[at:i - 1]
            at = i + 2
            if not images:
                continue
            try:
                if self.eyes is None:
                    raise RuntimeError("no vision weights")
                if len(places) - n > 16:
                    raise ValueError("more than 16 pictures; the last 16 are used")
                key, rows, cols, y = self.eyes.look(images[n])
            except Exception as e:  # noqa: BLE001
                note(f"{type(e).__name__}: {e}")
                continue
            seen.append(Seen(len(real) + 1, rows, cols, y))
            real += [a, *[pad] * (rows * cols), z]
            keys += [a, *[key] * (rows * cols), z]
        return real + ids[at:], keys + ids[at:], seen

    def _unfinished(self, ids: list[int]) -> bool:
        """ids: the assistant's message so far. True inside an open <html_file>, thoughts not counted."""
        text = b"".join(self.w.bytes(i) for i in ids)
        thought, end, shown = text.rpartition(b"</think>")
        return (bool(end) or b"<think>" not in text) and shown.rfind(b"<html_file") > shown.rfind(b"</html_file>")

    def _watch(self, begun: list[int], tell: Callable) -> Any:
        """Looks at the scripts of this answer while they are written, or None if it cannot."""
        if self.checker is False:
            return None
        try:
            import importlib.util
            if "live_check" not in sys.modules:
                spec = importlib.util.spec_from_file_location("live_check", Path(__file__).with_name("live_check.py"))
                sys.modules["live_check"] = module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
            self.checker = self.checker or sys.modules["live_check"].Checker(self.engine)
            return sys.modules["live_check"].Watch(self.checker, self.w.bytes, begun, self.s.lm.args.vocab_size)
        except Exception as e:  # noqa: BLE001
            self.checker = False
            tell(note=f"pages are not checked while they are written: {type(e).__name__}: {e}"[:300])
            return None

    def _look(self, watch: Any, end: bool, tell: Callable) -> dict | None:
        """A fault that the page has by now, see live_check.py. A breakdown of the check only ends the check."""
        try:
            return watch.look_on(end) if watch and self.checker else None
        except Exception as e:  # noqa: BLE001
            self.checker = False
            tell(note=f"the check of the page stopped: {type(e).__name__}: {e}"[:300])
            return None

    def _again(self, t: Text, ids: list[int], keys: list[int], at: int, ban: set[int], T: float, near: list) -> tuple:
        """Takes back everything from token `at` on and draws that one again -> the moment it went back to"""
        moment = max((m for m in [*t.moments, *near] if m[0] < at), key=lambda m: m[0])
        self._back(t, moment)
        t.moments, near[:] = [m for m in t.moments if m[0] <= moment[0]], [m for m in near if m[0] <= moment[0]]
        del ids[at:], keys[at:]
        k = at - moment[0]
        if k > 16:                                                   # further back than the last rounds: read up to there
            self._out(t, keys[:moment[0]])
            self._read(t, keys, ids, [], lambda **_: None, lambda: False)
            self.s.cand, k = None, 1
        y = self.s.again(ids, k, T, ban)
        ids.append(y)
        keys.append(y)
        return moment

    def write(self, ids: list[int], tell: Callable, halt: Callable, max_tokens: int,
              images: list[str] | None = None, **options: Any) -> dict:
        """Answers one prompt. If its pictures cannot be read, it is answered without them."""
        ids = list(ids)
        if not images:
            return self._write(ids, list(ids), [], tell, halt, max_tokens, **options)
        tell(read=0, of=len(ids))
        real, keys, seen = self._pictures(ids, images, tell)
        try:
            return self._write(real, keys, seen, tell, halt, max_tokens, **options)
        except Unseen as e:
            tell(note=f"answering without the pictures: {e}"[:500])
        for p in reversed(seen):
            del real[p.at - 1:p.end + 1]
        return self._write(real, list(real), [], tell, halt, max_tokens, **options)

    def _write(self, ids: list[int], keys: list[int], seen: list[Seen], tell: Callable, halt: Callable, max_tokens: int,
               temperature: float = 0.0, seed: int | None = None, live_check: bool = False, **sampling: Any) -> dict:
        import mlx.core as mx
        from brain_fast import spell
        s, T, t0 = self.s, float(temperature), time.perf_counter()
        T = 0.0 if T <= 0 else max(T, 0.01)                          # mlx_vlm's clamp_temperature
        plain = dict(top_k=0, top_p=1.0, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0)
        o = {**plain, **{k: v for k, v in sampling.items() if v is not None}}
        s.top_k, s.top_p, s.min_p = int(o["top_k"]), float(o["top_p"]), float(o["min_p"])
        s.presence, s.repetition = float(o["presence_penalty"]), float(o["repetition_penalty"])
        s.loose = None if s.penal() else self.loose                  # a penalty lowers the word just used, so that a wrong one
        s._zero()                                                    # beside it passes the loose test: with penalties accept exactly
        s.seed(int.from_bytes(os.urandom(4), "little") if seed is None else int(seed))
        s.fixed = None
        prompt = len(ids)
        if not seen:
            ids[:] = keys[:] = self._as_written(ids)
            prompt = len(ids)
        t = self._find(keys, ids, seen[0].at if seen else prompt)
        cached = len(t.ids) if t.moments or len(t.ids) > 64 else 0
        tell(read=len(t.ids), of=prompt)
        try:
            if not self._read(t, keys, ids, seen, tell, halt):
                return dict(done="cancel", n=0, p=prompt, cached=cached)
        except BaseException:
            self.texts.remove(t)                                     # nobody knows what it has read
            raise
        mx.clear_cache()
        s.ask = {}
        if hasattr(s.lookup, "start"):
            s.lookup.start(ids)
            s.ask = dict(cost=0.0, longest=15)
        t1, n, tail, why, read, last = time.perf_counter(), 0, b"", "length", prompt - 1, prompt - 1
        mine, redrawn = max((i for i in range(prompt) if ids[i] == self.mark), default=0), 0
        told, near, faults = prompt, [], []                          # tokens shown; the last rounds; what live_check took back
        watch = self._watch(ids[mine:], tell) if live_check else None
        if watch:
            self._moment(t, prompt - 1)                              # a short prompt was read without one
        try:
            while len(ids) - prompt < max_tokens:
                if halt():
                    why = "cancel"
                    break
                before = read, self.e.snap(), t.shifted
                new = s.turn(ids, T, max(0, max_tokens - (len(ids) - prompt) - 1), self.stop)
                ids += new
                keys += new
                if new[-1] in self.stop and redrawn < 3 and self._unfinished(ids[mine:-1]):
                    redrawn += 1                                     # the end of the answer inside the file: draw that token again
                    self._back(t, before)
                    del ids[-1], keys[-1]
                    read = len(ids)
                    new[-1] = s.again(ids, read - before[0], T, {*self.stop, self.mark})
                    ids.append(new[-1])
                    keys.append(new[-1])
                    tell(note=f"the answer ended inside an open <html_file> after {len(ids) - prompt - 1} tokens; going on ({redrawn} of 3)")
                elif len(new) <= s.stood:                            # it had read past the end of the answer
                    self._back(t, before)
                else:
                    read += len(new)
                over = lambda: ids[-1] in self.stop or len(ids) - prompt >= max_tokens
                if watch:
                    near = [*near[-11:], before]                     # 12 rounds, some 60 MB each
                    watch.add(new)
                while fault := self._look(watch, over(), tell):
                    at = mine + fault["at"]
                    faults.append((fault["line"], fault["msg"], self.w.bytes(ids[at]).decode("utf-8", "replace")))
                    before = self._again(t, ids, keys, at, {*fault["ban"], *self.stop, self.mark}, T, near)
                    read, last = len(ids) - 1, min(last, len(ids) - 1)
                    watch.back(fault["at"])
                    watch.add(ids[-1:])
                if self.checker is False:
                    watch = None                                     # it broke down: go on without it
                pieces, upto = [], len(ids) if watch is None or over() else max(told, mine + watch.shown)
                for token in ids[told:upto]:
                    n += 1
                    if token in self.stop:
                        why = "stop"
                        break
                    piece, tail = spell(tail, self.w.bytes(token))
                    if piece:
                        pieces.append((piece, n))
                    if n >= max_tokens:
                        break
                told = upto
                if pieces or watch is None:
                    tell(text=pieces, p=prompt, cached=cached)
                if why == "stop":
                    break
                if read - last >= 1024:
                    last = read
                    self._moment(t, read)
        except BaseException:
            self.texts.remove(t)
            raise
        if tail:
            tell(text=[(tail.decode("utf-8", "replace"), n)], p=prompt, cached=cached)
        if faults:
            tell(note=f"{len(faults)} times a syntax error was taken back while the page was written")
        if n:
            t.moments = [m for m in t.moments if m[0] < before[0]] + [before]
        self._out(t, keys[:read])
        mx.clear_cache()
        t2 = time.perf_counter()
        return dict(done=why, n=n, p=prompt, cached=cached, **({"faults": faults} if faults else {}), reading_s=round(t1 - t0, 2), writing_s=round(t2 - t1, 2),
                    tokens_a_second=round(n / max(1e-9, t2 - t1), 1), rounds=s.rounds, kept=round(s.kept / max(1, s.rounds), 2))


def long_select(attention: Any) -> None:
    """attention.py's block chooser holds one number per 4 tokens of room in threadgroup memory, of which
    there are 32 KB: enough for 16,384 tokens. For longer texts the numbers go into an ordinary buffer."""
    make = attention._k

    def _k(name: str, ins: list[str], outs: list[str], src: str) -> Any:
        if not name.startswith("select_") or int(name[7:]) <= 4096:
            return make(name, ins, outs, src)
        blocks = int(name[7:])
        wide = (blocks + 31) // 32 * 32
        old = "threadgroup float key[(NB + 31) / 32 * 32];", "if (full <= TOP) return;", "threadgroup_barrier(mem_flags::mem_threadgroup);"
        if not all(x in src for x in old):
            return make(name, ins, outs, src)
        src = src.replace(old[0], f"device float* key = keys + t * {wide};").replace(
            old[2], "threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);", 1)
        kernel = make(name + "_far", ins, [*outs, "keys"], src)

        def run(*, output_shapes: list, output_dtypes: list, **k: Any) -> list:
            import mlx.core as mx
            L = output_shapes[0][0]
            return kernel(output_shapes=[*output_shapes, (L, wide)], output_dtypes=[*output_dtypes, mx.float32], **k)[:1]
        return run
    attention._k = _k


def check_far(fast: Any, attention: Any, room: int) -> float:
    """Largest relative difference between the kernels and plain MLX for a text with this much room."""
    import mlx.core as mx
    p, T, f = next(p.a for p in fast.L if not p.linear), fast.dtype, mx.float32
    r = lambda *s, k: mx.random.normal(s, key=mx.random.key(k))
    n, L = room - 300, 8
    S = (r(1, p.KV, room, p.hd, k=1).astype(T), r(1, p.KV, room, p.hd, k=2).astype(T),
         r(room, p.idim, k=3).astype(T), r(room // p.ratio, p.idim, k=4).astype(f))
    pos, x = mx.array(n, dtype=mx.int32), r(L, fast.D, k=5).astype(T)
    old, _ = type(fast).attention(fast, p, x, S, pos, None, True)
    mx.eval(old)
    new, _ = attention.attention(p, x, tuple(a + 0 for a in S), pos, None, True, eps=fast.eps, old=fast.attention)
    return (mx.abs(new.astype(f) - old.astype(f)).max() / mx.abs(old.astype(f)).max()).item()


def open_writer(model: str, engine: str, drafter: str, accept: str, vision: str = "") -> Writer:
    sys.path.insert(0, engine)
    import spec
    spec.Spec = own_spec(spec)
    import brain_fast
    try:
        import attention
        long_select(attention)
    except Exception as e:  # noqa: BLE001 - only speed on long texts depends on it
        attention = None
        print("long texts stay on the old kernel:", e, file=sys.stderr, flush=True)
    brain = brain_fast.open_brain(model, drafter, fast=engine, lookup=engine, temperature=0.7, exact=accept != "loose")
    if brain.s.e.reader is None:
        raise RuntimeError("the engine's prompt reader does not work here")
    if attention is not None and getattr(brain.s.e.f, "metal", False):
        for room in (32768, 65536, 131072):
            try:
                off = check_far(brain.s.e.f, attention, room)
            except Exception as e:  # noqa: BLE001
                off = 9.0
                print("long kernel:", str(e)[:200], file=sys.stderr, flush=True)
            if not off < 0.05:
                attention._bad["attention", room, True] = "wrong numbers"
            print(f"attention with room for {room} tokens: off by {off:.4f}", file=sys.stderr, flush=True)
        import mlx.core as mx
        mx.clear_cache()
    config = json.loads((Path(model) / "config.json").read_text(encoding="utf-8"))
    eos = config.get("eos_token_id")
    stop = {*brain.w.stop, *(eos if isinstance(eos, list) else [eos] if isinstance(eos, int) else [])}
    writer = Writer(brain.s, brain.w, stop, brain.w.encode("<|im_start|>")[0],
                    Eyes(model, vision) if vision else None)
    writer.engine = engine
    return writer


def serve(writer_of: Callable[[], Writer], lines: Any, out: Any, leave: Callable = os._exit) -> None:
    """One JSON line per message. {"id", "prompt", "max_tokens", ...} asks, {"stop": id} cancels.
    {"id", "studio": [name, args, back]} is one call of /quick, answered with {"id", "r"}.
    The end of the input means that the parent is gone: leave at once, whatever is running."""
    inbox: queue.Queue = queue.Queue()
    halted: set[int] = set()

    def tell(**m: Any) -> None:
        out.write(json.dumps(m) + "\n")
        out.flush()

    def listen() -> None:
        for line in lines:
            m = json.loads(line)
            halted.add(m["stop"]) if "stop" in m else inbox.put(m)
        leave(0)

    threading.Thread(target=listen, daemon=True).start()
    try:
        writer = writer_of()
    except Exception as e:  # noqa: BLE001
        tell(error=f"{type(e).__name__}: {e}"[:600])
        return
    tell(ready=True)
    while True:
        m = inbox.get()
        me, prompt = m.pop("id"), m.pop("prompt", "")
        try:
            if "studio" in m:
                tell(id=me, r=writer.studio(*m["studio"]))
                continue
            tell(id=me, **writer.write(writer.w.encode(prompt), lambda **k: tell(id=me, **k), lambda: me in halted, **m))
        except Exception as e:  # noqa: BLE001
            tell(id=me, error=f"{type(e).__name__}: {e}"[:600])


if __name__ == "__main__" and len(sys.argv) in (6, 7) and sys.argv[1] == "serve":
    import signal
    here = str(Path(__file__).resolve().parent)
    sys.path = [p for p in sys.path if p and str(Path(p).resolve()) != here]  # harness modules must not shadow others
    signal.signal(signal.SIGINT, signal.SIG_IGN)                              # Ctrl-C belongs to the parent
    real, sys.stdout = sys.stdout, sys.stderr                                 # prints of libraries are not messages
    serve(lambda: open_writer(*sys.argv[2:]), sys.stdin, real)
