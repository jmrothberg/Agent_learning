"""Per-session video cutscene generation pipeline (LTX-2.5 / Wan2.2).

Sibling of assets.py / sounds.py — same parse + cache + per-session-dir
pattern, but for short MP4 cutscene clips. The model can declare a
`<videos>` block in Phase A (or mid-session):

    <videos>
    [
      {"name": "intro",   "prompt": "slow push-in toward a dark castle at sunset, bats circling", "image": "key_castle", "seconds": 4},
      {"name": "victory", "prompt": "the hero raises the trophy, confetti falls, camera orbits",  "seconds": 4}
    ]
    </videos>

The optional `image` field names a generated ASSET from the same session
(key art) — the clip is then image-to-video seeded from that PNG, which
keeps cutscene art consistent with in-game sprites. Without `image` the
clip is text-to-video.

Backend: `scripts/generate_video.py` run as a SUBPROCESS (never imported)
so neither mlx nor torch video deps leak into the agent process:
  - macOS default: LTX-2.5 via `ltx-2-mlx` when local LTX weights AND
    the CLI exist (`~/Video_Models/LTX-2.5-MLX`). `/wan` or
    `VIDEO_ENGINE=wan` opts out to mlx-gen +
    `AbstractFramework/wan2.2-ti2v-5b-diffusers-8bit`.
  - Linux (NVIDIA CUDA):  diffusers WanPipeline in the main `.venv`
    (torch + diffusers are already installed by install_diffuser.sh),
    model `Wan-AI/Wan2.2-TI2V-5B-Diffusers`.

Fully optional. When no `<videos>` tag is emitted, OR no usable backend
is present, this module is a no-op and the agent proceeds without
cutscenes exactly as before.

Cost note: Wan ~3 min per 4s 832x480 clip on an M3 Ultra; LTX Q8 is
faster at 768x512 / 24 fps when installed. The per-turn cap is small
(4) and the prompt guidelines steer the model toward 2-4 clips per
session, cutscenes only.
"""

from __future__ import annotations

import hashlib
import json
import os as _os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]

# Per-clip duration in seconds (mapped to Wan's 4k+1 frame counts at
# 12 fps by scripts/generate_video.py). Cutscenes shorter than 2s feel
# like a glitch; longer than 8s costs >6 min of GPU per clip.
_DEFAULT_SECONDS = 4.0
_MIN_SECONDS = 2.0
_MAX_SECONDS = 8.0

# Hard cap so a chatty plan can't burn an hour of GPU. A full game
# (intro / death / victory / boss-reveal) fits in 4.
_MAX_VIDEOS_PER_TURN = 4

# Default model ids per backend — must match scripts/generate_video.py.
_MLX_MODEL_ID = "AbstractFramework/wan2.2-ti2v-5b-diffusers-8bit"
_DIFFUSERS_MODEL_ID = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
_LTX_MODEL_ID = "PocketAiHub/LTX-2.5-MLX"
_LTX_DIR_NAMES = (
    "LTX-2.5-MLX",
    "ltx-2.5-mlx-q8",
    "LTX-2.5-MLX-Q8",
    "ltx-2.5-mlx",
)

# Generation can legitimately take minutes per clip; kill runaways at 30.
_GEN_TIMEOUT_S = 1800

_VIDEOS_RE = re.compile(
    r"<videos>\s*(.*?)\s*</videos>", re.DOTALL | re.IGNORECASE,
)
# Truncated case — same tolerance pattern as assets.py / sounds.py.
_VIDEOS_OPEN_RE = re.compile(
    r"<videos>\s*(\[.*?)$", re.DOTALL | re.IGNORECASE,
)


def _extract_videos_body(reply: str) -> str | None:
    """Pull the body of a <videos>...</videos> block, tolerating a
    missing closing tag. Reasoning prose stripped first (a model that
    mentions `<videos>` in CoT would otherwise corrupt the parse)."""
    from assets import _strip_thinking
    reply = _strip_thinking(reply)
    m = _VIDEOS_RE.search(reply)
    if m:
        return m.group(1)
    m = _VIDEOS_OPEN_RE.search(reply)
    if m:
        return m.group(1)
    return None


def _try_repair_truncated_json_list(text: str) -> list[Any]:
    """Best-effort recovery of a JSON list whose stream was cut off.
    Same shape as sounds.py's helper."""
    text = text.rstrip().rstrip(",").rstrip()
    if text.endswith("]"):
        return []
    last_brace = text.rfind("}")
    if last_brace < 0:
        return []
    candidate = text[: last_brace + 1] + "]"
    try:
        obj = json.loads(candidate)
        return obj if isinstance(obj, list) else []
    except Exception:
        return []


def _parse_seconds(raw: Any) -> float:
    """Accept int, float, or numeric string; clamp to [_MIN, _MAX]."""
    try:
        s = float(raw)
    except Exception:
        return _DEFAULT_SECONDS
    if s != s:  # NaN
        return _DEFAULT_SECONDS
    return max(_MIN_SECONDS, min(_MAX_SECONDS, s))


def parse_videos_block(reply: str) -> list[dict]:
    """Extract the JSON list inside <videos>...</videos>.

    Tolerant of fenced ```json wrappers AND truncated streams.

    Returns [] if no <videos> opener is present or recovery fails.
    Each returned dict has keys: name (str), prompt (str),
    seconds (float), image (str | None — session asset name to seed
    image-to-video). Specs missing a prompt are dropped; a missing
    name auto-fills as `video_<i>`.
    """
    if not reply:
        return []
    body = _extract_videos_body(reply)
    if body is None:
        return []
    body = body.strip()
    body = re.sub(r"^```(?:json|JSON)?\s*\n", "", body)
    body = re.sub(r"\n?```$", "", body).strip()
    try:
        obj = json.loads(body)
    except Exception:
        obj = _try_repair_truncated_json_list(body)
    if not isinstance(obj, list):
        return []
    out: list[dict] = []
    # Dedupe by (normalized prompt, seconds, image) — protects against
    # numbered-variant template spam, mirroring assets/sounds.
    seen_keys: set[tuple[str, float, str]] = set()
    for i, item in enumerate(obj):
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or f"video_{i + 1}").strip()
        prompt = str(item.get("prompt") or "").strip()
        if not name or not prompt:
            continue
        # "duration" accepted as an alias for "seconds" — models copy the
        # <sounds> schema key (observed live, 20260611 snake-cutscene run).
        seconds = _parse_seconds(
            item.get("seconds", item.get("duration", _DEFAULT_SECONDS))
        )
        image = str(item.get("image") or "").strip() or None
        norm_prompt = " ".join(prompt.lower().split())
        key = (norm_prompt, round(seconds, 1), image or "")
        if key in seen_keys:
            continue
        seen_keys.add(key)
        out.append({
            "name": name, "prompt": prompt,
            "seconds": seconds, "image": image,
        })
        if len(out) >= _MAX_VIDEOS_PER_TURN:
            break
    return out


def _cache_key(model_id: str, prompt: str, seconds: float, image_sig: str) -> str:
    """sha256 of (model, normalized prompt, seconds, image signature)."""
    norm_prompt = " ".join(prompt.strip().lower().split())
    norm = f"{model_id}|{norm_prompt}|{seconds:.1f}|{image_sig}"
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:32]


_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_-]")


def _safe_filename(name: str) -> str:
    """Clean a clip name for filesystem use. Caps at 48 chars."""
    cleaned = _SAFE_NAME_RE.sub("_", name).strip("_")
    return cleaned[:48] or "video"


# ---------------------------------------------------------------------------
# Backend probe + subprocess generator
# ---------------------------------------------------------------------------


def _mlxgen_path() -> Path:
    """Location of the mlxgen CLI in the dedicated video venv."""
    venv = Path(_os.environ.get("VIDEO_VENV", _REPO_ROOT / ".venv-video"))
    return venv / "bin" / "mlxgen"


def _looks_like_model_dir(path: Path) -> bool:
    """True when `path` is a non-empty directory (HF snapshot or local pack)."""
    if not path.is_dir():
        return False
    try:
        next(path.iterdir())
    except StopIteration:
        return False
    return True


def _video_models_roots() -> list[Path]:
    """Scan roots for video weights: VIDEO_MODELS_DIR then ~/Video_Models.

    Sibling of ~/MLX_Models (LLMs) and ~/Diffusion_Models (sprites).
    Never walks MLX_MODELS_DIR — that path is for coder/VLM weights only.
    """
    roots: list[Path] = []
    extra = (_os.environ.get("VIDEO_MODELS_DIR") or "").strip()
    if extra:
        for part in extra.split(":"):
            p = Path(part).expanduser()
            if p.is_dir() and p not in roots:
                roots.append(p)
    default = Path.home() / "Video_Models"
    if default.is_dir() and default not in roots:
        roots.append(default)
    return roots


def ltx_bin() -> Path | None:
    """ltx-2-mlx CLI: VIDEO_LTX_BIN, .venv-ltx, video-models clone, PATH."""
    env = (_os.environ.get("VIDEO_LTX_BIN") or "").strip()
    if env:
        p = Path(env).expanduser()
        if p.is_file():
            return p
    venv = Path(_os.environ.get("VIDEO_VENV", _REPO_ROOT / ".venv-video"))
    cands: list[Path] = [
        _REPO_ROOT / ".venv-ltx" / "bin" / "ltx-2-mlx",
        venv / "bin" / "ltx-2-mlx",
    ]
    # Clone layout from the PocketAI LTX-2.5 README: ~/Video_Models/ltx-2-mlx
    for root in _video_models_roots():
        cands.append(root / "ltx-2-mlx" / ".venv" / "bin" / "ltx-2-mlx")
    for cand in cands:
        if cand.is_file():
            return cand
    found = shutil.which("ltx-2-mlx")
    return Path(found) if found else None


def find_ltx_model() -> str | None:
    """Local LTX dir, VIDEO_LTX_MODEL path/id, or None."""
    env = (_os.environ.get("VIDEO_LTX_MODEL") or "").strip()
    if env:
        p = Path(env).expanduser()
        if _looks_like_model_dir(p):
            return str(p)
        # HF id (org/name) — generate_video.py can pull it on first use.
        if "/" in env and not p.exists():
            return env
    for root in _video_models_roots():
        for name in _LTX_DIR_NAMES:
            cand = root / name
            if _looks_like_model_dir(cand):
                return str(cand)
    return None


def ltx_is_ready() -> bool:
    """Mac + ltx-2-mlx CLI + local weights directory."""
    if sys.platform != "darwin":
        return False
    if ltx_bin() is None:
        return False
    model = find_ltx_model()
    if not model:
        return False
    return Path(model).expanduser().is_dir()


def resolve_video_engine() -> str:
    """`ltx` or `wan`. VIDEO_ENGINE / TUI `/ltx` `/wan` pin.

    Mac default is LTX-2.5 when local weights AND the `ltx-2-mlx` CLI
    are present. `/wan` or VIDEO_ENGINE=wan opts out. Linux has no
    LTX-2.5-MLX runtime here — forced `/ltx` falls back to wan.
    """
    forced = (_os.environ.get("VIDEO_ENGINE") or "").strip().lower()
    if forced == "wan":
        return "wan"
    if forced == "ltx":
        if sys.platform != "darwin":
            return "wan"
        return "ltx"
    if sys.platform == "darwin" and ltx_is_ready():
        return "ltx"
    return "wan"


def video_clip_params(
    seconds: float, engine: str | None = None,
) -> tuple[int, int, int, int]:
    """(frames, fps, width, height) for the active video engine."""
    eng = engine or resolve_video_engine()
    if eng == "ltx":
        # LTX VAE is 8x temporal — frames must be 8k+1. 24 fps.
        frames = int(round(float(seconds) * 24 / 8.0)) * 8 + 1
        frames = max(25, min(193, frames))
        return frames, 24, 768, 512
    # Wan VAE is 4x temporal — frames must be 4k+1. 12 fps cinematic.
    frames = int(round(float(seconds) * 12 / 4.0)) * 4 + 1
    frames = max(17, min(97, frames))
    return frames, 12, 832, 480


def ltx_install_hint() -> str:
    """Printed by /ltx when the Mac LTX backend is not ready."""
    return (
        "LTX-2.5 is not ready. On Apple Silicon: (1) agree to the license at "
        "https://huggingface.co/PocketAiHub/LTX-2.5-MLX  (2) download weights: "
        "hf download PocketAiHub/LTX-2.5-MLX --local-dir ~/Video_Models/LTX-2.5-MLX  "
        "(3) install the 2.5-capable CLI (not stock LTX-2.3): clone "
        "https://github.com/dgrauet/ltx-2-mlx , uv sync, put `ltx-2-mlx` on PATH "
        "or in .venv-ltx/bin/ (or set VIDEO_LTX_BIN). PocketAI Q8 is the fast "
        "catalog pick; BF16 is the high-memory reference. Then /ltx again."
    )


def default_video_model_id() -> str:
    """Model id used by the active engine (env override wins per engine)."""
    if resolve_video_engine() == "ltx":
        found = find_ltx_model()
        if found:
            return found
        return _LTX_MODEL_ID
    env = (_os.environ.get("VIDEO_MODEL") or "").strip()
    if env:
        return env
    return _MLX_MODEL_ID if sys.platform == "darwin" else _DIFFUSERS_MODEL_ID


class VideoGenerator:
    """Subprocess wrapper around scripts/generate_video.py.

    Unlike the image/audio generators (in-process diffusers), video
    generation always runs in a child process: on macOS the actual
    model lives in `.venv-video` (mlx-gen pins its own mlx), and on
    Linux keeping Wan's ~10 GB of VRAM out of the agent process means
    the weights are released the moment a clip finishes.
    """

    def __init__(self) -> None:
        self._last_error: str | None = None
        self.last_stats: list[dict[str, Any]] = []

    def generate(
        self,
        prompt: str,
        out_path: Path,
        *,
        seconds: float = _DEFAULT_SECONDS,
        image_path: Path | None = None,
    ) -> str | None:
        """Run one clip. Returns str(out_path) on success, None on
        failure (with `_last_error` set)."""
        self._last_error = None
        frames, fps, width, height = video_clip_params(seconds)
        cmd = [
            sys.executable,
            str(_REPO_ROOT / "scripts" / "generate_video.py"),
            "--prompt", prompt,
            "--out", str(out_path),
            "--frames", str(frames),
            "--fps", str(fps),
            "--width", str(width),
            "--height", str(height),
        ]
        if image_path is not None:
            cmd += ["--image", str(image_path)]
        # Crash-hardening (2026-06-14): write the subprocess output to a
        # per-clip .gen.log FILE instead of an inherited capture pipe. mlx-gen
        # streams a large tqdm progress bar to stdout; with a captured pipe, if
        # the parent chat process goes away mid-clip (e.g. a macOS memory-
        # pressure jetsam kill — confirmed in JetsamEvent-2026-06-14-125300),
        # the pipe's read end closes and mlx-gen dies with BrokenPipeError. A
        # real file is immune to that AND leaves a persistent per-clip log with
        # the REAL error instead of a misleading broken pipe.
        log_path = Path(out_path).with_suffix(".gen.log")
        try:
            with open(log_path, "w", encoding="utf-8") as logf:
                proc = subprocess.run(
                    cmd, stdout=logf, stderr=subprocess.STDOUT,
                    timeout=_GEN_TIMEOUT_S, cwd=str(_REPO_ROOT),
                )
        except subprocess.TimeoutExpired:
            self._last_error = f"video generation timed out after {_GEN_TIMEOUT_S}s"
            return None
        except Exception as e:
            self._last_error = f"{type(e).__name__}: {e!s}"
            return None
        if proc.returncode != 0 or not Path(out_path).exists():
            try:
                tail = "\n".join(
                    log_path.read_text(encoding="utf-8", errors="replace")
                    .strip().splitlines()[-6:]
                )
            except Exception:
                tail = ""
            self._last_error = (
                f"generate_video.py rc={proc.returncode}: {tail[:400]}"
            )
            return None
        return str(out_path)


def video_backend_status() -> tuple[bool, str]:
    """(usable, human reason) for the video backend on this machine."""
    engine = resolve_video_engine()
    if engine == "ltx":
        exe = ltx_bin()
        model = find_ltx_model()
        local = bool(model) and Path(model).expanduser().is_dir()
        if exe is None:
            return False, "ltx-2-mlx CLI not found — " + ltx_install_hint()
        if not local:
            return False, (
                "LTX weights not found under ~/Video_Models — " + ltx_install_hint()
            )
        return True, f"ltx-2-mlx at {exe} model={model}"
    if sys.platform == "darwin":
        exe = _mlxgen_path()
        if exe.exists():
            return True, f"mlx-gen at {exe}"
        return False, (
            f"mlxgen not found at {exe} — run ./scripts/setup.sh (or: "
            "python3 -m venv .venv-video && .venv-video/bin/pip install -U mlx-gen)"
        )
    import importlib.util as _iu
    if _iu.find_spec("torch") is None or _iu.find_spec("diffusers") is None:
        return False, (
            "torch/diffusers not installed — run ./scripts/install_diffuser.sh"
        )
    return True, "diffusers WanPipeline (CUDA)"


def try_load_video_generator() -> Any:
    """Return a VideoGenerator when a backend is usable, else None.
    Cheap — no model load happens here (the subprocess loads weights
    per batch)."""
    usable, _reason = video_backend_status()
    if not usable:
        return None
    return VideoGenerator()


# ---------------------------------------------------------------------------
# Batch generation (mirrors generate_sounds)
# ---------------------------------------------------------------------------


def generate_videos(
    specs: list[dict],
    session_dir: Path | str,
    *,
    cache_dir: Path | str | None = None,
    video_generator: Any = None,
    asset_paths: dict[str, Path] | None = None,
    model_id: str | None = None,
) -> dict[str, Path]:
    """Generate one MP4 per spec and return {name: absolute_path}.

    `specs` come from `parse_videos_block`. Each is
    {name, prompt, seconds, image}. The `image` field names a session
    ASSET (looked up in `asset_paths`) used as the image-to-video first
    frame; unknown / missing image names degrade to text-to-video
    rather than failing the clip.

    Cache strategy: each (model, prompt, seconds, image signature)
    hashes to a key under `cache_dir`; cache hits hard-link (or copy)
    to a stable per-session path inside `session_dir` so the HTML
    file's `<video src>` references stay relative and predictable.

    `video_generator` is dependency-injected for tests. When None we
    attempt `try_load_video_generator()`; if THAT also returns None the
    function returns {} silently — the agent should log + proceed.
    """
    if not specs:
        return {}
    session_dir = Path(session_dir)
    session_dir.mkdir(parents=True, exist_ok=True)
    if cache_dir is None:
        cache_root = Path(session_dir).parent / "_video_cache"
    else:
        cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)

    if video_generator is None:
        video_generator = try_load_video_generator()
    if video_generator is None:
        return {}
    mid = model_id or default_video_model_id()

    out: dict[str, Path] = {}
    video_stats: list[dict[str, Any]] = []
    for spec in specs:
        import time
        t0 = time.time()
        name = _safe_filename(spec["name"])
        prompt = spec["prompt"]
        seconds = float(spec.get("seconds", _DEFAULT_SECONDS))
        image_name = spec.get("image")
        # Resolve the seed image: a session asset name (preferred) or a
        # path that exists on disk. Unknown name → degrade to T2V.
        image_path: Path | None = None
        if image_name:
            cand = (asset_paths or {}).get(str(image_name))
            if cand is None:
                # also accept the filesystem-safe variant of the name
                cand = (asset_paths or {}).get(_safe_filename(str(image_name)))
            if cand is not None and Path(cand).exists():
                image_path = Path(cand)
            elif Path(str(image_name)).exists():
                image_path = Path(str(image_name))
        if image_path is not None:
            try:
                st = image_path.stat()
                image_sig = f"{st.st_size}:{int(st.st_mtime)}"
            except OSError:
                image_sig = "missing"
        else:
            image_sig = ""
        key = _cache_key(mid, prompt, seconds, image_sig)
        cache_path = cache_root / f"{name}__{key[:6]}.mp4"
        target_path = session_dir / f"{name}.mp4"
        stat: dict[str, Any] = {
            "name": name,
            "prompt": prompt[:140],
            "seconds": seconds,
            "image": str(image_name or ""),
            "i2v": image_path is not None,
            "cache_hit": False,
            "gen_seconds": 0.0,
            "engine": resolve_video_engine(),
            "model_id": mid,
        }
        if cache_path.exists():
            _link_or_copy(cache_path, target_path)
            out[name] = target_path.resolve()
            stat["cache_hit"] = True
            stat["gen_seconds"] = round(time.time() - t0, 3)
            video_stats.append(stat)
            try:
                video_generator.last_stats = list(video_stats)  # type: ignore[attr-defined]
            except Exception:
                pass
            continue
        gen_path = _safe_generate(
            video_generator, prompt, target_path,
            seconds=seconds, image_path=image_path,
        )
        if gen_path is None:
            real_err = getattr(video_generator, "_last_error", None)
            stat["error"] = (
                f"video backend failed: {real_err}" if real_err else
                "video backend returned None (no exception captured)"
            )
            stat["gen_seconds"] = round(time.time() - t0, 3)
            video_stats.append(stat)
            try:
                video_generator.last_stats = list(video_stats)  # type: ignore[attr-defined]
            except Exception:
                pass
            continue
        try:
            import shutil
            # The generator wrote straight to target_path; copy into the
            # cache so a re-run (or another session) gets it for free.
            shutil.copy2(target_path, cache_path)
            out[name] = target_path.resolve()
            stat["bytes"] = target_path.stat().st_size
        except Exception as e:
            stat["error"] = f"{type(e).__name__}: {str(e)[:120]}"
        finally:
            stat["gen_seconds"] = round(time.time() - t0, 3)
            video_stats.append(stat)
            try:
                video_generator.last_stats = list(video_stats)  # type: ignore[attr-defined]
            except Exception:
                pass
    try:
        video_generator.last_stats = video_stats  # type: ignore[attr-defined]
    except Exception:
        pass
    return out


def _safe_generate(
    gen: Any,
    prompt: str,
    out_path: Path,
    *,
    seconds: float,
    image_path: Path | None,
) -> str | None:
    """Wrap VideoGenerator.generate() so one failure doesn't poison the
    batch. Stamps `gen._last_error` with the real traceback."""
    try:
        return gen.generate(
            prompt, out_path, seconds=seconds, image_path=image_path,
        )
    except Exception as e:
        import traceback as _tb
        try:
            gen._last_error = (
                f"_safe_generate caught {type(e).__name__}: {e!s} | "
                f"trace: {_tb.format_exc().splitlines()[-3:]}"
            )
        except Exception:
            pass
        return None


def _link_or_copy(src: Path, dst: Path) -> None:
    """Hardlink first (free); fall back to copy. Same as assets.py."""
    try:
        if dst.exists():
            try:
                dst.unlink()
            except Exception:
                return
        try:
            dst.hardlink_to(src)
            return
        except (OSError, AttributeError):
            pass
        import shutil
        shutil.copy2(src, dst)
    except Exception:
        pass


def _filter_existing_videos(video_paths: dict[str, Path]) -> dict[str, Path]:
    """Drop entries whose MP4 isn't on disk so the page never gets
    file:// paths to nonexistent video."""
    kept: dict[str, Path] = {}
    for name, path in video_paths.items():
        try:
            if Path(path).exists():
                kept[name] = path
        except Exception:
            pass
    return kept


def render_video_paths_block(
    video_paths: dict[str, Path],
    session_html_path: Path | str,
    *,
    pending: bool = False,
) -> str:
    """Build the injection block listing generated cutscene paths.

    Paths are resolved relative to the directory of the HTML file. The
    loader pattern is the one proven in dragons-lair-deluxe.html: ONE
    absolutely-positioned <video> overlay covering the canvas, played
    by name at phase changes, skippable on any key, and the game must
    NEVER stall when a clip is missing or fails to start.
    """
    if not video_paths:
        return ""
    if not pending:
        video_paths = _filter_existing_videos(video_paths)
    if not video_paths:
        return ""
    html_dir = Path(session_html_path).resolve().parent
    lines = [
        ("================ GENERATED CUTSCENE VIDEOS (pending — generating now) ================"
         if pending else
         "================ GENERATED CUTSCENE VIDEOS ================"),
        ("These MP4 paths are reserved and will exist before the browser test. "
         "Wire the overlay NOW."
         if pending else
         "Wan2.2 generated these MP4 cutscene clips and saved them next"),
        ("Do not invent other names."
         if pending else
         "to your HTML file. Play them as full-screen overlays at the"),
        "matching moments (intro on start, death clip on life lost,",
        "victory on win, ...). They have NO audio track.",
        "",
        "ULTRA IMPORTANT — pattern you MUST follow:",
        "",
        "  <!-- in <body>, positioned over the canvas: -->",
        "  <video id=\"cut\" muted playsinline preload=\"auto\"",
        "         style=\"position:absolute;inset:0;width:100%;height:100%;",
        "                object-fit:cover;display:none\"></video>",
        "",
        "  // play a cutscene by name; onDone continues the game.",
        "  const CUTS = {",
    ]
    for name, path in video_paths.items():
        try:
            rel = Path(path).resolve().relative_to(html_dir)
        except ValueError:
            rel = path
        lines.append(f"    {name}: './{rel}',")
    lines += [
        "  };",
        "  const vid = document.getElementById('cut');",
        "  let cutDone = null;",
        "  function playCut(name, onDone) {",
        "    const src = CUTS[name];",
        "    if (!src) { onDone(); return; }      // unknown -> skip",
        "    cutDone = onDone;",
        "    vid.onended = endCut; vid.onerror = endCut;",
        "    vid.src = src; vid.style.display = 'block';",
        "    vid.play().catch(endCut);            // missing/blocked -> skip",
        "  }",
        "  function endCut() {",
        "    if (!cutDone) return;",
        "    vid.style.display = 'none'; vid.pause();",
        "    const f = cutDone; cutDone = null; f();",
        "  }",
        "  // any key skips a running cutscene:",
        "  window.addEventListener('keydown', () => { if (cutDone) endCut(); });",
        "",
        "HARD RULES: the game must NEVER stall waiting on a video —",
        "every failure path (missing file, autoplay blocked, decode",
        "error) must call the same onDone continuation. Keep gameplay",
        "rendering on the canvas; the <video> overlay is ONLY for",
        "cutscene moments.",
        "",
        "Available cutscenes — name → relative path:",
    ]
    for name, path in video_paths.items():
        try:
            rel = Path(path).resolve().relative_to(html_dir)
        except ValueError:
            rel = path
        lines.append(f"  - {name}: ./{rel}")
    lines.append(
        "==========================================================="
    )
    return "\n".join(lines)
