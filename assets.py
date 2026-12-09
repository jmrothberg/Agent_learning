"""Per-session asset generation pipeline (Z-Image-Turbo, no server).

The model can declare an `<assets>` block in Phase A:

    <assets>
    [
      {"name": "ship",     "prompt": "pixel-art retro arcade spaceship facing right, transparent background"},
      {"name": "asteroid", "prompt": "pixel-art irregular grey rocky asteroid, transparent bg", "size": "64x64"},
      {"name": "explosion","prompt": "pixel-art orange explosion sprite, transparent bg",       "size": 96}
    ]
    </assets>

If a CUDA GPU + the user's local `Colossal_Cave/diffusion_manager.py`
are reachable, this module:

  1. Parses the JSON list out of the planning reply.
  2. Lazy-loads `ImageGenerator(model_id="Z-Image-Turbo")` (free until
     the first call — the import + pipeline init only happen if the
     model actually requested assets).
  3. Generates each missing PNG (cache hit by sha256 of (model, prompt,
     size) so re-runs are free).
  4. Saves PNGs next to the HTML (`games/<NAME>/<name>.png`). Legacy
     sessions still use `games/<stem>_assets/<name>.png`.

Fully optional. When no `<assets>` tag is emitted, OR no GPU /
diffusion_manager is reachable, this module is a no-op and the agent
proceeds with procedural drawing exactly as before.

Generation strategy: Z-Image-Turbo natively renders 768×768 in ~2-4 s
per image (8-step turbo). We always generate at native and downscale
with PIL Lanczos to the per-asset target size. Default target 128 px
square — small enough to be a sprite, big enough to look decent.

--- /640png atlas packing — the clear rules ---------------------------------

`/640png` (JMR V1 native) does NOT save one PNG per `<assets>` name. Related
poses are packed onto ONE `STEM-N.png` strip so the FPGA loads fewer files,
fewer `Image` objects, and does less SRAM traffic. See `jmr_atlas_group_key`,
`jmr_atlas_layout`, `materialize_jmr_png_sheets`.

1. **Sheet cap is a FILE cap, not a per-sheet sprite cap.** At most
   `JMR_PNG_MAX_SHEETS` (16) PNG files total. A sheet with 8 frames is one
   file just like a sheet with 1 frame — there is no "N sprites per sheet"
   ceiling. Adding frames to a strip only makes that ONE file wider.
2. **Pose cap.** At most `JMR_PNG_MAX_FRAMES` (64) individual pose images are
   generated per session, THEN folded onto ≤16 sheets. This is the real
   per-turn `<assets>` cap in `/640png` mode. (Raised 48→64 2026-09-03: a
   6-piece-type/2-color chess roster needing idle+walk+lift+slam (4 poses)
   for EVERY type is 48 exactly — zero slack for extras like promotion.)
3. **Grouping = subject prefix (text before the first `_`), never a pose
   vocabulary.** `hero_idle` + `hero_walk1` → stem `hero` → ONE strip, frames
   left-to-right in declaration order. `big_grab` + `big_win` → `big`, even
   though "grab"/"win" are words no fixed list would have. `hero` and `creep`
   do NOT share a prefix → separate sheets; likewise `pawn` vs `king`. Name
   assets `<subject>_<pose>` and grouping follows for any game.
   Then each batch is **split by source pixel size**: cells pad to the
   largest frame, so a 512px asset never shares a strip with 64px sprites
   (that would bloat every cell and draw the small art at the padded size).
4. **Cost driver is cell size (pixels), not frame count.** A strip is
   `cell_w * frame_count` wide. In `/640png`, `"size"` is on-screen px
   (`blitSpr` draws 1:1) — pick how many fit across the playfield; a big
   cell costs on every frame (8×512 → 4096px-wide strip). Per-title sizes
   live in `prompt_library.jsonl` (`On-screen sizes:`). A single still
   (no pose suffix) may use a larger size when the playfield needs it.
5. **Draw contract:** the game crops with 9-arg `drawImage` (or the injected
   `blitSpr` helper) — `sx = frameIndex * cellW` — never treats the whole
   strip as one sprite. `render_jmr_png_paths_block` emits the exact frame
   index table so the model never has to guess `sx`.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Literal

# Per-asset default target size, chosen PER PROMPT (2026-05-31): a prompt that
# asks for high-resolution / detailed art defaults to 768 (the diffuser's
# native size — no downscaling, maximum detail); everything else defaults to
# 512 (plenty for most sprites, and ~2.25× faster to generate than 768 — a
# blanket 768 made every project's asset gen slow, e.g. 27 sprites took 7 min).
# A 128-px postage-stamp default was the original mistake (2026-05-23). Always
# overridable per-asset via "size":"32x32" / "size":256 for HUD icons etc.
_DEFAULT_TARGET_SIZE = 512   # back-compat alias; the lo-res default
_LORES_DEFAULT_SIZE = 512
_HIRES_DEFAULT_SIZE = 768
_HIRES_CUES = (
    "high-res", "high res", "hi-res", "hires", "high resolution",
    "high-resolution", "high fidelity", "detailed", "hd", "4k",
    "realistic", "cinematic", "photoreal",
)


def _default_size_for_prompt(prompt: str) -> int:
    """768 when the prompt asks for high-res/detailed art, else 512. Lets a
    'highest resolution' goal get native-size sprites while a plain arcade
    sprite stays fast — without a blanket slowdown for every project."""
    lo = (prompt or "").lower()
    return _HIRES_DEFAULT_SIZE if any(c in lo for c in _HIRES_CUES) else _LORES_DEFAULT_SIZE

# Where Z-Image-Turbo's weights live on disk. Cross-platform — works on
# Linux (Models_Diffusers convention) and macOS (Diffusion_Models
# convention). Override per-machine via DIFFUSION_MODELS_DIR.
#
# Search order — first existing directory wins:
#   1. $DIFFUSION_MODELS_DIR env var (preferred override)
#   2. Platform default bases (see _default_model_search_dirs):
#      Hidden ~/.Diffusion_Models and ~/.Models_Diffusers are tried before
#      visible ~/Diffusion_Models / ~/Models_Diffusers.
#      macOS checks Diffusion_Models* before Models_Diffusers*; Linux the opposite.
#   3. /data/Diffusion_Models   (Linux beast — large local weight tree;
#                                 skipped on macOS where this path absent)
#   4. /home/jonathan/Models_Diffusers   (legacy, kept so existing
#                                         setups don't break on update)
#   4. ./models_diffusers      (repo-relative — for portability when
#                               cloning fresh on a new machine)
#   5. HuggingFace fallback: `Tongyi-MAI/Z-Image-Turbo` is downloaded
#      to ~/.cache/huggingface/hub/ on first run if no local path
#      matches — no manual download needed.
#
# Model files are DATA, not code; they live outside the repo by design
# (5GB+) but the search code itself stays self-contained here.

import os as _os


def _default_model_search_dirs() -> list[str]:
    """Build the search list at import time. `~` is expanded so the
    list is concrete absolute paths plus one relative entry.

    Hidden ``~/.Diffusion_Models`` / ``~/.Models_Diffusers`` are tried
    before visible siblings so dot-prefixed weight trees win first.

    On macOS, Diffusion_Models* precedes Models_Diffusers*; Linux uses
    the opposite preference.
    """
    home = _os.path.expanduser("~")
    dot_dm = _os.path.join(home, ".Diffusion_Models")
    dot_md = _os.path.join(home, ".Models_Diffusers")
    diffusion_models = _os.path.join(home, "Diffusion_Models")
    models_diffusers = _os.path.join(home, "Models_Diffusers")
    if sys.platform == "darwin":
        home_bases = [dot_dm, diffusion_models, dot_md, models_diffusers]
    else:
        home_bases = [dot_md, models_diffusers, dot_dm, diffusion_models]
        # Linux workstation: weights live on /data or external data mount,
        # not under ~/. Only prepended on Linux — macOS order unchanged.
        for _linux_dm in (
            "/run/media/jm-rothberg/data/Diffusion_Models",
            "/run/media/jonathan/data/Diffusion_Models",
            "/data/Diffusion_Models",
        ):
            if _os.path.isdir(_linux_dm):
                home_bases = [_linux_dm] + home_bases
    return home_bases + [
        "/home/jonathan/Models_Diffusers",
        "./models_diffusers",
    ]


_MODEL_SEARCH_DIRS = _default_model_search_dirs()
_HF_FALLBACK_MODEL_ID = "Tongyi-MAI/Z-Image-Turbo"


def _resolve_hf_cache_snapshot(hf_id: str) -> str | None:
    """Newest local HF-hub snapshot for a repo id, or None when not cached.

    On Macs that download via huggingface-cli instead of copying into
    ~/Diffusion_Models, weights live under
    ~/.cache/huggingface/hub/models--<org>--<name>/snapshots/<sha>/.
    Callers that need completeness guarantees (Z-Image text_encoder shards)
    must still validate the snapshot before using it.
    """
    hf_id = (hf_id or "").strip()
    if "/" not in hf_id:
        return None
    org, name = hf_id.split("/", 1)
    snapshots = _os.path.join(
        _os.path.expanduser("~"),
        ".cache",
        "huggingface",
        "hub",
        f"models--{org}--{name.replace('/', '--')}",
        "snapshots",
    )
    if not _os.path.isdir(snapshots):
        return None
    best_path: str | None = None
    best_mtime = -1.0
    for entry in _os.scandir(snapshots):
        if not entry.is_dir():
            continue
        if not (
            _os.path.isfile(_os.path.join(entry.path, "model_index.json"))
            or _os.path.isfile(_os.path.join(entry.path, "config.json"))
        ):
            continue
        try:
            mtime = entry.stat().st_mtime
        except OSError:
            mtime = 0.0
        if mtime >= best_mtime:
            best_mtime = mtime
            best_path = entry.path
    return best_path


def _pretrained_local_kwargs(model_path: str) -> dict[str, Any]:
    """When weights are on disk, skip HuggingFace Hub metadata HEAD requests."""
    if _os.path.isdir(model_path):
        return {"local_files_only": True}
    return {}


# B1: img2img backbone. SD-Turbo (512×512, 1-4 step) chosen because:
#   - smallest VRAM footprint (~2 GB) of any txt2img+img2img model
#   - fastest on MPS — runs in fp16 with no NaN issues (unlike Z-Image-Turbo)
#   - 512 px is comfortably above our 64-128 px asset target sizes
#   - exact same diffusers API on CUDA and MPS — Linux + Mac with one path
_HF_IMG2IMG_FALLBACK_MODEL_ID = "stabilityai/sd-turbo"

# Cap so a chatty plan can't trigger 50 generations. Bumped from 8
# to 24 after four DK traces (20260513_*) all hit the same failure
# mode: model requested 14 sprites (mario walk/jump/climb x6 + DK x3
# + Pauline x2 + barrel/girder/ladder), only the first 8 were
# generated, the rest were silently dropped. The truncated 6 then
# returned net::ERR_FILE_NOT_FOUND in the browser, and the model
# spent 2-3 iters patching drawImage symptoms before realizing
# files were missing. The dedup-by-(prompt,size) check below already
# protects against the spam pattern (200 numbered variants → 1
# distinct entry), so the cap is purely a runaway guard. 24 covers
# every real-game roster we've seen (DK = 14, Asteroids = 4,
# Centipede = 12, Galaga = 18) with headroom.
_MAX_ASSETS_PER_TURN = 24
# JMR V1 ASET wall (GAME_DESIGN.md): at most 16 sheets per title.
JMR_PNG_MAX_SHEETS = 16
# Pose PNGs we may generate; packer emits ≤ JMR_PNG_MAX_SHEETS strips.
JMR_PNG_MAX_FRAMES = 64

def _strip_thinking(reply: str) -> str:
    """Drop everything up to and including the LAST `</think>` tag.

    Reasoning-mode models (Qwen3.6, DeepSeek-V3.x, etc.) stream their
    chain-of-thought first, terminated by `</think>`. The CoT may
    legitimately MENTION tag names in markdown backticks
    (`` `<assets>` ``), and the greedy non-greedy regex below would
    then match from the first <assets> in the prose all the way to
    the real </assets>, capturing the thinking text as the body and
    failing JSON parse — observed in
    games/traces/game-of-space-invaders-with-gr_20260511_093225 where
    13 asset specs + 10 sound specs were silently dropped.

    Stripping at the LAST `</think>` is safe: if the model uses
    multiple think segments, the real answer follows the last one. If
    no `</think>` is present, return the reply unchanged.
    """
    idx = reply.rfind("</think>")
    if idx < 0:
        return reply
    return reply[idx + len("</think>"):]


_ASSETS_RE = re.compile(
    r"<assets>\s*(.*?)\s*</assets>", re.DOTALL | re.IGNORECASE,
)
# Truncated case — model emitted <assets>[...content...] but the stream
# ended before </assets>. We've seen this on long planning turns where
# the model exhausts the token budget mid-block. Recover by treating
# everything from <assets>[ to end-of-reply as the body, then trying to
# repair the JSON list (drop the incomplete trailing entry, close the
# bracket).
_ASSETS_OPEN_RE = re.compile(
    r"<assets>\s*(\[.*?)$", re.DOTALL | re.IGNORECASE,
)


def _extract_assets_body(reply: str) -> str | None:
    """Pull the body of an <assets>...</assets> block, tolerating a
    missing closing tag. Returns None when nothing usable was found.

    Reasoning prose stripped first — see _strip_thinking docstring.
    """
    reply = _strip_thinking(reply)
    m = _ASSETS_RE.search(reply)
    if m:
        return m.group(1)
    m = _ASSETS_OPEN_RE.search(reply)
    if m:
        return m.group(1)
    return None


def _try_repair_truncated_json_list(text: str) -> list[Any]:
    """Best-effort recovery of a JSON list whose stream was cut off.

    Walks back from the end of `text` looking for the last `}` (closing
    a complete object) and treats everything up to that point as a
    valid list, plus a synthesized `]`. Drops any incomplete trailing
    entry. Returns [] if recovery fails. Used only when the strict
    `json.loads(body)` already failed.
    """
    text = text.rstrip().rstrip(",").rstrip()
    if text.endswith("]"):
        return []  # already closed; strict parse will have caught real errors
    last_brace = text.rfind("}")
    if last_brace < 0:
        return []
    candidate = text[: last_brace + 1] + "]"
    try:
        obj = json.loads(candidate)
        return obj if isinstance(obj, list) else []
    except Exception:
        return []


def parse_assets_block(reply: str, *, max_assets: int | Literal["all"] | None = None) -> list[dict]:
    """Extract the JSON list inside <assets>...</assets>.

    Tolerant of fenced ```json wrappers (some models love adding them)
    AND of truncated streams that cut off before </assets> (recovered
    by `_try_repair_truncated_json_list` — drops the incomplete final
    entry and treats the rest as a complete list).

    Returns [] if no <assets> opener is present or recovery fails; the
    caller should treat empty as "model didn't request assets" and
    skip the pipeline.

    Each returned dict has keys: name (str), prompt (str), size
    (tuple[int, int]). Specs missing name OR prompt are dropped.

    Use `parse_assets_block_with_meta` if you also need the names of
    entries dropped due to the per-turn cap — the agent uses that to
    coach the model on the overflow instead of silently swallowing it.

    Phase 0.10 — `max_assets` defaults to `_MAX_ASSETS_PER_TURN` (24)
    but can be raised per-session when the user's goal explicitly asks
    for multi-frame rosters (see `prompts_v1._detect_multi_frame_intent`).
    """
    specs, _dropped, _dropped_specs = parse_assets_block_with_meta(
        reply, max_assets=max_assets,
    )
    return specs


def parse_assets_block_with_meta(
    reply: str, *, max_assets: int | Literal["all"] | None = None,
) -> tuple[list[dict], list[str], list[dict]]:
    """Same as `parse_assets_block` but also returns the names (and full
    specs) of any asset entries parsed-but-dropped due to the per-turn cap.

    Why a separate API: the agent needs to tell the model (and the user)
    when a plan asked for more assets than we'll generate, so the model
    can either split the request across turns or use img2img chaining
    to reduce sprite count. Previously silent — the model thought all
    14 of its requested sprites would exist; only 8 did; the rest 404'd
    in the browser and triggered a 3-iter debugging cascade (4 DK
    traces with this exact pattern).

    Phase 0.10 — `max_assets` is the effective cap for this call. When
    None (default), falls back to module-level `_MAX_ASSETS_PER_TURN`.
    The agent passes a raised cap when the goal contains explicit
    multi-frame language (`prompts_v1._detect_multi_frame_intent`); the
    raise lets a user-requested 12 entities × 3 frames = 36 roster
    land in one turn instead of getting silently truncated to 24.
    """
    effective_cap = _MAX_ASSETS_PER_TURN if max_assets is None else max_assets
    if effective_cap != "all":
        effective_cap = max(1, int(effective_cap))
    if not reply:
        return [], [], []
    body = _extract_assets_body(reply)
    if body is None:
        return [], [], []
    body = body.strip()
    body = re.sub(r"^```(?:json|JSON)?\s*\n", "", body)
    body = re.sub(r"\n?```$", "", body).strip()
    try:
        obj = json.loads(body)
    except Exception:
        # Truncated stream / trailing garbage — try repair.
        obj = _try_repair_truncated_json_list(body)
    # Wrapper tolerance (GLM-5.2 trace 20260625_124038): some models wrap the
    # spec array in a single-key object — `{"sprites":[...]}`, `{"assets":[...]}`,
    # `{"images":[...]}` — instead of emitting a bare top-level list. The old
    # `isinstance(obj, list)` guard silently dropped ALL specs in that case
    # (16 tower-defense sprites lost; Z-Image never ran). Unwrap a dict whose
    # only/first list value looks like the spec array so the request is honored.
    if isinstance(obj, dict):
        _inner = None
        for _k in ("sprites", "assets", "images", "items", "list"):
            _v = obj.get(_k)
            if isinstance(_v, list):
                _inner = _v
                break
        if _inner is None:
            # Fall back to the first list value under any key.
            for _v in obj.values():
                if isinstance(_v, list):
                    _inner = _v
                    break
        if _inner is not None:
            obj = _inner
    if not isinstance(obj, list):
        return [], [], []
    out: list[dict] = []
    dropped: list[str] = []
    dropped_specs: list[dict] = []
    # Dedupe by (normalized prompt, size). Catches the failure mode where
    # the model spams numbered variants of the same template — e.g. 200×
    # `{"name":"minimap_compiler<N>", "prompt":"green computer","size":"16x16"}`.
    # Without this, `generate_assets` would burn 200 GPU calls (or hit
    # _MAX_ASSETS_PER_TURN and silently truncate, masking the bug).
    seen_keys: set[tuple[str, tuple[int, int]]] = set()
    for i, item in enumerate(obj):
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or f"asset_{i + 1}").strip()
        prompt = str(item.get("prompt") or item.get("visual prompt") or "").strip()
        if not name or not prompt:
            continue
        _size_default = _default_size_for_prompt(prompt)
        try:
            size = _parse_size(item.get("size") or _size_default)
        except Exception:
            size = (_size_default, _size_default)
        # Normalize prompt the same way the cache key does, so trivial
        # whitespace / case differences don't create duplicate entries
        # that would all map to the same cached PNG anyway.
        norm_prompt = " ".join(prompt.lower().split())
        key = (norm_prompt, size)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        spec: dict[str, Any] = {"name": name, "prompt": prompt, "size": size}
        # B2: optional img2img chaining. `from_image` names another asset
        # already declared in this same <assets> block (or generated in a
        # prior turn — the generator falls back to txt2img when the
        # reference is missing). `strength` controls how much the prompt
        # moves away from the source frame; default 0.45 preserves the
        # silhouette while allowing pose changes.
        from_image = item.get("from_image")
        if isinstance(from_image, str) and from_image.strip():
            parent = from_image.strip()
            # ZELDATOP: from_image equal to own name is not a pose chain —
            # treating it as derived burns pose-retry GPU for no delta.
            if parent != name:
                spec["from_image"] = parent
                try:
                    strength = float(item.get("strength", 0.45))
                except (TypeError, ValueError):
                    strength = 0.45
                spec["strength"] = max(0.05, min(1.0, strength))
        if effective_cap != "all" and len(out) >= effective_cap:
            dropped.append(name)
            dropped_specs.append(dict(spec))
            continue
        out.append(spec)
    return out, dropped, dropped_specs


def prefer_video_seed_assets(
    kept: list[dict],
    dropped_names: list[str],
    dropped_specs: list[dict],
    video_specs: list[dict] | None,
) -> tuple[list[dict], list[str], list[dict]]:
    """When the per-turn cap drops an i2v seed still, swap it back into `kept`.

    run_14 Dragon's Lair / golden 20260626: FIFO cap dropped `key_victory`
    while `<videos>` still pointed at it — cutscene fell back to t2v / 404
    and lost the locked character look. Coaching alone did not stop the
    model from referencing the dropped name. Prefer keeping video `image`
    seeds; evict a non-seed, non-bg, non-key, non-from_image-base sprite.
    Cap size unchanged.
    """
    if not kept or not dropped_specs or not video_specs:
        return kept, dropped_names, dropped_specs
    seed_names = {
        str(s.get("image") or "").strip()
        for s in video_specs
        if isinstance(s, dict) and str(s.get("image") or "").strip()
    }
    if not seed_names:
        return kept, dropped_names, dropped_specs

    kept = [dict(s) for s in kept]
    dropped_specs = [dict(s) for s in dropped_specs]
    dropped_names = list(dropped_names)
    kept_names = {str(s.get("name") or "") for s in kept}
    # Bases referenced by kept from_image frames — do not evict those.
    from_image_bases = {
        str(s.get("from_image") or "").strip()
        for s in kept
        if str(s.get("from_image") or "").strip()
    }

    def _eviction_rank(spec: dict) -> int | None:
        """Lower = safer to drop. None = never evict."""
        name = str(spec.get("name") or "").strip()
        if not name or name in seed_names:
            return None
        if name in from_image_bases:
            return None
        if name.startswith("key_"):
            return None
        if name.startswith("bg_"):
            return None
        # Prefer evicting derived frames, then ordinary sprites.
        if spec.get("from_image"):
            return 0
        return 1

    for rescue in list(dropped_specs):
        rname = str(rescue.get("name") or "").strip()
        if rname not in seed_names or rname in kept_names:
            continue
        candidates: list[tuple[int, int, dict]] = []
        for i, spec in enumerate(kept):
            rank = _eviction_rank(spec)
            if rank is None:
                continue
            candidates.append((rank, i, spec))
        if not candidates:
            break
        candidates.sort(key=lambda t: (t[0], -t[1]))  # safest, prefer later
        _rank, idx, victim = candidates[0]
        victim_name = str(victim.get("name") or "")
        kept[idx] = rescue
        kept_names.discard(victim_name)
        kept_names.add(rname)
        dropped_specs = [s for s in dropped_specs if str(s.get("name") or "") != rname]
        dropped_specs.append(victim)
        dropped_names = [n for n in dropped_names if n != rname]
        if victim_name:
            dropped_names.append(victim_name)
        # Victim may have been a from_image base — refresh set for next rescue.
        from_image_bases = {
            str(s.get("from_image") or "").strip()
            for s in kept
            if str(s.get("from_image") or "").strip()
        }
    return kept, dropped_names, dropped_specs


def _parse_size(raw: Any) -> tuple[int, int]:
    """Read a square size, a WxH string or a JSON width and height pair."""
    if isinstance(raw, (list, tuple)) and len(raw) == 2 and all(type(value) is int for value in raw):
        width, height = raw
        return max(1, min(1024, width)), max(1, min(1024, height))
    if isinstance(raw, int):
        n = max(1, min(1024, raw))
        return (n, n)
    s = str(raw).strip().lower()
    if "x" in s:
        a, b = s.split("x", 1)
        w, h = int(a), int(b)
        return (max(1, min(1024, w)), max(1, min(1024, h)))
    n = int(s)
    n = max(1, min(1024, n))
    return (n, n)


def _cache_key(model_id: str, prompt: str, size: tuple[int, int]) -> str:
    """sha256 of (model_id, normalized prompt, size) → 32-hex.

    Keeps the cache stable across runs so re-asking for the same sprite
    is free. Whitespace + case in the prompt are normalized so trivial
    formatting differences don't bust the cache.
    """
    norm_prompt = " ".join(prompt.strip().lower().split())
    norm = f"{model_id}|{norm_prompt}|{size[0]}x{size[1]}"
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:32]


_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_-]")


def _safe_filename(name: str) -> str:
    """Clean an asset name for filesystem use. Caps at 48 chars."""
    cleaned = _SAFE_NAME_RE.sub("_", name).strip("_")
    return cleaned[:48] or "asset"


# ---------------------------------------------------------------------------
# Z-Image-Turbo loader (self-contained, vendored from Colossal_Cave on
# 2026-05-06 with the watermark / Generated_Art / multi-pipeline branches
# stripped out — Agent_learning only ever uses the Z-Image-Turbo path)
# ---------------------------------------------------------------------------


def _resolve_zimage_path() -> str:
    """Find Z-Image-Turbo weights on disk, or return the HF model ID
    so diffusers downloads on first run. Search:
      1. $DIFFUSION_MODELS_DIR env var
      2. _MODEL_SEARCH_DIRS (the user's standard /home/jonathan/Models_Diffusers
         layout, plus a relative fallback)
      3. The HuggingFace hub fallback ID (Tongyi-MAI/Z-Image-Turbo).
    """
    import os
    # Allow multiple base dirs (portable across machines):
    #   DIFFUSION_MODELS_DIR="/path/one:/path/two"
    raw_env = (os.environ.get("DIFFUSION_MODELS_DIR") or "").strip()
    env_bases = [p.strip() for p in raw_env.split(":") if p.strip()]
    candidates: list[str] = []
    for env_dir in env_bases:
        candidates.extend([
            os.path.join(env_dir, "Z-Image-Turbo"),
            os.path.join(env_dir, "Tongyi-MAI_Z-Image-Turbo"),
            # Common "downloaded diffusers" layout:
            #   Diffusion_Models/Tongyi-MAI/Z-Image-Turbo
            os.path.join(env_dir, "Tongyi-MAI", "Z-Image-Turbo"),
        ])
    for base in _MODEL_SEARCH_DIRS:
        candidates.extend([
            os.path.join(base, "Z-Image-Turbo"),
            os.path.join(base, "Tongyi-MAI_Z-Image-Turbo"),
            # Common "downloaded diffusers" layout:
            #   Diffusion_Models/Tongyi-MAI/Z-Image-Turbo
            os.path.join(base, "Tongyi-MAI", "Z-Image-Turbo"),
        ])
    for c in candidates:
        if os.path.isdir(c):
            return c
    # If the user already has the weights in the HuggingFace hub cache,
    # prefer a local snapshot directory (no network) over the hub ID.
    #
    # IMPORTANT: snapshots can be incomplete (interrupted download / partial
    # cleanup). Only accept a snapshot that is actually COMPLETE — otherwise
    # diffusers raises FileNotFoundError mid-load and every asset fails.
    # We validate the sharded text_encoder against its index (all shards must
    # exist), because a snapshot can contain shard 3-of-3 but be missing 1,2.
    try:
        home = os.path.expanduser("~")
        hub_root = os.path.join(home, ".cache", "huggingface", "hub")
        model_root = os.path.join(hub_root, "models--Tongyi-MAI--Z-Image-Turbo", "snapshots")
        if os.path.isdir(model_root):
            snaps = [
                os.path.join(model_root, d)
                for d in os.listdir(model_root)
                if os.path.isdir(os.path.join(model_root, d))
            ]
            snaps.sort(reverse=True)
            for snap in snaps:
                if _zimage_snapshot_is_complete(snap):
                    return snap
    except Exception:
        pass
    return _HF_FALLBACK_MODEL_ID


def _zimage_snapshot_is_complete(snapshot_dir: str) -> bool:
    """True when a HF-cache Z-Image snapshot has all files needed to load.

    Guards against partial downloads. We check the text_encoder because that
    is where the observed failure occurred (a snapshot with only
    `model-00003-of-00003.safetensors` present, shards 1-2 missing). When a
    sharded index is present we require EVERY referenced shard to exist on
    disk (following symlinks); otherwise we require at least one non-sharded
    `*.safetensors` weight file.
    """
    import os
    te = os.path.join(snapshot_dir, "text_encoder")
    if not os.path.isdir(te):
        return False
    index_path = os.path.join(te, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        try:
            import json
            with open(index_path, "r", encoding="utf-8") as fh:
                idx = json.load(fh)
            shard_files = set((idx.get("weight_map") or {}).values())
            if not shard_files:
                return False
            for shard in shard_files:
                # os.path.exists follows symlinks, so a broken HF blob link => False.
                if not os.path.exists(os.path.join(te, shard)):
                    return False
            return True
        except Exception:
            return False
    # No index: accept only if a real (non-broken) safetensors weight exists.
    try:
        for fn in os.listdir(te):
            if fn.endswith(".safetensors") and os.path.exists(os.path.join(te, fn)):
                return True
    except OSError:
        pass
    return False


def _resolve_flux2_path() -> str | None:
    """Find a locally-downloaded FLUX2 model directory for diffusers.

    Intended for users who store diffusion weights outside the HF hub
    cache (or in custom trees). Unlike Z-Image-Turbo, we do NOT return
    a hub ID fallback here — selecting FLUX2 is an explicit opt-in and
    should never start a surprise 10s-of-GB download.
    """
    raw_env = (_os.environ.get("DIFFUSION_MODELS_DIR") or "").strip()
    env_bases = [p.strip() for p in raw_env.split(":") if p.strip()]
    candidates: list[str] = []
    for env_dir in env_bases:
        candidates.extend([
            _os.path.join(env_dir, "FLUX2-klein-9B-mlx-8bit"),
        ])
    for base in _MODEL_SEARCH_DIRS:
        candidates.extend([
            _os.path.join(base, "FLUX2-klein-9B-mlx-8bit"),
        ])
    for c in candidates:
        if _os.path.isdir(c):
            return c
    return None


def _resolve_mflux_generate_flux2() -> str | None:
    """Return the mflux FLUX2 generator binary path, or None.

    Cursor/non-interactive shells may not see the same PATH as the user's
    login shell. Allow an explicit override path via env var.
    """
    override = (_os.environ.get("MFLUX_GENERATE_FLUX2") or "").strip()
    if override:
        try:
            if _os.path.isfile(override):
                return override
        except Exception:
            return None
        return None
    # Look next to the running interpreter FIRST: when mflux is pip-installed
    # into the same venv as chat.py, the CLI lands in that venv's bin/ dir,
    # which is the most reliable location regardless of the ambient PATH.
    try:
        venv_bin = _os.path.dirname(sys.executable or "")
        if venv_bin:
            cand = _os.path.join(venv_bin, "mflux-generate-flux2")
            if _os.path.isfile(cand):
                return cand
    except Exception:
        pass
    try:
        import shutil
        hit = shutil.which("mflux-generate-flux2")
        if hit:
            return hit
    except Exception:
        pass
    # Common `uv tool install` location (outside PATH for non-login shells):
    #   ~/.local/share/uv/tools/<tool>/bin/mflux-generate-flux2
    try:
        home = _os.path.expanduser("~")
        uv_tools = _os.path.join(home, ".local", "share", "uv", "tools")
        if _os.path.isdir(uv_tools):
            # Keep this shallow and cheap: only scan 2 levels.
            for tool_dir in _os.listdir(uv_tools):
                cand = _os.path.join(uv_tools, tool_dir, "bin", "mflux-generate-flux2")
                if _os.path.isfile(cand):
                    return cand
    except Exception:
        pass
    return None


# Local mflux save of Qwen-Image-2.1 (numeric shards). The mlx-community
# single-file quant uses transformer/model.safetensors and is not loadable
# by mflux-generate-qwen-2.1, so it must not win selection.
_QWEN21_MLX_DIR_NAMES = (
    "Qwen-Image-2.1-MLX-4bit-mflux",
    "Qwen-Image-2.1-MLX-4bit",
)


def _is_runnable_qwen21_mflux_dir(path: str) -> bool:
    """True for an mflux-saved Qwen-Image-2.1 tree (transformer/0.safetensors)."""
    try:
        return _os.path.isfile(_os.path.join(path, "transformer", "0.safetensors"))
    except OSError:
        return False


def _resolve_qwen21_path() -> str | None:
    """Local Qwen-Image-2.1 MLX weights, or None.

    Used on macOS only when FLUX2-klein is not installed (or when
    DIFFUSER_TXT2IMG_BACKBONE=qwen). Missing weights must return None
    so Linux keeps Z-Image.
    """
    raw_env = (_os.environ.get("DIFFUSION_MODELS_DIR") or "").strip()
    env_bases = [p.strip() for p in raw_env.split(":") if p.strip()]
    home = _os.path.expanduser("~")
    bases = env_bases + [_os.path.join(home, "Diffusers")] + list(_MODEL_SEARCH_DIRS)
    seen: set[str] = set()
    for base in bases:
        if not base or base in seen:
            continue
        seen.add(base)
        for name in _QWEN21_MLX_DIR_NAMES:
            cand = _os.path.join(base, name)
            if _is_runnable_qwen21_mflux_dir(cand):
                return cand
    return None


def _resolve_mflux_cli(binary_name: str, env_var: str) -> str | None:
    """Find an mflux CLI next to this interpreter, on PATH, or under uv tools."""
    override = (_os.environ.get(env_var) or "").strip()
    if override:
        try:
            if _os.path.isfile(override):
                return override
        except OSError:
            return None
        return None
    try:
        venv_bin = _os.path.dirname(sys.executable or "")
        if venv_bin:
            cand = _os.path.join(venv_bin, binary_name)
            if _os.path.isfile(cand):
                return cand
    except OSError:
        pass
    try:
        import shutil
        hit = shutil.which(binary_name)
        if hit:
            return hit
    except Exception:
        pass
    try:
        home = _os.path.expanduser("~")
        uv_tools = _os.path.join(home, ".local", "share", "uv", "tools")
        if _os.path.isdir(uv_tools):
            for tool_dir in _os.listdir(uv_tools):
                cand = _os.path.join(uv_tools, tool_dir, "bin", binary_name)
                if _os.path.isfile(cand):
                    return cand
    except OSError:
        pass
    return None


def _resolve_mflux_generate_qwen21() -> str | None:
    """mflux Qwen-Image-2.1 CLI (mflux>=0.20). None when that build is absent."""
    return _resolve_mflux_cli("mflux-generate-qwen-2.1", "MFLUX_GENERATE_QWEN21")


class QwenImage21MfluxGenerator:
    """Qwen-Image-2.1 sprites via mflux CLI (local MLX weights, no hub download).

    Not the fast default: 2.1 wants ~40 steps. macOS uses FLUX2-klein (4 steps)
    when that tree is installed, and this model only when klein is missing or
    DIFFUSER_TXT2IMG_BACKBONE=qwen.
    """

    def __init__(self, *, model_path: str | None = None) -> None:
        self.model_path = model_path or (_resolve_qwen21_path() or "")
        self._mflux_bin = _resolve_mflux_generate_qwen21() or ""
        self._last_error: str | None = None

    def _ensure_ready(self) -> bool:
        if not self.model_path or not _is_runnable_qwen21_mflux_dir(self.model_path):
            self._last_error = (
                "Qwen-Image-2.1 selected but no mflux weight directory was found. "
                "Put `Qwen-Image-2.1-MLX-4bit-mflux/` under `~/Diffusers` or "
                "set DIFFUSION_MODELS_DIR to the parent directory."
            )
            return False
        if not self._mflux_bin:
            self._last_error = (
                "Qwen-Image-2.1 selected but `mflux-generate-qwen-2.1` was not found. "
                "Install mflux>=0.20, or set MFLUX_GENERATE_QWEN21 to that binary."
            )
            return False
        return True

    def _fresh_out_path(self) -> str:
        """Unique PNG path. mflux will not overwrite an existing --output file."""
        import tempfile
        import uuid
        d = tempfile.mkdtemp(prefix="qwenimage21_")
        return _os.path.join(d, f"{uuid.uuid4().hex}.png")

    def _steps(self) -> str:
        """2.1 is guidance-free and wants ~40 steps. QWEN_IMAGE_STEPS overrides."""
        raw = (_os.environ.get("QWEN_IMAGE_STEPS") or "").strip()
        if raw.isdigit() and int(raw) > 0:
            return raw
        return "40"

    def _base_cmd(self, prompt: str, out_path: str) -> list[str]:
        # --base-model is required for a local path that is not a built-in name.
        # Do not pass -q: these weights are already 4-bit. Do not pass --low-ram:
        # that path is slower; this Studio has the memory to keep the model up.
        return [
            self._mflux_bin,
            "--model", str(self.model_path),
            "--base-model", "qwen-image-2.1",
            "--prompt", str(prompt),
            "--width", "768",
            "--height", "768",
            "--steps", self._steps(),
            "--seed", "42",
            "--output", out_path,
        ]

    def generate(self, prompt: str) -> str | None:
        """txt2img via `mflux-generate-qwen-2.1`."""
        self._last_error = None
        if not self._ensure_ready():
            return None
        try:
            import subprocess

            out_path = self._fresh_out_path()
            cmd = self._base_cmd(prompt, out_path)
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                self._last_error = (
                    f"mflux qwen txt2img failed (exit {proc.returncode}): "
                    f"{(proc.stderr or proc.stdout or '').strip()[:400]}"
                )
                return None
            return out_path
        except Exception as e:
            import traceback as _tb
            self._last_error = (
                f"mflux qwen txt2img invoke failed: {type(e).__name__}: {e!s} | "
                f"trace: {_tb.format_exc().splitlines()[-3:]}"
            )
            return None

    def generate_img2img(
        self,
        prompt: str,
        init_image_path: str,
        *,
        strength: float = 0.5,
    ) -> str | None:
        """img2img via mflux `--image-path` / `--image-strength`."""
        self._last_error = None
        if not self._ensure_ready():
            return None
        try:
            import subprocess

            out_path = self._fresh_out_path()
            strength = max(0.0, min(1.0, float(strength)))
            cmd = self._base_cmd(prompt, out_path) + [
                "--image-path", str(init_image_path),
                "--image-strength", str(strength),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                self._last_error = (
                    f"mflux qwen img2img failed (exit {proc.returncode}): "
                    f"{(proc.stderr or proc.stdout or '').strip()[:400]}"
                )
                return None
            return out_path
        except Exception as e:
            import traceback as _tb
            self._last_error = (
                f"mflux qwen img2img invoke failed: {type(e).__name__}: {e!s} | "
                f"trace: {_tb.format_exc().splitlines()[-3:]}"
            )
            return None


class Flux2KleinMfluxGenerator:
    """FLUX2 klein sprite generator via mflux CLI (local, no diffusers).

    The user's `FLUX2-klein-9B-mlx-8bit` weights are in mflux format and do not
    include a diffusers `model_index.json`, so we generate by invoking the CLI.
    """

    def __init__(self, *, model_path: str | None = None) -> None:
        self.model_path = model_path or (_resolve_flux2_path() or "")
        self._mflux_bin = _resolve_mflux_generate_flux2() or ""
        self._last_error: str | None = None

    def _ensure_ready(self) -> bool:
        if not self.model_path:
            self._last_error = (
                "FLUX2 klein selected but no local model directory was found. "
                "Put `FLUX2-klein-9B-mlx-8bit/` under `~/Diffusion_Models` or "
                "set DIFFUSION_MODELS_DIR to include the parent directory."
            )
            return False
        if not self._mflux_bin:
            self._last_error = (
                "FLUX2 klein selected but `mflux-generate-flux2` was not found. "
                "Put it on PATH, or set MFLUX_GENERATE_FLUX2=/full/path/to/mflux-generate-flux2."
            )
            return False
        return True

    def _fresh_out_path(self) -> str:
        """Return a unique .png path that does NOT yet exist.

        mflux refuses to overwrite an existing --output file and instead
        writes a de-duplicated `<name>_1.png`, which would leave us returning
        an empty placeholder. So we hand it a brand-new path in a temp dir.
        """
        import tempfile
        import uuid
        d = tempfile.mkdtemp(prefix="flux2klein_")
        return _os.path.join(d, f"{uuid.uuid4().hex}.png")

    def _steps(self) -> str:
        """FLUX2 klein is distilled for very few steps. Default 4 (verified
        ~8.5s incl. load on this Mac); override with MFLUX_STEPS."""
        raw = (_os.environ.get("MFLUX_STEPS") or "").strip()
        if raw.isdigit() and int(raw) > 0:
            return raw
        return "4"

    def _base_cmd(self, prompt: str, out_path: str) -> list[str]:
        """Shared CLI args for txt2img and img2img.

        NOTE: klein (distilled) rejects `--guidance` (mflux: "only supported
        for FLUX.2 base models"), so we do NOT pass it. `--base-model` names
        the klein family so a local pre-quantized mflux path loads correctly.
        """
        cmd = [
            self._mflux_bin,
            "--model", str(self.model_path),
            "--base-model", "flux2-klein-9b",
            "--prompt", str(prompt),
            # NOTE: mflux rejects --negative-prompt for FLUX.2 klein (exit 2).
            # Steer away from checkerboard via _ensure_sprite_bg_prompt() instead.
            "--width", "768",
            "--height", "768",
            "--steps", self._steps(),
            "--seed", "42",
            "--output", out_path,
        ]
        # COMMENT: Phase 5 A/B — AGENT_SPRITE_SHEET_LORA=/path/to.safetensors
        # (or a directory). Off by default; only append when the path exists so
        # missing weights never break the default FLUX2 klein path.
        lora = (_os.environ.get("AGENT_SPRITE_SHEET_LORA") or "").strip()
        if lora and lora.lower() not in ("0", "false", "no", "off"):
            if lora.lower() in ("1", "true", "yes", "on"):
                # Convention: sibling LoRA next to the klein model dir.
                cand = _os.path.join(
                    str(self.model_path),
                    "sprite-sheet-lora.safetensors",
                )
                lora = cand if _os.path.isfile(cand) else ""
            if lora and (_os.path.isfile(lora) or _os.path.isdir(lora)):
                cmd.extend(["--lora-paths", lora])
            elif (_os.environ.get("AGENT_SPRITE_SHEET_LORA") or "").strip():
                # Keep default generator; surface once on stderr for A/B ops.
                print(
                    f"[assets] AGENT_SPRITE_SHEET_LORA set but path missing "
                    f"({lora or 'unresolved'}) — using base klein",
                    flush=True,
                )
        return cmd

    def generate(self, prompt: str) -> str | None:
        """txt2img via `mflux-generate-flux2`."""
        self._last_error = None
        if not self._ensure_ready():
            return None
        try:
            import subprocess

            out_path = self._fresh_out_path()
            cmd = self._base_cmd(prompt, out_path)
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                self._last_error = (
                    f"mflux txt2img failed (exit {proc.returncode}): "
                    f"{(proc.stderr or proc.stdout or '').strip()[:400]}"
                )
                return None
            return out_path
        except Exception as e:
            import traceback as _tb
            self._last_error = (
                f"mflux txt2img invoke failed: {type(e).__name__}: {e!s} | "
                f"trace: {_tb.format_exc().splitlines()[-3:]}"
            )
            return None

    def generate_img2img(
        self,
        prompt: str,
        init_image_path: str,
        *,
        strength: float = 0.5,
    ) -> str | None:
        """Init-image guidance via mflux (img2img).

        mflux 0.18 uses `--image-path` + `--image-strength` (higher strength =
        result resembles the init image more closely).
        """
        self._last_error = None
        if not self._ensure_ready():
            return None
        try:
            import subprocess

            out_path = self._fresh_out_path()
            strength = max(0.0, min(1.0, float(strength)))
            cmd = self._base_cmd(prompt, out_path) + [
                "--image-path", str(init_image_path),
                "--image-strength", str(strength),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                self._last_error = (
                    f"mflux img2img failed (exit {proc.returncode}): "
                    f"{(proc.stderr or proc.stdout or '').strip()[:400]}"
                )
                return None
            return out_path
        except Exception as e:
            import traceback as _tb
            self._last_error = (
                f"mflux img2img invoke failed: {type(e).__name__}: {e!s} | "
                f"trace: {_tb.format_exc().splitlines()[-3:]}"
            )
            return None


class ZImageTurboGenerator:
    """In-process Z-Image-Turbo wrapper. No server, no subprocess.

    Usage:
        gen = ZImageTurboGenerator()
        path = gen.generate("pixel-art retro spaceship")  # returns PNG path

    The pipeline is loaded lazily on the first `.generate()` call so
    importing this module is cheap. After the first call, the model
    stays resident in GPU VRAM for the rest of the Python process —
    subsequent calls cost only the inference time (~2-4 s per 768×768
    image at 8 inference steps).

    `.cleanup()` releases the pipeline + frees CUDA memory if the
    caller wants to reclaim the VRAM mid-session.
    """

    def __init__(self, model_path: str | None = None) -> None:
        # Default stays Z-Image-Turbo. Opt-in override via env var:
        #   DIFFUSER_TXT2IMG_BACKBONE=flux2
        # This only affects the txt2img pipeline; img2img remains SD-Turbo.
        self._txt2img_backbone = (
            (_os.environ.get("DIFFUSER_TXT2IMG_BACKBONE") or "").strip().lower()
        )
        self._use_mflux = self._txt2img_backbone in ("flux2", "flux")
        if self._use_mflux:
            self.model_path = model_path or (_resolve_flux2_path() or "")
        else:
            self.model_path = model_path or _resolve_zimage_path()
        self._pipeline: Any = None  # lazy-init in .generate()
        # Img2img pipeline built lazily from _pipeline.components (shared VRAM)
        # in .generate_img2img(); used for from_image animation frames.
        self._img2img_pipeline: Any = None
        # Resolved at first .generate() call; "cuda", "mps", or None.
        self._device: str | None = None
        # Physical/logical CUDA index after .to("cuda"); status panel only.
        self._cuda_device_index: int | None = None
        # Last error captured from _lazy_init or generate. Surfaced via
        # last_stats[i]["error"] so the caller can show the user the
        # actual exception (instead of a canned "OOM / NSFW / etc"
        # guess that hid e.g. diffusers API drift or model path errors).
        self._last_error: str | None = None

    def cleanup(self) -> None:
        if self._pipeline is None and self._img2img_pipeline is None:
            return
        try:
            import torch
            # The img2img pipeline shares _pipeline's components — drop the
            # wrapper reference before freeing the underlying modules.
            self._img2img_pipeline = None
            del self._pipeline
            self._pipeline = None
            _torch_empty_device_cache()
        except Exception:
            self._pipeline = None
            self._img2img_pipeline = None

    def _lazy_init(self) -> bool:
        if self._pipeline is not None:
            return True
        try:
            import torch
            from diffusers import ZImagePipeline
        except Exception as e:
            self._last_error = (
                f"import failed: {type(e).__name__}: {e!s}. "
                "Run `pip install -r requirements-diffuser.txt` in the "
                "Agent_learning venv."
            )
            return False

        # Pick the best available device. Z-Image-Turbo's authors
        # ship and test on CUDA; MPS is experimental — may work on
        # recent Apple Silicon + diffusers nightlies, may not. CPU is
        # excluded because inference would take 10+ minutes per image
        # (an hour for a 5-asset session), worse than just drawing
        # procedurally.
        if torch.cuda.is_available():
            device = "cuda"
            dtype = torch.bfloat16   # Blackwell-class GPU sweet spot
            import gpu_status as _gs
            try:
                placement = getattr(self, "_art_placement", None)
                if placement is None:
                    _gs.select_media_device()
                else:
                    _gs.activate_cuda_device(placement[0])
                    if torch.cuda.current_device() != placement[0]:
                        raise RuntimeError(f"Cannot select artwork GPU {placement[0]}")
            except Exception as exc:
                if _gs.managed_ada_media():
                    self._last_error = str(exc)
                    return False
        elif (
            hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
        ):
            device = "mps"
            # fp16 on MPS produces NaN for Z-Image-Turbo (verified
            # 2026-05-07: every output was 100% transparent because
            # NaN→0 in cast). fp32 works at ~20s/image on M-series.
            dtype = torch.float32
        else:
            self._last_error = (
                "no CUDA and no MPS device available — torch sees "
                "neither. Z-Image-Turbo on CPU is not supported "
                "(would be hours per image)."
            )
            return False

        try:
            # local_files_only when model_path is a directory — otherwise
            # huggingface_hub still probes the network even for a full
            # local snapshot (second-Mac / offline pain).
            self._pipeline = ZImagePipeline.from_pretrained(
                self.model_path,
                torch_dtype=dtype,
                low_cpu_mem_usage=False,
                **_pretrained_local_kwargs(self.model_path),
            )
            if device == "cuda" and placement and placement[1] != "resident":
                # Keep the same weights, seed, steps and output resolution.
                if placement[1] == "model":
                    self._pipeline.enable_model_cpu_offload(gpu_id=placement[0], device="cuda")
                else:
                    self._pipeline.enable_sequential_cpu_offload(gpu_id=placement[0], device="cuda")
            else:
                self._pipeline.to(device)
            self._cuda_device_index = (
                int(torch.cuda.current_device())
                if device == "cuda" else None
            )
            # Batch worker threads may have a different default CUDA device.
            self._device = f"cuda:{self._cuda_device_index}" if device == "cuda" else device
            return True
        except Exception as e:
            import traceback as _tb
            self._last_error = (
                f"pipeline load failed at {self.model_path}: "
                f"{type(e).__name__}: {e!s} | "
                f"trace: {_tb.format_exc().splitlines()[-3:]}"
            )
            self._pipeline = None
            self._device = None
            self._cuda_device_index = None
            return False

    def generate_batch(self, prompts: list[str]) -> list[str | None]:
        """Phase 2C — batched txt2img. Same pipeline, one forward pass
        for N prompts. Returns one path per prompt (None on failure).

        Falls back to per-prompt `generate()` calls on any exception
        — preserves the existing behavior on hardware that can't fit
        the batch in VRAM, on diffusers API drift, or on pipelines
        that don't accept a list prompt argument.

        Caller decides batch size. Stable for batches of 2-4 on a
        48 GB card with Z-Image-Turbo (~14 GB resident, ~3 GB per
        batched forward). Larger batches risk OOM; the caller should
        chunk.

        Wire-in status (2026-05-22): this method is **available** for
        callers but `generate_assets` is NOT yet refactored to use it
        — that refactor touches the per-spec cache/chroma-key/library
        code path with several side effects per asset, and the win
        (~10s on a 12-asset batch) doesn't justify destabilising the
        existing per-call flow until we have live coverage. Use this
        method directly from new code paths; the existing
        generate_assets continues to call .generate() per spec.
        """
        self._last_error = None
        if not prompts:
            return []
        if len(prompts) == 1:
            return [self.generate(prompts[0])]
        if not self._lazy_init():
            return [None] * len(prompts)
        try:
            import tempfile
            import torch
            gen = torch.Generator(self._device or "cpu").manual_seed(42)
            result = self._pipeline(
                prompt=list(prompts),
                height=768,
                width=768,
                num_inference_steps=9,
                guidance_scale=0.0,
                generator=gen,
            )
            images = getattr(result, "images", None)
            if not images or len(images) != len(prompts):
                self._last_error = (
                    f"batched pipeline returned {len(images) if images else 0} "
                    f"images for {len(prompts)} prompts — falling back to "
                    "per-prompt generation."
                )
                # Fall back per-prompt so the user still gets all
                # requested PNGs even if batching is wonky on this
                # pipeline version.
                return [self.generate(p) for p in prompts]
            out: list[str | None] = []
            for image in images:
                try:
                    f = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
                    f.close()
                    image.save(f.name, format="PNG")
                    out.append(f.name)
                except Exception as e:
                    self._last_error = f"save failed: {type(e).__name__}: {e!s}"
                    out.append(None)
            return out
        except Exception as e:
            import traceback as _tb
            self._last_error = (
                f"batched gen failed, falling back to per-prompt: "
                f"{type(e).__name__}: {e!s} | "
                f"trace: {_tb.format_exc().splitlines()[-3:]}"
            )
            return [self.generate(p) for p in prompts]

    def generate(self, prompt: str) -> str | None:
        """Run inference and save a 768×768 PNG to a temp file. Returns
        the absolute path, or None on failure (caller skips that asset).
        On None, `self._last_error` carries the real exception or "
        diffuser returned None (no images in pipeline output)" — read
        it via getattr to keep generator API stable for callers that
        don't care."""
        # Clear stale error from a previous successful call so a subsequent
        # success leaves _last_error None.
        self._last_error = None
        if not self._lazy_init():
            return None
        try:
            import tempfile
            import torch
            # `torch.Generator(device)` ensures the seed RNG lives on
            # the same device as the pipeline; mismatched devices throw
            # `RuntimeError: Expected all tensors to be on the same device`.
            gen = torch.Generator(self._device or "cpu").manual_seed(42)
            result = self._pipeline(
                prompt=prompt,
                height=768,
                width=768,
                num_inference_steps=9,   # 8 actual DiT forwards in turbo mode
                guidance_scale=0.0,      # turbo: guidance must be 0
                generator=gen,
            )
            # Some pipelines return a result with `.images = []` when an
            # internal safety/NSFW checker rejected the output, or when
            # the result struct shape is different from what we expect.
            # Distinguish empty-images from a real exception so the user
            # knows whether it's a content filter or a code path.
            images = getattr(result, "images", None)
            if not images:
                self._last_error = (
                    "pipeline returned no images (empty .images list). "
                    "Likely an internal NSFW/safety filter, OR a "
                    "diffusers API drift where the result attribute "
                    "name changed. Inspect the result object with "
                    f"type={type(result).__name__}, "
                    f"keys={list(getattr(result, '__dict__', {}).keys())}."
                )
                return None
            image = images[0]
            f = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
            f.close()
            image.save(f.name, format="PNG")
            return f.name
        except Exception as e:
            import traceback as _tb
            self._last_error = (
                f"{type(e).__name__}: {e!s} | "
                f"trace: {_tb.format_exc().splitlines()[-3:]}"
            )
            return None

    def generate_img2img(
        self,
        prompt: str,
        init_image_path: str,
        *,
        strength: float = 0.5,
    ) -> str | None:
        """Img2img using the SAME Z-Image-Turbo model as txt2img.

        Animation frames MUST be drawn by the same model as the base/idle
        sprite, or they won't match it (the old pipeline used a foreign
        SD-Turbo model for `from_image`, so derived frames were visibly
        inconsistent with the character — 2026-05-29 trace). We build a
        `ZImageImg2ImgPipeline` from the already-loaded txt2img pipeline's
        components, so it shares the transformer/VAE/text-encoder and costs
        NO extra VRAM. Returns a temp PNG path, or None (sets _last_error).
        """
        self._last_error = None
        if not self._lazy_init():
            return None
        try:
            import tempfile
            import torch
            from PIL import Image
            from diffusers import ZImageImg2ImgPipeline

            if getattr(self, "_img2img_pipeline", None) is None:
                # Reuse the loaded components — no second model in VRAM.
                self._img2img_pipeline = ZImageImg2ImgPipeline(
                    **self._pipeline.components
                )
                self._img2img_pipeline.to(self._device or "cpu")

            init_img = Image.open(init_image_path).convert("RGB")
            if init_img.size != (768, 768):
                init_img = init_img.resize((768, 768), Image.LANCZOS)
            strength = max(0.05, min(1.0, float(strength)))
            # Turbo DiT: actual denoising steps ≈ num_inference_steps * strength.
            # Aim for ~8 actual steps so the pose moves while the character holds.
            steps = max(9, int(round(8.0 / strength)))
            gen = torch.Generator(self._device or "cpu").manual_seed(42)
            result = self._img2img_pipeline(
                prompt=prompt,
                image=init_img,
                strength=strength,
                num_inference_steps=steps,
                guidance_scale=0.0,
                generator=gen,
            )
            images = getattr(result, "images", None)
            if not images:
                self._last_error = (
                    "Z-Image img2img returned no images "
                    f"(type={type(result).__name__})."
                )
                return None
            f = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
            f.close()
            images[0].save(f.name, format="PNG")
            return f.name
        except Exception as e:
            import traceback as _tb
            self._last_error = (
                f"Z-Image img2img failed: {type(e).__name__}: {e!s} | "
                f"trace: {_tb.format_exc().splitlines()[-3:]}"
            )
            return None


# ---------------------------------------------------------------------------
# B1: SD-Turbo img2img wrapper. Used to chain animation frames where
# frame N is generated FROM frame N-1 — the standard fix for "two
# different aliens" output when the model asked for "alien walk1" and
# "alien walk2" as independent txt2img calls.
# ---------------------------------------------------------------------------


def _resolve_sd_turbo_path() -> str:
    """Find SD-Turbo weights on disk, or return the HF model id so
    diffusers downloads on first run. Same search order as
    `_resolve_zimage_path` — env var, then known model dirs, then HF.
    """
    env_dir = (_os.environ.get("DIFFUSION_MODELS_DIR") or "").strip()
    candidates: list[str] = []
    if env_dir:
        candidates.extend([
            _os.path.join(env_dir, "sd-turbo"),
            _os.path.join(env_dir, "stabilityai_sd-turbo"),
            # Common "downloaded diffusers" layout:
            #   Diffusion_Models/stabilityai/sd-turbo
            _os.path.join(env_dir, "stabilityai", "sd-turbo"),
        ])
    for base in _MODEL_SEARCH_DIRS:
        candidates.extend([
            _os.path.join(base, "sd-turbo"),
            _os.path.join(base, "stabilityai_sd-turbo"),
            # Common "downloaded diffusers" layout:
            #   Diffusion_Models/stabilityai/sd-turbo
            _os.path.join(base, "stabilityai", "sd-turbo"),
        ])
    for c in candidates:
        if _os.path.isdir(c):
            return c
    # Same local HF-cache preference as Z-Image-Turbo (no network):
    #   ~/.cache/huggingface/hub/models--stabilityai--sd-turbo/snapshots/<sha>/
    try:
        home = _os.path.expanduser("~")
        hub_root = _os.path.join(home, ".cache", "huggingface", "hub")
        model_root = _os.path.join(hub_root, "models--stabilityai--sd-turbo", "snapshots")
        if _os.path.isdir(model_root):
            snaps = [
                _os.path.join(model_root, d)
                for d in _os.listdir(model_root)
                if _os.path.isdir(_os.path.join(model_root, d))
            ]
            snaps.sort(reverse=True)
            if snaps:
                return snaps[0]
    except Exception:
        pass
    return _HF_IMG2IMG_FALLBACK_MODEL_ID


class Img2ImgGenerator:
    """In-process SD-Turbo img2img wrapper.

    Usage:
        gen = Img2ImgGenerator()
        path = gen.generate(prompt, init_image_path, strength=0.45)

    The pipeline lazy-loads on the first `.generate()` call. SD-Turbo
    runs at 512×512 in fp16 on CUDA + fp16 on MPS (numerically stable,
    unlike Z-Image-Turbo). 1-4 inference steps; we use 2 by default
    which is the standard turbo recipe for img2img.
    """

    def __init__(self, model_path: str | None = None) -> None:
        self.model_path = model_path or _resolve_sd_turbo_path()
        self._pipeline: Any = None
        self._device: str | None = None
        self._cuda_device_index: int | None = None
        self._last_error: str | None = None

    def cleanup(self) -> None:
        if self._pipeline is None:
            return
        try:
            import torch
            del self._pipeline
            self._pipeline = None
            _torch_empty_device_cache()
        except Exception:
            self._pipeline = None

    def _lazy_init(self) -> bool:
        if self._pipeline is not None:
            return True
        try:
            import torch
            from diffusers import AutoPipelineForImage2Image
        except Exception as e:
            self._last_error = (
                f"import failed: {type(e).__name__}: {e!s}. "
                "Run `pip install -r requirements-diffuser.txt` in the "
                "Agent_learning venv (diffusers >= 0.30)."
            )
            return False
        if torch.cuda.is_available():
            device = "cuda"
            dtype = torch.float16
            import gpu_status as _gs
            try:
                _gs.select_media_device()
            except Exception as exc:
                if _gs.managed_ada_media():
                    self._last_error = str(exc)
                    return False
        elif (
            hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
        ):
            device = "mps"
            # SD-Turbo is reported numerically stable on MPS fp16
            # (unlike Z-Image-Turbo which produces NaN). Caller can
            # bump dtype via env if needed.
            dtype = torch.float16
        else:
            self._last_error = (
                "no CUDA and no MPS device available — torch sees neither. "
                "SD-Turbo on CPU would be ~30s per image; we refuse to "
                "fall back to it. Install accelerator-aware torch."
            )
            return False
        try:
            self._pipeline = AutoPipelineForImage2Image.from_pretrained(
                self.model_path,
                torch_dtype=dtype,
                low_cpu_mem_usage=False,
                **_pretrained_local_kwargs(self.model_path),
            )
            self._pipeline.to(device)
            # Disable the safety checker if present — these are tiny
            # game sprites, not user-uploaded photos, and the checker
            # occasionally false-positives on cartoony explosions and
            # then returns black images with no error.
            sc = getattr(self._pipeline, "safety_checker", None)
            if sc is not None:
                self._pipeline.safety_checker = None
            self._device = device
            self._cuda_device_index = (
                int(torch.cuda.current_device())
                if device == "cuda" else None
            )
            return True
        except Exception as e:
            import traceback as _tb
            self._last_error = (
                f"pipeline load failed at {self.model_path}: "
                f"{type(e).__name__}: {e!s} | "
                f"trace: {_tb.format_exc().splitlines()[-3:]}"
            )
            self._pipeline = None
            self._device = None
            self._cuda_device_index = None
            return False

    def generate(
        self,
        prompt: str,
        init_image_path: str,
        *,
        strength: float = 0.45,
        num_inference_steps: int = 2,
    ) -> str | None:
        """Run img2img and save a 512×512 PNG to a temp file. Returns
        the absolute path, or None on failure (set self._last_error).

        SD-Turbo requires `num_inference_steps * strength >= 1` for
        useful output. We default strength=0.45 (preserves silhouette
        + palette while letting the prompt move the pose) at 2 steps,
        which lands exactly at the recommended floor.
        """
        self._last_error = None
        if not self._lazy_init():
            return None
        try:
            import tempfile
            import torch
            from PIL import Image
            init_img = Image.open(init_image_path).convert("RGB")
            if init_img.size != (512, 512):
                init_img = init_img.resize((512, 512), Image.LANCZOS)
            # SD-Turbo: num_inference_steps * strength must be >= 1.
            strength = max(0.05, min(1.0, float(strength)))
            steps = max(num_inference_steps, max(1, int(round(1.0 / strength))))
            gen = torch.Generator(self._device or "cpu").manual_seed(42)
            result = self._pipeline(
                prompt=prompt,
                image=init_img,
                strength=strength,
                num_inference_steps=steps,
                guidance_scale=0.0,
                generator=gen,
            )
            images = getattr(result, "images", None)
            if not images:
                self._last_error = (
                    "pipeline returned no images. Possible NSFW safety "
                    "rejection (the safety_checker was disabled at load, "
                    "but a wrapper may still filter) OR a diffusers API "
                    f"drift: type={type(result).__name__}."
                )
                return None
            image = images[0]
            f = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
            f.close()
            image.save(f.name, format="PNG")
            return f.name
        except Exception as e:
            import traceback as _tb
            self._last_error = (
                f"{type(e).__name__}: {e!s} | "
                f"trace: {_tb.format_exc().splitlines()[-3:]}"
            )
            return None


# Module-level cache for a preloaded generator. Set by `preload()`
# (called from chat.py's main BEFORE Playwright/Chromium starts) and
# returned by subsequent `try_load_image_generator()` calls so the
# agent reuses the already-loaded pipeline instead of triggering its
# own _lazy_init — which would fork a subprocess with Playwright's
# IPC pipes already in the inherited fd table, making
# _posixsubprocess.fork_exec raise "bad value(s) in fds_to_keep".
# That subprocess fork happens once per pipeline load (huggingface_hub
# / safetensors / transformers do it during from_pretrained); doing
# it before Playwright opens its pipes is the entire fix.
_PRELOADED: Any = None


def _preload_stable_audio() -> None:
    """Load Stable Audio Open before Playwright opens IPC pipes.

    Same fds_to_keep fork trap as Z-Image-Turbo. When macOS uses FLUX2
    klein (mflux CLI) we skip the diffusers image preload, but audio
    still uses diffusers from_pretrained and MUST preload here.
    """
    try:
        import sounds as _sounds
        _sounds.preload()
    except Exception:
        pass


def diffuser_cuda_reuse_index() -> int | None:
    """Physical CUDA index of a loaded image pipeline (for co-locating audio)."""
    gen = _PRELOADED
    if gen is None:
        return None
    idx = getattr(gen, "_cuda_device_index", None)
    return int(idx) if idx is not None else None


def preload() -> Any:
    """Eagerly construct + load the image pipeline RIGHT NOW.

    Call this from your program's main entry, BEFORE any subprocess-
    spawning library (Playwright/Chromium, multiprocessing pools, etc)
    has opened file descriptors. The ~15-30s pipeline load includes a
    fork of subprocess.Popen via huggingface_hub or transformers; if
    that fork happens AFTER Playwright is up, the inherited fd table
    has Playwright's pipe handles and the fork raises ValueError:
    bad value(s) in fds_to_keep. Loading first sidesteps this entirely.

    Returns the loaded generator (cached and reused by future calls
    to try_load_image_generator), or None when torch/diffusers aren't
    installed. Idempotent: subsequent calls return the same instance.
    """
    global _PRELOADED
    if _PRELOADED is not None:
        _preload_stable_audio()
        return _PRELOADED
    # If FLUX2 klein (mflux CLI) is active, do NOT preload the diffusers
    # Z-Image-Turbo pipeline. FLUX2 generation is handled by an external
    # CLI and doesn't need the Playwright-safe preload — but Stable Audio
    # still does, so call _preload_stable_audio() on every exit path.
    backbone = (_os.environ.get("DIFFUSER_TXT2IMG_BACKBONE") or "").strip().lower()
    if backbone in ("flux2", "flux"):
        _preload_stable_audio()
        return None
    # macOS policy: FLUX2-klein (4-step, fast) when installed, else
    # Qwen-Image-2.1. Never Z-Image. Cache that wrapper; skip diffusers preload.
    if sys.platform == "darwin":
        gen = _construct_generator()
        if gen is not None:
            _PRELOADED = gen
        _preload_stable_audio()
        return gen
    gen = _construct_generator()
    if gen is None:
        _preload_stable_audio()
        return None
    # Trigger the heavy load NOW so the subprocess fork happens
    # before Playwright/etc opens any FDs. _lazy_init returns False
    # on failure with the reason on _last_error; we still cache the
    # wrapper so the agent path can read _last_error and skip
    # gracefully instead of retrying the broken fork.
    gen._lazy_init()
    _PRELOADED = gen
    _preload_stable_audio()
    return gen


def _construct_generator() -> Any:
    """Internal: just check imports and construct a wrapper. Pulled
    out of try_load_image_generator so preload() can share it."""
    try:
        # Selection order:
        # 1) DIFFUSER_TXT2IMG_BACKBONE=qwen → Qwen-Image-2.1 (slow, ~40 steps)
        # 2) DIFFUSER_TXT2IMG_BACKBONE=flux2, or macOS default: FLUX2-klein
        #    (4 steps). Fastest local sprite path.
        # 3) macOS, klein missing: Qwen-Image-2.1 if that tree is installed
        # 4) Linux / non-darwin: Z-Image-Turbo (diffusers). Never Z-Image on Mac.
        backbone = (_os.environ.get("DIFFUSER_TXT2IMG_BACKBONE") or "").strip().lower()
        want_flux2 = backbone in ("flux2", "flux")
        want_qwen = backbone in ("qwen", "qwen21", "qwen-image", "qwen-image-2.1")
        if want_qwen and sys.platform == "darwin":
            qpath = _resolve_qwen21_path()
            qbin = _resolve_mflux_generate_qwen21()
            if qpath and qbin:
                return QwenImage21MfluxGenerator(model_path=qpath)
        if want_flux2 or sys.platform == "darwin":
            m = _resolve_flux2_path()
            b = _resolve_mflux_generate_flux2()
            if m and b:
                return Flux2KleinMfluxGenerator(model_path=m)
            # Klein is the fast default. Qwen is only the fallback when the
            # 4-step klein tree is not on this Mac.
            if sys.platform == "darwin" and not want_flux2:
                qpath = _resolve_qwen21_path()
                qbin = _resolve_mflux_generate_qwen21()
                if qpath and qbin:
                    return QwenImage21MfluxGenerator(model_path=qpath)
            if sys.platform == "darwin":
                return None
        # Linux / non-darwin diffusers fallback
        import importlib.util as _iu
        if _iu.find_spec("torch") is None or _iu.find_spec("diffusers") is None:
            return None
        return ZImageTurboGenerator()
    except Exception:
        return None


def _torch_empty_device_cache() -> None:
    """Best-effort GPU allocator flush after dropping diffuser pipelines."""
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        pass


def release_preloaded_diffusers() -> list[str]:
    """Release module-level diffuser pipelines and free CUDA cache.

    Called from chat ``/unload all`` so sprite/img2img VRAM is dropped
    alongside Ollama models. Returns human labels for what was cleared.
    """
    global _PRELOADED, _PRELOADED_IMG2IMG
    freed: list[str] = []
    for label, attr in (
        ("Z-Image-Turbo", "_PRELOADED"),
        ("SD-Turbo img2img", "_PRELOADED_IMG2IMG"),
    ):
        gen = globals().get(attr)
        if gen is None:
            continue
        try:
            if hasattr(gen, "cleanup"):
                gen.cleanup()
        except Exception:
            pass
        globals()[attr] = None
        freed.append(label)
    _torch_empty_device_cache()
    return freed


def try_load_image_generator(
    model_id: str = "Z-Image-Turbo",  # kept for API stability; unused
    diffuser_dir: str | None = None,  # kept for API stability; unused
) -> Any:
    """Return the active sprite generator.

    macOS: FLUX2-klein (4 steps) when that tree exists, else Qwen-Image-2.1.
    Linux / non-darwin: Z-Image-Turbo via diffusers.

    If `preload()` ran earlier, reuses that already-loaded pipeline (this is the
    path chat.py takes for diffusers). Otherwise constructs a fresh wrapper that
    lazy-loads on first .generate().

    Returns None when torch+diffusers aren't installed.
    """
    if _PRELOADED is not None:
        return _PRELOADED
    return _construct_generator()


# B1: parallel preload/loader pair for the img2img pipeline. Kept
# separate from the Z-Image-Turbo cache so each pipeline only loads
# when the session actually needs it.
_PRELOADED_IMG2IMG: Any = None


def _construct_img2img_generator() -> Any:
    """Internal: just check imports and construct a wrapper."""
    import importlib.util as _iu
    if _iu.find_spec("torch") is None or _iu.find_spec("diffusers") is None:
        return None
    try:
        return Img2ImgGenerator()
    except Exception:
        return None


def preload_img2img() -> Any:
    """Eagerly load SD-Turbo before any subprocess-spawning library
    (Playwright, multiprocessing) is up. Same fds-to-keep workaround
    as `preload()`. Idempotent.
    """
    global _PRELOADED_IMG2IMG
    if _PRELOADED_IMG2IMG is not None:
        return _PRELOADED_IMG2IMG
    gen = _construct_img2img_generator()
    if gen is None:
        return None
    gen._lazy_init()
    _PRELOADED_IMG2IMG = gen
    return gen


def try_load_img2img_generator() -> Any:
    """Return the SD-Turbo wrapper, reusing a preloaded instance if one
    was constructed earlier. None when torch+diffusers aren't installed.
    """
    if _PRELOADED_IMG2IMG is not None:
        return _PRELOADED_IMG2IMG
    return _construct_img2img_generator()


# B2: topologically sort specs so `from_image` references resolve in
# order. Roots (no from_image) come first; chained children come after
# the asset they depend on. Cycles fall back to the original order
# with a stat marker on the offending entries.
def _topo_sort_specs(specs: list[dict]) -> list[dict]:
    by_name = {s["name"]: s for s in specs}
    in_order: list[dict] = []
    visited: dict[str, str] = {}  # name -> "tmp" | "done"
    cycle = False

    def visit(s: dict) -> None:
        nonlocal cycle
        nm = s["name"]
        state = visited.get(nm)
        if state == "done":
            return
        if state == "tmp":
            cycle = True
            return
        visited[nm] = "tmp"
        parent = s.get("from_image")
        if parent and parent in by_name and parent != nm:
            visit(by_name[parent])
        visited[nm] = "done"
        in_order.append(s)

    for s in specs:
        visit(s)
    if cycle or len(in_order) != len(specs):
        # Don't try to be clever — return original order, let the per-spec
        # generation code mark unresolved parents as errors.
        return specs
    return in_order


_UNSET: Any = object()  # sentinel: "argument not provided"

# Below this mean per-pixel RGB delta (0..1), a `from_image` pose frame is
# treated as "near-identical to its parent" — the pose didn't change at all.
# NOTE (2026-05-30): this is only a CHEAP FLOOR for a literally-unchanged frame;
# delta does NOT measure whether the pose is correct (a style-drifted idle can
# score 0.3+ while still showing no punch — see animation_ab/). Real pose checks
# are the VLM's job. Pose frames now render as TXT2IMG from the shared character
# description (img2img stayed locked to idle at guidance_scale=0), so a genuine
# pose scores high (~0.3-0.5); 0.04 only catches a frame that came back as the
# idle. Heuristic warning, never a hard error.
_DERIVED_FRAME_MIN_DELTA = 0.04

# Idle prompts often lock orientation ("facing straight up"). When merged with
# a bank/tilt pose that should change orientation, those locks cancel the pose
# (1942 run_13). Strip only clear orientation locks from the parent string.
_IDLE_ORIENTATION_LOCK_RE = re.compile(
    r",?\s*(?:facing\s+(?:straight\s+)?(?:up|forward|front)|"
    r"viewed\s+from\s+(?:above|front)|"
    r"front[- ]view|"
    r"looking\s+(?:straight\s+)?(?:up|forward))\b",
    re.IGNORECASE,
)


_IDLE_POSE_CLAUSE_RE = re.compile(
    r"^(?:standing (?:idle|still|upright|guard stance|at rest)|"
    r"idle(?: pose| stance| animation)?|neutral (?:pose|stance)|"
    r"(?:both )?feet planted(?: on the ground)?|"
    r"(?:both )?arms (?:at (?:their |his |her )?sides|resting at (?:their |his |her )?sides))$",
    re.IGNORECASE,
)


def _strip_idle_orientation_locks(prompt: str) -> str:
    """Remove explicit idle pose clauses that contradict the derived action."""
    if not prompt:
        return prompt
    identity = ", ".join(
        clause.strip() for clause in prompt.split(",")
        if not _IDLE_POSE_CLAUSE_RE.fullmatch(clause.strip())
    )
    cleaned = _IDLE_ORIENTATION_LOCK_RE.sub("", identity)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+,", ",", cleaned).strip(" ,")
    return cleaned or prompt


def _derived_frame_delta(new_path: Path | str, parent_path: Path | str) -> float | None:
    """Mean per-pixel RGB delta between a derived frame and its parent.

    Both images are composited over a neutral gray before differencing so
    transparent (chroma-keyed) regions don't register as spurious change, then
    resized to 128×128 — the same comparison shape as tools.screenshot_delta.
    Returns None if PIL is unavailable or either image can't be read.
    """
    try:
        from PIL import Image
    except Exception:
        return None
    try:
        def _flat(p: Path | str):
            im = Image.open(p).convert("RGBA")
            bg = Image.new("RGBA", im.size, (128, 128, 128, 255))
            return Image.alpha_composite(bg, im).convert("RGB").resize((128, 128))
        a = _flat(new_path)
        b = _flat(parent_path)
    except Exception:
        return None
    pa = a.tobytes()
    pb = b.tobytes()
    if len(pa) != len(pb) or not pa:
        return None
    total = sum(x - y if x >= y else y - x for x, y in zip(pa, pb))
    return total / (len(pa) * 255.0)




def generate_assets(
    specs: list[dict],
    session_dir: Path | str,
    *,
    cache_dir: Path | str | None = None,
    image_generator: Any = None,
    img2img_generator: Any = _UNSET,
    model_id: str = "Z-Image-Turbo",
    errors: dict[str, str] | None = None,
) -> dict[str, Path]:
    """Generate one PNG per spec and return {name: absolute_path}.

    `specs` come from `parse_assets_block`. Each is {name, prompt, size}.
    Returns a dict mapping name → absolute path of the saved PNG.

    Cache strategy: each (model_id, prompt, size) hashes to a key under
    `cache_dir`; cache hits hard-link (or copy as fallback) to a stable
    per-session path inside `session_dir` so the HTML file's <img src>
    references stay relative and predictable.

    `image_generator` is dependency-injected for tests. When None we
    attempt `try_load_image_generator()`; if THAT also returns None the
    function returns {} silently — the agent should log + proceed.

    Failures generating an individual asset are caught and logged via
    the returned dict's missing keys; we never abort the batch.
    """
    if not specs:
        return {}
    session_dir = Path(session_dir)
    session_dir.mkdir(parents=True, exist_ok=True)
    if cache_dir is None:
        # One asset cache per project — sibling of session_dir, shared
        # across sessions so re-asking for the same sprite is free.
        cache_root = Path(session_dir).parent / "_asset_cache"
    else:
        cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)

    # Tests inject a stub `image_generator` to bypass the heavy
    # diffusers stack; that's our signal to also bypass the shared
    # cross-session library (which would otherwise leak production
    # state into hermetic tests).
    _caller_provided_generator = image_generator is not None
    if image_generator is None:
        image_generator = try_load_image_generator(model_id)
    if image_generator is None:
        if errors is not None:
            errors.update({spec["name"]: "The local image generator could not load." for spec in specs})
        return {}

    # B2: order so img2img children are generated AFTER their parents.
    # Falls back to original order on cycles.
    specs = _topo_sort_specs(list(specs))
    # Lazy-load img2img only if any spec actually requested it AND the
    # caller didn't explicitly disable it (img2img_generator=None vs
    # the _UNSET sentinel that means "not provided"). Saves ~2 GB of
    # VRAM in the common case of all-root assets, and lets tests inject
    # None to assert the fallback path.
    # Pose/animation frames are now generated as TXT2IMG (merged character +
    # pose prompt, fixed seed) — NOT img2img. Proven 2026-05-30 (A/B in
    # animation_ab/): img2img at guidance_scale=0 stays locked to the idle pose
    # at every strength/model; txt2img from the shared character description
    # produces the real pose AND the same character. So the SD-Turbo img2img
    # generator is no longer loaded.
    needs_img2img = False
    if img2img_generator is _UNSET:
        img2img_generator = (
            try_load_img2img_generator() if needs_img2img else None
        )
    # name -> prompt, so a `from_image` pose frame can be regenerated as
    # txt2img with the PARENT's character+style description prepended to this
    # frame's pose clause (keyed by both raw and filesafe name).
    prompt_by_name: dict[str, str] = {}
    for s in specs:
        prompt_by_name[s["name"]] = s["prompt"]
        prompt_by_name[_safe_filename(s["name"])] = s["prompt"]

    out: dict[str, Path] = {}
    # 2.2: per-asset stats accumulated as a side channel. Caller can
    # check `image_generator.last_stats` (a list of per-asset dicts)
    # after the call. Using an attribute on the generator instance so
    # the function signature stays backward-compatible.
    asset_stats: list[dict[str, Any]] = []
    # Cross-session asset library: lazily-instantiated, lets sessions
    # reuse semantically-similar sprites from prior wins without paying
    # the GPU cost again. Library lookups are skipped for img2img
    # children (they depend on a session-local parent that doesn't
    # exist in the library yet). We only enable the library when the
    # caller did NOT pass an explicit `cache_dir` — that's the test
    # opt-out signal: tests want hermetic state, production uses the
    # default cache_dir and gets the shared library too.
    library: Any = None
    if cache_dir is None and not _caller_provided_generator:
        try:
            from asset_library import AssetLibrary
            library = AssetLibrary()
        except Exception:
            library = None
    for spec in specs:
        import time
        t0 = time.time()
        name = _safe_filename(spec["name"])
        prompt = spec["prompt"]
        # Defensive: harness-built specs (seed declared-roster coerce) may
        # omit size; parse_assets_block always injects it. Never KeyError a
        # whole batch (trace 20260720_135103: 0/15 sprites, sounds OK).
        size = spec.get("size") or _parse_size(_default_size_for_prompt(prompt))
        from_image = spec.get("from_image")
        strength = spec.get("strength")
        p800_art = spec.get("_p800_art")
        repeating_surface = p800_art == "tile" if p800_art else is_repeating_surface(spec)
        parent_prompt = (
            prompt_by_name.get(from_image)
            or prompt_by_name.get(_safe_filename(from_image))
            or ""
        ) if from_image else ""
        parent_identity = _strip_idle_orientation_locks(parent_prompt)
        # Append background suffix for sprite assets (not full-bleed backgrounds).
        # FLUX2 klein: solid white (not "transparent" — it draws checkerboard).
        # Z-Image: transparent hint + chroma-key safety net below.
        gen_prompt = prompt
        if p800_art:
            from p800_sprites import drawing_prompt
            gen_prompt = drawing_prompt(spec, parent_identity, white=_needs_keyed_white_bg(image_generator))
        elif repeating_surface:
            gen_prompt = (
                f"{prompt}, opaque texture fills the entire image, "
                "no margin, no border or backdrop"
            )
        elif not _is_full_bleed_asset_name(name):
            gen_prompt = _ensure_sprite_bg_prompt(gen_prompt, image_generator)
        # Sprite facing/orientation is NOT pinned or rewritten here — that
        # convention now lives in the playbook (directional-art-faces-right),
        # which teaches the model to author one right-facing pose set and flip
        # in code. The pipeline stays genre/art-policy free.
        # B2: include parent file's mtime in the cache key for img2img so
        # regenerating a parent invalidates downstream frames.
        # A legacy semantic hit could have cached the wrong pose or color under
        # an exact key. Explicit art briefs use a separate, exact-render cache.
        cache_model = model_id + "|exact-art-v1" if spec.get("art_reference") else model_id
        if p800_art:
            # Cache the actual renderer input, including the pose, matte and backend.
            key = _cache_key(f"{model_id}|{type(image_generator).__name__}|p800-{p800_art}-v2", gen_prompt, size)
        elif from_image and from_image in out:
            parent_path = out[from_image]
            try:
                parent_sig = f"{parent_path.stat().st_size}:{int(parent_path.stat().st_mtime)}"
            except OSError:
                parent_sig = "missing"
            cache_basis = f"{cache_model}|img2img|{from_image}|{parent_sig}|{strength}|{parent_identity}|{prompt}|{size}"
            key = hashlib.sha256(cache_basis.encode("utf-8")).hexdigest()[:32]
        else:
            key = _cache_key(cache_model, gen_prompt if repeating_surface else prompt, size)
        # Cache filename: human-readable `<name>__<hash6>.png`. The
        # 6-char hash slice keeps the cache deterministic (same prompt
        # + size = same file = cache hit) while letting you scan
        # _asset_cache/ visually. Old SHA32 filenames in existing
        # caches become orphans and naturally regenerate under the
        # new name on next request.
        cache_path = cache_root / f"{name}__{key[:6]}.png"
        target_path = session_dir / f"{name}.png"
        stat: dict[str, Any] = {
            "name": name,
            "prompt": (gen_prompt if p800_art else prompt)[:140],
            "target_size": list(size),
            "cache_hit": False,
            "gen_seconds": 0.0,
            "bg_color": None,
            "alpha_pixel_ratio": 0.0,
            "from_image": from_image,
            "strength": strength,
        }
        if cache_path.exists():
            # Re-chroma cached sprites so older white/checkerboard caches
            # become RGBA transparent (pipeline upgrade must not require
            # manual cache wipes).
            if not p800_art and not repeating_surface and not _is_full_bleed_asset_name(name):
                try:
                    from PIL import Image
                    with Image.open(cache_path) as src_img:
                        src_img.load()
                        keyed, ck_stats = _resize_and_chroma_sprite(src_img, size)
                        stat["bg_color"] = (
                            list(ck_stats["bg_color"])
                            if ck_stats["bg_color"] is not None else None
                        )
                        stat["alpha_pixel_ratio"] = ck_stats["alpha_pixel_ratio"]
                        if ck_stats.get("checkerboard_bg"):
                            stat["checkerboard_bg"] = ck_stats["checkerboard_bg"]
                        keyed.save(cache_path, format="PNG")
                except Exception:
                    pass
            _link_or_copy(cache_path, target_path)
            out[name] = target_path.resolve()
            stat["cache_hit"] = True
            stat["gen_seconds"] = round(time.time() - t0, 3)
            _attach_diffuser_stat(stat, image_generator)
            asset_stats.append(stat)
            # Phase 1C — make progress visible LIVE by publishing
            # the partial stats list after each asset, so the TUI
            # poller can render "Sprites: 4/12 · 2.9s avg" while gen
            # is still running. Caller polls `image_generator.last_stats`
            # at the existing 1 Hz status tick.
            try:
                image_generator.last_stats = list(asset_stats)  # type: ignore[attr-defined]
            except Exception:
                pass
            continue
        # Cross-session library lookup — only for root assets (img2img
        # children depend on session-local parents). Returns the path
        # of a semantically-similar prior-session asset, or None.
        if library is not None and not p800_art and not from_image and not repeating_surface and not spec.get("art_reference"):
            try:
                hit = library.retrieve(
                    prompt=prompt,
                    modality="sprite",
                    size_or_duration=size,
                )
            except Exception:
                hit = None
            if hit is not None:
                try:
                    _link_or_copy(hit.absolute_path, target_path)
                    # Also seed the per-project _asset_cache so the
                    # in-session exact cache benefits too.
                    _link_or_copy(hit.absolute_path, cache_path)
                    library.touch(hit.entry.id)
                    out[name] = target_path.resolve()
                    stat["library_hit"] = True
                    stat["library_score"] = round(hit.score, 3)
                    stat["library_source_prompt"] = hit.entry.prompt[:80]
                    stat["gen_seconds"] = round(time.time() - t0, 3)
                    _attach_diffuser_stat(stat, image_generator)
                    asset_stats.append(stat)
                    continue
                except Exception:
                    # Fall through to generation on copy failures.
                    pass
        # Cache miss — generate. img2img path when from_image resolves;
        # txt2img otherwise.
        gen_path: str | None = None
        if from_image:
            # POSE / ANIMATION FRAME → TXT2IMG, not img2img. img2img (any model,
            # any strength) stays locked to the idle init at guidance_scale=0
            # (proven 2026-05-30, animation_ab/). We regenerate the pose from
            # the SHARED character description (the parent/idle prompt) + this
            # frame's pose clause, on the FIXED seed — same character, real
            # pose. parent prompt carries the character + style so the frame
            # matches; this frame's prompt carries the pose.
            # Pose clause FIRST. Prepending parent then pose (old order) left
            # idle orientation locks like "facing straight up" dominating the
            # prompt — 1942 run_13 bank/roll frames came back ~97% identical
            # to idle (deltas 0.02–0.04) despite strength 0.55–0.6. Lead with
            # the NEW pose, keep parent as character/style trailing context.
            # Also strip idle orientation phrases from the parent so they
            # cannot cancel bank/tilt/roll wording in the pose clause.
            if p800_art:
                merged = gen_prompt
            elif parent_identity:
                merged = f"{prompt}, {parent_identity}" if prompt else parent_identity
            else:
                merged = prompt
            if from_image not in out and from_image not in prompt_by_name:
                stat["parent_missing"] = from_image
            stat["pose_txt2img"] = True
            stat["merged_prompt"] = merged[:240]
            if not p800_art and not _is_full_bleed_asset_name(name):
                merged = _ensure_sprite_bg_prompt(merged, image_generator)
            gen_path = _safe_generate(image_generator, merged)
        else:
            gen_path = _safe_generate(image_generator, gen_prompt)
        if gen_path is None:
            # Pull the real error from the most recently-used generator
            # so the user sees the actual cause — import error, model
            # path miss, fp16 NaN, real NSFW filter, or empty result
            # struct — instead of a one-size-fits-all canned message.
            err_txt2img = getattr(image_generator, "_last_error", None)
            err_img2img = (
                getattr(img2img_generator, "_last_error", None)
                if img2img_generator is not None else None
            )
            real_err = err_img2img or err_txt2img
            stat["error"] = (
                f"diffuser failed: {real_err}" if real_err else
                "diffuser returned None (no exception captured — check "
                "generator's _last_error attribute)"
            )
            stat["gen_seconds"] = round(time.time() - t0, 3)
            _attach_diffuser_stat(
                stat,
                img2img_generator
                if from_image and not stat.get("fallback_to_txt2img")
                else image_generator,
            )
            asset_stats.append(stat)
            # Phase 1C — make progress visible LIVE by publishing
            # the partial stats list after each asset, so the TUI
            # poller can render "Sprites: 4/12 · 2.9s avg" while gen
            # is still running. Caller polls `image_generator.last_stats`
            # at the existing 1 Hz status tick.
            try:
                image_generator.last_stats = list(asset_stats)  # type: ignore[attr-defined]
            except Exception:
                pass
            continue
        try:
            from PIL import Image
            with Image.open(gen_path) as src_img:
                src_img.load()
                stat["native_size"] = [src_img.width, src_img.height]
                if repeating_surface or p800_art == "scene":
                    src_img.convert("RGB").resize(size, Image.LANCZOS).save(cache_path, format="PNG")
                else:
                    keyed, ck_stats = _resize_and_chroma_sprite(src_img, size, edge_only=bool(p800_art))
                    stat["bg_color"] = (
                        list(ck_stats["bg_color"])
                        if ck_stats["bg_color"] is not None else None
                    )
                    stat["alpha_pixel_ratio"] = ck_stats["alpha_pixel_ratio"]
                    if ck_stats.get("checkerboard_bg"):
                        stat["checkerboard_bg"] = ck_stats["checkerboard_bg"]
                    if not _is_full_bleed_asset_name(name):
                        if ck_stats["alpha_pixel_ratio"] < 0.15:
                            stat["checkerboard_bg_suspect"] = True
                        elif ck_stats["alpha_pixel_ratio"] <= 0.85:
                            stat["partial_alpha_character_candidate"] = True
                    keyed.save(cache_path, format="PNG")
            _link_or_copy(cache_path, target_path)
            out[name] = target_path.resolve()
            # Derived-frame sanity: if this asset was chained from a parent
            # (from_image) and looks near-identical to it, the requested pose
            # change probably didn't render. Record the delta; the caller
            # turns a small value into a model-facing warning.
            if from_image and from_image in out and p800_art not in ("scene", "tile"):
                pdelta = _derived_frame_delta(target_path, out[from_image])
                if pdelta is not None:
                    stat["parent_delta"] = round(pdelta, 4)
                    # run_13 fighter showcase: 5/8 derived frames stayed
                    # near-identical to idle after the first txt2img pass.
                    # One-shot retry with amplified pose wording (pose frames
                    # are txt2img — img2img locks to idle at any strength).
                    # Plan "strength bump" is recorded for cache/stats only.
                    if pdelta < _DERIVED_FRAME_MIN_DELTA:
                        retry_strength = min(
                            0.9, float(strength or 0.55) + 0.2
                        )
                        amplified = (
                            "EXTREME visible pose asymmetry, clear "
                            "silhouette change from idle: " + merged
                        )
                        if p800_art:
                            amplified = "Exaggerate the new pose. " + merged
                        elif not _is_full_bleed_asset_name(name):
                            amplified = _ensure_sprite_bg_prompt(
                                amplified, image_generator
                            )
                        retry_gen = _safe_generate(
                            image_generator, amplified
                        )
                        if retry_gen is not None:
                            try:
                                with Image.open(retry_gen) as retry_img:
                                    retry_img.load()
                                    retry_keyed, retry_ck = (
                                        _resize_and_chroma_sprite(
                                            retry_img, size, edge_only=bool(p800_art)
                                        )
                                    )
                                    # Write to a side file so we can compare
                                    # without clobbering until we know better.
                                    retry_tmp = (
                                        session_dir
                                        / f"{name}__pose_retry.png"
                                    )
                                    retry_keyed.save(
                                        retry_tmp, format="PNG"
                                    )
                                retry_delta = _derived_frame_delta(
                                    retry_tmp, out[from_image]
                                )
                                if (
                                    retry_delta is not None
                                    and retry_delta > pdelta
                                ):
                                    # Prefer the on-disk retry PNG (safer than
                                    # re-saving a PIL image after the with-block).
                                    _link_or_copy(retry_tmp, cache_path)
                                    _link_or_copy(cache_path, target_path)
                                    out[name] = target_path.resolve()
                                    stat["parent_delta"] = round(
                                        retry_delta, 4
                                    )
                                    stat["pose_retry"] = True
                                    stat["pose_retry_strength"] = (
                                        retry_strength
                                    )
                                    stat["pose_retry_delta"] = round(
                                        retry_delta, 4
                                    )
                                    pdelta = retry_delta
                                    # Refresh chroma stats from the kept frame.
                                    stat["bg_color"] = (
                                        list(retry_ck["bg_color"])
                                        if retry_ck["bg_color"] is not None
                                        else None
                                    )
                                    stat["alpha_pixel_ratio"] = (
                                        retry_ck["alpha_pixel_ratio"]
                                    )
                                else:
                                    stat["pose_retry"] = True
                                    stat["pose_retry_kept_first"] = True
                                    if retry_delta is not None:
                                        stat["pose_retry_delta"] = round(
                                            retry_delta, 4
                                        )
                            except Exception as _retry_err:
                                stat["pose_retry_error"] = (
                                    f"{type(_retry_err).__name__}: "
                                    f"{str(_retry_err)[:80]}"
                                )
                    # #5: a pose frame that actually MOVED (delta over the
                    # clone floor) is worth remembering — record the exact
                    # prompt so future animation games reuse the proven recipe.
                    # Keyed by entity stem (from the parent) + pose (this
                    # frame's distinguishing tokens). Library is production-only.
                    if library is not None:
                        try:
                            _stem = (from_image.split("_", 1)[0] or from_image).lower()
                            _toks = [p for p in name.split("_")
                                     if p and not p.isdigit() and p.lower() != _stem]
                            _pose = "_".join(_toks) or name
                            if library.admit_pose_recipe(
                                stem=_stem, pose=_pose,
                                prompt=prompt, delta=pdelta,
                            ):
                                stat["pose_recipe_saved"] = True
                        except Exception:
                            pass
            # Admit root-prompt sprites to the cross-session library.
            # We skip img2img children because their value is tied to a
            # session-specific parent that isn't admitted.
            if library is not None and not p800_art and not from_image and not repeating_surface:
                try:
                    library.admit(
                        prompt=prompt,
                        modality="sprite",
                        size_or_duration=size,
                        source_path=target_path,
                    )
                    stat["library_admitted"] = True
                except Exception:
                    pass
        except Exception as e:
            stat["error"] = f"{type(e).__name__}: {str(e)[:120]}"
        finally:
            stat["gen_seconds"] = round(time.time() - t0, 3)
            _attach_diffuser_stat(
                stat,
                img2img_generator
                if from_image and not stat.get("fallback_to_txt2img")
                else image_generator,
            )
            asset_stats.append(stat)
            # Phase 1C — same live-publish for the success branch.
            try:
                image_generator.last_stats = list(asset_stats)  # type: ignore[attr-defined]
            except Exception:
                pass
    # Stash stats on the generator so the caller can read them out.
    try:
        image_generator.last_stats = asset_stats  # type: ignore[attr-defined]
    except Exception:
        pass
    if errors is not None:
        errors.update({record["name"]: record["error"] for record in asset_stats if record.get("error")})
    return out


def diffuser_display_label(generator: Any | None = None) -> str:
    """UI/status label for the active sprite generator (instance or env).

    Must match `per_asset.diffuser` / `gpu_status.diffuser_kind` when a
    generator is loaded; otherwise mirrors DIFFUSER_TXT2IMG_BACKBONE so
    status text does not hardcode Z-Image while FLUX2 is selected.
    """
    if generator is not None:
        try:
            import gpu_status as _gs
            return _gs.diffuser_kind(generator)
        except Exception:
            pass
    import os as _os
    backbone = (_os.environ.get("DIFFUSER_TXT2IMG_BACKBONE") or "").strip().lower()
    if backbone in ("flux2", "flux"):
        return "FLUX2-klein (mflux)"
    if backbone in ("qwen", "qwen21", "qwen-image", "qwen-image-2.1"):
        return "Qwen-Image-2.1 (mflux)"
    # Mirror _construct_generator() macOS auto-selection when no generator is
    # loaded yet so Phase A status logs don't say "loading Z-Image-Turbo" when
    # FLUX2-klein (mflux) is what actually loads (DONKEYK2 20261128).
    if sys.platform == "darwin":
        if _resolve_flux2_path() and _resolve_mflux_generate_flux2():
            return "FLUX2-klein (mflux)"
        if _resolve_qwen21_path() and _resolve_mflux_generate_qwen21():
            return "Qwen-Image-2.1 (mflux)"
    return "Z-Image-Turbo"


def _attach_diffuser_stat(stat: dict[str, Any], gen: Any | None) -> None:
    """Status-panel fields: which diffuser ran and on which GPU."""
    if gen is None:
        return
    try:
        import gpu_status as _gs
    except Exception:
        return
    stat["diffuser"] = _gs.diffuser_kind(gen)
    stat["gpu"] = (
        _gs.diffuser_placement(gen)
        if getattr(gen, "_pipeline", None) is not None
        else "not loaded"
    )


def _safe_generate(gen: Any, prompt: str) -> str | None:
    """Wrap ImageGenerator.generate(prompt) so a single failure (OOM,
    NSFW filter, network) doesn't poison the whole batch.

    On exception, stamps `gen._last_error` with the real traceback so
    the caller can surface it via `last_stats[i]["error"]` instead of
    a canned guess.
    """
    try:
        return gen.generate(prompt)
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


def _safe_call_img2img(
    fn: Any,
    prompt: str,
    init_image_path: str,
    strength: float,
) -> str | None:
    """Like _safe_img2img but for a bound img2img METHOD (e.g. the main
    Z-Image generator's `generate_img2img`), which takes the same args but
    is not the generator's `.generate`. Never propagates."""
    try:
        return fn(prompt, init_image_path, strength=strength)
    except Exception:
        return None


def _safe_img2img(
    gen: Any,
    prompt: str,
    init_image_path: str,
    strength: float,
) -> str | None:
    """B2: parallel to _safe_generate for the img2img path. Same exception
    discipline — never propagate; stash the trace on _last_error so the
    asset stats line tells the user exactly why a frame failed.
    """
    try:
        return gen.generate(prompt, init_image_path, strength=strength)
    except Exception as e:
        import traceback as _tb
        try:
            gen._last_error = (
                f"_safe_img2img caught {type(e).__name__}: {e!s} | "
                f"trace: {_tb.format_exc().splitlines()[-3:]}"
            )
        except Exception:
            pass
        return None


def _ensure_transparent_prompt(prompt: str) -> str:
    """Append transparent-background hint when the model omitted it."""
    if "transparent" in prompt.lower():
        return prompt
    return f"{prompt}, transparent background"


# FLUX2-klein often renders a fake Photoshop checkerboard when asked for
# "transparent background". Ask for solid white instead; chroma-key below
# removes it. (mflux does NOT support --negative-prompt on FLUX.2 klein.)
_FLUX2_BG_SUFFIX = "solid pure white background, no checkerboard, no grid"


def _is_flux2_mflux_generator(generator: Any) -> bool:
    return type(generator).__name__ == "Flux2KleinMfluxGenerator"


def _needs_keyed_white_bg(generator: Any) -> bool:
    """mflux sprite models draw a checkerboard if asked for transparency."""
    return type(generator).__name__ in (
        "Flux2KleinMfluxGenerator",
        "QwenImage21MfluxGenerator",
    )


def _ensure_sprite_bg_prompt(prompt: str, generator: Any) -> str:
    """Background wording matched to the active sprite generator.

    Deliverable is always an RGBA PNG with real alpha (via chroma-key below).
    FLUX2 and Qwen-Image-2.1 cannot paint literal transparency — we ask for
    solid white, then key it out. Z-Image gets 'transparent background'.
    """
    if not _needs_keyed_white_bg(generator):
        return _ensure_transparent_prompt(prompt)
    p = prompt.strip()
    if "transparent" in p.lower():
        # FLUX interprets this as "draw the transparency grid" — strip it.
        p = re.sub(r",?\s*transparent\s+background\b", "", p, flags=re.I).strip(" ,")
    low = p.lower()
    if "solid pure white" in low or "plain white background" in low:
        return p
    return f"{p}, {_FLUX2_BG_SUFFIX}" if p else _FLUX2_BG_SUFFIX


def is_repeating_surface(spec: dict) -> bool:
    """Identify an explicitly tileable texture rather than a sprite cutout."""
    prompt = spec.get("prompt", "")
    return (
        not spec.get("from_image")
        and bool(re.search(r"\b(?:tileable|seamless|repeating|edge[- ]to[- ]edge)\b", prompt, re.I))
        and bool(re.search(r"\b(?:tile|texture|surface|material|continuous fill)\b", prompt, re.I))
        and not re.search(r"\btransparent background\b", prompt, re.I)
    )


def _is_full_bleed_asset_name(name: str) -> bool:
    """Skip transparency suffix for full-screen background assets."""
    n = name.lower()
    return n.startswith("bg_") or n.endswith("_background") or n == "background"


def _resize_and_chroma_sprite(pil_img, size: tuple[int, int], *, edge_only=False) -> tuple[Any, dict]:
    """Remove P800 mattes before resizing to keep white out of sprite edges."""
    from PIL import Image as _Image
    if edge_only:
        from p800_sprites import remove_outer_matte
        rgba = pil_img.convert("RGBA")
        stats = {"bg_color": None}
        if rgba.getchannel("A").getextrema()[0] >= 16:
            keyed, stats = _chroma_key_to_rgba(rgba.copy())
            if stats["bg_color"] is not None:
                rgba = remove_outer_matte(rgba, keyed)
        resized = rgba.resize(size, _Image.LANCZOS)
        clear = sum(resized.getchannel("A").histogram()[:16])
        stats["alpha_pixel_ratio"] = round(clear / (size[0] * size[1]), 3)
        return resized, stats
    if size != (pil_img.width, pil_img.height):
        resized = pil_img.resize(size, _Image.LANCZOS)
    else:
        resized = pil_img
    return _chroma_key_to_rgba(resized)


# 1.3 — chroma-key pass. Z-Image-Turbo (and most diffusion models)
# render with a uniform background even when the prompt says
# "transparent background". The model used to be asked to clean the
# white square at runtime via getImageData / pixel manipulation,
# which CORS-tainted the canvas (see games/traces/using-great-graphics-
# that-you_20260507_103355 for the cascade failure). Right fix is to
# do the chroma-key once, in PIL, before the PNG ever reaches the
# game. RGBA output → drawImage just works with full alpha.

def _is_neutral_bg_pixel(r: int, g: int, b: int) -> bool:
    """True for light gray/white pixels suitable as sprite backdrop."""
    mx = max(r, g, b)
    mn = min(r, g, b)
    if mx < 180:
        return False
    return (mx - mn) <= 40


def _border_rgb_samples(img) -> list[tuple[int, int, int]]:
    """Full perimeter RGB samples (top/bottom rows + left/right cols)."""
    if img.mode != "RGB":
        img = img.convert("RGB")
    w, h = img.size
    px = img.load()
    border: list[tuple[int, int, int]] = []
    for x in range(w):
        border.append(px[x, 0])
        border.append(px[x, h - 1])
    for y in range(h):
        border.append(px[0, y])
        border.append(px[w - 1, y])
    return border


def _detect_bg_color(img) -> tuple[int, int, int] | None:
    """Sample corners + edge midpoints; return dominant backdrop color.

    Accept >=6/8 agreement, or >=5/8 when the cluster is near-white/light-gray
    (figure often eats one edge sample and would otherwise stay opaque).
    """
    if img.mode != "RGB":
        img = img.convert("RGB")
    w, h = img.size
    px = img.load()
    samples = [
        px[0, 0],            px[w - 1, 0],
        px[0, h - 1],        px[w - 1, h - 1],
        px[w // 2, 0],       px[w // 2, h - 1],
        px[0, h // 2],       px[w - 1, h // 2],
    ]
    # Group samples within tolerance — find the largest cluster.
    tol = 16
    best: tuple[tuple[int, int, int], int] | None = None
    for s in samples:
        n = sum(
            1 for o in samples
            if (abs(o[0] - s[0]) <= tol
                and abs(o[1] - s[1]) <= tol
                and abs(o[2] - s[2]) <= tol)
        )
        if best is None or n > best[1]:
            best = (s, n)
    if best is None:
        return None
    if best[1] >= 6:
        return best[0]
    if best[1] >= 5 and _is_neutral_bg_pixel(*best[0]):
        return best[0]
    return None


def _detect_neutral_border_majority_bg(img) -> tuple[int, int, int] | None:
    """Fallback when 8-point sampling fails but the border is mostly neutral.

    If >=35% of border pixels are near-white/gray and one cluster dominates,
    use it as bg. Two strong neutral tones → defer to checkerboard detector.
    """
    border = _border_rgb_samples(img)
    if not border:
        return None
    neutrals = [c for c in border if _is_neutral_bg_pixel(*c)]
    if len(neutrals) / len(border) < 0.35:
        return None
    tol = 16
    clusters: list[tuple[tuple[int, int, int], int]] = []
    for s in neutrals:
        matched = False
        for i, (center, count) in enumerate(clusters):
            if all(abs(s[j] - center[j]) <= tol for j in range(3)):
                clusters[i] = (center, count + 1)
                matched = True
                break
        if not matched:
            clusters.append((s, 1))
    if not clusters:
        return None
    clusters.sort(key=lambda item: item[1], reverse=True)
    center, n = clusters[0]
    if n / len(neutrals) < 0.5:
        return None
    if len(clusters) >= 2 and clusters[1][1] / len(neutrals) >= 0.25:
        return None
    return center


def _detect_checkerboard_bg_colors(img) -> list[tuple[int, int, int]] | None:
    """When FLUX2 draws a fake transparency grid, return its two neutral tones.

    Samples the full border strip. Requires two distinct neutral clusters
    covering >= 60% of border pixels — avoids masking multicolor scenes.
    """
    border = _border_rgb_samples(img)
    if not border:
        return None

    tol = 16
    clusters: list[tuple[tuple[int, int, int], int]] = []
    for s in border:
        if not _is_neutral_bg_pixel(s[0], s[1], s[2]):
            continue
        matched = False
        for i, (center, count) in enumerate(clusters):
            if all(abs(s[j] - center[j]) <= tol for j in range(3)):
                clusters[i] = (center, count + 1)
                matched = True
                break
        if not matched:
            clusters.append((s, 1))
    if len(clusters) < 2:
        return None
    clusters.sort(key=lambda item: item[1], reverse=True)
    c1, n1 = clusters[0]
    c2, n2 = clusters[1]
    if (n1 + n2) / len(border) < 0.6:
        return None
    if sum(abs(c1[i] - c2[i]) for i in range(3)) < 20:
        return None
    return [c1, c2]


def _apply_chroma_key_alpha(img, bg: tuple[int, int, int],
                             tolerance: int = 24) -> tuple[Any, float]:
    """Convert pixels within `tolerance` of `bg` to alpha=0.

    Returns (rgba_image, alpha_pixel_ratio). The ratio is the fraction
    of pixels that became transparent — useful for trace logging.
    Border pixels also get a small alpha falloff so edges don't look
    fringy after chroma-keying.
    """
    if img.mode != "RGBA":
        img = img.convert("RGBA")
    px = img.load()
    w, h = img.size
    bg_r, bg_g, bg_b = bg
    masked = 0
    total = w * h
    for y in range(h):
        for x in range(w):
            r, g, b, a = px[x, y]
            dr = abs(r - bg_r)
            dg = abs(g - bg_g)
            db = abs(b - bg_b)
            if dr <= tolerance and dg <= tolerance and db <= tolerance:
                px[x, y] = (r, g, b, 0)
                masked += 1
    return img, (masked / total if total else 0.0)


def _apply_chroma_key_alpha_multi(
    img,
    bgs: list[tuple[int, int, int]],
    tolerance: int = 24,
) -> tuple[Any, float]:
    """Key multiple backdrop colors (e.g. FLUX2 checkerboard white + gray)."""
    if img.mode != "RGBA":
        img = img.convert("RGBA")
    px = img.load()
    w, h = img.size
    masked = 0
    total = w * h
    for y in range(h):
        for x in range(w):
            r, g, b, a = px[x, y]
            if a == 0:
                continue
            for bg_r, bg_g, bg_b in bgs:
                if (
                    abs(r - bg_r) <= tolerance
                    and abs(g - bg_g) <= tolerance
                    and abs(b - bg_b) <= tolerance
                ):
                    px[x, y] = (r, g, b, 0)
                    masked += 1
                    break
    return img, (masked / total if total else 0.0)


def _chroma_key_to_rgba(pil_img) -> tuple[Any, dict]:
    """Top-level helper: detect background color, apply alpha mask,
    return the RGBA image plus a small stats dict for tracing.

    Stats dict shape:
      {"bg_color": (r,g,b) | None, "alpha_pixel_ratio": float,
       "checkerboard_bg": [(r,g,b), ...] | omitted}

    If no dominant bg color was detected, tries a two-tone checkerboard
    fallback (FLUX2-klein fake transparency grid). If that also fails,
    converts to RGBA without masking.
    """
    stats: dict[str, Any] = {"bg_color": None, "alpha_pixel_ratio": 0.0}
    bg = _detect_bg_color(pil_img)
    if bg is None:
        bg = _detect_neutral_border_majority_bg(pil_img)
    if bg is not None:
        stats["bg_color"] = bg
        keyed, ratio = _apply_chroma_key_alpha(pil_img, bg)
        stats["alpha_pixel_ratio"] = round(ratio, 3)
        return keyed, stats
    checker = _detect_checkerboard_bg_colors(pil_img)
    if checker:
        stats["bg_color"] = checker[0]
        stats["checkerboard_bg"] = [list(c) for c in checker]
        keyed, ratio = _apply_chroma_key_alpha_multi(pil_img, checker)
        stats["alpha_pixel_ratio"] = round(ratio, 3)
        return keyed, stats
    # No clear bg — convert mode but skip masking.
    if pil_img.mode != "RGBA":
        pil_img = pil_img.convert("RGBA")
    return pil_img, stats


def _link_or_copy(src: Path, dst: Path) -> None:
    """Hardlink first (free, instant); fall back to copy. Used to give
    each session a stable per-name path even when the actual PNG bytes
    came from the cache."""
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


def _filter_existing_assets(
    asset_paths: dict[str, Path],
) -> dict[str, Path]:
    """Drop entries whose PNG isn't on disk so we never inject a path
    the page will hit as ERR_FILE_NOT_FOUND. Floppy-birds trace burned
    iterations chasing missing-file console errors that the model could
    not fix because the corresponding code reference was correct.
    """
    kept: dict[str, Path] = {}
    dropped: list[str] = []
    for name, path in asset_paths.items():
        try:
            if Path(path).exists():
                kept[name] = path
            else:
                dropped.append(name)
        except Exception:
            dropped.append(name)
    if dropped:
        print(
            f"[assets] dropped {len(dropped)} missing PNG path(s) "
            f"before injection: {', '.join(dropped[:5])}"
            + ("…" if len(dropped) > 5 else ""),
            flush=True,
        )
    return kept


def write_browser_texture_pack(
    asset_paths: dict[str, Path], output: Path, *, models: dict[str, Path] | None = None,
) -> list[str]:
    """Package WebGL media as a data-only script for stock file:// browsers."""
    from base64 import b64encode
    from os.path import relpath

    textures = {}
    sources = {}
    for name, path in _filter_existing_assets(asset_paths).items():
        if Path(path).suffix.lower() == ".png":
            encoded = b64encode(Path(path).read_bytes()).decode("ascii")
            textures[name] = f"data:image/png;base64,{encoded}"
            sources[name] = Path(relpath(path, output.parent)).as_posix()
    model_urls = {}
    for name, path in (models or {}).items():
        try:
            encoded = b64encode(path.read_bytes()).decode("ascii")
        except OSError:
            continue
        model_urls[name] = "data:model/gltf-binary;base64," + encoded
    if textures or model_urls:
        contents = (
            "// source-pngs: " + json.dumps(sources) + "\n"
            "window.CODING_BOX_TEXTURES = " + json.dumps(textures) + ";\n"
        )
        if model_urls:
            contents += "window.CODING_BOX_MODELS = " + json.dumps(model_urls) + ";\n"
        output.parent.mkdir(parents=True, exist_ok=True)
        if not output.is_file() or output.read_text(encoding="utf-8") != contents:
            output.write_text(contents, encoding="utf-8")
    return list(textures)


def render_asset_paths_block(
    asset_paths: dict[str, Path], session_html_path: Path | str,
) -> str:
    """Build the injection block listing generated asset paths.

    Paths are resolved relative to the directory of the HTML file so
    the model can `<img src="./<name>.png">` directly. Empty input →
    empty string (caller should not inject).

    The phrasing is intentionally aggressive ("YOU MUST", "REGRESSION
    IF YOU DON'T") because small models (qwen3.6, gpt-oss) default to
    procedural ctx.fillRect drawing — that's what's in their training
    distribution. Without explicit, repeated instruction to use the
    PNGs, the model treats the asset list as descriptive rather than
    actionable, and ships a bare procedural game.
    """
    if not asset_paths:
        return ""
    asset_paths = _filter_existing_assets(asset_paths)
    if not asset_paths:
        return ""
    html_dir = Path(session_html_path).resolve().parent
    lines = [
        "================ GENERATED ASSETS (sprites) ================",
        "Z-Image-Turbo generated these PNGs and saved them next to your",
        "HTML file. YOU MUST USE THEM via `new Image()` + `drawImage()`",
        "for EVERY entity listed below. Procedural ctx.fillRect drawing",
        "for these entities IS A REGRESSION on this turn — the user",
        "explicitly asked for sprite art and got the PNGs you requested.",
        "",
        "ULTRA IMPORTANT — pattern you MUST follow:",
        "",
        "  // 1. Build an asset-loader (do this ONCE at startup):",
        "  const ASSETS = {};",
        # COMMENT: harness polls window._assetsReady (run_17 roguelike set local-only).
        "  let _assetsReady = false;",
        "  const PATHS = {",
    ]
    for name, path in asset_paths.items():
        try:
            rel = Path(path).resolve().relative_to(html_dir)
        except ValueError:
            rel = path
        lines.append(f"    '{name}': './{rel}',")
    lines += [
        "  };",
        "  async function loadAssets() {",
        "    for (const [name, src] of Object.entries(PATHS)) {",
        "      const img = new Image();",
        "      img.src = src;",
        "      ASSETS[name] = img;",
        "      try { await img.decode(); } catch (e) { console.warn('asset failed', name, e); }",
        "    }",
        "    for (const k in _spriteCache) delete _spriteCache[k];",
        "    _assetsReady = true;",
        "    window._assetsReady = true;",
        "  }",
        "  // COPY the exact PATHS keys above — do NOT invent alternate key names.",
        "  // 2. Start RAF IMMEDIATELY; load assets in the background:",
        "  //    Never gate requestAnimationFrame behind every image decode.",
        "  //    If one PNG fails, the game must still render fallbacks and respond.",
        "  requestAnimationFrame(frame);",
        "  loadAssets();",
        "",
        "  // 3. ALWAYS fetch sprites through this resolver — NEVER index ASSETS",
        "  //    directly. It tolerates small key-naming differences, the #1 cause",
        "  //    of 'I generated art but the game shows colored boxes': you build",
        "  //    key 'left_idle' but the asset is 'left_fighter_idle', so",
        "  //    ASSETS['left_idle'] is undefined and you silently draw a rectangle.",
        "  //    Resolves by exact, then normalized, then token match; caches result.",
        "  const _spriteCache = {};",
        "  function sprite(key) {",
        "    if (_spriteCache[key] !== undefined) {",
        "      // Retry while loadAssets() is still populating ASSETS — Chrome often",
        "      // draws before the dict is full; an early null cache is permanent",
        "      // until reload (Safari usually wins the race so art 'just works').",
        "      if (_spriteCache[key] === null && !_assetsReady) delete _spriteCache[key];",
        "      else return _spriteCache[key];",
        "    }",
        "    let img = ASSETS[key];",
        "    if (!img) {",
        "      const norm = s => String(s).toLowerCase().replace(/[^a-z0-9]/g, '');",
        "      const want = norm(key), names = Object.keys(ASSETS);",
        "      let hit = names.find(n => norm(n) === want)",
        "             || names.find(n => norm(n).includes(want) || want.includes(norm(n)));",
        "      if (!hit) {",
        "        const toks = want.match(/[a-z]+|[0-9]+/g) || []; let best = 0;",
        "        let ties = [];",
        "        for (const n of names) { const nn = norm(n); let sc = 0;",
        "          for (const t of toks) if (t.length >= 3 && nn.includes(t)) sc += t.length;",
        "          if (sc > best) { best = sc; ties = [n]; }",
        "          else if (sc === best && sc > 0) ties.push(n); }",
        "        if (ties.length === 1) hit = ties[0];",
        "        else if (ties.length > 1) {",
        "          const etoks = want.match(/[a-z]+\\d+|\\d+|[a-z]+/g) || [];",
        "          let tb = -1, tbHit = ties[0];",
        "          for (const n of ties) {",
        "            const nn = norm(n); let sc2 = 0;",
        "            for (const t of etoks) if (t.length >= 2 && nn.includes(t)) sc2 += t.length;",
        "            if (sc2 > tb) { tb = sc2; tbHit = n; }",
        "            else if (sc2 === tb) {",
        "              let pref = 0;",
        "              for (let i = 0; i < want.length && i < nn.length && want[i] === nn[i]; i++) pref++;",
        "              const oh = norm(tbHit); let oldPref = 0;",
        "              for (let i = 0; i < want.length && i < oh.length && want[i] === oh[i]; i++) oldPref++;",
        "              if (pref > oldPref) tbHit = n;",
        "            }",
        "          }",
        "          hit = tbHit;",
        "        }",
        "      }",
        "      img = hit ? ASSETS[hit] : null;",
        "    }",
        "    // Cache the resolved IMAGE OBJECT, NOT a readiness verdict. A key that",
        "    // matches an asset name is cached even while its PNG is still decoding",
        "    // — the live Image's naturalWidth flips to >0 once decode finishes, so",
        "    // the next frame draws it (self-healing). Do the naturalWidth check at",
        "    // DRAW time (step 4), never here: caching `null` for a still-decoding",
        "    // image makes the miss permanent and is the #1 'reload a few times and",
        "    // the art appears' bug. Cache null ONLY when the key matches no asset",
        "    // name at all (a true, permanent miss), and record THAT in",
        "    // window.__assetMisses so the harness can fail a real key-drift bug.",
        "    // Never cache null before _assetsReady — ASSETS may still be filling.",
        "    if (img) {",
        "      _spriteCache[key] = img;",
        "    } else if (_assetsReady) {",
        "      (window.__assetMisses = window.__assetMisses || {})[key] = 1;",
        "      _spriteCache[key] = null;",
        "    }",
        "    return img || null;",
        "  }",
        "  function drawEntity(key, x, y, w, h) {",
        "    const img = sprite(key);",
        "    if (img && img.complete && img.naturalWidth > 0) {",
        "      ctx.drawImage(img, x - w / 2, y - h / 2, w, h);",
        "    } else {",
        "      ctx.fillStyle = '#f0f'; ctx.fillRect(x - w / 2, y - h / 2, w, h);",
        "      ctx.fillStyle = '#000'; ctx.font = '12px monospace';",
        "      ctx.fillText('MISSING ' + key, x - w / 2 + 2, y - h / 2 + 14);",
        "    }",
        "  }",
        "",
        "  // 4. In draw(): call drawEntity(PATHS_KEY, ...) for EVERY entity.",
        "  //    Use the exact PATHS key strings — never invent aliases.",
        "  drawEntity('example_key', cx, cy, 64, 64);",
        "",
        "  // 5. Readiness check at DRAW time (same as drawEntity):",
        "  const img = sprite(key);",
        "  if (img && img.complete && img.naturalWidth > 0) {",
        "    ctx.drawImage(img, x, y, w, h);",
        "  } else {",
        "    ctx.fillStyle = '#f0f'; ctx.fillRect(x, y, w, h);",
        "    ctx.fillStyle = '#000'; ctx.font = '12px monospace';",
        "    ctx.fillText('MISSING ' + key, x + 2, y + 14);",
        "  }",
        "",
        "MANDATORY ITER-1 WIRING — every PATHS key MUST appear in draw() via",
        "drawEntity() or ctx.drawImage(sprite('KEY'), ...) on this turn:",
    ]
    names_checklist = ", ".join(asset_paths.keys())
    lines.append(f"  {names_checklist}")
    lines += [
        "",
        "Available assets — name → relative path:",
    ]
    for name, path in asset_paths.items():
        try:
            rel = Path(path).resolve().relative_to(html_dir)
        except ValueError:
            rel = path
        lines.append(f"  - {name}: ./{rel}")
    lines.append("")
    lines.append(
        "If you fall back to procedural drawing for an entity that has "
        "a sprite above, you have FAILED THIS TURN. The seed code is "
        "procedural by default — REPLACE its draw bodies with "
        "drawImage() calls."
    )
    lines.append("")
    lines.append(
        "ANIMATION — sprites only, no code-drawn limbs: to animate a move "
        "(punch/kick/etc), CYCLE its sprite frames with drawImage over the "
        "active window. NEVER draw a character's arm/leg/fist/body with "
        "ctx.fillRect/arc/lineTo on top of the sprite — those code-drawn "
        "limbs are exactly what users reject. To make NEW pose frames, emit "
        "<assets> as txt2img with the SAME detailed character description "
        "(same hair/gi/headband/build/style) and only change the pose clause "
        "('arm fully extended', 'leg raised high') — do NOT use `from_image` "
        "for a pose change: it returns the idle pose at low strength and a "
        "different character at high strength."
    )
    lines.append("")
    # Sprite orientation/facing guidance lives in the playbook
    # (directional-art-faces-right), not hardcoded here — keeps the asset
    # pipeline free of art-direction policy.
    lines.append(
        "============================================================"
    )
    return "\n".join(lines)


# --- /640png (JMR V1 640×480 + generated STEM-N.png sheets) ----------------

_JMR_STEM_STOP = frozenset({
    "a", "an", "the", "and", "or", "of", "for", "to", "in", "on", "with",
    "build", "make", "game", "clone", "inspired", "html", "canvas",
    "playable", "like", "a", "the",
})


def jmr_title_stem(text: str, fallback: str = "GAME") -> str:
    """8.3-safe FAT stem: A-Z0-9 only, ≤8 chars (GAME_DESIGN.md card names)."""
    raw = (text or "").strip()
    words = re.findall(r"[A-Za-z0-9]+", raw)
    kept: list[str] = []
    for w in words:
        if w.lower() in _JMR_STEM_STOP:
            continue
        kept.append(w)
    joined = "".join(kept).upper()
    joined = re.sub(r"[^A-Z0-9]", "", joined)
    if not joined:
        fb = re.sub(r"[^A-Z0-9]", "", (fallback or "GAME").upper()) or "GAME"
        return fb[:8]
    return joined[:8]


# Folder names under games/ that are harness dirs, not a playable game.
_GAME_FOLDER_RESERVED = frozenset({
    "traces", "snapshots", "candidates", "goodgame",
})


def unique_game_folder_name(
    goal: str,
    games_dir: Path | str,
    *,
    fallback: str = "GAME",
) -> str:
    """≤8-letter A-Z0-9 name from the goal, unique as a folder under games_dir.

    Reuses `jmr_title_stem` (same names as STEM-N.png sheets). On collision
    appends 2, 3, … keeping the result ≤8 chars.
    """
    games_dir = Path(games_dir)
    base = jmr_title_stem(goal, fallback=fallback)

    def _taken(name: str) -> bool:
        if not name or name.startswith("_"):
            return True
        if name.lower() in _GAME_FOLDER_RESERVED:
            return True
        return (games_dir / name).exists()

    if not _taken(base):
        return base
    n = 2
    while n < 1000:
        suffix = str(n)
        name = (base[: max(1, 8 - len(suffix))] + suffix)[:8]
        if not _taken(name):
            return name
        n += 1
    return (base[:4] + "9")[:8]


def jmr_png_filenames(stem: str, count: int) -> list[str]:
    """`STEM-0.png` … `STEM-(n-1).png`, capped at JMR_PNG_MAX_SHEETS."""
    s = jmr_title_stem(stem)
    n = max(0, min(int(count), JMR_PNG_MAX_SHEETS))
    return [f"{s}-{i}.png" for i in range(n)]


# Grouping is NAME-PREFIX based — deliberately NOT a pose-word vocabulary.
# 2026-09-03: a fixed suffix list (idle|walk|attack|…) cannot cover games we
# have not seen. ANIMATIO shipped big_grab/big_win/small_over/small_impact/
# small_fall and every unlisted word split onto its own sheet (2 characters →
# 8 PNGs). Any game may invent any pose word, so the subject prefix — the
# part before the first "_" — is the group, whatever follows it.


def jmr_atlas_group_key(name: str) -> str:
    """Subject prefix: `big_grab` → `big`; a lone `creep` stays `creep`.

    Everything before the FIRST underscore identifies the subject, so all of
    that subject's poses land on one strip regardless of pose wording
    (`small_idle`/`small_over`/`small_impact` → `small`). Distinct subjects
    keep distinct prefixes (`big` vs `small`, `pawn` vs `king`) and stay on
    separate sheets. The frame-index table from `render_jmr_png_paths_block`
    tells the model which frame is which name, so a wider strip is free.
    """
    raw = (name or "").strip()
    if not raw:
        return raw
    return raw.split("_", 1)[0] or raw


# /640png on-glass floor for ANIMATED subjects (a prefix with ≥2 poses =
# a character). FROGGERC / DIGDUGD3 shipped 24 px frogs and diggers because
# the library said "~24x24"; arcade-native 16 px art is ~40 px at 640×480.
# Singles (bullets, dots, balls, HUD icons) are left alone — they are
# legitimately small. Mechanism-only: keyed on frame count, not names.
JMR_PNG_MIN_ANIMATED_PX = 32


def apply_jmr_size_floor(
    specs: list[dict], *, floor: int = JMR_PNG_MIN_ANIMATED_PX,
) -> tuple[list[dict], list[dict]]:
    """Scale up under-sized multi-frame subjects (aspect kept).

    Returns (specs, changes) where each change is
    {"name", "from": [w,h], "to": [w,h]}. Specs are shallow-copied when
    changed; unchanged specs are returned as-is.
    """
    if not specs:
        return specs, []
    counts: dict[str, int] = {}
    for sp in specs:
        counts[jmr_atlas_group_key(str(sp.get("name") or ""))] = (
            counts.get(jmr_atlas_group_key(str(sp.get("name") or "")), 0) + 1
        )
    out: list[dict] = []
    changes: list[dict] = []
    for sp in specs:
        name = str(sp.get("name") or "")
        size = sp.get("size")
        if counts.get(jmr_atlas_group_key(name), 0) < 2 or not size:
            out.append(sp)
            continue
        try:
            w, h = int(size[0]), int(size[1])
        except Exception:
            out.append(sp)
            continue
        m = min(w, h)
        if m <= 0 or m >= floor:
            out.append(sp)
            continue
        k = floor / m
        nw, nh = max(floor, int(round(w * k))), max(floor, int(round(h * k)))
        new = dict(sp)
        new["size"] = (nw, nh)
        out.append(new)
        changes.append({"name": name, "from": [w, h], "to": [nw, nh]})
    return out, changes


def jmr_atlas_groups(names: list[str]) -> list[tuple[str, list[str]]]:
    """Declaration-order groups — one STEM-N.png sheet per group."""
    buckets: dict[str, list[str]] = {}
    order: list[str] = []
    for name in names:
        key = jmr_atlas_group_key(name)
        if key not in buckets:
            buckets[key] = []
            order.append(key)
        buckets[key].append(name)
    return [(k, buckets[k]) for k in order]


def _png_wh(path: Path) -> tuple[int, int]:
    try:
        from PIL import Image
        with Image.open(path) as im:
            return im.size
    except Exception:
        return (64, 64)


def _pack_jmr_atlas(src_paths: list[Path], dest: Path) -> tuple[int, int]:
    """Horizontal strip of related frames. Returns (cell_w, cell_h)."""
    from PIL import Image
    frames = [Image.open(p).convert("RGBA") for p in src_paths]
    cw = max(im.size[0] for im in frames)
    ch = max(im.size[1] for im in frames)
    sheet = Image.new("RGBA", (cw * len(frames), ch), (0, 0, 0, 0))
    for i, im in enumerate(frames):
        x = i * cw + (cw - im.size[0]) // 2
        y = (ch - im.size[1]) // 2
        sheet.paste(im, (x, y), im)
    dest.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(dest, "PNG")
    for im in frames:
        try:
            im.close()
        except Exception:
            pass
    return cw, ch


def jmr_atlas_layout(
    asset_paths: dict[str, Path],
    stem: str,
) -> list[dict]:
    """Sheets in first-seen dest order: file, names, cell_w, cell_h."""
    if not asset_paths:
        return []
    s = jmr_title_stem(stem)
    seen: dict[str, dict] = {}
    order: list[str] = []
    for name, path in asset_paths.items():
        p = Path(path)
        try:
            key = str(p.resolve())
        except Exception:
            key = str(p)
        if key not in seen:
            seen[key] = {"path": p, "names": []}
            order.append(key)
        seen[key]["names"].append(name)
    out: list[dict] = []
    for i, key in enumerate(order):
        if i >= JMR_PNG_MAX_SHEETS:
            break
        rec = seen[key]
        names = rec["names"]
        n = max(1, len(names))
        w, h = _png_wh(rec["path"])
        cw = max(1, w // n)
        ch = max(1, h)
        fname = rec["path"].name
        if not re.match(r"^[A-Za-z0-9]{1,8}-\d+\.png$", fname, re.I):
            fname = f"{s}-{i}.png"
        out.append({
            "file": fname,
            "names": names,
            "cell_w": cw,
            "cell_h": ch,
        })
    return out


def materialize_jmr_png_sheets(
    asset_paths: dict[str, Path],
    html_dir: Path | str,
    stem: str,
) -> dict[str, Path]:
    """Pack related poses onto STEM-N.png strips next to the HTML.

    Batch by subject prefix (hero_idle + hero_walk1 → one sheet), then SPLIT
    each batch by source pixel size. Unrelated names stay one sheet each.
    Keys stay the <assets> names so the prompt can show both the generate
    name and jmr:spr:N. Caps at 16 sheets.
    """
    if not asset_paths:
        return {}
    html_dir = Path(html_dir)
    html_dir.mkdir(parents=True, exist_ok=True)
    s = jmr_title_stem(stem)
    groups = jmr_atlas_groups(list(asset_paths.keys()))
    # Size split: a strip's cells pad to the LARGEST frame, so mixing e.g. a
    # 512px asset with 64px sprites would bloat every cell AND draw the small
    # art at the padded cell size (wrong scale). Same-size frames pack freely
    # — a wider strip costs nothing at blit time. Data-driven off the actual
    # PNG dimensions, so no per-game/name rules.
    sheets: list[list[str]] = []
    for _key, names in groups:
        by_size: dict[tuple[int, int], list[str]] = {}
        size_order: list[tuple[int, int]] = []
        for n in names:
            if n not in asset_paths:
                continue
            wh = _png_wh(Path(asset_paths[n]))
            if wh not in by_size:
                by_size[wh] = []
                size_order.append(wh)
            by_size[wh].append(n)
        sheets.extend(by_size[wh] for wh in size_order)
    out: dict[str, Path] = {}
    sheet_i = 0
    for names in sheets:
        if sheet_i >= JMR_PNG_MAX_SHEETS:
            break
        dest = html_dir / f"{s}-{sheet_i}.png"
        members = [(n, Path(asset_paths[n])) for n in names if n in asset_paths]
        if not members:
            continue
        srcs: list[Path] = []
        seen_src: set[str] = set()
        for _n, src in members:
            try:
                rk = str(src.resolve())
            except Exception:
                rk = str(src)
            if rk not in seen_src:
                seen_src.add(rk)
                srcs.append(src)
        try:
            dest_r = dest.resolve()
        except Exception:
            dest_r = dest
        if len(srcs) == 1:
            src0 = srcs[0]
            try:
                same = src0.resolve() == dest_r
            except Exception:
                same = False
            if not same:
                _link_or_copy(src0, dest)
        else:
            existing = [p for p in srcs if p.exists()]
            if len(existing) >= 2:
                try:
                    _pack_jmr_atlas(existing, dest)
                except Exception:
                    _link_or_copy(existing[0], dest)
            elif existing:
                try:
                    same = existing[0].resolve() == dest_r
                except Exception:
                    same = False
                if not same:
                    _link_or_copy(existing[0], dest)
        resolved = dest.resolve() if dest.exists() else dest
        for n, _src in members:
            out[n] = resolved
        sheet_i += 1
    return out


# Chrome-only interceptor from JMR GAME_DESIGN.md / tools/make_artx.py.
# Placeholder __JMR_SPR_LIST__ is replaced with "STEM-0.png", "STEM-1.png".
# Mint strips data-host="chrome"; Chromium harness needs this so
# img.src = "jmr:spr:N" actually loads the PNG. _assetsReady is harness-only
# (asset-settle poll) — the game script must still blit unconditionally.
_JMR_SPR_SHIM = """<script data-host="chrome">
// PNG list make_artx.py reads. Index N is jmr:spr:N.
window.JMR_SPR = [__JMR_SPR_LIST__];
(function () {
  // Save the browser setter the first time we run. A model shim that
  // only stores this._src never decodes the PNG: fillText still draws
  // the score, blitSpr draws nothing (black playfield).
  if (!window.__jmrNativeSrc) {
    window.__jmrNativeSrc = Object.getOwnPropertyDescriptor(HTMLImageElement.prototype, "src");
  }
  if (!window.__jmrNativeImage) window.__jmrNativeImage = window.Image;
  window.Image = window.__jmrNativeImage;
  var d = window.__jmrNativeSrc;
  if (!d || !d.set) return;
  try {
    Object.defineProperty(HTMLImageElement.prototype, "src", {
      configurable: true,
      get: function () { return d.get.call(this); },
      set: function (v) {
        var m = /^jmr:spr:(\\d+)$/.exec(v);
        d.set.call(this, m ? window.JMR_SPR[+m[1]] : v);
      }
    });
  } catch (e) {}
  var list = window.JMR_SPR || [];
  var n = 0;
  var need = list.length;
  if (!need) { window._assetsReady = true; return; }
  var i = 0;
  while (i < need) {
    var im = new Image();
    im.onload = im.onerror = function () {
      n = n + 1;
      if (n >= need) window._assetsReady = true;
    };
    im.src = list[i];
    i = i + 1;
  }
})();
</script>
"""

_JMR_SPR_ASSIGN = re.compile(r"window\.JMR_SPR\s*=\s*\[(.*?)\]", re.S)

# Model data-host=chrome blocks. Mint strips them; Chromium runs them.
# Keep only the harness shim (comment + native d.set.call).
_SCRIPT_BLOCK_RE = re.compile(r"<script([^>]*)>([\s\S]*?)</script>", re.I)

# True when Chrome maps jmr:spr:N via HTMLImageElement.prototype.src.
# A bare window.JMR_SPR = [...] from the model is NOT enough — without this
# setter, img.src = "jmr:spr:N" throws ERR_UNKNOWN_URL_SCHEME every frame.
_JMR_SRC_INTERCEPTOR_RE = re.compile(
    r"defineProperty\s*\(\s*HTMLImageElement\.prototype\s*,\s*[\"']src[\"']",
    re.I,
)

# Game-script helper (NOT data-host=chrome) — 9-arg crop from a packed strip.
_JMR_BLIT_SCRIPT_RE = re.compile(
    r"<script>\s*// JMR atlas helper[\s\S]*?</script>\s*",
    re.I,
)


def _jmr_blit_helper_html(
    png_names: list[str],
    cells: list[tuple[int, int]] | None = None,
) -> str:
    """Pre-bound S0..Sn (literal jmr:spr:N) + blitSpr 9-arg crop."""
    lines = [
        "<script>",
        "// JMR atlas helper — 9-arg crop; src literals only (no concat).",
    ]
    if cells and len(cells) == len(png_names):
        inner = ", ".join(f"[{int(w)},{int(h)}]" for w, h in cells)
        lines.append(f"window.JMR_CELL = [{inner}];")
    for i in range(len(png_names)):
        lines.append(f'var S{i} = new Image(); S{i}.src = "jmr:spr:{i}";')
    lines.append(
        "function blitSpr(c, img, fi, cw, ch, dx, dy) {"
        " c.drawImage(img, fi * cw, 0, cw, ch, dx, dy, cw, ch); }"
    )
    lines.append("</script>")
    return "\n".join(lines) + "\n"


def _ensure_jmr_blit_helper(
    html: str,
    png_names: list[str],
    cells: list[tuple[int, int]] | None = None,
) -> str:
    if not html or not png_names:
        return html
    block = _jmr_blit_helper_html(png_names, cells)
    if _JMR_BLIT_SCRIPT_RE.search(html):
        return _JMR_BLIT_SCRIPT_RE.sub(block, html, count=1)
    chrome_end = None
    for m in re.finditer(r"<script([^>]*)>[\s\S]*?</script>", html, re.I):
        attrs = m.group(1) or ""
        if re.search(r'data-host\s*=\s*["\']chrome["\']', attrs, re.I):
            chrome_end = m.end()
    if chrome_end is not None:
        return html[:chrome_end] + "\n" + block + html[chrome_end:]
    for m in re.finditer(r"<script([^>]*)>", html, re.I):
        attrs = m.group(1) or ""
        if re.search(r'data-host\s*=\s*["\']chrome["\']', attrs, re.I):
            continue
        return html[: m.start()] + block + html[m.start():]
    return html


def _strip_foreign_jmr_chrome_shims(html: str) -> str:
    """Drop model data-host=chrome scripts. Keep the harness PNG shim.

    The chip never runs data-host=chrome. In Chromium a model copy often
    replaces Image.src with a setter that does not call the original, so
    the PNG never decodes. fillText (score, lives) still paints. blitSpr
    paints nothing, which is a black playfield.
    """
    def repl(m: re.Match) -> str:
        attrs = m.group(1) or ""
        if not re.search(r'data-host\s*=\s*["\']chrome["\']', attrs, re.I):
            return m.group(0)
        body = m.group(2) or ""
        if "PNG list make_artx.py reads" in body and "d.set.call" in body:
            return m.group(0)
        return ""
    return _SCRIPT_BLOCK_RE.sub(repl, html)


def ensure_jmr_spr_shim(
    html: str,
    png_names: list[str],
    *,
    cells: list[tuple[int, int]] | None = None,
) -> str:
    """Insert or refresh window.JMR_SPR + Chrome src interceptor.

    Does not raise — returns html unchanged when there is no <script> to
    place the block before. Refresh is append-order from png_names.

    Critical: if the model already wrote window.JMR_SPR = [...] but omitted
    the src interceptor (common under /640png), still inject the shim —
    list-only HTML leaves jmr:spr:N as a dead custom URL.

    Also injects blitSpr + S0..Sn (game script, not chrome-only) so packed
    STEM-N.png strips crop with 9-arg drawImage.

    Model chrome shims are removed first. They run before this shim and
    steal Image.src; wrapping that broken setter still leaves naturalWidth 0.
    """
    if not html or not png_names:
        return html
    html = _strip_foreign_jmr_chrome_shims(html)
    inner = ", ".join(f'"{n}"' for n in png_names)
    # Inject full shim whenever the src interceptor is missing (even if a
    # JMR_SPR list is already present). List-only refresh was the black-screen
    # hole for any /640png game that followed the prompt's list instruction.
    if _JMR_SRC_INTERCEPTOR_RE.search(html) is None:
        block = _JMR_SPR_SHIM.replace("__JMR_SPR_LIST__", inner)
        inserted = False
        for m in re.finditer(r"<script([^>]*)>", html, re.I):
            attrs = m.group(1) or ""
            if re.search(r'data-host\s*=\s*["\']chrome["\']', attrs, re.I):
                continue
            html = html[: m.start()] + block + html[m.start() :]
            inserted = True
            break
        if not inserted:
            return html
    # Refresh every JMR_SPR list to disk order (shim + any model copy).
    if _JMR_SPR_ASSIGN.search(html) is not None:
        html = _JMR_SPR_ASSIGN.sub(f"window.JMR_SPR = [{inner}]", html)
    return _ensure_jmr_blit_helper(html, png_names, cells)


def render_jmr_png_paths_block(
    asset_paths: dict[str, Path],
    session_html_path: Path | str,
    *,
    stem: str,
) -> str:
    """Prompt block for /640png: packed STEM-N.png strips + blitSpr."""
    if not asset_paths:
        return ""
    asset_paths = _filter_existing_assets(asset_paths)
    if not asset_paths:
        return ""
    s = jmr_title_stem(stem)
    layout = jmr_atlas_layout(asset_paths, s)
    if not layout:
        return ""
    png_names = [sh["file"] for sh in layout]
    inner = ", ".join(f'"{n}"' for n in png_names)
    rows: list[str] = []
    for i, sh in enumerate(layout):
        cw, ch = sh["cell_w"], sh["cell_h"]
        frames = sh["names"]
        rows.append(
            f"  jmr:spr:{i}  {sh['file']}  // {cw}x{ch} cells, "
            f"{len(frames)} frame(s) L→R"
        )
        for fi, nm in enumerate(frames):
            rows.append(f"    [{fi}] {nm}")
    # Example uses the first sheet's real cell size when we have one.
    ex_w, ex_h = layout[0]["cell_w"], layout[0]["cell_h"]
    lines = [
        "================ GENERATED PNG SHEETS (JMR /640png) ================",
        f"Title stem (≤8, 8.3-safe): {s}",
        "Related poses are PACKED on one STEM-N.png (horizontal strip).",
        "HTML uses ONLY STEM-N.png / jmr:spr:N. Never put the generate names",
        "(floor_tile, player, …) in window.JMR_SPR or img.src.",
        "YOU MUST paint with jmr:spr:N + 9-arg crop — not sprite(), not",
        "ASSETS[], not data:image, not fillRect boxes for these entities.",
        "",
        "Sheet index N is jmr:spr:N. APPEND-ONLY — do not reorder. ≤16 sheets.",
        "Use blitSpr (injected) or copy it. Do NOT invent sx — use the table.",
        "cw,ch MUST match this table (window.JMR_CELL), not TILE, when TILE",
        "differs — sx=fi*wrongCell crops the next frame.",
        "",
        "  var S0 = new Image();",
        '  S0.src = "jmr:spr:0";',
        f"  blitSpr(ctx, S0, 0, {ex_w}, {ex_h}, x, y);  // frame [0]",
        "  // blitSpr = ctx.drawImage(img, fi*cw, 0, cw, ch, dx, dy, cw, ch)",
        "Blit unconditionally — do NOT read img.width / .complete / onload",
        "(undefined on the V1 chip; Chrome shim still loads the PNG).",
        'src MUST be a quoted literal: S0.src = "jmr:spr:0";  NOT "jmr:spr:" + i',
        "(FPGA only binds interned literals; PYTHON/Chrome concat still paints).",
        "Dest x,y >= 0. If a sprite hangs off 640x480, crop dest AND source",
        "(9-arg drawImage). FPGA clamps negative dest to 0 without cropping source.",
        "Never 1-pixel drawImage columns or a fillRect per minimap cell.",
        "Never fillRect the whole canvas black then blit a splash (HDMI wipe).",
        "",
        "Put this Chrome-only manifest BEFORE the game <script> (mint strips",
        "data-host=chrome). Do NOT replace window.Image or",
        "HTMLImageElement.prototype.src — a setter that does not call the",
        "original leaves the PNG unloaded (black playfield, score still draws).",
        "The harness shim maps jmr:spr:N. Keep this list:",
        f'  window.JMR_SPR = [{inner}];',
        "",
        "Sheets (frame index = 9-arg sx / cellW):",
    ]
    lines.extend(rows)
    lines += [
        "",
        "Do NOT emit <sounds> or <videos>. Packed playSfx recipes in the HTML",
        "are fine. Do NOT use Object.keys / for…in / async loadAssets in the",
        "game script. The chrome shim is data-host=chrome only.",
        "============================================================",
    ]
    return "\n".join(lines)

