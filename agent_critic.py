"""VLM / visual playtest / autonomous critic for GameAgent.

Moved VERBATIM from `GameAgent` (no behavior change).
"""

from __future__ import annotations

import asyncio
import copy
import json
import os
import re
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from typing import Any

from backend import Backend
from memory import (
    ANIMATION_AUDITS_FILENAME,
    ASSET_AUDITS_FILENAME,
    PLAYTESTS_FILENAME,
    OpeningBookItem,
    auto_probe_goal_allows,
)
from tools import format_report_for_model
from agent import AgentEvent


# ---- Point-and-click VLM grounding (bg object locations) -------------------
# Coarse 3×3 grid + normalized center — robust across VLMs without bbox support.

_POINTCLICK_GRID_CELLS: tuple[str, ...] = (
    "left-top", "center-top", "right-top",
    "left-middle", "center-middle", "right-middle",
    "left-bottom", "center-bottom", "right-bottom",
)

_POINTCLICK_GRID_INDEX: dict[str, tuple[int, int]] = {
    cell: (i % 3, i // 3) for i, cell in enumerate(_POINTCLICK_GRID_CELLS)
}

_GROUNDING_LINE_RE = re.compile(
    r"^([a-zA-Z0-9_-]+)\s*:\s*"
    r"(?:NOT\s+PRESENT|"
    r"([a-z]+(?:-[a-z]+)?)\s*(?:,\s*)?"
    r"(?:center\s*~?\s*\(\s*([0-9.]+)\s*,\s*([0-9.]+)\s*\))?)",
    re.IGNORECASE | re.MULTILINE,
)


def parse_pointclick_scene_assets(
    plan_text: str, asset_names: list[str],
) -> dict[str, list[str]]:
    """Map each bg_* asset to hotspot object labels mentioned in the plan."""
    names = [str(n) for n in asset_names if n]
    bgs = sorted(n for n in names if n.lower().startswith("bg_"))
    skip = re.compile(r"player|walk|idle|_bg$|background$", re.I)
    sprites = [n for n in names if n not in bgs and not skip.search(n)]

    def _label(name: str) -> str:
        parts = name.split("_", 1)
        return parts[1] if len(parts) > 1 else name

    plan_low = (plan_text or "").lower()
    result: dict[str, list[str]] = {}
    for bg in bgs:
        scene = bg[3:] if bg.lower().startswith("bg_") else bg
        scene_low = scene.replace("_", " ")
        objs: list[str] = []
        seen: set[str] = set()
        for sp in sprites:
            lab = _label(sp)
            lab_low = lab.lower()
            if (
                scene_low in sp.lower()
                or lab_low in plan_low
                or f"{lab_low}:" in plan_low
                or f"id: '{lab_low}'" in plan_low
                or f'id: "{lab_low}"' in plan_low
            ):
                if lab not in seen:
                    seen.add(lab)
                    objs.append(lab)
        if not objs and len(bgs) == 1:
            for sp in sprites:
                lab = _label(sp)
                if lab not in seen:
                    seen.add(lab)
                    objs.append(lab)
        if objs:
            result[bg] = objs
    return result


def build_pointclick_grounding_prompt(bg_name: str, object_names: list[str]) -> str:
    """Ask the VLM for coarse object locations inside one background PNG."""
    objs = "\n".join(f"- {n}" for n in object_names)
    cells = ", ".join(_POINTCLICK_GRID_CELLS)
    return (
        f"You are locating objects in a point-and-click adventure background "
        f'image for scene "{bg_name}".\n'
        f"Divide the image into a 3×3 grid with cells: {cells}.\n"
        "For EACH object below reply exactly ONE line:\n"
        "  name: <grid-cell>, center ~ (0.xx, 0.yy)\n"
        "or if the object is not visible in this image:\n"
        "  name: NOT PRESENT\n"
        "Use normalized coordinates where (0,0) is top-left and (1,1) is "
        "bottom-right of the image.\n\n"
        f"Objects to locate:\n{objs}\n"
    )


def parse_pointclick_grounding_response(raw: str) -> dict[str, dict[str, Any]]:
    """Parse VLM grounding lines into {object: {cell, nx, ny} | absent}."""
    out: dict[str, dict[str, Any]] = {}
    for line in (raw or "").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "NOT PRESENT" in line.upper():
            name = line.split(":", 1)[0].strip().lower()
            if name:
                out[name] = {"absent": True}
            continue
        m = _GROUNDING_LINE_RE.match(line)
        if not m:
            continue
        name = m.group(1).strip().lower()
        cell = (m.group(2) or "center-middle").lower()
        if cell not in _POINTCLICK_GRID_INDEX:
            # tolerate "right middle" → "right-middle"
            cell = cell.replace(" ", "-")
        nx = float(m.group(3)) if m.group(3) else None
        ny = float(m.group(4)) if m.group(4) else None
        if nx is None or ny is None:
            gx, gy = _POINTCLICK_GRID_INDEX.get(cell, (1, 1))
            nx = (gx + 0.5) / 3.0
            ny = (gy + 0.5) / 3.0
        out[name] = {"cell": cell, "nx": nx, "ny": ny, "absent": False}
    return out


def format_pointclick_grounding_block(
    groundings: dict[str, dict[str, dict[str, Any]]],
) -> str:
    """Render harness-facing grounding notes for the coder prompt."""
    if not groundings:
        return ""
    lines = [
        "================ VLM BACKGROUND GROUNDING ================",
        "The critic VLM looked at each bg_* PNG and reported where "
        "objects landed. Use these coordinates when placing hotspot "
        "rects for objects baked into backgrounds; for separate hotspot "
        "sprites, draw sprite(h.art) at the rect you choose — clicks "
        "then match by construction.",
    ]
    for bg_name, objs in sorted(groundings.items()):
        lines.append(f"\nScene {bg_name}:")
        for obj_name, info in sorted(objs.items()):
            if info.get("absent"):
                lines.append(f"  - {obj_name}: NOT PRESENT in background")
                continue
            cell = info.get("cell", "?")
            nx = info.get("nx", 0.5)
            ny = info.get("ny", 0.5)
            lines.append(
                f"  - {obj_name}: {cell}, center ~ ({nx:.2f}, {ny:.2f})"
            )
    lines.append("========================================================")
    return "\n".join(lines)


def normalized_to_grid_cell(nx: float, ny: float) -> str:
    """Map normalized (0-1) center to nearest 3×3 grid cell name."""
    col = 0 if nx < 0.34 else (2 if nx > 0.66 else 1)
    row = 0 if ny < 0.34 else (2 if ny > 0.66 else 1)
    return _POINTCLICK_GRID_CELLS[row * 3 + col]


def grid_cell_distance(cell_a: str, cell_b: str) -> int:
    """Chebyshev distance between two grid cell names."""
    ax, ay = _POINTCLICK_GRID_INDEX.get(cell_a.lower(), (1, 1))
    bx, by = _POINTCLICK_GRID_INDEX.get(cell_b.lower(), (1, 1))
    return max(abs(ax - bx), abs(ay - by))


class CriticMixin:

    """VLM / visual playtest / autonomous critic for GameAgent."""

    @staticmethod
    def _critic_note_fingerprint(text: str) -> str:

        """Deterministic short fingerprint for a visual-critic note.



        Used by `_recent_critic_note_fingerprints` to detect cross-turn

        repeats. Normalizes whitespace + lowercases + takes first 120

        chars so semantically-identical notes ("the wall textures are

        low-resolution" vs "Wall textures appear low-resolution") with

        small wording shifts still match.

        """

        import hashlib as _hashlib

        normalized = " ".join((text or "").lower().split())

        head = normalized[:120].encode("utf-8", "ignore")

        return _hashlib.sha1(head).hexdigest()[:12]

    def _ensure_local_vlm_path(self) -> bool:
        """Resolve local VLM once per session.

        Honors SMOKE_VLM_MODEL / MLX_VLM_MODEL (same pin as smoke scripts)
        before discover_local_vlm().
        """
        if self._local_vlm_path is not None:
            return bool(self._local_vlm_path)
        resolved = None
        query = os.environ.get("SMOKE_VLM_MODEL") or os.environ.get("MLX_VLM_MODEL")
        if query:
            try:
                from vision_judge import _resolve_local_mlx_vlm

                resolved = _resolve_local_mlx_vlm(query)
            except Exception:
                resolved = None
        if not resolved:
            try:
                from backend import discover_local_vlm

                resolved = discover_local_vlm()
            except Exception:
                resolved = None
        self._local_vlm_path = resolved or ""
        if resolved:
            self._trace({"kind": "vision_judge_local_vlm", "path": resolved})
        return bool(self._local_vlm_path)

    _MIN_VLM_SCREENSHOT_BYTES = 12 * 1024

    def _vlm_screenshot_untrusted_reason(self) -> str | None:
        """Return why the last iter screenshot must not drive VLM coaching.

        Magenta MISSING boxes / pre-decode frames make Q4 'face each other'
        fail for the wrong reason and poison the coder on the next turn.
        """
        report = self._last_test_report or {}
        decode = report.get("asset_decode_settle") or {}
        if not decode.get("skipped"):
            if decode.get("need") is True and decode.get("ready") is not True:
                return "asset_decode_settle not ready"
        missing = (report.get("entity_render_check") or {}).get("missing") or []
        if missing:
            return f"entity_render_check missing ({len(missing)} entity/ies)"
        canvas = report.get("canvas") or {}
        if canvas.get("blank") is True:
            return "canvas blank"
        shot = self._last_screenshot_after or b""
        if shot and len(shot) < self._MIN_VLM_SCREENSHOT_BYTES:
            return f"screenshot too small ({len(shot)} bytes)"
        return None

    def _queue_visual_critic_coaching(self, cleaned: str, *, iteration: int, vc_role: str = "critic") -> bool:

        """Append a visual-critic note to `_pending_coaching` with cross-turn dedup.



        Returns True when the note was queued, False when suppressed as

        a repeat of one we already queued in the last 3 critic turns.

        """

        untrusted = self._vlm_screenshot_untrusted_reason()
        if untrusted:
            self._trace({
                "kind": "vlm_critique_skipped_untrusted_screenshot",
                "iteration": iteration,
                "vc_role": vc_role,
                "reason": untrusted,
                "preview": cleaned[:200],
            })
            return False

        prefix = "[VLM-CRITIQUE] "

        full = prefix + cleaned

        # Polish phase (item 2): remember the latest finding regardless of

        # dedup so polish_instruction can surface it.

        self._last_critic_note = cleaned

        fp = self._critic_note_fingerprint(cleaned)

        if fp in self._recent_critic_note_fingerprints:

            # Fix-round item 6: remember the payload that produced this

            # suppressed critique so run_visual_critic can skip an

            # identical VLM call next iter (payload-fingerprint dedupe).

            self._suppressed_critic_payload_fp = getattr(

                self, "_current_critic_payload_fp", None,

            )

            self._trace({

                "kind": "coaching_suppressed_repeated",

                "iteration": iteration,

                "vc_role": vc_role,

                "fingerprint": fp,

                "preview": cleaned[:200],

                "reason": (

                    "visual critic emitted the same observation in the "

                    "last 3 critic turns; suppressing to avoid prompt "

                    "bloat. The coder either can't fix it (asset-side) "

                    "or already addressed it and the critic misread the "

                    "new screenshot."

                ),

            })

            return False

        self._pending_coaching.append(full)

        self._recent_critic_note_fingerprints.append(fp)

        # Loop visibility: the vision critique looked at the screen and is

        # handing the problem to the coder, which fixes it on the next turn.

        self._trace({

            "kind": "vlm_critique_finding_sent_to_coder",

            "vision": True,

            "iteration": iteration,

            "vc_role": vc_role,

            "preview": cleaned[:200],

        })

        return True



    def _visual_review_enabled(self) -> bool:
        return bool(
            getattr(self, "_use_vlm_critique", False)
            or (getattr(self, "_vlm_critique_auto", False) and not self._step_mode)
        )

    async def _visual_review_backend(self):
        """Prefer a configured visual reviewer, then the selected coding model."""
        candidates = [
            getattr(self, f"_backend{slot}", None)
            for slot in (3, 2)
            if getattr(self, f"_model{slot}_role", None) == "critic"
        ]
        candidates.append(self.get_backend("coder"))
        for backend in dict.fromkeys(candidates):
            if backend is None:
                continue
            if not getattr(self, "_use_vlm_critique", False) and backend.info.name in ("openai", "anthropic"):
                continue
            try:
                if await self._backend_supports_vision(backend):
                    return backend
            except Exception as exc:
                self._trace_exception("visual_capability_check_failed", exc)
        return None

    async def _backend_supports_vision(self, backend) -> bool:
        if not hasattr(self, "_vlm_cache"):
            self._vlm_cache = {}
        if backend not in self._vlm_cache:
            self._vlm_cache[backend] = await backend.is_vlm()
        return self._vlm_cache[backend]

    async def _detect_vlm(self, role: str = "coder") -> bool:

        backend = self.get_backend(role)

        if not backend:

            return False

        already_checked = backend in getattr(self, "_vlm_cache", {})
        val = await self._backend_supports_vision(backend)

        # `self._is_vlm` is read by /ref (chat.py) and the fix-prompt

        # VLM_REVIEW_NOTE gate (agent.py:12195). Without this assignment

        # `_is_vlm` stays None for the session and /ref always warns

        # "active model is text-only" even on Claude Opus / VLM locals.

        if role == "coder":

            self._is_vlm = val

        if val and not already_checked:

            self._trace({"kind": "vlm_detected", "model": backend.info.model, "role": role})

        return val



    def _maybe_inject_visual_playtest_auto_probes(self) -> None:

        """Inject auto-probes from the matched visual_playtest recipe

        into `self._probes`. Idempotent — checks names against the

        existing probe set so repeated calls don't duplicate entries.



        Auto-probes are the DETERMINISTIC layer paired with the VLM

        checklist: the VLM might miss "both characters face the same

        direction" on a screenshot, but the `auto_actors_face_each_other`

        probe asserts `Math.sign(p1.facing) !== Math.sign(p2.facing)`

        directly against state — fails any iter where the wholesale

        flip lands. Mortal-kombat 2026-05-24 iter 12 is the motivating

        case.



        Conservative: each probe returns `true` (passes) when the

        relevant state shape isn't exposed. Never fails a game that

        simply doesn't have e.g. `state.player.facing`.



        Called once at end of Phase A (after the model's own probes

        are parsed) and again after first-build materializes (in case

        the planning phase had no probes but assets give a stronger

        recipe match).

        """

        try:

            recipe, diag = self._memory.find_visual_playtest_for(

                goal=self._goal or "",

                plan_text=self._criteria or "",

                asset_names=list(self._session_assets.keys()),

                code=getattr(self, "_current_file", "") or "",

            )

        except Exception as e:

            self._trace({

                "kind": "visual_playtest_auto_probes_error",

                "error": str(e)[:200],

            })

            return

        if recipe is None:

            return

        # Record the matched recipe id so the TUI status panel can show

        # which mechanism is guiding this session, even on recipes that

        # don't carry any auto_probes.

        self._active_visual_playtest_recipe_id = recipe.id

        # Capture the still-frame cadence flag so the report post-processor

        # can neutralize the FROZEN-AT-IDLE "add a breathing bob" coaching

        # for laserdisc/cutscene games where static frames are intended.

        self._active_visual_playtest_still_frame = bool(

            recipe.recipe.get("still_frame")

        )

        # COMMENT: if a later inject rematches a different recipe, drop the
        # previous recipe's auto_probes so wrong-genre probes do not accumulate.
        prev_auto = list(getattr(self, "_active_visual_playtest_auto_probes", []) or [])
        prev_recipe = getattr(self, "_prev_visual_playtest_recipe_id_for_probes", None)
        if prev_recipe and prev_recipe != recipe.id and prev_auto and self._probes:
            drop = set(prev_auto)
            self._probes = [
                p for p in self._probes if (p.get("name") or "") not in drop
            ]
            self._active_visual_playtest_auto_probes = []
        self._prev_visual_playtest_recipe_id_for_probes = recipe.id

        auto = recipe.recipe.get("auto_probes") or []

        if not auto:

            return

        existing_names = {(p.get("name") or "") for p in (self._probes or [])}

        added: list[str] = []

        for ap in auto:

            name = (ap.get("name") or "").strip()

            expr = (ap.get("expr") or "").strip()

            if not name or not expr or name in existing_names:

                continue

            # Phase 3: recipe.auto_probe_requires_words gates chase/pellet
            # autos on dig/tunnel grids (DIGDUGD3) — words live in JSONL.
            if not auto_probe_goal_allows(
                recipe.recipe if isinstance(recipe.recipe, dict) else {},
                name,
                self._goal or "",
            ):
                continue

            if self._probes is None:

                self._probes = []

            probe = {"name": name, "expr": expr}
            if hint := str(ap.get("fix_hint") or "").strip():
                probe["fix_hint"] = hint
            self._probes.append(probe)

            existing_names.add(name)

            added.append(name)

        if added:

            # Append rather than overwrite — same recipe re-matches

            # on subsequent retrieval calls and we want the union.

            for n in added:

                if n not in self._active_visual_playtest_auto_probes:

                    self._active_visual_playtest_auto_probes.append(n)

            self._trace({

                "kind": "visual_playtest_auto_probes_injected",

                "recipe_id": recipe.id,

                "added": added,

                "total_probes": len(self._probes or []),

            })



    def _maybe_inject_media_probes(self) -> None:

        """Phase 3: inject deterministic media-wiring probes for the assets /

        sounds / videos this session generated, so a missing-wiring gap is

        caught by the verifier instead of waiting for the user to report it.



        Conservative by design — only probes with a CLEAN in-page signal are

        added, and each passes-when-uncertain so it never false-fails a good

        game (probes gate ok). Drawn-ratio / load-failure / procedural-

        regression coverage stays in tools.py's `drawn_asset_check` /

        `missing_asset_load_check` advisory channels (golden-iter-2 safe);

        duplicating them here as gating probes would risk false negatives.

        """

        # 1. Asset placeholders (MISSING <key>) — existing, kept.

        self._maybe_inject_asset_miss_probe()

        if self._probes is None:

            self._probes = []

        existing_names = {(p.get("name") or "") for p in self._probes}

        # 2. Video present — when the session generated cutscene MP4s, a build

        # that plays them must mount a <video> element. Deterministic: fails

        # only when videos exist on disk but no <video> tag is in the DOM.

        if self._session_videos and "auto_video_present" not in existing_names:

            self._probes.append({

                "name": "auto_video_present",

                "expr": "!!document.querySelector('video')",

            })

            self._trace({

                "kind": "media_probe_injected",

                "name": "auto_video_present",

                "total_probes": len(self._probes),

            })



    def _maybe_inject_asset_miss_probe(self) -> None:

        """Inject a deterministic probe that fails when the game draws a

        `MISSING <key>` placeholder for a generated asset.



        The recommended `sprite()` helper records unresolved keys to

        `window.__assetMisses` (see assets.py). A non-empty map means the

        code asked for an asset that didn't resolve (key drift / loader

        not awaited) and drew a loud placeholder instead of the art —

        exactly the bug the user had to report manually in the

        dragon's-lair 2026-06-14 trace.



        Gated on `self._session_assets`: only games that generated assets

        can miss one. Conservative: passes (true) when `__assetMisses` is

        undefined (helper not used, or nothing drawn yet).

        """

        if not getattr(self, "_session_assets", None):

            return

        name = "auto_no_missing_asset_placeholders"

        existing_names = {(p.get("name") or "") for p in (self._probes or [])}

        if name in existing_names:

            return

        expr = (

            "(()=>{const m=window.__assetMisses;"

            "return !m||Object.keys(m).length===0;})()"

        )

        if self._probes is None:

            self._probes = []

        self._probes.append({"name": name, "expr": expr})

        self._trace({

            "kind": "asset_miss_probe_injected",

            "name": name,

            "total_probes": len(self._probes or []),

        })



    def _animation_expected(self) -> bool:

        """True when the goal/session implies animated character motion.



        Signal-driven: the model declared from_image frames, frames came back

        dead, OR the goal/criteria imply game actions. No genre/verb table.

        """

        if self._declared_anim_frames or self._dead_anim_frames:

            return True

        try:

            from tools import expects_game_controls as _egc

            return bool(_egc(self._goal or "", self._criteria or ""))

        except Exception:

            return False



    def _augment_recipe_for_animation(self, recipe):

        """Append a context-specific animation question to a recipe's checklist.



        The VLM (not a hard-wired rule) identifies the motion the GOAL describes

        — walk, kick, punch, … — and judges whether the body pose actually

        changes vs. the same sprite sliding. Returns a CLONE so the cached

        recipe is untouched; returns the original when no animation is expected

        or the recipe already asks about it.

        """

        if recipe is None or not self._animation_expected():

            return recipe

        existing = " ".join(recipe.recipe.get("checklist") or []).lower()

        if "same sprite" in existing or "mid-stride" in existing or "same character mid-move" in existing:

            return recipe  # recipe already covers animation (e.g. fighters)

        q = (

            "When the character moves or acts, do its body/limbs visibly change "

            "pose between the resting frame and the action frame — performing the "

            "SPECIFIC motion the goal describes (walking: legs in a different "

            "mid-stride position; kicking: a leg extended; punching: an arm "

            "extended) — rather than the SAME sprite image just repositioned? "

            "Answer NO if it is the identical picture slid across the screen."

        )

        clone = copy.copy(recipe)

        base = dict(recipe.recipe or {})

        base["checklist"] = list(base.get("checklist") or []) + [q]

        anim_hint = (

            "Sliding/dead animation is a COSMETIC sprite-quality note, not a "

            "code bug: do NOT redraw limbs in code and do NOT try to regenerate "

            "the pose frames (img2img can't change a pose, and a fresh txt2img "

            "frame won't stay consistent with the character already in the "

            "game). Cycle whatever motion frames exist over the active window "

            "and keep going — this does not block shipping."

        )

        base["fix_hint"] = (

            (base.get("fix_hint") or "").strip() + "\n" + anim_hint

        ).strip()

        clone.recipe = base

        return clone



    @staticmethod

    def _action_frame_question_indices(checklist: list) -> list[int]:

        """0-based indices of checklist questions that can ONLY be judged

        against a captured mid-action frame (fix-round item 6).



        Sniff is textual and mechanism-level: the question references the

        ACTION frame / mid-input image. When no action frame was captured,

        these questions are unanswerable — the anti-rubber-stamp NOTE then

        forces a deterministic FAIL that names a harness capture gap, not a

        game bug (trace 20260610_185238 failed Q5 identically 6 times).

        Pure function."""

        out: list[int] = []

        for i, q in enumerate(checklist or []):

            ql = str(q).lower()

            if "action frame" in ql or "mid-input" in ql or "mid-action" in ql:

                out.append(i)

        return out



    def _strip_action_frame_questions(self, recipe):

        """Return (recipe', skipped_questions). When no action frame exists,

        drop action-frame-dependent questions from a CLONE of the recipe so

        prompt + parser + formatter all see the reduced list; per-question

        fix_hints are renumbered to match. The VLM cannot answer YES to a

        question it never sees, so the 2026-05-29 anti-rubber-stamp

        guarantee is preserved — without converting a harness capture gap

        into a repeated fake game-bug. Returns the original recipe untouched

        when nothing needs stripping."""

        checklist = list(recipe.recipe.get("checklist") or [])

        idxs = set(self._action_frame_question_indices(checklist))

        if not idxs:

            return recipe, []

        skipped = [checklist[i] for i in sorted(idxs)]

        kept = [(i, q) for i, q in enumerate(checklist) if i not in idxs]

        clone = copy.copy(recipe)

        base = dict(recipe.recipe or {})

        base["checklist"] = [q for _, q in kept]

        per_q = base.get("fix_hints")

        if isinstance(per_q, dict) and per_q:

            remapped: dict[str, str] = {}

            for new_i, (old_i, _q) in enumerate(kept, start=1):

                h = per_q.get(str(old_i + 1)) or per_q.get(old_i + 1)

                if h:

                    remapped[str(new_i)] = h

            base["fix_hints"] = remapped

        clone.recipe = base

        return clone, skipped

    def _adjust_checklist_for_goal(self, recipe):
        """Clone recipe checklist when goal says no HUD — drop health-bar Qs."""
        if recipe is None:
            return recipe
        from memory import filter_vlm_checklist_for_goal

        checklist = list(recipe.recipe.get("checklist") or [])
        filtered = filter_vlm_checklist_for_goal(checklist, self._goal or "")
        if filtered == checklist:
            return recipe
        clone = copy.copy(recipe)
        base = dict(recipe.recipe or {})
        base["checklist"] = filtered
        clone.recipe = base
        return clone

    @classmethod

    def _critic_abstained(cls, text: str) -> bool:

        """True ONLY when the reply indicates the model never received/saw the

        IMAGE itself — not when it reports not seeing a game element (which is a

        legitimate visual finding). See _CRITIC_ABSTAIN_RE for why this is

        anchored to image/screenshot objects."""

        return bool(text) and bool(cls._CRITIC_ABSTAIN_RE.search(text))



    @staticmethod

    def _parse_visual_playtest_response(text: str, recipe) -> dict:

        """Parse a structured-checklist response into {q_index: (answer, remark)}.



        Tolerant: accepts YES/NO/UNCLEAR in any case, with or without

        leading whitespace; accepts `Qn:`, `Qn.`, `Qn -`, etc. Lines

        that don't match the pattern are skipped silently. Returns a

        dict keyed by 1-based question index.



        Returns also a `parse_rate` (matched / expected) so the

        caller can detect low-quality responses and fall back.

        """

        if not text or not recipe:

            return {"answers": {}, "parse_rate": 0.0, "n_questions": 0}

        checklist = recipe.recipe.get("checklist") or []

        n_q = len(checklist)

        answers: dict[int, tuple[str, str]] = {}

        import re as _re

        # Match `Q1: yes — remark` / `Q12. NO` / `q3 - unclear` / etc.

        # The `\b` after the answer alternation forces a word break, but

        # emoji code-points don't trigger \b in Python's re — so we split

        # the alternation into two branches: ASCII words (need \b) and

        # symbols (no \b).

        pat = _re.compile(

            r"^\s*Q?\s*(\d+)\s*[:.\-)]\s*"

            # Tolerate an optional repeated ordinal the model sometimes emits

            # after a "Qn: " prefill (e.g. "Q1: 1. YES" or "Q1: 1 — yes") —

            # skip a leading "<num>." / "<num>)" / "<num> —" before the

            # answer word. Em-dash form seen in run_14 Doom (parse_rate 0).

            # Added 2026-06-03; em-dash 2026-07-16.

            r"(?:\d+\s*(?:[:.)]|[\-—])\s*)?"

            r"(?:(yes|no|unclear|y|n|u)\b|([✅❌✔✖✓✗✘]))"

            r"\s*[\-—]?\s*(.*)$",

            _re.IGNORECASE,

        )

        for line in text.splitlines():

            m = pat.match(line)

            if not m:

                continue

            idx = int(m.group(1))

            if idx < 1 or idx > n_q:

                continue

            ans_word = m.group(2)

            ans_sym = m.group(3)

            ans = (ans_word or ans_sym or "").strip().lower()

            remark = (m.group(4) or "").strip()

            # Normalize to yes/no/unclear.

            if ans in ("y", "yes", "✅", "✔", "✓"):

                norm = "yes"

            elif ans in ("n", "no", "❌", "✖", "✗", "✘"):

                norm = "no"

            else:

                norm = "unclear"

            answers[idx] = (norm, remark)

        return {

            "answers": answers,

            "parse_rate": (len(answers) / n_q) if n_q else 0.0,

            "n_questions": n_q,

        }



    @staticmethod

    def _format_visual_playtest_critique(parsed: dict, recipe) -> str | None:

        """Turn the parsed checklist results into a single critique

        string. Returns None when EVERY check passed (no coaching

        needed — same shape as the legacy "Visual Critic: OK" path).

        """

        answers = parsed.get("answers") or {}

        n_q = parsed.get("n_questions") or 0

        if not answers or not n_q:

            return None

        checklist = recipe.recipe.get("checklist") or []

        failures: list[str] = []

        unclears: list[str] = []

        failed_idxs: list[int] = []

        for i, q in enumerate(checklist, start=1):

            entry = answers.get(i)

            if entry is None:

                continue

            ans, remark = entry

            line_intro = f"Q{i} ({q[:80]}{'...' if len(q) > 80 else ''})"

            if ans == "no":

                tail = f" — {remark}" if remark else ""

                failures.append(f"{line_intro} FAILED{tail}")

                failed_idxs.append(i)

            elif ans == "unclear":

                tail = f" — {remark}" if remark else ""

                unclears.append(f"{line_intro} UNCLEAR{tail}")

        if not failures and not unclears:

            return None  # all-pass; caller treats as "OK"

        head = (

            f"[VLM-CRITIQUE — {recipe.id}] "

            f"{len(failures)} of {n_q} check(s) failed"

            + (f" + {len(unclears)} unclear" if unclears else "")

            + ":"

        )

        body = "\n".join(failures + unclears)

        # Playbook cross-links for failed checklist items.

        playbook_refs = recipe.recipe.get("playbook_refs") or {}

        ref_ids: list[str] = []

        if isinstance(playbook_refs, dict):

            for idx in failed_idxs:

                for bid in playbook_refs.get(str(idx)) or playbook_refs.get(idx) or []:

                    s = str(bid).strip()

                    if s and s not in ref_ids:

                        ref_ids.append(s)

        playbook_tail = ""

        if ref_ids:

            playbook_tail = (

                "\n\nPlaybook: "

                + ", ".join(ref_ids)

                + " (use <lookup_bullet>id</lookup_bullet> to fetch bodies)"

            )

        # Fix-hint. Prefer a PER-QUESTION map (`fix_hints`: {q_index: hint}) so

        # we surface ONLY the advice for checks that actually FAILED. The old

        # behavior dumped the whole blob `fix_hint` on any failure — which made

        # the model apply facing-flip advice (ctx.scale(-1,1)) even when facing

        # PASSED and only Q4/Q5 failed, breaking correct facing (the iter1✓→

        # iter2✗→iter3✓ oscillation observed 2026-06-03 on the two-kickers run).

        # Falls back to the blob `fix_hint` when no per-question map exists.

        if failures:

            per_q = recipe.recipe.get("fix_hints")

            if isinstance(per_q, dict) and per_q:

                hints = []

                for i in failed_idxs:

                    h = (per_q.get(str(i)) or per_q.get(i) or "").strip()

                    if h and h not in hints:

                        hints.append(h)

                if hints:

                    return (

                        head + "\n" + body + "\n\nMinimal fix shape:\n"

                        + "\n".join(

                            f"  - (Q{idx}) {h}" for idx, h in zip(failed_idxs, hints)

                        )

                        + playbook_tail

                    )

            fix_hint = (recipe.recipe.get("fix_hint") or "").strip()

            if fix_hint:

                return head + "\n" + body + "\n\nMinimal fix shape: " + fix_hint + playbook_tail

        return head + "\n" + body + playbook_tail



    # Patterns stripped from /ask replies — read-only turn must never

    # materialize code even if the model disobeys the prompt contract.

    _ASK_FORBIDDEN_TAG_RES: tuple = (

        re.compile(r"<patch>.*?</patch>", re.DOTALL | re.IGNORECASE),

        re.compile(r"<html_file>.*?</html_file>", re.DOTALL | re.IGNORECASE),

        re.compile(r"<assets>.*?</assets>", re.DOTALL | re.IGNORECASE),

        re.compile(r"<sounds>.*?</sounds>", re.DOTALL | re.IGNORECASE),

        re.compile(r"<videos>.*?</videos>", re.DOTALL | re.IGNORECASE),

        re.compile(r"<diagnose>.*?</diagnose>", re.DOTALL | re.IGNORECASE),

        re.compile(r"<done\s*/>", re.IGNORECASE),

        re.compile(r"<confirm_done\s*/>", re.IGNORECASE),

    )



    @staticmethod

    def _sanitize_ask_reply(text: str) -> tuple[str, bool]:

        out = text or ""

        stripped = False

        for pat in CriticMixin._ASK_FORBIDDEN_TAG_RES:

            if pat.search(out):

                stripped = True

                out = pat.sub("", out)

        return out.strip(), stripped



    def _ask_html_excerpt(self, html: str, report: dict | None) -> str:

        """Bounded best.html slice for /ask grounding."""

        max_chars = 10_000

        if not html:

            return "(no file)"

        if len(html) <= max_chars:

            return html

        report = report or {}

        if not report.get("ok", True):

            try:

                slice_text = self._focused_slice(

                    html, report, self._criteria or "",

                )

                if slice_text and len(slice_text) <= max_chars:

                    return slice_text

            except Exception:

                pass

        return (

            html[:max_chars]

            + f"\n\n[... truncated {len(html) - max_chars} chars ...]"

        )



    async def run_ask_turn(self, question: str) -> AsyncIterator[AgentEvent]:

        """One read-only Q&A turn for `/ask` — no harness, no code changes.

        Two modes (auto):
          - Game: best.html exists → grounded in goal / report / HTML.
          - Advice: no build yet → freeform design advice (pre-/new OK).
        """

        question = (question or "").strip()

        if not question:

            yield self._record(AgentEvent("error", "empty question"))

            return

        has_game = False
        html = ""
        if self.best_path.exists():
            try:
                html = self.best_path.read_text(encoding="utf-8")
                # Scratch / empty stubs do not count as a built game.
                has_game = bool(html) and (
                    "<canvas" in html.lower() or "<script" in html.lower()
                ) and len(html) >= 200
            except Exception as e:
                yield self._record(AgentEvent(
                    "error", f"could not read {self.best_path.name}: {e}",
                ))
                return

        if has_game:
            report = self._last_test_report or {}
            report_text = (
                self._format_report_for_model(report) if report else ""
            )
            html_excerpt = self._ask_html_excerpt(html, report)
            ask_prompt = self._p.ask_instruction(
                question=question,
                goal=self._goal or "",
                criteria=self._criteria or "",
                report_text=report_text,
                html_excerpt=html_excerpt,
                asset_names=sorted(self._session_assets.keys()),
            )
            ask_mode = "game"
        else:
            ask_fn = getattr(self._p, "ask_advice_instruction", None)
            if callable(ask_fn):
                ask_prompt = ask_fn(
                    question=question, goal=self._goal or "",
                )
            else:
                ask_prompt = (
                    "ADVISORY ASK TURN — plain prose only, no code tags.\n\n"
                    f"USER QUESTION: {question}"
                )
            ask_mode = "advice"

        snapshot_n = self._snapshot_n

        saved_messages = list(self._messages)

        yield self._record(AgentEvent(

            "activity", "streaming",

            {"label": "ask reply", "role": "coder"},

        ))

        reply = ""

        try:

            # Lean context: ask_instruction already embeds goal, report, and
            # best.html excerpt — replaying the full iter history only bloats
            # prefill (torch-dungeon 20260701: 78k history + 13k ask prompt).
            system_msgs = [
                m for m in saved_messages if m.get("role") == "system"
            ][:1]
            if not system_msgs:
                # Pre-game /ask: no session system prompt yet.
                try:
                    from prompts_v1 import ASK_ADVICE_SYSTEM
                    sys_text = ASK_ADVICE_SYSTEM
                except Exception:
                    sys_text = (
                        "You are a concise game-design advisor. "
                        "Plain prose only; no harness code tags."
                    )
                system_msgs = [{"role": "system", "content": sys_text}]
            ask_messages = list(system_msgs) + [{

                "role": "user",

                "content": ask_prompt,

                "phase": "ask",

            }]
            history_chars_dropped = sum(
                len(str(m.get("content") or ""))
                for m in saved_messages
                if m not in system_msgs
            )
            self._trace({

                "kind": "user_ask_context",

                "ask_mode": ask_mode,

                "history_chars_dropped": history_chars_dropped,

                "ask_prompt_chars": len(ask_prompt),

                "message_count": len(ask_messages),

            })
            self._messages = ask_messages

            reply = await self._stream(

                self._token_cb_wrapper,

                role="coder",

                override_temp=0.3,

            )

            for _ev in self._drain_stream_ui_events():

                yield _ev

        except Exception as e:

            self._trace({"kind": "user_ask_error", "err": str(e)[:300]})

            yield self._record(AgentEvent("error", f"ask turn failed: {e}"))

            yield self._record(self._activity_idle_event("coder"))

            return

        finally:

            self._messages = saved_messages



        if self._snapshot_n != snapshot_n:

            self._trace({

                "kind": "user_ask_snapshot_guard",

                "before": snapshot_n,

                "after": self._snapshot_n,

            })



        if not (reply or "").strip():

            yield self._record(AgentEvent("error", "model returned nothing"))

            yield self._record(self._activity_idle_event("coder"))

            return



        clean_reply, tags_stripped = self._sanitize_ask_reply(reply)

        if not clean_reply:

            clean_reply = (

                "(model reply contained only code tags — omitted on this "

                "read-only ask turn)"

            )

        self._trace({

            "kind": "user_ask",

            "question": question[:500],

            "reply": clean_reply,

            "reply_preview": clean_reply[:500],

            "reply_chars": len(clean_reply),

            "tags_stripped": tags_stripped,

            "snapshot_n": self._snapshot_n,

            "phase": "ask",

        })

        yield self._record(AgentEvent(

            "info",

            clean_reply,

            {"ask": True, "tags_stripped": tags_stripped},

        ))

        yield self._record(self._activity_idle_event("coder"))



    async def run_visual_critic(

        self,

        current_png: bytes,

        before_png: bytes | None = None,

        action_png: bytes | None = None,

    ) -> str | None:

        """Run the configured out-of-band Visual Critic model on current_png.



        `action_png`, when present, is the frame the harness captured at the

        moment a held control produced its largest canvas change — the game

        mid-ACTION rather than at rest. It is supplied as a 3rd image so the

        critic can judge whether a deliberate action animation actually

        renders, instead of forever returning UNCLEAR on a resting frame.

        """

        backend = await self._visual_review_backend()
        if backend is None:
            return None

        self._set_role_activity("critic", "Auditing screenshot...")

        # Try the structured-checklist path first (2026-05-24). Match a

        # mechanism recipe via goal + plan-grade criteria text + asset

        # names; if one resolves, build a closed-class yes/no prompt

        # from the recipe's checklist. The VLM's answer is parsed

        # line-by-line into a structured critique. If retrieval misses

        # OR the response doesn't parse cleanly, we fall back to the

        # legacy open-ended prompt below.

        recipe = None

        recipe_diag: dict = {}

        try:

            recipe, recipe_diag = self._memory.find_visual_playtest_for(

                goal=self._goal or "",

                plan_text=self._criteria or "",

                asset_names=list(self._session_assets.keys()),

                code=getattr(self, "_current_file", "") or "",

            )

        except Exception as _vp_e:

            self._trace({

                "kind": "visual_playtest_retrieval_error",

                "error": str(_vp_e)[:200],

            })

            recipe = None

        # Context-specific animation check: when motion is expected, append a

        # goal-driven "is it actually walking/kicking?" question to a clone of

        # the recipe so the prompt + parser + formatter all see it.

        recipe = self._augment_recipe_for_animation(recipe)

        recipe = self._adjust_checklist_for_goal(recipe)

        # Fix-round item 6: with NO action frame captured, action-frame

        # questions are unanswerable — strip them from the payload (skip,

        # don't fail) and surface the capture gap ONCE per attempt as a

        # deterministic advisory pointing at the real cause.

        if recipe is not None and action_png is None and self._animation_expected():

            recipe, _skipped_qs = self._strip_action_frame_questions(recipe)

            if _skipped_qs:

                self._trace({

                    "kind": "visual_playtest_action_questions_skipped",

                    "recipe_id": recipe.id,

                    "reason": "no_action_frame_captured",

                    "skipped": [q[:120] for q in _skipped_qs],

                })

                if not self._no_action_frame_advisory_sent:

                    self._no_action_frame_advisory_sent = True

                    self._pending_coaching.append(

                        "HARNESS ADVISORY: no peak-action frame was captured "

                        "— pressing the action keys produced no visible "

                        "canvas change. Either the action does not render, "

                        "or the player cannot act (if the report shows "

                        "CONTROL-NOT-RECOVERED, fix that first). The visual "

                        "critic's action-pose checks were SKIPPED this turn, "

                        "not failed."

                    )

            # Degenerate recipe (every question was action-dependent):

            # fall back to the generic open-ended critic path.

            if not (recipe.recipe.get("checklist") or []):

                recipe = None

        try:

            using_recipe = recipe is not None

            if using_recipe:

                prompt = self._build_visual_playtest_prompt(

                    recipe, before_png, action_png=action_png,

                )

                # Mirror the matched recipe id onto the active field

                # so the TUI status panel sees the same recipe id that

                # the VLM is being asked to evaluate against. Idempotent

                # — same recipe across iters just overwrites with the

                # same value.

                self._active_visual_playtest_recipe_id = recipe.id

                self._trace({

                    "kind": "visual_playtest_recipe_used",

                    "id": recipe.id,

                    "top_candidates": recipe_diag.get("top_candidates", []),

                    "match_tokens_sample": recipe_diag.get("match_tokens_sample", []),

                })

            elif before_png is not None:

                action_clause = (

                    ""

                    if action_png is None else

                    "3. Image 3 is captured at the moment of PEAK on-screen "

                    "change while a control was held — it shows the game "

                    "mid-ACTION (e.g. an attack, jump, or ability animation), "

                    "NOT a resting pose.\n"

                )

                action_guidance = (

                    ""

                    if action_png is None else

                    "  - Action visibility: use Image 3 to judge whether a "

                    "deliberate action animation actually renders. Image 3 IS "

                    "the active-input frame, so do not answer 'unclear' on "

                    "whether an action is visible — commit. If the goal implies "

                    "attacks/abilities and Image 3 shows no distinct action "

                    "pose (e.g. no extended arm / raised leg / projectile), "

                    "that absence is itself the finding.\n"

                )

                prompt = (

                    "You are an expert out-of-band Visual PlayTester and Critic "

                    "for a game development sandbox.\n"

                    "You are looking at screenshots of the latest generated "

                    "HTML5 canvas game:\n"

                    "1. Image 1 is taken before simulated inputs/playtesting.\n"

                    "2. Image 2 is taken after simulated inputs/playtesting "

                    "(resting state).\n"

                    f"{action_clause}\n"

                    f"GOAL FROM THE USER: {self._goal}\n\n"

                    "Compare the screenshots carefully for:\n"

                    "  - Lack of player locomotion or unresponsiveness: if the "

                    "goal implies a controllable player and simulated inputs "

                    "should move it, does the player appear stuck in the same "

                    "place across both images?\n"

                    f"{action_guidance}"

                    "  - Visual, positioning, or rendering bugs: wrong facing "

                    "direction, misaligned sprites, overlapping/clipped HUD, "

                    "blank canvas, or visibly frozen gameplay.\n\n"

                    "If everything looks correct and responsive, write "

                    "'Visual Critic: OK'.\n"

                    "If you spot a clear rendering defect, lack of movement, "

                    "frozen state, or control bug, write a 2-sentence visual "

                    "critique. Keep it objective, name the specific visual "

                    "evidence, and state what likely needs adjusting. Do NOT "

                    "output code or patches."

                )

                self._trace({

                    "kind": "visual_playtest_recipe_generic",

                    "reason": "no_recipe_matched",

                    "top_candidates": recipe_diag.get("top_candidates", []),

                })

            else:

                action_intro = (

                    "You are looking at a screenshot of the latest generated "

                    "HTML5 canvas game.\n\n"

                    if action_png is None else

                    "You are looking at TWO screenshots of the latest generated "

                    "HTML5 canvas game: Image 1 is the resting state; Image 2 "

                    "is captured at the moment of PEAK on-screen change while a "

                    "control was held (the game mid-ACTION). Use Image 2 to "

                    "judge whether a deliberate action animation actually "

                    "renders — commit, do not answer 'unclear'.\n\n"

                )

                prompt = (

                    "You are an expert out-of-band Visual PlayTester and Critic for a game development sandbox. "

                    + action_intro

                    + f"GOAL FROM THE USER: {self._goal}\n\n"

                    "Review the attached screenshot(s) carefully for visual, positioning, or rendering bugs. Examples:\n"

                    "  - Are projectiles spawning in the wrong direction?\n"

                    "  - Are character sprites misaligned or offset?\n"

                    "  - Are HUD elements overlapping or clipped?\n"

                    "  - Is the canvas completely blank or frozen?\n\n"

                    "If everything looks correct, write 'Visual Critic: OK'.\n"

                    "If you spot a clear rendering defect or bug, write a 2-sentence visual critique. "

                    "Keep it objective, name the specific visual evidence (e.g., 'character facing right but attack rendering to the left'), "

                    "and state what likely needs adjusting. Do NOT output code or patches."

                )

                self._trace({

                    "kind": "visual_playtest_recipe_generic",

                    "reason": "no_recipe_matched",

                    "top_candidates": recipe_diag.get("top_candidates", []),

                })

            # Ordered to match the prompt's "Image 1/2/3" numbering.

            if before_png is not None:

                images = [before_png, current_png]

            else:

                images = [current_png]

            if action_png is not None:

                images.append(action_png)

            messages = [

                {"role": "user", "content": prompt, "images": images}

            ]

            # Fix-round item 6: cheap dedupe. If this exact payload (recipe +

            # prompt + image bytes) produced a critique that was suppressed

            # as a repeat last time, the VLM verdict cannot differ — skip the

            # call (~12s each on MLX; 5 of 6 calls in trace 20260610_185238

            # were spent re-deriving an already-suppressed note).

            import hashlib as _hashlib

            _fp = _hashlib.sha1()

            _fp.update((recipe.id if recipe else "generic").encode("utf-8", "ignore"))

            _fp.update(prompt.encode("utf-8", "ignore"))

            for _b in images:

                if isinstance(_b, (bytes, bytearray)):

                    _fp.update(_hashlib.sha1(bytes(_b)).digest())

            _payload_fp = _fp.hexdigest()[:16]

            self._current_critic_payload_fp = _payload_fp

            if _payload_fp == getattr(self, "_suppressed_critic_payload_fp", None):

                self._trace({

                    "kind": "visual_critic_skipped_duplicate",

                    "recipe_id": recipe.id if recipe else None,

                    "payload_fp": _payload_fp,

                    "reason": (

                        "identical payload to the last critique that was "

                        "suppressed as a repeat — calling the VLM again "

                        "cannot produce a different verdict."

                    ),

                })

                self._set_role_activity("critic", "idle")

                return None

            self._trace({

                "kind": "visual_critic_start",

                "model": backend.info.model,

                "image_count": len(images),

                "recipe_id": recipe.id if recipe else None,

            })

            # Finding-1 instrumentation (2026-06-02): the model SEES images in

            # isolation yet returned "I can't see the screenshot" every iter in

            # the live /allroles run. Record exactly what the critic backend is

            # being handed — message count/roles, content sizes, and the real

            # byte payload of each image — so the next live trace proves whether

            # the pixels actually reach stream_chat (vs being empty/str/stripped)

            # instead of guessing. Pure observability; no behavior change.

            try:

                self._trace({

                    "kind": "visual_critic_payload",

                    "n_messages": len(messages),

                    "messages": [

                        {

                            "role": m.get("role"),

                            "content_chars": len(m.get("content") or ""),

                            "n_images": len(m.get("images") or []),

                            "image_bytes": [

                                (len(b) if isinstance(b, (bytes, bytearray)) else f"non-bytes:{type(b).__name__}")

                                for b in (m.get("images") or [])

                            ],

                        }

                        for m in messages

                    ],

                })

            except Exception:

                pass

            critic_role = getattr(self, "_model3_role", None)

            if critic_role != "critic":

                critic_role = getattr(self, "_model2_role", None) or "critic"

            on_tok = (

                self._role_token_cb(critic_role)

                if self._token_cb is not None else None

            )

            # Format-forcing prefill (added 2026-06-03). ROOT CAUSE of the

            # critic's useless output: qwen3.6-27B (thinking-mode VLM) SEES the

            # screenshot fine but answers in reasoning prose ("Wait, let me look

            # closer…") and never emits the Q1: yes/no lines, so parse_rate=0

            # and the whole critique is dropped — the safety net that should

            # catch a fighter facing the wrong way never fires. Seeding the

            # assistant turn with "Q1: " forces generation to START inside the

            # required format, skipping the reasoning preamble. The backend's

            # assistant-prefill path appends this to the prompt; we prepend it

            # back onto the reply before parsing. Recipe path only (the path

            # that expects the Qn: format). Genre/model-agnostic.

            #

            # Prefill-broken latch (2026-06-12): on some backends the

            # assistant prefill yields an EMPTY completion — trace

            # 20260612_004616 burned a wasted VLM call on 13/13 iterations

            # (raw_preview "Q1: ", parse_rate 0.0) before the terse retry

            # succeeded every time. After one empty prefilled response we

            # latch _critic_prefill_broken and skip the prefill for the

            # rest of the session, saving one VLM round-trip per iter

            # (30-60s/iter on local VLMs). The prefill stays ON for

            # backends where it works (qwen thinking-VLMs need it).

            _critic_prefill = (

                "Q1: "

                if (

                    using_recipe

                    and recipe is not None

                    and not getattr(self, "_critic_prefill_broken", False)

                )

                else None

            )

            _critic_messages = messages

            if _critic_prefill:

                _critic_messages = messages + [

                    {"role": "assistant", "content": _critic_prefill}

                ]

            result = await backend.stream_chat(

                _critic_messages,

                on_token=on_tok,

                options={"temperature": 0.2, "num_ctx": 4096},

                keep_alive=self._keep_alive_for_backend(backend),

                stall_seconds=120.0,

                overall_seconds=300.0,

                max_retries=1,

            )

            critique_raw = (result.text or "").strip()

            if _critic_prefill and len(critique_raw) < 3:

                # Empty/near-empty completion after a prefill: this

                # backend doesn't continue assistant prefills. Latch off

                # for the session; the reparse below still recovers THIS

                # call's critique.

                self._critic_prefill_broken = True

                self._trace({

                    "kind": "critic_prefill_disabled",

                    "raw_len": len(critique_raw),

                    "reason": "empty_completion_after_prefill",

                })

            # Re-attach the format-forcing prefix so the parser sees the full

            # "Q1: <answer>" first line (the model only generated what FOLLOWS

            # "Q1: "). Guard against the model having echoed it anyway.

            if _critic_prefill and not critique_raw[:6].lower().startswith("q1"):

                critique_raw = _critic_prefill + critique_raw

            # ABSTAIN guard (added 2026-06-02; TIGHTENED same day after a false

            # positive). Goal: drop a critique the model fabricated because it

            # couldn't see the image — WITHOUT dropping a genuine critique that

            # merely happens to contain a hedging phrase mid-analysis.

            #

            # The distinguishing signal is NOT "does it contain a refusal

            # phrase" (a real analysis can say "I can't see any HUD" etc.) — it

            # is "did the model actually render a verdict, or did it fall back

            # to a uniform default because it was blind". So we abstain ONLY

            # when BOTH hold: (a) a refusal phrase is present, AND (b) the reply

            # has no genuine verdict — either nothing parsed, OR every parsed

            # answer is the same fallback value (e.g. all "no"/all "unclear",

            # the classic "couldn't see → defaulted everything" shape from the

            # Street Fighter trace). A real critique that judges at least one

            # check differently (some yes, some no) is KEPT. Verified blind run:

            # qwen3.6-27B demonstrably saw + reasoned about the screenshots

            # (coder said "the screenshot shows the drawbridge background IS

            # drawn…"), so a blanket phrase-match was over-dropping real signal.

            if self._critic_abstained(critique_raw):

                _ab_parsed = self._parse_visual_playtest_response(critique_raw, recipe) if recipe else {"answers": {}}

                _ans = [a for (a, _r) in (_ab_parsed.get("answers") or {}).values()]

                _degenerate = (not _ans) or (len(set(_ans)) <= 1)

                if _degenerate:

                    self._trace({

                        "kind": "visual_critic_abstained",

                        "recipe_id": recipe.id if recipe else None,

                        "n_answers": len(_ans),

                        "distinct_answers": sorted(set(_ans)),

                        "raw_preview": critique_raw[:200],

                    })

                    self._set_role_activity("critic", "idle")

                    return None

                # Refusal phrase present but the model gave a real, MIXED

                # verdict — treat it as a genuine critique and fall through to

                # normal parsing/coaching.

                self._trace({

                    "kind": "visual_critic_abstain_overridden",

                    "recipe_id": recipe.id if recipe else None,

                    "reason": "mixed_verdict_present",

                    "distinct_answers": sorted(set(_ans)),

                })

            # If we used a recipe, parse the structured response and

            # format the failures into a single coaching string. Fall

            # back to the raw text when the VLM didn't follow the

            # format (parse_rate below threshold) — small VLMs

            # occasionally skip the Q1: prefix and revert to prose,

            # but we still want to surface whatever they said.

            if using_recipe and recipe is not None:

                parsed = self._parse_visual_playtest_response(critique_raw, recipe)

                parse_rate = parsed.get("parse_rate", 0.0)

                if parse_rate >= 0.5:

                    formatted = self._format_visual_playtest_critique(parsed, recipe)

                    self._trace({

                        "kind": "visual_playtest_parsed",

                        "recipe_id": recipe.id,

                        "parse_rate": round(parse_rate, 2),

                        "n_questions": parsed.get("n_questions", 0),

                        "n_answered": len(parsed.get("answers", {})),

                        "n_failures": sum(

                            1 for (a, _r) in parsed["answers"].values()

                            if a == "no"

                        ),

                        # Always log raw + per-Q answers so success path is auditable
                        # (trace 161245: "(all checks passed)" hid Q4:YES on wrong art).

                        "raw_preview": critique_raw[:300],

                        "answers": {

                            str(k): v[0]

                            for k, v in parsed.get("answers", {}).items()

                        },

                    })

                    # All-pass returns None — same shape as "Visual

                    # Critic: OK" in the legacy path.

                    if formatted is None:

                        self._trace({"kind": "visual_critic_end", "critique": "(all checks passed)"})

                        return None

                    self._trace({"kind": "visual_critic_end", "critique": formatted})

                    return formatted

                else:

                    self._trace({

                        "kind": "visual_playtest_unparseable",

                        "recipe_id": recipe.id,

                        "parse_rate": round(parse_rate, 2),

                        "raw_preview": critique_raw[:200],

                    })

                    # The VLM ignored the format (e.g. rambled for paragraphs

                    # on one question — adventure/SF traces 2026-05-30). RETRY

                    # ONCE with a hard "answer ONLY Qn: yes/no" reformat before

                    # giving up: small VLMs (qwen) ramble on the first pass but

                    # comply when the format is restated tersely, and losing ALL

                    # visual feedback (the critic's whole purpose) is worse than

                    # one extra cheap call. Only drop if the retry also fails.

                    checklist = recipe.recipe.get("checklist") or []

                    numbered = "\n".join(

                        f"Q{i + 1}: {q}" for i, q in enumerate(checklist)

                    )

                    reformat = (

                        "Answer the checklist below for the attached "

                        "screenshot(s). Output ONLY one line per question in "

                        "EXACTLY this form, nothing else — no reasoning, no "

                        "prose, no preamble:\n"

                        "Q1: yes\nQ2: no\nQ3: unclear\n...\n"

                        "Use only yes / no / unclear.\n\n" + numbered

                    )

                    try:

                        retry = await backend.stream_chat(

                            [{"role": "user", "content": reformat,

                              "images": images}],

                            on_token=on_tok,

                            options={"temperature": 0.0, "num_ctx": 4096},

                            keep_alive=self._keep_alive_for_backend(backend),

                            stall_seconds=120.0, overall_seconds=300.0,

                            max_retries=1,

                        )

                        reparsed = self._parse_visual_playtest_response(

                            (retry.text or "").strip(), recipe,

                        )

                        if reparsed.get("parse_rate", 0.0) >= 0.5:

                            parsed = reparsed

                            self._trace({

                                "kind": "visual_playtest_reparse_ok",

                                "recipe_id": recipe.id,

                                "parse_rate": round(reparsed["parse_rate"], 2),

                            })

                    except Exception as _re_e:

                        self._trace({

                            "kind": "visual_playtest_reparse_failed",

                            "error": str(_re_e)[:160],

                        })

                    # Surface whatever parsed (from the retry if it worked);

                    # never the raw chain-of-thought.

                    formatted = self._format_visual_playtest_critique(parsed, recipe)

                    self._trace({"kind": "visual_critic_end",

                                 "critique": formatted or "(unparseable — dropped after retry)"})

                    return formatted

            self._trace({"kind": "visual_critic_end", "critique": critique_raw})

            return critique_raw

        except Exception as e:

            self._trace({"kind": "visual_critic_failed", "error": str(e)})

            return None

        finally:

            self._set_role_activity("critic", "idle")



    async def _run_opening_book_sidecars(self, report: dict, iteration: int):

        """Let warm side models propose live recipes; store only after browser evidence.



        Yields activity events so the TUI can show per-role tok/s while sidecars run.

        """

        if not report.get("ok"):

            return

        sidecars: list[tuple[str, str, str]] = []

        if self.get_backend("architect") is not self._backend:

            sidecars.append(("architect", PLAYTESTS_FILENAME, "playtest"))

        critic_bk = self.get_backend("critic")

        if critic_bk is not None and critic_bk is not self._backend:

            sidecars.append(("critic", ASSET_AUDITS_FILENAME, "asset_audit"))

            sidecars.append(("critic", ANIMATION_AUDITS_FILENAME, "animation_audit"))

        if not sidecars:

            return

        for role, filename, kind in sidecars:

            backend = self.get_backend(role)

            if backend is None:

                continue

            self._set_role_activity(role, f"proposing {kind}")

            yield self._record(AgentEvent(

                "activity",

                "streaming",

                {"label": f"proposing {kind}", "role": role},

            ))

            prompt = (

                "You are proposing one compact reusable opening-book memory "

                "item for a single-file HTML game agent. Only propose a "

                "generic, transferable, executable or audit-style recipe. "

                "Do not mention this specific session name. Output STRICT JSON "

                "ONLY with keys: id, content, tags, recipe.\n\n"

                f"GOAL: {self._goal}\n"

                f"ITERATION: {iteration}\n"

                "BROWSER REPORT SUMMARY:\n"

                f"{format_report_for_model(report)[:1600]}\n"

            )

            try:

                on_tok = (

                    self._role_token_cb(role)

                    if self._token_cb is not None else None

                )

                result = await backend.stream_chat(

                    [{"role": "user", "content": prompt}],

                    on_token=on_tok,

                    options={"temperature": 0.2, "num_ctx": 4096},

                    keep_alive=self._keep_alive_for_backend(backend),

                    stall_seconds=120.0,

                    overall_seconds=300.0,

                    max_retries=0,

                )

                text = (result.text or "").strip()

                m = re.search(r"\{.*\}", text, re.DOTALL)

                if not m:

                    continue

                rec = json.loads(m.group(0))

                item = OpeningBookItem(

                    id=str(rec.get("id") or "").strip()[:80],

                    kind=kind,

                    content=str(rec.get("content") or "").strip()[:800],

                    tags=[str(t).strip() for t in (rec.get("tags") or [])[:8] if str(t).strip()],

                    source_tier="live",

                    verified=True,

                    helpful=0,

                    harmful=0,

                    recipe=dict(rec.get("recipe") or {}),

                    trace_ids=[self._session_id],

                    pass_count=1,

                    false_positive_count=0,

                    last_verified_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),

                )

                if item.id and item.content:

                    ok = self._memory.append_live_opening_book_item(filename, item)

                    self._trace({

                        "kind": "opening_book_sidecar_proposal",

                        "role": role,

                        "filename": filename,

                        "id": item.id,

                        "stored": ok,

                    })

            except Exception as e:

                self._trace({

                    "kind": "opening_book_sidecar_error",

                    "role": role,

                    "kind_name": kind,

                    "err": str(e)[:200],

                })

            finally:

                self._set_role_activity(role, "idle")

                yield self._record(self._activity_idle_event(role))



    # ---- Phase 1B — diffuser pre-warm during Phase A --------------------



    def _critic_runs_on_independent_slot(self, critic_backend) -> bool:

        """True when the critic backend is a different slot than the

        coder, AND either points at a different endpoint OR shares a

        concurrent-capable endpoint (cloud / LAN inference server).



        The 2026-05-23 SOTA chess trace showed all three roles pointing

        at the same Anthropic endpoint; the pre-fix-#5 check then forced

        sequential best-of-N because endpoints matched. For cloud APIs,

        concurrent requests against the same account run in parallel

        just fine — fall-through to sequential there is over-conservative.

        """

        if critic_backend is None:

            return False

        if critic_backend is self._backend:

            # Same slot as the coder. Sept 2026: on a continuous-batching
            # server (oMLX) the SAME backend instance serves a second
            # stream in parallel — each `_stream_once` opens its own HTTP
            # stream — so the critic can still overlap the next coder turn.
            # In-process MLX / loopback Ollama stay inline (they queue).

            return bool(self._backend_supports_concurrency(critic_backend))

        try:

            ce = getattr(getattr(critic_backend, "info", None), "endpoint", "")

            be = getattr(getattr(self._backend, "info", None), "endpoint", "")

            if ce and be and ce == be:

                # Same endpoint — concurrent only if the endpoint shape

                # supports it (cloud / LAN multi-worker).

                return self._endpoint_supports_concurrency(ce)

        except Exception:

            pass

        return True



    async def _drain_pending_critic_task(self, *, wait: bool) -> bool:

        """Optionally await the in-flight critic task and surface its

        coaching. Returns True if a task was drained (whether it

        produced coaching or not). Used at iter-boundary cleanup."""

        task = self._critic_task

        if task is None:

            return False

        if not wait and not task.done():

            return False

        try:

            if not task.done():

                await task

        except asyncio.CancelledError:

            pass

        except Exception as e:

            self._trace({"kind": "visual_critic_error", "error": str(e)[:240]})

        finally:

            self._critic_task = None

        return True



    async def _spawn_visual_critic(

        self,

        after_bytes: bytes,

        before_bytes: bytes | None,

        iteration: int,

        vc_role: str,

        action_bytes: bytes | None = None,

    ) -> None:

        """Background worker that runs the visual critic and appends to

        `_pending_coaching` on completion. Errors are swallowed +

        traced so a critic crash never kills the iter loop."""

        try:

            critique = await self.run_visual_critic(

                after_bytes, before_bytes, action_png=action_bytes,

            )

        except Exception as exc:

            self._trace({

                "kind": "visual_critic_error",

                "iteration": iteration,

                "error": str(exc)[:240],

            })

            return

        if not critique:

            return

        cleaned = critique.strip()

        if not cleaned or "ok" in cleaned.lower()[:30]:

            return

        queued = self._queue_visual_critic_coaching(

            cleaned, iteration=iteration, vc_role=vc_role,

        )

        self._trace({

            "kind": "visual_critic_concurrent_completed",

            "iteration": iteration,

            "vc_role": vc_role,

            "critique_preview": cleaned[:240],

            "queued": queued,

        })

    # ---- Code critic sidecar (Sept 2026) --------------------------------
    #
    # Text review of the CURRENT FILE by the critic-role model, spawned
    # right after materialize so it overlaps the Chromium test and — on a
    # continuous-batching server (oMLX) — the next coder stream. Findings
    # are anchored to verbatim snippets; at harvest time any bullet whose
    # anchor no longer exists in the on-disk file is dropped (stale), the
    # rest are queued as `[CODE CRITIC] …` coaching for the next user turn.
    # Prompt text lives in prompts_v1 (CODE_CRITIC_SYSTEM /
    # code_critic_instruction). Never blocks the loop; never emits code.

    _CODE_CRITIC_SEVERITIES = ("blocker", "bug", "missing", "teach")
    _CODE_CRITIC_MAX_INJECT_CHARS = 900
    _CODE_CRITIC_MAX_FILE_CHARS = 60_000

    def _code_critic_enabled(self) -> bool:
        """auto = ON on oMLX/cloud (parallel, free); off on in-process MLX
        and Ollama. `/allroles` and `/critic on` force it. `/wait` does not."""
        mode = getattr(self, "_code_critic_mode", "auto")
        if mode == "off":
            return False
        if mode == "on" or getattr(self, "_all_roles_enabled", False):
            return True
        bk = self.get_backend("critic") or self._backend
        return bool(self._backend_supports_concurrency(bk))

    def _code_critic_status_label(self) -> str:
        """One short phrase for /status and the session-start info line."""
        if not self._code_critic_enabled():
            if getattr(self, "_code_critic_mode", "auto") == "auto":
                return "off (serial backend; /critic on to force)"
            return "off"
        bk = self.get_backend("critic") or self._backend
        par = self._backend_supports_concurrency(bk)
        return "ON (parallel)" if par else "ON (inline, +30-90 s/iter)"

    async def run_code_critic(self, html: str, iteration: int) -> str | None:
        """One critic-role call over `html`. Returns raw reply text or None."""
        backend = self.get_backend("critic") or self._backend
        if backend is None:
            return None
        from prompts_v1 import CODE_CRITIC_SYSTEM, code_critic_instruction
        criteria = ""
        try:
            crit = getattr(self, "_criteria", None)
            criteria = crit if isinstance(crit, str) else "\n".join(str(c) for c in (crit or []))
        except Exception:
            criteria = ""
        body = html if len(html) <= self._CODE_CRITIC_MAX_FILE_CHARS else (
            html[: self._CODE_CRITIC_MAX_FILE_CHARS] + "\n<!-- [file truncated for review] -->"
        )
        micro = getattr(self, "_last_micro_probe_summary", "") or ""
        messages = [
            {"role": "system", "content": CODE_CRITIC_SYSTEM},
            {"role": "user", "content": code_critic_instruction(
                goal=self._goal or "",
                criteria=criteria,
                current_html=body,
                simulator_mode=bool(getattr(self, "_simulator_mode", False)),
                jmr_png_mode=bool(getattr(self, "_jmr_png_mode", False)),
                micro_probe_summary=micro,
            )},
        ]
        self._set_role_activity("critic", f"Reviewing iter {iteration} code...")
        # Inline (serial backend) reviews are paid in wall-clock — cap the
        # reply tighter; 5 bullets need well under 600 tokens.
        max_tokens = 1500 if self._backend_supports_concurrency(backend) else 600
        try:
            result = await backend.stream_chat(
                messages,
                on_token=None,
                options={
                    "temperature": 0.2,
                    "num_ctx": self.num_ctx,
                    "max_tokens": max_tokens,
                    "_stage": "critic",
                    # Short 5-bullet review: disable thinking so reasoning models
                    # don't burn all 1500 tokens inside <think> and return empty
                    # (DONKEYK2 20261128: 3/3 critic calls hit length with 0 bullets).
                    "_disable_thinking": True,
                },
                keep_alive=self._keep_alive_for_backend(backend),
                stall_seconds=120.0,
                overall_seconds=300.0,
                max_retries=0,
            )
        finally:
            self._set_role_activity("critic", "idle")
        if result.crashed or result.stalled:
            self._trace({
                "kind": "code_critic_skipped",
                "iteration": iteration,
                "reason": "stream_" + ("crashed" if result.crashed else "stalled"),
            })
            return None
        return (result.text or "").strip() or None

    @classmethod
    def _parse_code_critic_bullets(cls, text: str) -> list[dict]:
        """`severity | claim | \\`anchor\\`` lines → dicts. LGTM → []."""
        out: list[dict] = []
        if not text or text.strip().upper().startswith("LGTM"):
            return out
        for raw in text.splitlines():
            line = raw.strip().lstrip("-*• ").strip()
            if "|" not in line:
                continue
            parts = [p.strip() for p in line.split("|")]
            if len(parts) < 2:
                continue
            sev = parts[0].lower().rstrip(":")
            if sev not in cls._CODE_CRITIC_SEVERITIES:
                continue
            claim = parts[1]
            anchor = ""
            if len(parts) >= 3:
                m = re.search(r"`([^`]{3,120})`", parts[2])
                anchor = (m.group(1) if m else parts[2].strip("`")).strip()
            if claim:
                out.append({"severity": sev, "claim": claim, "anchor": anchor})
        return out

    async def _spawn_code_critic(self, html: str, iteration: int) -> None:
        """Start a background review of `html` (one in flight at a time)."""
        if not self._code_critic_enabled():
            return
        prev = self._code_critic_task
        if prev is not None and not prev.done():
            # Still reviewing the previous file — harvesting later will
            # stale-filter it; do not stack a second stream.
            self._trace({
                "kind": "code_critic_skipped",
                "iteration": iteration,
                "reason": "previous_review_in_flight",
            })
            return
        import hashlib
        sha = hashlib.sha256(html.encode("utf-8", "replace")).hexdigest()[:16]
        self._code_critic_pending = (iteration, sha)
        self._trace({"kind": "code_critic_spawned", "iteration": iteration, "html_sha256": sha})

        async def _worker() -> str | None:
            try:
                return await self.run_code_critic(html, iteration)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._trace({
                    "kind": "code_critic_skipped",
                    "iteration": iteration,
                    "reason": "error",
                    "error": str(exc)[:240],
                })
                return None

        self._code_critic_task = asyncio.create_task(_worker())
        # Serial backend (in-process MLX, loopback Ollama) with the critic
        # forced on: finish the review HERE so it never sits in the single
        # Metal executor ahead of the feedback router or the next coder
        # turn (BATTLEZ3 20260905_144613). Cost is the explicit
        # "ON (inline, +30-90 s/iter)" the status line promises.
        backend = self.get_backend("critic") or self._backend
        if not self._backend_supports_concurrency(backend):
            self._trace({"kind": "code_critic_inline", "iteration": iteration})
            try:
                await self._code_critic_task
            except (asyncio.CancelledError, Exception):
                pass

    async def _harvest_code_critic(self, current_html: str | None, *, wait: bool = False) -> str | None:
        """Queue finished review bullets as coaching. Returns the queued
        `[CODE CRITIC] …` note (also appended to `_pending_coaching`) or None.

        Non-blocking by default: an unfinished review is left running and
        picked up at the next boundary. Bullets whose anchor is no longer
        in `current_html` are dropped as stale (the coder already changed
        that code); when the reviewed file is byte-identical to the
        current one, every bullet is kept.
        """
        task = self._code_critic_task
        if task is None:
            return None
        if not task.done():
            if not wait:
                return None
            try:
                await task
            except (asyncio.CancelledError, Exception):
                self._code_critic_task = None
                return None
        self._code_critic_task = None
        pending = self._code_critic_pending or (0, "")
        self._code_critic_pending = None
        try:
            text = task.result()
        except (asyncio.CancelledError, Exception):
            return None
        bullets = self._parse_code_critic_bullets(text or "")
        import hashlib
        cur = current_html or ""
        same_file = bool(cur) and hashlib.sha256(
            cur.encode("utf-8", "replace")
        ).hexdigest()[:16] == pending[1]
        kept: list[dict] = []
        stale = 0
        for b in bullets:
            if not same_file and b["anchor"] and cur and b["anchor"] not in cur:
                stale += 1
                continue
            kept.append(b)
        lines: list[str] = []
        total = 0
        for b in kept:
            line = f"{b['severity']}: {b['claim']}" + (f" (at `{b['anchor']}`)" if b["anchor"] else "")
            if total + len(line) > self._CODE_CRITIC_MAX_INJECT_CHARS:
                break
            lines.append(line)
            total += len(line)
        queued: str | None = None
        if lines:
            note = "[CODE CRITIC] review of iter %d:\n  - %s" % (pending[0], "\n  - ".join(lines))
            fp = self._critic_note_fingerprint(note)
            if fp not in self._recent_critic_note_fingerprints:
                self._pending_coaching.append(note)
                self._recent_critic_note_fingerprints.append(fp)
                self._last_critic_note = "\n".join(lines)
                queued = note
        self._trace({
            "kind": "code_critic_done",
            "iteration": pending[0],
            "bullets": len(bullets),
            "stale_dropped": stale,
            "queued": len(lines) if queued else 0,
            "lgtm": bool(text) and not bullets,
            "same_file": same_file,
            "preview": (text or "")[:240],
        })
        return queued

    async def _fold_code_critic_into_next_turn(self) -> bool:
        """Top-of-iteration hook: if the review of the previous file has
        finished, move its note out of `_pending_coaching` and append it
        to the ALREADY-QUEUED next user turn so the coder sees it THIS
        iteration (the turn was composed at the end of the last iter,
        before the critic finished). Unfinished reviews stay in flight and
        surface via `_pending_coaching` at the following boundary. Appending
        to the tail message keeps the KV prefix intact."""
        note = await self._harvest_code_critic(self._current_file, wait=False)
        if not note:
            return False
        msgs = getattr(self, "_messages", None)
        if not (msgs and isinstance(msgs[-1], dict) and msgs[-1].get("role") == "user"
                and isinstance(msgs[-1].get("content"), str)):
            return False  # left in _pending_coaching for the next flush
        try:
            self._pending_coaching.remove(note)
        except ValueError:
            return False
        msgs[-1]["content"] = (
            msgs[-1]["content"].rstrip()
            + "\n\n================ AGENT COACHING ================\n"
            f"[CRITIC]\n- {note}\n[/CRITIC]\n"
            "================================================"
        )
        self._trace({"kind": "coaching_injected", "text": note, "via": "code_critic_fold"})
        return True

    async def _cancel_code_critic(self) -> None:
        """Force-done / exit: stop an in-flight review (its coaching would
        target an iteration that will never run)."""
        task = self._code_critic_task
        self._code_critic_task = None
        self._code_critic_pending = None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass



    # ---- Phase 1.5 — autonomous self-feedback ---------------------------

    #

    # `_run_autonomous_playtest` is the per-iter hook that:

    #   1. Reads the root-playbook "behavior_playtest" recipes

    #   2. Skips any whose `applies_when` JS gate evaluates falsy in the

    #      current page (so a turn-based board game never runs the

    #      directional-movement recipe and vice versa — applicability

    #      is observable, not genre-named)

    #   3. Runs the surviving recipes via LiveBrowser.record_playtest

    #   4. Evaluates the per-recipe `check_kind` against the timeline

    #   5. If any recipe produced a finding, asks the critic slot for ONE

    #      paragraph of user-style feedback, prepends "[AUTONOMOUS PLAYTEST]"

    #      and routes it into _pending_feedback so Phase 0.1's partitioner

    #      handles it like a real user message

    # The budget governor (3 cycles/session, 2-no-finding auto-stop) and

    # the `/playtest off` kill-switch are both checked first; this method

    # is a no-op when either gate is closed.



    # Post-green cap (run_10 Q*bert/Galaga): polish cycles after a green
    # build cost 15-20 min each at collapsed tok/s and produced churn the
    # user read as "random changes to a working game". One cycle catches a
    # real behavioral miss; stop there. (Was 3.)
    _AUTONOMOUS_MAX_CYCLES = 1

    _AUTONOMOUS_FACING_TOLERANCE_DEG = 25.0

    _AUTONOMOUS_MIN_MOVE_PX = 6.0



    def _autonomous_playtest_disabled(self) -> tuple[bool, str]:

        """Gate check: return (disabled, reason)."""

        if not getattr(self, "_use_autonomous_feedback", True):

            return True, "feedback_off"

        if self._user_force_done:

            return True, "force_done"

        if self._autonomous_playtest_cycle >= self._AUTONOMOUS_MAX_CYCLES:

            return True, "budget_exhausted"

        if self._autonomous_no_findings_streak >= 2:

            return True, "no_findings_streak"

        return False, ""



    def _evaluate_behavior_playtest_check(

        self,

        recipe: dict,

        timeline: dict,

    ) -> dict | None:

        """Apply the recipe's `check_kind` to the captured timeline.



        Returns a finding dict {check_kind, finding_label, evidence} or

        None when the check passed. Each `check_kind` is genre-free —

        the recipe owns its applicability gate AND the human-readable

        finding label; this method just turns sampled state into a

        pass/fail call.

        """

        check_kind = (recipe.get("check_kind") or "").lower()

        samples = timeline.get("samples") or []

        if not samples or not check_kind:

            return None

        label = recipe.get("finding_label") or check_kind



        def _player_xy(state: dict | None) -> tuple[float, float] | None:

            if not state:

                return None

            for px, py in (

                ("player.x", "player.y"), ("ship.x", "ship.y"),

                ("hero.x", "hero.y"), ("x", "y"),

            ):

                if isinstance(state.get(px), (int, float)) and isinstance(state.get(py), (int, float)):

                    return float(state[px]), float(state[py])

            return None



        def _player_facing_rad(state: dict | None) -> float | None:

            if not state:

                return None

            for path in (

                "player.facing", "player.angle", "player.heading",

                "player.rot", "player.rotation",

                "ship.facing", "ship.angle", "ship.heading",

                "hero.facing", "hero.angle", "hero.heading",

                "facing", "angle", "heading", "rot", "rotation",

            ):

                v = state.get(path)

                if isinstance(v, (int, float)):

                    # If the value is > ~6.5 we assume degrees; convert

                    # to radians so the comparison is consistent. Generic

                    # heuristic; doesn't matter which the game uses.

                    import math

                    return math.radians(v) if abs(v) > 6.5 else float(v)

            return None



        if check_kind == "any_progress":

            # No new info in 10s of observation = the game is stuck.

            base_hash = samples[0].get("canvas_hash")

            base_state = samples[0].get("state") or {}

            changed = False

            for s in samples[1:]:

                if s.get("canvas_hash") and s["canvas_hash"] != base_hash:

                    changed = True

                    break

                s_state = s.get("state") or {}

                # Any numeric leaf differing from baseline counts as progress.

                for k, v in s_state.items():

                    if isinstance(v, (int, float)) and base_state.get(k) != v:

                        changed = True

                        break

                if changed:

                    break

            if not changed:

                return {

                    "check_kind": check_kind,

                    "finding_label": label,

                    "evidence": "no canvas/state delta across 10s of observation",

                }

            return None



        if check_kind == "facing_matches_movement":

            import math

            s0 = samples[0]

            s1 = samples[-1]

            xy0 = _player_xy(s0.get("state"))

            xy1 = _player_xy(s1.get("state"))

            facing = _player_facing_rad(s0.get("state"))

            if xy0 is None or xy1 is None or facing is None:

                return None  # game stopped exposing state mid-test

            dx = xy1[0] - xy0[0]

            dy = xy1[1] - xy0[1]

            mag = (dx * dx + dy * dy) ** 0.5

            if mag < self._AUTONOMOUS_MIN_MOVE_PX:

                # No movement at all — different recipe will catch this.

                return None

            move_angle = math.atan2(-dy, dx)  # screen-Y flipped to math-Y

            diff = abs(((move_angle - facing) + math.pi) % (2 * math.pi) - math.pi)

            tol = math.radians(self._AUTONOMOUS_FACING_TOLERANCE_DEG)

            if diff > tol:

                evidence = (

                    f"facing≈{math.degrees(facing):.0f}°, "

                    f"movement≈{math.degrees(move_angle):.0f}° "

                    f"(Δ={math.degrees(diff):.0f}°), |move|={mag:.1f}px"

                )

                return {

                    "check_kind": check_kind,

                    "finding_label": label,

                    "evidence": evidence,

                }

            return None



        if check_kind == "stays_in_canvas":

            # Player left the canvas during a 3s held-key window.

            # Canvas size sampled via custom_expr in the recipe would

            # be cleaner; here we approximate by checking the largest

            # observed coordinate against a generous bound (4000 px).

            # Real games rarely have canvases bigger than that.

            xy_last = _player_xy((samples[-1].get("state") or {}))

            if xy_last is None:

                return None

            x, y = xy_last

            if not (-50.0 <= x <= 4000.0 and -50.0 <= y <= 4000.0):

                return {

                    "check_kind": check_kind,

                    "finding_label": label,

                    "evidence": f"player ended at ({x:.0f},{y:.0f}) — out of plausible canvas range",

                }

            return None



        # Unknown check_kind — log + skip rather than throw.

        return None



    async def _run_autonomous_playtest(

        self,

        iteration: int,

        report: dict,

    ):

        """One cycle of the autonomous self-feedback loop.



        Caller is the iter loop; we only run when:

          - /playtest is on (default)

          - probes passed this iter (report.ok is True)

          - the budget governor allows another cycle

          - no Ctrl+D in flight



        Yields AgentEvents for status panel; queues findings into

        _pending_feedback for the NEXT iter's _flush_user_injections.

        """

        # Phase 1.5.2 — single skip-reason trace event so we can see WHY

        # the loop didn't run in future sessions. The 2026-05-22 Pac-Man

        # session had no autonomous events at all and we couldn't tell

        # whether the loop disabled, the iter failed, or recipes were

        # missing. Every silent return now leaves a breadcrumb.

        disabled, reason = self._autonomous_playtest_disabled()

        if disabled:

            self._trace({

                "kind": "autonomous_playtest_skipped",

                "reason": f"disabled:{reason}",

                "iteration": iteration,

            })

            return

        if not report.get("ok"):

            self._trace({

                "kind": "autonomous_playtest_skipped",

                "reason": "iter_failed",

                "iteration": iteration,

            })

            return

        if self.browser is None:

            self._trace({

                "kind": "autonomous_playtest_skipped",

                "reason": "no_browser",

                "iteration": iteration,

            })

            return

        try:

            # Load directly from the seed function — guarantees we see

            # the behavior_playtest recipes even on a fresh install where

            # the on-disk root playbook hasn't been hydrated yet. The

            # heavier in-memory `OpeningBookStore` is used by the model-

            # facing render path, but for an in-process check the seed

            # list is faster and avoids file-IO timing flakes in tests.

            from memory import _opening_book_seed_items, PLAYTESTS_FILENAME

            seed = _opening_book_seed_items()

            recipes = seed.get(PLAYTESTS_FILENAME, [])

        except Exception as e:

            self._trace({

                "kind": "autonomous_playtest_skipped",

                "reason": "recipe_load_error",

                "err": str(e)[:200],

                "iteration": iteration,

            })

            return

        behavior_recipes = [

            r for r in recipes

            if isinstance(getattr(r, "recipe", None), dict)

            and (r.recipe.get("type") or "").lower() == "behavior_playtest"

        ]

        if not behavior_recipes:

            self._trace({

                "kind": "autonomous_playtest_skipped",

                "reason": "no_behavior_recipes",

                "iteration": iteration,

                "total_recipes": len(recipes),

            })

            return



        self._autonomous_playtest_cycle += 1

        yield self._record(AgentEvent(

            "info",

            f"[dim]autonomous playtest: cycle {self._autonomous_playtest_cycle}/{self._AUTONOMOUS_MAX_CYCLES} "

            f"({len(behavior_recipes)} recipes available)[/dim]",

        ))



        # Fix #3 — diagnostic probes evaluated only when a recipe's

        # applies_when gate fails. Each entry is a small structural

        # check the gate is likely testing for; the boolean map gets

        # stashed on the skip event so future trace mining can see

        # which specific condition was false (no state global, no

        # canvas, no exposed player.x/.y, etc.) without re-running

        # the session. Genre-free, applies to any HTML game shape.

        _GATE_DIAGNOSTICS_JS = (

            "(()=>{const out={};"

            "out.has_state=!!window.state;"

            "out.has_gameState=!!window.gameState;"

            "const s=window.state||window.gameState||null;"

            "out.has_state_or_gameState=!!s;"

            "out.has_canvas=!!document.querySelector('canvas');"

            "out.canvas_has_dims=(()=>{const c=document.querySelector('canvas');"

            "return !!c&&c.width>0&&c.height>0;})();"

            # ZELDATOP: games expose state.hero not state.player.
            "out.has_player_xy=(()=>{if(!s)return false;"
            "const p=s.player||s.hero||s.ship||s.digger||s.avatar;"
            "return!!(p&&typeof p.x==='number'&&typeof p.y==='number');})();"

            "out.has_player_facing=(()=>{if(!s)return false;"
            "const p=s.player||s.hero||s.ship||s.digger||s.avatar;if(!p)return false;"
            "const f=p.facing;"
            "return typeof f==='number'||typeof f==='string'||"
            "typeof p.angle==='number'||typeof p.heading==='number'||"
            "typeof p.rot==='number'||typeof p.rotation==='number';})();"

            "out.top_level_xy_count=(()=>{if(!s||typeof s!=='object')return 0;let n=0;"

            "for(const k in s){try{const v=s[k];if(v&&typeof v==='object'&&"

            "typeof v.x==='number'&&typeof v.y==='number')n++}catch(e){}};return n;})();"

            "return out;})()"

        )



        findings: list[dict] = []

        # Skip-decision cache (2026-06-12): the same recipes re-fail the

        # same applicability gate with identical diagnostics on every

        # clean iter when the code hasn't changed (trace 20260612_004616

        # logged 3 recipes x many iters of identical gate noise). Key on

        # (recipe_id, code hash) so any patch invalidates the cache; a

        # cached skip costs zero browser evals and zero trace events.

        import hashlib as _hashlib

        # getattr defaults so partially-constructed test stubs (which

        # skip __init__) don't AttributeError here.

        _code_hash = _hashlib.sha256(

            (getattr(self, "_current_file", "") or "")

            .encode("utf-8", errors="replace")

        ).hexdigest()[:16]

        if not hasattr(self, "_recipe_skip_cache"):

            self._recipe_skip_cache = set()

        for rec in behavior_recipes:

            r = rec.recipe

            _rec_id = getattr(rec, "id", "")

            if (_rec_id, _code_hash) in self._recipe_skip_cache:

                continue

            applies_js = r.get("applies_when") or "true"

            try:

                applies = await self.browser._safe_eval(applies_js)

            except Exception:

                applies = False

            if not applies:

                self._recipe_skip_cache.add((_rec_id, _code_hash))

                # Run the diagnostic probes so the trace shows WHICH

                # condition was missing on this game's state shape.

                try:

                    diag = await self.browser._safe_eval(_GATE_DIAGNOSTICS_JS)

                except Exception as e:

                    diag = {"diag_error": str(e)[:120]}

                self._trace({

                    "kind": "autonomous_recipe_skipped",

                    "recipe_id": _rec_id,

                    "reason": "applicability_gate_falsy",

                    "diagnostics": diag if isinstance(diag, dict) else {},

                })

                continue

            timeline = await self.browser.record_playtest(

                input_script=r.get("input_script") or [],

                sample_times_s=r.get("sample_times_s") or [0.0],

            )

            self._trace({

                "kind": "autonomous_recipe_ran",

                "recipe_id": getattr(rec, "id", ""),

                "samples": len(timeline.get("samples") or []),

                "errors": timeline.get("errors") or [],

            })

            try:

                finding = self._evaluate_behavior_playtest_check(r, timeline)

            except Exception as e:

                self._trace({

                    "kind": "autonomous_check_error",

                    "recipe_id": getattr(rec, "id", ""),

                    "err": str(e)[:200],

                })

                finding = None

            if finding:

                finding["recipe_id"] = getattr(rec, "id", "")

                findings.append(finding)



        self._trace({

            "kind": "autonomous_playtest_summary",

            "iteration": iteration,

            "cycle": self._autonomous_playtest_cycle,

            "ran": len(behavior_recipes),

            "findings": len(findings),

            "finding_ids": [f.get("recipe_id") for f in findings],

        })



        if not findings:

            self._autonomous_no_findings_streak += 1

            return

        self._autonomous_no_findings_streak = 0



        # Build the user-style feedback string. Keep this TIGHT — local

        # 27B models lose focus past ~200 tokens of pre-amble. We don't

        # call the critic at all in this round; instead we synthesize

        # one paragraph from the recipe-supplied finding_labels +

        # evidence. A future enhancement can route to the critic slot

        # for a freer-form summary, but the trade-off is cost + drift.

        bullets = []

        for f in findings:

            bullets.append(f"- {f['finding_label']} ({f['evidence']})")

        feedback_text = (

            "[AUTONOMOUS PLAYTEST] I ran a short scripted playtest after "

            "iter {iter} passed probes and noticed:\n{body}\n"

            "Treat this as one user observation, not a hard failure — "

            "address what's actionable; ignore what's already correct. "

            # Brevity nudge (2026-06-12, trace 20260612_132314): this turn

            # produced an 18K-token deliberation essay on a local 27B.

            # Prompt-only — the stream is never cut.

            "Keep your reply brief — a short <diagnose> (1-3 lines) plus "

            "minimal <patch> blocks; no extended analysis."

        ).format(iter=iteration, body="\n".join(bullets))

        # Agent-generated — must not trip user-feedback detectors.

        self._queue_internal_feedback(feedback_text)

        # Loop visibility: the no-vision critique found problems and is

        # handing them to the coder, which fixes them on the next turn.

        self._trace({

            "kind": "critique_findings_sent_to_coder",

            "vision": False,

            "iteration": iteration,

            "finding_ids": [f.get("recipe_id") for f in findings],

        })

        yield self._record(AgentEvent(

            "info",

            f"[magenta]critique findings sent to the coder[/magenta] "

            f"({len(findings)} finding(s) from cycle "

            f"{self._autonomous_playtest_cycle})",

        ))



    async def _run_structured_local_vlm_critique(

        self, current_png: bytes, iteration: int,

    ) -> bool:

        """Run the matched visual-playtest checklist through the local VLM.



        Used when `/vlm-critique` is ON but there's no dedicated critic

        slot (the coder is a VLM that multiplexes one model). Reuses the

        structured prompt/parse/format pipeline that the out-of-band

        critic uses, so the model answers concrete yes/no questions

        (e.g. "is the hero a real sprite, not a placeholder box?")

        instead of the open-ended progress judge that lost the

        "MISSING hero_idle" finding in the 2026-06-14 dragon's-lair run.



        Returns True when it handled the critique (queued coaching OR

        confirmed all-pass), False to let the caller fall through to the

        open-ended progress judge.

        """

        recipe_id = getattr(self, "_active_visual_playtest_recipe_id", None)

        if not recipe_id:

            return False

        try:

            recipe, _diag = self._memory.find_visual_playtest_for(

                goal=self._goal or "",

                plan_text=self._criteria or "",

                asset_names=list(self._session_assets.keys()),

                code=getattr(self, "_current_file", "") or "",

            )

        except Exception:

            recipe = None

        if recipe is None or recipe.id != recipe_id:

            return False

        recipe = self._adjust_checklist_for_goal(recipe)

        # Resolve in-process mlx_vlm once per session (same path as vision judge).

        if not self._ensure_local_vlm_path():

            return False

        try:

            from vision_judge import run_local_vlm_prompt

            prompt = self._build_visual_playtest_prompt(

                recipe, before_png=None, action_png=None,

            )

            raw = await run_local_vlm_prompt(

                prompt=prompt,

                images=[current_png],

                model_path=self._local_vlm_path,

            )

        except Exception as exc:

            self._trace({

                "kind": "structured_critic_via_local_vlm_error",

                "iteration": iteration,

                "error": str(exc)[:240],

            })

            return False

        if not raw:

            return False

        parsed = self._parse_visual_playtest_response(raw, recipe)

        critique = self._format_visual_playtest_critique(parsed, recipe)

        self._trace({

            "kind": "structured_critic_via_local_vlm",

            "iteration": iteration,

            "recipe_id": recipe.id,

            "parse_rate": parsed.get("parse_rate"),

            "had_findings": bool(critique),

        })

        if critique:

            queued = self._queue_visual_critic_coaching(

                critique.strip(), iteration=iteration, vc_role="critic",

            )

            if queued:

                self._record(AgentEvent(

                    "info",

                    f"[magenta]vlm-critique[/magenta] (iter {iteration}): "

                    f"{critique.strip()}",

                ))

        return True



    async def _run_vision_judge(self, current_png: bytes, iteration: int) -> None:

        """Ask a vision model whether this iter made visible progress

        toward the goal, and queue the verdict for the next user turn.



        Local-first by design: this runs OUT-OF-BAND from the building

        backend. The user's local model keeps writing code (as today);

        only the visual judgment uses the local MLX-VLM resolved at

        session start. If no local VLM is discoverable, we skip rather

        than silently calling a cloud model (user rule: never silent

        cloud calls). If the judge is unreachable or returns nothing,

        we log a single trace event and continue — never block the run.

        """

        # Gated on /vlm-critique (same toggle as the structured visual

        # critic). This path is the local MLX-VLM fallback when no

        # dedicated critic slot is staged and /allroles is off.

        if not getattr(self, "_use_vlm_critique", False):

            return

        if not self._vision_judge_headroom_ok():

            self._trace({

                "kind": "vision_judge_skipped",

                "iteration": iteration,

                "reason": "tight_headroom",

            })

            return

        try:

            from vision_judge import is_enabled, judge_visual_progress

        except Exception:

            return

        if not is_enabled():

            return

        if not self._goal:

            return

        # Resolve a local VLM once per session. We never auto-use a

        # cloud model here — the chat.py /check command remains the

        # explicit user-triggered path for that.

        if not self._ensure_local_vlm_path():

            return

        # Structured-checklist path: when a visual recipe matched this

        # session, run its yes/no checklist through the local VLM instead

        # of the open-ended progress judge. The checklist asks concrete

        # questions ("is the character a real sprite, not a placeholder

        # box?") that the open-ended judge missed in the dragon's-lair

        # 2026-06-14 trace. Falls through to the progress judge when no

        # recipe matched or the structured call produced nothing.

        if getattr(self, "_active_visual_playtest_recipe_id", None):

            handled = await self._run_structured_local_vlm_critique(

                current_png, iteration,

            )

            self._prev_judge_png = current_png

            if handled:

                return

        prev_png = self._prev_judge_png

        verdict = await judge_visual_progress(

            goal=self._goal,

            current_png=current_png,

            previous_png=prev_png,

            model=self._local_vlm_path,

        )

        # Rotate for next iter's comparison even when the judge skipped,

        # so a transient API failure doesn't permanently break "compare

        # against prior" once it recovers.

        self._prev_judge_png = current_png

        if verdict is None:

            self._trace({

                "kind": "vision_judge_skipped",

                "iteration": iteration,

                "reason": "no verdict (disabled, no key, or call failed)",

            })

            return

        delta = self._last_screenshot_delta

        # Log the raw model reply (truncated) alongside the parsed

        # fields. Parsing can fail silently (model emits a verdict in

        # a shape that doesn't match the PROGRESS:/MISSING: regex) and

        # without the raw text we cannot tell whether the judge saw

        # the screenshot at all — diagnosed 2026-05-16 from a session

        # where `progress: null` showed up on every iter and there was

        # no way to know why.

        raw_excerpt = (verdict.raw or "")[:500]

        parse_failed = verdict.progress is None and not verdict.note

        # `image_count == 0` here would mean the judge call itself

        # got no PNG — a more fundamental failure than parse_failed.

        # Surface both flags so the user can grep one event and know

        # exactly which layer broke.

        self._trace({

            "kind": "vision_judge",

            "iteration": iteration,

            "progress": verdict.progress,

            "note": verdict.note,

            "model": verdict.model,

            "screenshot_delta": delta,

            "raw": raw_excerpt,

            "parse_failed": parse_failed,

            "image_count": verdict.image_count,

            "prompt_chars": verdict.prompt_chars,

            "result_chars": verdict.result_chars,

        })

        # Stash the last verdict so it survives compaction and can be

        # surfaced in the state-anchor summary (item 8). The text

        # marker is light enough to embed in the anchor string without

        # needing a multi-modal message shape.

        self._last_vision_verdict_iter = iteration

        self._last_vision_verdict_progress = verdict.progress

        self._last_vision_verdict_note = (verdict.note or "").strip()

        # Surface the verdict to the user — short and unambiguous.

        prog_label = (

            "progress" if verdict.progress is True

            else ("no progress" if verdict.progress is False else "unclear")

        )

        self._record(AgentEvent(

            "info",

            f"[magenta]vision judge[/magenta] (iter {iteration}): "

            f"{prog_label} — {verdict.note or '(no note)'}"

        ))

        # Queue the "what's still missing" line for the next user turn

        # so the building model gets concrete visual feedback. Only when

        # it's actionable (non-empty, and not "nothing obvious").

        raw_note = (verdict.note or "").strip()

        note = self._clean_actionable_vision_note(raw_note)

        if raw_note and not note:

            self._trace({

                "kind": "vision_judge_coaching_suppressed",

                "iteration": iteration,

                "reason": "non_actionable_fragment",

                "note": raw_note[:160],

            })

        if note and note.lower().strip(".") != "nothing obvious":

            prefix = (

                "VISUAL JUDGE (looked at the screenshot of your last "

                "iteration): "

            )

            # Visible-regression escalation: a "no progress" verdict

            # combined with a substantial pixel-delta against the prior

            # frame means this iter visibly CHANGED the canvas without

            # making it better. That's the regression signature the

            # screenshot-diff detector is for. Flag it explicitly so

            # the next iter's fix prompt is tuned for rollback rather

            # than further forward edits.

            regression = (

                verdict.progress is False

                and delta is not None

                and delta > 0.15

            )

            if regression:

                prefix += (

                    "REGRESSION SUSPECTED — this iter visibly changed "

                    f"the canvas (pixel delta {delta:.2f}) but the "

                    "result is NOT closer to the goal. Consider "

                    "rolling back the last patch and trying a smaller "

                    "change. "

                )

            elif verdict.progress is False:

                prefix += "this iteration did NOT visibly move toward the goal. "

            elif verdict.progress is True:

                prefix += "this iteration made progress, but "

            else:

                prefix += "(progress unclear). "

            self._pending_coaching.append(

                prefix + "Still visibly missing/wrong: " + note +

                " — address this on the next iter."

            )



    def _pointclick_grounding_applicable(self) -> bool:
        """True when this session is a point-and-click adventure."""
        try:
            from prompts_v1 import _detect_point_and_click_intent
            if _detect_point_and_click_intent(self._goal or ""):
                return True
        except Exception:
            pass
        recipe_id = getattr(self, "_active_visual_playtest_recipe_id", None)
        if recipe_id == "canvas-point-and-click":
            return True
        try:
            recipe, _ = self._memory.find_visual_playtest_for(goal=self._goal or "")
            if recipe and recipe.id == "canvas-point-and-click":
                return True
        except Exception:
            pass
        return False

    async def _run_pointclick_grounding_vlm(
        self, png_bytes: bytes, prompt: str,
    ) -> str:
        """Send one bg PNG + prompt to critic backend or local MLX VLM."""
        backend = self.get_backend("critic")
        if backend is not None:
            try:
                if await backend.is_vlm():
                    messages = [{
                        "role": "user",
                        "content": prompt,
                        "images": [png_bytes],
                    }]
                    result = await backend.stream_chat(
                        messages,
                        options={"temperature": 0.1, "num_ctx": 4096},
                        keep_alive=self._keep_alive_for_backend(backend),
                        stall_seconds=90.0,
                        overall_seconds=180.0,
                        max_retries=0,
                    )
                    return (result.text or "").strip()
            except Exception as exc:
                self._trace({
                    "kind": "pointclick_grounding_backend_error",
                    "err": str(exc)[:200],
                })
        if self._ensure_local_vlm_path():
            try:
                from vision_judge import run_local_vlm_prompt
                return await run_local_vlm_prompt(
                    prompt=prompt,
                    images=[png_bytes],
                    model_path=self._local_vlm_path,
                )
            except Exception as exc:
                self._trace({
                    "kind": "pointclick_grounding_local_vlm_error",
                    "err": str(exc)[:200],
                })
        return ""

    async def _maybe_run_pointclick_vlm_grounding(
        self,
        produced: dict[str, Any],
        *,
        plan_text: str = "",
    ) -> None:
        """After bg_* generation, ask VLM where planned objects landed."""
        if not getattr(self, "_use_vlm_critique", False):
            return
        if not self._pointclick_grounding_applicable():
            return
        bg_paths = {
            str(k): v for k, v in produced.items()
            if str(k).lower().startswith("bg_")
        }
        if not bg_paths:
            return
        scene_map = parse_pointclick_scene_assets(
            plan_text, list(produced.keys()),
        )
        if not scene_map:
            # Fall back: ask VLM to locate generic adventure objects.
            for bg in bg_paths:
                scene_map[bg] = ["door", "npc", "item"]
        groundings: dict[str, dict[str, dict[str, Any]]] = {}
        for bg_name, obj_names in scene_map.items():
            path = bg_paths.get(bg_name)
            if path is None:
                continue
            try:
                png_bytes = path.read_bytes()
            except Exception:
                continue
            prompt = build_pointclick_grounding_prompt(bg_name, obj_names)
            raw = await self._run_pointclick_grounding_vlm(png_bytes, prompt)
            parsed = parse_pointclick_grounding_response(raw)
            if parsed:
                groundings[bg_name] = parsed
            self._trace({
                "kind": "pointclick_grounding_bg",
                "bg": bg_name,
                "objects": obj_names,
                "parsed": list(parsed.keys()),
                "raw_preview": raw[:240],
            })
        if not groundings:
            return
        if not hasattr(self, "_pointclick_grounding"):
            self._pointclick_grounding = {}
        self._pointclick_grounding.update(groundings)
        block = format_pointclick_grounding_block(groundings)
        self._pointclick_grounding_block = block
        coaching = (
            "[VLM-GROUNDING] Background object locations from generated "
            "bg_* PNGs:\n" + block
        )
        self._pending_coaching.append(coaching)
        self._trace({
            "kind": "pointclick_grounding_queued",
            "scenes": list(groundings.keys()),
        })

    async def _verify_pointclick_hotspots_vs_grounding(
        self, *, iteration: int,
    ) -> None:
        """Compare declared hotspot centers to VLM-grounded bg locations."""
        grounding = getattr(self, "_pointclick_grounding", None) or {}
        if not grounding or self.browser is None:
            return
        data = await self.browser._safe_eval(
            """
            (() => {
              const c = document.querySelector('canvas');
              const w = c ? (c.width || 800) : 800;
              const h = c ? (c.height || 600) : 600;
              const s = window.state || window.gameState || {};
              const scenes = s.scenes || s.SCENES || {};
              const sid = s.scene ?? s.currentScene ?? s.location;
              let sc = scenes[sid];
              if (!sc && typeof sid === 'number' && Array.isArray(scenes)) {
                sc = scenes[sid];
              }
              if (!sc && typeof scenes === 'object') {
                const keys = Object.keys(scenes);
                sc = keys.length ? scenes[keys[0]] : null;
              }
              const bg = (sc && sc.bg) || '';
              const hs = ((sc && sc.hotspots) || []).map(hot => ({
                id: (hot.id || hot.name || '').toLowerCase(),
                cx: hot.x + (hot.w || 0) / 2,
                cy: hot.y + (hot.h || 0) / 2,
                art: hot.art || '',
              }));
              return { canvasW: w, canvasH: h, bg, hotspots: hs };
            })()
            """
        )
        if not isinstance(data, dict):
            return
        bg_key = str(data.get("bg") or "")
        bg_ground = grounding.get(bg_key) or grounding.get(f"bg_{bg_key}")
        if not bg_ground:
            for gk in grounding:
                if gk.endswith(bg_key) or bg_key.endswith(gk.replace("bg_", "")):
                    bg_ground = grounding[gk]
                    bg_key = gk
                    break
        if not bg_ground:
            return
        cw = float(data.get("canvasW") or 800)
        ch = float(data.get("canvasH") or 600)
        mismatches: list[str] = []
        for hot in data.get("hotspots") or []:
            if not isinstance(hot, dict):
                continue
            hid = str(hot.get("id") or "").lower()
            if not hid:
                continue
            # Sprite-composition hotspots with art: draw rect IS the object.
            if hot.get("art"):
                continue
            ginfo = bg_ground.get(hid)
            if not ginfo or ginfo.get("absent"):
                continue
            cx = float(hot.get("cx") or 0)
            cy = float(hot.get("cy") or 0)
            declared_cell = normalized_to_grid_cell(cx / cw, cy / ch)
            grounded_cell = str(ginfo.get("cell") or "")
            dist = grid_cell_distance(declared_cell, grounded_cell)
            if dist > 1:
                gnx = ginfo.get("nx", 0.5)
                gny = ginfo.get("ny", 0.5)
                mismatches.append(
                    f"{hid}: code center ({cx:.0f},{cy:.0f}) is "
                    f"{declared_cell} but VLM saw it at {grounded_cell} "
                    f"~({float(gnx):.2f},{float(gny):.2f}) in {bg_key}"
                )
        if not mismatches:
            return
        note = (
            "[VLM-GROUNDING] Hotspot rects do not match where objects "
            "appear in the background PNG. Move each hotspot to the "
            "grounded location (or draw the object as a separate sprite "
            "at the hotspot rect):\n- "
            + "\n- ".join(mismatches[:6])
        )
        fp = self._critic_note_fingerprint(note)
        if fp in getattr(self, "_recent_critic_note_fingerprints", []):
            return
        self._pending_coaching.append(note)
        self._recent_critic_note_fingerprints.append(fp)
        self._trace({
            "kind": "pointclick_grounding_hotspot_mismatch",
            "iteration": iteration,
            "mismatches": mismatches[:6],
        })


