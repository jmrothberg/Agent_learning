"""Backend abstraction — Ollama and MLX as peer LLM hosts.

Two implementations share one streaming contract so the agent loop, TUI,
and CLI never have to know which daemon they are talking to:

  * `OllamaBackend`  — thin wrapper around `ollama.AsyncClient` that
    delegates to the existing watchdog/retry helpers in `ollama_io.py`.

  * `MLXBackend`     — loads the MLX model in-process and streams via
    `mlx_lm.stream_generate` directly. Default for the TUI (reliable,
    no HTTP). The model is held in a class-level cache so subsequent
    requests reuse the loaded weights.

  * `MLXServerBackend` — talks to a running `mlx_lm.server` (or any
    OpenAI-compatible MLX server) over HTTP. Enabled when `MLX_SERVER_URL`
    or `MLX_HOST` is set, or when `LLM_BACKEND=mlx-server`. Use this
    for parallel batch testing: N agent clients → one server with
    continuous batching, one model copy in VRAM.

`detect_backend()` picks an LLM daemon at session start. The rule:

  1. Honor `LLM_BACKEND=ollama|mlx|auto` when set (CLI `--backend` counts too).
  2. On macOS (`darwin`), if neither env nor argument picks a backend,
     default to **MLX** (Apple GPU). Linux and others default to `auto`.
  3. With preference `auto`: probe both; if MLX_MODEL is set or a single
     local MLX model is discoverable → MLX. Otherwise check Ollama.
  4. With preference `mlx` or `ollama`: force that daemon or raise.

For MLX, "which model" comes from:
  1. `MLX_MODEL` env var (explicit path or HF id)
  2. Whatever oMLX already has **loaded** (live `/v1/models/status` — not
     merely discovered/unloaded; TUI can type a goal without `/load`)
  3. The first local MLX folder under `~/MLX_Models/`
  4. Otherwise: raise — there's nothing to load.
  glm5_next / deepseek_v4 / deepseek_v41 / qwen4_exp always talk to oMLX,
  never in-process mlx_lm.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Awaitable, Callable, Iterable, Literal

import ollama

import fast_qwen
from ollama_io import (
    Candidate,
    DeliberationDetector,
    DiagnoseBloatDetector,
    RepetitionDetector,
    _assistant_prefill_text,
    StreamResult,
    _should_grace_inline_data_bloat,
    stream_chat_with_retry,
)


# Tags that are clearly NOT chat models. Same list as chat.py used to
# carry — kept here so detection can filter ps results consistently
# across drivers.
_NON_CHAT_TAG_FRAGMENTS: tuple[str, ...] = (
    "z-image", "stable-diffusion", "sdxl", "flux",
    "embed", "embedding", "minilm", "bge-", "rerank",
    "whisper", "tts-", "voxcpm", "speech-", "voice-",
)


def _is_chat_capable_tag(name: str) -> bool:
    n = (name or "").lower()
    return not any(frag in n for frag in _NON_CHAT_TAG_FRAGMENTS)


# Vision-Language Model (VLM) name patterns (Item 4 in chat.py /list).
# A VLM can accept image input alongside text — Claude / GPT can do this
# via API, and several open-weight model families ship VLM variants
# (Qwen-VL, LLaVA, DeepSeek-VL, MiniCPM-V, Pixtral, etc.).
#
# Why this matters: the agent's VLM-critique path (chat.py /vlm,
# agent.use_vlm_critique) sends the latest game screenshot to the model
# so it can SEE the rendered output and adjust on visual evidence
# (e.g. "the player sprite isn't visible because Mario was drawn off-
# canvas"). For text-only models that path is a no-op — they can't read
# images. Showing the modality in /list lets the user pick the right
# tool for the job: text-only model for a small/fast iter, VLM when a
# visual bug needs eyes.
#
# We classify by NAME (substring match, case-insensitive) — not by
# probing the model with a test image, which would be expensive. The
# agent still does a real probe via `_detect_vlm` at session start;
# this name-based classifier is purely for the /list UI and may miss
# variants we haven't catalogued. When the name doesn't match either
# bucket we return "text" (the safe default — most models are
# text-only and the runtime probe will detect the rare VLM that
# slipped through the catalog).
#
# Adding a new VLM family: drop one or more substring patterns into
# `_VLM_NAME_SUBSTRINGS`. Be specific enough that ordinary text-only
# coding models don't accidentally match — e.g. don't add bare "vision"
# without a unique surrounding token.

# Substrings that, when present in the model NAME, indicate VLM.
# Cross-checked against the model families shipped on HuggingFace as
# of 2026-Q2. Patterns are matched case-insensitive against the full
# tag (Ollama) or path basename (MLX).
_VLM_NAME_SUBSTRINGS: tuple[str, ...] = (
    # Alibaba Qwen family
    "qwen-vl", "qwen2-vl", "qwen2.5-vl", "qwen3-vl", "qwen3.6-vl",
    "qwen-omni", "qwen2.5-omni", "qwen3-omni",
    # 2026-05-15 user correction: Qwen3.6 unified vision into the
    # base 27B (and 7B etc.), dropping the "-VL" suffix that earlier
    # Qwen families used. The base `Qwen3.6-27B` from Alibaba ships
    # as a VLM out of the box — see HF model card for
    # mlx-community/Qwen3.6-27B-bf16 (pipeline_tag: image-text-to-text,
    # library: mlx-vlm). Match the family prefix so any quant
    # (-bf16, -mxfp8, -8bit, etc.) is correctly labeled. Earlier Qwen3
    # (without ".6"/".8") was NOT unified — keep that prefix OUT of this
    # list so plain Qwen3-30B etc. stay labeled text-only.
    "qwen3.6-27b", "qwen3.6-7b", "qwen3.6-72b", "qwen3.6-235b",
    "qwen3.6:27b", "qwen3.6:7b", "qwen3.6:72b", "qwen3.6:235b",
    # 2026-08-15: Qwen3.8 keeps the same unified-vision packaging
    # (mlx-community/Qwen3.8-27B-mxfp8 is image-text-to-text via
    # mlx-vlm). Dense sizes only — do not add bare "qwen3.8" because
    # Qwen3.8-2.4T-A95B is text-only MoE.
    "qwen4-35b-a3b",
    "qwen3.8-vl",
    "qwen3.8-27b", "qwen3.8-8b", "qwen3.8-7b", "qwen3.8-6b", "qwen3.8-5b",
    "qwen3.8:27b", "qwen3.8:8b", "qwen3.8:7b", "qwen3.8:6b", "qwen3.8:5b",
    # 2026-08-29: Qwen3.8-Flash-Next is a qwen4_exp VLM. Name-classifying
    # it as text routes in-process MLX through mlx_lm, which raises
    # "Model type qwen4_exp not supported" (trace 20260829_135708).
    "qwen3.8-flash",
    "qwen3.8:flash",
    # 2026-09-04: GLM-5.3-Flash (`glm5_next`) is Glm5NextForConditionalGeneration
    # with vision_config glm5_next_vision. /list showed [text] because no
    # substring matched. Do NOT add bare "glm-5" — GLM-5.2 is text-only.
    "glm-5.3", "glm_5.3", "glm5.3", "glm5_next",
    "inkling-2-mini", "inkling2_loop",
    # Meta Muse Glimmer (2026-08) — multimodal agentic; mlx-vlm only
    # (model_type muse_glimmer). Without this tag, MLXBackend routes through
    # mlx_lm and fails with "Model type muse_glimmer not supported".
    "muse-glimmer", "muse_glimmer",
    # LLaVA family
    "llava", "bakllava",
    # DeepSeek vision. V4.1 Flash (including 1017) ships a vision
    # encoder (config vision_config, pipeline image-text-to-text).
    # Do not match bare "deepseek-v4" — the July V4-Flash folder is
    # text-only. "deepseek-v4.1" does not match "deepseek-v4-flash".
    "deepseek-vl",
    "deepseek-v4.1",
    "deepseek_v41",
    # OpenGVLab InternVL
    "internvl",
    # MiniCPM vision
    "minicpm-v", "minicpm-llama3-v",
    # Mistral / Pixtral
    "pixtral",
    # Google Gemma 3/4 (multimodal) — gemma3 + unified encoder-free gemma4
    "gemma3", "gemma-3", "gemma4", "gemma-4",
    # PaLI / SigLIP-based
    "pali", "paligemma",
    # CogVLM family
    "cogvlm", "cogagent",
    # Bunny (small VLM)
    "bunny-v",
    # Moondream
    "moondream",
    # HuggingFace M4 Idefics
    "idefics",
    # Florence-2
    "florence-2",
    # mPLUG-Owl
    "mplug-owl",
    # Microsoft Phi multimodal
    "phi-3-vision", "phi-3.5-vision", "phi-4-multimodal",
    # Cloud VLMs (Anthropic / OpenAI) — all current Claude / GPT-4o
    # / o-series models accept images via API. Match generously: any
    # gpt-4o*, gpt-5*, claude-*, claude-opus*, claude-sonnet* matches.
    "gpt-4o", "gpt-4.1", "gpt-5", "o1-", "o3-", "o4-",
    "claude-3", "claude-4", "claude-opus", "claude-sonnet", "claude-fable",
    "claude-haiku-3", "claude-haiku-4",
)


def _delta_thinking_text(delta: Any) -> str:
    """Hidden CoT from an OpenAI-style stream delta (dict or object).

    oMLX GLM-5.3 puts thinking in `reasoning_content` / `reasoning`.
    Those chunks never hit `content`, so the TUI showed 0 tokens while
    the model was talking to itself (BATTLEZO 20260904_095910).
    """
    if delta is None:
        return ""
    keys = ("reasoning_content", "reasoning")
    if isinstance(delta, dict):
        for key in keys:
            v = delta.get(key)
            if isinstance(v, str) and v:
                return v
        return ""
    for key in keys:
        v = getattr(delta, key, None)
        if isinstance(v, str) and v:
            return v
    return ""


class _CountedPiece(str):
    """Text delivered to existing callbacks, with cumulative vLLM usage attached."""

    def __new__(cls, text: str, completion_tokens: int):
        piece = super().__new__(cls, text)
        piece.completion_tokens = completion_tokens
        return piece


def _notify_thinking(on_token: Callable[[str], None] | None, piece: str) -> None:
    """Forward hidden-CoT chunks to `on_token.on_thinking` if the TUI bound one."""
    if not piece or on_token is None:
        return
    cb = getattr(on_token, "on_thinking", None)
    if cb is None:
        return
    try:
        cb(piece)
    except Exception:
        pass


def classify_model_modality(name: str | None) -> str:
    """Return "vlm" if the model NAME is a known Vision-Language Model
    pattern, else "text". Case-insensitive substring match.

    The classification is NAME-based only and may miss novel VLM
    families we haven't catalogued. Callers that need a definitive
    answer (e.g., the agent's runtime VLM-critique path) should
    additionally probe the live model — see `GameAgent._detect_vlm`.
    The /list TUI uses this name classifier to label rows with a
    `[VLM]` or `[text]` badge so the user can pick the right model
    without probing first.
    """
    if not name:
        return "text"
    low = name.lower()
    for sub in _VLM_NAME_SUBSTRINGS:
        if sub in low:
            return "vlm"
    return "text"


# Official Qwen3.8-27B chat_template.jinja (and mlx-community conversion):
#   reasoning_effort in {xhigh, medium, low} only. Native template default
#   is xhigh; harness default is medium (tag parser + plan turns — DK/SF
#   Aug 15 xhigh plans ran 15k–22k tokens before tags). There is NO "high"
#   — passing it raises in jinja. Aliases below never forward an illegal
#   value. Opt in to max: /thinking max or QWEN_REASONING_EFFORT=xhigh. Off:
#   /thinking off or QWEN_ENABLE_THINKING=0.
#
# GLM-5.3 chat_template.jinja:
#   legal reasoning_effort is {low, high}; anything else (including OMITTED)
#   becomes **max**. BATTLEZO 20260904_095910 omitted it → max CoT, 30 min,
#   0 visible tokens. Harness user-level "medium" maps to GLM high (the
#   middle rung). There is no GLM "medium".
_QWEN38_REASONING_EFFORTS = ("xhigh", "medium", "low")
_QWEN38_REASONING_ALIASES = {
    "high": "xhigh",  # not a legal template value; map to native default
    "max": "xhigh",
    "x-high": "xhigh",
}
_USER_THINK_LEVELS = ("off", "low", "medium", "high", "max")
_USER_THINK_ALIASES = {
    "med": "medium",
    "mid": "medium",
    "xhigh": "max",
    "x-high": "max",
    "maximum": "max",
    "ultra": "max",
    "none": "off",
    "minimal": "low",
}


def _thinking_family(model: str | None) -> str | None:
    """Which chat-template effort ladder this model uses, or None."""
    if not model:
        return None
    low = model.lower()
    if "qwen4-35b-a3b" in low:
        return "qwen4"
    if "qwen3.8" in low:
        return "qwen38"
    # GLM-5.3 only — not GLM-5.2 (text, no this template).
    if (
        "glm5_next" in low
        or "glm-5.3" in low
        or "glm_5.3" in low
        or "glm5.3" in low
    ):
        return "glm53"
    # DeepSeek-V4.1 only — native encoder accepts enable_thinking and
    # reasoning_effort in ("low", "high", "max"), defaulting to "high".
    if (
        "deepseek-v4.1" in low
        or "deepseek_v4.1" in low
        or "deepseek_v41" in low
        or "deepseek-v41" in low
    ):
        return "deepseek_v41"
    return None


def coding_sampling(model: str, *, thinking: bool = True) -> dict[str, float | int]:
    """Sampling defaults shared by the local coding agent and OpenCode relay.

    Use the DeepSeek release cards, the native MXFP4 card for Ergo,
    and the GLM-5.3 and Inkling generation configs. Qwen publishes two profiles.
    Unknown checkpoints keep the caller's existing policy.
    """
    if own := fast_qwen.sampling(model, thinking):
        return own  # tuned with its engine: less random text is guessed ahead better
    name = (model or "").lower().rstrip("/").rsplit("/", 1)[-1]
    family = _thinking_family(name)
    if name in ("ergo", "ergo-mlx-mxfp4") or name.startswith("amazon-ergo-"):
        return {"temperature": 1.0, "top_p": 0.99}
    if family == "deepseek_v41" and "flash" in name and ("1017" in name or "1214" in name):
        return {"temperature": 1.0, "top_p": 1.0}
    if family == "glm53":
        return {"temperature": 1.0, "top_p": 0.95}
    if name.startswith("inkling-2-mini"):
        return {"temperature": 1.0}
    if family in ("qwen38", "qwen4"):
        return {
            "temperature": 1.0 if thinking else 0.7,
            "top_p": 0.95 if thinking else 0.80,
            "top_k": 20, "min_p": 0.0,
            "presence_penalty": 0.0 if thinking else 1.5,
            "repetition_penalty": 1.0,
        }
    return {}


def requested_think_level() -> str:
    """User-facing level: off|low|medium|high|max. Default medium."""
    raw = (
        os.environ.get("REASONING_EFFORT")
        or os.environ.get("QWEN_REASONING_EFFORT")
        or "medium"
    ).strip().lower()
    raw = _USER_THINK_ALIASES.get(raw, raw)
    if raw not in _USER_THINK_LEVELS:
        return "medium"
    return raw


def map_think_level_for_model(model: str | None, level: str | None = None) -> str | None:
    """Native template token for /status, or None if this model has no knob."""
    family = _thinking_family(model)
    if family is None:
        return None
    lvl = (level or requested_think_level()).strip().lower()
    lvl = _USER_THINK_ALIASES.get(lvl, lvl)
    if lvl not in _USER_THINK_LEVELS:
        lvl = "medium"
    if family == "qwen4":
        return {"medium": "high", "max": "xhigh"}.get(lvl, lvl)
    if family == "qwen38":
        if lvl == "off":
            return "off"
        return {"low": "low", "medium": "medium", "high": "xhigh", "max": "xhigh"}[lvl]
    if family == "deepseek_v41":
        if lvl == "off":
            return "off"
        # V4.1 native ladder is low(50)/high(75)/max(100) (no "medium"; omitted
        # defaults to "high", which burned the 12k plan cap). Map harness
        # default "medium" to "low"; explicit high/max stay native.
        return {"low": "low", "medium": "low", "high": "high", "max": "max"}[lvl]
    # glm53
    if lvl == "off":
        return "low"  # template always opens <think>; low is the floor
    return {"low": "low", "medium": "high", "high": "high", "max": "max"}[lvl]


# Stage-aware effort (Sept 2026 /640png traces: 91-98% of completion tokens
# were hidden CoT; patch turns burned 60-105 s for <=67 visible tokens).
# Applies ONLY when no explicit effort env var is set (REASONING_EFFORT /
# QWEN_REASONING_EFFORT — the TUI `/thinking` command sets the former).
# "critic" (code/visual review sidecar) also runs low: it must finish
# while the coder streams, and its output is a short bullet list.
_QWEN38_STAGE_EFFORT_LOW = ("fix", "patch", "critic", "studio_direct")


def chat_template_thinking_kwargs(
    model: str | None, stage: str | None = None,
    *, thinking_closed_prefill: bool = False,
    disable_thinking: bool = False,
) -> dict[str, Any]:
    """apply_chat_template / oMLX kwargs for Qwen3.8, GLM-5.3, and DeepSeek-V4.1.

    User level (REASONING_EFFORT or QWEN_REASONING_EFFORT, default medium)
    is mapped to a legal native value per family (Qwen3.8 has no `high`;
    GLM-5.3 omitted = `max`; DeepSeek-V4.1 omitted = `high`). Must pass
    enable_thinking=True on the mlx_vlm path — that helper otherwise
    defaults thinking OFF. Other families return {}.

    `stage`: "plan" / "first_build" keep the user level (default medium);
    "fix" / "patch" / "critic" drop to low. An explicit env level wins for
    every stage. (Merged 2026-09-11: Studio /thinking family mapping +
    MacBook stage-aware effort.)

    `thinking_closed_prefill`: DOOM3DF3 20260911 — a trailing assistant
    prefill (`<patch>` / `<diagnose>`) makes oMLX close the think block
    (`partial: true`); the model emits 0 thinking tokens. Dropping
    medium→low still rewrote the system prompt and busted the 32k prefix
    cache (TTFT 41 s). When True, skip the stage→low demotion so the
    system prompt stays byte-identical to plan/first_build.
    """
    family = _thinking_family(model)
    if family is None:
        return {}
    enable_raw = os.environ.get("QWEN_ENABLE_THINKING", "1").strip().lower()
    level = requested_think_level()
    explicit_env = (
        os.environ.get("REASONING_EFFORT") is not None
        or os.environ.get("QWEN_REASONING_EFFORT") is not None
    )
    if (
        not explicit_env
        and (stage in _QWEN38_STAGE_EFFORT_LOW or (family == "qwen4" and stage == "plan"
                and sys.platform == "darwin" and os.getenv("AGENT_PORTABLE_MLX") == "1"))
        and not thinking_closed_prefill
    ):
        level = "low"
    off = (
        bool(disable_thinking)
        or enable_raw in ("0", "false", "no", "off")
        or level == "off"
    )
    if family == "qwen4":
        # COMMENT: Heretic llama-server on this 2x4090 box starts with
        # --reasoning off. Sending native high then 500s the Jinja template
        # (ASTEROID 20261225). Macs and the Ada vLLM FP8 server keep the
        # normal Qwen4 effort ladder.
        if heretic_forces_reasoning_off(model):
            return {"reasoning_effort": "off"}
        return {"reasoning_effort": "off" if off else map_think_level_for_model(model, level)}
    if family == "qwen38":
        if off:
            return {"enable_thinking": False}
        effort = map_think_level_for_model(model, level) or "medium"
        return {"enable_thinking": True, "reasoning_effort": effort}
    if family == "deepseek_v41":
        if off:
            return {"enable_thinking": False}
        effort = map_think_level_for_model(model, level) or "low"
        return {"enable_thinking": True, "reasoning_effort": effort}
    # GLM-5.3: always pass reasoning_effort so jinja does not default to max.
    native = map_think_level_for_model(model, "low" if off else level) or "high"
    return {"reasoning_effort": native}


def omlx_messages_close_think_prefill(
    messages: list[dict], model: str | None,
) -> list[dict]:
    """Mark a trailing assistant prefill as `partial` on the oMLX HTTP path.

    In-process MLX glues the prefill in `append_assistant_prefill`
    (DK 20260815_085321). oMLX applies the chat template server-side.
    Without `partial: true` the template renders the prefill as a
    *finished* assistant turn and then appends a fresh `<|assistant|><think>`
    generation prompt — so the model thinks again and re-emits the whole
    opener (DIGDUGDI 20260910_162103: reply began
    `<html_file>\\n<!DOCTYPE html>\\n<html_file>\\n<!DOCTYPE html>` and the
    prefill bought nothing). oMLX's `detect_and_strip_partial` turns
    `partial: true` into `continue_final_message=True`, so the prompt ends
    exactly at the prefill text with the think block already closed.

    Verified against both local templates (tokenizer-only render):
    GLM-5.3 and Qwen3.8 each emit an empty closed `<think></think>` before
    a trailing assistant message, so NO `</think>` prefix is needed — and
    prefixing one BREAKS GLM under continue_final_message (HF raises
    "final message does not appear in the chat" because the template
    splits `</think>` out of content) and doubles `</think>` on Qwen.
    Plan turns (last role=user) are unchanged — the model still thinks.
    """
    if not messages:
        return messages
    last = messages[-1]
    if not isinstance(last, dict) or last.get("role") != "assistant":
        return messages
    content = last.get("content")
    if not isinstance(content, str) or not content:
        return messages
    # Legacy callers may still pass a `</think>\n\n` prefix — strip it so
    # continue_final_message's substring check cannot fail on GLM.
    if content.lstrip().startswith("</think>"):
        content = content.lstrip()[len("</think>"):].lstrip("\n")
    out = list(messages)
    out[-1] = {**last, "content": content, "partial": True}
    return out


def apply_chat_template_safe(
    apply_fn, model: str | None, *args, _stage: str | None = None,
    _thinking_closed_prefill: bool = False,
    _disable_thinking: bool = False, **kwargs,
):
    """apply_chat_template with Qwen3.8 think kwargs; never fail the turn.

    Illegal effort (`high`) would jinja-raise. We only pass legal values,
    and if the tokenizer/template still TypeError/ValueError, retry with
    no extra kwargs instead of dropping to a naive prompt concat.
    `_stage` (harness turn stage) selects the reasoning effort; it is
    consumed here and never forwarded to `apply_fn`.
    """
    extra = chat_template_thinking_kwargs(
        model, stage=_stage,
        thinking_closed_prefill=_thinking_closed_prefill,
        disable_thinking=_disable_thinking,
    )
    if extra:
        try:
            return apply_fn(*args, **kwargs, **extra)
        except (TypeError, ValueError):
            pass
    return apply_fn(*args, **kwargs)


def append_assistant_prefill(prompt: str, prefill_content: str) -> str:
    """Glue Continue.dev assistant prefill onto a chat-template prompt.

    Qwen3.x thinking templates (including xhigh) leave an OPEN `<think>`
    when thinking is on. Appending `<html_file>` there puts the whole
    first-build inside the reasoning channel (DK 20260815_085321). Close
    think first so max/xhigh still emits parser-visible code.
    """
    if not prefill_content:
        return prompt
    stripped = prompt.rstrip()
    if prompt.endswith("<think>"):
        # Qwen4 leaves the tag bare and renders every past answer as `<think></think>` + text. The answers
        # were written after the line breaks added here, so none would match and each follow-up would read
        # the whole game again (FIVEFLO2 20261227: 13 s instead of 1.5). The history gets the same breaks.
        # The other way round, no breaks here, the model stops thinking aloud and repairs worse (0 of 4, before 4 of 4).
        stripped = prompt.replace("<think></think>", "<think>\n</think>\n\n")
    if stripped.endswith("<think>"):
        return stripped + "\n</think>\n\n" + prefill_content
    return prompt + prefill_content


# -----------------------------------------------------------------------------
# Public types.
# -----------------------------------------------------------------------------


@dataclass
class BackendInfo:
    """Resolved backend identity. What the TUI prints, what the agent uses."""

    name: Literal["ollama", "mlx", "vllm", "openai", "anthropic"]
    model: str
    source: str               # human-readable provenance ("loaded in ollama (/api/ps): 'qwen3.6:27b'")
    endpoint: str             # base URL — "http://127.0.0.1:11434" or "http://127.0.0.1:8080"
    context_length: int | None = None


@dataclass
class OllamaAutopinResult:
    """Outcome of best-effort per-GPU Ollama daemon setup for the TUI."""

    mode: Literal["off", "manual", "auto-pinned", "fallback"]
    message: str = ""
    endpoints: dict[int, str] | None = None


# Cloud-backend fallbacks — used when the Models API list is unreachable
# (offline, bad key, pytest). Live `/list` and short aliases (`fable`,
# `gpt`, `opus`) prefer GET /v1/models; see resolve_cloud_alias().
# API keys are read from env at request time — never from disk, never
# embedded in BackendInfo.
_OPENAI_DEFAULT_MODEL = "gpt-5.6"
_OPENAI_MINI_FALLBACK = "gpt-5-mini"
_ANTHROPIC_DEFAULT_MODEL = "claude-opus-5"
_ANTHROPIC_FABLE_FALLBACK = "claude-fable-5-1"
_ANTHROPIC_SONNET_FALLBACK = "claude-sonnet-4-6"
_ANTHROPIC_HAIKU_FALLBACK = "claude-haiku-4-5"
_OPENAI_MODELS: tuple[str, ...] = (_OPENAI_DEFAULT_MODEL,)
# Curated /list fallback — live inventory replaces these when the
# Models API answers.
_ANTHROPIC_MODELS: tuple[str, ...] = (
    _ANTHROPIC_FABLE_FALLBACK,
    _ANTHROPIC_DEFAULT_MODEL,
)


class Backend(ABC):
    """Common interface implemented by OllamaBackend, MLXBackend,
    OpenAIBackend, and AnthropicBackend."""

    info: BackendInfo

    @abstractmethod
    async def stream_chat(
        self,
        messages: list[dict],
        *,
        on_token: Callable[[str], None] | None = None,
        options: dict[str, Any] | None = None,
        keep_alive: float | str | None = None,
        stall_seconds: float = 600.0,
        overall_seconds: float = 1800.0,
        max_retries: int = 1,
        on_stall: Callable[[StreamResult, int], None] | None = None,
        on_progress: Callable[[str, int, int], None] | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> StreamResult:
        # `on_progress(stage, current, total)` is fired during the
        # pre-token phase when the backend exposes progress. Today only
        # MLX surfaces it (mlx_lm's prompt_progress_callback):
        #   stage="prompt_eval", current=N, total=M
        # Ollama ignores the parameter — its API doesn't expose
        # prompt-processing progress mid-stream.
        #
        # `cancel_event` (asyncio.Event) lets the caller request a
        # mid-stream stop — set by the TUI when the user hits Ctrl-D so
        # the agent doesn't have to wait until the current iter finishes.
        # MLXBackend polls it between tokens. OllamaBackend currently
        # accepts but does not act on it (the ollama Python client has
        # its own retry/stall flow); a cancel still works by cancelling
        # the consuming asyncio task.
        ...

    @abstractmethod
    async def is_vlm(self) -> bool:
        ...

    async def best_of_n(
        self,
        messages: list[dict],
        *,
        n: int = 3,
        temperatures: Iterable[float] | None = None,
        options: dict[str, Any] | None = None,
        keep_alive: float | str | None = None,
        stall_seconds: float = 600.0,
        overall_seconds: float = 1800.0,
        scorer: Callable[[str], Awaitable[tuple[float, dict]]],
        on_progress: Callable[[int, str], None] | None = None,
        early_exit_score: float = 1.0,
        cancel_event: asyncio.Event | None = None,
    ) -> tuple[Candidate, list[Candidate]]:
        """Sequential best-of-N with early exit. Backend-agnostic.

        Local LLMs serialize generation at the daemon (Ollama) or the
        single-model-per-process (MLX), so parallel sampling never
        helps — it just queues the second candidate behind the first
        and trips the stall watchdog. Sequential with early exit is
        the right shape on both backends.
        """
        if temperatures is None:
            temperatures = [0.2, 0.6, 0.9][:n]
        temps = list(temperatures)
        if len(temps) < n:
            temps += [temps[-1]] * (n - len(temps))

        base_options = dict(options or {})
        cands: list[Candidate] = []
        for i, t in enumerate(temps):
            opts = dict(base_options)
            opts["temperature"] = t
            if on_progress is not None:
                on_progress(i, f"start (T={t})")
            if cancel_event is not None and cancel_event.is_set():
                break
            result = await self.stream_chat(
                messages,
                on_token=None,
                options=opts,
                keep_alive=keep_alive,
                stall_seconds=stall_seconds,
                overall_seconds=overall_seconds,
                max_retries=0,
                cancel_event=cancel_event,
            )
            if on_progress is not None:
                tag = "stalled" if result.stalled else f"{result.tokens} tok in {result.duration_s:.1f}s"
                on_progress(i, f"generated ({tag})")
            try:
                score, extra = await scorer(result.text)
            except Exception as e:
                score, extra = -1.0, {"scorer_error": str(e)}
            if on_progress is not None:
                on_progress(i, f"scored {score:+.2f}")
            cands.append(Candidate(
                text=result.text,
                score=score,
                extra=extra,
                tokens=result.tokens,
                duration_s=result.duration_s,
                stalled=result.stalled,
            ))
            if score >= early_exit_score:
                if on_progress is not None:
                    on_progress(i, f"early-exit at {score:+.2f}")
                break
        cands.sort(key=lambda c: (c.score, -c.duration_s), reverse=True)
        return cands[0], cands

    async def warm_prefix(
        self,
        messages: list[dict],
        *,
        options: dict[str, Any] | None = None,
        keep_alive: float | str | None = None,
        timeout_s: float = 120.0,
    ) -> dict[str, Any]:
        """Pre-fill this backend's KV cache for `messages` without
        producing meaningful output.

        Used to hide cross-slot prompt-reprefill cost: when role A
        streams on slot A and then control hands off to role B on slot
        B, slot B has never seen this conversation and pays the full
        prefill on its first request. The 2026-05-22 chess trace had
        slot 1 (coder) idle for 58 s during architect + asset/sound gen,
        then iter 1 spent its own prefill time on tokens slot 3
        (architect) had already processed. Firing this method during
        that idle window means slot 1's KV is hot before iter 1's
        stream starts.

        Default implementation: stream_chat with 1-token cap, output
        discarded. Ollama caches the prompt KV across requests by
        prefix-match; a subsequent stream_chat with the SAME messages
        reuses the cached KV. Subclasses can override for backends that
        expose a cheaper prompt-only path.

        Returns a dict with `ok`, `elapsed_s`, optional `tokens`,
        `error`. Never raises — the caller treats warm as advisory.
        """
        import time as _time
        opts = dict(options or {})
        # Two common knobs; backends pick whichever they honor.
        opts.setdefault("num_predict", 1)
        opts.setdefault("max_tokens", 1)
        opts.setdefault("temperature", 0.0)
        started_at = _time.monotonic()
        try:
            result = await asyncio.wait_for(
                self.stream_chat(
                    messages,
                    on_token=None,
                    options=opts,
                    keep_alive=keep_alive,
                    stall_seconds=timeout_s,
                    overall_seconds=timeout_s,
                    max_retries=0,
                ),
                timeout=timeout_s,
            )
            return {
                "ok": True,
                "elapsed_s": round(_time.monotonic() - started_at, 2),
                "tokens": getattr(result, "tokens", None),
                "stalled": getattr(result, "stalled", False),
            }
        except asyncio.TimeoutError:
            return {
                "ok": False,
                "elapsed_s": round(_time.monotonic() - started_at, 2),
                "error": "timeout",
            }
        except Exception as e:
            return {
                "ok": False,
                "elapsed_s": round(_time.monotonic() - started_at, 2),
                "error": str(e)[:200],
            }

    async def close(self) -> None:
        """Best-effort cleanup of any underlying connection pools."""
        return None


# -----------------------------------------------------------------------------
# Ollama implementation.
# -----------------------------------------------------------------------------


class OllamaBackend(Backend):
    """Wraps `ollama.AsyncClient` so the existing Ollama code path stays intact."""

    def __init__(self, info: BackendInfo) -> None:
        self.info = info
        # `ollama.AsyncClient` reads OLLAMA_HOST internally. We pass `host`
        # explicitly only when info.endpoint differs from the default so we
        # don't override the user's env in unexpected ways.
        if info.endpoint and info.endpoint not in ("http://127.0.0.1:11434", "http://localhost:11434"):
            self._client = ollama.AsyncClient(host=info.endpoint)
        else:
            self._client = ollama.AsyncClient()

    async def stream_chat(
        self,
        messages: list[dict],
        *,
        on_token: Callable[[str], None] | None = None,
        options: dict[str, Any] | None = None,
        keep_alive: float | str | None = None,
        stall_seconds: float = 600.0,
        overall_seconds: float = 1800.0,
        max_retries: int = 1,
        on_stall: Callable[[StreamResult, int], None] | None = None,
        on_progress: Callable[[str, int, int], None] | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> StreamResult:
        # `on_progress` and `cancel_event` are accepted for API symmetry
        # with MLXBackend. Ollama's /api/chat doesn't expose prompt-eval
        # progress mid-stream; cancellation here propagates through
        # task.cancel() — the ollama AsyncClient closes its socket and
        # the call unwinds.
        # Harness-internal `_stage` (agent_stream plan cap / effort) must
        # not reach Ollama's options; Ollama spells the output cap
        # `num_predict`, so translate `max_tokens` when the caller set one.
        if options and ("_stage" in options or "max_tokens" in options):
            options = {k: v for k, v in options.items() if not k.startswith("_")}
            if "max_tokens" in options:
                options.setdefault("num_predict", int(options.pop("max_tokens")))
        return await stream_chat_with_retry(
            self._client,
            self.info.model,
            messages,
            on_token=on_token,
            options=options,
            keep_alive=keep_alive,
            stall_seconds=stall_seconds,
            overall_seconds=overall_seconds,
            max_retries=max_retries,
            on_stall=on_stall,
        )

    async def is_vlm(self) -> bool:
        try:
            info = await self._client.show(model=self.info.model)
        except Exception:
            return False
        caps = getattr(info, "capabilities", None) or []
        return any(str(c).lower() == "vision" for c in caps)


# -----------------------------------------------------------------------------
# MLX implementation.
# -----------------------------------------------------------------------------


# --- In-process MLX cross-turn KV prompt cache (Sept 2026) ------------------
# Before this, `stream_generate` ran with no `prompt_cache`, so every turn
# re-prefilled the whole conversation (60-120 s on 24-35k-token prompts).
# The agent loop is append-only most of the time (system + history stay
# byte-identical; only the newest user turn changes), so we keep the KV
# cache from the previous turn and only prefill the divergent suffix.
# MLX_PROMPT_CACHE=0 disables. Minimum shared prefix worth reusing:
_MLX_PROMPT_CACHE_MIN_REUSE_TOKENS = 64


def mlx_prompt_cache_enabled() -> bool:
    raw = (os.environ.get("MLX_PROMPT_CACHE") or "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def current_mlx_adapter() -> str:
    """LoRA directory from MLX_ADAPTER. Empty means the base VLM, no adapter.

    The base folder (vision tower included) stays the MLX_MODEL path.
    Adapters are language-only and are shown in the TUI when this is set.
    """
    return (os.environ.get("MLX_ADAPTER") or "").strip()


_LORA_STAMP = re.compile(r"\d{8}T\d{6}Z")


def lora_snapshot_dirs(root: str | os.PathLike | None = None, project: str | None = None):
    """Training snapshots, oldest dated folder first.

    Returns (dirs, latest). `latest` is the newest YYYYMMDDTHHMMSSZ
    checkpoint. Named leftovers such as long-prompt-smoke stay in the
    list so they can be picked by number, and they are not `latest`.

    MULTI-LORA: with no `root`, every project under ~/HTML Training and
    ~/MLX_Models that has snapshots/ is listed (e.g. html_game_sft).
    HTML Training wins when the same project name is in both. `project`
    keeps only that one. Order is per project; `latest` is the newest
    dated checkpoint across the listed projects.
    """
    from pathlib import Path

    if root is None:
        folders = []
        seen: set[str] = set()
        for models in (Path.home() / "HTML Training", Path.home() / "MLX_Models"):
            if not models.is_dir():
                continue
            for p in sorted(models.iterdir()):
                if p.name in seen or not (p / "snapshots").is_dir():
                    continue
                seen.add(p.name)
                folders.append(p / "snapshots")
        if project:
            folders = [f for f in folders if f.parent.name == project]
    else:
        folders = [Path(root)]
    ordered: list = []
    all_stamps: list = []
    for folder in folders:
        if not folder.is_dir():
            continue
        snaps = [
            p for p in folder.iterdir()
            if p.is_dir() and (p / "adapters.safetensors").is_file()
        ]
        stamps = sorted((p for p in snaps if _LORA_STAMP.fullmatch(p.name)), key=lambda p: p.name)
        stamp_ids = {p.name for p in stamps}
        others = sorted((p for p in snaps if p.name not in stamp_ids), key=lambda p: p.name)
        ordered += stamps + others
        all_stamps += stamps
    if all_stamps:
        latest = max(all_stamps, key=lambda p: p.name)
    else:
        latest = ordered[-1] if ordered else None
    return ordered, latest


def lora_label(path) -> str:
    """MULTI-LORA: '<project>/<stamp>' so snapshots from two LoRAs are not confused."""
    from pathlib import Path

    p = Path(path)
    return f"{p.parent.parent.name}/{p.name}"


def lora_base_model(path) -> str:
    """MLX_MODEL line from the snapshot READY file (the base it was trained on), or ''."""
    from pathlib import Path

    ready = Path(path) / "READY"
    try:
        for line in ready.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("MLX_MODEL="):
                return line.split("=", 1)[1].strip()
    except OSError:
        pass
    return ""


def vlm_load_is_current(
    loaded_path: str | None,
    loaded_adapter: str | None,
    model_path: str,
    adapter: str | None,
) -> bool:
    """True when the cached VLM is this base and this LoRA.

    Empty adapter means base only. A different LoRA must not reuse the cache,
    and the vision weights still come from model_path either way.
    """
    return loaded_path == model_path and (loaded_adapter or "") == (adapter or "")


def plan_prompt_cache_reuse(
    cached_tokens: list[int] | None,
    new_tokens: list[int],
    *,
    trimmable: bool,
    min_reuse: int = _MLX_PROMPT_CACHE_MIN_REUSE_TOKENS,
) -> tuple[int, int]:
    """Decide how much of the previous turn's KV cache to keep.

    Returns ``(reuse, trim)``:
      * ``reuse`` — number of leading tokens of ``new_tokens`` already in
        the cache (0 → start from an empty cache).
      * ``trim``  — number of trailing cache entries to drop first
        (cache held ``len(cached_tokens)`` tokens; only ``reuse`` match).

    Rules (pure, unit-tested — no Metal):
      * Common prefix shorter than ``min_reuse`` → (0, 0): not worth it.
      * At least ONE new token must be fed to the model, so a prompt that
        equals the cached sequence exactly reuses ``len(new)-1``.
      * A non-trimmable cache (rotating / hybrid layers) can only be
        reused when nothing needs trimming (pure append); otherwise reset.
    """
    if not cached_tokens or not new_tokens:
        return 0, 0
    n = min(len(cached_tokens), len(new_tokens))
    k = 0
    while k < n and cached_tokens[k] == new_tokens[k]:
        k += 1
    if k >= len(new_tokens):
        k = len(new_tokens) - 1
    if k < min_reuse:
        return 0, 0
    trim = len(cached_tokens) - k
    if trim and not trimmable:
        return 0, 0
    return k, trim


def _usage_cached_prompt_tokens(usage: Any) -> int | None:
    """Pull the prefix-cache hit count out of an OpenAI-style `usage` dict.

    Accepts both the standard `prompt_tokens_details.cached_tokens` and a
    flat `cached_tokens` / `prompt_cache_hit_tokens` (DeepSeek-style).
    """
    if not isinstance(usage, dict):
        return None
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict) and isinstance(details.get("cached_tokens"), int):
        return int(details["cached_tokens"])
    for key in ("cached_tokens", "prompt_cache_hit_tokens"):
        if isinstance(usage.get(key), int):
            return int(usage[key])
    return None


def omlx_hot_cache_status(endpoint: str | None) -> str | None:
    """Read the local oMLX settings file and report its KV hot-cache size.

    Returns ``"off"`` when `cache.hot_cache_max_size` is 0 (prefix reuse
    disabled — every turn re-prefills), the configured size string when
    set, or ``None`` when unknown (remote endpoint, no file, unreadable).
    Only consulted for loopback endpoints: the settings file describes the
    oMLX on THIS machine.
    """
    try:
        if not endpoint or not endpoint_is_omlx(endpoint):
            return None
        from urllib.parse import urlparse
        host = (urlparse(endpoint).hostname or "").lower()
        if host not in ("127.0.0.1", "localhost", "::1", "0.0.0.0"):
            return None
        path = os.path.expanduser("~/.omlx/settings.json")
        if not os.path.isfile(path):
            return None
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        cache_cfg = data.get("cache") if isinstance(data, dict) else None
        if not isinstance(cache_cfg, dict):
            return None
        size = cache_cfg.get("hot_cache_max_size")
        if size is None:
            return None
        text = str(size).strip()
        if text in ("0", "0B", "0GB", "0MB"):
            return "off"
        return text
    except Exception:
        return None


def omlx_prefix_cache_diagnostics(endpoint: str | None) -> dict[str, Any]:
    """Extra prefix-cache fields for `prefix_cache_status` (Phase 1 hygiene).

    Returns a dict that may include:
      - max_context_window (int from ~/.omlx/settings.json sampling)
      - cache_efficiency (float from live /api/status)
      - total_cached_tokens (int from /api/status)
    Empty dict when unavailable. Loopback-only for the settings file;
    /api/status is fetched from the given endpoint when reachable.
    """
    out: dict[str, Any] = {}
    try:
        if endpoint and endpoint_is_omlx(endpoint):
            from urllib.parse import urlparse
            host = (urlparse(endpoint).hostname or "").lower()
            if host in ("127.0.0.1", "localhost", "::1", "0.0.0.0"):
                path = os.path.expanduser("~/.omlx/settings.json")
                if os.path.isfile(path):
                    with open(path, encoding="utf-8") as fh:
                        data = json.load(fh)
                    sampling = data.get("sampling") if isinstance(data, dict) else None
                    if isinstance(sampling, dict):
                        ctx = sampling.get("max_context_window")
                        if isinstance(ctx, int) and ctx > 0:
                            out["max_context_window"] = ctx
                        elif isinstance(ctx, str) and ctx.strip().isdigit():
                            out["max_context_window"] = int(ctx.strip())
    except Exception:
        pass
    try:
        if endpoint and endpoint_is_omlx(endpoint):
            import urllib.request
            url = endpoint.rstrip("/") + "/api/status"
            with urllib.request.urlopen(url, timeout=1.5) as resp:
                body = json.loads(resp.read().decode("utf-8", errors="replace"))
            if isinstance(body, dict):
                if "cache_efficiency" in body:
                    out["cache_efficiency"] = body["cache_efficiency"]
                if "total_cached_tokens" in body:
                    out["total_cached_tokens"] = body["total_cached_tokens"]
    except Exception:
        pass
    return out


# MLX request fields we forward when present in the agent's `options` dict.
# Anything else (including `num_ctx`) is silently dropped — MLX uses the
# model's native context, no equivalent knob.
_MLX_OPTION_KEYS: tuple[str, ...] = (
    "temperature", "top_p", "top_k", "min_p",
    "seed", "max_tokens",
    "presence_penalty", "repetition_penalty",
)

# BATTLEZO 20260904_095910: first-token watchdog for MLXServerBackend when
# the model is already resident (see _stream_once). min() with stall_seconds.
_MLX_SERVER_FIRST_TOKEN_WATCHDOG_S = 300.0

# SSE keepalive / prompt-eval progress inside mlx_lm.server streams.
_MLX_PROGRESS_RE = re.compile(
    r"(?:keepalive|Prompt processing progress)[:\s]+(\d+)\s*/\s*(\d+)",
    re.IGNORECASE,
)

# DeepSeek-V4 Flash needs an even smaller prefill chunk than Pro
# because its Indexer attention path materializes O(L^2 * k) Metal
# buffers per chunk and crashes mid-stream at chunk_size > 512
# (observed 2026-05-15 DK trace: 11K-token generation crashed after
# a 12K-prompt prefill at chunk_size 1024). General default stays at
# 1024 for everything else; Flash auto-downshifts via
# `_resolve_prefill_step_size`. Env MLX_PREFILL_STEP_SIZE always wins.
# (The earlier `scripts/mlx_v4_server.sh` wrapper that passed this
# flag to the separate HTTP server has been removed — MLX runs
# in-process now, so the flag is applied here directly.)
_MLX_PREFILL_STEP_SIZE_DEFAULT = 1024
_MLX_PREFILL_STEP_SIZE_FLASH = 512


def _resolve_prefill_step_size(model_path: str) -> int:
    """Pick the prefill chunk size for `model_path`.

    Env override (`MLX_PREFILL_STEP_SIZE`) wins. Otherwise, model
    names containing 'flash' (case-insensitive) get 512 — empirically
    required for DeepSeek-V4 Flash; safe for any other model that
    happens to share the substring. Everything else gets 1024.
    """
    env_val = (os.environ.get("MLX_PREFILL_STEP_SIZE") or "").strip()
    if env_val.isdigit() and int(env_val) > 0:
        return int(env_val)
    if "flash" in (model_path or "").lower():
        return _MLX_PREFILL_STEP_SIZE_FLASH
    return _MLX_PREFILL_STEP_SIZE_DEFAULT


def _mark_open_fds_noninheritable() -> None:
    """Stop Playwright/oMLX pipes from being passed into mlx load forks.

    After Chromium is up, mlx_lm/mlx_vlm.load (huggingface/safetensors)
    forks and `_posixsubprocess.fork_exec` raises
    `ValueError: bad value(s) in fds_to_keep` (BATTLEZ2/4/5/6 20260904 —
    Qwen3.8/3.6 died at 0 tokens once GLM work started Playwright first).
    Same trap as `assets.preload()` in chat.py main().
    """
    fd_dir = "/dev/fd" if os.path.isdir("/dev/fd") else "/proc/self/fd"
    try:
        names = os.listdir(fd_dir)
    except OSError:
        return
    for name in names:
        try:
            fd = int(name)
        except ValueError:
            continue
        if fd < 3:
            continue
        try:
            os.set_inheritable(fd, False)
        except OSError:
            pass


_SPAWNV_PASSFDS_PATCHED = False


def _install_spawnv_passfds_filter() -> None:
    """Drop closed FDs from multiprocessing spawn (Playwright leftovers).

    `subprocess.Popen(close_fds=False)` is not enough: huggingface/tokenizers
    use `multiprocessing.util.spawnv_passfds`, which still calls
    `_posixsubprocess.fork_exec` and raises fds_to_keep (BATTLEZ8/9 20260904).
    Filtering invalid fds is safe for Playwright's own spawns. GLM/oMLX HTTP
    never hits this.
    """
    global _SPAWNV_PASSFDS_PATCHED
    if _SPAWNV_PASSFDS_PATCHED:
        return
    try:
        import multiprocessing.util as mp_util
    except Exception:
        return
    orig = getattr(mp_util, "spawnv_passfds", None)
    if orig is None:
        return

    def _filtered(path, args, passfds):
        cleaned = []
        for fd in passfds:
            try:
                os.fstat(int(fd))
            except (OSError, TypeError, ValueError):
                continue
            cleaned.append(fd)
        return orig(path, args, cleaned)

    mp_util.spawnv_passfds = _filtered
    _SPAWNV_PASSFDS_PATCHED = True


@contextmanager
def _mlx_subprocess_fork_guard():
    """Let in-process mlx load spawn while Playwright pipes are already open.

    `close_fds=True` (Python default) walks the fd table and raises
    `ValueError: bad value(s) in fds_to_keep` when Chromium has dangling
    pipes. BATTLEZ7 20260904: Qwen3.8 died in 0.79s at planning because
    the GLM session had already started the browser; set_inheritable
    alone was not enough. GLM/oMLX HTTP never enters this guard.
    """
    _install_spawnv_passfds_filter()
    _mark_open_fds_noninheritable()
    orig = subprocess.Popen

    def _popen(*args, **kwargs):
        kwargs["close_fds"] = False
        kwargs.pop("pass_fds", None)
        return orig(*args, **kwargs)

    subprocess.Popen = _popen
    try:
        yield
    finally:
        subprocess.Popen = orig


class MLXBackend(Backend):
    """In-process MLX backend. Loads the model into this process's GPU
    VRAM on first request and streams generations via
    `mlx_lm.stream_generate`. No HTTP, no `mlx_lm.server`.

    Model + tokenizer are held at the class level so subsequent
    requests within a session reuse the loaded weights. A 27B mxfp8
    model is ~15 GB; on Apple unified memory this coexists fine with
    Z-Image-Turbo and Chromium on 64 GB+ Macs.

    Cancellation: the worker thread that iterates `stream_generate`
    checks a `threading.Event` between yields. When the agent's
    `_stop_event` is set (Ctrl-D in the TUI), the next iteration
    exits cleanly and `stream_chat` returns the partial result with
    `stalled=True`. The asyncio caller can also be cancelled — that
    raises `CancelledError` in `stream_chat`, which sets the worker
    event and re-raises so the agent's run-loop can wind down.
    """

    # Class-level model cache. Switching MLX_MODEL between sessions
    # frees the previous model first to keep VRAM bounded.
    #
    # Two slots: text-only models load via `mlx_lm` and use
    # (_loaded_model, _loaded_tokenizer); VLM models load via
    # `mlx_vlm` and use (_loaded_vlm_model, _loaded_vlm_processor,
    # _loaded_vlm_config). Only one slot at a time should hold
    # weights for any given path — `_load_sync` and `_load_vlm_sync`
    # both null the OTHER slot on a new load to keep VRAM bounded.
    _loaded_model: Any = None
    _loaded_tokenizer: Any = None
    _loaded_path: str | None = None
    _loaded_vlm_model: Any = None
    _loaded_vlm_processor: Any = None
    _loaded_vlm_config: Any = None
    _loaded_vlm_path: str | None = None
    # LoRA dir last applied on the VLM slot. "" = base only. Part of the
    # cache key so a new MLX_ADAPTER cannot reuse a no-LoRA load, and
    # the vision tower stays the weights from the base directory.
    _loaded_vlm_adapter: str = ""
    # Cross-turn KV prompt cache (text pipeline only; see
    # `plan_prompt_cache_reuse`). `_prompt_cache_tokens` is the exact token
    # sequence the cache currently holds (prompt + generated ids). Dropped
    # with the weights in `release_weights` / on a different-path load.
    _prompt_cache: Any = None
    _prompt_cache_tokens: list[int] | None = None
    _load_lock: asyncio.Lock | None = None
    # All MLX work runs on this single dedicated thread. MLX/Metal
    # binds GPU contexts to the calling thread; if we loaded the model
    # on a worker from the asyncio default executor and then ran
    # stream_generate on a different threading.Thread, Metal would
    # segfault deep in Mtl/objc code (seen on macOS 26 + DeepSeek-V4).
    # Pinning everything to one thread eliminates that class of crash.
    _mlx_thread: Any = None  # concurrent.futures.ThreadPoolExecutor

    def __init__(self, info: BackendInfo) -> None:
        self.info = info

    @classmethod
    def _get_load_lock(cls) -> asyncio.Lock:
        if cls._load_lock is None:
            cls._load_lock = asyncio.Lock()
        return cls._load_lock

    @classmethod
    def _get_mlx_executor(cls):
        """Single-thread executor that owns the Metal context."""
        if cls._mlx_thread is None:
            from concurrent.futures import ThreadPoolExecutor
            # Daemon=True so we don't block process exit on shutdown.
            cls._mlx_thread = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="mlx",
            )
        return cls._mlx_thread

    @classmethod
    def _clear_metal_cache(cls) -> None:
        try:
            import mlx.core as mx  # type: ignore
            metal = getattr(mx, "metal", None)
            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
            elif metal is not None and hasattr(metal, "clear_cache"):
                metal.clear_cache()
        except Exception:
            pass
        import gc as _gc
        _gc.collect()

    @classmethod
    def release_weights(cls, *, wait_for_metal: bool = False) -> str | None:
        """Drop cached MLX/VLM weights and clear the Metal allocator.

        Returns the path that was resident (if any). Safe from any thread.
        When called from the dedicated MLX worker thread, Metal cleanup runs
        inline (submitting back to the same single-thread executor deadlocks).
        """
        freed_path = cls._loaded_path or cls._loaded_vlm_path
        fast_qwen.close(cls._loaded_vlm_model)  # no-op unless it is the fast engine's child
        cls._loaded_model = None
        cls._loaded_tokenizer = None
        cls._loaded_path = None
        # KV prompt cache belongs to these weights — drop it with them.
        cls._prompt_cache = None
        cls._prompt_cache_tokens = None
        cls._loaded_vlm_model = None
        cls._loaded_vlm_processor = None
        cls._loaded_vlm_config = None
        cls._loaded_vlm_path = None
        cls._loaded_vlm_adapter = ""
        import gc
        gc.collect()

        import threading
        on_mlx_thread = threading.current_thread().name.startswith("mlx")
        if on_mlx_thread:
            cls._clear_metal_cache()
            return freed_path

        try:
            fut = cls._get_mlx_executor().submit(cls._clear_metal_cache)
            if wait_for_metal:
                fut.result(timeout=30)
        except Exception:
            pass
        return freed_path

    @classmethod
    def _drop_after_crash(cls) -> None:
        """Free GPU state after the MLX worker raised mid-stream.

        Without this, a single crash made the rest of the session
        unusable until the user killed and restarted chat.py (the
        process-wide Metal allocator was full of dead tensors).
        """
        cls.release_weights()

    @classmethod
    def _load_sync(cls, path: str) -> tuple[Any, Any]:
        """Blocking load. MUST run on the dedicated MLX thread (see
        `_get_mlx_executor`) — Metal binds to the calling thread.
        """
        if cls._loaded_path == path and cls._loaded_model is not None:
            return cls._loaded_model, cls._loaded_tokenizer
        # Drop any resident MLX/VLM weights before loading a different path.
        if cls._loaded_model is not None or cls._loaded_vlm_model is not None:
            cls.release_weights()
        # Defer the mlx_lm import so Ollama-only users don't pay its
        # ~1-2 s cold-start cost. Import+load both fork — guard while
        # Playwright pipes may already be open (BATTLEZ7 20260904).
        with _mlx_subprocess_fork_guard():
            from mlx_lm import load as _mlx_load  # type: ignore
            model, tokenizer = _mlx_load(path)
        cls._loaded_model = model
        cls._loaded_tokenizer = tokenizer
        cls._loaded_path = path
        # Free the VLM slot if it's holding a different model — only
        # one model should be in VRAM at a time.
        if cls._loaded_vlm_model is not None and cls._loaded_vlm_path != path:
            cls._loaded_vlm_model = None
            cls._loaded_vlm_processor = None
            cls._loaded_vlm_config = None
            cls._loaded_vlm_path = None
            cls._loaded_vlm_adapter = ""
            import gc as _gc
            _gc.collect()
        return model, tokenizer

    @classmethod
    def _load_vlm_sync(cls, path: str) -> tuple[Any, Any, Any]:
        """Blocking load via `mlx_vlm`. Returns (model, processor, config).
        MUST run on the dedicated MLX thread.

        Used when the model NAME classifies as a VLM (e.g. Qwen3.6-27B,
        LLaVA, MiniCPM-V). The mlx_vlm pipeline loads BOTH the language
        model and the vision tower — same files on disk as the mlx_lm
        load, different python objects, different VRAM footprint.
        """
        adapter = current_mlx_adapter()
        if (
            cls._loaded_vlm_model is not None
            and vlm_load_is_current(
                cls._loaded_vlm_path, cls._loaded_vlm_adapter, path, adapter,
            )
        ):
            return (
                cls._loaded_vlm_model,
                cls._loaded_vlm_processor,
                cls._loaded_vlm_config,
            )
        # Free either slot if it holds a different (or any) model.
        if cls._loaded_vlm_model is not None or cls._loaded_model is not None:
            cls.release_weights()
        # A folder with fast_engine.json gets its own engine; None = load as always.
        fast = None if adapter else fast_qwen.open_engine(path, _mlx_subprocess_fork_guard)
        if fast is not None:
            cls._loaded_vlm_model, cls._loaded_vlm_processor, cls._loaded_vlm_config = fast
            cls._loaded_vlm_path, cls._loaded_vlm_adapter = path, adapter
            return fast
        with _mlx_subprocess_fork_guard():
            from mlx_vlm import load as _vlm_load  # type: ignore
            from mlx_vlm.utils import load_config as _vlm_load_config  # type: ignore
            # adapter_path wraps language linears only. Vision tensors
            # still load from `path` (the untouched mxfp8 base).
            model, processor = _vlm_load(
                path, adapter_path=adapter or None,
            )
            config = _vlm_load_config(path)
        cls._loaded_vlm_model = model
        cls._loaded_vlm_processor = processor
        cls._loaded_vlm_config = config
        cls._loaded_vlm_path = path
        cls._loaded_vlm_adapter = adapter
        return model, processor, config

    def warm_load(self) -> None:
        """Load weights on the MLX thread before Playwright is up.

        mlx_lm/mlx_vlm.load forks. After Chromium opens IPC pipes that
        fork raises fds_to_keep (BATTLEZ4 20260904 Qwen3.8). Same trap
        as assets.preload() in chat.py main(). Idempotent if cached.
        """
        path = self.info.model
        is_vlm = classify_model_modality(path) == "vlm"
        if is_vlm:
            try:
                import mlx_vlm  # noqa: F401
            except ImportError:
                is_vlm = False

        def _do() -> None:
            if is_vlm:
                self._load_vlm_sync(path)
            else:
                self._load_sync(path)

        self._get_mlx_executor().submit(_do).result(timeout=600)

    async def stream_chat(
        self,
        messages: list[dict],
        *,
        on_token: Callable[[str], None] | None = None,
        options: dict[str, Any] | None = None,
        keep_alive: float | str | None = None,
        stall_seconds: float = 600.0,
        overall_seconds: float = 1800.0,
        max_retries: int = 1,
        on_stall: Callable[[StreamResult, int], None] | None = None,
        on_progress: Callable[[str, int, int], None] | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> StreamResult:
        # max_retries is accepted for API symmetry with OllamaBackend
        # but is a no-op in-process: retrying against the same loaded
        # model with the same prompt produces the same result (modulo
        # sampler temperature, which the caller controls).
        return await self._stream_once(
            messages,
            on_token=on_token,
            options=options,
            stall_seconds=stall_seconds,
            overall_seconds=overall_seconds,
            on_progress=on_progress,
            cancel_event=cancel_event,
        )

    async def _stream_once(
        self,
        messages: list[dict],
        *,
        on_token: Callable[[str], None] | None,
        options: dict[str, Any] | None,
        stall_seconds: float,
        overall_seconds: float,
        on_progress: Callable[[str, int, int], None] | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> StreamResult:
        opts = dict(options or {})
        # Harness turn stage (agent_stream._stream) → Qwen reasoning effort.
        turn_stage = opts.get("_stage")
        thinking_closed_prefill = bool(opts.get("_thinking_closed_prefill"))
        disable_thinking = bool(opts.get("_disable_thinking"))
        # Drop fields that mean nothing to MLX (e.g. num_ctx). Carry
        # only the sampler knobs MLX understands.
        sampler_opts = {k: opts[k] for k in _MLX_OPTION_KEYS if k in opts}
        # Output cap. Current generation of local MLX models — Qwen3.6,
        # DeepSeek V4, GLM 5.1, MiniMax M2 — all ship with 256K+ native
        # context, and the 16384 / 131072 caps in prior versions
        # truncated full <html_file> rewrites mid-stream.
        #
        # Measured peak across the donkey-kong session that motivated
        # the recent default bumps: 5 659 completion tokens. That's
        # 4.3% of 131 K and 2.2% of 256 K. Real coding-game workloads
        # don't come anywhere near either cap. The number's job is
        # purely "don't be the bottleneck" — a runaway generation
        # guard, not a working limit. 131 072 gives ~23x headroom
        # over observed peaks, leaves room for unusually long full
        # rewrites, and matches what the agent loop already chooses
        # for its own truncation heuristic. Per-machine override via
        # MLX_MAX_TOKENS env var when a model genuinely needs more.
        env_cap = os.environ.get("MLX_MAX_TOKENS", "").strip()
        if env_cap.isdigit() and int(env_cap) > 0:
            default_max = int(env_cap)
        else:
            default_max = 131072
        max_tokens = int(sampler_opts.get("max_tokens") or default_max)
        temperature = float(sampler_opts.get("temperature") or 0.0)
        # Caller profiles may intentionally disable a filter with zero.
        profile = coding_sampling(
            self.info.model, thinking=not (thinking_closed_prefill or disable_thinking)
        )

        def _env_float(name: str, fallback: float) -> float:
            raw = os.environ.get(name, "").strip()
            try:
                return float(raw) if raw else fallback
            except ValueError:
                return fallback

        def _env_int(name: str, fallback: int) -> int:
            raw = os.environ.get(name, "").strip()
            return int(raw) if raw.lstrip("-").isdigit() else fallback

        # Inkling leaves nucleus sampling unspecified. Avoid inheriting
        # Qwen's top-k filter on other profiled models.
        default_p = profile.get("top_p", 1.0) if profile else 0.95
        default_k = int(profile.get("top_k", 0)) if profile else 20
        top_p = float(sampler_opts.get("top_p", _env_float("MLX_TOP_P", default_p)))
        top_k = int(sampler_opts.get("top_k", _env_int("MLX_TOP_K", default_k)))
        min_p = float(sampler_opts.get("min_p", _env_float("MLX_MIN_P", 0.0)))
        penalties = {
            key: sampler_opts[key]
            for key, neutral in (("presence_penalty", 0.0), ("repetition_penalty", 1.0))
            if sampler_opts.get(key, neutral) != neutral
        }

        prefill_step_size = _resolve_prefill_step_size(self.info.model)

        started = time.monotonic()
        # Last-activity timestamp for the stall watchdog. Bumped on
        # EITHER (a) token emission, or (b) prefill progress
        # (prompt_progress_callback firing). Old behavior measured
        # stall purely as wall-clock since `started`, which killed
        # streams during long prefills (DK trace 20260513_173528:
        # 17K-token prompt on cold-loaded DeepSeek-V4 takes >60s
        # to prefill before any generation token; the watchdog fired
        # at exactly 60.00s with 0 tokens). MLX has been doing real
        # work the whole time — the stall watchdog just couldn't see
        # it.
        last_activity_at = started
        parts: list[str] = []
        n_tokens = 0
        stalled = False
        looped = False
        silent = False
        stall_at: int | None = None
        prompt_tokens: int | None = None
        completion_tokens: int | None = None
        cached_prompt_tokens: int | None = None  # KV prefix reused this turn
        # Shared repetition detector — same class both backends use.
        repeat = RepetitionDetector()
        # A2: shared deliberation detector for unique-text reasoning loops.
        delib = DeliberationDetector()
        deliberated = False
        # Diagnose-bloat guard (chess-trace fix): abort an unclosed <diagnose>.
        diag = DiagnoseBloatDetector()
        diagnose_bloat = False
        loop_grace_used = False
        loop_grace_reason: str | None = None

        # Route decision: VLM models (Qwen3.6-27B, LLaVA, MiniCPM-V,
        # etc.) go through `mlx_vlm` so the agent can pass screenshot
        # bytes per-iter. Text-only goes through `mlx_lm` as before.
        # `mlx_vlm` must be importable; if it's not installed but the
        # name classifies as VLM, fall back to text-only mode so the
        # session still works (with images silently dropped — same
        # behavior as before 2026-05-15).
        is_vlm_model = classify_model_modality(self.info.model) == "vlm"
        if is_vlm_model:
            try:
                # First import can subprocess-fork (tokenizers/hf). Same
                # fds_to_keep trap as load if Chromium is already up.
                with _mlx_subprocess_fork_guard():
                    import mlx_vlm  # noqa: F401
            except ImportError:
                is_vlm_model = False
        # Track separately so the load-check below picks the right slot.
        needs_load = (
            (
                is_vlm_model
                and (
                    self._loaded_vlm_model is None
                    or not vlm_load_is_current(
                        self._loaded_vlm_path,
                        self._loaded_vlm_adapter,
                        self.info.model,
                        current_mlx_adapter(),
                    )
                )
            )
            or (
                not is_vlm_model
                and (
                    self._loaded_path != self.info.model
                    or self._loaded_model is None
                )
            )
        )
        if needs_load and on_progress is not None:
            try:
                # Visible signal so the TUI shows "loading MLX model"
                # instead of a silent multi-second wait on first request.
                on_progress("mlx_load", 0, 1)
            except Exception:
                pass

        # asyncio <-> dedicated-MLX-thread bridge. Load + stream_generate
        # both run on the same single-thread executor; the worker pushes
        # tuples; the consumer below reads them with a per-item timeout.
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        worker_cancel = threading.Event()

        def _prompt_progress(cur: int, tot: int) -> None:
            # Runs on the MLX thread. Hop back to the event loop AND
            # bump last_activity_at so the stall watchdog knows the
            # backend is still doing real prefill work — even with
            # zero generated tokens. Without this, long prefills on
            # big prompts trip the stall guard before generation can
            # even start.
            loop.call_soon_threadsafe(_bump_activity)
            if on_progress is not None:
                loop.call_soon_threadsafe(
                    lambda c=cur, t=tot: _safe_call(on_progress, "prompt_eval", c, t)
                )

        def _bump_activity() -> None:
            nonlocal last_activity_at
            last_activity_at = time.monotonic()

        def _safe_call(fn: Callable, *args) -> None:
            try:
                fn(*args)
            except Exception:
                pass

        # The full pipeline runs in one thread:
        #   1. Load model+tokenizer if not cached.
        #   2. Apply chat template.
        #   3. Iterate stream_generate, pushing each delta to the queue.
        # Doing everything here ensures the Metal context is bound to
        # this single thread for the entire lifetime of the model.
        info_model = self.info.model

        # Strip "images" from each message before chat-template
        # rendering — chat templates expect string content. We also
        # collect the bytes here so the VLM pipeline can write them
        # to temp files. The "images" key is what `agent._stream`
        # sets when attaching a screenshot to a turn.
        def _split_images(msgs: list[dict]) -> tuple[list[dict], list[bytes]]:
            cleaned: list[dict] = []
            images: list[bytes] = []
            for m in msgs:
                imgs = m.get("images") if isinstance(m, dict) else None
                if imgs:
                    images.extend(b for b in imgs if isinstance(b, (bytes, bytearray)))
                # Keep only text-template-safe keys.
                cleaned.append({
                    k: v for k, v in m.items()
                    if k in ("role", "content")
                })
            return cleaned, images

        cleaned_messages, image_bytes_list = _split_images(messages)

        def _pipeline_textonly() -> None:
            try:
                model, tokenizer = self._load_sync(info_model)
                if needs_load:
                    loop.call_soon_threadsafe(q.put_nowait, ("loaded", None, None, None))
                # Build prompt via chat template. Falls back to a naive
                # role/content concat if the tokenizer lacks the template
                # (rare with modern Instruct models).
                # Support assistant prefill: if the last message is an assistant message,
                # we run the chat template on the preceding messages with add_generation_prompt=True,
                # and then manually append the assistant message content to the prompt.
                has_prefill = (len(cleaned_messages) > 0 and cleaned_messages[-1].get("role") == "assistant")
                if has_prefill:
                    history = cleaned_messages[:-1]
                    prefill_content = cleaned_messages[-1].get("content", "")
                else:
                    history = cleaned_messages
                    prefill_content = ""

                try:
                    prompt = apply_chat_template_safe(
                        tokenizer.apply_chat_template,
                        info_model,
                        history,
                        tokenize=False,
                        add_generation_prompt=True,
                        _stage=turn_stage,
                        _thinking_closed_prefill=thinking_closed_prefill,
                        _disable_thinking=disable_thinking,
                    )
                except Exception:
                    prompt = "\n\n".join(
                        f"{m.get('role', 'user')}: {m.get('content', '')}"
                        for m in history
                    ) + "\n\nassistant:"

                if has_prefill:
                    prompt = append_assistant_prefill(prompt, prefill_content)

                from mlx_lm.sample_utils import make_sampler  # type: ignore
                sampler = make_sampler(
                    temp=temperature, top_p=top_p, min_p=min_p, top_k=top_k,
                )

                from mlx_lm import stream_generate  # type: ignore
                # --- Cross-turn KV prompt cache -----------------------------
                # Tokenize here (same bos rule as stream_generate) so the
                # common prefix with the previous turn can be measured and
                # only the divergent suffix is prefilled. Full prompt length
                # is reported as prompt_tokens; the reused count rides the
                # "done" payload (StreamResult.cached_prompt_tokens).
                gen_kwargs: dict[str, Any] = {}
                n_prompt_full: int | None = None
                cached_reused = 0
                gen_token_ids: list[int] = []
                cache_active = False
                if mlx_prompt_cache_enabled():
                    try:
                        from mlx_lm.models import cache as _mlx_cache  # type: ignore
                        import mlx.core as _mx  # type: ignore
                        bos = getattr(tokenizer, "bos_token", None)
                        add_special = bos is None or not prompt.startswith(bos)
                        full_ids = list(tokenizer.encode(prompt, add_special_tokens=add_special))
                        n_prompt_full = len(full_ids)
                        pc = self.__class__._prompt_cache
                        pc_tokens = self.__class__._prompt_cache_tokens
                        if pc is None or pc_tokens is None:
                            pc = _mlx_cache.make_prompt_cache(model)
                            pc_tokens = []
                        reuse, trim = plan_prompt_cache_reuse(
                            pc_tokens, full_ids,
                            trimmable=_mlx_cache.can_trim_prompt_cache(pc),
                        )
                        if reuse == 0 and pc_tokens:
                            # Prefix diverged too early (or untrimmable) —
                            # start from a fresh cache instead of trimming.
                            pc = _mlx_cache.make_prompt_cache(model)
                            pc_tokens = []
                        elif trim:
                            _mlx_cache.trim_prompt_cache(pc, trim)
                        cached_reused = reuse
                        gen_kwargs["prompt_cache"] = pc
                        prompt = _mx.array(full_ids[reuse:])
                        # Cache will hold the full prompt once prefilled;
                        # generated ids are appended as they stream.
                        self.__class__._prompt_cache = pc
                        self.__class__._prompt_cache_tokens = list(full_ids)
                        cache_active = True
                    except Exception:
                        # Any cache plumbing failure → plain uncached turn.
                        gen_kwargs = {}
                        cached_reused = 0
                        cache_active = False
                        self.__class__._prompt_cache = None
                        self.__class__._prompt_cache_tokens = None
                if penalties:
                    from mlx_lm.sample_utils import make_logits_processors
                    gen_kwargs["logits_processors"] = make_logits_processors(**penalties)
                last_gen = None
                for gen in stream_generate(
                    model, tokenizer, prompt,
                    max_tokens=max_tokens,
                    sampler=sampler,
                    prompt_progress_callback=_prompt_progress,
                    prefill_step_size=prefill_step_size,
                    **gen_kwargs,
                ):
                    # Record the id BEFORE the cancel check: generate_step
                    # has already fed every yielded token to the model, so
                    # the cache holds it even if we stop consuming here.
                    if cache_active:
                        gen_token_ids.append(int(gen.token))
                    if worker_cancel.is_set():
                        break
                    last_gen = gen
                    loop.call_soon_threadsafe(
                        q.put_nowait,
                        (
                            "text", gen.text,
                            n_prompt_full if n_prompt_full is not None else gen.prompt_tokens,
                            gen.generation_tokens,
                        ),
                    )
                if cache_active and self.__class__._prompt_cache_tokens is not None:
                    # generate_step prefetches one step ahead, so every
                    # yielded token has already been fed to the model —
                    # the cache holds prompt + all yielded ids.
                    self.__class__._prompt_cache_tokens.extend(gen_token_ids)
                pt = (
                    n_prompt_full if n_prompt_full is not None
                    else (getattr(last_gen, "prompt_tokens", None) if last_gen else None)
                )
                ct = getattr(last_gen, "generation_tokens", None) if last_gen else None
                loop.call_soon_threadsafe(
                    q.put_nowait, ("done", cached_reused if cache_active else None, pt, ct)
                )
            except BaseException as e:  # noqa: BLE001 - surface MLX errors too
                # Format the exception ON this thread — the consumer
                # is in asyncio land and doesn't have the live frame.
                # `format_exception_only` works for BaseException
                # subclasses (MemoryError, Metal RuntimeError, ...).
                import traceback as _tb
                err_text = "".join(
                    _tb.format_exception_only(type(e), e)
                ).strip() or repr(e)
                loop.call_soon_threadsafe(
                    q.put_nowait, ("error", err_text, None, None)
                )

        def _pipeline_vlm() -> None:
            """VLM streaming via mlx_vlm. Writes any attached image
            bytes to temp files; passes their paths to mlx_vlm's
            `stream_generate` alongside the text prompt. Same queue +
            cancel + error-text plumbing as the text-only path.
            """
            import tempfile
            from pathlib import Path as _Path
            tmp_dir = tempfile.mkdtemp(prefix="mlx_vlm_chat_")
            image_paths: list[str] = []
            try:
                model, processor, config = self._load_vlm_sync(info_model)
                if needs_load:
                    loop.call_soon_threadsafe(q.put_nowait, ("loaded", None, None, None))
                if image_bytes_list and fast_qwen.no_vision(info_model):
                    fast_qwen.say(f"{len(image_bytes_list)} image(s) not sent: this model has no vision weights")
                    image_bytes_list.clear()
                # Write image bytes to temp PNGs.
                for i, img in enumerate(image_bytes_list):
                    p = _Path(tmp_dir) / f"img_{i:02d}.png"
                    p.write_bytes(img)
                    image_paths.append(str(p))

                # Build prompt via mlx_vlm's chat-template helper.
                # It needs num_images so the right number of <image>
                # placeholders are inserted in the prompt.
                from mlx_vlm.prompt_utils import (  # type: ignore
                    apply_chat_template as _vlm_template,
                )
                # Support assistant prefill in VLM template
                has_prefill = (len(cleaned_messages) > 0 and cleaned_messages[-1].get("role") == "assistant")
                if has_prefill:
                    history = cleaned_messages[:-1]
                    prefill_content = cleaned_messages[-1].get("content", "")
                else:
                    history = cleaned_messages
                    prefill_content = ""

                if image_paths and isinstance(model, fast_qwen.FastQwen):
                    history = fast_qwen.placed(history, messages)

                try:
                    prompt = apply_chat_template_safe(
                        _vlm_template,
                        info_model,
                        processor, config, history,
                        num_images=len(image_paths),
                        _stage=turn_stage,
                        _thinking_closed_prefill=thinking_closed_prefill,
                        _disable_thinking=disable_thinking,
                    )
                except Exception:
                    # Same naive fallback as text-only.
                    prompt = "\n\n".join(
                        f"{m.get('role', 'user')}: {m.get('content', '')}"
                        for m in history
                    ) + "\n\nassistant:"

                if has_prefill:
                    prompt = append_assistant_prefill(prompt, prefill_content)

                from mlx_vlm import stream_generate as _vlm_stream  # type: ignore
                # mlx_vlm.stream_generate doesn't take a `sampler` like
                # mlx_lm; sampling kwargs pass through directly.
                kwargs: dict[str, Any] = {
                    "max_tokens": max_tokens,
                    "prefill_step_size": prefill_step_size,
                }
                kwargs.update(temperature=temperature, top_p=top_p, top_k=top_k,
                              min_p=min_p, **penalties)
                # Pass image arg only when present — mlx_vlm handles
                # text-only prompts cleanly when image=None.
                image_arg: Any = None
                if image_paths:
                    image_arg = image_paths if len(image_paths) > 1 else image_paths[0]

                if isinstance(model, fast_qwen.FastQwen):
                    def _standard(text: str, left: int):
                        self.release_weights()
                        m, p, _ = self._load_vlm_sync(info_model)
                        return _vlm_stream(m, p, text, **{**kwargs, "max_tokens": left})
                    sent = {k: v for k, v in kwargs.items() if k != "prefill_step_size"}
                    if image_paths:
                        sent["images"] = image_paths
                    gens = fast_qwen.stream(
                        model, prompt, sent,
                        progress=_prompt_progress, cancelled=worker_cancel.is_set, standard=_standard,
                    )
                else:
                    gens = _vlm_stream(model, processor, prompt, image=image_arg, **kwargs)

                last_gen = None
                for gen in gens:
                    if worker_cancel.is_set():
                        break
                    last_gen = gen
                    pt = getattr(gen, "prompt_tokens", None)
                    ct = getattr(gen, "generation_tokens", None)
                    loop.call_soon_threadsafe(
                        q.put_nowait, ("text", gen.text, pt, ct)
                    )
                pt = getattr(last_gen, "prompt_tokens", None) if last_gen else None
                ct = getattr(last_gen, "generation_tokens", None) if last_gen else None
                reused = getattr(last_gen, "kv_reused", None)  # only the fast engine has it
                loop.call_soon_threadsafe(q.put_nowait, ("done", reused, pt, ct))
            except BaseException as e:  # noqa: BLE001
                import traceback as _tb
                err_text = "".join(
                    _tb.format_exception_only(type(e), e)
                ).strip() or repr(e)
                loop.call_soon_threadsafe(
                    q.put_nowait, ("error", err_text, None, None)
                )
            finally:
                # Best-effort temp-dir cleanup.
                try:
                    for p in image_paths:
                        try:
                            _Path(p).unlink()
                        except Exception:
                            pass
                    _Path(tmp_dir).rmdir()
                except Exception:
                    pass

        _pipeline = _pipeline_vlm if is_vlm_model else _pipeline_textonly

        # Submit on the dedicated MLX executor (single thread).
        # Future is awaited implicitly via the queue; we just need to
        # kick it off here.
        async with self._get_load_lock():
            self._get_mlx_executor().submit(_pipeline)
            # If a cold load is needed, drain the "loaded" sentinel
            # before falling through to the read loop so the on_progress
            # callback can flip the status panel back to "prompt eval".
            if needs_load:
                try:
                    first = await asyncio.wait_for(q.get(), timeout=overall_seconds)
                except asyncio.TimeoutError:
                    worker_cancel.set()
                    self._drop_after_crash()
                    return StreamResult(
                        text="", tokens=0,
                        duration_s=time.monotonic() - started,
                        stalled=True, looped=False, crashed=True,
                        stall_at_token=None,
                        error_message=(
                            f"MLX cold-load did not return within "
                            f"{overall_seconds:.0f}s. Model never finished "
                            "loading into Metal."
                        ),
                    )
                kind = first[0]
                if kind == "error":
                    err_payload = first[1] if isinstance(first[1], str) else None
                    self._drop_after_crash()
                    return StreamResult(
                        text="", tokens=0,
                        duration_s=time.monotonic() - started,
                        stalled=True, looped=False, crashed=True,
                        stall_at_token=None,
                        error_message=err_payload,
                    )
                if kind == "loaded":
                    if on_progress is not None:
                        try:
                            on_progress("mlx_load", 1, 1)
                        except Exception:
                            pass
                else:
                    # Got tokens before a "loaded" sentinel — model was
                    # already loaded (race with another stream_chat).
                    # Push the item back for the main consumer.
                    q.put_nowait(first)

        try:
            while True:
                # Check the external cancel event (Ctrl-D). We also poll
                # it via the per-item wait_for timeout below to avoid
                # busy-looping on a slow stream.
                if cancel_event is not None and cancel_event.is_set():
                    worker_cancel.set()
                    stalled = True
                    stall_at = n_tokens
                    break
                try:
                    item = await asyncio.wait_for(q.get(), timeout=min(stall_seconds, 5.0))
                except asyncio.TimeoutError:
                    # Either the model is stalled OR we just want to
                    # poll the cancel event. Stall is measured from
                    # the LAST activity (prefill progress or token
                    # emission), not from stream start — so a slow
                    # prefill on a big prompt isn't mistaken for a
                    # hang.
                    if (
                        time.monotonic() - last_activity_at > stall_seconds
                        and n_tokens == 0
                    ):
                        stalled = True
                        stall_at = 0
                        worker_cancel.set()
                        break
                    continue

                kind, payload, pt, ct = item
                if kind == "error":
                    worker_cancel.set()
                    # Hard MLX/Metal error mid-stream. Surface the real
                    # exception text (worker formatted it at the catch
                    # site) and free GPU state so the next stream
                    # doesn't inherit a stuck Metal allocator.
                    err_payload = payload if isinstance(payload, str) else None
                    self._drop_after_crash()
                    return StreamResult(
                        text="".join(parts), tokens=n_tokens,
                        duration_s=time.monotonic() - started,
                        stalled=True, looped=False, crashed=True,
                        stall_at_token=stall_at,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        error_message=err_payload,
                    )
                if kind == "done":
                    if isinstance(pt, int):
                        prompt_tokens = pt
                    if isinstance(ct, int):
                        completion_tokens = ct
                    # KV prompt-cache reuse count rides the done payload.
                    if isinstance(payload, int):
                        cached_prompt_tokens = payload
                    break
                # kind == "text"
                piece = payload or ""
                if isinstance(pt, int):
                    prompt_tokens = pt
                if isinstance(ct, int):
                    completion_tokens = ct
                if not piece:
                    # Silent-stream guard — mirrors ollama_io.stream_chat.
                    # If the model emits only empty `text` events (e.g. all
                    # generation goes to a reasoning channel) with no backend
                    # activity for the floor window, abort instead of waiting
                    # for stall_seconds (default 600s) which is too long.
                    #
                    # Measure from last_activity_at, NOT stream start.
                    # Holochess trace 20260623 (GLM-5.2-MLX): 27–34K-token
                    # feedback prompts prefilled for 5–8 minutes while
                    # prefill progress kept bumping last_activity_at. The old
                    # started-based guard fired the instant prefill finished
                    # (wall clock already >180s) and killed a healthy stream
                    # as "MLX stall". Same fix pattern as the stall watchdog
                    # (test_mlx_stall_activity.py).
                    if (
                        n_tokens == 0
                        and (time.monotonic() - last_activity_at) >= 180.0
                    ):
                        silent = True
                        stall_at = 0
                        worker_cancel.set()
                        break
                    # Empty generation events still count as activity —
                    # a thinking model may stream non-visible tokens for a
                    # long time without ever landing visible content.
                    last_activity_at = time.monotonic()
                    continue
                parts.append(piece)
                n_tokens += 1
                # Token arrived → reset the no-activity stall window.
                # Without this, a model that emits very slowly (a token
                # every 30s) could still trip stall_seconds even though
                # it's making real progress.
                last_activity_at = time.monotonic()
                if on_token is not None:
                    _safe_call(on_token, piece)
                if delib.feed(piece):
                    deliberated = True
                    stall_at = n_tokens
                    worker_cancel.set()
                    break
                if delib.code_emission_started and repeat.feed(piece):
                    if _should_grace_inline_data_bloat(
                        stall_reason=repeat.stall_reason,
                        assembled_text=_assistant_prefill_text(messages) + "".join(parts),
                        grace_already_used=loop_grace_used,
                        completion_tokens=n_tokens,
                    ):
                        loop_grace_used = True
                        # BATTLE10: reason names the graced detector (bloat or spam).
                        loop_grace_reason = f"{repeat.stall_reason}_unclosed_output_block"
                        # Reset the detector while the output block is still
                        # open — SEARCH bodies legitimately repeat source lines.
                        repeat = RepetitionDetector()
                        continue
                    looped = True
                    stall_at = n_tokens
                    worker_cancel.set()
                    break
                if diag.feed(piece):
                    diagnose_bloat = True
                    stall_at = n_tokens
                    worker_cancel.set()
                    break
        except asyncio.CancelledError:
            # Caller (agent's task) was cancelled. Stop the worker and
            # re-raise so the agent's run-loop unwinds cleanly.
            worker_cancel.set()
            raise

        return StreamResult(
            text="".join(parts),
            tokens=n_tokens,
            duration_s=time.monotonic() - started,
            stalled=stalled or looped or deliberated or silent or diagnose_bloat,
            stall_at_token=stall_at,
            looped=looped,
            deliberated=deliberated,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            crashed=False,
            loop_kind=repeat.stall_reason if looped else None,
            loop_line=repeat.loop_line if looped else None,
            loop_grace_used=loop_grace_used,
            loop_grace_reason=loop_grace_reason,
            silent=silent,
            diagnose_bloat=diagnose_bloat,
            cached_prompt_tokens=cached_prompt_tokens,
        )

    async def is_vlm(self) -> bool:
        """True when (a) the model name classifies as a VLM AND (b)
        `mlx_vlm` is installed so we can actually serve images to it.

        Until 2026-05-15 this returned False unconditionally — the
        MLX stream path only knew about `mlx_lm` (text-only), so
        even if a user loaded a VLM, attached images would be
        silently dropped. Now `stream_chat` routes VLM models
        through `mlx_vlm.stream_generate` with images, so we can
        honestly advertise the capability.
        """
        if classify_model_modality(self.info.model) != "vlm" or fast_qwen.no_vision(self.info.model):
            return False
        try:
            import mlx_vlm  # noqa: F401
        except ImportError:
            return False
        return True


def _strip_ollama_only_fields(messages: list[dict]) -> list[dict]:
    """Remove fields Ollama uses that mlx_lm.server doesn't understand."""
    out: list[dict] = []
    for m in messages:
        if not isinstance(m, dict):
            out.append(m)
            continue
        out.append({k: v for k, v in m.items() if k != "images"})
    return out


def _completed_browser_plan(text: str) -> str | None:
    """Keep a complete visible plan when the planner starts an unsolicited file."""
    plan, marker, _ = text.partition("<html_file>")
    if not marker or "</probes>" not in plan:
        return None
    if "<think>" in plan or "</think>" in plan:
        return None
    structured, _, media = plan.partition("</probes>")
    match = re.fullmatch(
        r"\s*<plan>(.+?)</plan>\s*<criteria>(.+?)</criteria>\s*<probes>(.+?)</probes>\s*",
        structured + "</probes>", re.S,
    )
    if not match or not all(field.strip() for field in match.groups()):
        return None
    try:
        probes = json.loads(match[3])
        # Keep every complete media request. Unknown or unfinished tags
        # leave the original stream running for the regular parser.
        media = media.strip()
        while media:
            block = re.match(r"<(assets|sounds|videos)>(.*?)</\1>", media, re.S)
            if not block or not isinstance(json.loads(block[2]), list):
                return None
            media = media[block.end():].strip()
    except ValueError:
        return None
    if not isinstance(probes, list) or not probes or not all(
        isinstance(probe, dict) and all(
            isinstance(probe.get(key), str) and probe[key].strip() for key in ("name", "expr")
        ) for probe in probes
    ):
        return None
    return plan.rstrip()


class MLXServerBackend(Backend):
    """Talks to `mlx_lm.server` via its OpenAI-compatible HTTP API.

    Use when `MLX_SERVER_URL` / `MLX_HOST` is set or
    `LLM_BACKEND=mlx-server`. Multiple agent processes can share one
    server process for continuous batching — one model load in VRAM.
    """

    def __init__(self, info: BackendInfo) -> None:
        self.info = info

    async def stream_chat(
        self,
        messages: list[dict],
        *,
        on_token: Callable[[str], None] | None = None,
        options: dict[str, Any] | None = None,
        keep_alive: float | str | None = None,
        stall_seconds: float = 600.0,
        overall_seconds: float = 1800.0,
        max_retries: int = 1,
        on_stall: Callable[[StreamResult, int], None] | None = None,
        on_progress: Callable[[str, int, int], None] | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> StreamResult:
        if managed_local_qwen(self.info):
            await asyncio.to_thread(prepare_local_qwen, self.info.model)
        if self.info.name == "vllm" and managed_ada_model(self.info.model, self.info.endpoint):
            await asyncio.to_thread(prepare_ada_model)
        # The two 1214 routes share one server-side checkpoint ID. A catalog
        # client can pass that raw ID with the single-Mac endpoint.
        route = _mlx_cluster_prefix(self.info.model, self.info.endpoint)
        launch_model = os.environ.get(f"{route}_MODEL", "").strip() or self.info.model
        cluster = mlx_cluster_endpoint(launch_model)
        if not cluster and self.info.name == "mlx":
            conflict = await asyncio.to_thread(_local_model_cluster_conflict, self.info.model, self.info.endpoint)
            if conflict:
                return StreamResult("", 0, 0.0, True, connection_failed=True, error_message=conflict)
        last: StreamResult | None = None
        # GLM-5.3 6-bit (~289GB) cannot share Metal with Qwen Flash-Next (~198GB).
        # Pinned models are not LRU-evicted; oMLX returns 507 instead
        # (BATTLEZO 20260904_091702). Drop every other resident oMLX model first.
        if self.info.name == "mlx" and (
            requires_omlx_server(self.info.model) or endpoint_is_omlx(self.info.endpoint)
        ):
            try:
                omlx_unload_loaded_for_inprocess(
                    keep=omlx_api_model_id(self.info.model),
                    endpoint=self.info.endpoint,
                )
            except Exception:
                pass
        for attempt in range(max_retries + 1):
            if cluster:
                started = time.monotonic()
                try:
                    ready = await wait_for_mlx_cluster_server(
                        launch_model, cancel_event=cancel_event, allow_switch=True,
                    )
                    if not ready:
                        return StreamResult("", 0, time.monotonic() - started, False)
                except RuntimeError as exc:
                    return StreamResult(
                        "", 0, time.monotonic() - started, True,
                        connection_failed=True, error_message=str(exc),
                    )
            async with _mlx_cluster_stream_slot(cluster, cancel_event) as acquired:
                if not acquired:
                    return StreamResult("", 0, 0.0, False)
                result = await self._stream_once(
                    messages,
                    on_token=on_token,
                    options=options,
                    stall_seconds=stall_seconds,
                    overall_seconds=overall_seconds,
                    on_progress=on_progress,
                    cancel_event=cancel_event,
                )
            if cancel_event is not None and cancel_event.is_set():
                return result
            if (attempt < max_retries and result.max_tokens_hit and result.thinking_tokens
                    and not result.text and not result.stalled and not result.crashed
                    and not result.connection_failed and not result.looped
                    and not (options or {}).get("_disable_thinking")
                    and _mlx_cluster_prefix(self.info.model, self.info.endpoint) in _DEEPSEEK_PREFIXES):
                # Only a confirmed length stop with zero content. No partial output replay.
                options = {**(options or {}), "_disable_thinking": True}
                if on_progress:
                    try:
                        on_progress("direct_retry_after_reasoning", 0, 0)
                    except Exception:
                        pass
                continue
            last = result
            if result.connection_failed:
                # An unsuccessful TCP connect cannot have submitted the turn.
                if cluster and attempt < max_retries:
                    continue
                return result
            if result.crashed or (cluster and result.stalled and result.text):
                return result
            if not result.stalled:
                return result
            if on_stall is not None:
                try:
                    on_stall(result, attempt)
                except Exception:
                    pass
            if attempt < max_retries:
                await asyncio.sleep(2.0)
        assert last is not None
        return last

    async def _stream_once(
        self,
        messages: list[dict],
        *,
        on_token: Callable[[str], None] | None,
        options: dict[str, Any] | None,
        stall_seconds: float,
        overall_seconds: float,
        on_progress: Callable[[str, int, int], None] | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> StreamResult:
        import httpx

        opts = dict(options or {})
        # oMLX expects basename ids; chat may still hold absolute MLX_Models paths.
        # Fold PNG bytes into OpenAI image_url parts BEFORE stripping the
        # raw `images` key. Hardcoded is_vlm=False + strip meant /list
        # showed [VLM] (name classifier) while /ref warned text-only and
        # screenshots never left the client (bomberman 20260901 oMLX Flash-Next).
        is_vllm = self.info.name == "vllm"
        wire_messages = _strip_ollama_only_fields(_openai_messages_with_images(messages))
        if is_vllm and sys.platform.startswith("linux"):
            wire_messages = _limit_vllm_images(wire_messages)
        cluster = bool(mlx_cluster_endpoint(self.info.model))
        if not cluster and not is_vllm:
            wire_messages = omlx_messages_close_think_prefill(wire_messages, self.info.model)
        body: dict[str, Any] = {
            "model": self.info.model if is_vllm else mlx_server_api_model_id(self.info.model, self.info.endpoint),
            "messages": wire_messages,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if is_vllm:
            body["stream_options"]["continuous_usage_stats"] = True
        for key in _MLX_OPTION_KEYS:
            if key in opts:
                body[key] = opts[key]
        # Let vLLM budget generated tokens against the actual prompt length.
        if not is_vllm:
            env_cap = (os.environ.get("MLX_MAX_TOKENS") or "").strip()
            default_max = int(env_cap) if env_cap.isdigit() and int(env_cap) > 0 else 131072
            body.setdefault("max_tokens", default_max)
        # Keep Qwen3.8 thinking ON (medium). oMLX already defaults thinking on;
        # pass kwargs so effort is medium, not native xhigh. `_stage` (harness
        # turn stage, never sent on the wire) drops fix turns to low.
        stage = opts.get("_stage")
        cluster_prefix = _mlx_cluster_prefix(self.info.model, self.info.endpoint)
        if cluster_prefix == "MLX_CLUSTER" and stage in ("first_build", "plan", "fix", "patch", "user_correction"):
            # GLM renders this setting before the first message. Preserve the
            # normal configured effort across coding turns for prefix reuse.
            stage = None
        think_kw = chat_template_thinking_kwargs(
            self.info.model, stage=stage,
            thinking_closed_prefill=bool(opts.get("_thinking_closed_prefill")),
            disable_thinking=bool(opts.get("_disable_thinking")),
        )
        # P800 already has a separate reasoning turn for the plan. In catalog
        # runs a second reasoning pass sometimes used the entire server window
        # before writing any HTML. Preserve the operator's reasoning override.
        p800_write = opts.get("_p800_mode") and opts.get("_stage") in {
            "first_build", "fix", "p800_build", "p800_direct_retry",
        }
        if is_vllm and p800_write and _thinking_family(self.info.model) == "qwen4":
            if not any(os.environ.get(k) for k in (
                "REASONING_EFFORT", "QWEN_REASONING_EFFORT", "QWEN_ENABLE_THINKING",
            )):
                think_kw = {"reasoning_effort": "off"}
            if think_kw.get("reasoning_effort") == "off":
                body.update(coding_sampling(self.info.model, thinking=False))
        # A fresh web build already has a separate planning pass. Keep reasoning
        # for unplanned work, edits, and explicit user settings.
        deepseek = cluster_prefix in _DEEPSEEK_PREFIXES or _thinking_family(self.info.model) == "deepseek_v41"
        direct_output = deepseek and (
            stage in ("plan_retry", "studio_direct")
            or (stage == "first_build" and opts.get("_planned_browser_build")
                and not opts.get("_p800_mode"))
        )
        direct_p800 = opts.get("_p800_mode") and not opts.get("_p800_retry") and (
            # Ergo supports a direct response in its native chat template. The
            # first control plan and implementation have a structured contract.
            (cluster_prefix == "MLX_ERGO_CLUSTER" and stage in {
                "p800_plan", "p800_probe", "p800_plan_retry", "p800_continue", "p800_build",
            })
            or (deepseek and stage == "p800_plan" and opts.get("_controls_only"))
            or (cluster_prefix in _DEEPSEEK_PREFIXES and (
                stage in ("p800_plan_retry", "p800_probe", "p800_continue", "p800_player_review")
                or (stage == "p800_build" and opts.get("_p800_player_edit"))
            ))
        )
        if cluster_prefix == "MLX_ERGO_CLUSTER" and opts.get("_p800_mode"):
            # Reformatting a control sequence or addressing a specific player
            # note does not need a second open-ended planning pass.
            # In a shared queue, a single retry can occupy both Macs for
            # tens of thousands of tokens without producing an edit.
            direct_p800 |= stage == "p800_probe" or bool(opts.get("_p800_player_edit")) or (
                bool(opts.get("_p800_batch")) and stage in {"p800_build", "p800_continue", "p800_plan_retry"}
            )
        if (direct_output or direct_p800) and not any(key in os.environ for key in (
            "REASONING_EFFORT", "QWEN_REASONING_EFFORT", "QWEN_ENABLE_THINKING",
        )):
            think_kw = {"enable_thinking": False}
        if think_kw:
            body["chat_template_kwargs"] = dict(think_kw)
            # llama.cpp defaults enable_thinking to true in auto mode.
            # Unbound rejects a conflicting off effort before generation.
            if self.info.model == UNBOUND_MODEL and managed_local_qwen(self.info):
                body["chat_template_kwargs"]["enable_thinking"] = think_kw.get("reasoning_effort") != "off"
            if "reasoning_effort" in think_kw and (not is_vllm or cluster_prefix in _DEEPSEEK_PREFIXES):
                body["reasoning_effort"] = think_kw["reasoning_effort"]
            if "enable_thinking" in think_kw and cluster_prefix in _DEEPSEEK_PREFIXES:
                body["enable_thinking"] = think_kw["enable_thinking"]

        if cluster_prefix == "MLX_ERGO_CLUSTER" and _ergo_batch_client.get():
            # Consumed by our scheduler before rendering the chat template.
            body.setdefault("chat_template_kwargs", {})["_suite_request"] = True
        # The browser planner requests structured tags only. On the local
        # servers, a separate build always follows planning. Ignore hidden reasoning.
        plan_only = (
            is_vllm and stage == "plan" and not opts.get("_p800_mode")
            and managed_local_qwen(self.info)
            and (self.info.model == UNBOUND_MODEL or heretic_forces_reasoning_off(self.info.model))
            and bool(messages) and messages[-1].get("role") == "user"
            and "Return only these tags. Keep the exact name" in str(messages[-1].get("content"))
        )
        saw_finish = False
        started = time.monotonic()
        parts: list[str] = []
        n_tokens = 0
        n_think = 0
        stalled = False
        looped = False
        crashed = False
        error_message: str | None = None
        stall_at: int | None = None
        prompt_tokens: int | None = None
        completion_tokens: int | None = None
        cached_prompt_tokens: int | None = None  # oMLX usage.prompt_tokens_details
        max_tokens_hit = False
        repeat = RepetitionDetector()
        deferred: set[tuple[str, str]] = set()
        loop_grace_reason = None
        prompt_eval_done_at: float | None = None
        _MLX_GENERATION_KICKOFF_SECONDS = 30.0
        # Activity-aware stall (mirrors in-process MLX): SSE prefill progress
        # lines reset the per-read wait_for but must NOT extend the quiet
        # window forever — tune_round1_r2 hung 2h+ on planning with only
        # stream_start in the trace while progress kept the socket alive.
        last_activity_at = started
        _line_poll_s = min(stall_seconds, 30.0)
        # BATTLEZO 20260904_095910: 1800 s at 0 tokens with the model already
        # resident. The quiet-window checks below live in the read-TIMEOUT
        # branch, so SSE keepalive lines (no digits → not progress) kept
        # wait_for from ever timing out and only the cold-load cap ended it.
        # First-token watchdog: runs every loop pass; keepalives do not count
        # as activity; fires only when /v1/models/status says loaded=true
        # (a genuine cold load still gets the full overall_seconds).
        first_token_watchdog_s = min(stall_seconds, _MLX_SERVER_FIRST_TOKEN_WATCHDOG_S)
        # Next monotonic time the loaded-status probe may run (re-armed
        # after a "not loaded" answer so a cold load is re-checked later).
        first_token_watchdog_next = started + first_token_watchdog_s

        if audit := getattr(self, "request_audit", None):
            audit(opts.get("_stage"), body)
        pending_read = None
        try:
            async with httpx.AsyncClient(
                base_url=self.info.endpoint, timeout=httpx.Timeout(None, connect=5.0),
            ) as client:
                async with client.stream(
                    "POST",
                    "/v1/chat/completions",
                    json=body,
                    headers={"accept": "text/event-stream"},
                ) as response:
                    # Read a 4xx/5xx body before the stream context closes.
                    # A bare status line hid oMLX "Model not found" (Donkey
                    # Kong 20261023: 404, UI then suggested a Metal cap).
                    if response.status_code >= 400:
                        try:
                            detail = (
                                (await response.aread()).decode(
                                    "utf-8", errors="replace"
                                )
                            ).strip()
                        except Exception:
                            detail = ""
                        if len(detail) > 800:
                            detail = detail[:800] + "…"
                        error_message = (
                            f"HTTP {response.status_code} from "
                            f"{self.info.endpoint}/v1/chat/completions"
                        )
                        if detail:
                            error_message = f"{error_message}: {detail}"
                        if cluster_prefix == "MLX_ERGO_CLUSTER" and "generation thread died" in detail:
                            return StreamResult(
                                "", 0, 0.0, True, connection_failed=True,
                                error_message="Ergo's generation worker stopped. The next request will reload both Macs.",
                            )
                        raise httpx.HTTPStatusError(
                            error_message,
                            request=response.request,
                            response=response,
                        )
                    response.raise_for_status()
                    ait = response.aiter_lines().__aiter__()
                    while True:
                        if cancel_event is not None and cancel_event.is_set():
                            stalled = True
                            stall_at = n_tokens
                            break
                        if (
                            n_tokens == 0
                            and n_think == 0
                            and time.monotonic() >= first_token_watchdog_next
                            and time.monotonic() - last_activity_at > first_token_watchdog_s
                        ):
                            first_token_watchdog_next = (
                                time.monotonic() + first_token_watchdog_s
                            )
                            if await self._model_reported_loaded():
                                stalled = True
                                stall_at = 0
                                error_message = (
                                    f"oMLX model loaded but emitted no tokens in "
                                    f"{first_token_watchdog_s:.0f}s (first-token watchdog)"
                                )
                                break
                        if (cluster and (n_tokens or n_think)
                                and time.monotonic() - last_activity_at > stall_seconds):
                            stalled = True
                            stall_at = n_tokens
                            error_message = f"Cluster stream quiet for {stall_seconds:g}s after generation began"
                            break
                        # overall_seconds is the MLX cold-load / no-output
                        # cap only. TUI + ollama + in-process MLX already
                        # refuse to cut a working stream (street-fighter
                        # 20260518_220003). oMLX still used this as a hard
                        # wall clock and killed GLM CoT at 1800s with GPU
                        # at 98% (BATTLEZO 20260904_095910). Keepalives
                        # every 10s are not output — n_think/n_tokens must
                        # both still be 0 to fire. (Merged 2026-09-11 with
                        # the MacBook first-token watchdog above: watchdog
                        # catches "loaded but silent", this catches cold load.)
                        if (
                            time.monotonic() - started > overall_seconds
                            and n_tokens == 0
                            and n_think == 0
                        ):
                            stalled = True
                            stall_at = n_tokens
                            error_message = (
                                f"mlx_lm.server exceeded overall timeout "
                                f"({overall_seconds:.0f}s) with no content "
                                "or thinking tokens"
                            )
                            break
                        try:
                            # Poll the same read. wait_for(__anext__) closes an async
                            # generator when prefill takes longer than one poll.
                            if pending_read is None:
                                pending_read = asyncio.ensure_future(ait.__anext__())
                            done, _ = await asyncio.wait((pending_read,), timeout=_line_poll_s)
                            if not done:
                                raise asyncio.TimeoutError
                            completed, pending_read = pending_read, None
                            line = completed.result()
                        except StopAsyncIteration:
                            # A failed MLX-LM generator can close an HTTP 200
                            # stream mid-edit without a protocol exception.
                            if cluster_prefix == "MLX_ERGO_CLUSTER" and not saw_finish:
                                crashed = True
                                error_message = "Ergo closed the response before its finish marker. The reply is incomplete."
                            break
                        except asyncio.TimeoutError:
                            # Must run on read timeout — after prefill the SSE
                            # socket goes quiet until tokens arrive; if generate
                            # wedged, no lines arrive and the old check below
                            # this block never ran (tune_round1_r3 hung 2.5m+).
                            if (
                                prompt_eval_done_at is not None
                                and n_tokens == 0
                                and n_think == 0
                                and time.monotonic() - prompt_eval_done_at
                                > _MLX_GENERATION_KICKOFF_SECONDS
                            ):
                                crashed = True
                                error_message = (
                                    "mlx_lm.server finished prompt eval but emitted "
                                    "no tokens (Metal OOM / generate thread crash?)"
                                )
                                stall_at = 0
                                break
                            if (
                                time.monotonic() - last_activity_at > stall_seconds
                                and n_tokens == 0
                                and n_think == 0
                            ):
                                stalled = True
                                stall_at = 0
                                error_message = (
                                    f"mlx_lm.server quiet for {stall_seconds:.0f}s "
                                    "before first token"
                                )
                                break
                            continue

                        if not line:
                            continue
                        if not line.startswith("data:"):
                            continue
                        payload = line[len("data:"):].lstrip()
                        if not payload:
                            continue
                        if payload == "[DONE]":
                            break
                        if payload.startswith(":"):
                            m = _MLX_PROGRESS_RE.search(payload)
                            if m:
                                cur, tot = int(m.group(1)), int(m.group(2))
                                last_activity_at = time.monotonic()
                                if on_progress is not None:
                                    try:
                                        on_progress("prompt_eval", cur, tot)
                                    except Exception:
                                        pass
                                if cur >= tot and prompt_eval_done_at is None:
                                    prompt_eval_done_at = time.monotonic()
                            continue
                        try:
                            chunk = json.loads(payload)
                        except json.JSONDecodeError:
                            continue
                        if chunk.get("error"):
                            crashed = True
                            error_message = "Model stream error: " + str(chunk["error"])[:500]
                            break
                        usage = chunk.get("usage")
                        if isinstance(usage, dict):
                            pt = usage.get("prompt_tokens")
                            ct = usage.get("completion_tokens")
                            if isinstance(pt, int):
                                prompt_tokens = pt
                            if isinstance(ct, int):
                                completion_tokens = ct
                            # KV prefix-cache hit size (OpenAI-compatible
                            # field; oMLX emits it when its tiered cache
                            # served part of the prompt). Absent → None.
                            cpt = _usage_cached_prompt_tokens(usage)
                            if cpt is not None:
                                cached_prompt_tokens = cpt
                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or {}
                        fr = choices[0].get("finish_reason")
                        saw_finish |= bool(fr)
                        if fr in ("length", "max_tokens"):
                            max_tokens_hit = True
                        # Hidden CoT is not parser-visible but must reset the
                        # stall clock (20260829_165958) and TUI think counter
                        # (BATTLEZO 20260904_095910 — GLM thinking looked like
                        # a dead 0-token stream).
                        think_piece = _delta_thinking_text(delta)
                        if think_piece:
                            last_activity_at = time.monotonic()
                            n_think += 1
                            if is_vllm and completion_tokens is not None:
                                think_piece = _CountedPiece(think_piece, completion_tokens)
                            _notify_thinking(on_token, think_piece)
                        piece = delta.get("content") or ""
                        if not piece:
                            continue
                        if plan_only and ">" in piece:
                            # A tag can span several SSE chunks. Close the HTTP
                            # stream once we know the extra file is out of scope.
                            plan = _completed_browser_plan("".join(parts) + piece)
                            if plan is not None:
                                parts = [plan]
                                break
                        parts.append(piece)
                        n_tokens += 1
                        last_activity_at = time.monotonic()
                        if on_token is not None:
                            try:
                                if is_vllm and completion_tokens is not None:
                                    piece = _CountedPiece(piece, completion_tokens)
                                on_token(piece)
                            except Exception:
                                pass
                        if repeat.feed(piece):
                            # Give a suspicious pattern inside an open document
                            # one chance to progress. The same pattern twice
                            # still stops a genuine runaway stream promptly.
                            signature = (repeat.stall_reason or "", repeat.loop_line or "")
                            if signature not in deferred and _should_grace_inline_data_bloat(
                                stall_reason=repeat.stall_reason,
                                assembled_text=_assistant_prefill_text(messages) + "".join(parts),
                                grace_already_used=bool(deferred),
                                completion_tokens=n_tokens,
                            ):
                                deferred.add(signature)
                                loop_grace_reason = f"{repeat.stall_reason}_unclosed_output_block"
                                repeat = RepetitionDetector()
                                continue
                            looped = True
                            stall_at = n_tokens
                            break
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            return StreamResult(
                "", 0, time.monotonic() - started, True,
                connection_failed=True,
                error_message=f"Could not connect to {self.info.endpoint}: {exc}",
            )
        except (httpx.HTTPError, OSError) as e:
            stalled = True
            crashed = True
            # Keep a body we already formatted (404 "Model not found").
            if not error_message:
                error_message = f"{type(e).__name__}: {e}"
            if stall_at is None:
                stall_at = n_tokens
        finally:
            if pending_read is not None:
                pending_read.cancel()
                await asyncio.gather(pending_read, return_exceptions=True)

        if (
            stalled
            and not crashed
            and prompt_eval_done_at is not None
            and n_tokens == 0
            and n_think == 0
        ):
            crashed = True
            if error_message is None:
                error_message = (
                    "mlx_lm.server stalled after prompt eval with no output tokens"
                )

        return StreamResult(
            text="".join(parts),
            tokens=n_tokens,
            duration_s=time.monotonic() - started,
            stalled=stalled or looped or crashed,
            stall_at_token=stall_at,
            looped=looped,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            crashed=crashed,
            error_message=error_message,
            loop_kind=repeat.stall_reason if looped else None,
            loop_line=repeat.loop_line if looped else None,
            loop_grace_used=bool(deferred),
            loop_grace_reason=loop_grace_reason,
            max_tokens_hit=max_tokens_hit,
            thinking_tokens=n_think,
            cached_prompt_tokens=cached_prompt_tokens,
        )

    async def _model_reported_loaded(self) -> bool:
        """True when the server lists this model `loaded=true`.

        Used by the first-token watchdog (BATTLEZO 20260904_095910). Plain
        mlx_lm.server has no /v1/models/status → [] → False → the watchdog
        never fires there and the cold-load cap applies as before.
        """
        try:
            ids = await asyncio.to_thread(
                omlx_list_loaded_model_ids, self.info.endpoint,
            )
        except Exception:
            return False
        want = omlx_api_model_id(self.info.model)
        return any(omlx_api_model_id(x) == want for x in ids)

    async def is_vlm(self) -> bool:
        """Same name classifier as /list [VLM]. Do not hardcode False.

        oMLX Flash-Next (Qwen3.8-Flash-Next) is a VLM; /list already
        badged it. Returning False here latched GameAgent._is_vlm and
        made /ref print "text-only" (trace runtime_modes.model_is_vlm=true,
        no vlm_detected).
        """
        return classify_model_modality(self.info.model) == "vlm"


# -----------------------------------------------------------------------------
# Cloud backends — OpenAI and Anthropic.
#
# Both read their API key from the environment at request time
# (OPENAI_API_KEY, ANTHROPIC_API_KEY). The key never enters BackendInfo,
# the trace log, or the message history. SDK calls also pull through
# the standard SDK env vars (OPENAI_BASE_URL, ANTHROPIC_BASE_URL) so
# proxies / Azure / Bedrock relays work without code changes.
#
# StreamResult fields populated:
#   text / tokens (chunk count) / duration_s / stalled / prompt_tokens /
#   completion_tokens.
# The richer Ollama-specific fields (looped, deliberated, crashed) stay
# False — those detectors live in ollama_io.py and don't translate.
# -----------------------------------------------------------------------------


def _limit_vllm_images(messages: list[dict]) -> list[dict]:
    """Keep the newest two screenshots across the entire request, preserving history."""
    remaining = 2
    result = []
    for msg in reversed(messages):
        parts = msg.get("content")
        if isinstance(parts, list):
            kept = []
            for part in reversed(parts):
                if isinstance(part, dict) and part.get("type") == "image_url":
                    if not remaining:
                        continue
                    remaining -= 1
                kept.append(part)
            msg = {**msg, "content": kept[::-1] or "[Earlier screenshot omitted]"}
        result.append(msg)
    return result[::-1]


def _openai_messages_with_images(messages: list[dict]) -> list[dict]:
    """Return messages with any attached PNG `images` folded into Chat
    Completions multimodal `content` parts.

    `run_visual_critic` passes screenshots as `{"role":"user",
    "content":prompt,"images":[png_bytes,...]}`. The Chat Completions API
    ignores the top-level `images` key, so without this conversion the
    vision model never sees the screenshot. Messages without images are
    passed through unchanged (the `images` key, if present and empty, is
    stripped so the API never sees an unknown field).
    """
    if not any(isinstance(m, dict) and m.get("images") for m in messages):
        return messages
    out: list[dict] = []
    for m in messages:
        if not isinstance(m, dict):
            out.append(m)
            continue
        imgs = m.get("images")
        if imgs and isinstance(imgs, (list, tuple)):
            parts: list[dict[str, Any]] = []
            text = m.get("content") or ""
            if text:
                parts.append({"type": "text", "text": text})
            for b in imgs:
                if isinstance(b, (bytes, bytearray)):
                    b64 = base64.b64encode(bytes(b)).decode("ascii")
                    parts.append({
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64}"},
                    })
            out.append({"role": m.get("role", "user"), "content": parts})
        else:
            # Drop a possibly-empty `images` key so the API sees a clean msg.
            out.append({k: v for k, v in m.items() if k != "images"})
    return out


class OpenAIBackend(Backend):
    """OpenAI Chat Completions backend. Streaming, async."""

    def __init__(self, info: BackendInfo) -> None:
        self.info = info
        try:
            from openai import AsyncOpenAI
        except ImportError as e:
            raise RuntimeError(
                "openai SDK not installed. Run: "
                ".venv/bin/pip install 'openai>=1.50'"
            ) from e
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Export it in your shell "
                "(or 1Password / Keychain) before starting chat.py."
            )
        # The SDK reads OPENAI_API_KEY + OPENAI_BASE_URL automatically.
        self._client = AsyncOpenAI()

    async def stream_chat(
        self,
        messages: list[dict],
        *,
        on_token: Callable[[str], None] | None = None,
        options: dict[str, Any] | None = None,
        keep_alive: float | str | None = None,
        stall_seconds: float = 600.0,
        overall_seconds: float = 1800.0,
        max_retries: int = 1,
        on_stall: Callable[[StreamResult, int], None] | None = None,
        on_progress: Callable[[str, int, int], None] | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> StreamResult:
        opts = dict(options or {})
        # Convert any attached PNG bytes (run_visual_critic passes
        # `images=[png,...]` on a message) into Chat Completions multimodal
        # content parts. The raw `images` key is not understood by the API
        # and was silently ignored, leaving the vision model blind (same
        # class of bug as the Anthropic path — trace 20260613_213711).
        norm_messages = _openai_messages_with_images(messages)
        params: dict[str, Any] = {
            "model": self.info.model,
            "messages": norm_messages,
            "stream": True,
            # include_usage gives us prompt/completion token counts in
            # the final chunk so the right-hand status panel can show
            # token spend (which is also $ spend for cloud backends).
            "stream_options": {"include_usage": True},
        }
        if "max_tokens" in opts:
            # GPT-5 and other reasoning-trained models prefer
            # max_completion_tokens. The legacy max_tokens still works
            # for non-reasoning models — try the new name first, fall
            # back on TypeError.
            params["max_completion_tokens"] = int(opts["max_tokens"])
        if "temperature" in opts:
            params["temperature"] = float(opts["temperature"])
        if "top_p" in opts:
            params["top_p"] = float(opts["top_p"])
        if "seed" in opts:
            params["seed"] = int(opts["seed"])

        parts: list[str] = []
        tokens = 0
        think_tokens = 0
        prompt_tokens: int | None = None
        completion_tokens: int | None = None
        t0 = time.monotonic()
        cancelled = False

        max_tokens_hit = False

        async def _run(call_params: dict[str, Any]) -> None:
            nonlocal tokens, think_tokens, prompt_tokens, completion_tokens, cancelled
            nonlocal max_tokens_hit
            stream = await self._client.chat.completions.create(**call_params)
            async for chunk in stream:
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    break
                if chunk.choices:
                    delta = chunk.choices[0].delta
                    think_piece = _delta_thinking_text(delta)
                    if think_piece:
                        think_tokens += 1
                        _notify_thinking(on_token, think_piece)
                    piece = getattr(delta, "content", None)
                    if piece:
                        parts.append(piece)
                        tokens += 1
                        if on_token is not None:
                            on_token(piece)
                    # OpenAI Chat Completions: finish_reason on the
                    # final chunk's choice. "length" means we hit
                    # max_completion_tokens; the model would have kept
                    # going. Routed by the agent to a "your reply was
                    # capped, emit a smaller change" coach.
                    fr = getattr(chunk.choices[0], "finish_reason", None)
                    if fr == "length":
                        max_tokens_hit = True
                usage = getattr(chunk, "usage", None)
                if usage is not None:
                    prompt_tokens = getattr(usage, "prompt_tokens", None)
                    completion_tokens = getattr(usage, "completion_tokens", None)

        try:
            await _run(params)
        except TypeError as e:
            # Older model API surface — retry without max_completion_tokens
            # by swapping it back to the legacy max_tokens key.
            if "max_completion_tokens" in params and "max_completion_tokens" in str(e):
                params["max_tokens"] = params.pop("max_completion_tokens")
                try:
                    await _run(params)
                except Exception as e2:
                    err_payload = f"{type(e2).__name__}: {e2}"
                    print(
                        f"openai stream_chat error: {err_payload}",
                        file=sys.stderr,
                    )
                    # Phase 5a: real crash, not a stall. Lets the agent
                    # route to fallback / retry rather than synthesizing
                    # a misleading "stalled at <stall_seconds>s" message.
                    return StreamResult(
                        text="".join(parts),
                        tokens=tokens,
                        duration_s=time.monotonic() - t0,
                        stalled=False,
                        crashed=True,
                        error_message=err_payload,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        thinking_tokens=think_tokens,
                    )
            else:
                raise
        except Exception as e:
            # Connection / auth / quota / timeout errors come through
            # here. Surface the real exception class + message to
            # stderr so callers can diagnose without enabling debug
            # logging — 429 insufficient_quota is a billing fix, 401
            # is a key fix.
            err_payload = f"{type(e).__name__}: {e}"
            print(
                f"openai stream_chat error: {err_payload}",
                file=sys.stderr,
            )
            # Phase 5a: real crash, not a stall (see Anthropic note).
            return StreamResult(
                text="".join(parts),
                tokens=tokens,
                duration_s=time.monotonic() - t0,
                stalled=False,
                crashed=True,
                error_message=err_payload,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                thinking_tokens=think_tokens,
            )

        return StreamResult(
            text="".join(parts),
            tokens=tokens,
            duration_s=time.monotonic() - t0,
            stalled=cancelled,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            max_tokens_hit=max_tokens_hit,
            thinking_tokens=think_tokens,
        )

    async def is_vlm(self) -> bool:
        # GPT-4o / GPT-4.1 / GPT-5 all support vision input. The agent
        # gates screenshot inclusion on this flag.
        return True

    async def close(self) -> None:
        try:
            await self._client.close()
        except Exception:
            pass


def _anthropic_prepare_messages(
    messages: list[dict],
) -> tuple[str | None, list[dict[str, str]]]:
    """Split system prompts from history and sanitize for Anthropic API rules.

    Belt-and-suspenders safety net for tag-opener assistant prefill:
    newer Claude models (Opus 4.7+) hard-reject ANY trailing assistant
    message — they require the final message to be from the user. The
    agent-level fix in `agent._stream()` folds tag prefills into the
    last user message for backend=anthropic. If a caller forgets that,
    this layer detects a SHORT tag-opener assistant turn and folds it
    into the preceding user message here instead of letting the API
    return a 400 'does not support assistant message prefill'.
    """
    system_parts: list[str] = []
    msgs: list[dict[str, Any]] = []
    for m in messages:
        role = m.get("role")
        content = m.get("content", "")
        if role == "system":
            if content:
                system_parts.append(content)
            continue
        # Convert any attached PNG bytes (run_visual_critic passes
        # `images=[png,...]` on the message) into Anthropic vision content
        # blocks. Without this the `images` key was silently dropped and the
        # critic model received text only — it then truthfully replied "no
        # screenshot was provided" and the blind verdict was parsed as real
        # failures (trace 20260613_213711, Opus 4.8). Image blocks first,
        # then the text prompt, matching vision_judge._png_block's shape.
        imgs = m.get("images")
        if imgs and isinstance(imgs, (list, tuple)):
            blocks: list[dict[str, Any]] = []
            for b in imgs:
                if isinstance(b, (bytes, bytearray)):
                    blocks.append({
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": base64.standard_b64encode(bytes(b)).decode("ascii"),
                        },
                    })
            if blocks:
                new_content: list[dict[str, Any]] = list(blocks)
                if content:
                    new_content.append({"type": "text", "text": content})
                msgs.append({"role": role, "content": new_content})
                continue
        msgs.append({"role": role, "content": content})
    system_text = "\n\n".join(system_parts).strip() or None

    # Safety-net fold: trailing assistant tag opener -> user format hint.
    # Trigger ONLY when the trailing assistant message looks like a bare
    # tag opener (short + starts with `<`). Longer assistant content is
    # a real model reply we must preserve verbatim.
    if (
        len(msgs) >= 2
        and msgs[-1].get("role") == "assistant"
        and msgs[-2].get("role") == "user"
        # Only fold when the user content is plain text — a user message
        # carrying vision content blocks (list) is never a tag-opener case.
        and isinstance(msgs[-2].get("content"), str)
        and isinstance(msgs[-1].get("content"), str)
    ):
        tail = str(msgs[-1].get("content") or "").rstrip()
        looks_like_opener = (
            tail.startswith("<")
            and len(tail) <= 200
            # First non-space line should be the bare opener.
            and tail.split("\n", 1)[0].strip().endswith(">")
        )
        if looks_like_opener:
            first_line = tail.split("\n", 1)[0].strip()
            hint = (
                "\n\nFORMAT: begin your reply with exactly `"
                + first_line
                + "` (no prose before it; no extra whitespace)."
            )
            user_content = str(msgs[-2].get("content") or "")
            msgs[-2] = {
                "role": "user",
                "content": user_content + hint,
            }
            msgs = msgs[:-1]
            return system_text, msgs

    # Fix-mode assistant prefill ends with "\n" (e.g. "<diagnose>\n"); Anthropic
    # 400s when the final assistant turn has trailing whitespace.
    if msgs and msgs[-1].get("role") == "assistant":
        msgs[-1] = {
            "role": "assistant",
            "content": str(msgs[-1].get("content") or "").rstrip(),
        }
    return system_text, msgs


class AnthropicBackend(Backend):
    """Anthropic Messages backend. Streaming, async."""

    def __init__(self, info: BackendInfo) -> None:
        self.info = info
        try:
            from anthropic import AsyncAnthropic
        except ImportError as e:
            raise RuntimeError(
                "anthropic SDK not installed. Run: "
                ".venv/bin/pip install 'anthropic>=0.40'"
            ) from e
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Export it in your shell "
                "(or 1Password / Keychain) before starting chat.py."
            )
        self._client = AsyncAnthropic()

    async def stream_chat(
        self,
        messages: list[dict],
        *,
        on_token: Callable[[str], None] | None = None,
        options: dict[str, Any] | None = None,
        keep_alive: float | str | None = None,
        stall_seconds: float = 600.0,
        overall_seconds: float = 1800.0,
        max_retries: int = 1,
        on_stall: Callable[[StreamResult, int], None] | None = None,
        on_progress: Callable[[str, int, int], None] | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> StreamResult:
        system_text, msgs = _anthropic_prepare_messages(messages)

        opts = dict(options or {})
        # Anthropic max_tokens is REQUIRED.
        #
        # 8192 was the original default — and the DK trace
        # 20260513_135011 burned 3 consecutive iters (iter 1/2/3) on
        # truncated <html_file> rewrites where Claude generated exactly
        # 8192 completion tokens and got cut off mid-document. Iter 1
        # was a 17,654-byte stream missing every closing tag.
        # Sonnet 4.6 supports 64K output, Opus 4.8 supports 32K. 32768
        # is the safe-everywhere ceiling for "write a full HTML game
        # file in one go" and covers ~120 KB of output. Override via
        # options["max_tokens"] or env ANTHROPIC_MAX_TOKENS for runs
        # that need to push higher (Sonnet) or lower (rate-limit
        # mitigation).
        env_cap = os.environ.get("ANTHROPIC_MAX_TOKENS", "").strip()
        try:
            env_max = int(env_cap) if env_cap else 0
        except ValueError:
            env_max = 0
        default_max = env_max if env_max > 0 else 32768
        max_tok = int(opts.get("max_tokens") or default_max)
        kwargs: dict[str, Any] = {
            "model": self.info.model,
            "messages": msgs,
            "max_tokens": max_tok,
        }
        if system_text:
            kwargs["system"] = system_text
        if "temperature" in opts:
            kwargs["temperature"] = float(opts["temperature"])
        if "top_p" in opts:
            kwargs["top_p"] = float(opts["top_p"])

        parts: list[str] = []
        tokens = 0
        prompt_tokens: int | None = None
        completion_tokens: int | None = None
        t0 = time.monotonic()
        cancelled = False

        max_tokens_hit = False

        async def _run_anthropic(call_kwargs: dict[str, Any]) -> None:
            nonlocal tokens, prompt_tokens, completion_tokens, cancelled
            nonlocal max_tokens_hit
            async with self._client.messages.stream(**call_kwargs) as stream:
                async for piece in stream.text_stream:
                    if cancel_event is not None and cancel_event.is_set():
                        cancelled = True
                        break
                    if piece:
                        parts.append(piece)
                        tokens += 1
                        if on_token is not None:
                            on_token(piece)
                if not cancelled:
                    final = await stream.get_final_message()
                    usage = getattr(final, "usage", None)
                    if usage is not None:
                        prompt_tokens = getattr(usage, "input_tokens", None)
                        completion_tokens = getattr(usage, "output_tokens", None)
                    # Capture the cut-by-API signal. The Anthropic SDK
                    # exposes `stop_reason` on the final message; the
                    # value "max_tokens" means we hit the cap and the
                    # model would have kept going. Distinct from
                    # "end_turn" (natural finish) or "stop_sequence".
                    stop = getattr(final, "stop_reason", None)
                    if stop == "max_tokens":
                        max_tokens_hit = True

        try:
            await _run_anthropic(kwargs)
        except Exception as e:
            # Some Claude models (Opus 4.x reasoning class) reject
            # `temperature` with a 400 — auto-retry once with the
            # parameter dropped before bubbling the error up.
            msg = str(e).lower()
            if "temperature" in msg and "temperature" in kwargs:
                kwargs.pop("temperature", None)
                try:
                    parts.clear()
                    tokens = 0
                    await _run_anthropic(kwargs)
                except Exception as e2:
                    err_payload = f"{type(e2).__name__}: {e2}"
                    print(
                        f"anthropic stream_chat error: {err_payload}",
                        file=sys.stderr,
                    )
                    return StreamResult(
                        text="".join(parts),
                        tokens=tokens,
                        duration_s=time.monotonic() - t0,
                        stalled=False,
                        crashed=True,
                        error_message=err_payload,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                    )
            else:
                # Phase 5a: mark this as a real CRASH, not a stall, so
                # the agent can route to the fallback / retry path.
                # Trace 2 (chess 20260522_104235) had Anthropic raise in
                # 0.48s and the agent reported "stalling at 600s" because
                # this branch returned `stalled=True` with no error_message.
                err_payload = f"{type(e).__name__}: {e}"
                print(
                    f"anthropic stream_chat error: {err_payload}",
                    file=sys.stderr,
                )
                return StreamResult(
                    text="".join(parts),
                    tokens=tokens,
                    duration_s=time.monotonic() - t0,
                    stalled=False,
                    crashed=True,
                    error_message=err_payload,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                )

        return StreamResult(
            text="".join(parts),
            tokens=tokens,
            duration_s=time.monotonic() - t0,
            stalled=cancelled,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            max_tokens_hit=max_tokens_hit,
        )

    async def is_vlm(self) -> bool:
        # All Claude 4.x models accept images.
        return True

    async def close(self) -> None:
        try:
            await self._client.close()
        except Exception:
            pass


# -----------------------------------------------------------------------------
# Detection.
# -----------------------------------------------------------------------------


HERETIC_MODEL = "Qwen4-35B-A3B-Heretic-Q6_K"
HERETIC_URL = "http://127.0.0.1:8017"
HERETIC_SERVICE = "qwen4-heretic.service"
HERETIC_DIR = Path(os.getenv("QWEN4_HERETIC_DIR") or (
    Path("/run/media") / Path.home().name / "data/Models_Transformer/Qwen4-35B-A3B-Heretic"
))


UNBOUND_MODEL = "Qwen4-35B-A3B-Unbound-v2-Q8_0"
UNBOUND_URL = "http://127.0.0.1:8018"
UNBOUND_SERVICE = "qwen4-unbound.service"
LOCAL_QWEN = {
    HERETIC_MODEL: (HERETIC_URL, HERETIC_SERVICE),
    UNBOUND_MODEL: (UNBOUND_URL, UNBOUND_SERVICE),
}


def heretic_configured() -> bool:
    return sys.platform.startswith("linux") and (Path.home() / ".config/systemd/user" / HERETIC_SERVICE).is_file()


def heretic_ready() -> bool:
    data = _http_get_json(HERETIC_URL + "/v1/models", timeout=0.5)
    return isinstance(data, dict) and HERETIC_MODEL in _ids_from_models_payload(data)


def local_qwen_configured(model: str) -> bool:
    if model == HERETIC_MODEL:
        return heretic_configured()
    return (model == UNBOUND_MODEL and sys.platform.startswith("linux")
            and (Path.home() / ".config/systemd/user" / UNBOUND_SERVICE).is_file())


def managed_local_qwen(info: BackendInfo | None) -> bool:
    model = getattr(info, "model", None)
    return bool(getattr(info, "name", None) == "vllm" and model in LOCAL_QWEN
                and info.endpoint == LOCAL_QWEN[model][0] and local_qwen_configured(model))


def heretic_forces_reasoning_off(model: str | None) -> bool:
    """True only when this Heretic llama-server was launched with --reasoning off.

    Other machines never have this alias or active.json, so their Qwen4
    thinking settings stay unchanged.
    """
    if (model or "").strip() != HERETIC_MODEL:
        return False
    try:
        args = json.loads((HERETIC_DIR / "active.json").read_text())
    except (OSError, ValueError, TypeError):
        return False
    if not isinstance(args, list):
        return False
    tokens = [str(item) for item in args]
    for i, token in enumerate(tokens):
        if token == "--reasoning" and i + 1 < len(tokens) and tokens[i + 1] == "off":
            return True
        if token in ("--reasoning-off", "--no-reasoning"):
            return True
    return False


def vllm_model_is_loaded(model: str) -> bool:
    """True when the named vLLM/Heretic server currently serves this id."""
    name = (model or "").strip()
    if not name:
        return False
    endpoint = vllm_model_url(name)
    if not endpoint:
        return False
    data = _http_get_json(f"{endpoint}/v1/models", timeout=0.5)
    return isinstance(data, dict) and name in _ids_from_models_payload(data)


def stop_idle_local_qwen(model: str) -> bool:
    """Release only our own idle service. Leave active and unknown endpoints alone."""
    if not local_qwen_configured(model):
        return False
    url, unit = LOCAL_QWEN[model]
    if subprocess.run(["systemctl", "--user", "is-active", "--quiet", unit]).returncode:
        return False
    slots = _http_get_json(url + "/slots", timeout=2)
    if not isinstance(slots, list) or not slots or any(
        not isinstance(slot, dict) or slot.get("is_processing") is not False for slot in slots
    ) or not vllm_model_is_loaded(model):
        raise RuntimeError(f"{model} is busy or starting. Wait for the active request to finish.")
    subprocess.run(["systemctl", "--user", "stop", unit], check=True)
    return True


def prepare_local_qwen(model: str) -> None:
    """Load the selected local weights on demand after media or a model change."""
    if not local_qwen_configured(model):
        raise RuntimeError(f"Local service unavailable for {model}")
    if vllm_model_is_loaded(model):
        return
    if model == HERETIC_MODEL and not (HERETIC_DIR / "installed").exists():
        raise RuntimeError(f"Qwen4 Heretic installation is incomplete. Check {HERETIC_DIR / 'server.log'}")
    for other in LOCAL_QWEN:
        if other != model:
            stop_idle_local_qwen(other)
    _, unit = LOCAL_QWEN[model]
    subprocess.run(["systemctl", "--user", "start", unit], check=True)
    for _ in range(600):
        if vllm_model_is_loaded(model):
            return
        if subprocess.run(["systemctl", "--user", "is-active", "--quiet", unit]).returncode:
            break
        time.sleep(1)
    raise RuntimeError(f"{model} did not start. Check {unit} and its server.log.")


def vllm_model_url(model: str, slot: int = 1) -> str:
    if local_qwen_configured(model):
        return LOCAL_QWEN[model][0]
    return vllm_endpoint_url(slot)


def vllm_endpoint_url(slot: int = 1) -> str:
    primary = os.environ.get("VLLM_SERVER_URL", "").strip().rstrip("/")
    if slot == 1:
        return primary
    return os.environ.get(f"VLLM_SERVER_URL{slot}", "").strip().rstrip("/") or primary


_ADA_MODEL = "Qwen4-35B-A3B-FP8"
_ADA_ENDPOINT = "http://127.0.0.1:8014"


def managed_ada_model(model: str, endpoint: str) -> bool:
    return (
        sys.platform.startswith("linux")
        and os.environ.get("AGENT_MANAGE_ADA_QWEN4") == "1"
        and model == _ADA_MODEL
        and endpoint.rstrip("/") == _ADA_ENDPOINT
    )


def managed_ada_batch(model: str | None, endpoint: str) -> bool:
    return bool(endpoint) and managed_ada_model(model or _ADA_MODEL, endpoint)


def p800_batch_parallelism(model: str | None, endpoint: str) -> int:
    if managed_ada_batch(model, endpoint):
        return 8
    if endpoint_is_omlx(endpoint) or (model and _mlx_cluster_prefix(model, endpoint)):
        return 6
    if endpoint and any(
        os.getenv(f"{prefix}_URL", "").rstrip("/") == endpoint.rstrip("/")
        and (not model or model == os.getenv(f"{prefix}_CHECKPOINT"))
        for prefix in _MLX_CLUSTER_PREFIXES
    ):
        return 6
    return 3


def prepare_ada_model() -> None:
    """Start the local service on demand and reuse its current serving profile."""
    import fcntl
    import hashlib
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    launcher = root / "scripts" / "serve_qwen4_ada.sh"
    profile = hashlib.sha256(launcher.read_bytes()).hexdigest()
    service = "agent-learning-qwen4.service"
    ctl = ["systemctl", "--user"]
    with (root / ".venv" / ".qwen4-start.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        pid = subprocess.check_output(
            [*ctl, "show", service, "-p", "MainPID", "--value"], text=True
        ).strip()
        try:
            environment = Path(f"/proc/{int(pid)}/environ").read_bytes().split(b"\0")
        except (OSError, ValueError):
            environment = []
        expected = f"AGENT_QWEN4_PROFILE_HASH={profile}".encode()
        if expected not in environment:
            # The desktop session can mount removable media even when the
            # background systemd user service has no authentication agent.
            drive = Path("/dev/disk/by-label/data")
            if (not pid or pid == "0") and drive.is_block_device() and not os.getenv("QWEN4_MODEL_DIR"):
                mount = Path("/run/media") / Path.home().name / "data"
                if not mount.is_mount():
                    subprocess.run(["udisksctl", "mount", "-b", str(drive), "--no-user-interaction"], check=True)
            subprocess.run([*ctl, "restart" if environment else "start", service], check=True)
        deadline = time.monotonic() + 900
        while time.monotonic() < deadline:
            reply = _http_get_json(_ADA_ENDPOINT + "/v1/models", timeout=1)
            if isinstance(reply, dict) and _ADA_MODEL in _ids_from_models_payload(reply):
                return
            state = subprocess.check_output(
                [*ctl, "show", service, "-p", "ActiveState", "--value"], text=True
            ).strip()
            if state in ("failed", "inactive"):
                raise RuntimeError("The local Qwen4 server stopped during startup.")
            time.sleep(1)
        raise RuntimeError("The local Qwen4 server did not finish starting.")


def list_vllm_inventory() -> list[BackendInfo]:
    endpoint = vllm_endpoint_url()
    if not endpoint:
        return []
    result = _http_get_json(f"{endpoint}/v1/models", timeout=1.0)
    rows = result.get("data", []) if isinstance(result, dict) else []
    available = [
        BackendInfo("vllm", row["id"], "local vLLM server", endpoint, row.get("max_model_len"))
        for row in rows if isinstance(row, dict) and row.get("id")
    ]
    if managed_ada_model(_ADA_MODEL, endpoint) and not any(row.model == _ADA_MODEL for row in available):
        available.append(BackendInfo("vllm", _ADA_MODEL, "installed on Ada", endpoint, 382976))
    return available



def detect_backend(prefer: str | None = None) -> BackendInfo:
    """Resolve which LLM daemon to use.

    Resolution order: non-empty ``prefer`` argument, else ``LLM_BACKEND`` env,
    else platform default (``mlx`` on macOS, ``auto`` on other platforms).

    Effective preference string:
      "auto"        — prefer a configured vLLM server, then a ready Heretic
                      Qwen4 on :8017, then MLX, then Ollama.
      "vllm"        — use the configured vLLM server.
      "ollama"      — force Ollama; raise if unreachable.
      "mlx"         — force MLX; raise if unreachable.

    Set ``LLM_BACKEND=auto`` on a Mac (or pass ``prefer=\"auto\"``) to probe
    both daemons instead of defaulting to MLX.
    """
    default_pref = "mlx" if sys.platform == "darwin" else "auto"
    prefer = (prefer or os.environ.get("LLM_BACKEND") or default_pref).strip().lower()

    if prefer in ("auto", "vllm"):
        available = list_vllm_inventory()
        if available:
            return available[0]
        if prefer == "auto" and local_qwen_configured(UNBOUND_MODEL) and vllm_model_is_loaded(UNBOUND_MODEL):
            return BackendInfo("vllm", UNBOUND_MODEL, "loaded Qwen4 Unbound v2", UNBOUND_URL)
        # COMMENT: Heretic lives on :8017 and is not VLLM_SERVER_URL.
        # ASTEROI3 20261225: /models starred loaded Qwen4, then auto
        # fell through to Ollama gemma. Prefer the resident Heretic
        # before Ollama. heretic_configured() is Linux-only, so Macs
        # keep the MLX default.
        if prefer == "auto" and heretic_configured() and heretic_ready():
            return BackendInfo(
                "vllm", HERETIC_MODEL,
                "loaded Qwen4 Heretic on :8017", HERETIC_URL,
            )
        if prefer == "vllm":
            raise RuntimeError("No vLLM model available at VLLM_SERVER_URL.")

    if prefer == "ollama":
        info = _try_ollama_with_loaded() or _ollama_full_fallback()
        if info is None:
            raise RuntimeError(
                "LLM_BACKEND=ollama but no model is loaded and /api/tags is unreachable. "
                "Start ollama and `ollama run <model>` first."
            )
        return info

    if prefer == "mlx":
        info = _try_mlx()
        if info is None:
            if _mlx_server_mode_requested():
                raise RuntimeError(
                    "MLX server mode selected but mlx_lm.server is not reachable.\n"
                    f"Start it with: mlx_lm.server --model <path> --port 8080\n"
                    f"Or set MLX_SERVER_URL (currently {_mlx_server_endpoint_url()!r})."
                )
            raise RuntimeError(
                "MLX backend selected but no MLX model could be resolved.\n"
                "Set MLX_MODEL=<path-or-id> to point at a downloaded MLX "
                "model, or place a model under ~/MLX_Models/ so it's "
                "auto-discovered."
            )
        return info

    if prefer == "mlx-server":
        info = _try_mlx_server()
        if info is None:
            raise RuntimeError(
                "LLM_BACKEND=mlx-server but mlx_lm.server is not reachable.\n"
                f"Start it with: mlx_lm.server --model <path> --port 8080\n"
                f"Endpoint probed: {_mlx_server_endpoint_url()!r}"
            )
        return info

    if prefer in ("openai", "oai"):
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError(
                "LLM_BACKEND=openai but OPENAI_API_KEY is not set. "
                "Export it in your shell first."
            )
        return BackendInfo(
            name="openai",
            model=_openai_default_model(),
            source="LLM_BACKEND=openai (OPENAI_API_KEY set)",
            endpoint="https://api.openai.com",
        )

    if prefer in ("anthropic", "claude"):
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError(
                "LLM_BACKEND=anthropic but ANTHROPIC_API_KEY is not set. "
                "Export it in your shell first."
            )
        return BackendInfo(
            name="anthropic",
            model=_anthropic_default_model(),
            source="LLM_BACKEND=anthropic (ANTHROPIC_API_KEY set)",
            endpoint="https://api.anthropic.com",
        )

    # Auto: probe both, prefer whichever has a loaded model. MLX wins ties.
    mlx_info = _try_mlx()
    ollama_info = _try_ollama_with_loaded()
    if mlx_info is not None:
        return mlx_info
    if ollama_info is not None:
        return ollama_info
    # Nothing loaded — fall back to ollama with /api/tags.
    fallback = _ollama_full_fallback()
    if fallback is not None:
        return fallback
    raise RuntimeError(
        "No LLM backend reachable. Either:\n"
        "  • Start Ollama: `ollama run <model>`  (port 11434), or\n"
        "  • Set MLX_MODEL=<path> to a local MLX model, or place one "
        "under ~/MLX_Models/."
    )


def make_backend(info: BackendInfo) -> Backend:
    if info.name == "vllm":
        return MLXServerBackend(info)
    if info.name == "ollama":
        return OllamaBackend(info)
    if info.name == "mlx":
        if cluster_endpoint := mlx_cluster_endpoint(info.model):
            return MLXServerBackend(replace(info, endpoint=cluster_endpoint))
        # BATTLEZ2 20260904_094928: detect_backend handed GLM-5.3 with
        # endpoint=in-process → mlx_lm "glm5_next not supported", 0 tokens.
        if requires_omlx_server(info.model):
            ep = (info.endpoint or "").strip()
            if not ep or ep == _MLX_IN_PROCESS_ENDPOINT:
                info = replace(
                    info,
                    model=omlx_api_model_id(info.model),
                    endpoint=omlx_default_endpoint(),
                )
            else:
                info = replace(info, model=omlx_api_model_id(info.model))
            return MLXServerBackend(info)
        ep = (info.endpoint or "").strip()
        if ep and ep != _MLX_IN_PROCESS_ENDPOINT:
            return MLXServerBackend(info)
        return MLXBackend(info)
    if info.name == "openai":
        return OpenAIBackend(info)
    if info.name == "anthropic":
        return AnthropicBackend(info)
    raise ValueError(f"unknown backend: {info.name!r}")


# Endpoint sentinels for cloud backends. The cloud SDKs ignore these —
# the real base URL comes from OPENAI_BASE_URL / ANTHROPIC_BASE_URL env
# vars if set, otherwise the SDK default. The string just keeps
# BackendInfo's endpoint field non-empty so existing UI strings work.
_OPENAI_ENDPOINT = "https://api.openai.com"
_ANTHROPIC_ENDPOINT = "https://api.anthropic.com"


def openai_endpoint_url() -> str:
    return _OPENAI_ENDPOINT


def anthropic_endpoint_url() -> str:
    return _ANTHROPIC_ENDPOINT


def list_openai_inventory() -> tuple[list[str], str | None]:
    """(available_models, default_or_None) — for /list display.

    Empty when OPENAI_API_KEY is not set, so the TUI hides the entries
    instead of dangling unusable picks. Prefers the newest flagship id
    from GET /v1/models (metadata only, cached for the process). Falls
    back to `_OPENAI_DEFAULT_MODEL` when the list is unreachable.
    Pin with OPENAI_MODEL if you do not want the live pick.
    """
    if not os.environ.get("OPENAI_API_KEY"):
        return [], None
    default = _openai_default_model()
    return [default], default


def list_anthropic_inventory() -> tuple[list[str], str | None]:
    """Mirror of list_openai_inventory for Anthropic / Claude.

    /list stays two rows: newest Fable + newest Opus (coding default).
    Short aliases (`fable`, `opus`, `sonnet`) resolve via
    resolve_cloud_alias(). Pin with ANTHROPIC_MODEL for the default.
    """
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return [], None
    ids = _fetch_anthropic_model_ids() or []
    fable = _pick_newest_anthropic_family(ids, "fable") or _ANTHROPIC_MODELS[0]
    opus = _anthropic_default_model()
    models = [fable]
    if opus not in models:
        models.append(opus)
    return models, opus


# Short TUI aliases → Claude family or OpenAI flagship/mini. Full ids
# (claude-fable-5-1, gpt-5.6-sol) pass through unchanged.
_CLOUD_ALIAS_FAMILY: dict[str, str] = {
    "claude": "sonnet",  # /check reviewer — keep the cheap family
    "sonnet": "sonnet",
    "opus": "opus",
    "fable": "fable",
    "haiku": "haiku",
    "gpt": "openai_flagship",
    "openai": "openai_flagship",
    "gpt5": "openai_flagship",
    "gpt-5-mini": "openai_mini",
    "gpt5-mini": "openai_mini",
}

# Process cache for GET /v1/models. None = fetch failed (do not retry
# every /list). Missing key = not attempted yet.
_CLOUD_MODEL_IDS_CACHE: dict[str, list[str] | None] = {}

_OPENAI_SKIP_SUBSTR: tuple[str, ...] = (
    "embedding", "whisper", "tts", "dall-e", "dalle", "realtime",
    "audio", "transcribe", "search", "moderation", "davinci",
    "babbage", "ada", "sora", "gpt-image", "computer-use",
)


def _ids_from_models_payload(data: Any) -> list[str]:
    if not isinstance(data, dict):
        return []
    out: list[str] = []
    for row in data.get("data") or []:
        if isinstance(row, dict):
            mid = (row.get("id") or "").strip()
            if mid:
                out.append(mid)
        elif isinstance(row, str) and row.strip():
            out.append(row.strip())
    return out


def _is_dated_model_snapshot(mid: str) -> bool:
    low = mid.lower()
    return bool(
        re.search(r"-\d{8}$", low) or re.search(r"-\d{4}-\d{2}-\d{2}$", low)
    )


def _pick_newest_anthropic_family(ids: list[str], family: str) -> str | None:
    """Newest claude-{family}-* id. Prefer alias ids over dated snapshots."""
    family = (family or "").strip().lower()
    if not family or not ids:
        return None
    prefix = f"claude-{family}-"
    matched = [
        mid for mid in ids
        if mid.lower().startswith(prefix) or mid.lower() == f"claude-{family}"
    ]
    if not matched:
        return None

    def _key(mid: str) -> tuple:
        rest = mid.lower().split(prefix, 1)[-1] if prefix in mid.lower() else ""
        nums = tuple(int(x) for x in re.findall(r"\d+", rest))
        return (0 if _is_dated_model_snapshot(mid) else 1, nums)

    return max(matched, key=_key)


def _gpt_version_tuple(mid: str) -> tuple[int, ...]:
    m = re.match(r"gpt-(\d+(?:\.\d+)*)", mid.lower())
    if not m:
        return (0,)
    return tuple(int(x) for x in m.group(1).split("."))


def _openai_flagship_tier_rank(mid: str) -> int:
    """Prefer gpt-5.6 (alias) over gpt-5.6-sol; skip mini/terra/luna."""
    low = mid.lower()
    if _is_dated_model_snapshot(low):
        return -10
    if any(tok in low for tok in ("-mini", "-nano", "-luna", "-terra", "-codex")):
        return -5
    rest = re.sub(r"^gpt-\d+(?:\.\d+)*", "", low)
    if rest == "":
        return 3
    if rest == "-sol":
        return 2
    return 0


def _pick_openai_flagship(ids: list[str]) -> str | None:
    """Newest GPT chat flagship. Skips embeddings/audio/mini/terra/luna."""
    cands: list[str] = []
    for mid in ids:
        low = mid.lower()
        if not low.startswith("gpt-"):
            continue
        if any(s in low for s in _OPENAI_SKIP_SUBSTR):
            continue
        cands.append(mid)
    if not cands:
        return None
    return max(cands, key=lambda m: (_gpt_version_tuple(m), _openai_flagship_tier_rank(m)))


def _pick_openai_mini(ids: list[str]) -> str | None:
    cands = [
        mid for mid in ids
        if mid.lower().startswith("gpt-")
        and "-mini" in mid.lower()
        and "codex-mini" not in mid.lower()
        and not _is_dated_model_snapshot(mid)
    ]
    if not cands:
        return None
    return max(cands, key=_gpt_version_tuple)


def _http_get_json_auth(
    url: str, headers: dict[str, str], timeout: float = 2.5,
) -> Any:
    """Authenticated GET. Fail-soft like `_http_get_json` — never raises."""
    try:
        req = urllib.request.Request(url, method="GET", headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError, ValueError):
        return None


def _fetch_openai_model_ids() -> list[str] | None:
    if "openai" in _CLOUD_MODEL_IDS_CACHE:
        return _CLOUD_MODEL_IDS_CACHE["openai"]
    # Pytest stays offline; tests mock this helper when they need live picks.
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return None
    key = (os.environ.get("OPENAI_API_KEY") or "").strip()
    if not key:
        return None
    data = _http_get_json_auth(
        "https://api.openai.com/v1/models",
        {"Authorization": f"Bearer {key}"},
    )
    ids = _ids_from_models_payload(data)
    _CLOUD_MODEL_IDS_CACHE["openai"] = ids or None
    return _CLOUD_MODEL_IDS_CACHE["openai"]


def _fetch_anthropic_model_ids() -> list[str] | None:
    if "anthropic" in _CLOUD_MODEL_IDS_CACHE:
        return _CLOUD_MODEL_IDS_CACHE["anthropic"]
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return None
    key = (os.environ.get("ANTHROPIC_API_KEY") or "").strip()
    if not key:
        return None
    data = _http_get_json_auth(
        "https://api.anthropic.com/v1/models?limit=100",
        {
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
        },
    )
    ids = _ids_from_models_payload(data)
    _CLOUD_MODEL_IDS_CACHE["anthropic"] = ids or None
    return _CLOUD_MODEL_IDS_CACHE["anthropic"]


def _openai_default_model() -> str:
    pinned = (os.environ.get("OPENAI_MODEL") or "").strip()
    if pinned:
        return pinned
    return _pick_openai_flagship(_fetch_openai_model_ids() or []) or _OPENAI_MODELS[0]


def _anthropic_default_model() -> str:
    pinned = (os.environ.get("ANTHROPIC_MODEL") or "").strip()
    if pinned:
        return pinned
    return (
        _pick_newest_anthropic_family(_fetch_anthropic_model_ids() or [], "opus")
        or _ANTHROPIC_DEFAULT_MODEL
    )


def resolve_cloud_alias(name: str) -> str:
    """Map `fable` / `gpt` / `opus` / … to a concrete API id.

    Live Models API list (cached) when the matching key is set; otherwise
    the fallback constants. Unknown names (full ids, local MLX paths)
    are returned unchanged.
    """
    raw = (name or "").strip()
    if not raw:
        return raw
    family = _CLOUD_ALIAS_FAMILY.get(raw.lower())
    if family is None:
        return raw
    if family == "openai_flagship":
        return _openai_default_model()
    if family == "openai_mini":
        return (
            _pick_openai_mini(_fetch_openai_model_ids() or [])
            or _OPENAI_MINI_FALLBACK
        )
    fallback = {
        "opus": _ANTHROPIC_DEFAULT_MODEL,
        "fable": _ANTHROPIC_FABLE_FALLBACK,
        "sonnet": _ANTHROPIC_SONNET_FALLBACK,
        "haiku": _ANTHROPIC_HAIKU_FALLBACK,
    }.get(family, _ANTHROPIC_DEFAULT_MODEL)
    return (
        _pick_newest_anthropic_family(_fetch_anthropic_model_ids() or [], family)
        or fallback
    )


# -----------------------------------------------------------------------------
# Ollama detection helpers (extracted from chat.py — same probe chain).
# -----------------------------------------------------------------------------


def _normalize_ollama_host(raw: str, *, default_port: int = 11434) -> str:
    s = (raw or "").strip().rstrip("/")
    if not s:
        return f"http://127.0.0.1:{default_port}"
    if not s.startswith("http"):
        s = "http://" + s
    return s


def _ollama_endpoint() -> str:
    return _normalize_ollama_host(os.environ.get("OLLAMA_HOST") or "")


def _ollama_endpoint_for_slot(slot: int) -> str:
    """HTTP base for Ollama slot 1/2/3 (3-model runs on separate daemons).

    Slot 1: ``OLLAMA_HOST`` (default ``http://127.0.0.1:11434``).
    Slot 2: ``OLLAMA_HOST2``, else slot 1.
    Slot 3: ``OLLAMA_HOST3``, else slot 1.
    """
    if slot <= 1:
        return _ollama_endpoint()
    key = "OLLAMA_HOST2" if slot == 2 else "OLLAMA_HOST3"
    raw = (os.environ.get(key) or "").strip()
    if raw:
        return _normalize_ollama_host(raw)
    return _ollama_endpoint()


def _env_truthy(name: str) -> bool:
    return (os.environ.get(name) or "").strip().lower() in (
        "1", "true", "yes", "on",
    )


def _manual_ollama_slot_hosts_set() -> bool:
    return bool(
        (os.environ.get("OLLAMA_HOST2") or "").strip()
        or (os.environ.get("OLLAMA_HOST3") or "").strip()
    )


def _ollama_cli_candidates() -> list[str]:
    """Resolve `ollama`; Cursor-launched Python often has a thin PATH."""
    out: list[str] = []
    seen: set[str] = set()
    for c in (
        shutil.which("ollama"),
        "/usr/local/bin/ollama",
        "/usr/bin/ollama",
        "/snap/bin/ollama",
        os.path.expanduser("~/.local/bin/ollama"),
    ):
        if not c or c in seen:
            continue
        seen.add(c)
        if os.path.isfile(c) and os.access(c, os.X_OK):
            out.append(c)
    return out


def _resolve_ollama_models_dir() -> str:
    """Choose the model store for auto-started slot daemons."""
    raw = (os.environ.get("OLLAMA_MODELS") or "").strip()
    candidates = [raw] if raw else []
    candidates.extend([
        "/usr/share/ollama/.ollama/models",
        os.path.expanduser("~/.ollama/models"),
    ])
    for path in candidates:
        if not path:
            continue
        manifests = os.path.join(path, "manifests")
        if os.path.isdir(manifests):
            return path
    return raw or os.path.expanduser("~/.ollama/models")


def _is_four_gpu_linux_nvidia_workstation() -> tuple[bool, str]:
    """Strict autopin gate: Linux + exactly 4 large NVIDIA GPUs."""
    if sys.platform == "darwin":
        return False, "macOS/MLX host"
    if not sys.platform.startswith("linux"):
        return False, f"non-Linux platform {sys.platform!r}"
    try:
        import gpu_status as gs
    except Exception:
        return False, "gpu_status unavailable"
    snap = gs.snapshot_gpus(force=True)
    if snap is None or not snap.gpus:
        return False, "nvidia-smi unavailable"
    gpus = sorted(snap.gpus, key=lambda g: g.index)
    if len(gpus) != 4:
        return False, f"{len(gpus)} visible GPUs"
    if not all("nvidia" in (g.name or "").lower() for g in gpus):
        return False, "non-NVIDIA or mixed GPU inventory"
    if not all((g.memory_total_mib or 0) >= 40000 for g in gpus):
        return False, "not all GPUs are 48 GB-class"
    if [g.index for g in gpus] != [0, 1, 2, 3]:
        return False, f"unexpected GPU indices {[g.index for g in gpus]}"
    return True, "4x NVIDIA 48 GB-class workstation"


def _port_owner_pid(port: int) -> int | None:
    """PID listening on TCP port, if `ss` can see it."""
    try:
        r = subprocess.run(
            ["ss", "-tlnp"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return None
    if r.returncode != 0:
        return None
    marker = f":{port}"
    for line in (r.stdout or "").splitlines():
        if marker not in line:
            continue
        m = re.search(r"pid=(\d+)", line)
        if m:
            return int(m.group(1))
    return None


def _proc_cmdline(pid: int) -> str:
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            data = f.read()
    except OSError:
        return ""
    return data.replace(b"\0", b" ").decode(errors="replace").strip()


def _proc_environ(pid: int) -> dict[str, str]:
    try:
        with open(f"/proc/{pid}/environ", "rb") as f:
            raw = f.read()
    except OSError:
        return {}
    out: dict[str, str] = {}
    for item in raw.split(b"\0"):
        if not item or b"=" not in item:
            continue
        k, v = item.split(b"=", 1)
        out[k.decode(errors="replace")] = v.decode(errors="replace")
    return out


def _pid_is_same_user(pid: int) -> bool:
    try:
        return os.stat(f"/proc/{pid}").st_uid == os.getuid()
    except OSError:
        return False


def _pid_is_ollama_serve(pid: int) -> bool:
    cmd = _proc_cmdline(pid).lower()
    return "ollama" in cmd and "serve" in cmd


def _endpoint_ready(base: str) -> bool:
    return isinstance(_http_get_json(base.rstrip("/") + "/api/tags", timeout=1.5), dict)


def _wait_endpoint_ready(base: str, *, timeout_s: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if _endpoint_ready(base):
            return True
        time.sleep(0.25)
    return _endpoint_ready(base)


def _terminate_same_user_ollama_serve(pid: int, *, port: int) -> tuple[bool, str]:
    if not _pid_is_same_user(pid) or not _pid_is_ollama_serve(pid):
        return False, (
            f"port {port} is owned by pid {pid}, not a same-user ollama serve; "
            "left untouched"
        )
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError as e:
        return False, f"could not stop ollama serve pid {pid}: {e!r}"
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if _port_owner_pid(port) != pid:
            return True, f"stopped stale ollama serve pid {pid} on {port}"
        time.sleep(0.2)
    return False, f"ollama serve pid {pid} on {port} did not stop"


def _slot_daemon_matches(pid: int, *, gpu: int, models_dir: str) -> bool:
    env = _proc_environ(pid)
    visible = (env.get("CUDA_VISIBLE_DEVICES") or "").strip()
    store = (env.get("OLLAMA_MODELS") or "").strip()
    return visible == str(gpu) and (not store or os.path.abspath(store) == os.path.abspath(models_dir))


def _start_ollama_slot_daemon(
    *,
    exe: str,
    port: int,
    gpu: int,
    models_dir: str,
) -> tuple[bool, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["OLLAMA_HOST"] = f"127.0.0.1:{port}"
    env["OLLAMA_MODELS"] = models_dir
    env["OLLAMA_SCHED_SPREAD"] = "2"
    try:
        subprocess.Popen(
            [exe, "serve"],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError as e:
        return False, f"failed to start ollama on {port}/GPU{gpu}: {e!r}"
    base = f"http://127.0.0.1:{port}"
    if not _wait_endpoint_ready(base):
        return False, f"ollama on {port}/GPU{gpu} did not become reachable"
    return True, f"started ollama {port} on GPU{gpu}"


def _slot_endpoint_env(slot: int, port: int) -> tuple[str, str]:
    key = "OLLAMA_HOST" if slot == 1 else f"OLLAMA_HOST{slot}"
    return key, f"http://127.0.0.1:{port}"


def ensure_ollama_slot_daemons_for_chat(
    *,
    enabled: bool,
    prefer: str | None = None,
) -> OllamaAutopinResult:
    """Auto-start one Ollama daemon per LLM slot on the 4-GPU Linux box.

    This is intentionally a no-op everywhere except the strict workstation
    shape. It never uses sudo/systemd and never changes context size.
    """
    if not enabled:
        return OllamaAutopinResult("off", "not a 3-slot Ollama run")
    if _env_truthy("AGENT_NO_AUTO_OLLAMA_PIN"):
        return OllamaAutopinResult("off", "AGENT_NO_AUTO_OLLAMA_PIN=1")
    if _manual_ollama_slot_hosts_set():
        return OllamaAutopinResult("manual", "manual OLLAMA_HOST2/HOST3 in use")

    pref = (prefer or os.environ.get("LLM_BACKEND") or "").strip().lower()
    if pref in ("mlx", "vllm", "openai", "oai", "anthropic", "claude"):
        return OllamaAutopinResult("off", f"backend {pref!r} is not Ollama")
    if pref in ("", "auto"):
        try:
            if _try_mlx() is not None:
                return OllamaAutopinResult("off", "auto backend selected MLX")
        except Exception:
            pass

    ok, reason = _is_four_gpu_linux_nvidia_workstation()
    if not ok:
        return OllamaAutopinResult("off", reason)

    exe_candidates = _ollama_cli_candidates()
    if not exe_candidates:
        return OllamaAutopinResult("fallback", "no ollama executable found")
    exe = exe_candidates[0]
    models_dir = _resolve_ollama_models_dir()
    slots = ((1, 11434, 1), (2, 11435, 2), (3, 11436, 3))
    messages: list[str] = []

    for slot, port, gpu in slots:
        base = f"http://127.0.0.1:{port}"
        owner = _port_owner_pid(port)
        if owner is not None:
            if _slot_daemon_matches(owner, gpu=gpu, models_dir=models_dir) and _endpoint_ready(base):
                messages.append(f"{port}->GPU{gpu} already pinned")
            else:
                loaded = _ollama_running_models(base)
                if loaded:
                    unload_all_ollama_models(base)
                stopped, msg = _terminate_same_user_ollama_serve(owner, port=port)
                messages.append(msg)
                if not stopped:
                    return OllamaAutopinResult("fallback", "; ".join(messages))
                started, msg = _start_ollama_slot_daemon(
                    exe=exe, port=port, gpu=gpu, models_dir=models_dir,
                )
                messages.append(msg)
                if not started:
                    return OllamaAutopinResult("fallback", "; ".join(messages))
        else:
            started, msg = _start_ollama_slot_daemon(
                exe=exe, port=port, gpu=gpu, models_dir=models_dir,
            )
            messages.append(msg)
            if not started:
                return OllamaAutopinResult("fallback", "; ".join(messages))

        key, value = _slot_endpoint_env(slot, port)
        os.environ[key] = value

    endpoints = {slot: value for slot, port, _ in slots for _, value in [_slot_endpoint_env(slot, port)]}
    return OllamaAutopinResult(
        "auto-pinned",
        " · ".join(messages),
        endpoints=endpoints,
    )


def _ollama_endpoints() -> list[str]:
    """Loopback bases to probe — IDE-launched Python often differs from shell.

    First entry is the env-derived endpoint (used when constructing
    OllamaBackend); the rest are loopback fallbacks so detection still
    succeeds when OLLAMA_HOST is unset and the daemon binds only one
    of v4 / v6.
    """
    out: list[str] = []
    seen: set[str] = set()
    for raw in (
        os.environ.get("OLLAMA_HOST") or "",
        "127.0.0.1:11434",
        "localhost:11434",
        "[::1]:11434",
    ):
        s = raw.strip().rstrip("/")
        if not s:
            continue
        if not s.startswith("http"):
            s = "http://" + s
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _http_get_json(url: str, timeout: float = 5.0) -> Any:
    try:
        with urllib.request.urlopen(
            urllib.request.Request(url, method="GET"), timeout=timeout
        ) as resp:
            return json.loads(resp.read().decode())
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        return None


def _http_post_json(url: str, payload: dict, timeout: float = 5.0) -> Any:
    """POST a JSON body and return the parsed JSON response, or None on
    any error. Mirrors `_http_get_json` semantics — best-effort, never
    raises, returns None on URL / timeout / decode failures."""
    try:
        body = json.dumps(payload).encode()
        req = urllib.request.Request(
            url, data=body, method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        return None


def _ollama_running_models(base: str) -> list[dict]:
    """List of models currently loaded at `base` (via /api/ps), with metadata."""
    data = _http_get_json(base.rstrip("/") + "/api/ps")
    if not isinstance(data, dict):
        return []
    out: list[dict] = []
    for m in data.get("models") or []:
        if not isinstance(m, dict):
            continue
        name = (m.get("name") or m.get("model") or "").strip()
        if not name:
            continue
        details = m.get("details") or {}
        out.append({
            "name": name,
            "expires_at": m.get("expires_at") or "",
            "parameter_size": (details.get("parameter_size") or "").strip(),
            "context_length": m.get("context_length") or 0,
        })
    return out


def _ollama_installed_models(base: str) -> list[str]:
    data = _http_get_json(base.rstrip("/") + "/api/tags")
    if not isinstance(data, dict):
        return []
    out: list[str] = []
    for m in data.get("models") or []:
        if not isinstance(m, dict):
            continue
        name = (m.get("name") or m.get("model") or "").strip()
        if name:
            out.append(name)
    return out


def _try_ollama_with_loaded() -> BackendInfo | None:
    """Return BackendInfo if Ollama has a chat-capable model LOADED. None otherwise.

    Honors OLLAMA_MODEL / CHAT_OLLAMA_MODEL — these are STRONG hints from
    the user, so when set we return immediately even if the tag isn't
    currently in /api/ps (Ollama will load it on first request).
    """
    endpoint = _ollama_endpoint()

    for key in ("OLLAMA_MODEL", "CHAT_OLLAMA_MODEL"):
        raw = (os.environ.get(key) or "").strip()
        if raw:
            return BackendInfo(
                name="ollama", model=raw,
                source=f"{key} env",
                endpoint=endpoint,
            )

    # Probe each loopback base; first reachable one wins.
    for base in _ollama_endpoints():
        running = _ollama_running_models(base)
        chat_running = [m for m in running if _is_chat_capable_tag(m["name"])]
        if not chat_running:
            continue
        # Sort by expires_at descending — Ollama bumps TTL on every use,
        # so the freshest entry is what the user most recently ran.
        chat_running.sort(key=lambda m: m.get("expires_at") or "", reverse=True)
        chosen = chat_running[0]
        names = [m["name"] for m in chat_running]
        skipped = [m["name"] for m in running if not _is_chat_capable_tag(m["name"])]
        tail = f" (skipped non-chat: {skipped})" if skipped else ""
        if len(names) == 1:
            src = f"loaded in ollama (/api/ps): {chosen['name']!r}{tail}"
        else:
            src = (
                f"loaded in ollama: {names} — picking most-recently-used "
                f"{chosen['name']!r} (latest expires_at){tail}"
            )
        return BackendInfo(
            name="ollama", model=chosen["name"],
            source=src,
            endpoint=base,
            context_length=chosen.get("context_length") or None,
        )
    return None


def _ollama_show_context_length(base: str, model: str) -> int | None:
    """Best-effort: pull the native context length from `/api/show`.

    Ollama's show payload nests it under `model_info.<arch>.context_length`
    where `<arch>` is e.g. `qwen2`, `llama`, `deepseek2`. We walk the
    model_info dict and return the first key ending in `.context_length`.
    Returns None on failure — caller treats absence as "unknown".
    """
    try:
        url = base.rstrip("/") + "/api/show"
        data = _http_post_json(url, {"name": model})
        if not isinstance(data, dict):
            return None
        info = data.get("model_info") or {}
        if not isinstance(info, dict):
            return None
        for k, v in info.items():
            if isinstance(k, str) and k.endswith(".context_length") and isinstance(v, int):
                return v
    except Exception:
        pass
    return None


def _ollama_full_fallback() -> BackendInfo | None:
    """When no model is LOADED — pick first installed chat-capable model.

    Used only as a last resort. /api/tags is a guess (the daemon will
    have to load the model on first request, which is slow).
    """
    for base in _ollama_endpoints():
        installed = _ollama_installed_models(base)
        chat_installed = [n for n in installed if _is_chat_capable_tag(n)]
        if chat_installed:
            chosen = chat_installed[0]
            return BackendInfo(
                name="ollama", model=chosen,
                source=f"first installed (no model loaded): {chosen!r} of {chat_installed}",
                endpoint=base,
                context_length=_ollama_show_context_length(base, chosen),
            )
    # Daemon unreachable — nothing more to do.
    return None


# -----------------------------------------------------------------------------
# MLX detection helpers.
# -----------------------------------------------------------------------------


_MLX_IN_PROCESS_ENDPOINT = "in-process"
_MLX_PROC_MODEL_RE = re.compile(r"--model[=\s]+(\S+)")


def _mlx_server_mode_requested() -> bool:
    """True when the agent should talk to mlx_lm.server over HTTP."""
    prefer = (os.environ.get("LLM_BACKEND") or "").strip().lower()
    if prefer == "mlx-server":
        return True
    return bool(
        (os.environ.get("MLX_SERVER_URL") or os.environ.get("MLX_HOST") or "").strip()
    )


def _mlx_server_endpoint_url() -> str:
    raw = (
        os.environ.get("MLX_SERVER_URL")
        or os.environ.get("MLX_HOST")
        or ""
    ).strip().rstrip("/")
    if not raw:
        return "http://127.0.0.1:8080"
    if not raw.startswith("http"):
        raw = "http://" + raw
    # The HTTP client appends /v1 to the server root.
    return raw.removesuffix("/v1")


def _mlx_endpoint() -> str:
    """Endpoint label for status surfaces."""
    if _mlx_server_mode_requested():
        return _mlx_server_endpoint_url()
    return _MLX_IN_PROCESS_ENDPOINT


def _mlx_process_model_arg() -> str | None:
    """Read `--model X` from a running mlx_lm.server process."""
    try:
        r = subprocess.run(
            ["ps", "-axo", "command"],
            capture_output=True,
            text=True,
            timeout=2.0,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    if r.returncode != 0:
        return None
    for line in r.stdout.splitlines():
        if "mlx_lm.server" not in line and "mlx_lm/server.py" not in line:
            continue
        m = _MLX_PROC_MODEL_RE.search(line)
        if m:
            return m.group(1)
    return None


def _mlx_backend_info_for_model(model: str, *, source: str) -> BackendInfo:
    """Attach oMLX HTTP for glm5_next / deepseek_v4 / qwen4_exp, else in-process."""
    raw = (model or "").strip()
    # A request still naming the broken 6-bit folder uses the oQ4
    # download instead, once that directory is a real model.
    if _is_broken_glm53_6bit(raw):
        repl = _find_glm53_oq4_dir()
        if repl:
            raw = repl
    ep = mlx_endpoint_for_model(raw)
    mid = omlx_api_model_id(raw) if requires_omlx_server(raw) else raw
    ctx_src = os.path.expanduser(raw)
    return BackendInfo(
        name="mlx",
        model=mid,
        source=source,
        endpoint=ep,
        context_length=_read_mlx_context_length(ctx_src),
    )


def _try_omlx_already_loaded() -> BackendInfo | None:
    """Session default when oMLX already has a chat model in Metal.

    Live `loaded=true` only — discovered-but-unloaded rows are ignored
    (BATTLEZ2 20260904: user typed a goal because GLM was already resident;
    TUI still sent glm5_next through in-process mlx_lm).
    """
    ep = omlx_default_endpoint()
    if not omlx_reachable(ep, timeout=0.4):
        return None
    data = _http_get_json(ep + "/v1/models/status", timeout=0.8)
    if not isinstance(data, dict):
        return None
    loaded_rows: list[dict] = []
    for m in data.get("models") or []:
        if not isinstance(m, dict) or not m.get("loaded") or not m.get("id"):
            continue
        mid = str(m["id"])
        if not _is_chat_capable_tag(mid) or _is_broken_glm53_6bit(mid):
            continue
        loaded_rows.append(m)
    if not loaded_rows:
        return None
    pinned = [m for m in loaded_rows if m.get("pinned")]
    row = pinned[0] if pinned else loaded_rows[0]
    mid = str(row["id"])
    disk = os.path.join(_omlx_model_dir(), mid)
    return BackendInfo(
        name="mlx",
        model=mid,
        source=f"oMLX already loaded: {mid}",
        endpoint=ep,
        context_length=_read_mlx_context_length(disk),
    )


def _try_mlx() -> BackendInfo | None:
    """Resolve MLX: explicit choice, running cluster, resident model, or disk."""
    env_model = (os.environ.get("MLX_MODEL") or "").strip()
    if _mlx_server_mode_requested() and not mlx_cluster_endpoint(env_model):
        return _try_mlx_server()
    if env_model:
        return _mlx_backend_info_for_model(
            env_model, source=f"MLX_MODEL env: {env_model!r}",
        )
    if running_clusters := running_mlx_cluster_models():
        return running_clusters[0]
    resident = _try_omlx_already_loaded()
    if resident is not None:
        return resident
    return _try_mlx_in_process()


def _try_mlx_in_process() -> BackendInfo | None:
    """Resolve which local MLX folder to use when nothing is already loaded."""
    if MLXBackend._loaded_path:
        return _mlx_backend_info_for_model(MLXBackend._loaded_path, source="MLX already loaded")
    local = list_local_mlx_models()
    chat_local = [p for p in local if _is_chat_capable_tag(p)]
    if len(chat_local) == 1:
        path = chat_local[0]
        return _mlx_backend_info_for_model(
            path,
            source=f"only local MLX chat model: {os.path.basename(path)!r}",
        )
    if chat_local:
        path = chat_local[0]
        return _mlx_backend_info_for_model(
            path,
            source=(
                f"first of {len(chat_local)} local MLX models: "
                f"{os.path.basename(path)!r} "
                "(set MLX_MODEL to override)"
            ),
        )
    return None


def _read_mlx_context_length(model_path: str) -> int | None:
    """Pull the model's native context length from its config.json.

    Tries common key names in order (`max_position_embeddings` for
    Llama/Qwen, `max_seq_len` for some Mistral variants,
    `model_max_length` as a tokenizer-fallback). Returns None when the
    path isn't a local dir or the config lacks any of these keys —
    the status panel hides the row in that case.

    Best-effort: any exception swallowed (a malformed config shouldn't
    break backend resolution).
    """
    if not model_path or not os.path.isdir(model_path):
        return None
    try:
        cfg_path = os.path.join(model_path, "config.json")
        if not os.path.isfile(cfg_path):
            return None
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        for key in ("max_position_embeddings", "max_seq_len", "model_max_length"):
            v = cfg.get(key)
            if isinstance(v, int) and v > 0:
                return v
    except Exception:
        pass
    return None


def _try_mlx_server() -> BackendInfo | None:
    """Return BackendInfo when mlx_lm.server is reachable. None otherwise.

    Model resolution order:
      1. MLX_MODEL env var.
      2. `--model` on the running mlx_lm.server process.
      3. Sole entry in /v1/models, else first entry.
    """
    endpoint = _mlx_server_endpoint_url()
    data = _http_get_json(endpoint.rstrip("/") + "/v1/models", timeout=1.0)
    if data is None:
        return None
    available: list[str] = []
    for m in (data.get("data") or []) if isinstance(data, dict) else []:
        if isinstance(m, dict) and m.get("id"):
            available.append(str(m["id"]))

    env_model = (os.environ.get("MLX_MODEL") or "").strip()
    if env_model:
        return BackendInfo(
            name="mlx", model=env_model,
            source=f"MLX_MODEL env → mlx_lm.server at {endpoint!r}",
            endpoint=endpoint,
            context_length=_read_mlx_context_length(env_model),
        )

    proc_model = _mlx_process_model_arg()
    if proc_model:
        return BackendInfo(
            name="mlx", model=proc_model,
            source=f"mlx_lm.server --model {proc_model!r}",
            endpoint=endpoint,
            context_length=_read_mlx_context_length(proc_model),
        )

    if len(available) == 1:
        mid = available[0]
        return BackendInfo(
            name="mlx", model=mid,
            source=f"only MLX model in /v1/models: {mid!r}",
            endpoint=endpoint,
        )
    if available:
        mid = available[0]
        return BackendInfo(
            name="mlx", model=mid,
            source=(
                f"first of {len(available)} in /v1/models: {mid!r} "
                "(set MLX_MODEL or restart mlx_lm.server with --model)"
            ),
            endpoint=endpoint,
        )
    return None


# -----------------------------------------------------------------------------
# oMLX — models stock mlx-lm cannot load (deepseek_v4, deepseek_v41, glm5_next)
# -----------------------------------------------------------------------------
# chat.py auto-starts oMLX when the user /model-picks DeepSeek-V4-Flash or
# GLM-5.3-Flash. GLM-5.2 / Qwen / MiniMax stay in-process; we do NOT set
# MLX_SERVER_URL globally.


# Set when :8000 is a different MLX server (LoRA mlx_vlm watchdog) and we
# spawned oMLX on a fallback loopback port. Explicit OMLX_SERVER_URL wins.
_OMLX_ENDPOINT_OVERRIDE: str | None = None
# Do not kill whatever is on :8000 — other machines use that process for
# training. These are only tried when the default port is not oMLX.
_OMLX_FALLBACK_PORTS = (8001, 8002, 8003, 8004)


def omlx_default_endpoint() -> str:
    """oMLX OpenAI base URL (default :8000). Override with OMLX_SERVER_URL."""
    raw = (os.environ.get("OMLX_SERVER_URL") or "").strip().rstrip("/")
    if raw:
        if not raw.startswith("http"):
            raw = "http://" + raw
        return raw
    if _OMLX_ENDPOINT_OVERRIDE:
        return _OMLX_ENDPOINT_OVERRIDE
    return "http://127.0.0.1:8000"


_DEEPSEEK_M5 = "MLX_DEEPSEEK_1214_M5"
_DEEPSEEK_PAIRS = ("MLX_DEEPSEEK_CLUSTER", "MLX_DEEPSEEK_1214_CLUSTER")
_DEEPSEEK_PREFIXES = (*_DEEPSEEK_PAIRS, _DEEPSEEK_M5)
_MLX_CLUSTER_PREFIXES = ("MLX_CLUSTER", *_DEEPSEEK_PREFIXES, "MLX_ERGO_CLUSTER")


def _mlx_cluster_prefix(model: str, endpoint: str | None = None) -> str | None:
    if not model:
        return None
    # Catalog runs use the ID returned by the running server. Match that ID
    # only on the configured DeepSeek endpoint so other providers stay distinct.
    for prefix in _DEEPSEEK_PREFIXES:
        configured_endpoint = os.environ.get(f"{prefix}_URL", "").strip().rstrip("/")
        if (configured_endpoint and (endpoint or "").rstrip("/") == configured_endpoint
                and model == os.environ.get(f"{prefix}_CHECKPOINT", "").strip()):
            return prefix
    for prefix in _MLX_CLUSTER_PREFIXES:
        if model == os.environ.get(f"{prefix}_MODEL", "").strip():
            return prefix
    return None


def mlx_m5_only(model: str) -> bool:
    return _mlx_cluster_prefix(model) == _DEEPSEEK_M5


def mlx_cluster_endpoint(model: str) -> str | None:
    """Return the dedicated HTTP endpoint for a configured cluster model."""
    prefix = _mlx_cluster_prefix(model)
    if prefix is None:
        return None
    return os.environ.get(f"{prefix}_URL", "").strip().rstrip("/") or None


def mlx_cluster_downloading(model: str) -> bool:
    prefix = _mlx_cluster_prefix(model)
    marker = os.environ.get(f"{prefix}_READY_FILE", "").strip() if prefix else ""
    return bool(marker and not Path(marker).is_file())


def _cluster_log_path(prefix: str) -> Path:
    launcher = os.environ.get(f"{prefix}_LAUNCHER", "").strip() or "mlx-cluster"
    return Path(os.environ.get(f"{prefix}_STARTUP_LOG") or Path(launcher).with_suffix(".startup.log"))


def _ergo_ranks_ready(log_path: Path) -> bool:
    # MLX can open the HTTP listener while the two ranks are still loading.
    try:
        with log_path.open("rb") as log:
            pending = {b"Rank 0 ready, layers", b"Rank 1 ready, layers"}
            for line in log:
                pending = {marker for marker in pending if marker not in line}
                if not pending:
                    return True
    except FileNotFoundError:
        pass
    return False


def _ergo_health(endpoint: str) -> bool | None:
    """MLX-LM keeps advertising its model even after the generation thread dies."""
    try:
        with urllib.request.urlopen(endpoint + "/health", timeout=1.0) as resp:
            return True if json.load(resp).get("status") == "ok" else None
    except urllib.error.HTTPError as exc:
        return False if exc.code == 503 else None
    except (OSError, ValueError, AttributeError):
        return None


def _deepseek_shutting_down(prefix: str) -> bool:
    if prefix not in _DEEPSEEK_PREFIXES:
        return False
    try:
        with _cluster_log_path(prefix).open("rb") as log:
            log.seek(max(0, os.fstat(log.fileno()).st_size - 4096))
            return b"Shutting down gracefully..." in log.read().splitlines()
    except OSError:
        return False


def _abandoned_deepseek_listener(prefix: str, pid: str, port: int) -> bool:
    """Identify a coordinator orphaned mid-shutdown, never an arbitrary listener."""
    if not _deepseek_shutting_down(prefix):
        return False
    checkpoint = os.environ.get(f"{prefix}_CHECKPOINT", "").strip()
    if not checkpoint:
        return False
    proc = subprocess.run(
        ["/bin/ps", "-ww", "-p", pid, "-o", "ppid=,pgid=,uid=,command="],
        capture_output=True, text=True, timeout=5,
    )
    fields = proc.stdout.split(None, 3)
    if (proc.returncode or len(fields) != 4 or fields[0] != "1"
            or fields[1] == pid or fields[2] != str(os.getuid())):
        return False
    args = fields[3].split()
    if (Path(args[0]).name != "mlx-serve" or "--serve" not in args
            or "--dist-coordinator" not in args):
        return False
    try:
        if (args[args.index("--host") + 1] != "127.0.0.1"
                or args[args.index("--port") + 1] != str(port)
                or Path(args[args.index("--dist-model") + 1]).name != Path(checkpoint).name):
            return False
    except (ValueError, IndexError):
        return False
    # Both file descriptors must still point to this launcher's actual log file.
    log = str(_cluster_log_path(prefix))
    fds = subprocess.run(
        ["/usr/sbin/lsof", "-nP", "-a", "-p", pid, "-d", "1,2", "-Fn", log],
        capture_output=True, text=True, timeout=5,
    )
    return (fds.returncode == 0 and not fds.stderr
            and fds.stdout.splitlines() == [f"p{pid}", "f1", "n" + log, "f2", "n" + log])


def running_mlx_cluster_models() -> list[BackendInfo]:
    """Return configured models confirmed by their managed MLX servers."""
    running = []
    for prefix in _MLX_CLUSTER_PREFIXES:
        model = os.environ.get(f"{prefix}_MODEL", "").strip()
        endpoint = mlx_cluster_endpoint(model)
        if not endpoint or _deepseek_shutting_down(prefix):
            continue
        payload = _http_get_json(endpoint + "/v1/models", timeout=0.5)
        rows = payload.get("data", []) if isinstance(payload, dict) else []
        # mlx_lm advertises its absolute checkpoint path but accepts default_model
        # for inference so each rank can resolve its own copy.
        expected = os.environ.get(f"{prefix}_CHECKPOINT", "").strip() or mlx_server_api_model_id(model, endpoint)
        if prefix == "MLX_ERGO_CLUSTER" and (
            not _ergo_ranks_ready(_cluster_log_path(prefix)) or not _ergo_health(endpoint)
        ):
            continue
        if any(isinstance(row, dict) and row.get("id") == expected for row in (rows or [])):
            label = "M5 only" if prefix == _DEEPSEEK_M5 else "two-Mac Thunderbolt"
            running.append(BackendInfo("mlx", model, f"{label} server is running", endpoint))
    return running


class MLXClusterBusy(RuntimeError):
    """Another model currently needs the memory required by the cluster."""


class _MLXClusterSwitchPending(MLXClusterBusy):
    """A different cluster stays warm until the selected model receives a turn."""


_ergo_batch_client = ContextVar("ergo_batch_client", default=False)


@contextmanager
def batch_mode(model, endpoint=None):
    """Keep interactive clients on the shared decoder for the lifetime of a batch."""
    ergo_endpoint = os.getenv("MLX_ERGO_CLUSTER_URL", "").rstrip("/")
    if not ((model and model == os.getenv("MLX_ERGO_CLUSTER_MODEL"))
            or (ergo_endpoint and (endpoint or "").rstrip("/") == ergo_endpoint)):
        yield
        return
    import fcntl

    path = _cluster_log_path("MLX_ERGO_CLUSTER").with_name("batch.lock")
    with path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        token = _ergo_batch_client.set(True)
        try:
            yield
        finally:
            _ergo_batch_client.reset(token)


@asynccontextmanager
async def _mlx_cluster_stream_slot(endpoint: str | None, cancel_event: asyncio.Event | None):
    lock_path = os.environ.get("MLX_CLUSTER_SWAP_LOCK") if endpoint else None
    if not lock_path:
        yield True
        return
    import fcntl

    with open(lock_path, "a") as lock:
        while cancel_event is None or not cancel_event.is_set():
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                await asyncio.sleep(0.2)
            else:
                yield True
                return
        yield False


def _stop_idle_mlx_cluster(prefix: str, *, allow_switch: bool) -> None:
    """Stop only a cluster started by our supervisor, and only between requests."""
    model = os.environ.get(f"{prefix}_MODEL", "").strip()
    endpoint = mlx_cluster_endpoint(model)
    if not endpoint:
        return
    host, port = _endpoint_host_port(endpoint)
    if port is None or not _loopback_host(host):
        return

    def sockets(state: str) -> set[str]:
        result = subprocess.run(
            ["/usr/sbin/lsof", "-nP", "-t", f"-iTCP:{port}", "-sTCP:" + state],
            capture_output=True, text=True, timeout=5,
        )
        if result.stderr or result.returncode not in (0, 1):
            raise RuntimeError(f"Could not check whether {model} is idle.")
        return set(result.stdout.split())

    listener_pids = sockets("LISTEN")
    if not listener_pids:
        return
    if not allow_switch:
        raise _MLXClusterSwitchPending(f"{model} is still in memory. The next generation will switch when it is idle.")

    if sockets("ESTABLISHED"):
        raise MLXClusterBusy(f"Waiting for active {model} work to finish.")
    supervisor = Path(__file__).with_name("mlx_cluster_launcher.py")
    launcher = os.environ.get(f"{prefix}_LAUNCHER", "").strip()
    rows = [line.split(None, 2) for line in subprocess.check_output(
        ["/bin/ps", "-ax", "-o", "pid=,pgid=,args="], text=True, timeout=5,
    ).splitlines() if line.strip()]
    owner_groups = {pid for pid, group, command in rows if pid == group and launcher
                    and command.endswith(f" {supervisor} {launcher}")}
    port_groups = {group for pid, group, _ in rows if pid in listener_pids}
    supervised = len(port_groups) == 1 and port_groups <= owner_groups
    if supervised:
        os.killpg(int(next(iter(port_groups))), signal.SIGTERM)
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            if not sockets("LISTEN"):
                return
            time.sleep(0.5)

    # A stuck mlx-serve can retain the port after its supervisor and SSH worker
    # have exited. Under the switch lock, recheck ownership and idle state.
    if not sockets("LISTEN"):
        return
    if len(listener_pids) == 1:
        pid = next(iter(listener_pids))
        if (_abandoned_deepseek_listener(prefix, pid, port)
                and sockets("LISTEN") == listener_pids and not sockets("ESTABLISHED")):
            try:
                os.kill(int(pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                if not sockets("LISTEN"):
                    return
                time.sleep(0.5)
            raise RuntimeError(f"{model} has not released port {port}.")
    if supervised:
        raise RuntimeError(f"{model} is still releasing both Macs. Try the request again.")
    raise RuntimeError(f"{model} is running outside chat.py. Close its server before switching models.")


def _make_room_for_mlx_cluster() -> None:
    """Release idle oMLX weights only when the cluster's memory budget requires it."""
    raw_budget = os.environ.get("MLX_CLUSTER_MAX_OTHER_MODEL_GIB", "").strip()
    if not raw_budget.isdigit():
        return
    budget = int(raw_budget) * 1024**3
    endpoints = dict.fromkeys([
        omlx_default_endpoint(),
        "http://127.0.0.1:8000",
        *(f"http://127.0.0.1:{port}" for port in _OMLX_FALLBACK_PORTS),
    ])
    servers = []
    total = 0
    for endpoint in endpoints:
        status = _http_get_json(endpoint + "/api/status", timeout=0.5)
        used = status.get("model_memory_used", 0) if isinstance(status, dict) else 0
        if isinstance(used, (int, float)) and used > 0:
            servers.append((used, endpoint, status))
            total += used
    for used, endpoint, status in sorted(servers, key=lambda server: server[0], reverse=True):
        if total <= budget:
            return
        if status.get("active_requests") or status.get("waiting_requests") or status.get("models_loading"):
            continue
        for model in status.get("loaded_models", []):
            ok, detail = omlx_unload_model(model, endpoint, timeout=15)
            if not ok:
                raise RuntimeError(f"Could not free memory from {model}: {detail}")
        current = _http_get_json(endpoint + "/api/status", timeout=1.0)
        if isinstance(current, dict):
            total += int(current.get("model_memory_used", used)) - used
    if total > budget:
        raise MLXClusterBusy("GLM is queued until the active model work finishes.")


def _local_model_cluster_conflict(model: str, endpoint: str) -> str | None:
    """Apply the configured cluster memory budget before a single-Mac load."""
    raw_budget = os.environ.get("MLX_CLUSTER_MAX_OTHER_MODEL_GIB", "").strip()
    host, _ = _endpoint_host_port(endpoint)
    if not model or not raw_budget.isdigit() or not _loopback_host(host) or mlx_cluster_endpoint(model):
        return None

    checkpoint = Path(model).expanduser()
    if not checkpoint.is_absolute():
        checkpoint = Path(_omlx_model_dir()) / omlx_api_model_id(model)
    try:
        weights = sum(path.stat().st_size for path in checkpoint.glob("*.safetensors"))
    except OSError:
        return None
    gib = 1024**3
    if weights <= int(raw_budget) * gib:
        return None

    for prefix in _MLX_CLUSTER_PREFIXES:
        running_model = os.environ.get(f"{prefix}_MODEL", "").strip()
        running_endpoint = mlx_cluster_endpoint(running_model)
        if not running_endpoint:
            continue
        running_host, running_port = _endpoint_host_port(running_endpoint)
        if _loopback_host(running_host) and running_port and _tcp_port_open(running_host, running_port):
            return (
                f"{omlx_api_model_id(model)} has {weights / gib:.0f} GiB of weights, above the "
                f"{raw_budget} GiB allowance while the two-Mac model {running_model} is running. "
                f"Select {running_model} for this build, or stop that server before loading the single-Mac model."
            )
    return None


async def wait_for_mlx_cluster_server(
    model: str,
    *,
    on_wait: Callable[[str], None] | None = None,
    cancel_event: asyncio.Event | None = None,
    allow_switch: bool = False,
) -> bool:
    """Wait without holding the UI or interrupting requests on another server."""
    while cancel_event is None or not cancel_event.is_set():
        try:
            await asyncio.to_thread(ensure_mlx_cluster_server, model, allow_switch=allow_switch)
            return True
        except MLXClusterBusy as exc:
            if on_wait is not None:
                on_wait(str(exc))
                on_wait = None
            if isinstance(exc, _MLXClusterSwitchPending):
                return False
        if cancel_event is None:
            await asyncio.sleep(5)
        else:
            try:
                await asyncio.wait_for(cancel_event.wait(), timeout=5)
            except TimeoutError:
                pass
    return False


def ensure_mlx_cluster_server(model: str, *, timeout: float | None = None, allow_switch: bool = False) -> None:
    """Start the configured cluster once, or reuse the matching endpoint."""
    endpoint = mlx_cluster_endpoint(model)
    if not endpoint:
        return
    prefix = _mlx_cluster_prefix(model)
    expected = os.environ.get(f"{prefix}_CHECKPOINT", "").strip()
    launch_path = os.environ.get(f"{prefix}_LAUNCHER", "").strip()
    ready_path = os.environ.get(f"{prefix}_READY_FILE", "").strip()
    log_path = _cluster_log_path(prefix)

    if timeout is None:
        timeout = {"MLX_ERGO_CLUSTER": 1200.0, "MLX_DEEPSEEK_1214_CLUSTER": 600.0,
                   _DEEPSEEK_M5: 600.0}.get(prefix, 120.0)

    def reachable() -> bool:
        if _deepseek_shutting_down(prefix):
            return False
        payload = _http_get_json(endpoint + "/v1/models", timeout=1.0)
        if payload is None:
            return False
        ids = {
            row.get("id") for row in (payload.get("data") or []) if isinstance(row, dict)
        } if isinstance(payload, dict) else set()
        if expected and expected not in ids:
            raise RuntimeError(f"{endpoint} is occupied by a different model server.")
        if prefix == "MLX_ERGO_CLUSTER":
            return _ergo_ranks_ready(log_path) and _ergo_health(endpoint) is True
        if prefix in _DEEPSEEK_PAIRS:
            # The headless endpoint advertises the model before the worker
            # has joined and verified that it has the same checkpoint.
            try:
                with log_path.open("rb") as log:
                    for line in log:
                        if b"[dist] worker: joined, waiting for the host to load a model" in line:
                            return True
            except FileNotFoundError:
                pass
            return False
        return True

    if reachable():
        return
    if ready_path and not Path(ready_path).is_file():
        raise RuntimeError(f"{model} is still downloading or verifying.")
    if not launch_path or not Path(launch_path).is_file():
        raise RuntimeError(f"{model} is offline and its cluster launcher is missing.")
    import fcntl

    swap_lock = os.environ.get("MLX_CLUSTER_SWAP_LOCK")
    supervisor = Path(__file__).with_name("mlx_cluster_launcher.py")
    try:
        lock_path = Path(swap_lock) if swap_lock else log_path.with_suffix(".lock")
        with lock_path.open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | (fcntl.LOCK_NB if swap_lock else 0))
            except BlockingIOError as exc:
                raise MLXClusterBusy("Waiting for the current generation or model startup to finish.") from exc
            if reachable():
                return
            _make_room_for_mlx_cluster()
            if swap_lock:
                if _deepseek_shutting_down(prefix) or (
                    prefix == "MLX_ERGO_CLUSTER" and _ergo_health(endpoint) is False
                ):
                    # Only an explicit HTTP 503 proves a dead generation thread.
                    # A timeout alone must never terminate a working server.
                    _stop_idle_mlx_cluster(prefix, allow_switch=True)
                    if prefix == "MLX_ERGO_CLUSTER":
                        # The worker needs time to release the RDMA queue pair
                        # even after the primary listener has closed.
                        time.sleep(8)
                for peer in _MLX_CLUSTER_PREFIXES:
                    if peer != prefix and os.environ.get(f"{peer}_MODEL", "").strip():
                        _stop_idle_mlx_cluster(peer, allow_switch=allow_switch)
            if prefix == "MLX_ERGO_CLUSTER" and log_path.exists():
                # Preserve the most recent generation failure through restarts.
                with log_path.open("rb") as current:
                    if any(b"generation thread died" in line for line in current):
                        log_path.replace(log_path.with_suffix(".failure.log"))
            with log_path.open("wb") as log:
                process = subprocess.Popen(
                    [sys.executable, str(supervisor), launch_path],
                    stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                    start_new_session=True,
                )
            deadline = time.monotonic() + timeout
            ready = False
            try:
                while time.monotonic() < deadline:
                    if prefix == "MLX_ERGO_CLUSTER" and not _ergo_ranks_ready(log_path):
                        if process.poll() is not None or _ergo_health(endpoint) is False:
                            break
                        time.sleep(1.0)
                        continue
                    ready = reachable()
                    if ready:
                        return
                    if process.poll() is not None:
                        break
                    time.sleep(0.4)
            finally:
                if not ready and process.poll() is None:
                    # Stop only our timed-out launch while holding the startup lock.
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                        process.wait(timeout=5)
                    except ProcessLookupError:
                        pass
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        process.wait()
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"Could not start {model}: {exc}") from exc
    detail = log_path.read_text(errors="replace").strip().splitlines()
    reason = next(
        (line for line in reversed(detail) if "RuntimeError:" in line or line.startswith("GLM startup:")
         or "does not have" in line or "DistWorkerNotJoined" in line),
        "",
    )
    raise RuntimeError(f"{model} did not start. {reason or f'See {log_path}.'}")


def requires_omlx_server(model: str) -> bool:
    """True when this MLX id/path needs oMLX (stock mlx-lm cannot load it).

    Matches DeepSeek-V4-Flash (`deepseek_v4`), DeepSeek-V4.1-Flash
    including the 1017 oQ4e folder (`deepseek_v41`), GLM-5.3-Flash
    (`glm5_next`), and Qwen3.8-Flash-Next (`qwen4_exp`) by folder/HF
    name, or a local config.json with those model_type values.
    GLM-5.2 stays in-process mlx-lm — do not match a bare "glm-5" prefix.
    Dense Qwen3.8-27B stays in-process mlx-vlm — do not match bare "qwen3.8".
    """
    if not model or not str(model).strip() or mlx_cluster_endpoint(model):
        return False
    text = str(model).strip()
    low = text.lower().replace("\\", "/")
    base = os.path.basename(low.rstrip("/"))
    # Path or basename heuristics (HF folders, aliases).
    if "deepseek-v4" in low or "deepseek_v4" in low:
        return True
    if base.startswith("deepseek-v4") or "v4-flash" in base:
        return True
    # GLM-5.3-Flash (`glm5_next`) — not GLM-5.2 (`glm_moe_dsa`).
    if "glm-5.3" in low or "glm_5.3" in low or "glm5.3" in low or "glm5_next" in low:
        return True
    # Qwen3.8-Flash-Next (`qwen4_exp`). In-process mlx-vlm 0.6.17 loads the
    # language tower but rejects the 76 native-MTP tensors (strict
    # "Received 76 parameters not in model: language_model.mtp.*").
    # Vontra's 8bit-MTP card requires oMLX 0.6.3+ with qwen4_exp MTP.
    if "qwen3.8-flash" in low or "qwen4_exp" in low:
        return True
    # Inkling 2 Mini uses the looped model and tool parser in oMLX.
    if "inkling-2-mini" in low or "inkling2_loop" in low:
        return True
    # Local dir with authoritative config.
    cfg_path = os.path.join(text, "config.json") if os.path.isdir(text) else ""
    if cfg_path and os.path.isfile(cfg_path):
        try:
            with open(cfg_path, encoding="utf-8") as f:
                cfg = json.load(f)
            mt = str((cfg or {}).get("model_type") or "").lower()
            # deepseek_v41 is V4.1 Flash (including 1017). The name check
            # above already matches "deepseek-v4.1"; this is the config
            # path when the folder name does not.
            if mt in (
                "deepseek_v4",
                "deepseek_v41",
                "deepseek_v41_text",
                "glm5_next",
                "qwen4_exp",
                "inkling2_loop",
            ):
                return True
        except Exception:
            pass
    return False


def omlx_api_model_id(model: str) -> str:
    """Map a local folder path to the id oMLX advertises on GET /v1/models.

    oMLX discovers models by scanning --model-dir and registers each by
    **basename** (e.g. DeepSeek-V4-Flash-0731-MXFP4-MLX). Chat listing often
    keeps the absolute path; POSTing that path yields 404:
    Model '/Users/.../DeepSeek-...' not found.
    """
    text = (model or "").strip().rstrip("/\\")
    if not text:
        return text
    expanded = os.path.expanduser(text)
    # Path-like → basename; bare API ids / HF names unchanged.
    if os.path.isabs(expanded) or (os.sep in expanded) or (
        os.altsep is not None and os.altsep in expanded
    ):
        return os.path.basename(expanded)
    return text


def mlx_server_api_model_id(model: str, endpoint: str | None = None) -> str:
    """OpenAI `model` field for MLXServerBackend toward oMLX vs mlx_lm.server."""
    cluster_endpoint = mlx_cluster_endpoint(model)
    if cluster_endpoint and (endpoint or "").rstrip("/") == cluster_endpoint:
        prefix = _mlx_cluster_prefix(model)
        if prefix in _DEEPSEEK_PREFIXES:
            return os.environ.get(f"{prefix}_CHECKPOINT", "").strip() or model
        # Each distributed rank has its own local checkpoint path.
        return "default_model"
    if requires_omlx_server(model):
        return omlx_api_model_id(model)
    ep = (endpoint or "").rstrip("/")
    if ep and ep == omlx_default_endpoint().rstrip("/"):
        return omlx_api_model_id(model)
    return model


def omlx_unload_model(
    model: str,
    endpoint: str | None = None,
    *,
    timeout: float = 180.0,
) -> tuple[bool, str]:
    """POST /v1/models/{id}/unload so Flash weights leave unified memory.

    Needed when switching TUI from oMLX Flash → in-process GLM/Qwen: in-process
    relief only clears MLXBackend._loaded_path (null while Flash was on oMLX),
    so Flash would stay resident (~150GB+) and the next GLM load OOM-kills chat.
    """
    model_id = omlx_api_model_id(model)
    if not model_id:
        return False, "empty model id"
    ep = (endpoint or omlx_default_endpoint()).rstrip("/")
    from urllib.parse import quote

    url = f"{ep}/v1/models/{quote(model_id, safe='')}/unload"
    try:
        req = urllib.request.Request(
            url,
            data=b"{}",
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode(errors="replace")
            try:
                data = json.loads(raw) if raw else {}
            except json.JSONDecodeError:
                data = {}
            if isinstance(data, dict) and data.get("status") == "ok":
                return True, f"unloaded {model_id}"
            return True, f"unload ok ({model_id}): {raw[:120]}"
    except urllib.error.HTTPError as e:
        body = ""
        try:
            body = e.read().decode(errors="replace")
        except Exception:
            pass
        low = body.lower()
        # Already unloaded is success for relief purposes.
        if e.code == 400 and "not loaded" in low:
            return True, f"already unloaded: {model_id}"
        return False, f"HTTP {e.code}: {body[:200] or e.reason}"
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        return False, str(e)


def omlx_list_loaded_model_ids(
    endpoint: str | None = None,
    *,
    timeout: float = 3.0,
) -> list[str]:
    """Ids currently resident in oMLX (`GET /v1/models/status`). Unloaded = omitted."""
    ep = (endpoint or omlx_default_endpoint()).rstrip("/")
    data = _http_get_json(ep + "/v1/models/status", timeout=timeout)
    if not isinstance(data, dict):
        return []
    out: list[str] = []
    for m in data.get("models") or []:
        if isinstance(m, dict) and m.get("loaded") and m.get("id"):
            out.append(str(m["id"]))
    return out


def omlx_advertised_model_ids(
    endpoint: str | None = None,
    *,
    timeout: float = 1.5,
) -> set[str] | None:
    """Basenames on GET /v1/models. None when the server did not answer.

    This is the discovery list, not the loaded set. A teacher oMLX whose
    model dir is not ~/MLX_Models advertises only its own folders.
    """
    ep = (endpoint or omlx_default_endpoint()).rstrip("/")
    data = _http_get_json(ep + "/v1/models", timeout=timeout)
    if not isinstance(data, dict):
        return None
    rows = data.get("data")
    if rows is None:
        rows = data.get("models") or []
    if not isinstance(rows, list):
        return None
    ids: set[str] = set()
    for row in rows:
        if isinstance(row, dict) and row.get("id"):
            ids.add(omlx_api_model_id(str(row["id"])))
        elif isinstance(row, str) and row:
            ids.add(omlx_api_model_id(row))
    return ids


def omlx_serves_model(
    model: str,
    endpoint: str | None = None,
    *,
    timeout: float = 1.5,
) -> bool:
    """True when this oMLX advertises `model`. False if the list is missing."""
    ids = omlx_advertised_model_ids(endpoint, timeout=timeout)
    if not ids:
        return False
    return omlx_api_model_id(model) in ids


def mlx_name_is_resident(
    name: str,
    *,
    in_process_active: str | None = None,
    omlx_loaded: list[str] | None = None,
) -> bool:
    """True when /list should show * for this MLX path or basename.

    `list_mlx_inventory` only knows the in-process mlx_lm cache
    (`MLXBackend._loaded_path`). GLM-5.3 lives in oMLX, so a pinned
    load never got a star (TUI 20260904). Compare via omlx_api_model_id
    because listing rows are full disk paths and oMLX ids are basenames.
    """
    if not name:
        return False
    if in_process_active:
        if name == in_process_active:
            return True
        if omlx_api_model_id(name) == omlx_api_model_id(in_process_active):
            return True
    ids = omlx_loaded if omlx_loaded is not None else omlx_list_loaded_model_ids()
    want = omlx_api_model_id(name)
    return any(omlx_api_model_id(x) == want for x in ids)


def omlx_unload_loaded_for_inprocess(
    *,
    keep: str | None = None,
    endpoint: str | None = None,
) -> list[str]:
    """Unload every resident oMLX model except optional `keep` basename.

    Used before an in-process GLM/Qwen load so orphaned Flash (left behind by
    a dead chat after /model swap) does not OOM the next session.
    """
    keep_id = omlx_api_model_id(keep) if keep else ""
    # Sept 2026: every model staged for a role this session (coder /
    # critic / architect on the same oMLX) is also kept — otherwise the
    # coder's per-stream unload evicts the critic's weights and vice versa.
    keep_ids = {keep_id} if keep_id else set()
    keep_ids |= {omlx_api_model_id(m) for m in OMLX_SESSION_KEEP_MODELS if m}
    # Donkey Kong 20261023 23:07: :8000 was the Growingmodel teacher
    # (only Qwen3.8-27B-mxfp8). Unload-everything-but-DeepSeek aborted
    # that server's in-flight requests, then DeepSeek 404'd.
    if keep_id and not omlx_serves_model(keep_id, endpoint):
        return []
    freed: list[str] = []
    for mid in omlx_list_loaded_model_ids(endpoint):
        if mid in keep_ids:
            continue
        ok, _detail = omlx_unload_model(mid, endpoint)
        if ok:
            freed.append(mid)
    return freed


# Model ids/paths every staged role backend uses this session (filled by
# chat.py / coder.py when slots are staged). Read by
# `omlx_unload_loaded_for_inprocess` so role models are never evicted by
# each other's pre-stream cleanup. Same-model setups are unaffected.
OMLX_SESSION_KEEP_MODELS: set[str] = set()


def endpoint_is_omlx(endpoint: str | None) -> bool:
    """True when endpoint is the configured oMLX base (default :8000)."""
    ep = (endpoint or "").rstrip("/")
    if not ep:
        return False
    return ep == omlx_default_endpoint().rstrip("/")


def omlx_reachable(endpoint: str | None = None, *, timeout: float = 1.0) -> bool:
    """True when this URL is oMLX (GET /api/status returns JSON).

    /v1/models is not enough. mlx_vlm.server and mlx_lm.server answer it
    too, and the LoRA watchdog (training/start.sh) holds :8000 for
    hours. Treating that as oMLX sent Flash-Next to mlx_vlm, which 400'd
    trying to download the local folder name from Hugging Face
    (ROGUELIK 20261012). oMLX 0.6.3+ serves /api/status; those servers 404 it.
    """
    ep = (endpoint or omlx_default_endpoint()).rstrip("/")
    status = _http_get_json(ep + "/api/status", timeout=timeout)
    return isinstance(status, dict)


def _endpoint_host_port(endpoint: str) -> tuple[str, int | None]:
    from urllib.parse import urlparse

    parsed = urlparse(endpoint if "://" in endpoint else "http://" + endpoint)
    return (parsed.hostname or "127.0.0.1"), parsed.port


def _endpoint_on_port(endpoint: str, port: int) -> str:
    host, _port = _endpoint_host_port(endpoint)
    return f"http://{host}:{port}"


def _loopback_host(host: str) -> bool:
    return host.lower() in ("127.0.0.1", "localhost", "::1")


def _tcp_port_open(host: str, port: int, timeout: float = 0.3) -> bool:
    import socket

    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _foreign_openai_server(endpoint: str, *, timeout: float = 1.0) -> bool:
    """OpenAI-compatible listener that is not oMLX. Leave it running."""
    if omlx_reachable(endpoint, timeout=timeout):
        return False
    data = _http_get_json(endpoint.rstrip("/") + "/v1/models", timeout=timeout)
    return isinstance(data, dict)


def _alternate_omlx_endpoint(
    occupied: str,
    model: str | None = None,
) -> str | None:
    """Loopback port that is already oMLX, or free so we can spawn one.

    Does not touch `occupied`. None when every fallback is some other
    server, or the configured host is not loopback (a remote
    OMLX_SERVER_URL must not grow a local server). When `model` is set,
    an oMLX that does not advertise it is skipped so a teacher server
    is not reused.
    """
    host, _port = _endpoint_host_port(occupied)
    if not _loopback_host(host):
        return None
    for port in _OMLX_FALLBACK_PORTS:
        ep = _endpoint_on_port(occupied, port)
        if omlx_reachable(ep, timeout=0.5):
            if model and not omlx_serves_model(model, ep):
                continue
            return ep
        if not _tcp_port_open(host, port):
            return ep
    return None


def omlx_missing_metal_kernels(
    status: dict | None = None, endpoint: str | None = None, *, timeout: float = 3.0,
) -> list[str]:
    """Names of oMLX native Metal kernel packages that are NOT compiled in.

    Reads `GET /api/status` → `custom_kernels` (or a pre-fetched `status`).
    A pip/git `omlx` install without `OMLX_WITH_CUSTOM_KERNEL=1` ships NO
    `_ext` — GLM-5.3 then silently falls back to generic paths (~30x slower
    prefill; this repo ran at 5 tok/s for weeks: DIGDUGDI 20260910, DOOM3DF2
    20260911). Returns [] when every kernel is available OR the server does
    not report the field (older oMLX / non-oMLX server — nothing to judge).
    """
    if status is None:
        ep = (endpoint or omlx_default_endpoint()).rstrip("/")
        status = _http_get_json(ep + "/api/status", timeout=timeout)
    kernels = (status or {}).get("custom_kernels") if isinstance(status, dict) else None
    if not isinstance(kernels, dict):
        return []
    return sorted(
        name for name, info in kernels.items()
        if isinstance(info, dict) and not info.get("available")
    )


def _omlx_required_mlx_version() -> str | None:
    """``0.32.4`` from the installed oMLX wheel's ``mlx==`` pin, if present."""
    py = os.path.join(_omlx_venv_dir(), "bin", "python")
    if not os.path.isfile(py):
        return None
    try:
        r = subprocess.run(
            [py, "-c",
             "import importlib.metadata as m\n"
             "reqs = m.requires('omlx') or []\n"
             "hit = next((x for x in reqs if x.split(';',1)[0].strip().startswith('mlx==')), '')\n"
             "print(hit.split('==',1)[-1].strip() if '==' in hit else '')"],
            capture_output=True, text=True, timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if r.returncode != 0:
        return None
    ver = (r.stdout or "").strip()
    return ver or None


def _repair_omlx_mlx_abi(
    endpoint: str,
    on_status: Callable[[str], None] | None = None,
) -> bool:
    """Install the mlx build oMLX was compiled against, then restart oMLX.

    0.7.2's ``_ext`` binaries need ``mlx==0.32.4``. A ``--no-deps`` wheel
    install leaves the previous mlx (0.32.2 here) and every kernel fails
    ``dlopen`` with ``Symbol not found`` in ``libmlx.dylib``. That is not a
    missing-kernel install. Returns True when a restart was attempted.
    """
    status = _http_get_json(endpoint.rstrip("/") + "/api/status", timeout=3.0)
    kernels = (status or {}).get("custom_kernels") if isinstance(status, dict) else None
    if not isinstance(kernels, dict):
        return False
    errors = [
        str(info.get("import_error") or "")
        for info in kernels.values()
        if isinstance(info, dict) and not info.get("available")
    ]
    if not errors or not any("libmlx" in err or "Symbol not found" in err for err in errors):
        return False
    ver = _omlx_required_mlx_version()
    if not ver:
        return False
    pip = os.path.join(_omlx_venv_dir(), "bin", "pip")
    if not os.path.isfile(pip):
        return False
    if on_status is not None:
        on_status(f"oMLX kernels need mlx {ver}. Installing it and restarting oMLX…")
    try:
        proc = subprocess.run(
            [pip, "install", f"mlx=={ver}", f"mlx-metal=={ver}"],
            capture_output=True, text=True, timeout=300,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    if proc.returncode != 0:
        return False
    try:
        from urllib.parse import urlparse

        parsed = urlparse(endpoint if "://" in endpoint else "http://" + endpoint)
        port = parsed.port or 8000
    except Exception:
        port = 8000
    try:
        listed = subprocess.run(
            ["lsof", "-t", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN"],
            capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        listed = None
    if listed is not None and listed.returncode == 0:
        for token in (listed.stdout or "").split():
            try:
                os.kill(int(token), signal.SIGTERM)
            except (OSError, ValueError):
                pass
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline and _tcp_port_open("127.0.0.1", port):
            time.sleep(0.25)
    ok, _detail = _spawn_omlx_serve(endpoint, on_status=on_status)
    if not ok:
        return False
    deadline = time.monotonic() + 45.0
    while time.monotonic() < deadline:
        if omlx_reachable(endpoint, timeout=1.0):
            return True
        time.sleep(0.4)
    return False


def omlx_require_metal_kernels(
    endpoint: str,
    on_status: Callable[[str], None] | None = None,
) -> None:
    """HARD RULE (Mac): refuse an oMLX server whose Metal kernels are missing.

    Escape hatch for deliberate experiments only: OMLX_ALLOW_NO_KERNELS=1.
    A kernel that fails to load because libmlx is the wrong build is repaired
    here (install the oMLX wheel's mlx pin and restart). A wheel with no
    ``_ext`` at all is still refused.
    """
    missing = omlx_missing_metal_kernels(endpoint=endpoint)
    if not missing:
        return
    if os.environ.get("OMLX_ALLOW_NO_KERNELS", "").lower() in ("1", "true", "yes"):
        print(
            f"WARNING: oMLX at {endpoint} has NO Metal kernels for {missing} — "
            "running ~30x slower (OMLX_ALLOW_NO_KERNELS set).",
            file=sys.stderr,
        )
        return
    if _repair_omlx_mlx_abi(endpoint, on_status):
        missing = omlx_missing_metal_kernels(endpoint=endpoint)
        if not missing:
            return
    raise RuntimeError(
        f"oMLX at {endpoint} is running WITHOUT native Metal kernels "
        f"({', '.join(missing)}). This is a plain pip/git install — GLM/Qwen "
        "decode ~30x slower. Refusing to use it. Fix: install the prebuilt "
        "release wheel into ~/MLX_Models/.omlx-venv (the wheel's mlx pin, "
        "not a --no-deps install onto an older mlx) and restart the server; "
        "verify with GET /api/status → custom_kernels all available. "
        "Override only for experiments: OMLX_ALLOW_NO_KERNELS=1."
    )


def _resolve_omlx_bin() -> str | None:
    """Find an `omlx` CLI: PATH, ~/.omlx/bin, or ~/MLX_Models/.omlx-venv.

    Does not download. First-run install is `_install_omlx_cli`, and only
    when this returns None — a machine that already has oMLX is not touched.
    """
    which = shutil.which("omlx")
    if which:
        return which
    home = os.path.expanduser("~")
    for path in (
        os.path.join(home, ".omlx", "bin", "omlx"),
        os.path.join(home, "MLX_Models", ".omlx-venv", "bin", "omlx"),
    ):
        if os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    return None


# Pinned prebuilt wheels (GitHub release asset digests). Do not follow
# "latest": a .dev tag has broken Flash loads before. Do not
# `pip install git+omlx` — that build ships no Metal `_ext`.
# 0.8.4 adds DeepSeek V4.1 continue_final_message (`partial: true`) support.
_OMLX_AUTO_VERSION = "0.8.4"
_OMLX_WHEEL_SHA256 = {
    "cp311": "1c0c90b8d3120fe549c5d87dfa9813dce84b9a24741d0a16ffb3e109139e116a",
    "cp312": "0f1e350de597ce0d9948003d95cd3cec1f3bc38e85c6ec7b9991ca4b51b96ae6",
    "cp313": "42d5f45c21368d2d1edd5aa843407d545a4188f98dd601284dfe0edca768c230",
}


def _omlx_venv_dir() -> str:
    return os.path.join(os.path.expanduser("~"), "MLX_Models", ".omlx-venv")


def _cp_abi_tag(exe: str) -> str | None:
    """`cp312` for this interpreter, or by asking `exe` when it isn't us."""
    if os.path.realpath(exe) == os.path.realpath(sys.executable):
        return f"cp{sys.version_info.major}{sys.version_info.minor}"
    try:
        r = subprocess.run(
            [exe, "-c", "import sys; print(f'cp{sys.version_info.major}{sys.version_info.minor}')"],
            capture_output=True, text=True, timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if r.returncode != 0:
        return None
    tag = (r.stdout or "").strip()
    return tag or None


def _python_for_omlx_wheel() -> tuple[str, str] | None:
    """(executable, cp tag) that has a pinned oMLX wheel. Chat's Python first."""
    candidates: list[str] = []
    if sys.version_info[:2] in ((3, 11), (3, 12), (3, 13)):
        candidates.append(sys.executable)
    for name in ("python3.12", "python3.13", "python3.11"):
        found = shutil.which(name)
        if found:
            candidates.append(found)
    seen: set[str] = set()
    for exe in candidates:
        real = os.path.realpath(exe)
        if real in seen:
            continue
        seen.add(real)
        tag = _cp_abi_tag(exe)
        if tag in _OMLX_WHEEL_SHA256:
            return exe, tag
    return None


def _sha256_file(path: str, expect: str) -> bool:
    import hashlib

    if not os.path.isfile(path):
        return False
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest() == expect


def _download_file(url: str, dest: str) -> None:
    """Download to dest via a sibling temp file so a partial wheel is not kept."""
    partial = dest + ".partial"
    try:
        urllib.request.urlretrieve(url, partial)
        os.replace(partial, dest)
    finally:
        if os.path.isfile(partial):
            try:
                os.remove(partial)
            except OSError:
                pass


def _tail_text(path: str, limit: int = 800) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError:
        return ""
    text = text.strip()
    if len(text) <= limit:
        return text
    return text[-limit:]


def _install_omlx_cli(
    on_status: Callable[[str], None] | None = None,
) -> tuple[bool, str]:
    """Install the prebuilt oMLX wheel into ~/MLX_Models/.omlx-venv.

    Only called when `_resolve_omlx_bin` found nothing. An existing CLI
    (PATH, app shim, or this venv) is not replaced, so other machines keep
    the oMLX they already run.

    The wheel file is the prebuilt `_ext` + `.metallib`. Its dependencies
    (mlx, mlx-lm, fastapi, …) are installed too: `--no-deps` into an empty
    venv cannot start `omlx serve`.
    """
    if sys.platform != "darwin":
        return False, "oMLX auto-install is macOS-only (no prebuilt wheel for this OS)"
    picked = _python_for_omlx_wheel()
    if picked is None:
        return False, "oMLX wheel needs Python 3.11, 3.12, or 3.13"
    py, tag = picked
    digest = _OMLX_WHEEL_SHA256[tag]
    name = (
        f"omlx-{_OMLX_AUTO_VERSION}-{tag}-{tag}-macosx_15_0_universal2.whl"
    )
    url = (
        "https://github.com/jundot/omlx/releases/download/"
        f"v{_OMLX_AUTO_VERSION}/{name}"
    )
    cache_dir = os.path.join(os.path.expanduser("~"), "MLX_Models", ".cache")
    os.makedirs(cache_dir, exist_ok=True)
    wheel_path = os.path.join(cache_dir, name)
    if on_status is not None:
        on_status(f"Installing oMLX {_OMLX_AUTO_VERSION} (one time)…")
    if not _sha256_file(wheel_path, digest):
        try:
            _download_file(url, wheel_path)
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
            return False, f"could not download oMLX wheel: {e}"
        if not _sha256_file(wheel_path, digest):
            try:
                os.remove(wheel_path)
            except OSError:
                pass
            return False, f"sha256 mismatch for {name}; refused to install"
    venv = _omlx_venv_dir()
    py_venv = os.path.join(venv, "bin", "python")
    if not os.path.isfile(py_venv):
        try:
            subprocess.run(
                [py, "-m", "venv", venv],
                check=True, capture_output=True, text=True, timeout=120,
            )
        except (OSError, subprocess.TimeoutExpired, subprocess.CalledProcessError) as e:
            err = getattr(e, "stderr", None) or repr(e)
            return False, f"could not create {venv}: {str(err)[-500:]}"
    log_path = os.path.join(cache_dir, "omlx-install.log")
    pip = os.path.join(venv, "bin", "pip")
    try:
        with open(log_path, "w", encoding="utf-8") as log:
            proc = subprocess.run(
                [pip, "install", wheel_path],
                stdout=log, stderr=subprocess.STDOUT, timeout=600,
            )
    except (OSError, subprocess.TimeoutExpired) as e:
        return False, f"pip install oMLX failed: {e}"
    if proc.returncode != 0:
        tail = _tail_text(log_path)
        return False, f"pip install oMLX failed (log {log_path}): {tail}"
    cli = os.path.join(venv, "bin", "omlx")
    if not (os.path.isfile(cli) and os.access(cli, os.X_OK)):
        return False, f"pip finished but {cli} is missing"
    return True, cli


def _omlx_model_dir() -> str:
    """Directory oMLX should scan for MLX model folders."""
    env = (os.environ.get("OMLX_MODEL_DIR") or os.environ.get("MLX_MODELS_DIR") or "").strip()
    if env:
        # MLX_MODELS_DIR may be ':'-separated; take the first existing root.
        for part in env.split(":"):
            p = os.path.expanduser(part.strip())
            if p and os.path.isdir(p):
                return p
    default = os.path.join(os.path.expanduser("~"), "MLX_Models")
    return default


def _spawn_omlx_serve(
    endpoint: str,
    on_status: Callable[[str], None] | None = None,
) -> tuple[bool, str]:
    """Detached `omlx serve`. Installs the CLI first if this Mac has none.

    Does not wait for readiness. A found CLI is used as-is (no reinstall).
    `open -a oMLX` is not used: it returns before we know the app exists,
    then chat waits the full timeout on a server that never binds.
    """
    bin_path = _resolve_omlx_bin()
    install_detail = ""
    if not bin_path:
        if on_status is not None:
            on_status("oMLX CLI not found — installing the prebuilt release wheel…")
        ok, install_detail = _install_omlx_cli(on_status)
        if ok:
            bin_path = _resolve_omlx_bin()
    model_dir = _omlx_model_dir()
    # Parse port from endpoint for --port (default 8000).
    port = "8000"
    try:
        from urllib.parse import urlparse

        parsed = urlparse(endpoint if "://" in endpoint else "http://" + endpoint)
        if parsed.port:
            port = str(parsed.port)
    except Exception:
        pass

    if bin_path:
        cmd = [
            bin_path,
            "serve",
            "--model-dir",
            model_dir,
            "--hot-cache-max-size",
            # oMLX 0.5.7 CLI rejects percentages ("20%") — use absolute GB.
            # Admin UI may show "%"; settings.json must be parseable by serve.
            "32GB",
            "--port",
            port,
        ]
        try:
            subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
            return True, f"spawned {' '.join(cmd)}"
        except OSError as e:
            return False, f"failed to spawn omlx serve: {e!r}"

    # Menu-bar app only when the bundle is actually on disk. It binds its
    # own port (usually 8000); chat cannot pass --port, so this is a last
    # resort after the CLI install did not produce a binary.
    app_candidates = (
        "/Applications/oMLX.app",
        os.path.expanduser("~/Applications/oMLX.app"),
    )
    for app in app_candidates:
        if os.path.isdir(app):
            try:
                subprocess.Popen(
                    ["open", app],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    stdin=subprocess.DEVNULL,
                    start_new_session=True,
                )
                return True, f"opened {app}"
            except OSError as e:
                return False, f"failed to open {app}: {e!r}"
    return False, install_detail or "oMLX CLI install did not produce a binary"


def _omlx_model_settings_path() -> str:
    """Per-model oMLX settings. Read once when the server process starts."""
    return os.path.join(os.path.expanduser("~"), ".omlx", "model_settings.json")


def _mtp_heads_declared(cfg: dict) -> bool:
    """True when config declares a native MTP / DSpark head.

    Mirrors oMLX ``_has_mtp_heads`` / ``_has_dspark_heads`` well enough to
    decide the speed default without opening weight shards.
    """
    cfgs: list[dict] = [cfg]
    text = cfg.get("text_config")
    if isinstance(text, dict):
        cfgs.append(text)
    for c in cfgs:
        if int(c.get("dspark_block_size") or 0) > 0 and (
            c.get("dspark_target_layer_ids") or ()
        ):
            return True
        if int(c.get("mtp_num_hidden_layers") or 0) > 0:
            return True
        if int(c.get("num_nextn_predict_layers") or 0) > 0:
            return True
    mtp_cfg = cfg.get("mtp_config") or {}
    if isinstance(mtp_cfg, dict) and int(mtp_cfg.get("num_nextn_predict_layers") or 0) > 0:
        return True
    return False


def _lightning_mtp_model_type(model_type: str) -> bool:
    """Model types whose Lightning MTP toggle oMLX will accept."""
    mt = (model_type or "").strip()
    if not mt:
        return False
    if mt == "qwen4_exp":
        return True
    return (
        mt.startswith("qwen3_5")
        or mt.startswith("qwen3_6")
        or mt.startswith("deepseek_v4")
        or mt.startswith("nemotron_h")
        or mt in {
            "mimo_v2",
            "mimo_v2_flash",
            "glm_moe_dsa",
            "glm5_next",
            "gemma4",
            "gemma4_unified",
            "inkling",
            "inkling_mm_model",
            "step3p7",
        }
    )


def omlx_speed_flags_for_config(cfg: dict) -> dict:
    """Speed flags for one checkpoint. Empty when the model does not benefit.

    Native MTP only. ``vlm_mtp_enabled`` is Gemma's external drafter and
    stays off. KV-cache quantization stays off: it trades quality for RAM
    this machine does not need. Engram SSD offload stays off so tables
    stay in RAM when they fit.
    """
    if not isinstance(cfg, dict):
        return {}
    quant = cfg.get("quantization_config") or {}
    if isinstance(quant, dict) and str(quant.get("quant_method") or "").lower() == "paroquant":
        return {}
    mt = str(cfg.get("model_type") or "")
    flags: dict = {}
    if _lightning_mtp_model_type(mt) and _mtp_heads_declared(cfg):
        flags["mtp_enabled"] = True
    # V4.1 CED is the prefill path the 0.7.2 speed table measured.
    # Unsupported layouts fall back inside oMLX.
    if mt == "deepseek_v41":
        flags["deepseek_v41_ced_prefill_enabled"] = True
    # 8-bit Flash-Next is outside the oQe fused-decode allow-list.
    if mt == "qwen4_exp" and flags.get("mtp_enabled"):
        flags["qwen4_gdn_decode_wide_proj"] = True
    return flags


def apply_omlx_speed_defaults() -> list[str]:
    """Merge speed flags into ~/.omlx/model_settings.json. Returns ids changed.

    Called before oMLX is spawned. A process that is already listening
    does not re-read this file; the next start does. Other keys on a
    model (pin, sampling) are left as they are. Native MTP cannot share
    a record with DFlash or Gemma ``vlm_mtp_enabled``, so those are
    turned off when MTP is turned on — oMLX would otherwise drop the
    whole record at load.
    """
    changed: list[str] = []
    path = _omlx_model_settings_path()
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        data = {"version": 1, "models": {}}
    except (OSError, json.JSONDecodeError, ValueError):
        return changed
    if not isinstance(data, dict):
        return changed
    models = data.get("models")
    if models is None:
        models = {}
        data["models"] = models
    if not isinstance(models, dict):
        return changed
    data.setdefault("version", 1)
    for model_id, cfg in _iter_omlx_model_configs():
        flags = omlx_speed_flags_for_config(cfg)
        if not flags:
            continue
        rec = models.get(model_id)
        if not isinstance(rec, dict):
            rec = {}
        new = dict(rec)
        if flags.get("mtp_enabled"):
            if new.get("dflash_enabled"):
                new["dflash_enabled"] = False
            if new.get("vlm_mtp_enabled"):
                new["vlm_mtp_enabled"] = False
        new.update(flags)
        if model_id in models and new == rec:
            continue
        models[model_id] = new
        changed.append(model_id)
    if not changed:
        return changed
    parent = os.path.dirname(path)
    os.makedirs(parent, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return changed


def _iter_omlx_model_configs() -> list[tuple[str, dict]]:
    """(folder basename, config) for one level of the oMLX model dir."""
    root = _omlx_model_dir()
    found: list[tuple[str, dict]] = []
    if not os.path.isdir(root):
        return found
    for name in sorted(os.listdir(root)):
        if name.startswith(".") or _is_broken_glm53_6bit(name):
            continue
        cfg_path = os.path.join(root, name, "config.json")
        if not os.path.isfile(cfg_path):
            continue
        try:
            with open(cfg_path, encoding="utf-8") as f:
                cfg = json.load(f)
        except (OSError, json.JSONDecodeError, ValueError):
            continue
        if isinstance(cfg, dict):
            found.append((name, cfg))
    return found


def ensure_omlx_server(
    *,
    timeout_s: float = 120.0,
    on_status: Callable[[str], None] | None = None,
    model: str | None = None,
) -> str:
    """Ensure oMLX is reachable; spawn it if needed. Returns endpoint URL.

    Raises RuntimeError with an install/start hint when the server never comes up.

    If the default port is mlx_vlm / mlx_lm (answers /v1/models, no
    /api/status), leave that process alone and use 8001–8003. Other
    machines run the LoRA watchdog on :8000; killing it would stop training.
    An oMLX that does not advertise `model` is left running too (the
    Growingmodel teacher on :8000 only has Qwen). An explicit
    OMLX_SERVER_URL is never moved.

    Before the reachability check, local checkpoints that benefit get
    speed defaults in ``model_settings.json`` (native MTP, V4.1 CED
    prefill, Flash-Next wide fused decode). The file is what a new
    oMLX process loads.
    """
    global _OMLX_ENDPOINT_OVERRIDE
    endpoint = omlx_default_endpoint()
    conflict = _local_model_cluster_conflict(model or "", endpoint)
    if conflict:
        raise RuntimeError(conflict)
    try:
        changed = apply_omlx_speed_defaults()
    except OSError:
        changed = []
    if changed and on_status is not None:
        names = ", ".join(changed)
        if omlx_reachable(endpoint):
            on_status(
                f"Speed defaults saved for {names}. This oMLX is already "
                "running, so they apply the next time it starts."
            )
        else:
            on_status(f"Speed defaults on for {names}.")
    explicit = bool((os.environ.get("OMLX_SERVER_URL") or "").strip())
    if omlx_reachable(endpoint):
        if not model or omlx_serves_model(model, endpoint):
            # HARD RULE (Mac): never build on an oMLX without Metal kernels.
            omlx_require_metal_kernels(endpoint, on_status=on_status)
            return endpoint
        want = omlx_api_model_id(model)
        if explicit:
            raise RuntimeError(
                f"{endpoint} is oMLX but does not serve {want}. "
                "OMLX_SERVER_URL is set, so it was not moved. "
                "Left that server running."
            )
        if on_status is not None:
            on_status(
                f"{endpoint} does not serve {want}. "
                "Leaving that oMLX running."
            )
        moved = _alternate_omlx_endpoint(endpoint, model)
        if not moved:
            raise RuntimeError(
                f"{endpoint} does not serve {want} and ports "
                f"{', '.join(str(p) for p in _OMLX_FALLBACK_PORTS)} "
                "are not free. Left the server on "
                f"{endpoint} running."
            )
        if omlx_reachable(moved) and omlx_serves_model(model, moved):
            omlx_require_metal_kernels(moved, on_status=on_status)
            _OMLX_ENDPOINT_OVERRIDE = moved.rstrip("/")
            return moved
        endpoint = moved

    if _foreign_openai_server(endpoint):
        if explicit:
            raise RuntimeError(
                f"{endpoint} answers /v1/models but is not oMLX "
                "(no GET /api/status). That port is another MLX server "
                "(mlx_vlm / mlx_lm — often the LoRA watchdog). "
                "Flash-class models need oMLX 0.6.3+. "
                "OMLX_SERVER_URL is set, so it was not moved. "
                "Point OMLX_SERVER_URL at oMLX, or unset it."
            )
        moved = _alternate_omlx_endpoint(endpoint)
        if not moved:
            raise RuntimeError(
                f"{endpoint} is not oMLX and ports "
                f"{', '.join(str(p) for p in _OMLX_FALLBACK_PORTS)} "
                "are not free. Left the server on "
                f"{endpoint} running. Free one fallback port or set "
                "OMLX_SERVER_URL to an oMLX base URL."
            )
        if omlx_reachable(moved):
            omlx_require_metal_kernels(moved, on_status=on_status)
            _OMLX_ENDPOINT_OVERRIDE = moved.rstrip("/")
            return moved
        endpoint = moved

    ok, detail = _spawn_omlx_serve(endpoint, on_status=on_status)
    if not ok:
        raise RuntimeError(
            f"This architecture needs oMLX but could not start it at {endpoint}: {detail}"
        )

    # Longer poll than Ollama — oMLX cold start / Metal init is slower.
    deadline = time.monotonic() + max(5.0, float(timeout_s))
    while time.monotonic() < deadline:
        if omlx_reachable(endpoint, timeout=1.5):
            omlx_require_metal_kernels(endpoint, on_status=on_status)  # HARD RULE, see above
            # Remember a fallback port so the next /new does not talk to
            # the foreign server on the default port again.
            _host, port = _endpoint_host_port(endpoint)
            if port and port != 8000 and not explicit:
                _OMLX_ENDPOINT_OVERRIDE = endpoint.rstrip("/")
            return endpoint
        time.sleep(0.5)

    raise RuntimeError(
        f"oMLX did not become reachable at {endpoint!r} within {timeout_s:.0f}s "
        f"(start detail: {detail}). Check /Applications/oMLX.app or "
        "`omlx serve --model-dir ~/MLX_Models`, then /model again."
    )


def mlx_endpoint_for_model(model: str) -> str:
    """Endpoint for an MLX model pick: oMLX URL for deepseek_v4 /
    deepseek_v41 / glm5_next / qwen4_exp, else in-process unless the user
    explicitly requested mlx-server via env.
    """
    if cluster_endpoint := mlx_cluster_endpoint(model):
        return cluster_endpoint
    if requires_omlx_server(model):
        return omlx_default_endpoint()
    if _mlx_server_mode_requested():
        return _mlx_server_endpoint_url()
    return _MLX_IN_PROCESS_ENDPOINT


# -----------------------------------------------------------------------------
# Convenience listing — used by chat.py /list and similar surfaces.
# -----------------------------------------------------------------------------


def release_idle_model(info: BackendInfo) -> bool:
    """Release one previous local selection. Never evict an entire server."""
    model, endpoint = info.model, (info.endpoint or "").rstrip("/")
    if not model or not endpoint or info.name in ("openai", "anthropic"):
        return False
    if info.name == "mlx" and endpoint == _MLX_IN_PROCESS_ENDPOINT:
        resident = MLXBackend._loaded_path or MLXBackend._loaded_vlm_path
        if resident != model:
            return False
        if MLXBackend._load_lock and MLXBackend._load_lock.locked():
            raise RuntimeError(f"{model} is still loading.")
        return bool(MLXBackend.release_weights(wait_for_metal=True))
    if not _loopback_host(_endpoint_host_port(endpoint)[0]):
        return False
    if info.name == "ollama":
        # Use the original daemon, including pinned secondary slots. Ask its
        # scheduler to expire only these weights, then wait for actual removal.
        def resident_tag(*, required=False):
            data = _http_get_json(endpoint + "/api/ps", timeout=2)
            if data is None and not required:
                # An unavailable old daemon must not trap the user on it.
                return None
            if not isinstance(data, dict) or not isinstance(data.get("models"), list):
                raise RuntimeError(f"Cannot confirm Ollama residency at {endpoint}.")
            for row in data["models"]:
                if not isinstance(row, dict):
                    continue
                tag = row.get("name") or row.get("model")
                if isinstance(tag, str) and tag.removesuffix(":latest") == model.removesuffix(":latest"):
                    if row.get("active_requests") or row.get("loading"):
                        raise RuntimeError(f"{tag} is busy.")
                    return tag
            return None

        tag = resident_tag()
        if not tag:
            return False
        ok, detail = unload_ollama_model(tag, endpoint)
        if not ok:
            raise RuntimeError(detail)
        deadline = time.monotonic() + 10
        while resident_tag(required=True):
            if time.monotonic() >= deadline:
                raise RuntimeError(f"{tag} is still resident on {endpoint}.")
            time.sleep(0.15)
        return True
    if managed_local_qwen(info):
        return stop_idle_local_qwen(model)
    if info.name == "vllm" and managed_ada_model(model, endpoint):
        # Only the app-managed service, with explicit idle scheduler evidence.
        unit = "agent-learning-qwen4.service"
        ctl = ["systemctl", "--user"]
        if subprocess.run([*ctl, "is-active", "--quiet", unit]).returncode:
            return False
        with urllib.request.urlopen(endpoint + "/metrics", timeout=2) as response:
            metrics = response.read().decode()
        counts = re.findall(
            r"^vllm:num_requests_(running|waiting)(?:\{[^\n]*?\})?\s+([\d.eE+-]+)", metrics, re.M,
        )
        if {key for key, _ in counts} != {"running", "waiting"} or any(float(v) != 0 for _, v in counts):
            raise RuntimeError(f"Cannot confirm {model} is idle.")
        subprocess.run([*ctl, "stop", unit], check=True)
        return True
    if info.name != "mlx":
        return False
    prefix = _mlx_cluster_prefix(model, endpoint)
    if prefix:
        swap = os.getenv("MLX_CLUSTER_SWAP_LOCK")
        if not swap or endpoint != mlx_cluster_endpoint(model):
            return False
        import fcntl
        with open(swap, "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            _stop_idle_mlx_cluster(prefix, allow_switch=True)
        return True
    if endpoint_is_omlx(endpoint) and omlx_api_model_id(model) in omlx_list_loaded_model_ids(endpoint):
        status = _http_get_json(endpoint + "/api/status", timeout=2)
        if (not isinstance(status, dict) or status.get("active_requests") != 0
                or status.get("waiting_requests") or status.get("models_loading")):
            raise RuntimeError(f"Cannot confirm {model} is idle.")
        ok, detail = omlx_unload_model(model, endpoint)
        if not ok:
            raise RuntimeError(detail)
        return True
    return False


def unload_ollama_model(name: str, endpoint: str | None = None) -> tuple[bool, str]:
    """Tell Ollama to evict `name` from VRAM by POSTing keep_alive=0.

    Tries /api/chat (empty messages) then /api/generate — the agent loads
    models via chat, and either endpoint accepts keep_alive=0 to drop VRAM.
    """
    base = (endpoint or _ollama_endpoint()).rstrip("/")
    attempts = [
        (
            base + "/api/chat",
            {"model": name, "messages": [], "keep_alive": 0},
        ),
        (
            base + "/api/generate",
            {"model": name, "prompt": "", "keep_alive": 0},
        ),
    ]
    last_err = ""
    for url, body in attempts:
        data = _http_post_json(url, body, timeout=30.0)
        if data is None:
            last_err = f"no response from {url}"
            continue
        if data.get("done_reason") == "unload" or data.get("done") is True:
            return True, f"unloaded {name!r}"
    if last_err:
        return False, last_err
    # Active chat sessions use keep_alive=-1 and can reload immediately.
    time.sleep(0.4)
    still = [
        m for m in _ollama_running_models(base)
        if name in (m.get("name") or "")
    ]
    if still:
        return (
            False,
            f"still loaded at {base.rsplit(':', 1)[-1]} after unload "
            "(stop the running game session, or another client is holding the model)",
        )
    return True, f"unloaded {name!r}"


def auto_fix_ollama_tensor_split(endpoint: str | None = None) -> tuple[bool, str]:
    """On large-GPU workstations, drop tensor-split Ollama VRAM before a session.

    Uses existing ``/unload`` machinery (``keep_alive=0``). No manual
    ``OLLAMA_SCHED_SPREAD`` or systemd edits required. Skipped on small-GPU
    topologies where split may be intentional. Disable with
    ``AGENT_NO_AUTO_OLLAMA_GPU_FIX=1``.
    """
    if os.environ.get("AGENT_NO_AUTO_OLLAMA_GPU_FIX", "").strip().lower() in (
        "1", "true", "yes", "on",
    ):
        return False, ""
    try:
        import gpu_status as gs
    except Exception:
        return False, ""
    snap = gs.snapshot_gpus(force=True)
    if not gs.ollama_is_tensor_split(snap):
        return False, ""
    if not gs.prefer_single_gpu_workstation(snap):
        return False, ""
    results = unload_all_ollama_models(endpoint)
    if not results:
        return False, ""
    names = [n for n, ok, _ in results if ok]
    if not names:
        err = results[0][2] if results else "unload failed"
        return False, err
    gs.snapshot_gpus(force=True)
    return True, (
        "released split Ollama VRAM — next LLM request reloads "
        f"({', '.join(names)})"
    )


# Standard multi-GPU slot ports (mirrors ensure_ollama_slot_daemons_for_chat).
_OLLAMA_SLOT_PORTS = (11434, 11435, 11436)


def ollama_unload_probe_bases() -> list[str]:
    """All Ollama HTTP bases to probe for /unload all (deduped by port)."""
    try:
        import gpu_status as gs
        bases = list(gs.ollama_all_api_bases())
    except Exception:
        bases = [_ollama_endpoint()]
    by_port: dict[int, str] = {}
    for raw in bases:
        m = re.search(r":(\d+)$", raw.rstrip("/"))
        if not m:
            continue
        port = int(m.group(1))
        by_port.setdefault(port, f"http://127.0.0.1:{port}")
    for port in _OLLAMA_SLOT_PORTS:
        base = f"http://127.0.0.1:{port}"
        if port not in by_port and _endpoint_ready(base):
            by_port[port] = base
    return [by_port[p] for p in sorted(by_port)]


def _unload_all_at_endpoint(base: str) -> list[tuple[str, bool, str]]:
    loaded = _ollama_running_models(base)
    return [
        (m["name"], *unload_ollama_model(m["name"], endpoint=base))
        for m in loaded
    ]


def unload_all_ollama_models(endpoint: str | None = None) -> list[tuple[str, bool, str]]:
    """Walk /api/ps and unload every loaded model.

    When ``endpoint`` is None, every reachable Ollama daemon is probed
    (slot 1–3 on the 4-GPU box, not only ``OLLAMA_HOST``). Messages
    include the endpoint so multi-daemon runs are easy to audit.
    """
    if endpoint is not None:
        return _unload_all_at_endpoint(endpoint.rstrip("/"))

    results: list[tuple[str, bool, str]] = []
    for base in ollama_unload_probe_bases():
        for name, ok, msg in _unload_all_at_endpoint(base):
            port = base.rsplit(":", 1)[-1]
            results.append((name, ok, f"{msg} ({port})"))
    return results


def mlx_server_pids() -> list[int]:
    """PIDs of running mlx_lm.server processes — for /unload mlx hints."""
    try:
        r = subprocess.run(
            ["ps", "-axo", "pid,command"],
            capture_output=True, text=True, timeout=2.0,
        )
    except (subprocess.TimeoutExpired, OSError):
        return []
    if r.returncode != 0:
        return []
    pids: list[int] = []
    for line in r.stdout.splitlines():
        if "mlx_lm.server" not in line and "mlx_lm/server.py" not in line:
            continue
        parts = line.strip().split(None, 1)
        if not parts:
            continue
        try:
            pids.append(int(parts[0]))
        except ValueError:
            continue
    return pids


def list_ollama_inventory() -> tuple[list[str], set[str]]:
    """(installed_chat_tags, currently_loaded_tags) — for /list display.

    Filters non-chat tags (z-image, embedders, ...) so the numbered list
    only includes models that can actually answer /load N. The "loaded"
    set merges /api/ps across every probed Ollama slot (11434–11436), not
    only OLLAMA_HOST — so ``*`` in /list matches what /unload all touches.
    """
    installed: list[str] = []
    loaded: set[str] = set()
    bases = ollama_unload_probe_bases()
    for base in bases:
        if not installed:
            installed = _ollama_installed_models(base)
        for m in _ollama_running_models(base):
            if m.get("name"):
                loaded.add(m["name"])
    return [n for n in installed if _is_chat_capable_tag(n)], loaded


def list_mlx_inventory() -> tuple[list[str], str | None]:
    """(downloaded_chat_models, active_model_or_None) — for /list display."""
    cluster_models = []
    managed_paths = set()
    for prefix in _MLX_CLUSTER_PREFIXES:
        model = os.environ.get(f"{prefix}_MODEL", "").strip()
        if not mlx_cluster_endpoint(model):
            continue
        cluster_models.append(model)
        # A single checkpoint can have multiple launch options. Show those
        # choices without offering the raw folder as another local model.
        checkpoint = os.environ.get(f"{prefix}_CHECKPOINT", "").strip()
        if checkpoint:
            path = Path(checkpoint).expanduser()
            if not path.is_absolute():
                path = Path.home() / "MLX_Models" / path
            managed_paths.add(str(path))
    if _mlx_server_mode_requested():
        endpoint = _mlx_server_endpoint_url()
        data = _http_get_json(endpoint.rstrip("/") + "/v1/models", timeout=1.0)
        if data is None:
            return cluster_models, None
        all_ids = [
            m["id"] for m in (data.get("data") or [])
            if isinstance(m, dict) and m.get("id")
        ]
        active = (
            _mlx_process_model_arg()
            or (os.environ.get("MLX_MODEL") or "").strip()
            or None
        )
        downloaded = [
            name for name in all_ids
            if _is_chat_capable_tag(name) and not _is_broken_glm53_6bit(name)
        ]
        if (
            active
            and active not in downloaded
            and active in all_ids
            and not _is_broken_glm53_6bit(active)
        ):
            downloaded.append(active)
        return list(dict.fromkeys([*downloaded, *cluster_models])), active

    active = MLXBackend._loaded_path
    configured = (os.environ.get("MLX_MODEL") or "").strip()
    local_paths = list_local_mlx_models()

    merged: list[str] = []
    seen: set[str] = managed_paths.copy()
    for path in local_paths:
        base = os.path.basename(path)
        if path in seen or base in seen:
            continue
        # The chat-cap check has to look at the full path: HF cache
        # layouts put the SHA in basename and the model id 2 levels up
        # (`hub/models--<org>--<name>/snapshots/<sha>`), so checking
        # only `base` would let embedding models slip through.
        if not _is_chat_capable_tag(path) or _is_broken_glm53_6bit(path):
            continue
        merged.append(path)
        seen.add(path)
        seen.add(base)
    if active and active not in seen and not _is_broken_glm53_6bit(active):
        merged.append(active)
    if configured and configured not in seen and not _is_broken_glm53_6bit(configured):
        merged.append(configured)
    return list(dict.fromkeys([*merged, *cluster_models])), active


def discover_local_vlm() -> str | None:
    """First locally-downloaded MLX model whose name classifies as VLM.

    Used by GameAgent to auto-enable the vision_judge visual-progress
    check when a vision-capable model is available on disk — keeps the
    judge entirely local (no Anthropic fallback). Returns None when no
    local VLM is found; callers must treat None as "no signal", not as
    an error.
    """
    downloaded, _active = list_mlx_inventory()
    for entry in downloaded:
        base = entry.split("/")[-1] if "/" in entry else entry
        if classify_model_modality(base) == "vlm" and fast_qwen.marker(entry) is None:  # never load a second copy of it
            return entry
    # Also scan dirs that list_mlx_inventory's _is_chat_capable_tag may
    # filter out — some VLM packagings don't ship a chat template marker
    # in the path. Fall through to a direct scan of the same dirs.
    for root in _default_mlx_search_dirs():
        for path in _scan_mlx_models_dir(root):
            base = path.split("/")[-1] if "/" in path else path
            if classify_model_modality(base) == "vlm" and fast_qwen.marker(path) is None:
                return path
    return None


def _default_mlx_search_dirs() -> list[str]:
    """Where to look for locally-downloaded MLX models.

    Override per-machine via the MLX_MODELS_DIR env var (single path or
    `:`-separated list). Defaults cover the common machine layouts the
    user has used: `~/MLX_Models`, then HF cache.
    """
    home = os.path.expanduser("~")
    return [
        os.path.join(home, "MLX_Models"),
        os.path.join(home, "Models_MLX"),
        os.path.join(home, ".cache", "huggingface", "hub"),
        "/opt/mlx_models",
    ]


# Affine GLM-5.3 6-bit does not load on oMLX 0.7.0: the MTP expert
# down_proj is 8-bit and the loader builds that block at 6-bit
# (expected 384, got 512), then caches a 409. The oQ4 folder is the
# GLM-5.3 chat should launch. The 6-bit files stay on disk.
_BROKEN_GLM53_6BIT_BASENAME = "GLM-5.3-Flash-MLX-6bit"


def _is_broken_glm53_6bit(name: str) -> bool:
    """True for the GLM-5.3 affine 6-bit folder or its oMLX model id."""
    base = os.path.basename(str(name or "").replace("\\", "/").rstrip("/"))
    return base == _BROKEN_GLM53_6BIT_BASENAME


def _is_glm53_oq4_name(name: str) -> bool:
    low = os.path.basename(str(name or "").replace("\\", "/").rstrip("/")).lower()
    return "glm-5.3" in low and "oq4" in low


def _find_glm53_oq4_dir() -> str | None:
    """Local GLM-5.3 oQ4 directory, once its weights are on disk."""
    roots: list[str] = []
    raw_env = (os.environ.get("MLX_MODELS_DIR") or "").strip()
    if raw_env:
        roots.extend(p.strip() for p in raw_env.split(":") if p.strip())
    roots.extend(_default_mlx_search_dirs())
    found: list[str] = []
    seen: set[str] = set()
    for root in roots:
        root = os.path.expanduser(root)
        if not root or root in seen or not os.path.isdir(root):
            continue
        seen.add(root)
        try:
            children = list(os.scandir(root))
        except OSError:
            continue
        for entry in children:
            if not entry.is_dir(follow_symlinks=False):
                continue
            if not _is_glm53_oq4_name(entry.name):
                continue
            if _is_mlx_model_dir(entry.path):
                found.append(os.path.abspath(entry.path))
    found.sort()
    return found[0] if found else None


def _is_mlx_model_dir(path: str) -> bool:
    """Skip classification checkpoints that share the HF cache with chat models."""
    try:
        if not any(name.endswith(".safetensors") for name in os.listdir(path)):
            return False
        with open(os.path.join(path, "config.json"), encoding="utf-8") as f:
            config = json.load(f)
    except (OSError, ValueError):
        return False
    if not isinstance(config, dict):
        return False
    architectures = config.get("architectures")
    return not (
        isinstance(architectures, list) and architectures
        and all(str(arch).endswith(("ForSequenceClassification", "ForTokenClassification"))
                for arch in architectures)
    )


def _scan_mlx_models_dir(root: str) -> list[str]:
    """Find downloaded MLX model directories under `root`.

    Direct children that look like model dirs win. We also walk one
    level into HF-cache style layouts (`models--org--name/snapshots/<sha>/`)
    and into `<project>/checkpoints/latest` (the small model's 30-minute save).
    """
    out: list[str] = []
    if not root or not os.path.isdir(root):
        return out
    seen: set[str] = set()
    try:
        children = list(os.scandir(root))
    except OSError:
        return out
    for entry in children:
        if not entry.is_dir(follow_symlinks=False):
            continue
        # Leave GLM-5.3-Flash-MLX-6bit on disk, but never offer it.
        if _is_broken_glm53_6bit(entry.name):
            continue
        if _is_mlx_model_dir(entry.path):
            ap = os.path.abspath(entry.path)
            if ap not in seen:
                out.append(ap)
                seen.add(ap)
            continue
        # Small-model trainer overwrites this every 30 minutes. /list shows it as "latest".
        latest = os.path.join(entry.path, "checkpoints", "latest")
        if os.path.isdir(latest) and _is_mlx_model_dir(latest):
            ap = os.path.abspath(latest)
            if ap not in seen:
                out.append(ap)
                seen.add(ap)
        snapshots = os.path.join(entry.path, "snapshots")
        if os.path.isdir(snapshots):
            try:
                for snap in os.scandir(snapshots):
                    if snap.is_dir(follow_symlinks=False) and _is_mlx_model_dir(snap.path):
                        ap = os.path.abspath(snap.path)
                        if ap not in seen:
                            out.append(ap)
                            seen.add(ap)
            except OSError:
                pass
    out.sort()
    return out


def list_local_mlx_models() -> list[str]:
    """All locally-downloaded MLX model paths the user can launch.

    Walks every entry in MLX_MODELS_DIR (env-overridable, `:`-separated)
    plus the platform defaults from `_default_mlx_search_dirs`. Result
    is a stable, deduped list of absolute directory paths suitable for
    passing to `mlx_lm.server --model <path>`.
    """
    raw_env = (os.environ.get("MLX_MODELS_DIR") or "").strip()
    roots: list[str] = []
    if raw_env:
        roots.extend(p.strip() for p in raw_env.split(":") if p.strip())
    roots.extend(_default_mlx_search_dirs())
    out: list[str] = []
    seen: set[str] = set()
    for r in roots:
        for p in _scan_mlx_models_dir(os.path.expanduser(r)):
            if p not in seen:
                out.append(p)
                seen.add(p)
    return out


def mlx_endpoint_url() -> str:
    """Public alias for the MLX endpoint (in-process label or server URL)."""
    return _mlx_endpoint()


def ollama_endpoint_url(slot: int = 1) -> str:
    """Public alias for the resolved Ollama endpoint URL (per model slot)."""
    return _ollama_endpoint_for_slot(slot)


def ollama_context_length(endpoint: str, model: str) -> int | None:
    """Native context length from ``/api/show``; None if unreachable."""
    return _ollama_show_context_length(endpoint, model)
