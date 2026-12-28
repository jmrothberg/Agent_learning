"""Unit tests for backend.detect_backend() — pure-function probes via mocks.

The Ollama path still reaches out via urllib (/api/ps, /api/tags). The
MLX path now resolves entirely locally: MLX_MODEL env, then a filesystem
scan for downloaded models (no HTTP, no mlx_lm.server). We stub the
relevant probes so the test runs offline and deterministically.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch  # noqa: F401 - retained for downstream test additions

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import backend  # noqa: E402


def test_ollama_backend_forwards_keep_alive(monkeypatch):
    seen: dict = {}

    async def fake_stream_chat_with_retry(client, model, messages, **kwargs):
        seen.update(kwargs)
        return backend.StreamResult(
            text="ok", tokens=1, duration_s=0.01, stalled=False
        )

    monkeypatch.setattr(
        backend, "stream_chat_with_retry", fake_stream_chat_with_retry
    )
    be = backend.OllamaBackend(backend.BackendInfo(
        name="ollama",
        model="qwen3.6:27b-q8_0",
        source="test",
        endpoint="http://127.0.0.1:11434",
    ))

    result = asyncio.run(be.stream_chat(
        [{"role": "user", "content": "hi"}],
        options={"temperature": 0.1},
        keep_alive=-1,
    ))

    assert result.text == "ok"
    assert seen["keep_alive"] == -1
    assert seen["options"] == {"temperature": 0.1}


# ---------------------------------------------------------------------------
# Fakes for the probes detect_backend uses.
# ---------------------------------------------------------------------------


def _fake_http(routes: dict[str, dict | None]):
    """Returns a function suitable for monkey-patching backend._http_get_json.

    `routes` maps a URL substring → JSON payload (or None to simulate a
    network error). The first matching substring wins.
    """
    def fake(url: str, timeout: float = 5.0):
        for needle, payload in routes.items():
            if needle in url:
                return payload
        return None
    return fake


def _fake_local_mlx(paths: list[str]):
    """Returns a function suitable for monkey-patching backend.list_local_mlx_models."""
    def fake() -> list[str]:
        return list(paths)
    return fake


@pytest.fixture(autouse=True)
def clear_env(monkeypatch):
    """Strip env vars that would otherwise short-circuit detection."""
    for key in ("OLLAMA_MODEL", "CHAT_OLLAMA_MODEL", "MLX_MODEL", "LLM_BACKEND",
                "OLLAMA_HOST", "MLX_SERVER_URL", "MLX_HOST", "OMLX_SERVER_URL", "VLLM_SERVER_URL", "VLLM_SERVER_URL2", "VLLM_SERVER_URL3"):
        monkeypatch.delenv(key, raising=False)
    for prefix in backend._MLX_CLUSTER_PREFIXES:
        for suffix in ("MODEL", "URL", "CHECKPOINT", "STARTUP_LOG", "LAUNCHER", "READY_FILE", "SWAP_LOCK"):
            monkeypatch.delenv(f"{prefix}_{suffix}", raising=False)
    monkeypatch.setattr(backend, "heretic_configured", lambda: False)
    monkeypatch.setattr(backend, "UNBOUND_SERVICE", "unused-test-service.service")
    # A relocated oMLX port must not leak into the next test.
    monkeypatch.setattr(backend, "_OMLX_ENDPOINT_OVERRIDE", None)


@pytest.fixture(autouse=True)
def isolate_mlx_state():
    """Ensure MLXBackend's class-level model cache doesn't leak across tests
    (a previous test loading a fake path would otherwise show up in
    list_mlx_inventory's "active" return)."""
    prev_path = backend.MLXBackend._loaded_path
    prev_model = backend.MLXBackend._loaded_model
    prev_tok = backend.MLXBackend._loaded_tokenizer
    backend.MLXBackend._loaded_path = None
    backend.MLXBackend._loaded_model = None
    backend.MLXBackend._loaded_tokenizer = None
    yield
    backend.MLXBackend._loaded_path = prev_path
    backend.MLXBackend._loaded_model = prev_model
    backend.MLXBackend._loaded_tokenizer = prev_tok


# ---------------------------------------------------------------------------
# Detection scenarios.
# ---------------------------------------------------------------------------


def test_auto_prefers_loaded_heretic_over_ollama(monkeypatch):
    """ASTEROI3 20261225: Qwen4 Heretic was loaded and starred, but auto
    skipped :8017 and started Ollama gemma. Prefer the resident Heretic."""
    monkeypatch.setattr(
        backend, "_http_get_json",
        _fake_http({
            "/api/ps": {"models": [{
                "name": "gemma4:12b-q8", "expires_at": "2030-01-01T00:00:00Z",
                "details": {}, "context_length": 32768,
            }]},
            "8017/v1/models": {"data": [{"id": backend.HERETIC_MODEL}]},
        }),
    )
    monkeypatch.setattr(backend, "list_local_mlx_models", _fake_local_mlx([]))
    monkeypatch.setattr(backend, "heretic_configured", lambda: True)
    monkeypatch.delenv("VLLM_SERVER_URL", raising=False)

    info = backend.detect_backend("auto")
    assert info.name == "vllm"
    assert info.model == backend.HERETIC_MODEL
    assert info.endpoint == backend.HERETIC_URL


def test_only_ollama_loaded_picks_ollama(monkeypatch):
    """Ollama up with a chat model loaded, no local MLX models → Ollama."""
    monkeypatch.setattr(
        backend, "_http_get_json",
        _fake_http({
            "/api/ps": {"models": [{
                "name": "qwen3.6:27b", "expires_at": "2030-01-01T00:00:00Z",
                "details": {"parameter_size": "27B"},
                "context_length": 32768,
            }]},
        }),
    )
    monkeypatch.setattr(backend, "list_local_mlx_models", _fake_local_mlx([]))

    info = backend.detect_backend("auto")
    assert info.name == "ollama"
    assert info.model == "qwen3.6:27b"
    assert "loaded in ollama" in info.source


def test_only_mlx_local_picks_mlx(monkeypatch):
    """A single local MLX model present, Ollama down → MLX."""
    monkeypatch.setattr(backend, "_http_get_json", _fake_http({}))
    monkeypatch.setattr(
        backend, "list_local_mlx_models",
        _fake_local_mlx(["/home/u/MLX_Models/Qwen3.6-27B-mxfp8"]),
    )

    info = backend.detect_backend("auto")
    assert info.name == "mlx"
    assert info.model == "/home/u/MLX_Models/Qwen3.6-27B-mxfp8"
    assert "only local MLX" in info.source
    assert info.endpoint == "in-process"


def test_both_available_mlx_wins(monkeypatch):
    """Ollama loaded AND a local MLX model present → MLX wins."""
    monkeypatch.setattr(
        backend, "_http_get_json",
        _fake_http({
            "/api/ps": {"models": [{
                "name": "qwen3.6:27b", "expires_at": "2030-01-01T00:00:00Z",
                "details": {}, "context_length": 32768,
            }]},
        }),
    )
    monkeypatch.setattr(
        backend, "list_local_mlx_models",
        _fake_local_mlx(["/m/Llama-3-8B-Instruct-4bit"]),
    )

    info = backend.detect_backend("auto")
    assert info.name == "mlx"


def test_llm_backend_env_forces_ollama(monkeypatch):
    """LLM_BACKEND=ollama overrides MLX preference even when MLX is available."""
    monkeypatch.setattr(
        backend, "_http_get_json",
        _fake_http({
            "/api/ps": {"models": [{
                "name": "qwen3.6:27b", "expires_at": "2030-01-01T00:00:00Z",
                "details": {}, "context_length": 32768,
            }]},
        }),
    )
    monkeypatch.setattr(
        backend, "list_local_mlx_models",
        _fake_local_mlx(["/m/Foo"]),
    )
    monkeypatch.setenv("LLM_BACKEND", "ollama")

    info = backend.detect_backend()
    assert info.name == "ollama"


def test_mlx_env_overrides_local_scan(monkeypatch):
    """MLX_MODEL env wins over any local-disk scan results."""
    monkeypatch.setattr(backend, "_http_get_json", _fake_http({}))
    monkeypatch.setattr(
        backend, "list_local_mlx_models",
        _fake_local_mlx(["/disk/SomeOther"]),
    )
    monkeypatch.setenv("MLX_MODEL", "/explicit/path/Qwen-via-env")

    info = backend.detect_backend("mlx")
    assert info.model == "/explicit/path/Qwen-via-env"
    assert "MLX_MODEL" in info.source


def test_mlx_multiple_local_picks_first_with_warning(monkeypatch):
    """Multiple local MLX models → pick first with a 'set MLX_MODEL' hint."""
    monkeypatch.setattr(backend, "_http_get_json", _fake_http({}))
    monkeypatch.setattr(
        backend, "list_local_mlx_models",
        _fake_local_mlx(["/m/A", "/m/B", "/m/C"]),
    )

    info = backend.detect_backend("mlx")
    assert info.model == "/m/A"
    assert "set MLX_MODEL" in info.source


def test_ollama_model_env_overrides_loaded(monkeypatch):
    """OLLAMA_MODEL env wins over the freshest /api/ps entry."""
    monkeypatch.setattr(
        backend, "_http_get_json",
        _fake_http({
            "/api/ps": {"models": [{
                "name": "qwen3.6:27b", "expires_at": "2030-01-01T00:00:00Z",
                "details": {}, "context_length": 32768,
            }]},
        }),
    )
    monkeypatch.setattr(backend, "list_local_mlx_models", _fake_local_mlx([]))
    monkeypatch.setenv("OLLAMA_MODEL", "gpt-oss:latest")

    info = backend.detect_backend("auto")
    assert info.name == "ollama"
    assert info.model == "gpt-oss:latest"
    assert "OLLAMA_MODEL" in info.source


def test_neither_reachable_raises(monkeypatch):
    """No daemon up and no local MLX → RuntimeError with a useful hint."""
    monkeypatch.setattr(backend, "_http_get_json", _fake_http({}))
    monkeypatch.setattr(backend, "list_local_mlx_models", _fake_local_mlx([]))

    with pytest.raises(RuntimeError, match="No LLM backend reachable"):
        backend.detect_backend("auto")


def test_force_mlx_when_no_model_raises(monkeypatch):
    """LLM_BACKEND=mlx but no MLX_MODEL and no local scan → clear error."""
    monkeypatch.setattr(backend, "_http_get_json", _fake_http({}))
    monkeypatch.setattr(backend, "list_local_mlx_models", _fake_local_mlx([]))

    with pytest.raises(RuntimeError, match="no MLX model could be resolved"):
        backend.detect_backend("mlx")


def test_picks_freshest_ollama_by_expires_at(monkeypatch):
    """When /api/ps lists multiple, sort by expires_at desc and pick freshest."""
    monkeypatch.setattr(
        backend, "_http_get_json",
        _fake_http({
            "/api/ps": {"models": [
                {"name": "old:7b", "expires_at": "2020-01-01T00:00:00Z",
                 "details": {}, "context_length": 8192},
                {"name": "fresh:27b", "expires_at": "2030-01-01T00:00:00Z",
                 "details": {}, "context_length": 32768},
            ]},
        }),
    )
    monkeypatch.setattr(backend, "list_local_mlx_models", _fake_local_mlx([]))

    info = backend.detect_backend("ollama")
    assert info.model == "fresh:27b"


def test_filters_non_chat_tags(monkeypatch):
    """Z-Image / embedding models in /api/ps must not be picked."""
    monkeypatch.setattr(
        backend, "_http_get_json",
        _fake_http({
            "/api/ps": {"models": [
                # Most-recently-used is a diffuser; should be skipped.
                {"name": "x/z-image-turbo:latest", "expires_at": "2030-01-01T00:00:00Z",
                 "details": {}, "context_length": 0},
                {"name": "qwen3.6:27b", "expires_at": "2025-01-01T00:00:00Z",
                 "details": {}, "context_length": 32768},
            ]},
        }),
    )
    monkeypatch.setattr(backend, "list_local_mlx_models", _fake_local_mlx([]))

    info = backend.detect_backend("ollama")
    assert info.model == "qwen3.6:27b"


def test_mlx_local_filters_non_chat(monkeypatch):
    """Local MLX scan must skip embedding/diffuser-shaped paths."""
    monkeypatch.setattr(backend, "_http_get_json", _fake_http({}))
    # First entry contains a non-chat fragment ("z-image"); should be skipped.
    monkeypatch.setattr(
        backend, "list_local_mlx_models",
        _fake_local_mlx(["/m/z-image-turbo", "/m/Qwen3.6-27B-mxfp8"]),
    )

    info = backend.detect_backend("mlx")
    assert info.model == "/m/Qwen3.6-27B-mxfp8"


def test_mlx_server_accepts_openai_base_url(monkeypatch):
    import backend

    monkeypatch.setenv("MLX_SERVER_URL", "http://127.0.0.1:8082/v1/")
    assert backend._mlx_server_endpoint_url() == "http://127.0.0.1:8082"


def test_mlx_server_url_forces_server_backend(monkeypatch):
    monkeypatch.setenv("MLX_SERVER_URL", "http://127.0.0.1:8080")
    monkeypatch.setattr(
        backend, "_http_get_json",
        _fake_http({
            "/v1/models": {"data": [{"id": "Qwen3.6-27B-mxfp8"}]},
        }),
    )

    info = backend.detect_backend("mlx")
    assert info.name == "mlx"
    assert info.endpoint == "http://127.0.0.1:8080"
    assert info.model == "Qwen3.6-27B-mxfp8"
    assert "mlx_lm.server" in info.source or "/v1/models" in info.source


def test_llm_backend_mlx_server(monkeypatch):
    monkeypatch.setenv("LLM_BACKEND", "mlx-server")
    monkeypatch.setattr(
        backend, "_http_get_json",
        _fake_http({
            "/v1/models": {"data": [{"id": "local-model"}]},
        }),
    )

    info = backend.detect_backend()
    assert info.endpoint == "http://127.0.0.1:8080"
    assert info.model == "local-model"


def test_make_backend_routes_http_mlx_to_server():
    info = backend.BackendInfo(
        name="mlx",
        model="foo",
        source="test",
        endpoint="http://127.0.0.1:8080",
    )
    be = backend.make_backend(info)
    assert isinstance(be, backend.MLXServerBackend)


def test_make_backend_routes_in_process_mlx():
    info = backend.BackendInfo(
        name="mlx",
        model="/m/foo",
        source="test",
        endpoint="in-process",
    )
    be = backend.make_backend(info)
    assert isinstance(be, backend.MLXBackend)


def test_mlx_server_is_vlm_matches_list_badge():
    """ /list uses classify_model_modality; /ref used backend.is_vlm().

    Hardcoded False on MLXServerBackend made Flash-Next look [VLM] in
    /list and text-only on /ref (bomberman 20260901).
    """
    vlm = backend.MLXServerBackend(backend.BackendInfo(
        name="mlx-server",
        model="Qwen3.8-Flash-Next-MLX-8bit-MTP",
        source="test",
        endpoint="http://127.0.0.1:8080",
    ))
    glm53 = backend.MLXServerBackend(backend.BackendInfo(
        name="mlx-server",
        model="GLM-5.3-Flash-MLX-6bit",
        source="test",
        endpoint="http://127.0.0.1:8080",
    ))
    text = backend.MLXServerBackend(backend.BackendInfo(
        name="mlx-server",
        model="GLM-5.2-MLX-4bit",
        source="test",
        endpoint="http://127.0.0.1:8080",
    ))
    assert asyncio.run(vlm.is_vlm()) is True
    assert asyncio.run(glm53.is_vlm()) is True
    assert asyncio.run(text.is_vlm()) is False


def test_mlx_name_is_resident_matches_omlx_basename():
    """ /list rows are disk paths; oMLX status ids are folder names."""
    path = "/Users/jonathanrothberg/MLX_Models/GLM-5.3-Flash-MLX-6bit"
    assert backend.mlx_name_is_resident(
        path, omlx_loaded=["GLM-5.3-Flash-MLX-6bit"]
    ) is True
    assert backend.mlx_name_is_resident(
        path, omlx_loaded=["Qwen3.8-27B-Uncensored-MLX"]
    ) is False
    assert backend.mlx_name_is_resident(
        path, in_process_active=path, omlx_loaded=[]
    ) is True


def test_mlx_server_stream_forwards_openai_image_parts():
    src = inspect.getsource(backend.MLXServerBackend._stream_once)
    assert "_openai_messages_with_images" in src
    png = b"\x89PNG\r\n\x1a\nxxxx"
    msgs = [{"role": "user", "content": "look", "images": [png]}]
    out = backend._openai_messages_with_images(msgs)
    assert out[0]["content"][1]["type"] == "image_url"
    stripped = backend._strip_ollama_only_fields(out)
    assert "images" not in stripped[0]
    assert stripped[0]["content"][1]["type"] == "image_url"


def test_mlx_server_url_forces_server_backend(monkeypatch):
    monkeypatch.setenv("MLX_SERVER_URL", "http://127.0.0.1:8080")
    monkeypatch.setattr(
        backend, "_http_get_json",
        _fake_http({
            "/v1/models": {"data": [{"id": "Qwen3.6-27B-mxfp8"}]},
        }),
    )

    info = backend.detect_backend("mlx")
    assert info.name == "mlx"
    assert info.endpoint == "http://127.0.0.1:8080"
    assert info.model == "Qwen3.6-27B-mxfp8"
    assert "mlx_lm.server" in info.source or "/v1/models" in info.source


def test_llm_backend_mlx_server(monkeypatch):
    monkeypatch.setenv("LLM_BACKEND", "mlx-server")
    monkeypatch.setattr(
        backend, "_http_get_json",
        _fake_http({
            "/v1/models": {"data": [{"id": "local-model"}]},
        }),
    )

    info = backend.detect_backend()
    assert info.endpoint == "http://127.0.0.1:8080"
    assert info.model == "local-model"


# --- Qwen3.8 thinking / first-build prefill ----------------------------------


def test_qwen38_chat_template_defaults_to_medium_not_high(monkeypatch):
    """Official levels are xhigh, medium, low. There is no 'high'.
    Harness default is medium (tag parser); native jinja default is xhigh."""
    monkeypatch.delenv("QWEN_REASONING_EFFORT", raising=False)
    monkeypatch.delenv("REASONING_EFFORT", raising=False)
    monkeypatch.delenv("QWEN_ENABLE_THINKING", raising=False)
    kw = backend.chat_template_thinking_kwargs(
        "/Users/jonathanrothberg/MLX_Models/Qwen3.8-27B-mxfp8"
    )
    assert kw == {"enable_thinking": True, "reasoning_effort": "medium"}
    assert "high" not in kw.values()
    assert backend.chat_template_thinking_kwargs("Qwen3.6-27B-mxfp8") == {}
    assert backend.chat_template_thinking_kwargs(None) == {}


def test_qwen38_reasoning_effort_env_and_aliases(monkeypatch):
    monkeypatch.delenv("REASONING_EFFORT", raising=False)
    monkeypatch.setenv("QWEN_REASONING_EFFORT", "high")
    kw = backend.chat_template_thinking_kwargs("qwen3.8-27b")
    assert kw["reasoning_effort"] == "xhigh"  # 'high' is illegal in jinja
    monkeypatch.setenv("QWEN_REASONING_EFFORT", "max")
    assert backend.chat_template_thinking_kwargs("qwen3.8-27b")[
        "reasoning_effort"
    ] == "xhigh"
    monkeypatch.setenv("QWEN_REASONING_EFFORT", "medium")
    assert backend.chat_template_thinking_kwargs("qwen3.8-27b")[
        "reasoning_effort"
    ] == "medium"
    monkeypatch.setenv("QWEN_REASONING_EFFORT", "low")
    assert backend.chat_template_thinking_kwargs("qwen3.8-27b")[
        "reasoning_effort"
    ] == "low"
    monkeypatch.setenv("QWEN_REASONING_EFFORT", "xhigh")
    assert backend.chat_template_thinking_kwargs("qwen3.8-27b")[
        "reasoning_effort"
    ] == "xhigh"
    monkeypatch.setenv("QWEN_ENABLE_THINKING", "0")
    assert backend.chat_template_thinking_kwargs("qwen3.8-27b") == {
        "enable_thinking": False
    }


def test_qwen38_stage_aware_effort_low_on_fix_turns(monkeypatch):
    """Sept 2026 /640png traces: 91-98% of completion tokens were hidden CoT;
    patch turns burned 60-105 s for <=67 visible tokens. Fix/patch turns drop
    to low; plan / first build keep medium; explicit env wins everywhere;
    GLM-5.3 follows the same stage ladder (merged 2026-09-11 with the
    /thinking family mapping); other families still return {}."""
    monkeypatch.delenv("QWEN_REASONING_EFFORT", raising=False)
    monkeypatch.delenv("REASONING_EFFORT", raising=False)
    monkeypatch.delenv("QWEN_ENABLE_THINKING", raising=False)
    m = "Qwen3.8-Flash-Next-MLX-8bit-MTP"
    assert backend.chat_template_thinking_kwargs(m, stage="fix")["reasoning_effort"] == "low"
    assert backend.chat_template_thinking_kwargs(m, stage="patch")["reasoning_effort"] == "low"
    assert backend.chat_template_thinking_kwargs(m, stage="plan")["reasoning_effort"] == "medium"
    assert backend.chat_template_thinking_kwargs(m, stage="first_build")["reasoning_effort"] == "medium"
    assert backend.chat_template_thinking_kwargs(m, stage=None)["reasoning_effort"] == "medium"
    # Explicit env overrides the stage default.
    monkeypatch.setenv("QWEN_REASONING_EFFORT", "xhigh")
    assert backend.chat_template_thinking_kwargs(m, stage="fix")["reasoning_effort"] == "xhigh"
    monkeypatch.delenv("QWEN_REASONING_EFFORT", raising=False)
    # GLM-5.3 drops to low on fix turns too (legal value; plan stays high).
    assert backend.chat_template_thinking_kwargs("GLM-5.3-Flash-MLX-6bit", stage="fix") == {
        "reasoning_effort": "low"
    }
    assert backend.chat_template_thinking_kwargs("GLM-5.3-Flash-MLX-6bit", stage="plan") == {
        "reasoning_effort": "high"
    }
    # Families without an effort knob are unchanged.
    assert backend.chat_template_thinking_kwargs("GLM-5.2-MLX", stage="fix") == {}
    # apply_chat_template_safe consumes `_stage` and does not forward it.
    seen: dict = {}

    def _apply(*a, **kw):
        seen.update(kw)
        return "P"

    assert backend.apply_chat_template_safe(_apply, m, [], tokenize=False, _stage="fix") == "P"
    assert "_stage" not in seen
    assert seen["reasoning_effort"] == "low"
    # `_stage` never reaches the oMLX wire body (not an _MLX_OPTION_KEYS entry).
    assert "_stage" not in backend._MLX_OPTION_KEYS



def test_thinking_closed_prefill_holds_effort_for_prefix_cache(monkeypatch):
    """DOOM3DF3 20260911: <patch> prefill closes think → 0 thinking tokens;
    medium→low still rewrote the system prompt and busted the 32k prefix
    cache (TTFT 41s). Hold effort at plan default when thinking is closed.
    """
    monkeypatch.delenv("QWEN_REASONING_EFFORT", raising=False)
    monkeypatch.delenv("REASONING_EFFORT", raising=False)
    monkeypatch.delenv("QWEN_ENABLE_THINKING", raising=False)
    m = "Qwen3.8-Flash-Next-MLX-8bit-MTP"
    # Without the flag: fix turns still drop to low.
    assert backend.chat_template_thinking_kwargs(m, stage="fix")["reasoning_effort"] == "low"
    # With thinking-closed prefill: stay at medium (cache-identical to plan).
    held = backend.chat_template_thinking_kwargs(
        m, stage="fix", thinking_closed_prefill=True,
    )
    assert held["reasoning_effort"] == "medium"
    assert held["enable_thinking"] is True
    # Explicit env still wins.
    monkeypatch.setenv("QWEN_REASONING_EFFORT", "low")
    assert backend.chat_template_thinking_kwargs(
        m, stage="fix", thinking_closed_prefill=True,
    )["reasoning_effort"] == "low"
    monkeypatch.delenv("QWEN_REASONING_EFFORT", raising=False)
    # apply_chat_template_safe consumes the flag.
    seen: dict = {}

    def _apply(*a, **kw):
        seen.update(kw)
        return "P"

    out = backend.apply_chat_template_safe(
        _apply, m, [], _stage="fix", _thinking_closed_prefill=True,
    )
    assert out == "P"
    assert seen.get("reasoning_effort") == "medium"
    assert "_thinking_closed_prefill" not in seen
    assert "_stage" not in seen


def test_omlx_qwen38_keeps_thinking_and_closes_html_prefill(monkeypatch):
    """Plan still thinks. HTML prefill must be sent as a `partial` assistant
    message so oMLX continues it (continue_final_message) instead of
    rendering it as a finished turn + new <think> (DIGDUGDI 20260910_162103
    doubled `<html_file>`). No `</think>` prefix: both local templates emit a
    closed empty think block themselves, and a prefix breaks GLM's
    continue_final_message substring check."""
    monkeypatch.delenv("QWEN_ENABLE_THINKING", raising=False)
    monkeypatch.delenv("QWEN_REASONING_EFFORT", raising=False)
    monkeypatch.delenv("REASONING_EFFORT", raising=False)
    model = "Qwen3.8-Flash-Next-MLX-8bit-MTP"
    assert backend.chat_template_thinking_kwargs(model) == {
        "enable_thinking": True, "reasoning_effort": "medium",
    }
    plan = [{"role": "user", "content": "plan please"}]
    assert backend.omlx_messages_close_think_prefill(plan, model) == plan
    prefill = [
        {"role": "user", "content": "build"},
        {"role": "assistant", "content": "<html_file>\n<!DOCTYPE html>\n"},
    ]
    out = backend.omlx_messages_close_think_prefill(prefill, model)
    assert out[-1]["content"] == "<html_file>\n<!DOCTYPE html>\n"
    assert out[-1]["partial"] is True
    assert "partial" not in prefill[-1]  # input not mutated
    # GLM-5.3: same shape; a legacy `</think>` prefix is stripped.
    glm_prefill = [
        {"role": "assistant", "content": "</think>\n\n<html_file>\n<!DOCTYPE html>\n"},
    ]
    glm_out = backend.omlx_messages_close_think_prefill(
        glm_prefill, "GLM-5.3-Flash-MLX-6bit"
    )
    assert glm_out[-1]["content"] == "<html_file>\n<!DOCTYPE html>\n"
    assert glm_out[-1]["partial"] is True


def test_glm53_thinking_default_is_high_not_max(monkeypatch):
    """GLM jinja: omit/unknown → max. Harness must send high for medium."""
    monkeypatch.delenv("REASONING_EFFORT", raising=False)
    monkeypatch.delenv("QWEN_REASONING_EFFORT", raising=False)
    monkeypatch.delenv("QWEN_ENABLE_THINKING", raising=False)
    glm = "GLM-5.3-Flash-MLX-6bit"
    assert backend.chat_template_thinking_kwargs(glm) == {
        "reasoning_effort": "high",
    }
    assert backend.map_think_level_for_model(glm, "medium") == "high"
    monkeypatch.setenv("REASONING_EFFORT", "max")
    assert backend.chat_template_thinking_kwargs(glm) == {
        "reasoning_effort": "max",
    }
    monkeypatch.setenv("REASONING_EFFORT", "low")
    assert backend.chat_template_thinking_kwargs(glm)["reasoning_effort"] == "low"
    monkeypatch.setenv("REASONING_EFFORT", "high")
    assert backend.chat_template_thinking_kwargs(glm)["reasoning_effort"] == "high"
    monkeypatch.setenv("REASONING_EFFORT", "off")
    assert backend.chat_template_thinking_kwargs(glm)["reasoning_effort"] == "low"
    # Folder / oMLX ids that are glm5_next, not GLM-5.2.
    assert backend._thinking_family("glm5_next") == "glm53"
    assert backend._thinking_family("GLM-5.2-MLX") is None
    assert backend.chat_template_thinking_kwargs("Qwen3.6-27B") == {}


def test_deepseek_v41_thinking_effort_mapping(monkeypatch):
    """DeepSeek V4.1 encoder defaults to high; harness maps medium→low and supports off."""
    monkeypatch.delenv("REASONING_EFFORT", raising=False)
    monkeypatch.delenv("QWEN_REASONING_EFFORT", raising=False)
    monkeypatch.delenv("QWEN_ENABLE_THINKING", raising=False)
    ds = "DeepSeek-V4.1-Flash-1017-oQ4e-mtp"
    assert backend._thinking_family(ds) == "deepseek_v41"
    assert backend._thinking_family("DeepSeek-V4-Flash-0731-MXFP4-MLX") is None
    assert backend.chat_template_thinking_kwargs(ds) == {
        "enable_thinking": True,
        "reasoning_effort": "low",
    }
    assert backend.map_think_level_for_model(ds, "medium") == "low"
    assert backend.map_think_level_for_model(ds, "high") == "high"
    assert backend.map_think_level_for_model(ds, "max") == "max"
    monkeypatch.setenv("REASONING_EFFORT", "high")
    assert backend.chat_template_thinking_kwargs(ds) == {
        "enable_thinking": True,
        "reasoning_effort": "high",
    }
    monkeypatch.setenv("REASONING_EFFORT", "off")
    assert backend.chat_template_thinking_kwargs(ds) == {
        "enable_thinking": False,
    }


def test_qwen38_never_forwards_illegal_effort(monkeypatch):
    """Template: raise_exception if effort not in xhigh|medium|low."""
    for raw in ("high", "max", "ultra", "HIGH", ""):
        monkeypatch.setenv("QWEN_REASONING_EFFORT", raw)
        kw = backend.chat_template_thinking_kwargs("qwen3.8-27b")
        effort = kw.get("reasoning_effort")
        assert effort in ("xhigh", "medium", "low")
        # high/max/ultra alias to xhigh; other junk (empty) → harness medium.
        if raw.strip().lower() in ("high", "max", "ultra"):
            assert effort == "xhigh"
        elif raw.strip().lower() not in backend._QWEN38_REASONING_EFFORTS:
            assert effort == "medium"


def test_apply_chat_template_safe_retries_on_valueerror():
    """xhigh/high must not take down the turn if the template raises."""
    calls: list[dict] = []

    def boom(*_a, **kwargs):
        calls.append(kwargs)
        if "reasoning_effort" in kwargs:
            raise ValueError("Unexpected reasoning effort high")
        return "OK"

    out = backend.apply_chat_template_safe(
        boom, "qwen3.8-27b", [{"role": "user", "content": "hi"}]
    )
    assert out == "OK"
    assert any("reasoning_effort" in c for c in calls)
    assert calls[-1].get("reasoning_effort") is None


def test_append_assistant_prefill_closes_open_think():
    """Open <think> + html_file prefill must not dump code into CoT."""
    prompt = "<|im_start|>assistant\n<think>\n"
    prefill = "<html_file>\n<!DOCTYPE html>\n"
    out = backend.append_assistant_prefill(prompt, prefill)
    assert "</think>" in out
    assert out.index("</think>") < out.index("<html_file>")
    # Already-closed think (enable_thinking=False) stays a simple concat.
    closed = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    out2 = backend.append_assistant_prefill(closed, prefill)
    assert out2 == closed + prefill


def test_backend_mlx_passes_qwen38_thinking_kwargs():
    """Both MLX chat-template call sites must use the safe wrapper and
    append_assistant_prefill — wiring grep, not a live model load."""
    src = Path(backend.__file__).read_text(encoding="utf-8")
    assert src.count("apply_chat_template_safe(") >= 3  # def + 2 call sites
    assert src.count("append_assistant_prefill(") >= 3


# --- oMLX / DeepSeek-V4 helpers ----------------------------------------------


def test_requires_omlx_server_by_name():
    assert backend.requires_omlx_server(
        "/Users/x/MLX_Models/DeepSeek-V4-Flash-0731-MXFP4-MLX"
    )
    assert backend.requires_omlx_server("DeepSeek-V4-Flash-0731-MXFP4-MLX")
    assert backend.requires_omlx_server("vontra/deepseek_v4_flash")
    # V4.1 Flash 1017 oQ4e — same oMLX route. Not a live load test.
    assert backend.requires_omlx_server(
        "/Users/x/MLX_Models/DeepSeek-V4.1-Flash-1017-oQ4e-mtp"
    )
    assert backend.requires_omlx_server(
        "mlx-community/DeepSeek-V4.1-Flash-1017-oQ4e-mtp"
    )
    assert backend.requires_omlx_server("GLM-5.3-Flash-MLX-6bit")
    assert backend.requires_omlx_server(
        "/Users/x/MLX_Models/GLM-5.3-Flash-MLX-6bit"
    )
    assert backend.requires_omlx_server("orcarouter/GLM-5.3-Flash-MLX")
    # Qwen3.8-Flash-Next (`qwen4_exp` + native MTP) — not dense Qwen3.8-27B.
    assert backend.requires_omlx_server(
        "/Users/x/MLX_Models/Qwen3.8-Flash-Next-MLX-8bit-MTP"
    )
    assert backend.requires_omlx_server("Vontra/Qwen3.8-Flash-Next-MLX-8bit-MTP")
    assert not backend.requires_omlx_server("GLM-5.2-MLX-4bit")
    assert not backend.requires_omlx_server("Qwen3.6-27B-mxfp8")
    assert not backend.requires_omlx_server("Qwen3.8-27B-mxfp8")
    assert not backend.requires_omlx_server("")


def test_omlx_speed_defaults_for_mtp_models(tmp_path, monkeypatch):
    """Native MTP + V4.1 CED + Flash-Next wide decode. Other keys stay."""
    deepseek = tmp_path / "DeepSeek-V4.1-Flash-1017-oQ4e-mtp"
    deepseek.mkdir()
    (deepseek / "config.json").write_text(json.dumps({
        "model_type": "deepseek_v41",
        "text_config": {
            "dspark_block_size": 5,
            "dspark_target_layer_ids": [1],
            "num_nextn_predict_layers": 3,
        },
    }))
    flash = tmp_path / "Qwen3.8-Flash-Next-MLX-8bit-MTP"
    flash.mkdir()
    (flash / "config.json").write_text(json.dumps({
        "model_type": "qwen4_exp",
        "text_config": {"mtp_num_hidden_layers": 1},
    }))
    glm = tmp_path / "GLM-5.3-Flash-MLX-oQ4-MTP"
    glm.mkdir()
    (glm / "config.json").write_text(json.dumps({
        "model_type": "glm5_next",
        "text_config": {"num_nextn_predict_layers": 1},
    }))
    plain = tmp_path / "MiniCPM5-2B-Base"
    plain.mkdir()
    (plain / "config.json").write_text(json.dumps({"model_type": "llama"}))
    # Has MTP heads but DFlash was on — MTP must win and DFlash go off.
    qwen = tmp_path / "Qwen3.8-27B-mxfp8"
    qwen.mkdir()
    (qwen / "config.json").write_text(json.dumps({
        "model_type": "qwen3_5",
        "text_config": {"mtp_num_hidden_layers": 1},
    }))
    settings = tmp_path / "model_settings.json"
    settings.write_text(json.dumps({
        "version": 1,
        "models": {
            "Qwen3.8-Flash-Next-MLX-8bit-MTP": {
                "is_pinned": False,
                "mtp_num_draft_tokens": 4,
            },
            "Qwen3.8-27B-mxfp8": {"dflash_enabled": True, "vlm_mtp_enabled": True},
        },
    }))
    monkeypatch.setattr(backend, "_omlx_model_dir", lambda: str(tmp_path))
    monkeypatch.setattr(backend, "_omlx_model_settings_path", lambda: str(settings))

    changed = backend.apply_omlx_speed_defaults()
    assert "DeepSeek-V4.1-Flash-1017-oQ4e-mtp" in changed
    assert "Qwen3.8-Flash-Next-MLX-8bit-MTP" in changed
    assert "GLM-5.3-Flash-MLX-oQ4-MTP" in changed
    data = json.loads(settings.read_text())
    ds = data["models"]["DeepSeek-V4.1-Flash-1017-oQ4e-mtp"]
    assert ds["mtp_enabled"] is True
    assert ds["deepseek_v41_ced_prefill_enabled"] is True
    qn = data["models"]["Qwen3.8-Flash-Next-MLX-8bit-MTP"]
    assert qn["mtp_enabled"] is True
    assert qn["qwen4_gdn_decode_wide_proj"] is True
    assert qn["is_pinned"] is False
    assert qn["mtp_num_draft_tokens"] == 4
    assert data["models"]["GLM-5.3-Flash-MLX-oQ4-MTP"]["mtp_enabled"] is True
    assert "deepseek_v41_ced_prefill_enabled" not in data["models"]["GLM-5.3-Flash-MLX-oQ4-MTP"]
    qw = data["models"]["Qwen3.8-27B-mxfp8"]
    assert qw["mtp_enabled"] is True
    assert qw["dflash_enabled"] is False
    assert qw["vlm_mtp_enabled"] is False
    assert "MiniCPM5-2B-Base" not in data["models"]
    assert backend.apply_omlx_speed_defaults() == []


def test_omlx_api_model_id_strips_path():
    # oMLX log 2026-08-04: POST with absolute path → 404; basename works.
    assert (
        backend.omlx_api_model_id(
            "/Users/jonathanrothberg/MLX_Models/DeepSeek-V4-Flash-0731-MXFP4-MLX"
        )
        == "DeepSeek-V4-Flash-0731-MXFP4-MLX"
    )
    assert (
        backend.omlx_api_model_id("DeepSeek-V4-Flash-0731-MXFP4-MLX")
        == "DeepSeek-V4-Flash-0731-MXFP4-MLX"
    )
    assert backend.mlx_server_api_model_id(
        "/Users/x/MLX_Models/DeepSeek-V4-Flash-0731-MXFP4-MLX",
        "http://127.0.0.1:8000",
    ) == "DeepSeek-V4-Flash-0731-MXFP4-MLX"
    # Classic mlx_lm.server keeps path unless oMLX-required / oMLX endpoint.
    assert (
        backend.mlx_server_api_model_id(
            "/Users/x/MLX_Models/GLM-5.2-MLX-4bit",
            "http://127.0.0.1:8080",
        )
        == "/Users/x/MLX_Models/GLM-5.2-MLX-4bit"
    )


def test_omlx_unload_model_posts_basename(monkeypatch):
    calls: list[tuple[str, bytes | None]] = []

    class _Resp:
        def read(self):
            return b'{"status":"ok","model_id":"DeepSeek-V4-Flash-0731-MXFP4-MLX"}'

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=0):
        calls.append((req.full_url, req.data))
        return _Resp()

    monkeypatch.setattr(backend.urllib.request, "urlopen", fake_urlopen)
    ok, detail = backend.omlx_unload_model(
        "/Users/x/MLX_Models/DeepSeek-V4-Flash-0731-MXFP4-MLX",
        "http://127.0.0.1:8000",
    )
    assert ok
    assert "unloaded" in detail
    assert calls and "DeepSeek-V4-Flash-0731-MXFP4-MLX/unload" in calls[0][0]


def test_omlx_unload_loaded_keeps_target(monkeypatch):
    """Switching to GLM must unload the other Flash, not the GLM id."""
    monkeypatch.setattr(backend, "omlx_serves_model", lambda *_: True)
    monkeypatch.setattr(
        backend,
        "omlx_list_loaded_model_ids",
        lambda endpoint=None: [
            "Qwen3.8-Flash-Next-MLX-8bit-MTP",
            "GLM-5.3-Flash-MLX-6bit",
        ],
    )
    seen: list[str] = []

    def fake_unload(model, endpoint=None, *, timeout=180.0):
        seen.append(backend.omlx_api_model_id(model))
        return True, f"unloaded {model}"

    monkeypatch.setattr(backend, "omlx_unload_model", fake_unload)
    freed = backend.omlx_unload_loaded_for_inprocess(
        keep="GLM-5.3-Flash-MLX-6bit",
        endpoint="http://127.0.0.1:8000",
    )
    assert freed == ["Qwen3.8-Flash-Next-MLX-8bit-MTP"]
    assert seen == ["Qwen3.8-Flash-Next-MLX-8bit-MTP"]


def test_omlx_unload_loaded_keeps_session_role_models(monkeypatch):
    """Sept 2026: a critic/architect staged on the same oMLX must not be
    evicted by the coder's pre-stream unload (and vice versa)."""
    monkeypatch.setattr(backend, "omlx_serves_model", lambda *_: True)
    monkeypatch.setattr(
        backend,
        "omlx_list_loaded_model_ids",
        lambda endpoint=None: [
            "Qwen3.8-Flash-Next-MLX-8bit-MTP",
            "GLM-5.3-Flash-MLX-6bit",
            "Orphan-Model",
        ],
    )
    seen: list[str] = []

    def fake_unload(model, endpoint=None, *, timeout=180.0):
        seen.append(backend.omlx_api_model_id(model))
        return True, "ok"

    monkeypatch.setattr(backend, "omlx_unload_model", fake_unload)
    monkeypatch.setattr(
        backend, "OMLX_SESSION_KEEP_MODELS",
        {"/Users/x/MLX_Models/Qwen3.8-Flash-Next-MLX-8bit-MTP"},
    )
    freed = backend.omlx_unload_loaded_for_inprocess(
        keep="GLM-5.3-Flash-MLX-6bit", endpoint="http://127.0.0.1:8000",
    )
    assert freed == ["Orphan-Model"] and seen == ["Orphan-Model"]


def test_qwen38_critic_stage_runs_low_effort(monkeypatch):
    """The code/visual critic sidecar must finish while the coder streams."""
    monkeypatch.delenv("QWEN_REASONING_EFFORT", raising=False)
    monkeypatch.delenv("QWEN_ENABLE_THINKING", raising=False)
    m = "Qwen3.8-Flash-Next-MLX-8bit-MTP"
    assert backend.chat_template_thinking_kwargs(m, stage="critic")["reasoning_effort"] == "low"


def test_endpoint_is_omlx(monkeypatch):
    monkeypatch.delenv("OMLX_SERVER_URL", raising=False)
    assert backend.endpoint_is_omlx("http://127.0.0.1:8000")
    assert not backend.endpoint_is_omlx("http://127.0.0.1:8080")
    assert not backend.endpoint_is_omlx("in-process")


def test_requires_omlx_server_from_config_json(tmp_path: Path):
    d = tmp_path / "some_custom_dir"
    d.mkdir()
    (d / "config.json").write_text(
        '{"model_type": "deepseek_v4", "architectures": ["DeepseekV4ForCausalLM"]}\n',
        encoding="utf-8",
    )
    assert backend.requires_omlx_server(str(d))
    # Folder name has no "deepseek" — only config.json model_type.
    v41 = tmp_path / "custom_folder"
    v41.mkdir()
    (v41 / "config.json").write_text(
        '{"model_type": "deepseek_v41"}\n', encoding="utf-8"
    )
    assert backend.requires_omlx_server(str(v41))
    other = tmp_path / "glm"
    other.mkdir()
    (other / "config.json").write_text(
        '{"model_type": "glm_moe_dsa"}\n', encoding="utf-8"
    )
    assert not backend.requires_omlx_server(str(other))
    glm53 = tmp_path / "GLM-5.3-Flash-MLX-6bit"
    glm53.mkdir()
    (glm53 / "config.json").write_text(
        '{"model_type": "glm5_next"}\n', encoding="utf-8"
    )
    assert backend.requires_omlx_server(str(glm53))
    qwen4 = tmp_path / "Qwen3.8-Flash-Next-MLX-8bit-MTP"
    qwen4.mkdir()
    (qwen4 / "config.json").write_text(
        '{"model_type": "qwen4_exp"}\n', encoding="utf-8"
    )
    assert backend.requires_omlx_server(str(qwen4))


def test_omlx_default_endpoint_env(monkeypatch):
    monkeypatch.delenv("OMLX_SERVER_URL", raising=False)
    assert backend.omlx_default_endpoint() == "http://127.0.0.1:8000"
    monkeypatch.setenv("OMLX_SERVER_URL", "127.0.0.1:9000")
    assert backend.omlx_default_endpoint() == "http://127.0.0.1:9000"


def test_mlx_endpoint_for_model_routes_flash_to_omlx(monkeypatch):
    monkeypatch.delenv("MLX_SERVER_URL", raising=False)
    monkeypatch.delenv("MLX_HOST", raising=False)
    monkeypatch.delenv("LLM_BACKEND", raising=False)
    flash = "/m/DeepSeek-V4-Flash-0731-MXFP4-MLX"
    assert backend.mlx_endpoint_for_model(flash) == "http://127.0.0.1:8000"
    assert backend.mlx_endpoint_for_model(
        "/m/DeepSeek-V4.1-Flash-1017-oQ4e-mtp"
    ) == "http://127.0.0.1:8000"
    assert backend.omlx_api_model_id(
        "/Users/x/MLX_Models/DeepSeek-V4.1-Flash-1017-oQ4e-mtp"
    ) == "DeepSeek-V4.1-Flash-1017-oQ4e-mtp"
    assert backend.mlx_endpoint_for_model("/m/GLM-5.3-Flash-MLX-6bit") == (
        "http://127.0.0.1:8000"
    )
    assert backend.mlx_endpoint_for_model(
        "/m/Qwen3.8-Flash-Next-MLX-8bit-MTP"
    ) == "http://127.0.0.1:8000"
    assert backend.mlx_endpoint_for_model("/m/GLM-5.2-MLX-4bit") == "in-process"
    assert backend.mlx_endpoint_for_model("/m/Qwen3.8-27B-mxfp8") == "in-process"


def test_detect_prefers_omlx_resident_over_disk_order(monkeypatch):
    """Typing a goal without /load should use whatever oMLX already has loaded.

    BATTLEZ2 20260904_094928: GLM was resident in oMLX; detect still picked
    a disk path with in-process mlx_lm → glm5_next not supported.
    Unloaded discovered models must not win.
    """
    monkeypatch.setattr(
        backend, "_http_get_json",
        _fake_http({
            "/api/status": {"version": "0.6.4"},
            "/v1/models/status": {
                "models": [
                    {
                        "id": "Qwen3.8-Flash-Next-MLX-8bit-MTP",
                        "loaded": True,
                        "pinned": True,
                    },
                    {
                        "id": "Qwen3.8-27B-mxfp8",
                        "loaded": False,
                        "pinned": False,
                    },
                ]
            },
            "/v1/models": {"data": [{"id": "Qwen3.8-Flash-Next-MLX-8bit-MTP"}]},
        }),
    )
    monkeypatch.setattr(
        backend, "list_local_mlx_models",
        _fake_local_mlx(["/m/AAA-first-on-disk", "/m/Qwen3.8-Flash-Next-MLX-8bit-MTP"]),
    )
    info = backend.detect_backend("mlx")
    assert info.model == "Qwen3.8-Flash-Next-MLX-8bit-MTP"
    assert "already loaded" in info.source
    assert info.endpoint == "http://127.0.0.1:8000"


def test_detect_omlx_unloaded_does_not_count_as_resident(monkeypatch):
    monkeypatch.setattr(
        backend, "_http_get_json",
        _fake_http({
            "/v1/models/status": {
                "models": [{
                    "id": "GLM-5.3-Flash-MLX-6bit",
                    "loaded": False,
                    "pinned": True,
                }]
            },
            "/v1/models": {"data": [{"id": "GLM-5.3-Flash-MLX-6bit"}]},
        }),
    )
    monkeypatch.setattr(
        backend, "list_local_mlx_models",
        _fake_local_mlx(["/m/Qwen3.8-27B-mxfp8"]),
    )
    info = backend.detect_backend("mlx")
    assert info.model == "/m/Qwen3.8-27B-mxfp8"
    assert info.endpoint == "in-process"
    assert "already loaded" not in info.source


def test_detect_glm53_on_disk_uses_omlx_not_inprocess(monkeypatch):
    monkeypatch.setattr(backend, "_http_get_json", _fake_http({}))
    # This test names the 6-bit folder on purpose. Don't let a real oQ4
    # download on the machine rewrite it.
    monkeypatch.setattr(backend, "_find_glm53_oq4_dir", lambda: None)
    monkeypatch.setattr(
        backend, "list_local_mlx_models",
        _fake_local_mlx([
            "/m/GLM-5.3-Flash-MLX-6bit",
            "/m/Qwen3.8-27B-mxfp8",
        ]),
    )
    info = backend.detect_backend("mlx")
    assert info.model == "GLM-5.3-Flash-MLX-6bit"
    assert info.endpoint == "http://127.0.0.1:8000"


def test_scan_skips_cached_classifier_but_keeps_chat_snapshot(tmp_path):
    for name, arch in (("classifier", "DebertaV2ForSequenceClassification"),
                       ("chat", "QwenForCausalLM")):
        snapshot = tmp_path / name / "snapshots" / "fa280"
        snapshot.mkdir(parents=True)
        (snapshot / "config.json").write_text('{"architectures":["%s"]}' % arch)
        (snapshot / "model.safetensors").touch()
    chat_path = tmp_path / "chat" / "snapshots" / "fa280"
    assert backend._scan_mlx_models_dir(str(tmp_path)) == [str(chat_path)]


def test_scan_skips_broken_glm53_6bit_keeps_oq4(tmp_path):
    root = tmp_path / "MLX_Models"
    for name in ("GLM-5.3-Flash-MLX-6bit", "GLM-5.3-Flash-MLX-oQ4-MTP"):
        d = root / name
        d.mkdir(parents=True)
        (d / "config.json").write_text("{}\n", encoding="utf-8")
        (d / "model.safetensors").write_bytes(b"x")
    found = [Path(p).name for p in backend._scan_mlx_models_dir(str(root))]
    assert found == ["GLM-5.3-Flash-MLX-oQ4-MTP"]


def test_broken_glm53_6bit_resolves_to_oq4(monkeypatch, tmp_path):
    oq4 = tmp_path / "GLM-5.3-Flash-MLX-oQ4-MTP"
    monkeypatch.setattr(backend, "_find_glm53_oq4_dir", lambda: str(oq4))
    info = backend._mlx_backend_info_for_model(
        "/Users/x/MLX_Models/GLM-5.3-Flash-MLX-6bit",
        source="test",
    )
    assert info.model == "GLM-5.3-Flash-MLX-oQ4-MTP"
    assert info.endpoint == "http://127.0.0.1:8000"


def test_make_backend_never_inprocess_glm53():
    info = backend.BackendInfo(
        name="mlx",
        model="/Users/x/MLX_Models/GLM-5.3-Flash-MLX-6bit",
        source="test",
        endpoint="in-process",
    )
    be = backend.make_backend(info)
    assert isinstance(be, backend.MLXServerBackend)
    assert be.info.endpoint == "http://127.0.0.1:8000"
    assert be.info.model == "GLM-5.3-Flash-MLX-6bit"


@pytest.fixture(autouse=True)
def _kernels_present(monkeypatch):
    """ensure_omlx_server now enforces the Metal-kernel HARD RULE via
    /api/status; keep these lifecycle tests off the network / real server."""
    monkeypatch.setattr(backend, "omlx_missing_metal_kernels", lambda *a, **k: [])


def test_ensure_omlx_server_already_up(monkeypatch):
    monkeypatch.setattr(backend, "omlx_reachable", lambda *a, **k: True)
    calls: list = []

    def boom(*_a, **_k):
        calls.append(1)
        return False, "should not spawn"

    monkeypatch.setattr(backend, "_spawn_omlx_serve", boom)
    assert backend.ensure_omlx_server() == "http://127.0.0.1:8000"
    assert calls == []


def test_ensure_omlx_leaves_teacher_that_lacks_model(monkeypatch):
    """:8000 advertising only Qwen must not be reused or unloaded for DeepSeek."""
    monkeypatch.setattr(backend, "_OMLX_ENDPOINT_OVERRIDE", None, raising=False)
    backend._OMLX_ENDPOINT_OVERRIDE = None

    def reachable(ep, **_k):
        return str(ep).rstrip("/").endswith(":8000")

    monkeypatch.setattr(backend, "omlx_reachable", reachable)
    monkeypatch.setattr(backend, "_tcp_port_open", lambda *_a, **_k: False)
    monkeypatch.setattr(
        backend, "omlx_serves_model",
        lambda model, ep=None, **_k: "Qwen" in str(model),
    )
    spawned: list[str] = []
    monkeypatch.setattr(
        backend, "_spawn_omlx_serve",
        lambda ep, **_k: spawned.append(ep) or (True, "spawned"),
    )
    # After spawn, the fallback must look reachable or ensure times out.
    def reachable_after(ep, **_k):
        text = str(ep).rstrip("/")
        return text.endswith(":8000") or text in spawned

    monkeypatch.setattr(backend, "omlx_reachable", reachable_after)
    monkeypatch.setattr(backend, "_foreign_openai_server", lambda *_a, **_k: False)
    ep = backend.ensure_omlx_server(
        timeout_s=2.0,
        model="DeepSeek-V4.1-Flash-1017-oQ4e-mtp",
    )
    assert ep == "http://127.0.0.1:8001"
    assert spawned == ["http://127.0.0.1:8001"]
    unloaded: list[str] = []
    monkeypatch.setattr(
        backend, "omlx_list_loaded_model_ids",
        lambda *_a, **_k: ["Qwen3.8-27B-mxfp8"],
    )
    monkeypatch.setattr(
        backend, "omlx_unload_model",
        lambda mid, *_a, **_k: unloaded.append(mid) or (True, "unloaded"),
    )
    freed = backend.omlx_unload_loaded_for_inprocess(
        keep="DeepSeek-V4.1-Flash-1017-oQ4e-mtp",
        endpoint="http://127.0.0.1:8000",
    )
    assert freed == []
    assert unloaded == []
    backend._OMLX_ENDPOINT_OVERRIDE = None


def test_ensure_omlx_server_spawns_then_ready(monkeypatch):
    hits = {"n": 0}

    def reachable(*_a, **_k):
        hits["n"] += 1
        return hits["n"] >= 2  # first probe fail, after spawn succeed

    monkeypatch.setattr(backend, "omlx_reachable", reachable)
    monkeypatch.setattr(
        backend, "_spawn_omlx_serve", lambda ep, **_k: (True, "spawned test")
    )
    monkeypatch.setattr(backend.time, "sleep", lambda *_: None)
    assert backend.ensure_omlx_server(timeout_s=5.0) == "http://127.0.0.1:8000"


def test_ensure_omlx_server_fails_clearly(monkeypatch):
    monkeypatch.setattr(backend, "omlx_reachable", lambda *a, **k: False)
    monkeypatch.setattr(backend, "_foreign_openai_server", lambda *a, **k: False)
    monkeypatch.setattr(
        backend, "_spawn_omlx_serve", lambda ep, **_k: (False, "no binary")
    )
    with pytest.raises(RuntimeError, match="oMLX"):
        backend.ensure_omlx_server(timeout_s=1.0)


def test_omlx_reachable_requires_api_status(monkeypatch):
    """mlx_vlm answers /v1/models and 404s /api/status. That is not oMLX."""
    def http(url, timeout=5.0):
        if url.endswith("/v1/models"):
            return {"object": "list", "data": []}
        return None

    monkeypatch.setattr(backend, "_http_get_json", http)
    assert backend.omlx_reachable("http://127.0.0.1:8000") is False

    def http_omlx(url, timeout=5.0):
        if url.endswith("/api/status"):
            return {"version": "0.6.4"}
        return None

    monkeypatch.setattr(backend, "_http_get_json", http_omlx)
    assert backend.omlx_reachable("http://127.0.0.1:8000") is True


def test_ensure_omlx_leaves_foreign_8000_and_uses_8001(monkeypatch):
    """LoRA mlx_vlm keeps :8000. Flash starts oMLX on a free port."""
    spawned: list[str] = []

    def http(url, timeout=5.0):
        if "8000/api/status" in url:
            return None
        if "8000/v1/models" in url:
            return {"object": "list", "data": []}
        if "8001/api/status" in url and spawned:
            return {"version": "0.6.4"}
        return None

    def spawn(ep, on_status=None):
        spawned.append(ep)
        return True, "spawned test"

    monkeypatch.setattr(backend, "_http_get_json", http)
    monkeypatch.setattr(backend, "_tcp_port_open", lambda *a, **k: False)
    monkeypatch.setattr(backend, "_spawn_omlx_serve", spawn)
    monkeypatch.setattr(backend.time, "sleep", lambda *_a, **_k: None)
    assert backend.ensure_omlx_server(timeout_s=2.0) == "http://127.0.0.1:8001"
    assert spawned == ["http://127.0.0.1:8001"]
    assert backend.omlx_default_endpoint() == "http://127.0.0.1:8001"


def test_ensure_omlx_reuses_fallback_without_second_spawn(monkeypatch):
    def http(url, timeout=5.0):
        if "8000/api/status" in url:
            return None
        if "8000/v1/models" in url:
            return {"data": []}
        if "8001/api/status" in url:
            return {"version": "0.6.4"}
        return None

    def boom(ep):
        raise AssertionError(f"should reuse 8001, spawned {ep}")

    monkeypatch.setattr(backend, "_http_get_json", http)
    monkeypatch.setattr(backend, "_spawn_omlx_serve", boom)
    assert backend.ensure_omlx_server() == "http://127.0.0.1:8001"


def test_spawn_uses_existing_cli_without_install(monkeypatch):
    """A machine that already has omlx is not reinstalled."""
    monkeypatch.setattr(backend, "_resolve_omlx_bin", lambda: "/tmp/omlx-existing")

    def boom(*_a, **_k):
        raise AssertionError("should not install")

    monkeypatch.setattr(backend, "_install_omlx_cli", boom)
    seen: dict = {}

    class _P:
        def __init__(self, cmd, **_kw):
            seen["cmd"] = cmd

    monkeypatch.setattr(backend.subprocess, "Popen", _P)
    ok, detail = backend._spawn_omlx_serve("http://127.0.0.1:8001")
    assert ok is True
    assert seen["cmd"][0] == "/tmp/omlx-existing"
    assert seen["cmd"][-1] == "8001"
    assert "spawned" in detail


def test_spawn_installs_cli_then_serves_on_requested_port(monkeypatch):
    """First run on a Mac with no omlx CLI installs, then binds the free port."""
    state = {"n": 0}

    def resolve():
        state["n"] += 1
        if state["n"] == 1:
            return None
        return "/tmp/omlx-installed"

    monkeypatch.setattr(backend, "_resolve_omlx_bin", resolve)
    monkeypatch.setattr(
        backend, "_install_omlx_cli", lambda *_a, **_k: (True, "/tmp/omlx-installed"),
    )
    seen: dict = {}

    class _P:
        def __init__(self, cmd, **_kw):
            seen["cmd"] = cmd

    monkeypatch.setattr(backend.subprocess, "Popen", _P)
    notes: list[str] = []
    ok, _detail = backend._spawn_omlx_serve(
        "http://127.0.0.1:8002", on_status=notes.append,
    )
    assert ok is True
    assert seen["cmd"][0] == "/tmp/omlx-installed"
    assert seen["cmd"][-1] == "8002"
    assert notes and "installing" in notes[0].lower()


def test_install_omlx_cli_refuses_non_darwin(monkeypatch):
    monkeypatch.setattr(backend.sys, "platform", "linux")
    ok, detail = backend._install_omlx_cli()
    assert ok is False
    assert "macOS" in detail


def test_install_omlx_cli_refuses_bad_hash(monkeypatch, tmp_path):
    """A wheel whose sha256 doesn't match the pin is deleted, not pip-installed."""
    monkeypatch.setattr(backend.sys, "platform", "darwin")
    monkeypatch.setattr(
        backend, "_python_for_omlx_wheel", lambda: ("/usr/bin/python3", "cp312"),
    )
    monkeypatch.setattr(backend, "_sha256_file", lambda *_a, **_k: False)
    real_expand = os.path.expanduser

    def fake_expand(path: str) -> str:
        if path == "~":
            return str(tmp_path)
        if path.startswith("~/"):
            return str(tmp_path / path[2:])
        return real_expand(path)

    monkeypatch.setattr(backend.os.path, "expanduser", fake_expand)

    def download(_url: str, dest: str) -> None:
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with open(dest, "wb") as f:
            f.write(b"not-a-wheel")

    monkeypatch.setattr(backend, "_download_file", download)

    def pip_boom(*_a, **_k):
        raise AssertionError("pip should not run")

    monkeypatch.setattr(backend.subprocess, "run", pip_boom)
    ok, detail = backend._install_omlx_cli()
    assert ok is False
    assert "sha256" in detail


def test_ensure_omlx_does_not_move_explicit_url(monkeypatch):
    """A machine that set OMLX_SERVER_URL keeps that URL. No silent port hop."""
    monkeypatch.setenv("OMLX_SERVER_URL", "http://127.0.0.1:8000")

    def http(url, timeout=5.0):
        if "/api/status" in url:
            return None
        if "/v1/models" in url:
            return {"data": []}
        return None

    def boom(ep):
        raise AssertionError(f"should not spawn, got {ep}")

    monkeypatch.setattr(backend, "_http_get_json", http)
    monkeypatch.setattr(backend, "_spawn_omlx_serve", boom)
    with pytest.raises(RuntimeError, match="OMLX_SERVER_URL"):
        backend.ensure_omlx_server()


# --- HARD RULE: oMLX must have native Metal kernels -------------------------
# Bound before the autouse fixture swaps the module attribute.
_orig_missing_kernels = backend.omlx_missing_metal_kernels


def test_missing_metal_kernels_parses_api_status():
    """/api/status shape from the real venv install (DOOM3DF2 day): every
    `_ext` missing → all five names; all available → []; field absent → []."""
    bad = {"custom_kernels": {
        "bonsai": {"available": False, "import_error": "No module named ..._ext"},
        "glm_moe_dsa": {"available": False, "import_error": "cannot import name '_ext'"},
        "decode_fast": {"available": True, "import_error": None},
    }}
    assert _orig_missing_kernels(bad) == ["bonsai", "glm_moe_dsa"]
    good = {"custom_kernels": {"glm_moe_dsa": {"available": True, "import_error": None}}}
    assert _orig_missing_kernels(good) == []
    assert _orig_missing_kernels({"version": "0.6.4"}) == []
    assert _orig_missing_kernels({}) == []  # unreachable/empty → nothing to judge


def test_ensure_omlx_server_refuses_kernel_less_server(monkeypatch):
    monkeypatch.setattr(backend, "omlx_reachable", lambda *a, **k: True)
    monkeypatch.setattr(
        backend, "omlx_missing_metal_kernels", lambda *a, **k: ["glm_moe_dsa"]
    )
    monkeypatch.setattr(backend, "_repair_omlx_mlx_abi", lambda *a, **k: False)
    monkeypatch.delenv("OMLX_ALLOW_NO_KERNELS", raising=False)
    with pytest.raises(RuntimeError, match="WITHOUT native Metal kernels"):
        backend.ensure_omlx_server()


def test_ensure_omlx_server_kernel_override_warns_only(monkeypatch, capsys):
    monkeypatch.setattr(backend, "omlx_reachable", lambda *a, **k: True)
    monkeypatch.setattr(
        backend, "omlx_missing_metal_kernels", lambda *a, **k: ["glm_moe_dsa"]
    )
    monkeypatch.setenv("OMLX_ALLOW_NO_KERNELS", "1")
    assert backend.ensure_omlx_server() == "http://127.0.0.1:8000"
    assert "NO Metal kernels" in capsys.readouterr().err


def test_mark_open_fds_noninheritable_is_safe():
    """Must not raise — called on every in-process MLX cold load."""
    backend._mark_open_fds_noninheritable()


def test_mlx_fork_guard_disables_close_fds(monkeypatch):
    """BATTLEZ7 20260904: Playwright-up + mlx_vlm.load → fds_to_keep.

    The guard must force close_fds=False so fork_exec does not walk
    Chromium's dangling pipes. GLM/oMLX HTTP does not use this path.
    """
    seen: dict = {}

    class _FakePopen:
        def __init__(self, *args, **kwargs):
            seen["kwargs"] = kwargs

    monkeypatch.setattr(backend.subprocess, "Popen", _FakePopen)
    with backend._mlx_subprocess_fork_guard():
        backend.subprocess.Popen(["true"])
    assert seen["kwargs"].get("close_fds") is False
    assert "pass_fds" not in seen["kwargs"]
    # Guard restores Popen; monkeypatch still points at _FakePopen.
    assert backend.subprocess.Popen is _FakePopen


def test_mlx_load_uses_fork_guard():
    """Both in-process load paths wrap import+load (BATTLEZ7 Qwen3.8)."""
    sync_src = inspect.getsource(backend.MLXBackend._load_sync)
    vlm_src = inspect.getsource(backend.MLXBackend._load_vlm_sync)
    stream_src = inspect.getsource(backend.MLXBackend._stream_once)
    assert "_mlx_subprocess_fork_guard" in sync_src
    assert "_mlx_subprocess_fork_guard" in vlm_src
    assert "_mlx_subprocess_fork_guard" in stream_src
    assert sync_src.index("_mlx_subprocess_fork_guard") < sync_src.index("_mlx_load")
    assert vlm_src.index("_mlx_subprocess_fork_guard") < vlm_src.index("_vlm_load")


def test_mlx_warm_load_uses_same_slots_as_stream():
    src = inspect.getsource(backend.MLXBackend.warm_load)
    assert "_load_vlm_sync" in src
    assert "_load_sync" in src


def test_start_session_closes_playwright_before_inprocess_mlx_load():
    """BATTLEZ8/9: /new after GLM must close Chromium, then warm_load, then start.

    GLM/oMLX is MLXServerBackend and must not hit this close+load path.
    """
    chat_src = (Path(__file__).resolve().parent.parent / "chat.py").read_text(
        encoding="utf-8"
    )
    start = chat_src.find("async def _start_session")
    assert start != -1
    chunk = chat_src[start:start + 14000]
    close_at = chunk.find("await self.browser.close()")
    warm = chunk.find("warm_load")
    browser = chunk.find("await self.browser.start(")
    assert close_at != -1 and warm != -1 and browser != -1
    assert close_at < warm < browser
    assert "isinstance(self._session_backend, backend_mod.MLXBackend)" in chunk


def test_spawnv_passfds_filter_drops_closed_fds(monkeypatch):
    """Invalid fds must not reach fork_exec (BATTLEZ9 fds_to_keep)."""
    import multiprocessing.util as mp_util

    seen: dict = {}

    def fake_orig(path, args, passfds):
        seen["passfds"] = list(passfds)
        return 0

    monkeypatch.setattr(mp_util, "spawnv_passfds", fake_orig)
    backend._SPAWNV_PASSFDS_PATCHED = False
    backend._install_spawnv_passfds_filter()
    # stdin/stdout/stderr are valid; 999999 is not
    mp_util.spawnv_passfds("/bin/true", ["true"], [0, 1, 2, 999999])
    assert 999999 not in seen["passfds"]
    assert 0 in seen["passfds"]


# ---------------------------------------------------------------------------
# KV prefix cache (Sept 2026) — pure planner + usage parse + oMLX settings
# ---------------------------------------------------------------------------

def test_prompt_cache_plan_pure_append_reuses_everything():
    """History grew by one user turn: keep the whole cache, trim nothing."""
    cached = list(range(200))
    new = cached + [900, 901, 902]
    assert backend.plan_prompt_cache_reuse(cached, new, trimmable=True) == (200, 0)
    # Untrimmable caches (rotating/hybrid layers) still reuse pure appends.
    assert backend.plan_prompt_cache_reuse(cached, new, trimmable=False) == (200, 0)


def test_prompt_cache_plan_trims_diverged_tail():
    """Assistant reply re-tokenized differently from generated ids → trim
    the diverged suffix, keep the shared prefix."""
    cached = list(range(300))
    new = list(range(250)) + [7, 7, 7]
    assert backend.plan_prompt_cache_reuse(cached, new, trimmable=True) == (250, 50)
    # Cannot trim → must start from an empty cache.
    assert backend.plan_prompt_cache_reuse(cached, new, trimmable=False) == (0, 0)


def test_prompt_cache_plan_identical_prompt_leaves_one_token_to_feed():
    cached = list(range(100))
    assert backend.plan_prompt_cache_reuse(cached, list(cached), trimmable=True) == (99, 1)


def test_prompt_cache_plan_short_prefix_not_worth_it():
    cached = list(range(500))
    new = list(range(10)) + [1] * 400
    assert backend.plan_prompt_cache_reuse(cached, new, trimmable=True) == (0, 0)
    assert backend.plan_prompt_cache_reuse(None, new, trimmable=True) == (0, 0)
    assert backend.plan_prompt_cache_reuse(cached, [], trimmable=True) == (0, 0)


def test_mlx_prompt_cache_env_toggle(monkeypatch):
    monkeypatch.delenv("MLX_PROMPT_CACHE", raising=False)
    assert backend.mlx_prompt_cache_enabled() is True
    monkeypatch.setenv("MLX_PROMPT_CACHE", "0")
    assert backend.mlx_prompt_cache_enabled() is False


def test_usage_cached_prompt_tokens_parses_openai_and_flat_shapes():
    f = backend._usage_cached_prompt_tokens
    assert f({"prompt_tokens": 30000, "prompt_tokens_details": {"cached_tokens": 27500}}) == 27500
    assert f({"prompt_tokens": 30000, "cached_tokens": 100}) == 100
    assert f({"prompt_tokens": 30000, "prompt_cache_hit_tokens": 5}) == 5
    assert f({"prompt_tokens": 30000}) is None
    assert f(None) is None


def test_lora_latest_is_newest_dated_snapshot(tmp_path):
    """latest is the newest dated checkpoint, not a named smoke folder."""
    for name in ("long-prompt-smoke", "20260922T114826Z", "20260922T024840Z"):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "adapters.safetensors").write_bytes(b"x")
    snaps, latest = backend.lora_snapshot_dirs(tmp_path)
    assert [p.name for p in snaps] == [
        "20260922T024840Z",
        "20260922T114826Z",
        "long-prompt-smoke",
    ]
    assert latest is not None and latest.name == "20260922T114826Z"


def test_lora_snapshot_dirs_lists_every_project(tmp_path, monkeypatch):
    """MULTI-LORA: each ~/MLX_Models/<project>/snapshots/ is listed; project filters."""
    monkeypatch.setenv("HOME", str(tmp_path))
    for proj, stamp in (("html_game_sft", "20260922T024840Z"), ("sprite_sft", "20260923T010000Z")):
        snap = tmp_path / "MLX_Models" / proj / "snapshots" / stamp
        snap.mkdir(parents=True)
        (snap / "adapters.safetensors").write_bytes(b"x")
        (snap / "READY").write_text(f"MLX_MODEL=/m/{proj}-base\n")
    (tmp_path / "MLX_Models" / "Qwen-base").mkdir()  # a model folder, no snapshots/
    snaps, latest = backend.lora_snapshot_dirs()
    assert [backend.lora_label(p) for p in snaps] == [
        "html_game_sft/20260922T024840Z",
        "sprite_sft/20260923T010000Z",
    ]
    assert backend.lora_label(latest) == "sprite_sft/20260923T010000Z"
    snaps, latest = backend.lora_snapshot_dirs(project="html_game_sft")
    assert [backend.lora_label(p) for p in snaps] == ["html_game_sft/20260922T024840Z"]
    assert backend.lora_base_model(latest) == "/m/html_game_sft-base"


def test_current_mlx_adapter_and_cache_key(monkeypatch):
    """Empty MLX_ADAPTER is base-only. A different adapter is a cache miss."""
    monkeypatch.delenv("MLX_ADAPTER", raising=False)
    assert backend.current_mlx_adapter() == ""
    assert backend.vlm_load_is_current("/base", "", "/base", "") is True
    assert backend.vlm_load_is_current("/base", "", "/base", None) is True
    monkeypatch.setenv("MLX_ADAPTER", "/snap/lora")
    assert backend.current_mlx_adapter() == "/snap/lora"
    assert backend.vlm_load_is_current("/base", "", "/base", "/snap/lora") is False
    assert backend.vlm_load_is_current(
        "/base", "/snap/lora", "/base", "/snap/lora",
    ) is True
    # Vision stays on the base path — a different folder is not this load.
    assert backend.vlm_load_is_current(
        "/other", "/snap/lora", "/base", "/snap/lora",
    ) is False


def test_omlx_hot_cache_status_reads_local_settings(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    ep = backend.omlx_default_endpoint()
    # No settings file → unknown.
    assert backend.omlx_hot_cache_status(ep) is None
    cfg = tmp_path / ".omlx"
    cfg.mkdir()
    (cfg / "settings.json").write_text('{"cache": {"hot_cache_max_size": "0"}}')
    assert backend.omlx_hot_cache_status(ep) == "off"
    (cfg / "settings.json").write_text('{"cache": {"hot_cache_max_size": "32GB"}}')
    assert backend.omlx_hot_cache_status(ep) == "32GB"
    # Remote oMLX: the local file says nothing about it.
    assert backend.omlx_hot_cache_status("http://studio.local:8000") is None
    assert backend.omlx_hot_cache_status(None) is None


def test_disable_thinking_overrides_stage_for_code_critic(monkeypatch):
    """DONKEYK2 20261128: short code critic disables thinking so 1500-token
    cap isn't burned inside <think> with 0 visible bullets."""
    import inspect
    from agent import GameAgent

    monkeypatch.delenv("REASONING_EFFORT", raising=False)
    monkeypatch.delenv("QWEN_REASONING_EFFORT", raising=False)
    monkeypatch.delenv("QWEN_ENABLE_THINKING", raising=False)
    for model in ("DeepSeek-V4.1-Flash-1017-oQ4e-mtp", "Qwen3.8-27B-mxfp8"):
        kw = backend.chat_template_thinking_kwargs(
            model, stage="critic", disable_thinking=True,
        )
        assert kw == {"enable_thinking": False}
    src = inspect.getsource(GameAgent.run_code_critic)
    assert '"_disable_thinking": True' in src


def test_cluster_model_uses_configured_endpoint_and_reconnects(monkeypatch):
    model = "GLM-5.3-MLX-8bit"
    endpoint = "http://127.0.0.1:8081"
    monkeypatch.setenv("MLX_CLUSTER_MODEL", model)
    monkeypatch.setenv("MLX_CLUSTER_URL", endpoint)
    events = []

    async def ready(selected, **kwargs):
        events.append(("ready", selected))
        return True

    async def stream(self, messages, **kwargs):
        events.append(("request", self.info.endpoint))
        if len(events) == 2:
            return backend.StreamResult("", 0, 0.01, False, connection_failed=True)
        return backend.StreamResult("patch", 1, 0.5, False)

    monkeypatch.setattr(backend, "wait_for_mlx_cluster_server", ready)
    monkeypatch.setattr(backend.MLXServerBackend, "_stream_once", stream)
    instance = backend.make_backend(backend.BackendInfo(
        "mlx", model, "old session", "http://127.0.0.1:8080",
    ))
    assert asyncio.run(instance.stream_chat([])).text == "patch"
    assert events == [
        ("ready", model), ("request", endpoint),
        ("ready", model), ("request", endpoint),
    ]


def test_default_mlx_uses_the_live_cluster_alias(monkeypatch):
    model = "DeepSeek-Lossless"
    endpoint = "http://127.0.0.1:8082"
    monkeypatch.setenv("MLX_DEEPSEEK_CLUSTER_MODEL", model)
    monkeypatch.setenv("MLX_DEEPSEEK_CLUSTER_URL", endpoint)
    monkeypatch.setenv("MLX_DEEPSEEK_CLUSTER_CHECKPOINT", "resident-checkpoint")
    monkeypatch.setattr(backend, "_http_get_json", _fake_http({
        endpoint + "/v1/models": {"data": [{"id": "resident-checkpoint"}]},
    }))
    monkeypatch.setattr(backend, "list_local_mlx_models", _fake_local_mlx(["/local/other-model"]))
    info = backend.detect_backend("mlx")
    assert (info.model, info.endpoint) == (model, endpoint)
    monkeypatch.setenv("MLX_MODEL", "/local/explicit-model")
    assert backend.detect_backend("mlx").model == "/local/explicit-model"
    monkeypatch.setenv("MLX_DEEPSEEK_CLUSTER_CHECKPOINT", "different-checkpoint")
    assert backend.running_mlx_cluster_models() == []


def test_local_checkpoint_respects_active_cluster_memory_budget(monkeypatch, tmp_path):
    monkeypatch.setenv("MLX_DEEPSEEK_CLUSTER_MODEL", "DeepSeek-Lossless")
    monkeypatch.setenv("MLX_DEEPSEEK_CLUSTER_URL", "http://127.0.0.1:8082")
    monkeypatch.setenv("MLX_CLUSTER_MAX_OTHER_MODEL_GIB", "1")
    monkeypatch.setattr(backend, "_omlx_model_dir", lambda: str(tmp_path))
    monkeypatch.setattr(backend, "_tcp_port_open", lambda host, port: port == 8082)
    for name, size in (("large", 2 * 1024**3), ("small", 1024**2)):
        folder = tmp_path / name
        folder.mkdir()
        with (folder / "weights.safetensors").open("wb") as weight:
            weight.truncate(size)
    assert backend._local_model_cluster_conflict("small", "http://127.0.0.1:8000") is None
    assert backend._local_model_cluster_conflict("large", "http://another-mac:8000") is None
    with pytest.raises(RuntimeError, match="DeepSeek-Lossless"):
        backend.ensure_omlx_server(model="large")
    client = backend.MLXServerBackend(backend.BackendInfo("mlx", "large", "test", "http://127.0.0.1:8000"))
    response = asyncio.run(client.stream_chat([]))
    assert response.connection_failed and "above the 1 GiB allowance" in response.error_message


def test_lossless_deepseek_keeps_both_existing_model_routes(monkeypatch, tmp_path):
    models = {
        "MLX_CLUSTER": ("GLM-5.3-MLX-8bit", "http://127.0.0.1:8081"),
        "MLX_DEEPSEEK_CLUSTER": ("DeepSeek-V4.1-Flash-1017-Lossless", "http://127.0.0.1:8082"),
    }
    for prefix, (name, url) in models.items():
        monkeypatch.setenv(f"{prefix}_MODEL", name)
        monkeypatch.setenv(f"{prefix}_URL", url)
    lossless, endpoint = models["MLX_DEEPSEEK_CLUSTER"]
    checkpoint = "DeepSeek-V4.1-Flash-1017-MLX-Serve-Lossless"
    flash = "DeepSeek-V4.1-Flash-1017-oQ4e-mtp"
    monkeypatch.setenv("MLX_DEEPSEEK_CLUSTER_CHECKPOINT", checkpoint)
    monkeypatch.setenv("MLX_DEEPSEEK_CLUSTER_READY_FILE", str(tmp_path / "not-ready"))
    monkeypatch.setattr(backend, "_http_get_json", lambda *_a, **_k: None)

    assert backend.mlx_server_api_model_id(lossless, endpoint) == checkpoint
    assert backend.mlx_server_api_model_id(*models["MLX_CLUSTER"]) == "default_model"
    assert backend.requires_omlx_server(flash)
    with pytest.raises(RuntimeError, match="still downloading or verifying"):
        backend.ensure_mlx_cluster_server(lossless, allow_switch=True)


def test_picker_shows_launch_options_once_per_route(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    root = tmp_path / "MLX_Models"
    glm = str(root / "glm-tensor")
    flash = str(root / "flash")
    other = str(tmp_path / "other" / "flash")
    monkeypatch.setattr(backend, "_mlx_server_mode_requested", lambda: False)
    monkeypatch.setattr(backend, "list_local_mlx_models", lambda: [glm, flash, other])
    monkeypatch.setattr(backend.MLXBackend, "_loaded_path", None)
    monkeypatch.setenv("MLX_MODEL", glm)
    for prefix in backend._MLX_CLUSTER_PREFIXES:
        monkeypatch.delenv(prefix + "_MODEL", raising=False)
    for prefix, name, path in [
        ("MLX_CLUSTER", "glm", glm),
        ("MLX_DEEPSEEK_1214_CLUSTER", "flash", "flash"),
        ("MLX_DEEPSEEK_1214_M5", "flash-m5", "flash"),
    ]:
        monkeypatch.setenv(prefix + "_MODEL", name)
        monkeypatch.setenv(prefix + "_CHECKPOINT", path)
        monkeypatch.setenv(prefix + "_URL", "http://localhost:8081")
    assert backend.list_mlx_inventory() == ([other, "glm", "flash", "flash-m5"], None)
    monkeypatch.delenv("MLX_CLUSTER_URL")
    assert glm in backend.list_mlx_inventory()[0]


def test_ergo_listed_offline_and_ready_only_after_both_ranks(monkeypatch, tmp_path):
    model, url = "Amazon-Ergo-1.1T-MXFP4", "http://127.0.0.1:8083"
    checkpoint = str(tmp_path / "Ergo-mlx-mxfp4")
    log = tmp_path / "cluster.log"
    for key, value in dict(MODEL=model, URL=url, CHECKPOINT=checkpoint, STARTUP_LOG=str(log)).items():
        monkeypatch.setenv(f"MLX_ERGO_CLUSTER_{key}", value)
    monkeypatch.setattr(backend, "_mlx_server_mode_requested", lambda: True)
    monkeypatch.setattr(backend, "_http_get_json", _fake_http({}))
    assert backend.list_mlx_inventory() == ([model], None)
    assert backend.mlx_endpoint_for_model(model) == url
    assert backend.mlx_server_api_model_id(model, url) == "default_model"
    monkeypatch.setattr(backend, "_http_get_json", _fake_http({
        url + "/v1/models": {"data": [{"id": checkpoint}]},
    }))
    monkeypatch.setattr(backend, "_ergo_health", lambda _: True)
    log.write_text("Rank 1 ready, layers 32 through 63\n")
    assert backend.running_mlx_cluster_models() == []
    with log.open("a") as out:
        out.write("Rank 0 ready, layers 0 through 31\n")
    assert [info.model for info in backend.running_mlx_cluster_models()] == [model]
    backend.ensure_mlx_cluster_server(model)
    monkeypatch.setattr(backend, "_ergo_health", lambda _: False)
    assert backend.running_mlx_cluster_models() == []


def test_1214_single_mac_and_pair_share_weights_but_start_independently(monkeypatch, tmp_path):
    checkpoint = "DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp"
    solo = "DeepSeek-V4.1-Flash-1214-M5-only"
    pair = "MLX_DEEPSEEK_1214_CLUSTER"
    for prefix, model, port in [(pair, checkpoint, 8084), ("MLX_DEEPSEEK_1214_M5", solo, 8085)]:
        monkeypatch.setenv(prefix + "_MODEL", model)
        monkeypatch.setenv(prefix + "_URL", f"http://127.0.0.1:{port}")
        monkeypatch.setenv(prefix + "_CHECKPOINT", checkpoint)
        monkeypatch.setenv(prefix + "_STARTUP_LOG", str(tmp_path / prefix))
    endpoint = backend.mlx_cluster_endpoint(solo)
    assert endpoint == "http://127.0.0.1:8085"
    assert backend.mlx_cluster_endpoint(checkpoint) == "http://127.0.0.1:8084"
    assert backend.mlx_m5_only(solo) and not backend.mlx_m5_only(checkpoint)
    assert backend._mlx_cluster_prefix(checkpoint, endpoint) == "MLX_DEEPSEEK_1214_M5"
    assert backend.mlx_server_api_model_id(solo, endpoint) == checkpoint
    monkeypatch.setattr(backend, "_http_get_json", _fake_http({
        endpoint + "/v1/models": {"data": [{"id": checkpoint}]},
    }))
    assert [m.model for m in backend.running_mlx_cluster_models()] == [solo]
    monkeypatch.setattr(backend.subprocess, "Popen", lambda *a, **kw: pytest.fail("unexpected launch"))
    backend.ensure_mlx_cluster_server(solo, timeout=0)


def test_switch_checks_every_other_configured_cluster(monkeypatch, tmp_path):
    for port, prefix in enumerate(backend._MLX_CLUSTER_PREFIXES, 8081):
        monkeypatch.setenv(f"{prefix}_MODEL", prefix)
        monkeypatch.setenv(f"{prefix}_URL", f"http://127.0.0.1:{port}")
    monkeypatch.setenv("MLX_CLUSTER_LAUNCHER", __file__)
    monkeypatch.setenv("MLX_CLUSTER_READY_FILE", "")
    monkeypatch.setenv("MLX_CLUSTER_SWAP_LOCK", str(tmp_path / "switch.lock"))
    monkeypatch.setenv("MLX_CLUSTER_STARTUP_LOG", str(tmp_path / "startup.log"))
    monkeypatch.setattr(backend, "_http_get_json", _fake_http({}))
    monkeypatch.setattr(backend, "_make_room_for_mlx_cluster", lambda: None)
    monkeypatch.setattr(backend.subprocess, "Popen", lambda *a, **kw: pytest.fail("unexpected launch"))
    checked = []

    def check(prefix, *, allow_switch):
        checked.append(prefix)
        if prefix == "MLX_ERGO_CLUSTER":
            raise backend.MLXClusterBusy("Ergo busy")

    monkeypatch.setattr(backend, "_stop_idle_mlx_cluster", check)
    with pytest.raises(backend.MLXClusterBusy, match="Ergo busy"):
        backend.ensure_mlx_cluster_server("MLX_CLUSTER", allow_switch=True)
    assert checked == [
        "MLX_DEEPSEEK_CLUSTER", "MLX_DEEPSEEK_1214_CLUSTER",
        "MLX_DEEPSEEK_1214_M5", "MLX_ERGO_CLUSTER",
    ]


def test_cluster_switch_waits_for_existing_request(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setenv("MLX_CLUSTER_MODEL", "GLM-5.3-MLX-8bit")
    monkeypatch.setenv("MLX_CLUSTER_URL", "http://127.0.0.1:8081")
    monkeypatch.setattr(backend, "_tcp_port_open", lambda *_a, **_k: True)
    monkeypatch.setattr(backend.subprocess, "run", lambda *_a, **_k: SimpleNamespace(
        returncode=0, stdout="123\n", stderr="",
    ))
    monkeypatch.setattr(backend.os, "killpg", lambda *_a: pytest.fail("stopped an active server"))

    with pytest.raises(backend.MLXClusterBusy, match="active GLM"):
        backend._stop_idle_mlx_cluster("MLX_CLUSTER", allow_switch=True)




def test_vllm_is_opt_in_and_discovers_server_context(monkeypatch):
    monkeypatch.delenv("VLLM_SERVER_URL", raising=False)
    assert backend.list_vllm_inventory() == []
    monkeypatch.setenv("VLLM_SERVER_URL", "http://127.0.0.1:8014/")

    def models(url, timeout):
        assert url == "http://127.0.0.1:8014/v1/models"
        return {"data": [{"id": "Qwen4-35B-A3B-FP8", "max_model_len": 32768}]}

    monkeypatch.setattr(backend, "_http_get_json", models)
    assert backend.vllm_endpoint_url(2) == backend.vllm_endpoint_url()
    monkeypatch.setenv("VLLM_SERVER_URL2", "http://127.0.0.1:8015")
    assert backend.vllm_endpoint_url(2) == "http://127.0.0.1:8015"
    info = backend.detect_backend("vllm")
    assert info.context_length == 32768
    assert info.name == "vllm"
    assert isinstance(backend.make_backend(info), backend.MLXServerBackend)
    assert backend.classify_model_modality(info.model) == "vlm"
    assert backend.map_think_level_for_model(info.model, "medium") == "high"
    assert backend.map_think_level_for_model(info.model, "max") == "xhigh"


def test_managed_ada_context_matches_launcher(monkeypatch):
    import re
    from pathlib import Path

    monkeypatch.setattr(backend.sys, "platform", "linux")
    monkeypatch.setenv("AGENT_MANAGE_ADA_QWEN4", "1")
    monkeypatch.setenv("VLLM_SERVER_URL", backend._ADA_ENDPOINT)
    monkeypatch.setattr(backend, "_http_get_json", lambda *args, **kwargs: None)
    launcher = (Path(backend.__file__).parents[1] / "scripts/serve_qwen4_ada.sh").read_text()
    window = int(re.search(r"--max-model-len (\d+)", launcher)[1])
    assert backend.list_vllm_inventory()[0].context_length == window
    assert window > 32768
    assert "QWEN4_MAX_SEQS:-8" in launcher


def test_heretic_reasoning_off_does_not_change_other_qwen4_hosts(monkeypatch, tmp_path):
    """ASTEROID 20261225: Heretic --reasoning off + reasoning_effort=high → HTTP 500.
    Ada FP8 and Mac Qwen4 names must keep the normal effort ladder."""
    monkeypatch.delenv("QWEN_REASONING_EFFORT", raising=False)
    monkeypatch.delenv("REASONING_EFFORT", raising=False)
    monkeypatch.delenv("QWEN_ENABLE_THINKING", raising=False)
    active = tmp_path / "active.json"
    active.write_text(json.dumps(["llama-server", "--reasoning", "off"]), encoding="utf-8")
    monkeypatch.setattr(backend, "HERETIC_DIR", tmp_path)
    assert backend.chat_template_thinking_kwargs(backend.HERETIC_MODEL) == {
        "reasoning_effort": "off"
    }
    assert backend.chat_template_thinking_kwargs("Qwen4-35B-A3B-FP8")["reasoning_effort"] == "high"
    active.write_text(json.dumps(["llama-server", "--reasoning", "on"]), encoding="utf-8")
    assert backend.chat_template_thinking_kwargs(backend.HERETIC_MODEL)["reasoning_effort"] == "high"


def test_vllm_star_only_when_server_lists_the_model(monkeypatch):
    monkeypatch.setenv("VLLM_SERVER_URL", "http://127.0.0.1:8014")
    monkeypatch.setattr(
        backend, "_http_get_json",
        lambda url, timeout=0.5: {"data": [{"id": "Qwen4-35B-A3B-FP8"}]},
    )
    monkeypatch.setattr(backend, "heretic_ready", lambda: False)
    assert backend.vllm_model_is_loaded("Qwen4-35B-A3B-FP8")
    assert not backend.vllm_model_is_loaded("not-loaded")
    assert not backend.vllm_model_is_loaded(backend.HERETIC_MODEL)


@pytest.mark.parametrize("case", ["local", "build", "retry", "ada", "remote", "p800", "thinking", "unmanaged", "media", "incomplete"])
def test_browser_plan_file_boundary(monkeypatch, case):
    """Replay a split SSE tag without starting a server or generating tokens."""
    import httpx
    model = "Qwen4-35B-A3B-FP8" if case == "ada" else backend.HERETIC_MODEL
    url = "http://localhost:8014" if case in ("ada", "remote") else backend.HERETIC_URL
    monkeypatch.setattr(backend, "heretic_configured", lambda: case != "unmanaged")
    monkeypatch.setattr(backend, "heretic_forces_reasoning_off", lambda m: case != "thinking")
    plan = '<plan>Actions</plan><criteria>Start</criteria><probes>[{"name":"start","expr":"window.started"}]</probes>'
    if case == "media":
        plan += "<assets>[]</assets><sounds>["
    if case == "incomplete":
        plan = plan.replace("}]", "}")
    pieces = [plan, "\n<ht", "ml_file", ">extra", " remainder"]
    seen = []

    class Stream(httpx.AsyncByteStream):
        async def __aiter__(self):
            for piece in pieces:
                seen.append(piece)
                chunk = {"choices": [{"delta": {"content": piece}}]}
                yield ("data: " + json.dumps(chunk) + "\n\n").encode()
            yield b"data: [DONE]\n\n"

    real_client = httpx.AsyncClient
    transport = httpx.MockTransport(lambda req: httpx.Response(200, stream=Stream()))
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_client(transport=transport, **kw))
    client = backend.MLXServerBackend(backend.BackendInfo("vllm", model, "test", url))
    result = asyncio.run(client._stream_once(
        [{"role": "user", "content": "Return only these tags. Keep the exact name"}],
        options={"_stage": {"build": "first_build", "retry": "plan_retry"}.get(case, "plan"),
                 "_p800_mode": case == "p800"},
        on_token=None, stall_seconds=10, overall_seconds=30,
    ))
    assert not result.stalled and not result.max_tokens_hit
    assert result.text == (plan if case == "local" else "".join(pieces))
    assert seen == (pieces[:-1] if case == "local" else pieces)


def test_browser_plan_keeps_complete_media_requests():
    tags = ('<plan>Setup</plan><criteria>Goal</criteria>'
            '<probes>[{"name":"start","expr":"window.started"}]</probes>'
            '\n<assets>[{"name":"icon"}]</assets>\n<sounds>[{"name":"cue"}]</sounds>')
    assert backend._completed_browser_plan(tags + '\n<html_file>') == tags
    assert backend._completed_browser_plan(tags + '<videos>invalid</videos><html_file>') is None
    assert backend._completed_browser_plan(tags + '<question>Clarify</question><html_file>') is None


def test_unbound_is_local_only_and_auto_respects_explicit_server(monkeypatch):
    monkeypatch.setattr(backend, "local_qwen_configured", lambda name: name == backend.UNBOUND_MODEL)
    monkeypatch.setattr(backend, "_http_get_json", _fake_http({
        "8018/v1/models": {"data": [{"id": backend.UNBOUND_MODEL}]},
        "8014/v1/models": {"data": [{"id": "Qwen4-35B-A3B-FP8"}]},
    }))
    info = backend.detect_backend("auto")
    assert info.model == backend.UNBOUND_MODEL and info.endpoint == backend.UNBOUND_URL
    assert backend.managed_local_qwen(info)
    assert backend.vllm_model_url(info.model, 2) == backend.UNBOUND_URL
    monkeypatch.setenv("VLLM_SERVER_URL", "http://127.0.0.1:8014")
    assert backend.detect_backend("auto").model == "Qwen4-35B-A3B-FP8"
    assert not backend.managed_local_qwen(backend.detect_backend("auto"))
    monkeypatch.setenv("REASONING_EFFORT", "high")
    monkeypatch.delenv("QWEN_ENABLE_THINKING", raising=False)
    assert backend.chat_template_thinking_kwargs(info.model)["reasoning_effort"] == "high"


def test_unbound_does_not_stop_active_request(monkeypatch):
    from unittest.mock import Mock
    ctl = Mock(return_value=Mock(returncode=0))
    monkeypatch.setattr(backend.subprocess, "run", ctl)
    monkeypatch.setattr(backend, "local_qwen_configured", lambda name: True)
    monkeypatch.setattr(backend, "_http_get_json", lambda *a, **kw: [{"is_processing": True}])
    with pytest.raises(RuntimeError, match="busy"):
        backend.stop_idle_local_qwen(backend.UNBOUND_MODEL)
    assert ctl.call_count == 1
    assert "is-active" in ctl.call_args.args[0]


@pytest.mark.parametrize("effort", ["off", "low", "high", "xhigh"])
def test_unbound_template_flags_agree(monkeypatch, effort):
    import httpx
    monkeypatch.setattr(backend, "local_qwen_configured", lambda model: True)
    monkeypatch.setenv("REASONING_EFFORT", effort)
    monkeypatch.delenv("QWEN_ENABLE_THINKING", raising=False)
    seen = {}
    def respond(request):
        seen.update(json.loads(request.content))
        return httpx.Response(200, text="data: [DONE]\n\n")
    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(respond), **kw))
    client = backend.MLXServerBackend(backend.BackendInfo("vllm", backend.UNBOUND_MODEL, "test", backend.UNBOUND_URL))
    asyncio.run(client._stream_once(
        [{"role": "user", "content": "Check"}], options={"_stage": "first_build"},
        on_token=None, stall_seconds=10, overall_seconds=30,
    ))
    assert seen["chat_template_kwargs"] == {"reasoning_effort": effort, "enable_thinking": effort != "off"}


def test_a_past_answer_is_rendered_as_it_was_written():
    import backend
    first = backend.append_assistant_prefill("<|im_start|>assistant\n<think>", "<html_file>\n")
    later = backend.append_assistant_prefill("<|im_start|>assistant\n<think></think><html_file>\nx</html_file><|im_end|>\n<|im_start|>assistant\n<think>", "The cause: ")
    assert later.startswith(first) and later.endswith("<think>\n</think>\n\nThe cause: ")
