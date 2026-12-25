"""TUI /server on and /model N server — oMLX without LLM_BACKEND=mlx-server."""

from __future__ import annotations

from pathlib import Path
import sys
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).parent.parent))

from chat import CodingBoxApp  # noqa: E402


def _bare_app() -> CodingBoxApp:
    app = CodingBoxApp()
    app.agent = None
    app._update_status = MagicMock()  # type: ignore[assignment]
    app._update_mode_bar = MagicMock()  # type: ignore[assignment]
    app._log_info = MagicMock()  # type: ignore[assignment]
    app._log_error = MagicMock()  # type: ignore[assignment]
    return app


def test_split_mlx_server_token():
    assert CodingBoxApp._split_mlx_server_token("12 server") == ("12", True)
    assert CodingBoxApp._split_mlx_server_token("Qwen3.8 server") == ("Qwen3.8", True)
    assert CodingBoxApp._split_mlx_server_token("12 local") == ("12", False)
    assert CodingBoxApp._split_mlx_server_token("12 in-process") == ("12", False)
    assert CodingBoxApp._split_mlx_server_token("12") == ("12", None)
    assert CodingBoxApp._split_mlx_server_token("server") == ("server", None)


def test_server_off_and_on(monkeypatch):
    app = _bare_app()
    assert app._mlx_via_server is False
    app._cmd_set_mlx_server("off")
    assert app._mlx_via_server is False
    monkeypatch.setattr(
        "backend.ensure_omlx_server", lambda **_k: "http://127.0.0.1:8000",
    )
    app._cmd_set_mlx_server("on")
    assert app._mlx_via_server is True
    app._cmd_set_mlx_server("")
    logged = " ".join(str(c.args[0]) for c in app._log_info.call_args_list)
    assert "ON" in logged or "on" in logged.lower()


def test_live_thunderbolt_model_has_a_star_and_is_the_unstaged_default(monkeypatch):
    import backend

    app = _bare_app()
    model = "DeepSeek-Lossless"
    local = "DeepSeek-V4.1-Flash-oQ4e"
    endpoint = "http://127.0.0.1:8082"
    monkeypatch.setenv("MLX_DEEPSEEK_CLUSTER_MODEL", model)
    monkeypatch.setenv("MLX_DEEPSEEK_CLUSTER_URL", endpoint)
    info = backend.BackendInfo("mlx", model, "running", endpoint)
    monkeypatch.setattr(backend, "running_mlx_cluster_models", lambda: [info])
    monkeypatch.setattr(backend, "list_ollama_inventory", lambda: ([], set()))
    monkeypatch.setattr(backend, "list_mlx_inventory", lambda: ([local, model], None))
    monkeypatch.setattr(backend, "omlx_list_loaded_model_ids", lambda **kwargs: [])
    monkeypatch.setattr(backend, "detect_backend", lambda *_: info)
    app._refresh_listing = lambda: [("mlx", local), ("mlx", model)]
    app._log = MagicMock()
    app._session_model = local
    app._session_backend_info = backend.BackendInfo("mlx", local, "previous", "http://127.0.0.1:8000")
    app._cmd_list_models()
    rows = [call.args[0] for call in app._log.call_args_list]
    assert any(f"* {model}" in row and "Two Macs" in row for row in rows)
    assert any(local in row and "Single Mac" in row and "*" not in row for row in rows)
    assert app._resolve_primary_backend_info() == info
    app._next_model = "explicit-choice"
    app._next_backend = "ollama"
    assert app._resolve_primary_backend_info().model == "explicit-choice"


def test_list_and_picker_star_only_loaded_vllm(monkeypatch):
    import backend

    app = _bare_app()
    loaded = "Qwen4-35B-A3B-FP8"
    idle = backend.HERETIC_MODEL
    monkeypatch.setattr(backend, "list_ollama_inventory", lambda: ([], set()))
    monkeypatch.setattr(backend, "list_mlx_inventory", lambda: ([], None))
    monkeypatch.setattr(backend, "running_mlx_cluster_models", lambda: [])
    monkeypatch.setattr(backend, "omlx_list_loaded_model_ids", lambda **kwargs: [])
    monkeypatch.setattr(backend, "vllm_model_is_loaded", lambda name: name == loaded)
    app._refresh_listing = lambda: [("vllm", loaded), ("vllm", idle)]
    app._log = MagicMock()
    app._cmd_list_models()
    rows = [call.args[0] for call in app._log.call_args_list]
    assert any(f"* {loaded}" in row for row in rows)
    assert any(idle in row and f"* {idle}" not in row for row in rows)
    assert app._model_is_loaded(
        "vllm", loaded,
        ollama_loaded=set(), mlx_active=None, omlx_loaded=[], running_cluster_models=set(),
    )
    assert not app._model_is_loaded(
        "vllm", idle,
        ollama_loaded=set(), mlx_active=None, omlx_loaded=[], running_cluster_models=set(),
    )


def test_model_n_server_stages_mlx_via_omlx(monkeypatch):
    app = _bare_app()
    app._last_listing = [
        ("mlx", "/Users/me/MLX_Models/Qwen3.8-27B-mxfp8"),
    ]
    monkeypatch.setattr(
        "backend.ensure_omlx_server", lambda **_k: "http://127.0.0.1:8000",
    )
    monkeypatch.setattr(
        "backend.omlx_api_model_id",
        lambda p: Path(p).name if p else p,
    )
    app._cmd_set_model("1 server")
    assert app._mlx_via_server is True
    assert app._next_backend == "mlx"
    assert app._next_model == "Qwen3.8-27B-mxfp8"


def test_model_server_ignored_on_ollama_pick(monkeypatch):
    app = _bare_app()
    app._last_listing = [("ollama", "qwen3.6:27b")]
    monkeypatch.setattr(
        "backend.ensure_omlx_server",
        lambda: (_ for _ in ()).throw(RuntimeError("should not start oMLX")),
    )
    app._cmd_set_model("1 server")
    assert app._mlx_via_server is False
    assert app._next_backend == "ollama"
    assert app._next_model == "qwen3.6:27b"
    logged = " ".join(str(c.args[0]) for c in app._log_info.call_args_list)
    assert "ignored" in logged.lower()


def test_bare_model_server_is_server_on(monkeypatch):
    app = _bare_app()
    monkeypatch.setattr(
        "backend.ensure_omlx_server", lambda **_k: "http://127.0.0.1:8000",
    )
    app._cmd_set_model("server")
    assert app._mlx_via_server is True


def test_mlx_picks_use_omlx_until_server_off(monkeypatch):
    app = _bare_app()
    monkeypatch.setattr(
        "backend.ensure_omlx_server", lambda **_k: "http://127.0.0.1:8001",
    )
    qwen = "/Users/me/MLX_Models/Qwen3.8-27B-mxfp8"
    mini = "/Users/me/MLX_Models/MiniCPM-V-4.7-35B-A3B-mxfp8"
    assert app._mlx_uses_omlx(qwen) is True
    assert app._mlx_uses_omlx(mini) is True
    app._cmd_set_mlx_server("off")
    assert app._mlx_uses_omlx(mini) is False
    app._cmd_set_mlx_server("on")
    assert app._mlx_uses_omlx(mini) is True


def test_help_server_topic_is_simple():
    import tui_help

    assert tui_help.normalize_help_topic("server") == "server"
    assert tui_help.normalize_help_topic("omlx") == "server"
    text = "\n".join(tui_help.help_topic_lines("server") or []).lower()
    assert "/server on" in text
    assert "/model" in text and "server" in text
    assert "critic" not in text and "Two-Mac".lower() in text


def test_models_and_games_share_keyboard_controls_and_keep_brief(monkeypatch):
    import asyncio
    import backend
    from chat import ChoicePicker, Input
    from prompt_library import load_prompt_library, effective_prompt

    app = _bare_app()
    monkeypatch.delenv("MLX_CLUSTER_SWAP_LOCK", raising=False)
    monkeypatch.setattr(backend, "detect_backend", lambda *_: backend.BackendInfo("mlx", "Ergo", "fixture", "http://127.0.0.1:8083"))
    monkeypatch.setattr(backend, "running_mlx_cluster_models", lambda: [])
    app._refresh_listing = lambda: [("mlx", "DeepSeek"), ("mlx", "Ergo")]
    app._cmd_set_model = MagicMock()

    async def interact():
        async with app.run_test(size=(105, 32)) as pilot:
            await app._handle_slash("/models")
            await pilot.press("down", "enter")
            await pilot.pause()
            app._cmd_set_model.assert_called_once_with("2")
            await app._handle_slash("/games")
            await pilot.press("escape")
            await pilot.pause()
            field = app.query_one("#user-input", Input)
            assert field.has_focus and not field.value
            await app._handle_slash("/games")
            await pilot.press("down", "enter")
            await pilot.pause()
            assert not list(app.query(ChoicePicker))
            choice = load_prompt_library()[1]
            assert field.value == effective_prompt(choice, simulator_mode=False, jmr_png_mode=False, p800_mode=False)
            assert app.agent is None and field.has_focus
            await app._handle_slash("/games " + str(choice["n"]))
            assert field.value == effective_prompt(choice, simulator_mode=False, jmr_png_mode=False, p800_mode=False)

    asyncio.run(interact())
