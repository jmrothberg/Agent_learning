"""Pins for WAIT mode being the default manual safety mode."""

from __future__ import annotations

from pathlib import Path
import sys
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).parent.parent))

from chat import CodingBoxApp  # noqa: E402


def _app_stub() -> CodingBoxApp:
    app = CodingBoxApp.__new__(CodingBoxApp)
    app.agent = None
    app._run_profile = "local_manual"
    app._wait_mode_requested = True
    app._last_listing = [("mlx", "/tmp/TestModel")]
    app._next_backend = None
    app._next_model = None
    app._session_done = True
    app._session_backend_info = None
    app._session_model = None
    app._profile_review_model = None
    app._profile_review_auto_apply = False
    app._log_info = lambda *args, **kwargs: None
    app._log_error = lambda *args, **kwargs: None
    app._update_status = lambda *args, **kwargs: None
    app._update_mode_bar = lambda *args, **kwargs: None
    return app


def test_wait_mode_is_effective_before_agent_exists() -> None:
    app = _app_stub()

    assert app._effective_step_mode() is True


def test_loading_model_preserves_an_explicit_unattended_setting(monkeypatch) -> None:
    app = _app_stub()
    app._run_profile = "local_auto"
    app._wait_mode_requested = False
    monkeypatch.setattr(app, "_mlx_endpoint_for_chosen", lambda model: "http://127.0.0.1:8000")

    app._cmd_set_model("1")

    assert app._run_profile == "local_auto"
    assert app._effective_step_mode() is False


def test_wait_changes_only_when_given_a_valid_setting() -> None:
    app = _app_stub()
    app.agent = Mock(_step_mode=True)
    app._cmd_toggle_wait("")
    app._cmd_toggle_wait("of")
    app.agent.set_step_mode.assert_not_called()
    app._cmd_toggle_wait("off")
    app.agent.set_step_mode.assert_called_once_with(False)
    app.agent.set_auto_step_on_failure.assert_called_once_with(False)



def test_clearing_game_staging_preserves_wait_preference() -> None:
    app = _app_stub()
    app._next_seed = None
    app._max_iters = 6
    app._num_ctx = 4096
    app._restart_n = 2
    app._model_class = None
    app._staged_ref_image_name = None
    app._staged_asset_paths = []
    app._all_roles_enabled = False

    app._clear_staged_state()
    assert app._run_profile == "custom"
    assert app._effective_step_mode() is True

    app._wait_mode_requested = False
    app._clear_staged_state()
    assert app._effective_step_mode() is False
