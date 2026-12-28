"""Tests for the action-frame capture + derived-sprite sanity warning.

Background — the failing session (make-the-most-graphic-animated, 2026-05-28):
the agent spent 5 iterations failing to make a visible punch/kick while every
iteration reported "probes 7/7 / TEST OK". Two harness blind spots:

  1. The visual critic only ever saw the startup frame and the post-smoke-test
     RESTING frame, so a brief ~0.5s attack was never on screen — the critic
     returned "UNCLEAR — no active attack visible" forever.
  2. A `from_image`-derived "punch" sprite that came out identical to idle was
     never flagged; the model (which can't see its art) debugged logic instead.

Fix:
  - `_canvas_hash_distance` (pure) — magnitude of canvas change between two
    `_CANVAS_HASH_JS` strings.
  - `_input_smoke_test` captures one screenshot at the moment a held key
    produces peak change (the "action frame"); discards it unless the key was
    input-attributable. `load_and_test` writes it to `report["screenshot_action"]`.
  - `run_visual_critic` accepts a 3rd `action_png` image and routes
    action/animation questions to it.
  - `generate_assets` records `parent_delta` for `from_image` specs; the agent
    warns the model when a derived frame is near-identical to its parent.

These are CI-safe: the pure helper runs directly; the rest are source-pin
assertions (mirroring tests/test_input_smoke_state_global.py) since the browser
and the diffusion pipeline can't run in CI.
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import agent  # noqa: E402
import assets  # noqa: E402
import tools  # noqa: E402


# ---- pure helper: _canvas_hash_distance ------------------------------------

def test_canvas_hash_distance_fraction():
    assert tools._canvas_hash_distance("a,a,a,a", "a,b,a,a") == 0.25


def test_canvas_hash_distance_equal_is_zero():
    assert tools._canvas_hash_distance("a,b,c,d", "a,b,c,d") == 0.0


def test_canvas_hash_distance_all_different():
    assert tools._canvas_hash_distance("a,a", "b,b") == 1.0


def test_canvas_hash_distance_none_on_bad_input():
    assert tools._canvas_hash_distance(None, "a,b") is None
    assert tools._canvas_hash_distance("a,b", None) is None
    assert tools._canvas_hash_distance("", "") is None
    # mismatched cell counts → not comparable
    assert tools._canvas_hash_distance("a,b,c", "a,b") is None


# ---- _input_smoke_test captures + gates the action frame -------------------

def _smoke_src() -> str:
    return inspect.getsource(tools.LiveBrowser._input_smoke_test)


def test_smoke_test_captures_action_frame_while_held():
    src = _smoke_src()
    # An ambient floor is computed so baseline drift never wins.
    assert "ambient_floor" in src
    assert "_canvas_hash_distance(ambient_a, ambient_b)" in src
    # A per-key candidate screenshot is taken inside the hold.
    assert "action_candidates[k]" in src
    assert "self._page.screenshot(" in src
    # The capture must happen BEFORE the key is released (still held).
    cap = src.find("action_candidates[k] = (held_dist, _png)")
    up = src.find("keyboard.up(k)", cap)
    assert cap > -1 and up > cap, "action frame must be captured while key held"


def test_smoke_test_selects_responsive_transient_action_frame():
    src = _smoke_src()
    # Winner must be input-attributable (responsive) AND transient (reverts
    # after release) — so a screen-wiping restart key never wins.
    assert "responsive_evidence" in src
    assert "_ACTION_TRANSIENT_MAX_RATIO" in src
    assert "per_key_release_dist" in src


def test_smoke_test_returns_action_fields():
    src = _smoke_src()
    assert '"action_frame_png_bytes": action_frame_png' in src
    assert '"action_key": best_action_key' in src
    # Existing keys must remain intact (other tests depend on them).
    assert '"summary": summary' in src
    assert '"responsive_evidence": responsive_evidence' in src


# ---- load_and_test surfaces the action frame -------------------------------

def test_load_and_test_writes_action_screenshot():
    src = inspect.getsource(tools.LiveBrowser.load_and_test)
    assert "screenshot_action_path" in src
    assert 'report["screenshot_action"]' in src
    # Raw bytes are popped out of input_test before the report is built.
    assert 'input_test.pop("action_frame_png_bytes"' in src


# ---- visual critic consumes the 3rd image ----------------------------------

def test_run_visual_critic_accepts_action_png():
    sig = inspect.signature(agent.GameAgent.run_visual_critic)
    assert "action_png" in sig.parameters


def test_run_visual_critic_assembles_three_images_and_prompt():
    src = inspect.getsource(agent.GameAgent.run_visual_critic)
    # action frame appended to the image list
    assert "images.append(action_png)" in src
    # prompt mentions Image 3 / the action frame
    assert "Image 3" in src
    # stops inviting UNCLEAR on action visibility
    assert "unclear" in src.lower()


def test_build_visual_playtest_prompt_routes_to_action_frame():
    src = inspect.getsource(agent.GameAgent._build_visual_playtest_prompt)
    assert "action_png" in src
    assert "Image 3" in src


def test_spawn_visual_critic_threads_action_bytes():
    sig = inspect.signature(agent.GameAgent._spawn_visual_critic)
    assert "action_bytes" in sig.parameters


# ---- derived-frame sanity in assets.py -------------------------------------

def test_assets_defines_derived_frame_threshold():
    assert isinstance(assets._DERIVED_FRAME_MIN_DELTA, float)
    assert 0.0 < assets._DERIVED_FRAME_MIN_DELTA < 1.0


def test_generate_assets_records_parent_delta(tmp_path):
    from test_assets import StubGenerator

    renderer = StubGenerator()
    paths = assets.generate_assets([
        {"name": "idle", "prompt": "green bird", "size": (64, 64)},
        {"name": "wing", "prompt": "raised wing", "size": (64, 64), "from_image": "idle"},
    ], tmp_path / "frames", image_generator=renderer)
    stats = {stat["name"]: stat for stat in renderer.last_stats}
    assert stats["wing"]["from_image"] == "idle"
    delta = assets._derived_frame_delta(paths["wing"], paths["idle"])
    assert delta is not None and stats["wing"]["parent_delta"] == round(delta, 4)


def test_agent_warns_on_near_identical_derived_frame():
    # The warning lives in the asset-generation helper coroutine.
    src = inspect.getsource(agent.GameAgent._maybe_generate_assets_and_sounds)
    assert "_DERIVED_FRAME_MIN_DELTA" in src
    assert "ASSET SANITY WARNING" in src
    # 2026-06-12: agent-generated warnings ride the INTERNAL feedback
    # channel so they can't trip user-feedback detectors (the spurious
    # ASSET GENERATION REQUIRED loop, trace 20260612_004616).
    assert "self._queue_internal_feedback" in src


def test_plain_controls_stay_separate_from_flow_and_map_legends():
    keys, flow = tools._player_shortcuts("J jabs and K kicks, R restart, P pause. Press D/F/J/K.")
    assert keys == ["KeyJ", "KeyK", "KeyD", "KeyF"]
    assert flow == {"KeyR", "KeyP"}
    assert tools._player_shortcuts("P is the player, H marks home. A room. Use X to jump.") == (["KeyX"], set())


def test_browser_capture_belongs_to_one_request_and_yields_to_player(tmp_path):
    import asyncio
    from types import SimpleNamespace
    from agent import GameAgent
    from ollama_io import StreamResult

    calls = []

    class Backend:
        info = SimpleNamespace(name="vllm", model="fixture", endpoint="http://fixture")

        async def is_vlm(self):
            return True

        async def stream_chat(self, messages, **kwargs):
            calls.append([dict(m) for m in messages])
            return StreamResult("reply", 1, 0.1, False)

    agent = GameAgent(model="fixture", backend=Backend(), out_path=tmp_path / "test.html")
    agent._use_double_screenshot = True
    agent._last_screenshot_before = b"opening"
    agent._last_screenshot_after = b"final"
    agent._last_screenshot_after_path = "current.png"
    agent._last_drained_feedback = ["I pressed K but saw no kick."]
    frame = tmp_path / "action_KeyK.png"
    frame.write_bytes(b"held")
    agent._last_test_report = {"screenshot": "current.png", "action_frames": {"KeyK": str(frame)}}
    agent._messages = [{"role": "user", "content": "Look again."}]
    asyncio.run(agent._stream(None, stage="fix", prefill="<patch>", prefill_force=True))
    assert calls[0][0]["images"] == [b"opening", b"held"]
    assert "holding KeyK" in calls[0][0]["content"] and "FORMAT:" in calls[0][0]["content"]
    assert agent._messages == [{"role": "user", "content": "Look again."}]
    frame.unlink()
    agent._messages.append({"role": "user", "content": "Next."})
    asyncio.run(agent._stream(None, stage="fix"))
    assert "images" not in calls[1][0]
    assert calls[1][-1]["images"] == [b"opening", b"final"]
    agent._next_image_bytes = b"my reference"
    agent._messages.append({"role": "user", "content": "Look here."})
    asyncio.run(agent._stream(None, stage="fix"))
    assert calls[2][-1]["images"] == [b"my reference"]
    before = tmp_path / "before_KeyW.png"
    before.write_bytes(b"view before forward")
    frame.write_bytes(b"moving forward")
    agent._next_image_bytes = None
    agent._last_test_report = {"screenshot": "current.png", "camera_frames": {"KeyW": str(frame)},
                               "before_key_frames": {"KeyW": str(before)}}
    agent._last_drained_feedback = ["I held W and the view stayed still."]
    agent._messages.append({"role": "user", "content": "Compare the view."})
    asyncio.run(agent._stream(None, stage="fix"))
    assert calls[-1][-1]["images"] == [b"view before forward", b"moving forward"]
    assert "before KeyW" in calls[-1][-1]["content"]


def test_exact_control_wins_over_direction_in_the_feedback(tmp_path):
    from player_review import browser_feedback_action

    report = {"action_frames": {"ArrowUp": tmp_path / "up.png", "KeyJ": tmp_path / "j.png"}}
    assert browser_feedback_action(report, ["After J the pad should light up."]) == ("KeyJ", tmp_path / "j.png")
    report["strict_file_runtime"] = {"screenshot": "separate-run.png"}
    assert browser_feedback_action(report, ["Press J"]) is None
