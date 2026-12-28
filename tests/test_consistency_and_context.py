"""Tests for the 2026-05-29 agent fixes:
  - Fix A: default context window = 250k (stop the 32k cutoff that made
    token-pressure compaction fire every turn on a 200k-context model).
  - Fix B: animation frames use the SAME model as the base (Z-Image img2img),
    not the foreign SD-Turbo, so derived frames are consistent.
  - Fix C: the agent no longer steers the model toward code-drawn limbs.

Pure/source-pin — no model or GPU needed.
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import agent  # noqa: E402
import assets  # noqa: E402


# ---- Fix A: context default ------------------------------------------------

def test_default_num_ctx_is_100k():
    assert agent.DEFAULT_NUM_CTX == 100_000
    assert agent.DEFAULT_NUM_CTX <= agent.MAX_NUM_CTX


def test_low_pressure_no_compaction_with_big_window():
    # 45k-token prompt against a 250k window = 0.18 pressure → no lossy anchor,
    # even at many messages. (Mirrors the Anthropic case from the trace.)
    from test_token_aware_compaction import _Stub  # reuse the stub

    stub = _Stub(n_messages=30, pressure=45_000 / 250_000)
    agent.GameAgent._prune_messages(stub)
    assert not any(
        "STATE ANCHOR" in (m.get("content") or "") for m in stub._messages
    ), "must NOT compact at 0.18 pressure"
    assert len(stub._messages) == 30


# ---- Fix B: Z-Image img2img for animation frames ---------------------------

def test_zimage_generator_has_img2img():
    assert callable(getattr(assets.ZImageTurboGenerator, "generate_img2img", None))


def test_zimage_img2img_shares_components_no_extra_vram():
    src = inspect.getsource(assets.ZImageTurboGenerator.generate_img2img)
    assert "ZImageImg2ImgPipeline" in src
    # built from the already-loaded txt2img pipeline's components (shared VRAM)
    assert "self._pipeline.components" in src


def test_generate_assets_uses_txt2img_merged_for_pose_frames(tmp_path):
    from test_assets import StubGenerator, Img2ImgStubGenerator

    generator, image_editor = StubGenerator(), Img2ImgStubGenerator()
    specs = [
        {"name": "jump", "prompt": "legs bent", "size": (64, 64), "from_image": "idle"},
        {"name": "idle", "prompt": "gold suit", "size": (64, 64)},
    ]
    paths = assets.generate_assets(specs, tmp_path / "frames", image_generator=generator,
                                   img2img_generator=image_editor)
    assert set(paths) == {"idle", "jump"} and not image_editor.calls
    pose = next(row for row in generator.last_stats if row["name"] == "jump")
    assert pose["pose_txt2img"]
    assert any("gold suit" in text and "legs bent" in text for text in generator.calls)
    assert "gold suit" in pose["merged_prompt"] and "legs bent" in pose["merged_prompt"]


# ---- Fix C: stop steering toward code limbs --------------------------------

def test_asset_sanity_warning_does_not_suggest_code():
    src = inspect.getsource(agent.GameAgent._maybe_generate_assets_and_sounds)
    # the old wording told the model to "render the moving part ... in code"
    assert "render the moving part" not in src
    # CHANGED 2026-06-01 (trace build-a-single-screen-2d-fight_20260531_214215):
    # the dead-sprite SANITY WARNING text shown to the model must NOT prescribe
    # regenerating the frame. img2img can't change a pose, and a fresh txt2img
    # frame breaks consistency with the character already in the running game
    # (consistency is the hard constraint). Assert on the warning STRING that is
    # appended to pending feedback, not the whole orchestration method (which
    # legitimately uses from_image/regenerate elsewhere).
    assert "Fix: re-emit these frames" not in src       # old broken prescription
    assert "RAISE `strength`" not in src
    # new framing (substrings chosen to survive string-literal line breaks):
    assert "does not block shipping" in src              # cosmetic, non-gating
    assert "try to regenerate these frames" in src       # only ever in a "Do NOT" clause
    assert "consistency is the" in src                   # consistency is the hard constraint
    assert "never draw the limb in code" in src


def test_asset_block_forbids_code_limbs():
    src = inspect.getsource(assets.render_asset_paths_block)
    assert "no code-drawn limbs" in src or "NEVER draw a character" in src
