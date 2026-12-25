"""Tests for sound-reference alignment and local trace hardening helpers."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

from agent import GameAgent
from backend import BackendInfo
from memory import SkeletonHit
from patches import FormatRejection


def _make_agent(tmp_path: Path, *, backend_name: str) -> GameAgent:
    info = BackendInfo(
        name=backend_name,  # type: ignore[arg-type]
        model="dummy:0",
        source="test",
        endpoint="http://127.0.0.1:0",
    )
    backend = Mock(info=info)
    return GameAgent(
        backend=backend,
        out_path=tmp_path / "game.html",
        max_iters=1,
    )


def test_scan_extracts_sound_refs_bracket_and_dot():
    html = """
    play(SOUNDS['laser_shot']);
    SOUNDS.music_loop.play();
    """
    refs = GameAgent._scan_html_for_sound_refs(html)
    assert refs == {"laser_shot", "music_loop"}


def test_scan_extracts_sound_refs_path_and_list_names():
    html = """
    const src = './session_sounds/explosion_small.ogg';
    const soundNames = ['laser_shot', 'enemy_laser', 'game_over'];
    """
    refs = GameAgent._scan_html_for_sound_refs(html)
    assert "explosion_small" in refs
    assert "laser_shot" in refs
    assert "enemy_laser" in refs
    assert "game_over" in refs


def test_sound_alignment_detects_gap_and_coaches(tmp_path: Path):
    agent = _make_agent(tmp_path, backend_name="ollama")
    sounds_dir = tmp_path / "sounds"
    sounds_dir.mkdir()
    for n in ("laser_shot", "enemy_laser"):
        p = sounds_dir / f"{n}.ogg"
        p.write_bytes(b"OggS")
        agent._session_sounds[n] = p

    html = """
    play(SOUNDS['laser_shot']);
    play(SOUNDS['enemy_laser']);
    play(SOUNDS['music_loop']);
    """
    missing = agent._check_sound_alignment(html)
    assert missing == {"music_loop"}
    assert agent._pending_coaching, "expected coaching for missing sounds"
    txt = agent._pending_coaching[-1]
    assert "music_loop" in txt
    assert "ERR_FILE_NOT_FOUND" in txt
    assert "<sounds>" in txt


def test_sound_alignment_no_gap_is_silent(tmp_path: Path):
    agent = _make_agent(tmp_path, backend_name="ollama")
    sounds_dir = tmp_path / "sounds"
    sounds_dir.mkdir()
    for n in ("laser_shot", "enemy_laser"):
        p = sounds_dir / f"{n}.ogg"
        p.write_bytes(b"OggS")
        agent._session_sounds[n] = p
    html = "play(SOUNDS['laser_shot']); play(SOUNDS['enemy_laser']);"
    assert agent._check_sound_alignment(html) == set()
    assert not agent._pending_coaching


def test_local_first_build_nudge_only_for_local_backend(tmp_path: Path):
    local_agent = _make_agent(tmp_path, backend_name="ollama")
    cloud_agent = _make_agent(tmp_path, backend_name="anthropic")
    for i in range(10):
        local_agent._session_assets[f"a{i}"] = tmp_path / f"a{i}.png"
        cloud_agent._session_assets[f"a{i}"] = tmp_path / f"a{i}.png"
    assert local_agent._local_first_build_nudge()
    assert cloud_agent._local_first_build_nudge() == ""


def test_jmr_first_build_nudge_does_not_demand_sprite(tmp_path: Path):
    agent = _make_agent(tmp_path, backend_name="ollama")
    agent.set_jmr_png_mode(True)
    for i in range(10):
        agent._session_assets[f"pose_{i}"] = tmp_path / f"p{i}.png"
    body = agent._local_first_build_nudge()
    assert "jmr:spr" in body
    assert "SPRITE DRAW" not in body
    assert "Keep first-build code compact" not in body
    assert "after asset load" not in body
    assert "Do not await loadAssets()" in body


def test_local_skeleton_guard_fallback_on_low_overlap(tmp_path: Path):
    agent = _make_agent(tmp_path, backend_name="ollama")
    agent._session_assets = {"player_ship": tmp_path / "player_ship.png"}
    agent._session_sounds = {"laser_shot": tmp_path / "laser_shot.ogg"}
    skel = SkeletonHit(
        name="won_old.html",
        html=(
            "const p = ASSETS.player; "
            "const m = SOUNDS.music; "
            "const src = './old_sounds/explosion.ogg';"
        ),
        score=0.9,
        source_goal="old goal",
    )
    fallback, reason = agent._local_should_fallback_skeleton(skel)
    assert fallback is True
    assert "low media-name overlap" in reason


def test_local_skeleton_guard_keeps_when_overlap_is_good(tmp_path: Path):
    agent = _make_agent(tmp_path, backend_name="ollama")
    agent._session_assets = {"player_ship": tmp_path / "player_ship.png"}
    agent._session_sounds = {"laser_shot": tmp_path / "laser_shot.ogg"}
    skel = SkeletonHit(
        name="won_old.html",
        html="drawSprite(ASSETS.player_ship); play(SOUNDS['laser_shot']);",
        score=0.9,
        source_goal="old goal",
    )
    fallback, reason = agent._local_should_fallback_skeleton(skel)
    assert fallback is False
    assert reason == ""


def test_loop_truncation_fallback_local_disallows_question():
    rejection = FormatRejection(
        kind="unclosed_html_file",
        hint="missing </html_file>",
        detail="(detail body)",
    )
    text, _ = GameAgent._no_usable_code_fallback(
        plan_only=False,
        has_existing_file=False,
        consecutive_plan_only=0,
        rejection=rejection,
        format_stuck_streak=1,
        prior_stream_looped=True,
        prior_loop_kind="adjacent_line_spam",
        prior_loop_line="x = 1;",
        is_local_backend=True,
    )
    low = text.lower()
    assert "<question>" not in low
    assert "complete <html_file> with the full requested gameplay" in low
    saved, _ = GameAgent._no_usable_code_fallback(
        plan_only=False, has_existing_file=True, consecutive_plan_only=0,
        rejection=rejection, prior_stream_looped=True, is_local_backend=True,
    )
    assert "minimal <patch>" in saved
    assert not GameAgent._prompt_orders_full_rewrite(saved)


def test_failed_pending_media_is_not_advertised_after_generation(tmp_path):
    agent = _make_agent(tmp_path, backend_name="mlx")
    agent._media_paths_pending = True
    agent._session_sounds = {name: tmp_path / f"{name}.ogg" for name in ("cue", "loop", "seed")}
    agent._session_sounds["cue"].write_bytes(b"OggS")
    agent._session_looping = {"loop", "seed"}
    agent._session_videos = {"intro": tmp_path / "intro.mp4"}
    agent._finish_media_reservations([{"name": "cue"}, {"name": "loop"}], [{"name": "intro"}])
    assert not agent._media_paths_pending
    assert set(agent._session_sounds) == {"cue", "seed"}
    assert agent._session_looping == {"seed"}
    assert not agent._session_videos
    assert agent._check_sound_alignment("['./loop.ogg', './cue.ogg']") == {"loop"}


def test_sound_paths_respect_adjacent_files_and_skip_remote_urls(tmp_path):
    agent = _make_agent(tmp_path, backend_name="vllm")
    (tmp_path / "real.ogg").write_bytes(b"OggS")
    agent._session_sounds["missing"] = tmp_path / "missing.ogg"
    html = """['real.ogg', './missing.ogg', 'https://example.org/sound.ogg']"""
    assert agent._check_sound_alignment(html) == {"missing"}
