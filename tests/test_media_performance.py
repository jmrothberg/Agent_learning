from agent_stream import StreamMaterializeMixin
from backend import chat_template_thinking_kwargs
from sprite_batch import render_side


def test_small_sprite_only():
    flags = dict(detailed=False, texture=False, scene=False, board=False)
    assert render_side((64, 64), **flags) == 512
    assert render_side((64, 128), **flags) == 640
    assert render_side((32, 256), **flags) == 768
    for key in flags:
        assert render_side((32, 32), **{**flags, key: True}) == 768


def test_plan_effort_respects_override(monkeypatch):
    for key in ('QWEN_REASONING_EFFORT', 'REASONING_EFFORT', 'QWEN_ENABLE_THINKING'):
        monkeypatch.delenv(key, raising=False)
    import sys
    monkeypatch.setattr(sys, "platform", "darwin")
    model = 'Qwen4-35B-A3B'
    monkeypatch.delenv("AGENT_PORTABLE_MLX", raising=False)
    assert chat_template_thinking_kwargs(model, 'plan') == chat_template_thinking_kwargs(model, 'first_build')
    monkeypatch.setenv("AGENT_PORTABLE_MLX", "1")
    assert chat_template_thinking_kwargs(model, 'plan')['reasoning_effort'] == 'low'
    monkeypatch.setenv('REASONING_EFFORT', 'high')
    assert chat_template_thinking_kwargs(model, 'plan')['reasoning_effort'] == 'high'


def test_wrapper_closed_before_document():
    reply = '<html_file>\n<!doctype html><html><body><script>\n</html_file>'
    detail = StreamMaterializeMixin._truncation_diagnosis(reply)
    assert 'wrapper closed' in detail and '</script>' in detail


def test_pressure_gates_only_local_mlx(monkeypatch):
    import sys
    from types import SimpleNamespace
    from agent import GameAgent
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setenv("AGENT_MEMORY_RELIEF_MIN_AVAILABLE_GB", "64")
    info = SimpleNamespace(endpoint="in-process", name="mlx")
    agent = SimpleNamespace(_backend=SimpleNamespace(info=info), _memory_relief_opt_out=lambda: False,
                            _available_system_memory_gb=lambda: (20, 96))
    monkeypatch.delenv("AGENT_PORTABLE_MLX", raising=False)
    assert not GameAgent._local_mlx_media_pressure(agent)
    monkeypatch.setenv("AGENT_PORTABLE_MLX", "1")
    assert GameAgent._local_mlx_media_pressure(agent)
    info.endpoint = "remote"
    assert not GameAgent._local_mlx_media_pressure(agent)
    info.endpoint = "in-process"
    agent._available_system_memory_gb = lambda: (300, 512)
    assert not GameAgent._local_mlx_media_pressure(agent)


def test_replacing_legacy_hardlink_preserves_old_cache(tmp_path):
    from media_cache import copy_cached_media
    old, new, output = (tmp_path / name for name in ("old", "new", "output"))
    old.write_bytes(b"original")
    output.hardlink_to(old)
    new.write_bytes(b"new")
    copy_cached_media(new, output)
    assert old.read_bytes() == b"original"
    assert output.read_bytes() == b"new"


def test_flux3_verified_model_can_construct(monkeypatch, tmp_path):
    import sys
    import assets
    monkeypatch.setattr(sys, 'platform', 'darwin')
    monkeypatch.setenv('AGENT_PORTABLE_MLX', '1')
    monkeypatch.setenv('DIFFUSION_MODELS_DIR', str(tmp_path))
    monkeypatch.delenv('DIFFUSER_TXT2IMG_BACKBONE', raising=False)
    monkeypatch.setattr(assets, '_resolve_mflux_cli', lambda *_: '/bin/mflux-generate-flux3')
    model = tmp_path / 'flux-3-image-klein'
    model.mkdir()
    (model / '.verified-mlx').touch()
    generator = assets._construct_generator()
    assert isinstance(generator, assets.Flux3Generator)
    assert generator.model_path == str(model)
    assert generator._steps() == '16'
