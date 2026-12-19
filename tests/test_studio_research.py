import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock
import studio_workflow as workflow


def test_research_turn(tmp_path, monkeypatch):
    cli = tmp_path / "studio"
    cli.touch()
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools/research.py").touch()
    monkeypatch.setattr(workflow, "STUDIO", cli)
    monkeypatch.delenv("STUDIO_OFFLINE", raising=False)
    monkeypatch.setenv("STUDIO_TOOLS", "1")
    agent = SimpleNamespace(_goal="Look up the latest Python documentation", _current_file=None)
    assert workflow.RESEARCH.keys() <= workflow.choices(agent, None).keys()
    invoke = AsyncMock(return_value={"text": "evidence" * 800})
    monkeypatch.setattr(workflow, "invoke", invoke)
    follow = AsyncMock(return_value="completed")
    reply = '<studio>{"tool":"web_fetch","url":"https://example.org"}</studio>'
    value = asyncio.run(workflow.resolve(agent, None, workflow.choices(agent, None), reply, follow, lambda *_: None))
    assert value == "completed"
    assert "evidence" * 800 in follow.call_args.args[1]
    invoke.assert_awaited_once_with(tmp_path, "web_fetch", {"url":"https://example.org"})
    for note in ("offline", "no web access", "do not browse", "no tools"):
        assert not workflow.RESEARCH.keys() & workflow.choices(agent, None, extra=note).keys()
    (tmp_path / "offline").touch()
    assert not workflow.RESEARCH.keys() & workflow.choices(agent, None).keys()


def test_portable_models_require_local_opt_in(tmp_path, monkeypatch):
    import portable_media as media
    monkeypatch.setenv("DIFFUSION_MODELS_DIR", str(tmp_path))
    monkeypatch.setattr(media.sys, "platform", "darwin")
    monkeypatch.setenv("AGENT_PORTABLE_MLX", "1")
    for name in ("medium", "small-sfx"):
        path = tmp_path / "audio" / ("stable-audio-3-" + name)
        path.mkdir(parents=True)
        (path / ".verified-mlx").touch()
    assert media.audio_path("click").name.endswith("small-sfx")
    assert media.audio_path("ambient", "music").name.endswith("medium")
    assert media.audio_path("music box click", "sfx").name.endswith("small-sfx")
    monkeypatch.setattr(media.sys, "platform", "linux")
    assert media.audio_path("click") is None
    monkeypatch.setattr(media.sys, "platform", "darwin")
    monkeypatch.delenv("AGENT_PORTABLE_MLX")
    assert media.audio_path("click") is None
