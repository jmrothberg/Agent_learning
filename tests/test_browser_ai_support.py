import asyncio
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import urlopen
import pytest

import browser_ai_support as support
import browser_game_host as host
import game_guidance
import studio_workflow


@pytest.mark.parametrize("goal", [
    "Use a browser-based LLM to comment on a race",
    "Talk naturally with merchants who remember me",
    "Interrogate the witness in my own words",
    "Allow free-form negotiation in a trading simulation",
    "Use LFM3 to provide dynamic hints",
    "Use WebLLM for players to give natural-language commands",
])
def test_intent(goal):
    route = game_guidance.select(goal)
    assert route.browser_ai
    assert "install_browser_ai" in " ".join(route.notes(web=True))
    assert "install_browser_ai" not in " ".join(route.notes())


@pytest.mark.parametrize("goal", [
    "Race against intelligent AI cars", "NPC dialogue from a fixed menu",
    "No LLM, allow natural language commands via a dictionary",
    "Do not use any AI. Interrogate a suspect naturally", "Use a remote LLM",
])
def test_unrequested(goal):
    assert not support.requested(goal)


def test_serve(tmp_path, monkeypatch):
    game = tmp_path / "demo"
    game.mkdir()
    page = game / "my game.html"
    page.write_text("document")
    assert host.game_url(page) == page.as_uri()
    runtime = game / "browser_ai"
    runtime.mkdir()
    (runtime / "game_ai.mjs").write_text("export default 1")
    (runtime / "engine.wasm").write_bytes(b"test")
    (game / "link.js").symlink_to(tmp_path / "private.js")
    (tmp_path / "private.js").write_text("secret")
    (game / ".hidden.js").write_text("secret")
    monkeypatch.setenv("BROWSER_MODELS_DIR", str(tmp_path / "models"))
    model = tmp_path / "models/test-MLC/resolve/main"
    model.mkdir(parents=True)
    (model / "ready").write_text("verified")
    try:
        url = host.game_url(page)
        assert url.startswith("http://127.0.0.1:")
        assert host.game_url(page, playtest=True) == url + "?agent_ai=offline"
        assert urlopen(url).read() == b"document"
        root = url.rsplit("/", 1)[0]
        assert urlopen(root + "/browser_ai/game_ai.mjs").headers["Content-Type"] == "text/javascript"
        assert urlopen(root + "/browser_ai/engine.wasm").headers["Content-Type"] == "application/wasm"
        assert urlopen(root + "/__browser_models/test-MLC/resolve/main/ready").read() == b"verified"
        for path in ["/%2e%2e/private.js", "/.hidden.js", "/link.js", "/browser_ai/", "/.env"]:
            with pytest.raises(HTTPError):
                urlopen(root + path)
    finally:
        host.close_hosts()


def test_scoped_studio_tools(tmp_path, monkeypatch):
    agent = SimpleNamespace(_goal="use a local LLM")
    page = tmp_path / "index.html"
    page.touch()
    (tmp_path / "browser_ai").mkdir()
    (tmp_path / "browser_ai/game_ai.mjs").touch()
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools/browser_games.py").touch()
    command = tmp_path / "studio"
    command.touch()
    monkeypatch.setattr(studio_workflow, "STUDIO", command)
    monkeypatch.delenv("STUDIO_TOOLS", raising=False)
    assert "test_browser_ai" in studio_workflow.choices(agent, page)
    assert "test_browser_ai" not in studio_workflow.choices(agent, page, board=True)
    with pytest.raises(ValueError):
        asyncio.run(studio_workflow.run_tool(agent, page, "configure_browser_ai", {"project": "../"}))


def test_target_specific_system_rules():
    from prompts_v1 import build_system_prompt
    goal = "Use WebLLM for hints in 3D"
    assert "browser_ai/game_ai.mjs" in build_system_prompt(goal)
    assert "browser_ai/game_ai.mjs" not in build_system_prompt(goal, simulator_mode=True)
    assert "browser_ai/game_ai.mjs" not in build_system_prompt("Two AI opponents")
    assert "open from file://" in build_system_prompt("3D racing")


def test_native_agent_stages_only_for_requested_build(agent, monkeypatch):
    # Stop at the first coding turn. No game or model output is needed.
    calls = []
    monkeypatch.setattr(support, "prepare", lambda path: calls.append(path) or "module API")

    verified = []
    def verify(path):
        verified.append(path)
        return {"ok": False, "error": "WebGPU missing features: shader-f16"}
    monkeypatch.setattr(support, "verify_local", verify)

    async def plan(goal, **kwargs):
        agent._messages = [{"role": "user", "content": goal}]
        if kwargs["plan_only"]:
            agent._run_session_complete = True
        if False:
            yield

    async def capture(**kwargs):
        agent._run_session_complete = True
        if False:
            yield

    monkeypatch.setattr(agent, "_run_phase_a_and_first_build", plan)
    monkeypatch.setattr(agent, "_run_build_iterate_loop", capture)
    agent.set_simulator_mode(False)

    async def check():
        async for _ in agent.run("Use a local in-browser LLM", plan_only=True):
            pass
        async for _ in agent.run("Play against a computer opponent"):
            pass
        assert not calls and not verified
        events = [ev async for ev in agent.run("Use a local in-browser LLM")]
        assert any("WebGPU missing features: shader-f16" in ev.text for ev in events)
        assert verified == [agent.out_path.parent]
        assert calls == [agent.out_path.parent]
        assert "module API" in agent._messages[-1]["content"]
        folder = agent.out_path.parent / "browser_ai"
        folder.mkdir(exist_ok=True)
        (folder / "game_ai.mjs").touch()
        async for _ in agent.run("Resume the previous revision", continuation=True):
            pass
        assert verified == [agent.out_path.parent] * 2

    asyncio.run(check())


def test_player_handoff_only_reloads_matching_offline_page(tmp_path):
    from unittest.mock import AsyncMock
    from tools import LiveBrowser
    from browser_game_host import game_url

    html = tmp_path / "index.html"
    html.touch()
    (tmp_path / "browser_ai").mkdir()
    (tmp_path / "browser_ai/game_ai.mjs").touch()
    live = game_url(html)
    browser = LiveBrowser()
    browser._page = SimpleNamespace(url=game_url(html, playtest=True), goto=AsyncMock())
    try:
        browser._headless = True
        assert not asyncio.run(browser.resume_live_preview(html))
        browser._headless = False
        assert asyncio.run(browser.resume_live_preview(html))
        browser._page.url = live
        assert not asyncio.run(browser.resume_live_preview(html))
        browser._page.url = "about:blank"
        assert not asyncio.run(browser.resume_live_preview(html))
        browser._page.goto.assert_awaited_once_with(live, wait_until="domcontentloaded")
    finally:
        host.close_hosts()


def test_input_guidance_for_new_and_previous_clients(tmp_path, monkeypatch):
    from prompts_v1 import build_system_prompt
    prompt = build_system_prompt("Use natural language commands with a browser LLM")
    assert "stable IDs" in prompt and "Never toggle" in prompt
    assert "stable IDs" not in build_system_prompt("Make a racing game")
    tools = tmp_path / "tools"
    (tools / "browser_ai").mkdir(parents=True)
    (tools / "browser_ai/__main__.py").touch()
    monkeypatch.setenv("LOCAL_MCP_ROOT", str(tools))
    monkeypatch.setattr(support.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0))
    game = tmp_path / "demo"
    (game / "browser_ai").mkdir(parents=True)
    legacy = support.prepare(game)
    assert "ai.choose" in legacy and "commands.mjs" not in legacy
    (game / "browser_ai/commands.mjs").touch()
    new = support.prepare(game)
    assert "createCommandRouter" in new and "router.submit" in new and "router.select" in new
    assert "paraphrase" in new and "Do not apply the returned ID again" in new
