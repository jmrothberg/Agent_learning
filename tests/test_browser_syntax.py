import asyncio
from unittest.mock import MagicMock

from agent import GameAgent
from tools import browser_script_error


def test_compile_only():
    assert browser_script_error("""<script type="application/json">bad data</script>
        <script src="external.js">bad data</script>
        <script type="module">import x from './missing.js'; throw Error()</script>""") is None
    assert browser_script_error('<script type="module">export const = 1</script>')
    assert "line 2" in browser_script_error("<script>\n" + " " * 210000 + "let x = 1 bad;</script>")


def test_wait_retries_before_browser(tmp_path):
    a = GameAgent(model="stub", out_path=tmp_path / "g.html", browser=MagicMock(),
                  max_iters=1, memory_root=str(tmp_path / "mem"))
    a.set_step_mode(True)
    a._messages = [{"role": "user", "content": "Build a canvas demo"}]
    calls = []

    async def stream(on_token, **kw):
        calls.append(a._messages[-1]["content"])
        return "<html_file>\n<!DOCTYPE html><html><body><canvas></canvas><script>const ctx=document.querySelector('canvas').getContext('2d');function draw(){requestAnimationFrame(draw);" + "ctx.fillRect(1,2,3,4);" * 70 + "}draw();let x = 1 bad;</script></body></html>\n</html_file>"

    a._stream = stream

    async def go():
        async for event in a._run_build_iterate_loop(continuation=False):
            assert event.kind != "await_user"
            if len(calls) >= 2:
                break

    asyncio.run(go())
    assert "JavaScript syntax error" in calls[1]
    a.browser.load_and_test.assert_not_called()


def test_module_error_reports_actual_html_line():
    html = """<script type="module">import './missing.js'</script><script type="module">
import './another.js';

const value = (1 + );
</script>"""
    assert "HTML line 4:" in browser_script_error(html)
