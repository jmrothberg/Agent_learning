"""Isolated tests only. No real project, server, GPU or model calls."""
import asyncio
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import backend
import httpx
import pytest
from durable_files import save_text
from ollama_io import StreamResult


def test_rejected_document_is_recoverable_without_overwriting_source(tmp_path):
    from agent import GameAgent
    from session_progress import recover

    source = tmp_path / "working.html"
    source.write_text("working revision")
    class Model:
        info = SimpleNamespace(name="mlx", model="fixture", endpoint="http://fixture")
        is_vlm = AsyncMock(return_value=False)
        stream_chat = AsyncMock()

    model = Model()
    agent = GameAgent(model="fixture", backend=model, out_path=source, browser=None,
                      memory_root=str(tmp_path / "memory"))
    agent._current_file = source.read_text()
    agent._messages = [{"role": "user", "content": "Keep the existing file."}]
    agent._scoped_constraints = {"mode": "media_only"}
    html = "<!DOCTYPE html>\r\n<html><body>Original ★</body></html>"
    reply = f"<html_file>\n{html}\n</html_file>\n<notes>ready</notes>"
    model.stream_chat.return_value = StreamResult(reply, 1, 0.1, False)
    received = asyncio.run(agent._stream(None, stage="fix"))
    assert received == reply
    assert agent._scoped_reply_violation(received)
    agent._archive_reply("<patch>unfinished edit</patch>")
    agent._archive_reply("<html_file><html>truncated")
    files = list(agent.trace_path.with_suffix(".replies").glob("*.txt"))
    assert len(files) == 3 and reply.encode() in [f.read_bytes() for f in files]
    data = dict(file=str(source), trace=str(agent.trace_path), messages=[])
    copy = recover(data)
    assert copy != source and copy.read_bytes() == html.encode()
    assert recover(data) == copy
    copy.write_text("manual changes")
    with pytest.raises(FileExistsError):
        recover(data)
    assert copy.read_text() == "manual changes" and source.read_text() == "working revision"


def test_recover_older_trace_without_working_game(tmp_path):
    import json
    from session_progress import recover

    trace = tmp_path / "session.jsonl"
    source = tmp_path / "missing.html"
    html = "<html><body>saved</body></html>"
    events = [{"kind": "assistant_reply", "reply": f"<html_file>{html}</html_file>"},
              {"kind": "scoped_reply_rejected"},
              {"kind": "assistant_reply", "reply": "<patch><html>fragment</html></patch>"}]
    trace.write_text("".join(json.dumps(e) + "\n" for e in events) + '{"kind":')
    copy = recover(dict(trace=str(trace), file=str(source), messages=[]))
    assert copy.read_text() == html and not source.exists()


class Recovery(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.be = backend.MLXServerBackend(backend.BackendInfo(
            name='mlx', model='stub', endpoint='http://fixture', source='fixture'))
        for entry in (patch.dict(os.environ, {'MLX_DEEPSEEK_CLUSTER_MODEL':'stub',
                  'MLX_DEEPSEEK_CLUSTER_URL':'http://fixture','MLX_CLUSTER_SWAP_LOCK':''}),
                  patch.object(backend, 'wait_for_mlx_cluster_server', AsyncMock(return_value=True)),
                  patch.object(backend, 'requires_omlx_server', return_value=False),
                  patch.object(backend, 'endpoint_is_omlx', return_value=False)):
            entry.start()
            self.addCleanup(entry.stop)

    async def test_one_direct_retry(self):
        thought = StreamResult('',0,0,False,max_tokens_hit=True,thinking_tokens=40)
        self.be._stream_once = AsyncMock(return_value=thought)
        options = {'_stage':'first_build'}
        result = await self.be.stream_chat([],options=options,max_retries=3)
        self.assertEqual(self.be._stream_once.await_count,2)
        self.assertTrue(self.be._stream_once.await_args.kwargs['options']['_disable_thinking'])
        self.assertNotIn('_disable_thinking', options)
        self.assertIs(result,thought)

    async def test_no_partial_or_cancelled_replay(self):
        for text, cancel in [('partial',False),('',True)]:
            stop = asyncio.Event()
            if cancel:
                stop.set()
            self.be._stream_once = AsyncMock(return_value=StreamResult(
                text,1,0,False,max_tokens_hit=True,thinking_tokens=4))
            await self.be.stream_chat([],cancel_event=stop)
            self.assertLessEqual(self.be._stream_once.await_count,1)

    async def test_stalled_partial_not_replayed(self):
        response=StreamResult('unfinished',1,1,True)
        self.be._stream_once=AsyncMock(return_value=response)
        self.assertIs(await self.be.stream_chat([]),response)
        self.be._stream_once.assert_awaited_once()

    async def test_silent_poll_and_direct_wire_format(self):
        sent = []
        ready = asyncio.Event()
        original = asyncio.wait

        async def wait(tasks, **kwargs):
            if not ready.is_set():
                ready.set()
                return set(),set(tasks)
            return await original(tasks, **kwargs)

        class Client:
            status_code=200
            def __init__(self, **kwargs): pass
            async def __aenter__(self): return self
            async def __aexit__(self,*args): pass
            def stream(self,*args,**kwargs):
                sent.append(kwargs['json'])
                return self
            def raise_for_status(self): pass
            async def aiter_lines(self):
                await ready.wait()
                if len(sent)==1:
                    yield 'data: {"choices":[{"delta":{"reasoning_content":"mock"},"finish_reason":"length"}]}'
                else:
                    yield 'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}'
                yield 'data: [DONE]'

        with patch.object(httpx,'AsyncClient',Client),patch.object(asyncio,'wait',wait),patch.object(
                backend,'_thinking_family',return_value='deepseek_v41'):
            response=await self.be.stream_chat([dict(role='user',content='fixture')])
        self.assertEqual(response.text,'ok')
        self.assertEqual(len(sent),2)
        self.assertFalse(sent[-1]['enable_thinking'])
        self.assertFalse(sent[-1]['chat_template_kwargs']['enable_thinking'])

    def test_failed_publish_keeps_previous_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'session.txt'
            save_text(p,'old')
            with patch('durable_files.os.replace',side_effect=OSError('simulated write failure')):
                with self.assertRaises(OSError): save_text(p,'new')
            self.assertEqual(p.read_text(),'old')
            self.assertEqual(list(p.parent.iterdir()),[p])
            save_text(p,'new')
            self.assertEqual(p.read_text(),'new')


def test_plan_only_resume_preserves_original_request_and_media(tmp_path, monkeypatch):
    import session_progress as progress
    from agent import GameAgent
    monkeypatch.setattr(progress, "CHECKPOINTS", tmp_path / "sessions")
    source = tmp_path / "new.html"
    media = tmp_path / "media.png"
    media.write_bytes(b"fixture")
    messages = [{"role": "system", "content": "rules"},
                {"role": "user", "content": "original request"},
                {"role": "assistant", "content": "<plan>accepted</plan>"},
                {"role": "user", "content": "exact first build turn"},
                {"role": "assistant", "content": "<html_file>incomplete"},
                {"role": "user", "content": "stale retry advice"}]
    previous = SimpleNamespace(_goal="original request", _criteria="criteria", _snapshot_n=0,
                               _messages=messages, out_path=source, trace_path=tmp_path / "trace",
                               _session_assets={"art": media}, _session_looping={"music"})
    key = progress.save(previous, "stopped", active=False)
    data = progress.load(key)
    other = GameAgent(model="stub", out_path=source, browser=None, memory_root=tmp_path / "memory")
    assert progress.restore(other, data) == previous._goal
    assert other._messages == messages[:4] and len(data["messages"]) == 6
    assert other._session_assets == {"art": media} and other._session_looping == {"music"}
    assert not source.exists()
    with pytest.raises(ValueError, match="active"):
        progress.verify(data)

    async def stop_at_build(*, continuation):
        assert not continuation
        other._run_session_complete = True
        yield "ready"
    other._run_build_iterate_loop = stop_at_build

    async def run():
        return [event async for event in other.run(other._goal, continuation=True)]
    assert asyncio.run(run())[-1] == "ready"
    progress.release(other)
    assert not source.exists()
    source.write_text("independent work")
    with pytest.raises(ValueError, match="appeared"):
        progress.verify(data)
    assert source.read_text() == "independent work"
    source.unlink()
    for change in ({"target": "800png"}, {"sha256": "old"}, {"messages": []}):
        with pytest.raises(ValueError):
            progress.verify(dict(data, **change))


def test_explicit_empty_assets_is_not_a_parse_error():
    from assets import requested_assets
    assert not requested_assets("<assets> [ ] </assets>")
    assert not requested_assets("nothing requested")
    assert requested_assets("<assets>bad json</assets>")
    assert requested_assets('<assets>[{"name":"missing prompt"}]</assets>')
