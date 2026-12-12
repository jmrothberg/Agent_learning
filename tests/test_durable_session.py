"""Isolated tests only. No real project, server, GPU or model calls."""
import asyncio
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import backend
import httpx
from durable_files import save_text
from ollama_io import StreamResult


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
