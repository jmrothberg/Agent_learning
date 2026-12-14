"""Check the final per-turn options without loading or switching any models."""
import asyncio
from types import SimpleNamespace
import pytest

from agent import GameAgent
from backend import coding_sampling
from ollama_io import StreamResult


@pytest.mark.parametrize("name,p", [
    ("Amazon-Ergo-1.1T-MXFP4", .99),
    ("DeepSeek-V4.1-Flash-1017-Lossless", 1.0),
    ("DeepSeek-V4.1-Flash-1017-oQ4e-mtp", 1.0),
    ("DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp", 1.0),
    ("GLM-5.3-MLX-8bit", .95),
    ("Inkling-2-Mini-4bit", None),
])
def test_profiles_across_stages(name, p, tmp_path):
    calls = []

    class Capture:
        info = SimpleNamespace(name="mlx", model=name, endpoint="http://fixture")

        async def is_vlm(self):
            return False

        async def stream_chat(self, messages, *, options, **kwargs):
            calls.append(options)
            return StreamResult("ok", 1, 0.1, False)

    agent = GameAgent(model=name, backend=Capture(), out_path=tmp_path/"test.html",
                      memory_root=str(tmp_path/"memory"))
    agent._messages = [{"role":"user", "content":"test"}]
    for stage in ("plan", "first_build", "fix"):
        agent._fix_mode = stage == "fix"
        agent._restart_attempt_idx = int(agent._fix_mode)
        asyncio.run(agent._stream(None, stage=stage))
        assert calls[-1]["temperature"] == 1.0
        assert calls[-1].get("top_p") == p
        assert "presence_penalty" not in calls[-1]
        assert "top_k" not in calls[-1]
    asyncio.run(agent._stream(None, stage="fix", override_temp=0.0))
    assert calls[-1]["temperature"] == 0.0


@pytest.mark.parametrize("name", ["Qwen3.8-27B-mxfp8","Qwen4-35B-A3B-BF16-MLX","Qwen4-35B-A3B-oQ4e-mtp"])
def test_qwen_modes(name):
    for thinking,temp,p,penalty in [(True,1.0,.95,0.0),(False,.7,.8,1.5)]:
        assert coding_sampling(name,thinking=thinking) == dict(
            temperature=temp,top_p=p,top_k=20,min_p=0.0,
            presence_penalty=penalty,repetition_penalty=1.0)


def test_unknown_model_has_no_policy():
    assert coding_sampling("unrelated") == {}
