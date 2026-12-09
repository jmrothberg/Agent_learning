from types import SimpleNamespace

import pytest

import agent
import agent_assets
import backend
import gpu_status as gs


@pytest.fixture
def ada(monkeypatch, tmp_path):
    monkeypatch.setattr(gs.sys, "platform", "linux")
    monkeypatch.setenv("AGENT_MANAGE_ADA_QWEN4", "1")
    monkeypatch.setenv("DIFFUSER_CUDA_DEVICE", "2")
    monkeypatch.setenv("HOME", str(tmp_path))


def test_crowded_media_gpu_never_borrows_qwen(ada):
    cards = [gs.GpuInfo(i, "Ada", used, 48000) for i, used in enumerate([0, 0, 33226, 1000])]
    snap = gs.GpuSnapshot(gpus=cards, processes=[])
    assert gs.pick_diffuser_cuda_index(snap) == 3
    cards[3] = gs.GpuInfo(3, "Ada", 33000, 48000)
    assert gs.pick_diffuser_cuda_index(snap) is None


def test_history_image_budget():
    msgs = [{"role": "user", "content": "first", "images": [b"a", b"b"]},
            {"role": "user", "content": "next", "images": [b"c"]}]
    original = backend._openai_messages_with_images(msgs)
    capped = backend._limit_vllm_images(original)
    assert capped[0]["content"] == original[0]["content"][::2]
    assert capped[1] == original[1]
    assert len(original[0]["content"]) == 3


@pytest.mark.parametrize("recover", [True, False])
def test_missing_art_retry(ada, tmp_path, monkeypatch, recover):
    attempts = []
    cleaned = []
    def render(specs, folder, **kwargs):
        attempts.append([s["name"] for s in specs])
        name = "car" if len(attempts) == 1 else "tree"
        if name == "tree" and not recover:
            raise RuntimeError("out of memory")
        file = folder / (name + ".png")
        file.write_bytes(b"image")
        return {name: file}

    monkeypatch.setattr(agent_assets, "generate_assets", render)
    gen = SimpleNamespace(cleanup=lambda: cleaned.append(True))
    def run():
        return agent_assets._render_art([{"name": "car"}, {"name": "tree"}],
                                        tmp_path, image_generator=gen)
    if recover:
        assert set(run()) == {"car", "tree"}
    else:
        with pytest.raises(RuntimeError, match="tree.*out of memory"):
            run()
    assert attempts == [["car", "tree"], ["tree"]]
    assert len(cleaned) == 2


def test_adaptive_recovery(ada, monkeypatch, tmp_path):
    import time
    from assets import ZImageTurboGenerator
    gen = ZImageTurboGenerator.__new__(ZImageTurboGenerator)
    gen.cleanup = lambda: None
    placements = []
    waits = []
    snapshots = iter([(40, 40), (3, 4), (40, 40), (12, 15), (40, 15)])

    def snapshot(**kwargs):
        free = next(snapshots)
        return gs.GpuSnapshot(gpus=[
            gs.GpuInfo(i, "Ada", (48 - gib) * 1024, 48 * 1024)
            for i, gib in enumerate(free, 2)
        ], processes=[])

    def render(specs, folder, **kwargs):
        placements.append(gen._art_placement)
        if len(placements) < 3:
            return {}
        path = folder / "car.png"
        path.write_bytes(b"image")
        return {"car": path}

    monkeypatch.setattr(gs, "snapshot_gpus", snapshot)
    monkeypatch.setattr(time, "sleep", waits.append)
    monkeypatch.setattr(agent_assets, "generate_assets", render)
    assert "car" in agent_assets._render_art([{"name": "car"}], tmp_path, image_generator=gen)
    assert placements == [2, 3, 2]
    assert waits == [5, 5]
    assert gen._art_placement is None


def test_terminal_artwork_error_ends_the_run_before_finalization(tmp_path, monkeypatch):
    import asyncio

    runner = agent.GameAgent(model="stub", out_path=tmp_path / "game.html", max_iters=1)

    async def prepared(*args, **kwargs):
        yield agent.AgentEvent("phase", "Prepared")

    async def failed_artwork():
        yield agent.AgentEvent("error", "Missing sprite", {"artwork_failed": True})

    monkeypatch.setattr(runner, "_run_phase_a_and_first_build", prepared)
    monkeypatch.setattr(runner, "_maybe_autogen_pending_dropped_assets", failed_artwork)
    monkeypatch.setattr(runner, "_run_exit_and_finalize", lambda: pytest.fail("Finalized after missing artwork"))

    async def collect():
        return [event.kind async for event in runner.run("Start")]

    assert asyncio.run(collect())[-1] == "error"
