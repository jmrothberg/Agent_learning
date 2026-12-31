import asyncio
import json
from pathlib import Path

import pytest
from textual.app import App
from textual.widgets import Select, SelectionList

import backend
import game_portal
from eval import game_suite as suite
from eval.suite_picker import SuitePicker
from prompt_library import effective_prompt, load_prompt_library


def test_keyboard_and_mouse_picker():
    class TestApp(App):
        async def on_mount(self):
            await self.push_screen(SuitePicker([("mlx", "A"), ("mlx", "B")], {"B"}), self.exit)

    async def drive():
        app = TestApp()
        async with app.run_test(size=(100, 28)) as pilot:
            await pilot.pause()
            assert app.screen.query_one("#suite-model", Select).value == 1
            rows = load_prompt_library()
            games = app.screen.query_one(SelectionList)
            assert set(games.selected) == {r["n"] for r in rows if effective_prompt(r, p800_mode=True)}
            await pilot.click("#suite-mode")
            await pilot.press("down", "enter")
            assert set(games.selected) == {r["n"] for r in rows}
            await pilot.click("#suite-mode")
            await pilot.press("up", "enter")
            await pilot.click("#suite-clear")
            await pilot.press("space", "down", "space")
            assert len(app.screen.query_one(SelectionList).selected) == 2
            await pilot.click("#suite-mode")
            await pilot.press("down", "enter")
            await pilot.click("#suite-start")
        provider, model, mode, selected = app.return_value
        assert (provider, model, mode) == ("mlx", "B", "regular")
        assert selected == load_prompt_library()[:2]

    asyncio.run(drive())


@pytest.mark.parametrize("mode", ["regular", "p800"])
def test_new_suite_freezes_complete_catalog_by_sixes(tmp_path, mode):
    rows = load_prompt_library()
    project = suite.prepare(tmp_path, "mlx", "new model", mode, rows)
    plan = json.loads((project / "catalog.json").read_text())
    compatible = [r for r in rows if effective_prompt(r, p800_mode=mode == "p800")]
    assert [entry["n"] for entry in plan] == [r["n"] for r in compatible]
    for i, (row, entry) in enumerate(zip(compatible, plan)):
        assert entry["batch"] == i // 6 + 1
        case = project / "source" / f"{row['n']:02d}-{row['name']}"
        assert (case / "request.txt").read_text() == effective_prompt(row, p800_mode=mode == "p800")
        assert row["prompt"] == entry["prompt"]
    assert not list(game_portal.entries(tmp_path))
    assert project.name in game_portal.refresh(tmp_path).read_text()
    assert project != suite.prepare(tmp_path, "mlx", "new model", mode, rows[:1])


def test_browser_only_suite_requires_a_supported_target(tmp_path):
    row = dict(n=1, name="example", title="Example", prompt="Keep this brief.", browser_only=True)
    with pytest.raises(ValueError, match="Regular HTML"):
        suite.prepare(tmp_path, "mlx", "model", "p800", [row])
    assert not list(tmp_path.iterdir())
    row["p800_enabled"] = True
    project = suite.prepare(tmp_path, "mlx", "model", "p800", [row])
    assert (project / "source/01-example/request.txt").read_text() == row["prompt"]


def test_batch_mode_shared_across_clients_and_released_on_exit(tmp_path, monkeypatch):
    from scripts.two_mac_ergo import ergo_batch
    monkeypatch.setenv("MLX_ERGO_CLUSTER_STARTUP_LOG", str(tmp_path / "cluster.log"))
    monkeypatch.setenv("MLX_ERGO_CLUSTER_MODEL", "Ergo")
    monkeypatch.setattr(ergo_batch, "__file__", str(tmp_path / "ergo_batch.py"))
    with backend.batch_mode("different"):
        assert not ergo_batch.active()
    with backend.batch_mode("Ergo"):
        with backend.batch_mode("Ergo"):
            assert ergo_batch.active()
            assert backend._ergo_batch_client.get()
        assert ergo_batch.active()
        assert backend._ergo_batch_client.get()
    assert not ergo_batch.active()
    assert not backend._ergo_batch_client.get()


def test_suite_uses_the_shared_server_for_standard_local_models(monkeypatch):
    endpoint = "http://127.0.0.1:8000"
    monkeypatch.setenv("OMLX_SERVER_URL", endpoint)
    monkeypatch.setattr(backend, "ensure_omlx_server", lambda *, model: endpoint)
    info = asyncio.run(suite.resolve("mlx", "/example/MLX_Models/Qwen4-35B-A3B-BF16-MLX"))
    assert info.model == "Qwen4-35B-A3B-BF16-MLX"
    assert info.endpoint == endpoint
    assert backend.p800_batch_parallelism(info.model, info.endpoint) == 6


def test_ergo_served_path_and_aborted_batch(tmp_path, monkeypatch):
    from scripts.two_mac_ergo import ergo_batch
    endpoint = "http://127.0.0.1:8083"
    monkeypatch.setenv("MLX_ERGO_CLUSTER_URL", endpoint)
    monkeypatch.setenv("MLX_ERGO_CLUSTER_CHECKPOINT", "/weights/Ergo")
    monkeypatch.setenv("MLX_ERGO_CLUSTER_STARTUP_LOG", str(tmp_path / "cluster.log"))
    monkeypatch.setattr(ergo_batch, "__file__", str(tmp_path / "ergo_batch.py"))
    assert backend.p800_batch_parallelism("/weights/Ergo", endpoint) == 6
    with pytest.raises(InterruptedError):
        with backend.batch_mode("/weights/Ergo", endpoint + "/"):
            assert ergo_batch.active()
            raise InterruptedError()
    assert not ergo_batch.active()
    assert not backend._ergo_batch_client.get()


@pytest.mark.parametrize("prefix", ["MLX_CLUSTER", "MLX_ERGO_CLUSTER"])
def test_batch_and_editor_choose_the_same_distributed_model(monkeypatch, prefix):
    from eval import p800_catalog as catalog
    from io import StringIO
    endpoint = "http://127.0.0.1:8701"
    monkeypatch.setenv(prefix + "_URL", endpoint)
    monkeypatch.setenv(prefix + "_MODEL", "Pair")
    monkeypatch.setenv(prefix + "_CHECKPOINT", "/weights/Pair")
    monkeypatch.setattr(catalog, "urlopen", lambda url: StringIO('{"data":[{"id":"/weights/Pair"}]}'))
    for model in ("Pair", "/weights/Pair", None):
        info = catalog.live_backend(endpoint, model)
        assert (info.name, info.model) == ("mlx", "Pair")
        assert backend.mlx_server_api_model_id(info.model, endpoint) == "default_model"
        assert backend.p800_batch_parallelism(info.model, endpoint) == 6


def test_ergo_full_attention_offsets_release_lazy_history():
    from io import StringIO
    from types import SimpleNamespace
    mx = pytest.importorskip("mlx.core")
    cache = pytest.importorskip("mlx_lm.models.cache")
    from scripts.two_mac_ergo.ergo_batch import flush_offsets

    # One token per row. Ordinary attention consumes keys and values only.
    kv = cache.BatchKVCache([0, 0])
    batch = SimpleNamespace(prompt_cache=[kv], _offset_steps=61)
    x = mx.zeros((2, 1, 1, 1))
    for _ in range(3):
        mx.eval(*kv.update_and_fetch(x, x))
        flush_offsets(batch, mx)
    graph = StringIO()
    mx.export_to_dot(graph, kv.offset)
    assert "Add" not in graph.getvalue()
    assert kv.offset.tolist() == [3, 3]
    assert batch._offset_steps == 0
