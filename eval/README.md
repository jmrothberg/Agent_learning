# Runs of many games

Start with **Overnight.command**, or **Play Games.command → New test suite**. [OPERATIONS.md](OPERATIONS.md) has every command and how to read the results.

| Job | Files |
|---|---|
| Overnight, one game after another | `overnight.sh`, `tune_serial_loop.py`, `tune_overnight_monitor.py`, `tune_inter_game_ready.py`, `inter_game_sync.py` |
| Test suite from the game library | `suite_picker.py`, `game_suite.py` |
| P800 batches | `p800_catalog.py`, `p800_batch_chat.py`, `p800_player_batch.py`, `p800_project.py`, `p800_project.html` |
| Several games at once | `batch_parallel.py`, [PARALLEL_MLX_TESTING.md](PARALLEL_MLX_TESTING.md) |
| Compare runs | `compare_runs.py`, `paired_play.py` (a vision model plays finished builds with real keys) |
| Check one ability | `eval_prompts_plan.py` (plans), `eval_seed_edits.py` (edits), `eval_arcade_contracts.py` (barrels, mazes, first person), `eval_vlm_facing_fix.py` with `vlm_facing_sanity.py` (vision) |
| Cases for these checks | `*.jsonl`, [fixtures](fixtures/) |
