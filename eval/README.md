# Evaluation runs

Batch runners, comparison tools, and scenarios for evaluating game builds. See [Operations](OPERATIONS.md) before starting a batch.

From the repo root, run `.venv/bin/python eval/eval_arcade_contracts.py barrels path/to/game.html` to follow the same barrel through a fall and landing in Chromium. Use `maze` to check the board and the four ghosts' starting tiles, or `first-person` to check movement, strafing, and turning with real keyboard input. These checks run independently of the probes the model wrote.

For P800 batches, see the [chat commands](../README.md#build-several-games-in-one-chat). The entry points are `p800_batch_chat.py` and `p800_catalog.py`.

## Two-Mac GLM correction benchmark

From the repo on the primary Mac:

```sh
.venv/bin/python eval/eval_seed_edits.py --model GLM-5.3-MLX-8bit --verified-correction --max-iters 1
```

This uses the same configured MLX backend and edit loop as chat. Chromium places
towers, checks the price and rendered size, and starts a wave to catch
regressions. Each run writes a fresh copy and trace under `games/eval_seed_edits/`.
It reports time to first token, generation time, token counts, and browser time.
For a speed comparison, use `--repeat 3` on each setup with the same model and
iteration limit. Compare time and passing checks together.

The two-Mac GLM server keeps up to four prompt-cache entries on each Mac. The benchmark
reports reused prompt tokens when the server exposes them. Use the existing
measurements for known improvements. Repeat the benchmark only when comparing
a change whose effect on this setup is still uncertain.

Use `p800_catalog.py --auto-finish --storage-ready --games-dir READY` with your batch options to put passing KU5P packages directly under `READY`. Each game folder contains the files to copy together. The batch keeps previews, warnings, and working files in its games/p800/source directory.
