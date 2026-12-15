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

## Game room test suites

Choose **New test suite** in Game room, select a model and a target, then click **Start suite**. Each dated room includes `suite.json` for the model and settings, `catalog.json` for the frozen selection, and `source/` for per-game logs and results. The runner continues when the picker closes. Compare the same game numbers across rooms using the Brief and Log links.

Regular HTML uses GameAgent with headless browser checks and autonomous playtesting. The 800png runner uses the KU5P software model and desktop emulator, then follows up on observed input and display issues. Missing checks remain unconfirmed. The checks do not replace a human playtest.

## Reviewing 800png builds

Use `p800_catalog.py --review-all --max-iters 4` to pause after each build, including a rejected startup. That allows the initial build and three revisions. Use a separate project folder for `--games-dir` and its `source` subfolder for `--output`. Each case stores its request, events, source and checks. The event log records a hash of the exact brief in each outgoing planning and build request.
The two-Mac Ergo server decodes up to six games and one edit together. It processes incoming prompts one at a time. After the last batch closes, new standalone requests use DSpark. Art generation and board checks can overlap with generation. Batch repairs use direct output by default. The project page shows queue status, elapsed generation time and character counts without saving reasoning.

Read the actual screen and checks before replying. Use `reply.txt` in the case folder for a short player observation or an empty file to continue. Retest the same inputs. The normal KU5P and Chrome checks still govern publication.

Open the Ergo 800png section of Game room for the current local project. Its `catalog.json` lists the prompt numbers, batch assignments and original brief hashes. `p800_project.py` renders the project index from those entries, the case logs and the local playtest notes. The optional `--watch` flag refreshes the index during a run.

Choose **Edit in Agent_learning** on a finished entry and describe the change. A passing build replaces that entry in the Ergo room. If the batch left only a draft, you can edit it there too. The Play link appears once it passes.
