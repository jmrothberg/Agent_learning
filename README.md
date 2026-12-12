# Agent_learning

Build HTML and JavaScript games with a local model. One model plans, writes and repairs the game. The harness plays it in a browser and records what happened.

[Play published games](https://jmrothberg.github.io/Agent_learning/games/) · [FPGA compiler handoff](docs/FPGA_COMPILER.md)

## Start

From the project folder on Apple Silicon or Ubuntu, use Python 3.10 or newer. Run `./scripts/setup.sh` once to install dependencies, Chromium and media tools. Setup may download large media models. [Stable Audio](https://huggingface.co/stabilityai/stable-audio-open-1.0) may require a Hugging Face license and token.

Start chat with `.venv/bin/python chat.py`. Use `/list` and `/model N` to select a model for the next game. Check the current and next selections with `/status`.

- **Mac** — Use local MLX or select **DeepSeek-V4.1-Flash-1017-Lossless** for [two Macs over Thunderbolt](scripts/GLM_CLUSTER.md#using-lossless-deepseek-in-chat).
- **Four-GPU Ubuntu** — The [configured workstation](DEV.md) runs Qwen4 through vLLM on GPUs 0–1 and queues media on GPUs 2–3. Inference stays on GPU.

## Make a game

Choose a target and feedback mode before starting a game.

| Choose | Command | What happens |
| --- | --- | --- |
| Browser | `/chrome` | Build a regular browser game. |
| FPGA | `/800png` | Build for the 800×600 P800 desktop in Chrome and the KU5P software model. |
| Wait | `/mode wait` | Pause after each build. Play with `/open`, then describe what to change or press Enter. |
| Auto | `/mode auto` | Continue checks and repairs automatically. You can still give feedback. |

Use `/games` to list the [catalog briefs](memory/prompt_library.jsonl). Load one with `/games N`, edit it if needed and press Enter. For your own game, type `/new` followed by the idea and controls. Use `/help commands` for the full command list.

**P800 batches** run in the background. Use `/batch 4 9 21` for selected briefs, `/batch missing` or `/batch all`. For original games, separate briefs with `|` after `/batch new`. Check `/batch status`. In Wait mode, use `/batch feedback N <note>` or `/batch accept N`.

## Play and share

Find builds under `games/`. Keep the media beside a browser game's `*.best.html`. Open `*.p800.html` in Chrome for a standalone P800 preview.

A P800 release must run in the KU5P software model and start in the Chrome desktop emulator on the same revision. Control and artwork findings are separate. For the board, transfer the verified uppercase `.HTML`, matching `.ARTX` if present and referenced `.WAV` files together. See [P800 storage and transfer](p800_runtime/README.md) and [publishing](scripts/README.md#publish-games).

## Update

Run `git pull --ff-only origin main` and restart chat. Rerun setup if dependencies changed. Local games, weights and credentials stay on each machine. To update the separate FPGA compiler, follow the [handoff](docs/FPGA_COMPILER.md).

[Development guide](DEV.md) · [Tests](TEST.md)
