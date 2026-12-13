# Agent_learning

Build HTML and JavaScript games with a local model. One model plans, writes and repairs the game. The harness plays it in a browser and records what happened.

[Play published games](https://jmrothberg.github.io/Agent_learning/games/) · [FPGA compiler handoff](docs/FPGA_COMPILER.md)

## Choose a workflow

| What you want | Where to start |
|---|---|
| A guided game build with browser or P800 checks | Double-click **Start Agent.command** on a configured Mac, or run `.venv/bin/python chat.py`. |
| A general coding session with local media and 3D tools | Install the optional [Local MCP Tools](https://github.com/jmrothberg/local_MCP_tools) integration, then double-click **Start OpenCode.command**. |
| Continue work after an interruption | See [Recover saved work](#recover-saved-work) before starting another session. |

The local coding agent authors the game. The harness coordinates tools, checks the result and records evidence. In the OpenCode workflow, new projects start with build tooling and empty source folders.

## Start

From the project folder on Apple Silicon or Ubuntu, use Python 3.10 or newer. Run `./scripts/setup.sh` once to install dependencies, Chromium and media tools. Setup may download large media models. [Stable Audio](https://huggingface.co/stabilityai/stable-audio-open-1.0) may require a Hugging Face license and token.

Start chat with `.venv/bin/python chat.py`. Use `/list` and `/model N` to select a model for the next game. Check the current and next selections with `/status`.

- **Mac** — Use local MLX or select **DeepSeek-V4.1-Flash-1017-Lossless** for [two Macs over Thunderbolt](scripts/GLM_CLUSTER.md#using-lossless-deepseek-in-chat).
- **Four-GPU Ubuntu** — The [configured workstation](DEV.md) runs Qwen4 through vLLM on GPUs 0–1 and queues media on GPUs 2–3. Inference stays on GPU.

## Optional Mac integration

With access to the private toolkit repository, install it alongside `~/Agent_learning`. Configure the [two-Mac model endpoint](scripts/GLM_CLUSTER.md) separately for OpenCode inference.

```sh
git clone https://github.com/jmrothberg/local_MCP_tools.git ~/local_MCP_tools
cd ~/local_MCP_tools
./setup.sh --agent
```

**Agent_learning** requests a game-specific checklist during Chrome and P800 planning. It keeps the native media pipeline, controls, review loop and release checks. If the local planning service is missing or times out, ordinary planning continues. Set `STUDIO_PLANNING=0` to disable this request. Use `/tools` for the catalog or `/tools local_status` for detected backends. Manual tool outputs go to `~/local_MCP_tools/workspace`.

**OpenCode** receives the tool catalog and game workflow at startup. Describe the experience you want without naming individual tools. The launcher automatically approves shell commands and edits, so use trusted projects. The Mac media queue coordinates toolkit renders with native game generation.

## Recover saved work

### Agent_learning

- In a finished session with a usable file, enter `/retry` followed by the remaining task. Without a working file this can restart planning.
- After reopening chat, use `/seed /path/to/saved.html` and describe the change. This continues from saved HTML without restoring the full conversation.
- Use `/help revert` before rolling back. A rollback changes the game on disk. Keep the associated media folders with the HTML.

Game files are saved through temporary files and then replaced atomically. Restart attempts use separate snapshot folders. Snapshots record revisions and do not establish a passing result. On the DeepSeek cluster, a reasoning-only length stop can retry once with direct output when retry capacity remains.

### OpenCode

Use `~/local.py --progress` in a second terminal. When the original session is idle, use `/sessions` inside OpenCode. To reload launcher updates, exit the idle client, return to the original working directory and run the following with your session ID and project folder.

```sh
~/local.py --sessions
~/local.py --session SESSION_ID --backup-project "/path/to/game" --thinking off
```

The launcher copies the project and exports the chat before reopening. [Full recovery guide](https://github.com/jmrothberg/local_MCP_tools/blob/main/docs/RECOVERY.md)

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

### JavaScript on the KU5P

For `/800png`, use one 800 × 600 canvas with play in rows 22–599. The matching Rev C bitstream `0365efa5…` runs ordinary game scripts with native trigonometry, `Math.hypot`, `Math.pow`, Number checks, exceptions and all eight typed arrays. Use a reusable `new Float32Array(800)` depth buffer or a `new Uint8Array(128 * 128)` map. Wider records and larger preallocated arrays use HyperRAM. Keep the requested map size and gameplay.

The [P800 language guide](p800_runtime/P800.md#javascript-by-script-block) lists supported operations by script type. Use optional versioned logic for destructuring, spread, `Set` and collection methods. The [compiler guide](docs/FPGA_COMPILER.md) distinguishes source accepted by Agent_learning from source accepted by Finder on the board.

A P800 release must run in the KU5P software model and start in the Chrome desktop emulator on the same revision. Control and artwork findings are separate. For the board, transfer the verified uppercase `.HTML`, matching `.ARTX` if present and referenced `.WAV` files together. See [P800 storage and transfer](p800_runtime/README.md) and [publishing](scripts/README.md#publish-games).

## Project map

| Find | Where |
|---|---|
| Playable builds and assets | [games](games/) |
| Previous versions and reports | [build-history](build-history/) |
| Playbook and active prompt library | [memory](memory/) and [prompt_library.jsonl](memory/prompt_library.jsonl) |
| Setup and developer references | [guides](guides/) |
| Source, scripts, tests and training | [harness](harness/) |
| OpenCode projects | `~/local_MCP_tools/workspace` |

Finder shortcuts, hidden-file flags, archived reviews and backups are local to the machine. A fresh checkout can look different. The Python entry points stay at the repository root.

## Update

Run `git pull --ff-only origin main` and restart chat. Rerun setup if dependencies changed. Local games, weights and credentials stay on each machine. To update the separate FPGA compiler, follow the [handoff](docs/FPGA_COMPILER.md).

[Development guide](DEV.md) · [Tests](TEST.md)
