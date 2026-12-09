# Agent_learning · Coding Box

Describe a game or choose a saved brief. The selected model writes and revises the game. The harness checks it in Chromium and saves accepted builds. Choose a browser game or an **800 × 600 KU5P game** with a standalone Chrome preview.

[Play the catalog](https://jmrothberg.github.io/Agent_learning/games/) · [KU5P games and disk](https://jmrothberg.github.io/Agent_learning/800png/) · [Browser games](https://jmrothberg.github.io/Agent_learning/regular/)

## Start on Mac or Ubuntu

Run `./scripts/setup.sh` once. Start each session from the project folder with `.venv/bin/python chat.py`. Use `/list` to see available models and `/model` to choose **MLX on Mac** or **vLLM on Ubuntu**.

1. Select `/800png` for KU5P or `/media on` for browser games.
2. Enter `/games` to choose a saved brief or `/new <description>` to start your own.
3. Use `/open` to play the current build.

## When to give feedback

On both systems, the harness checks inline JavaScript in regular browser games before running gameplay probes. If parsing fails, it skips the probes and sends the syntax error back to the model. **Up to two syntax repairs per build loop run automatically, even in WAIT mode. No Enter needed.** If the error persists, the draft remains unaccepted. The `/800png` workflow has its own checks.

- **`/mode wait`** — When chat pauses for feedback, play the build and describe what happened, or press Enter to continue without adding feedback.
- **`/mode auto`** — The harness replays controls and gives the model one automatic gameplay repair. Syntax repairs are separate.

## Open your games

Open the local `games/` folder. **Double-click a `.p800.html` file to play in Chrome.** Each preview contains its own player and art. The matching folder holds the KU5P files and original numbered PNG sheets. For example, open `games/doom.p800.html` for Chrome or `games/doom/` for the board.

To copy a game to the FPGA project, drag its uppercase `.HTML`, `.ARTX` (when present), and referenced `.WAV` files together into `storage/`. To send it to the microSD using the host GUI, press **F8**, choose **KU5P microSD over FT2232 JTAG → Host file**, and select the uppercase `.HTML` from the game folder. An empty game folder means the generator has yet to produce a board package.

For regular browser games, open the accepted `*.best.html` with its media alongside it. A failed P800 preview is for diagnosis only and cannot be published as a playable build.

## What /800png handles

The [bundled runtime](p800_runtime/README.md) includes the compiler, hardware model, Toolbox and player. Both platforms can build and preview games without a separate FPGA checkout.

Keep the [game brief](memory/prompt_library.jsonl) focused on gameplay, controls and visuals. The harness adds the platform rules, the live state needed for checks, and the art supplied for the build. The compiler handles large grids, fixed-layout records and extra arguments on direct calls. The exporter wraps About text and supports 16 MiB of artwork with the [matching KU5P bitstream and disk](https://github.com/jmrothberg/JMR-JS-CSS-FPGA-COMPUTER/tree/main/build).

## Build several games in one chat

Choose `/800png` and `/mode wait`. Separate original prompts with `|` on one line.

```text
/batch new Race on ice with drifting turns | Rescue divers before their air runs out
/batch status
```

Open the previews in `games/`. When a game is waiting, use `/batch feedback 2 Make the air gauge easier to see` or `/batch accept 1`. Original games are numbered from 1 in prompt order. For unattended builds choose `/mode auto` before starting. See `/help batch`.

On the four-GPU Ada workstation, selecting Qwen4 starts one continuously batched vLLM server on GPUs 0–1. Artwork prefers GPU 2 and switches to GPU 3 when needed. Media jobs queue separately from Qwen. Artwork and Wan video run entirely on GPUs, with no CPU offload. Artwork waits up to five minutes per retry for 28 GiB free on GPU 2 or 3 and retries missing files up to twice. Visual feedback sends the two most recent images per vLLM request. Linux reads `VIDEO_CUDA_DEVICE` and `VIDEO_MODEL` from the local `.env`. The Wan model lives under `Video_Models` on the data drive. The context window is 382,976 tokens per request, including input, reasoning and output. With this model, `/batch missing` and `/batch all` run up to eight games together by default. Use `/batch status` to follow progress.

Start `.venv/bin/python chat.py` here, enter `/png800`, then `/games` to see the game numbers. Enter `/batch 4 9 21` to build Pac-Man, Tetris, and Doom together on the selected local model server. Use `/batch missing --parallel 4` to build titles that still need FPGA files, or `/batch all --parallel 6` for every title. Check progress with `/batch status`.

The batch uses the current WAIT or AUTO setting. Use `/batch feedback 4 The ghosts stop moving after I lose a life` to send a player observation, or `/batch accept 4` when you are done. Batches keep running when you close chat.

## Publish games and the FPGA disk

Keep each verified game in its own folder under [goodgame/800png](goodgame/800png/) for KU5P or [goodgame/regular](goodgame/regular/) for browser games. Commit and push those files to `main`.

In `chat.py`, type `/publish` for both libraries, `/publish 800png` for the native library and disk, or `/publish regular` for browser games. Run the equivalent shell command from the repository root.

```sh
.venv/bin/python scripts/stage_p800_catalog.py --publish
```

Add `--kind 800png` or `--kind regular` to publish one folder. The /800png library includes per-game storage ZIPs and the full FPGA disk. [Package layout and local preview](scripts/README.md#publish-games)

## Update a Mac or Ubuntu checkout

Run `git pull --ff-only origin main` from the existing Agent_learning folder on each computer. Restart `chat.py` to load the updated harness. Both systems use the same source and bundled P800 runtime. Generated games and build history stay on the computer that created them. After a dependency change, run `.venv/bin/python -m pip install -r requirements.txt`.

## Build targets

| Command | Output |
| --- | --- |
| `/media on` | Browser game with any generated media beside it |
| `/640` | Single 640×480 HTML file for JMR V1 |
| `/640png` | JMR V1 HTML file with numbered `STEM-N.png` sprite sheets |
| `/800png` or `/png800` | KU5P 800×600 preview and microSD game files |

Choose the target before starting a game. For the two JMR V1 targets, use `/help 640` and verify the build on the JMR V1.

For 3D browser games, keep the texture and model pack with the HTML and other media. It lets the browser read the game's art and animated models when you double-click the HTML. The harness uses normal browser file security to check that the world loads.

## Models and development

See the [two-Mac setup](scripts/GLM_CLUSTER.md), [platform guidance](memory/README.md), [development guide](DEV.md) and [testing guide](TEST.md). In chat, use `/help commands` for the full reference.
