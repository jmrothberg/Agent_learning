# Coding Box

**[Play the games on GitHub Pages](https://jmrothberg.github.io/Agent_learning/games/)** · 65 games in the current catalog, plus earlier builds and curated examples.

**[Play the /800png library or download the FPGA disk](https://jmrothberg.github.io/Agent_learning/800png/)** · **[Regular game library](https://jmrothberg.github.io/Agent_learning/regular/)**

Coding Box builds and revises playable HTML games from plain-English requests. The selected model writes the game. The harness runs it in Chromium, checks what happens during play, and saves the best build it accepts. Use local MLX or Ollama models, or a configured cloud backend.

## Publish games and the FPGA disk

Keep each verified game in its own folder under [goodgame/800png](goodgame/800png/) for KU5P or [goodgame/regular](goodgame/regular/) for browser games. Commit and push those files to `main`.

In `chat.py`, type `/publish` for both libraries, `/publish 800png` for the native library and disk, or `/publish regular` for browser games. Run the equivalent shell command from the repository root.

```sh
.venv/bin/python scripts/stage_p800_catalog.py --publish
```

Add `--kind 800png` or `--kind regular` to publish one folder. The /800png library includes per-game storage ZIPs and the full FPGA disk. [Package layout and local preview](scripts/README.md#publish-games)

## Update a Mac or Linux checkout

Run `git pull --ff-only origin main` from the existing Agent_learning folder on each computer. Both systems use the same source and bundled P800 runtime. Generated games and build history stay on the computer that created them. After a dependency change, run `.venv/bin/python -m pip install -r requirements.txt`.

## Open your games

Open the local `games/` folder. **Double-click a `.p800.html` file to play in Chrome.** Each preview contains its own player and art. The matching folder holds the KU5P files and original numbered PNG sheets. For example, open `games/doom.p800.html` for Chrome or `games/doom/` for the board.

To copy a game to the FPGA project, drag its uppercase `.HTML`, `.ARTX` (when present), and referenced `.WAV` files together into `storage/`. To send it to the microSD using the host GUI, press **F8**, choose **KU5P microSD over FT2232 JTAG → Host file**, and select the uppercase `.HTML` from the game folder. An empty game folder means the generator has yet to produce a board package.

## Build several games in one chat

Start `.venv/bin/python chat.py` here, enter `/png800`, then `/games` to see the game numbers. Enter `/batch 4 9 21` to build Pac-Man, Tetris, and Doom together on the same local vLLM server. Use `/batch missing --parallel 4` to build titles that still need FPGA files, or `/batch all --parallel 6` for every title. Check progress with `/batch status`.

Add `--wait` to review each game yourself. Use `/batch feedback 4 The ghosts stop moving after I lose a life` to send a player observation, or `/batch accept 4` when you are done. Batches keep running when you close chat.

## Run it

```sh
./scripts/setup.sh
.venv/bin/python chat.py
```

Run setup once to install the Python environment and Chromium. In chat, use `/list` and `/model` to select a model, then describe a game or pick a saved brief with `/games`. Use `/wait on` to review each pass or `/wait off` to keep the session moving automatically.

Regular browser builds and `/800png` share one [gameplay brief per catalog entry](memory/prompt_library.jsonl). Edit the controls, rules, level layout and visual cues once in `prompt`. The harness adds the [platform instructions](memory/README.md) for the selected target.

## How a build gets accepted

1. The model plans the game, requests any art or sound it needs, and writes the HTML. Shared libraries supply reusable patterns for controls, mechanics, art, and playtests.
2. The harness opens the build in Chromium, exercises controls, and records runtime errors, gameplay checks, and screenshots. With a vision-capable model, `/vlm-critique on` adds a review of what players can see during play.
3. Describe a correction as a player would. Say what you tried, what happened, and what you expected. The coding model makes the change and the harness runs the checks again.

One model plans, builds, and revises the game. `/wait on` is the default and pauses after each pass. `/wait off` keeps the same workflow moving. Your choice carries across model changes and new games.

Chromium checks and before-and-after screenshots are on by default. Unattended runs can use a local vision-capable coding model or an assigned visual reviewer automatically. In WAIT, use `/look` for one review or `/vlm-critique on` for review after each pass. Source review is off by default. Type `/help roles` for optional model assignments or `/help commands` for the full reference.

In unattended CLI runs, a failed or broken gameplay check blocks acceptance. The model can correct that check while preserving the game, then Chromium runs the full suite again.

Open the accepted `*.best.html` copy in the game’s local `games/` folder and keep its media alongside it. A candidate HTML can exist before the harness accepts it. Logs, screenshots, and traces stay with the build for debugging. Run `.venv/bin/python scripts/build_game_index.py` to refresh the searchable local launcher at `games/index.html`. See [AGENTS.md](AGENTS.md) for the rules on shipping, plain-English feedback, and reusable code examples.

## Build targets

| Command | Output |
| --- | --- |
| `/media on` | Browser game with any generated media beside it |
| `/640` | Single 640×480 HTML file for JMR V1 |
| `/640png` | JMR V1 HTML file with numbered `STEM-N.png` sprite sheets |
| `/800png` or `/png800` | KU5P 800×600 preview and microSD game files |

Choose the target before starting a game. For the two JMR V1 targets, use `/help 640` and verify the build on the JMR V1.

For 3D browser games, keep the texture and model pack with the HTML and other media. It lets the browser read the game's art and animated models when you double-click the HTML. The harness uses normal browser file security to check that the world loads.

## P800 games on macOS and Linux

Agent_learning includes the KU5P compiler, hardware model, resident Toolbox and browser player in `p800_runtime/`. You can build and play an 800×600 game on your Mac using this repository alone.

1. From the repository root, run `./scripts/setup.sh` on a fresh install. If Agent_learning is already set up, update the dependencies with `.venv/bin/python -m pip install -r requirements.txt`.
2. Start `.venv/bin/python chat.py`, enter `/800png` (or `/png800`), then enter `/new <game description>`.
3. The playable `.p800.html` preview opens after the game compiles and starts. Use `/open` to reopen it. Find the corresponding board files under `games/<title>/`.

If KU5P validation fails and the browser player can be packaged, the build log links a `*-failed.p800.html` file in build history. Open it with `/open` or double-click it in Chrome. The preview shows the failure, and the build stays failed for board export and publishing.

Use the [matching KU5P bitstream and disk](https://github.com/jmrothberg/JMR-JS-CSS-FPGA-COMPUTER/tree/main/build) together. The bundled Mac and Linux runtime supports 2,048 names and reuses temporary text in direct score and timer draws. `/800png` provides a starter and a relevant example on the first build. Capacity advice appears only when a build hits a limit.

For the test command and game-writing guide, see the [P800 runtime README](p800_runtime/README.md).

## Two-Mac models

Choose **GLM-5.3-MLX-8bit** or **DeepSeek-V4.1-Flash-1017-Lossless** from the same picker. The main Mac runs chat and Chromium and starts the worker over SSH. Both Macs calculate each response together over Thunderbolt RDMA, using the weights already on each Mac. The first request can take longer while they load. GLM uses two direct links. Lossless DeepSeek uses one for inference. Local single-Mac models use the same picker.

`/list` marks a running model with `*` and labels the two-Mac entries **Two Macs · Thunderbolt**. A new build with no model selected uses the running two-Mac model if one is available. A model you pick explicitly stays selected across builds.

The [two-Mac guide](scripts/GLM_CLUSTER.md) explains the cable settings, private local configuration, startup, and how to shut it off or reset it.

## Repository map

| Location | Contents |
| --- | --- |
| [chat.py](chat.py), [coder.py](coder.py) | Interactive terminal app and command-line runner |
| [agent.py](agent.py), [backend.py](backend.py), [tools.py](tools.py) | Game-building loop, model routing, and Chromium checks |
| [scripts/](scripts/), [tests/](tests/), [eval/](eval/) | Setup and maintenance, automated checks, and model evaluations |
| [memory/](memory/) | Saved briefs, reusable components, starter templates, and playtest rules |
| [goodgame/](goodgame/), [converted_640/](converted_640/) | Playable samples and examples for JMR V1 |
| [training/](training/) | Optional fine-tuning tools, datasets, and checkpoint guidance |
| [_asset_cache/](_asset_cache/), [_sound_cache/](_sound_cache/) | Reusable images and sounds |
| [traces/](traces/) | Selected debugging logs |

See the [development guide](DEV.md) and [testing guide](TEST.md) for contributor commands.
