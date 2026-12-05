# Coding Box

**[Play the games on GitHub Pages](https://jmrothberg.github.io/Agent_learning/games/)** · 65 games in the current catalog, plus earlier builds and curated examples.

Coding Box builds and revises playable HTML games from plain-English requests. The selected model writes the game. The harness runs it in Chromium, checks what happens during play, and saves the best build it accepts. Use local MLX or Ollama models, or a configured cloud backend.

## Run it

```sh
./scripts/setup.sh
.venv/bin/python chat.py
```

Run setup once to install the Python environment and Chromium. In chat, use `/list` and `/model` to select a model, then describe a game or pick a saved brief with `/games`. Use `/wait on` to review each pass or `/wait off` to keep the session moving automatically.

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
3. The playable `.p800.html` preview opens after the game compiles and starts. Use `/open` to reopen it. For the physical board, copy the contents of the game’s `for_storage/` folder into the FPGA project’s top-level `storage/`.

For the test command and game-writing guide, see the [P800 runtime README](p800_runtime/README.md).

## Two-Mac models

Choose **GLM-5.3-MLX-8bit** or **DeepSeek-V4.1-Flash-1017-Lossless** from the same picker. The main Mac runs chat and Chromium and starts the worker over SSH. Both Macs calculate each response together over Thunderbolt RDMA, using the weights already on each Mac. The first request can take longer while they load. GLM uses two direct links. Lossless DeepSeek uses one for inference. Local single-Mac models use the same picker.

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
