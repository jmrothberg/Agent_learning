# Agent_learning

Describe a game in plain English. A local AI on your Mac or Ubuntu machine writes it, draws the art, makes the sound, plays it in a browser and repairs what it finds.

[**Play games**](https://jmrothberg.github.io/Agent_learning/games/) · [**Play JMR's colossal cave**](https://jmrothberg.github.io/Agent_learning/regular/jmrs-colossal-cave/) · [User guide](docs/USER_GUIDE.md) · [Local MCP Tools](https://github.com/jmrothberg/local_MCP_tools)

## Install

```sh
git clone https://github.com/jmrothberg/Agent_learning.git ~/Agent_learning
cd ~/Agent_learning
./setup.sh
```

This prepares Python, Chromium and the shared tools. Downloads can reach tens of GB. Run it again at any time to reconnect the tools. Then install a [coding model](https://github.com/jmrothberg/local_MCP_tools/blob/main/LOCAL_CODEX.md). A fresh machine may need the [prerequisites](https://github.com/jmrothberg/local_MCP_tools#install) first.

Special setups: [two Mac Studios](scripts/GLM_CLUSTER.md) · [four-GPU Ubuntu workstation](docs/DEV.md#qwen4-on-the-four-card-ada-workstation)

## Make a game

Double-click **Start Agent.command** on a Mac, or run `.venv/bin/python chat.py`. Everything else is typed in the chat.

| Type | What it does |
|---|---|
| `/models` | Choose the model |
| `/chrome` or `/800png` | Build for the browser or for the P800 board |
| `/games` or `/new <your idea>` | Start from a saved brief or from your own words |
| `/open` | Play it. Then type what you want changed |
| `/mode wait` or `/mode auto` | Review each version yourself, or let it check and repair alone |
| `/mend` | Let a local model repair its first version before you see it. Type it once |
| `/resume` | Continue saved work |
| `/help` | Everything else |

Drag documents into the chat to build from them. The [user guide](docs/USER_GUIDE.md) covers [several games at once](docs/USER_GUIDE.md#test-a-model-on-multiple-games), [games with their own AI](docs/USER_GUIDE.md#browser-llm-games) and [recovering work](docs/USER_GUIDE.md#recover-saved-work).

## What to double-click

| File | Opens |
|---|---|
| **Start Agent.command** | The game-building chat |
| **Play Games.command** | Your game library, with Play and Edit |
| **Overnight.command** | A batch of games that runs by itself |
| **Start OpenCode.command** | OpenCode with the same tools. It approves commands and edits by itself |
| **Local Codex.command** | Codex with a local model. **Choose Codex Model.command** switches it |
| **DeepSeek.command** | The DeepSeek web app with your local model |

[How these four assistants differ](docs/USER_GUIDE.md#how-the-four-harnesses-choose-tools)

## Folders

| Folder | What is in it |
|---|---|
| [games](games/) | Finished games, and your own builds, which stay on your machine |
| [harness](harness/) | The program: writes, tests and repairs games |
| [memory](memory/) | What it knows: game briefs, tested building blocks, lessons |
| [docs](docs/) | Guides |
| [scripts](scripts/) | Setup, media tools and publishing |
| [eval](eval/) | Runs many games and compares the results |
| [tests](tests/) | Automatic checks of the program |
| [training](training/) | Optional training of small models |
| [p800_runtime](p800_runtime/) | Compiler and emulator for the P800 board |
| [game-helpers](game-helpers/) | Three.js, copied into 3D games |
| [references](references/) | Open Adventure data for the cave game |

`chat.py` is the chat and `coder.py` builds one game without it. AI assistants working on this project start with [AGENTS.md](AGENTS.md).
