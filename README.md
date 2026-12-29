# Agent_learning

Build browser and P800 games with local AI on Mac or Ubuntu. Describe a game or attach your design. The agent writes the code, generates art and sound, tests the build and uses the results to fix problems.

[**Play games**](https://jmrothberg.github.io/Agent_learning/games/) · [Game prompts](memory/prompt_library.jsonl) · [User guide](docs/USER_GUIDE.md) · [Local MCP Tools](https://github.com/jmrothberg/local_MCP_tools)

## JMR's colossal cave

[**Play JMR's colossal cave**](https://jmrothberg.github.io/Agent_learning/regular/jmrs-colossal-cave/) · [Game guide](https://github.com/jmrothberg/Agent_learning/tree/main/games/regular/JMR%27s%20colossal%20cave) · [Upgrade the LLM](https://github.com/jmrothberg/Agent_learning/tree/main/games/regular/JMR%27s%20colossal%20cave#upgrade-the-llm) · [Share on X](https://twitter.com/intent/tweet?text=Play%20JMR%E2%80%99s%20colossal%20cave.%20Explore%20the%20original%20Colossal%20Cave%20Adventure%20in%203D%20and%20talk%20to%20characters%20who%20remember%20you.&url=https%3A%2F%2Fjmrothberg.github.io%2FAgent_learning%2Fregular%2Fjmrs-colossal-cave%2F) · [Share on LinkedIn](https://www.linkedin.com/sharing/share-offsite/?url=https%3A%2F%2Fjmrothberg.github.io%2FAgent_learning%2Fregular%2Fjmrs-colossal-cave%2F)

Play the 430-point **Colossal Cave Adventure** in first-person 3D. Speak or type commands, talk to characters who remember you and watch the illustrated map fill in. Press **M** for the map or **H** for hints and directions.

## Install

From `~/Agent_learning`, run **`./setup.sh`** to install or reconnect the shared tools. For a fresh machine, check the [prerequisites](https://github.com/jmrothberg/local_MCP_tools#install), then run

```sh
git clone https://github.com/jmrothberg/Agent_learning.git ~/Agent_learning
cd ~/Agent_learning
./setup.sh
```

Setup prepares the Python environment, Chromium and local tools. Downloads can total tens of GB. Install your [coding model](https://github.com/jmrothberg/local_MCP_tools/blob/main/LOCAL_CODEX.md) separately. [Two Mac Studios](scripts/GLM_CLUSTER.md) · [Ubuntu GPU setup](docs/DEV.md)

## Make a game

Open **Start Agent.command** on Mac or run `.venv/bin/python chat.py` from this folder.

1. Choose a model with `/models` and a target with `/chrome` or `/800png`.
2. Drag in any documents or paste their paths. Press Enter and check `/docs`.
3. Use `/mode wait` for hands-on review or `/mode auto` for automatic checks.
4. Pick a brief with `/games` or describe your own with `/new`. Play with `/open` and give feedback in chat.

When you switch models, chat waits for the current request to finish and
releases the previous idle local model where supported. Models shared with
another slot stay loaded. Chat leaves remote and unmanaged servers running.

New Chrome projects go straight to code and browser checks on every model.
Use `/plan on` before starting a project to add a separate planning turn. Type `/mend` once to let a local model repair its first version by itself.
Use `/plan` to see the current setting and `/plan off` to restore direct builds.
The setting lasts until you change it or exit chat. It leaves an active project alone.
For a single CLI run, use `coder.py --plan`. Python callers can pass
`plan_first=True` to `GameAgent`. P800 has its own controls and artwork preparation.

**Play Games.command** opens your local [browser games](games/regular/) and [P800 previews](games/p800/). Choose **Edit in Agent_learning** to continue a project.

### Browser LLM games

Ask for “a local in-browser LLM to interpret commands and talk to characters, with regular controls available.” The coding model builds the game. LFM3 runs in the player’s browser. [Setup and testing](docs/USER_GUIDE.md#browser-llm-games)

### Build several games in one chat

Use `/batch` to compare builds or test a model. For P800, `/batch 4 9 21` selects three briefs. [Batch controls](docs/USER_GUIDE.md#test-a-model-on-multiple-games)

### Recover saved work

Choose the same target and type `/resume` for the latest checkpoint. Use `/progress list` to find another session or `/recover` to export the latest complete HTML response. [Recovery details](docs/USER_GUIDE.md#recover-saved-work)

## How the four harnesses choose tools

| Open from Agent_learning | How it uses this computer |
| --- | --- |
| **Start Agent.command** | Plans, builds, tests and repairs games with native and shared tools. |
| **Start OpenCode.command** | Uses the shared game catalog and Studio tools. The launcher automatically approves shell commands and file edits. |
| **Local Codex.command** | Starts Codex CLI with the configured model. Use **Choose Codex Model.command** to switch. |
| **DeepSeek.command** | Opens the harness with the configured local model or server. |

Each client uses this machine’s `~/local_MCP_tools` for available media, browser and web tools. Projects live under `~/Agent_learning/games`. [Compare tools and web access](docs/USER_GUIDE.md#how-the-four-harnesses-choose-tools)

[Harness](harness/) · [Memory](memory/) · [Scripts](scripts/) · [Tests](tests/) · [Evaluation](eval/) · [Project guides](docs/)
