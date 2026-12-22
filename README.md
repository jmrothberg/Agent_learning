# Agent_learning

**[▶ Play Colossal Cave Adventure](https://jmrothberg.github.io/Agent_learning/regular/colossal-cave-adventure/)　·　[Share on X](https://twitter.com/intent/tweet?text=Play%20Colossal%20Cave%20Adventure%20in%20your%20browser.%20Agent_learning%20built%20this%20adaptation%20with%20Qwen4%2C%20and%20LFM3%20runs%20in%20the%20browser%20to%20interpret%20your%20commands.&url=https%3A%2F%2Fjmrothberg.github.io%2FAgent_learning%2Fregular%2Fcolossal-cave-adventure%2F)　·　[Share on LinkedIn](https://www.linkedin.com/sharing/share-offsite/?url=https%3A%2F%2Fjmrothberg.github.io%2FAgent_learning%2Fregular%2Fcolossal-cave-adventure%2F)**

Follow the stream, find the keys and bring 100 points of treasure back to the brick building. Use the arrow keys, click objects or type a command like “turn on the lantern.”

For natural-language commands, use Chrome with WebGPU. The first visit downloads the LFM3 model from Hugging Face. It runs in your browser.

[How the game was built and tested](games/regular/colossal-cave-adventure/)

## Use your own documents on Mac or Ubuntu

Drag a document or folder into the Agent_learning input box, or paste its full path. Press **Enter**. When you see the attachment count, type what you want the agent to build. You can also include the path in your request or feedback.

- `Use "/Users/me/Game Notes" to build a puzzle adventure.`
- `Follow /home/me/design.pdf for the rules and keep the existing artwork.`
- Stage documents before `/games` to keep the saved prompt unchanged. Use `/docs` to see filenames and `/docs clear` to remove access. No library edit is needed.

Before planning or coding, the selected planning model reviews all attached text in sections. Each section needs a matching source quote and findings. The harness passes these notes to planning and coding, including repairs. Short sources also travel in full when they fit. Larger files and folders take extra model calls. If a file cannot be read or evidence cannot be verified, the run stops and names the problem. Logs record `document_reviewed` for each reviewed section and `document_review_complete` when all files pass. Quote checks establish source access, not the correctness of every interpretation.

The model can request more by filename, line, search text or offset. Folders include nested text, source, Markdown, CSV, JSON, YAML, text PDFs, Word DOCX, RTF and LibreOffice ODT files. Scanned pages need OCR. Hidden files, symbolic links, common build directories and common secret filenames are skipped. Use a dedicated folder containing only material you intend to share with the selected model. Document text can enter local traces, chat history and model requests, including requests to remote backends.

Files stay in place. Resuming restores local paths on that machine. New sessions start without previous attachments. Clearing access cannot erase prior messages. Existing installations can run `./setup.sh` once to install the document readers.

In Chrome mode, drag in `adventure.yaml` and press Enter, then select `/games 68` and submit the brief. For a game based on the prompt alone, skip the file. The agent can read an attached file in sections through `read_reference`.

## Launchers

Double-click **Start Agent.command** to make a game or **Play Games.command** to browse the local collection. Use the buttons to switch between Regular and P800. Search by title, model or prompt number such as `#12`.

| What you want | Where to go |
|---|---|
| OpenCode or Codex CLI | **Start OpenCode.command** or **Local Codex.command** |
| DeepSeek Harness | Open [DeepSeek.command](DeepSeek.command) with this machine’s Studio coding model. |
| Games with a browser LLM | Add **“Use a local in-browser LLM”** to your [game request](#browser-llm-games). |
| Browser projects | [games/regular](games/regular/) |
| Board builds and previews | [games/p800](games/p800/) |
| Model setup | [Mac Studios](scripts/GLM_CLUSTER.md) · [Setup tools](scripts/) |
| Saved briefs and category advice | [memory](memory/) |
| Agent code and checks | [harness](harness/) · [tests](tests/) · [evaluation](eval/) |
| Maintenance and hardware notes | [docs](docs/) |

Run the launchers from this folder. The tools live in the sibling local_MCP_tools checkout. Both Mac Studios store models in ~/MLX_Models.

## Install or reconnect Local Codex and MCP tools

From either `~/Agent_learning` or `~/local_MCP_tools`, run one command on macOS or Ubuntu.

```sh
./setup.sh
```

**Open Local Codex** to start with the matching configured model or the only available model. For a different one, open **Choose Codex Model.command** in Agent_learning. The shortcut opens Codex CLI in `~/Agent_learning/games`.

Setup clones the missing repository and reuses an existing Agent_learning environment. On a fresh Apple Silicon Mac or Ubuntu x86-64 machine, the full install can download tens of GB. A fresh DGX Spark gets core tools and keeps its native GPU setup separate. Install coding models separately.

[First-time prerequisites](https://github.com/jmrothberg/local_MCP_tools#install) · [Local model setup](https://github.com/jmrothberg/local_MCP_tools/blob/main/LOCAL_CODEX.md)

Build HTML and JavaScript games with a local model. The model plans, writes and repairs each game. Agent_learning runs it, captures what happened and feeds the results back to the model.

[Play games](https://jmrothberg.github.io/Agent_learning/games/) · [Browse the 67 briefs](memory/prompt_library.jsonl) · [Local MCP Tools](https://github.com/jmrothberg/local_MCP_tools)

## Browser LLM games

Ask for a feature such as “Let players talk naturally with the crew using an in-browser LLM. Keep button controls available.” The planner selects [browser AI guidance](memory/browser_ai.json) for regular browser games. The native harness installs a portable `browser_ai/` folder beside the HTML and gives the coding model the API. Ordinary opponents, fixed dialogue, board and simulator targets do not require it.

Run `./setup.sh` as usual. The ~1.73 GiB LFM3 1.7B WebGPU mirror lives in `~/Browser_Models`, separate from MLX. Use `/open` or **Play Games.command** and keep Terminal open. Choose a browser with WebGPU and shader-f16 support. The model runs on the player's machine. Players without that support need the game's regular controls and scripted responses.

For typed controls, ask **“Use a small in-browser LLM to interpret player commands, with buttons for the same actions.”** Any coding model gets the shared input rules. New projects include a command router that resolves exact names and aliases, asks the browser model about other phrasing, and rechecks the game state before applying an action once. Older projects keep their existing modules. The coding model receives compatible guidance for their current API.

When building or resuming a managed AI game, Agent_learning automatically tests real local inference in an isolated browser with external requests blocked. It reports the model source or the actual failure. Gameplay checks separately exercise fallback mode. When the agent pauses for feedback or finishes, its visible browser switches from the offline test page to live play. Use `/open` for a separate live tab during testing. New bundles load from the local mirror on import and show a dismissible error if loading fails. Existing games retain their original UI. To repeat the inference check manually, run `~/local_MCP_tools/studio test_browser_ai project=. real=true` from a prepared game directory. Verify game-specific interactions separately. Publish the whole game folder over HTTPS, including `browser_ai/` and its licenses. On a public site players download the model on first use. [Browser runtime and MCP tools](https://github.com/jmrothberg/local_MCP_tools/blob/main/browser_ai/README.md).

**Kokoro narration on Apple Silicon.** Plain `./setup.sh` installs the English voice dependencies in `~/Agent_learning/.venv`, verifies the local model and tests speech through Studio. It downloads only missing Kokoro files into `Diffusion_Models/audio/Kokoro-82M-bf16` under your home or configured model root. Look for **Kokoro MLX** in `local_status`. No portable mode setting is required. Ubuntu keeps its existing speech tools.

## How the four harnesses choose tools

Open **Start Agent.command**, **Start OpenCode.command**, **Local Codex.command** or **DeepSeek.command** from Agent_learning. Update both checkouts and run `./setup.sh` once per machine. Ask any of these clients to **“Use a local in-browser LLM”**. Studio supplies the same browser tools regardless of which coding model is selected. The player uses LFM3 by default. The Codex column covers Local Codex CLI.



| Task | Agent_learning | OpenCode | Local Codex CLI | DeepSeek Harness |
|---|---|---|---|---|
| Plan a game | Automatic game brief and native planner | Studio game brief | Studio game brief | Same as OpenCode |
| Check this machine | Native model discovery and `/tools local_status` | `local_status` | `local_status` | Same as OpenCode |
| Draw sprites and scenes | Native asset declarations | `render_sprites` or `render_image` | Same as OpenCode | Same as OpenCode |
| Sound effects and music | Native sound declarations | `render_audio` with sfx or music | Same as OpenCode | Same as OpenCode |
| Spoken narration | `render_voice` when available | `render_voice` | `render_voice` | Same as OpenCode |
| Look up current information | Research tools offered on relevant coding turns | `web_search` | `web_search` | Same as OpenCode |
| Find official docs or repositories | `docs_search` and `github_search` | Same | Same | Same as OpenCode |
| Read public sources | `web_fetch` or `web_browser` | Same | Same | Same as OpenCode |
| Retrieve previous lessons | Native project memory | `search_memory` | `search_memory` | Same as OpenCode |
| In-browser language model | Automatic staging and offline checks | Studio browser AI tools | Same as OpenCode | Studio browser AI tools |
| Check play and performance | Native checks plus Studio evidence | `check_game`, `playproof_frames`, `gamelab_profile` | Same as OpenCode | Same as OpenCode |
| Inspect scenes or rig parts | `three_live_scene` or `openbone_rig` when applicable | Same | Same | Same as OpenCode |
| Package and preview | Native build and board workflows | `build_web_game` or `p800_preview` | Same as OpenCode | Same as OpenCode |


**DeepSeek.command** installs the client with npm if needed. It follows this machine’s Studio MLX checkpoint, configured Mac cluster or loopback chat server. On Ubuntu it can discover local servers on ports 8000, 8080, 1234 and 11434. Keep Terminal open during use. The web app works in Agent_learning and Studio tools work relative to its games directory. Use the private URL printed in Terminal if the browser does not open. Close with Control-C.

Tool use depends on the coding model. OpenCode and DeepSeek require a tool-capable chat model. Local Codex CLI needs a compatible Responses endpoint for external servers. None of these launchers changes your Codex desktop provider.

**One toolkit per computer.** Studio runs from `~/local_MCP_tools` and writes projects under `~/Agent_learning/games`. The model decides which optional calls to make. The shared guide lives in `local_MCP_tools/instructions.md`. Agent_learning retains its own output formats and automatic media pipeline. Native board workflows retain their existing limits.

**Hardware.** Existing GPU environments and two-Mac model routing stay in place. Studio uses the launching computer's tools, even when a second Mac handles inference. The portable Mac selects verified FLUX.3 and Stable Audio 3 weights as they become available. Existing Mac and Ubuntu installations keep their configured renderers. Missing weights are never fetched by a tool call. Check `~/local_MCP_tools/studio local_status` for local paths. For matching art, keep each title and its continuations together.

**Web access.** Ask naturally, for example “Check the latest official Three.js documentation and cite the source.” Studio runs SearXNG on demand without a listening port. Search terms reach external providers. Bing RSS is the fallback, GitHub uses its public API, and fetching a page contacts its host. Only public HTTPS documents are supported. The isolated browser restricts page resources to the same origin. Create an empty file named `offline` in `~/local_MCP_tools` to disable Studio's five research tools. Separate client network features and shell commands are outside that switch.


## Make a game

On a configured Mac, double-click **Start Agent.command**. On macOS or Ubuntu, run `cd ~/Agent_learning && .venv/bin/python chat.py`.

1. **Use the running model or switch.** On the two Macs, chat shows the running model at startup. If both are idle, your last managed model loads on the first request. For Flash 1214, pick **M5-only** for the host or **Two Macs** for both Thunderbolt links. Type `/models`, then click a model or use ↑ ↓ and Enter. Esc closes the picker. `/list` and `/model N` also work.
2. **Choose a target.** Use `/chrome` for a browser game or `/800png` for the P800 desktop and KU5P board.
3. **Choose how to review.** Use `/mode wait` to play each build with `/open` and give feedback, or `/mode auto` to run checks and repairs automatically. In interactive browser sessions, Auto stops after a verified clean build with a complete checklist. If input responds but the same gameplay or asset checks keep failing after a repair, **Review needed** keeps the build available without marking it passed. Use `/open` to play it and send feedback to request another change.
4. **Choose a game.** Type `/games` and pick a title with the same controls as `/models`. The first Enter loads the editable brief. Press Enter again to start. Use `/games 67` to load the Star Wars trench run directly. For your own idea, use `/new` followed by the goal and controls.

Browser and P800 builds share one gameplay brief. Each target adds its own rendering and delivery instructions. Use `/help commands` for the complete command list.

### How the agent picks tools

Describe the experience and controls. Browser games can use libraries by default. A short title or a description selects a category. A 3D maze chase can use Three.js for the camera and a grid helper for navigation. A 2D platformer can use Phaser. Specify a framework or a dependency limit when it matters. In `/800png`, use only the resident Toolbox and supported JavaScript.

Both clients use [the same planner](harness/game_guidance.py). [Categories and renderer advice](memory/browser_tools.json) link [mechanics](memory/visual_playtests.jsonl) to [reusable helpers](memory/components.jsonl) and [implementation outlines](memory/implementation_outlines.jsonl). Keep technical guidance there and leave the player brief in the player's words. Helpers should work across games with different inputs.

### Test a model on multiple games

Open **Play Games.command → New test suite** or type `/batch` in Agent_learning. Pick a model and **Regular HTML** or **800png**. All games are selected initially. Use **Clear** and click individual games to run a smaller set. Choose **Start suite** to open its results.

Each run saves the exact selected briefs, model, checks and logs in a dated room under `games/`. Games run in groups of six with up to three corrections each. The server determines how many can generate at once. Browser playtests are automated. A pass does not certify every level or the quality of the art.

**Edit in Agent_learning** opens the current source for a finished entry. A passing edit replaces the game in that room. Its original test results stay with the batch.

**Submit** publishes the version next to **Play** to the [web library](https://jmrothberg.github.io/Agent_learning/games/). Confirm the title and model once. For **800png**, it also checks the FPGA card, adds the game to [Finder](https://jmrothberg.github.io/JMR-JS-CSS-FPGA-COMPUTER/web/native.html) and provides a storage ZIP. Submit a passing edit again to update that entry. Drafts stay local.

In an **800png** room, **Try in Chrome** opens a browser draft even when the board compiler rejects it. In chat, use `/open`. The draft can have errors. **Play** keeps the last version that passed startup on both the board model and Chrome.

Suites run up to six games together. Open **Edit in Agent_learning** during a run to share the same server. Ergo allows a seventh request for editing and moves it ahead of waiting game prompts. The next standalone request after the last batch closes uses DSpark. DeepSeek and oMLX schedule concurrent requests automatically. A long prompt can still take time to process.

### Build several games in one chat

For P800, use `/batch 4 9 21` for selected games, `/batch missing` for missing builds or `/batch all` for the catalog. Check `/batch status`. In wait mode, use `/batch feedback N <note>` or `/batch accept N`.

## Play and share

**Play Games.command** opens [Game room](games/index.html). Counts are separate playable builds. The same prompt can have a regular and a P800 build. Click the picture to play. **Edit in Agent_learning** opens the selected source in Terminal on macOS. Type what to finish or change. P800 edits use the board source and sprite sheets. A draft stays out of the picker until the agent accepts a new build.

The picker updates after an accepted save or board export. The local OpenCode and Codex launchers also detect web exports. Cards show the authoring tool and model when known. Search by model name to find its work. Open **Play Games.command** once on a new Mac to register editing links.

| Target | What to open or send |
|---|---|
| Browser | Open the game through the picker. Keep its media folders beside it when sharing. |
| P800 preview | Open `*.p800.html` in Chrome. |
| KU5P board | Transfer the verified `.HTML`, its matching `.ARTX` if present and any referenced `.WAV` files together. |

A P800 release must run in the KU5P software model and start in the Chrome desktop emulator on the same revision. [Board transfer](p800_runtime/README.md) · [P800 JavaScript](p800_runtime/P800.md) · [Compiler guide](docs/FPGA_COMPILER.md)

## What a browser check proves

The score ranks tested builds using runtime errors, rendering, input response and acceptance checks. A passing browser report alone never earns 100. Skipped checks and stale revisions earn no points. A frozen display or lost controls count as failures. Unattributed motion leaves input unverified. Review playability and artwork separately.

When a brief explicitly asks to verify entry to the next level, the model supplies a `<playthrough>` route. Chromium replays keys, taps and waits in a clean window and checks for sustained play on the next level. Missing or unsuccessful routes leave progression unverified and block automatic acceptance. The trace records the route and last observed level. Later levels still need their own checks.

## Recover saved work

- Use `/recover` or `/recover ID` to save the latest complete HTML response beside its media, even if the build was rejected. Chrome mode opens the copy in your browser. The command leaves the working game and its review status alone. It can run while a session is paused.
- Each run keeps the original replies in `traces/<run>.replies/` before checking them. Patches and partial replies stay there as text. Recovery exports complete documents only, without applying later patches. Use `/resume` for the latest saved working revision.

- Use `/progress` to see the current revision, checklist, pending feedback and latest check. `/progress list` shows session IDs. In a second chat use `/progress ID` to inspect a session without sending it a message.
- Select the same target and use `/resume ID` after a session stops. With no ID it selects the latest checkpoint. If the first browser build stopped before saving HTML, a checkpoint with a plan and build request can resume directly from that request with available media. For a saved revision the chat checks the file hash, restores the goal, text context, checklist, probes and media paths, and continues with the selected model. P800 restores its plan and reloads packed art. Review and release checks still apply.
- Checkpoints contain private session text under `~/.local/state/agent_learning/sessions`. They need a saved source file. Keep its companion files in place. Live browser state, streamed partial replies and image attachments are excluded.

- In a finished chat, use `/retry` followed by the remaining task. Without a usable file, this can restart planning.
- In a new chat, use `/seed /path/to/game.html`, then describe the change. This loads the saved game without the conversation.

## Install

Use Python 3.10+ on Apple Silicon or Ubuntu. Setup installs dependencies, Chromium and media tools. Model downloads can be large. [Stable Audio](https://huggingface.co/stabilityai/stable-audio-open-1.0) may require a license and Hugging Face token.

```sh
git clone https://github.com/jmrothberg/Agent_learning.git ~/Agent_learning
cd ~/Agent_learning
./setup.sh
.venv/bin/python chat.py
```

Use local MLX on a Mac or configure [two Macs over Thunderbolt](scripts/GLM_CLUSTER.md). The [four-GPU Ubuntu setup](docs/DEV.md) runs Qwen through vLLM on GPUs 0–1 and queues media on GPUs 2–3.

### Coding settings

The model selected in `/models` sets sampling for planning, builds and fixes. OpenCode uses the same defaults through `~/local_MCP_tools/opencode_launcher.py`. Explicit sampling choices take priority. The run trace records the settings in `stream_start`.

| Model | Temperature | Top-p | Other settings |
|---|---:|---:|---|
| [Ergo MXFP4](https://huggingface.co/Amazon-FMR/Ergo) | 1.0 | 0.99 | Native sampling |
| [DeepSeek V4.1 Flash 1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | 1.0 | 1.0 | oQ4e on the M5 alone or both Macs |
| [GLM 5.3](https://huggingface.co/zai-org/GLM-5.3/blob/main/generation_config.json) | 1.0 | 0.95 | Generation defaults |
| [Qwen 3.8](https://huggingface.co/Qwen/Qwen3.8-27B) and [Qwen 4](https://huggingface.co/Qwen/Qwen4-35B-A3B) with thinking | 1.0 | 0.95 | Top-k 20, min-p 0, presence 0, repetition 1 |
| Qwen with thinking off | 0.7 | 0.80 | Top-k 20, min-p 0, presence 1.5, repetition 1 |
| [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/generation_config.json) | 1.0 | Model default | No added top-k filter |

## Use OpenCode and shared tools

For a fresh browser project, place existing PNG and OGG files in `NAME/` and use `--out NAME/NAME.html`. The planner sees the filenames and can reuse matching names. Keep other projects in separate folders. Use `--seed` for an existing game.

On a new Mac or Ubuntu workstation, [Local MCP Tools setup](https://github.com/jmrothberg/local_MCP_tools#install) installs both repositories with `./setup.sh`. The same command connects an existing configured Agent_learning checkout. Agent_learning then requests a planning checklist automatically. Use `/tools` to browse the tools or `/tools local_status` to check backends. Manual tool outputs go to `~/Agent_learning/games`.

With automatic feedback enabled, Agent_learning selects Playproof for motion and GameLab for performance issues. It reuses the observed start control, records the build hash, and allows one automatic repeat after a change. Missing evidence is marked unverified. Three-Live needs an isolated scene and OpenBone needs separate PNG parts, so the coder requests those tools when the inputs are available.

The coder can look up exact source lines and request evidence before a focused patch. Tool calls show up in chat and share the current build attempt. For fresh browser builds, DeepSeek starts writing directly after planning criteria and checks. It also returns direct edits after a tool result. Explicit reasoning settings take precedence. The two-Mac backend can retry a confirmed reasoning-only cutoff with direct output.

| When needed | Shared tool |
|---|---|
| See movement and contact timing across frames | `playproof_frames` |
| Compare loading and frame hitches under software WebGL | `gamelab_profile` |
| Check procedural 3D geometry from four views | `three_live_scene` |
| Animate existing PNG parts with joints and export sprite sheets | `openbone_rig` |

Chrome can use all four. P800 uses the browser checks on its emulator preview and retains its native graphics pipeline. Image, video and audio requests go through the existing generators. Automatic reports stay in `~/.local/state/agent_learning/evidence`. Set `STUDIO_TOOLS=0` to skip automatic external tools while coding or `STUDIO_PLANNING=0` to skip shared briefs.

Double-click **Start OpenCode.command** or run `~/local_MCP_tools/opencode_launcher.py` in a trusted project. **The launcher automatically approves shell commands and file edits.**

OpenCode’s `/games` picker uses the same catalog as Agent_learning. It loads browser briefs by default. Enter `/800png` to target the P800 desktop for any app, utility or game. This choice persists across launcher restarts and is independent of Agent_learning chat. Use `/800png status` to check it or `/800png off` to switch back.

Use `/models` in OpenCode to switch between configured models on the next request. Use `/help` for local commands. [OpenCode setup and modes](https://github.com/jmrothberg/local_MCP_tools#optional-p800-mode) · [Progress and recovery](https://github.com/jmrothberg/local_MCP_tools/blob/main/docs/RECOVERY.md)
