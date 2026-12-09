# Agent_learning

Build a game with a local model, play it in Chromium, and tell the model what to change. Choose a regular browser game or an 800×600 game for the KU5P FPGA. [Play the published games](https://jmrothberg.github.io/Agent_learning/games/).

## Start on Mac or Ubuntu

From the Agent_learning folder, run `./scripts/setup.sh` once on a new installation. On a configured machine, start each session with:

```sh
.venv/bin/python chat.py
```

Type `/list` to see the models on this machine and `/model` to select one.

| Machine | How it runs |
| --- | --- |
| Apple Silicon Mac | Select a configured MLX model. The Mac uses its local models and media settings. For a paired setup, see [two-Mac instructions](scripts/GLM_CLUSTER.md). |
| Four-GPU Ubuntu workstation | Select Qwen4. The configured vLLM service starts automatically on GPUs 0 and 1. Artwork uses GPU 2 or 3 and Wan video uses GPU 3. Both run on GPU without CPU offload. [Workstation configuration](DEV.md) |

## Graphics, sprites, sound and video

Run `./scripts/setup.sh` from the project folder on either machine. It detects the platform, installs Chromium and the media tools, reuses local model weights, and downloads missing sprite, sound and video weights. Once configured, start `chat.py` as usual. It calls the helpers when a game requests media.

| Task | Apple Silicon Mac | Ubuntu with NVIDIA GPUs |
| --- | --- | --- |
| Display and check game graphics | Chromium renders Canvas and WebGL. Playwright runs the checks. | Same Chromium and Playwright setup. |
| Generate sprites and textures | mflux runs Qwen-Image-2.1 or FLUX2-klein when the corresponding weights are installed. Z-Image-Turbo is the fallback. | Diffusers runs Z-Image-Turbo on CUDA. |
| Generate sound effects | Stable Audio Open through PyTorch on the Apple GPU (MPS). | Stable Audio Open through PyTorch on CUDA. |
| Generate video clips | Wan 2.2 through mlx-gen in the separate `.venv-video` environment. | Wan 2.2 through Diffusers on GPU 3 on the Ada rig. ImageIO and FFmpeg export the MP4. |

On a fresh Mac, setup downloads FLUX2-klein for sprites. On Ubuntu it downloads Z-Image-Turbo. Both install Stable Audio Open and the platform’s Wan model. Stable Audio may require accepting the license on Hugging Face and entering a read token during setup. [Stable Audio access](https://huggingface.co/stabilityai/stable-audio-open-1.0). On the Ada workstation, `VIDEO_MODEL` in the local `.env` points to the Wan weights under `Video_Models` on the data drive. To reinstall just the sprite and audio dependencies on either machine, run `./scripts/install_diffuser.sh`. [Full setup script](scripts/setup.sh) · [Sprite and audio installer](scripts/install_diffuser.sh)

## Make and play a game

1. **Choose the target.** Type `/media on` for a browser game or `/800png` for KU5P. Both platforms include the [KU5P runtime](p800_runtime/README.md). Older JMR V1 targets use `/640` or `/640png`.
2. **Give it a brief.** Type `/games` to pick a numbered prompt, or enter your own, for example `/new Race on a frozen lake. Use the arrow keys to steer and Space to brake.` Describe the game, controls and visuals. The harness adds the platform instructions.
3. **Choose feedback.** In `/mode wait`, use `/open` when the build pauses. Type what you saw and what should change, or press Enter to continue. Choose `/mode auto` before building for unattended gameplay checks and repair.
4. **Find the files.** Open the local `games/` folder. For a browser game, open the accepted `*.best.html` and keep its media and texture packs alongside it. For KU5P, double-click `*.p800.html` to play the standalone preview in Chrome.

**If a build pauses:** An explicit WAIT prompt needs input. Browser JavaScript syntax repairs run automatically before gameplay checks, up to twice per build loop. On Ubuntu, artwork can queue while both media GPUs are busy. A retry can wait up to five minutes for 28 GiB free on either card. A missing image gets up to two retries. Visual feedback sends at most two screenshots per vLLM request.

## Build several games

Select `/800png` and a feedback mode first. Use `/batch 4 9 21` for saved prompts or separate original briefs with a vertical bar:

```text
/batch new Race on ice with drifting turns | Rescue divers before their air runs out
/batch status
```

Original games are numbered from 1 in prompt order. Use `/batch feedback 2 Make the air gauge easier to see` or `/batch accept 2`. Batch jobs keep running after chat closes. Use `/batch missing` for missing titles or `/batch all` for the catalog. The Ubuntu Qwen4 setup supports up to eight concurrent games by default. Use `/help batch` for options.

## Copy or publish a finished game

- **Copy to KU5P storage.** From the game's folder, copy its uppercase `.HTML`, its `.ARTX` if present, and any referenced `.WAV` files together into the FPGA project's `storage/`. For the host GUI transfer, press **F8**, choose **KU5P microSD over FT2232 JTAG → Host file**, then select the uppercase `.HTML`.
- **Publish accepted games.** Keep each verified game in its own folder under [goodgame/800png](goodgame/800png/) or [goodgame/regular](goodgame/regular/). Commit and push to main, then type `/publish` in chat. To publish one library, use `/publish 800png` or `/publish regular`. The KU5P catalog includes game ZIPs and the disk image. [Publishing details](scripts/README.md#publish-games)

## Update

From the project folder on each machine, run `git pull --ff-only origin main` and restart `chat.py`. If dependencies changed, rerun `./scripts/setup.sh`. Generated games stay on the machine that built them.

For all chat commands, type `/help commands`. For maintenance, see the [development guide](DEV.md) and [test guide](TEST.md).
