# DEV.md — maintainer reference (Cursor + humans)

Operational summary for coding agents maintaining this repo. **Not injected** into the
game-building LLM — see `AGENTS.md` §0 (who reads what).

**Repo:** `jmrothberg/Agent_learning` (`origin`). Single source of truth — commit and push to `main`.
User updates: `./scripts/update.sh` or `git pull`.

**Other docs:** router → `AGENTS.md` · human onboarding → `README.md` · tests → `TEST.md` ·
run commands → `eval/OPERATIONS.md` · tuning traps → `HARNESS_TUNING.md` · trace debug →
`HARNESS_DEBUG.md`

**New Cursor agent improving the harness:** read **`HARNESS_TUNING.md` § “New agent — harness
improvement”** first (read order, harness vs memory, canonical fix loop).

---

## What this project is

A coding agent driving a **local model** (qwen3.6 27B/35B via MLX in-process or Ollama) to write,
test, and iteratively fix **single-file HTML5 games** with real Chromium verification,
**FLUX2-klein** sprites on macOS (Z-Image-Turbo on Linux), Stable Audio, optional LTX-2.5 (Mac) /
Wan2.2 cutscenes. Two tracks: **full HTML** (`sprite()`, audio, video — local models are getting
good at these) and **FPGA `/640` `/640png`** (640×480, packed `STEM-N.png`, `jmr:spr:N`). Do not
collapse one into the other.

- `chat.py` — Textual TUI (default; visible Chromium). `/wait` **ON** (`local_manual`) so each iter pauses for inspection. `/help` for slash commands.
- `coder.py` — headless CLI (`--backend {auto,ollama,mlx,mlx-server,vllm}`)
- `memory/playbook.jsonl` — hand-curated rules retrieved at runtime (`memory.py`)

---

## Qwen4 on the four-card Ada workstation

The Linux workstation runs `Qwen4-35B-A3B-FP8` through [the vLLM launcher](../scripts/serve_qwen4_ada.sh). The launcher uses the Python 3.12 environment in `.venv/qwen4-server` and reads the checkpoint from the data drive’s `Models_Transformer` folder. Set `QWEN4_MODEL_DIR` to override that path.

- Set `VLLM_SERVER_URL=http://127.0.0.1:8014` in the workstation’s private `.env`. With the user service installed, `AGENT_MANAGE_ADA_QWEN4=1` lets chat start it and apply launcher changes when you select the model.
- Select `/model Qwen4-35B-A3B-FP8` in chat, use `/modelall Qwen4-35B-A3B-FP8` for all roles, or pass `--backend vllm` to the CLI. Chat and batch jobs share the worker and its prefix cache.
- Control the service manually with `systemctl --user start agent-learning-qwen4` or `systemctl --user stop agent-learning-qwen4`.
- The launcher defaults to GPU 1 with the n-gram table in host memory. To use all four GPUs, set `Environment=CUDA_VISIBLE_DEVICES=0,1,2,3` in the user service’s `[Service]` override. The launcher derives tensor parallelism from that list.
- On a Linux host with the local user service `qwen4-unbound.service`, select `/model Unbound` for Qwen4 Unbound v2 Q8 on loopback port 8018. It supports the Qwen4 reasoning settings. Use `/model Heretic` for the Q6 alternative on port 8017. The picker lists each managed profile only when its unit is installed. The two profiles share the GPUs. Switching models releases the idle service first.
- For these two local services, the agent runs media generation separately from inference. It stops an idle model before loading image or sound weights and reloads it on demand. An active request prevents automatic eviction. Dedicated Ada media devices, remote endpoints and Mac MLX keep their existing scheduling.
- The two-card Heretic llama-server (`Qwen4-35B-A3B-Heretic-Q6_K` on `127.0.0.1:8017`) may start with `--reasoning off`. Chat then sends `reasoning_effort=off` for that alias only. Macs and the Ada FP8 vLLM server keep the normal Qwen4 thinking ladder.
- When that Heretic alias is loaded and `VLLM_SERVER_URL` is unset, Linux `auto` uses it before Ollama. A `*` on `/models` means that model is loaded now; restart chat after a harness change so the new session picks it.
- The local Heretic integration looks for the user service `qwen4-heretic.service` on Linux. Set `QWEN4_HERETIC_DIR` if its `active.json` and `installed` files live outside `/run/media/$USER/data/Models_Transformer/Qwen4-35B-A3B-Heretic`. The weights and service stay on the host.
- During structured browser planning on Unbound or on Heretic with reasoning disabled, chat closes the stream if a complete plan, criteria and valid probe list are followed by an unsolicited `<html_file>`. The separate build retains its normal token budget. Planning retries, P800, MLX and other endpoints bypass this shortcut.

## Common commands

Full pytest map → **`TEST.md`**. Batch / overnight → **`eval/OPERATIONS.md`**.

```bash
./scripts/setup.sh
.venv/bin/python scripts/_smoke_doom.py
.venv/bin/python chat.py
.venv/bin/python coder.py "snake" --max-iters 4 --headless
MLX_MODEL=~/MLX_Models/Qwen3.6-27B-mxfp8 .venv/bin/python coder.py "snake"
.venv/bin/python -m pytest tests/ -q
python harness/system_tests.py run --suite smoke --three-model
.venv/bin/python eval/eval_prompts_plan.py --coverage
MLX_MODEL=~/MLX_Models/GLM-5.2-MLX-4bit .venv/bin/python eval/eval_seed_edits.py --patch-only --max-iters 2
.venv/bin/python scripts/forget_session.py --list
```


---

**Env vars that matter:**
- `LLM_BACKEND` — unset defaults to **`mlx` on macOS**, else **`auto`**. Values: `auto` | `ollama` | `mlx` | `mlx-server` | `vllm` | `openai` | `anthropic`
- `OLLAMA_MODEL` / `CHAT_OLLAMA_MODEL` — explicit Ollama model override
- `OLLAMA_HOST` — non-default Ollama daemon address
- `OLLAMA_KEEP_ALIVE` — default `-1` (keep loaded for chat process lifetime)
- `MLX_MODEL` — explicit MLX model path or HF id (in-process `mlx_lm.load`)
- `MLX_SERVER_URL` — HTTP base for OpenAI-compatible MLX servers (`mlx_lm.server` **or oMLX**, e.g. `http://127.0.0.1:8000`). Enables `MLXServerBackend` continuous batching — **one model load, N clients**. Set **only for that session** (not in `.env`); see `eval/PARALLEL_MLX_TESTING.md` and the oMLX section below. For the dedicated two-Mac GLM server, see [GLM cluster operations](../scripts/GLM_CLUSTER.md).
- `MLX_HOST` — legacy alias for `MLX_SERVER_URL` host:port
- `OMLX_SERVER_URL` — override oMLX base for Flash auto-start (default `http://127.0.0.1:8000`); used by `backend.ensure_omlx_server` / `omlx_default_endpoint`
- `OMLX_MODEL_DIR` — model scan dir for spawned `omlx serve` (else first existing `MLX_MODELS_DIR` entry, else `~/MLX_Models`)
- `OMLX_ALLOW_NO_KERNELS` — **experiments only.** `ensure_omlx_server()` refuses an oMLX whose `/api/status → custom_kernels` has any `available: false` (HARD RULE: Mac runs Metal kernels — install the prebuilt release wheel, see `HARNESS_TUNING.md`). `1` downgrades the refusal to a stderr warning.
- `MLX_MODELS_DIR` — `:`-separated extra model scan dirs (in-process `/list`; oMLX spawn uses first existing root)
- `MLX_PREFILL_STEP_SIZE` — prefill chunk (512 if path contains `flash`, else 1024) — in-process only
- `MLX_TOP_P` / `MLX_TOP_K` / `MLX_MIN_P` — MLX sampler (vendor coding preset; repetition penalty stays off)
- `MLX_MAX_TOKENS` — MLX output cap (default **131072**)
- `PLAN_MAX_TOKENS` — Phase A plan-turn completion cap, all backends (default **12000**; `0` disables). Cap hit → `plan_incomplete_retry` (BATTLE10 80-min plan runaway)
- `REASONING_EFFORT` / `QWEN_REASONING_EFFORT` — CoT effort `off|low|medium|high|max` (default **medium**). TUI `/thinking` (shortcuts `/low` `/medium` `/high` `/max`). Qwen3.8 maps `high`/`max` → native `xhigh` (there is no native `high`). GLM-5.3 maps `medium` → native `high`; **omitting** the field is native **max**. **Unset → stage-aware:** plan/first build keep `medium`, fix/patch/critic turns drop to `low`; an explicit env value (or `/thinking`) wins for every stage. `QWEN_ENABLE_THINKING=0` is `/thinking off` for Qwen.
- `MLX_PROMPT_CACHE` — in-process MLX cross-turn KV prompt cache (default **on**; `0` disables). Keeps the previous turn's cache, trims to the shared prefix, prefills only the new suffix. Trace `stream_done.cached_prompt_tokens` / `ttft_s`
- `AGENT_PREFIX_CACHE_FRIENDLY` — append-only history for KV prefix reuse. Unset → on for `mlx` + `mlx-server` (oMLX); `1` also Ollama; `0` eager per-turn elision as before. Per-turn HTML elision is deferred until projected prompt ≥ 80% of `AGENT_COMPACT_TOKEN_CEILING`, then runs as one batch (trace `prune_deferred_prefix_cache`). oMLX users: keep `cache.hot_cache_max_size` > 0 in `~/.omlx/settings.json` (session traces `prefix_cache_status`; TUI warns when off)
- `AGENT_CODE_CRITIC` — `/critic` sidecar (`auto|on|off`; TUI `/critic`, `coder.py --critic`). **auto** = ON on oMLX / cloud (parallel), off on in-process MLX and loopback Ollama. TUI **`/server on`** or **`/model N server`** puts dense Qwen3.8-27B on oMLX so auto turns on. `/allroles` forces on.
- `CODING_BOX_NUM_CTX` — context window (default **100000**); compaction fires near ~70% (`_COMPACT_PRESSURE`)
- `AGENT_COMPACT_TOKEN_CEILING` — absolute token ceiling for compaction (optional override)
- `AGENT_ENABLE_MEMORY_RELIEF` — set `0` to disable auto VRAM/RAM relief (default **on**). **MLX:** unload diffusers when free RAM &lt; `AGENT_MEMORY_RELIEF_MIN_AVAILABLE_GB` (default 64) or phys RAM ≤ `AGENT_MEMORY_RELIEF_MAX_PHYS_GB`; skips small MLX models (&lt; `AGENT_MEMORY_RELIEF_SMALL_MODEL_DISK_GB`, default 50 GB on disk). **Linux/Ollama+CUDA:** always unload in-process Z-Image/Stable-Audio after sprite/sound gen and before coder streams so the LLM is not forced into CPU offload on 2×24 GB boxes.
- `AGENT_MEMORY_RELIEF_MIN_AVAILABLE_GB` — trip MLX relief when available RAM falls below this (default 64)
- `AGENT_MEMORY_RELIEF_MAX_PHYS_GB` — also trip MLX relief after sprite/sound gen when physical RAM is at or below this (default **128**). Use on 96 GB Macs so Z-Image unloads before the MLX coder runs even if vm_stat still shows plenty of free pages.
- `AGENT_MEMORY_RELIEF_SMALL_MODEL_DISK_GB` — never unload for MLX coder models smaller than this on disk (default 50)
- `AGENT_VIDEO_MIN_FREE_VRAM_GB` — before Z-Image / Stable-Audio / Wan on Linux/Ollama, unload Ollama if the diffuser GPU has less free VRAM than this (default **12**). Skipped when a dedicated diffuser GPU is detected (4-GPU workstation). Next coder turn reloads via chat; does not start `ollama serve`.
- MLX `/model` hot-swap — when upsizing (or loading a large model while diffusers are resident), the harness auto-unloads the previous MLX weights and Z-Image/Stable-Audio before the next generation
- `AGENT_NO_AUTO_OLLAMA_GPU_FIX` — set `1` to disable auto Ollama VRAM unload on `/new`
- `ANTHROPIC_MAX_TOKENS` — Anthropic output cap (default 32768)
- `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` — cloud backends only
- `DIFFUSION_MODELS_DIR`, `DIFFUSER_CUDA_DEVICE`, `TORCH_CUDA` — sprite/sound GPU stack
- `VIDEO_ENGINE` — `ltx` | `wan` (TUI `/ltx` `/wan`). Unset on **macOS** = **LTX** when `~/Video_Models/LTX-2.5-MLX` **and** the `ltx-2-mlx` CLI exist; otherwise Wan. `/wan` opts out. Linux stays Wan.
- `VIDEO_MODELS_DIR` — `:`-separated video-weight scan dirs (default `~/Video_Models`; sibling of `~/MLX_Models`, not LLM weights)
- `VIDEO_LTX_MODEL`, `VIDEO_LTX_BIN` — LTX-2.5 weights dir / `ltx-2-mlx` CLI path
- `VIDEO_MODEL`, `VIDEO_VENV` — Wan2.2 cutscene subprocess overrides
- `AGENT_FIRST_DRAFT` — in the chat: `/mend on|off|auto`, kept in `games/.mend` for the next start (a variable set outside comes first). `mend` | `grow` | `off`; unset = `"first_draft"` in the model folder's `fast_engine.json`, off without it. Local models, browser builds. **mend:** a first page that ends in the middle is written on by the model; a whole one with a syntax error gets small edits (3 tries together). A complete page that dies in the browser at load, or whose canvas never starts, gets up to 2 short repair turns (without waiting for Enter in `/mode wait`). **grow:** also one turn for a fuller game, used only if the browser test finds nothing worse. Trace `first_draft_mend` / `first_draft_revive` / `first_draft_grow`. See `first_draft.py`
- **Short look** (part of `mend`): `glance.py` opens a first page for 1 to 4 seconds instead of the 15 to 70 of the browser test: does it start, does the picture move, and what would a player see wrong? `quiet.js`: numbers and colours that are none, sprites with nothing in them; `look.js`: NaN on the screen, words over words, words cut off, a playfield larger than the window; `scene.js`: things that hang in the air, stand off the canvas or lie under a panel, words cut by a box. The first frame always gets a time a little before `performance.now()`, as browsers do now and then, so that a first dt below zero shows here. `space.js`: a Three.js world in numbers (camera, objects in view) and an empty, black or upturned view, a camera that looks away from the world, a missing floor. A crash, or a drawing call with a broken number, is stopped in the browser's debugger, and the repair note tells what each variable held (`glance.values`). A direct build with the outlines voxel, first person or third person is told of the Three.js copy in `browser-libs/` beside the game. The model gets lines, call path and live values, names the cause and then edits; each try that leaves fewer faults is the ground for the next (at most a minute). The repairs are one conversation (`Talk`), so that the page is read once. The usual browser test comes once at the end.
- **The start as a player gets it** (part of `mend`): one more look of 1 to 5 seconds in which no key is touched after Enter and Space, for pages with lives or health and for 3D worlds. It tells who loses a life at once, with the measured way of the player and what reached him, and in a 3D world why there is only a wall: a map that is all wall, pieces written over each other with one index, a start place beside the floor or shut in (with a measured good place), an undefined material, lamps that burn the picture white.
- **Building blocks** (part of `mend`): `recipe.shape` of the matching entry in `memory/implementation_outlines.jsonl` is tested code for the hard part of a kind of game (roads, fighters, platforms, voxels, pyramids, wireframes). It goes into the first request when that names one of the `shape_words`. Draw and check a block before adding it, and fit its calls to how the model writes them.
- **Pages that hang** (part of `mend`): `glance.py` stops the endless loop with the debugger, tells the line and the values, and opens a fresh browser for the next page.
- `"eyes": true` (or `AGENT_EYES=1`, off by default): the model also looks at the picture of its running game and repairs what no counter finds. What it says must hold for the old picture and no longer for the new one.
- `"live_check": true` in a model folder's `fast_engine.json` (no env var, off without it) — while the fast engine writes a page, its scripts are checked line by line (`live_check.py`, `live_check.js`; acorn.js from the engine, Node from Playwright). At an error that nothing could cure the model draws the wrong word again, at most 6 times at one place. The chat shows a line once it has been checked. `stream_done` is unchanged; the engine's own count is in `FastQwen.stats["faults"]`
- `AGENT_SIMULATOR` — set `1` to start `chat.py` in simulator mode (`/media off` / `/640`: 640×480 canvas, no sidecar sprites/sounds/videos). TUI `/media on` restores the full pipeline (next `/new`).
- `AGENT_JMR_PNG` — set `1` to start in `/640png` mode (JMR V1 640×480 walls + art pipeline writing `STEM-N.png` / `jmr:spr:N`). Wins over `AGENT_SIMULATOR`.
- `AGENT_SPRITE_SHEET_LORA` — optional Phase 5 A/B: path to a klein sprite-sheet LoRA (`.safetensors` or dir), or `1` to use `<klein-model>/sprite-sheet-lora.safetensors`. Off/unset = default FLUX2 klein. Missing path logs once and falls back.
- `AGENT_SA3_SMALL_SFX` — optional Phase 5 A/B: set `1` to prefer Stable Audio 3 Small / `stable-audio-open-small` weights when present; otherwise unchanged `stable-audio-open-1.0` path.

### oMLX (preferred MLX HTTP server on Mac)

[oMLX](https://omlx.ai/) 0.6.3+ is the supported way to serve **DeepSeek-V4-Flash**
(Vontra MXFP4 at `~/MLX_Models/DeepSeek-V4-Flash-0731-MXFP4-MLX`),
**DeepSeek-V4.1-Flash-1017** (`deepseek_v41`, oQ4e+MTP at
`~/MLX_Models/DeepSeek-V4.1-Flash-1017-oQ4e-mtp` —
[mlx-community](https://huggingface.co/mlx-community/DeepSeek-V4.1-Flash-1017-oQ4e-mtp);
**not load-tested** — routing only, see README),
**GLM-5.3-Flash** (`glm5_next`, e.g. `~/MLX_Models/GLM-5.3-Flash-MLX-oQ4-MTP`;
`/list` hides `GLM-5.3-Flash-MLX-6bit` and a request for that name uses the
oQ4 dir when it is a real model),
and **Qwen3.8-Flash-Next** (`qwen4_exp` + native MTP, e.g.
`~/MLX_Models/Qwen3.8-Flash-Next-MLX-8bit-MTP`).
Stock PyPI `mlx-lm` / in-process `mlx-vlm` 0.6.17 lack those load paths
(Flash-Next: 76 `language_model.mtp.*` tensors rejected).

| Concern | Setting |
|---------|---------|
| **TUI pick Flash** | `/model` / `/load` / `/launch` on DeepSeek-V4-Flash, DeepSeek-V4.1-Flash-1017, GLM-5.3-Flash, or Qwen3.8-Flash-Next **starts oMLX when :8000 is down** and routes that session there. A server that is already listening is not restarted, so it keeps the model list from its last scan. Dense Qwen3.8-27B / GLM-5.2 / MiniMax stay in-process unless TUI **`/server on`** or **`/model N server`**. Typing a goal **without** `/load` uses whatever oMLX already has `loaded=true`. V4.1-Flash-1017 routing is unit-tested. A full generation on the 1017 weights has **not** succeeded yet. |
| **Prompt cache (check first)** | `cache.hot_cache_max_size` ≠ `"0"` (e.g. `"32GB"`). Admin UI: **Memory Management → Memory Limit (In-Memory Hot Cache)** — **not** the CACHE panel. Default `"0"` disabled; enabling cut a repeated ~24K prompt **51s → 4.6s**. oMLX CLI rejects `"20%"` — use absolute GB in `settings.json` / `omlx serve` |
| Parallel agents | `LLM_BACKEND=mlx-server` + `MLX_SERVER_URL=http://127.0.0.1:8000` — one resident model, continuous batch |
| Idle unload / “server quit” | Global idle timeout **None**; **pin** the coder model; per-model TTL off |
| Long SSE prefills | SSE keepalive `chunk`; `caffeinate` / menu-bar app auto-restart |
| MTP speed | Chat writes `mtp_enabled=true` for local checkpoints that declare a native MTP head, plus V4.1 `deepseek_v41_ced_prefill_enabled` and Flash-Next `qwen4_gdn_decode_wide_proj`, into `~/.omlx/model_settings.json` before oMLX starts. A server already listening keeps its in-memory settings until its next start. **No** companion speed-patch repos. Do **not** use `vlm_mtp_enabled` (Gemma’s external drafter) |
| GLM-5.2 coexistence | Separate weights folder; do not expect both ~390G + ~167G resident unless you have headroom |

`OMLX_SERVER_URL` overrides the default `http://127.0.0.1:8000`. Config file:
`~/.omlx/settings.json` (admin UI at `http://127.0.0.1:8000/admin`). Parallel
runbook: **`eval/PARALLEL_MLX_TESTING.md`**.

---

## Architecture (the parts that span multiple files)

### The agent loop is async + event-driven

`GameAgent.run(goal)` in `agent.py` orchestrates phase methods; logic lives in **mixins** — see
**`AGENTS.md` §1b**; do not grow inline logic in `run()`.

Three phases: **A** plan → **B** build/iterate (patch → micro-probes → Chromium) → **C** self-critique.

Drivers: `chat.py`, `coder.py`. Verification: `tools.py`. Modality detectors (3D / wireframe / FPS
nav): `modality.py` — shared by `prompts_v1.py` and `memory.py` (no import cycle). Patches:
`patches.py`. Prompts: `prompts_v1.py`.

### Trace (LLM-only `.jsonl`)

`failure_class` on `iter_summary`: `harness_bug` | `memory_gap` | `local_llm_limit`. Timeline:
`scripts/enrich_trace.py <path-or-stem> --timeline` — TUI traces: substring under `games/traces/`;
tune batch: **full path** under `games/tune_serial10/run_XX/traces/`. See **`HARNESS_DEBUG.md`**.

### Sprite atlas packing (`/640png`)

`materialize_jmr_png_sheets` (`assets.py`) packs related poses onto ONE
`STEM-N.png` strip (subject prefix before the first `_`, then split by
source pixel size). **16 sheets = file cap**; **64 poses** =
`JMR_PNG_MAX_FRAMES`. Crop with 9-arg `drawImage` / injected `blitSpr`.
In `/640png`, `<assets>` `"size"` is **on-screen px** (1:1 blit on 640×480). Arcade 16 px art ≈ 40 px
here; animated subjects below 32 px are floored by `apply_jmr_size_floor` (trace `jmr_size_floor_applied`).
`canvas-overworld-rpg` seeds `canvas_grid_basic` (not pinball). Packed generate-name PNGs next to `STEM-N.png` are not unused assets.
Full rules: `HARNESS_TUNING.md` (Fieldrunners `/640png` atlas section) and
the `assets.py` module docstring.

### Memory / Playbook

`GameMemory` — skeleton retrieval (runtime fallback **`canvas_basic_v2.html`**; bundled name
`canvas_basic.html` in constants). `Playbook` — weighted Jaccard on `memory/playbook.jsonl`.
Standing game constraints belong in playbook bullets, not a root config file.

### Compaction

In `agent_compaction.py` (`_prune_messages`): ≤5 turns no-op; ≤14 HTML elision; >14 or ~70% of
`num_ctx` → state-anchor summary via `_build_structured_summary` in `agent_prompts.py`.

---

## Standing rules

- **Tune the agent, not the model** — prompts / retrieval / gates / memory
- **Genre-free in code** — modality detectors describe rendering shape, not subject matter
- **All code self-contained in Agent_learning**
- **Visible Chromium by default** (TUI); CLI `--headless` for unattended runs
- **Asteroids regression** after retrieval/prompt/patch changes
- **Never regenerate pose frames** — cosmetic sprite warnings are advisory only
- **Do not reintroduce aggressive early cutoffs** — latch on code emission, not token count alone

---

## Things to avoid

- Fix harness signal before adding loop machinery
- Don't bypass `<patch>` once `best.html` exists
- Don't gate `ok` on dead-sprite warnings
- Never defer `<videos>` out of the build that plays them
