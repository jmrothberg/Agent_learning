# AGENTS.md — source vs artifacts

## Preserve Jonathan's prompts verbatim

Never water down, sanitize, rename, paraphrase, replace or silently narrow Jonathan's prompts. Preserve titles, named references, characters, mechanics, controls, scope and acceptance criteria. Only change a prompt when Jonathan explicitly asks for that edit. If a prompt cannot be run as written, explain the specific limit and ask before substituting anything.

Saved prompts are a convenience for the player. Write curated briefs as a person asking for the game they want to play, in their own words. Preserve the requested controls, rules, scoring, timing and difficulty. Describe what the player sees and does. Avoid machine-facing checklists, internal field names and instructions about how to implement or test the game. Keep platform requirements and evaluation scaffolding separate from the player's request. Let the agent choose frameworks and tools during planning. The shared game_brief tool reads category advice from Agent_learning/memory/browser_tools.json. Only include a technology choice in the player’s request when Jonathan specifies one. Preserve Jonathan’s own prompts verbatim unless he asks for an edit.

The shared JSON libraries extend what local models can do. JSON and JSONL support files may contain complete, ready-to-use helpers for a game category, including code, formulas, algorithms, templates and worked examples. A helper should work for different games by changing inputs or parameters. Keep it separate from the player brief. Do not supply a solution tailored to one program, such as its exact level layout or its scripted sequence of answers.

For comparisons, load the exact saved brief for the chosen number and target, verify both harnesses receive identical text, and keep tool hints out of the user prompt. Record any deviations separately.

On the four-GPU Ubuntu workstation, keep model inference GPU-only. Never use CPU inference or offload model weights to system RAM. Keep GPUs 0–1 for Qwen and queue media on GPUs 2–3. Preserve the Mac path.


Map for maintainers and LLMs: **edit source, read artifacts for triage, prefer never committing generated session trees under `games/`.**

## Keeping Macs and Linux in sync

Use the existing Agent_learning checkout and its `main` branch. For a GitHub update, integrate the latest `origin/main` here, reconcile local source changes, and push directly to `main`. Verify that local HEAD and GitHub main match and check for unpublished source files. Keep generated games, build history, local environments and credentials on their own machine.

## Mandatory rule for local-agent game work

Codex must leave each local model's game code untouched, including when a build fails. Keep browser-only previews separate from the author's file and the verified release. Test packaging changes in temporary files. Never overwrite an existing preview during a manual test. Check the author's file against its saved snapshot when one exists.

**Only the local coding agent may author or change game code.** In the OpenCode workflow, local OpenCode alone writes the game. Never seed a new game from Tidal or supply game implementations through scaffolding. Codex works on the harness. Never write, edit, patch, repair, or inject code into a generated game, including a copy made for delivery. Prompts and player feedback use plain language about the desired behavior and what was visible during play. Keep code out of prompts and feedback. Reusable examples may live in the shared JSON libraries when they apply to a class of games or a common need. Keep game-specific fixes out of the harness and those libraries. Read generated source when diagnosing the harness or improving briefs and reusable guidance for a class of games. Ground follow-up feedback to the coding model in what a player can see, do, and reproduce. Keep source inspection and implementation suggestions out of that feedback.

**The harness decides whether a build ships.** A P800 build passes when the compiled game runs in the KU5P software model and the same revision starts in the P800 desktop emulator in Chrome. A game that stops in the emulator fails. Record unverified execution separately. Keep control, artwork, and visual findings as improvement notes on running builds. Codex may play games, capture screenshots, inspect logs, and fix how the harness measures behavior. Keep failures visible and replay the original controls after a correction. Only the local agent's output that the harness accepts may enter the playable gallery. A manual review can supply observations for another round. It cannot override the shipping gate.

Run benchmarks only at the user's explicit request. To improve the harness, use actual game builds and corrections, inspect the browser and trace evidence, and verify each concrete fix with another example.

For playable games, review the art at normal play size and capture movement in the browser. Check that the intended assets render, character silhouettes read against the scene, and walk, jump, climb, or attack poses stay distinct during real input. Use the first review to describe what a player sees and what needs to improve. Treat a mechanics pass as a separate result from visual quality.

---

## 0. Who reads what

| File | Cursor | Game LLM | Purpose |
|------|:------:|:--------:|---------|
| `AGENTS.md` | yes | **no** | Router, edit vs artifacts, mixin map |
| `DEV.md` | yes | **no** | Commands, env vars, architecture |
| `HARNESS_TUNING.md` | yes | no | **New-agent start** — traps, onboarding, titles vs classes |
| `HARNESS_DEBUG.md` | yes | no | Gates, `failure_class`, enrich_trace |
| `eval/OPERATIONS.md` | yes | no | **Canonical overnight HARD RULES** + NL→shell |
| `eval/PARALLEL_MLX_TESTING.md` | yes | no | Parallel oMLX / mlx-server lab only (not serial overnight) |
| `TEST.md` | yes | no | What each pytest guards |
| `README.md` | optional | no | Human product onboarding |
| `prompts_v1.py` + `memory/` | no | **yes** | Canonical game-codegen rules + retrieval |


### New harness maintainer (fresh Cursor agent)

Improve the **verification loop and agent**, not generated `games/*.html`. Start here:

1. **[`HARNESS_TUNING.md`](docs/HARNESS_TUNING.md) § “New agent — harness improvement”** — read order, harness vs memory, fix loop, do-not list
2. **[`HARNESS_DEBUG.md`](docs/HARNESS_DEBUG.md)** — gates, traces, when TEST OK lies
3. **[`TEST.md`](docs/TEST.md)** — pytest map; extend existing test file for your failure class
4. Run **`.venv/bin/python -m pytest tests/ -q`** after every change (must stay green)

**Overnight batches:** two processes (Terminal batch + Cursor watcher). Full HARD RULES live only in **`eval/OPERATIONS.md` § HARD RULES** (short pointer: **`HARNESS_TUNING.md` §3b**).

| Layer | Edit when… |
|-------|------------|
| **Harness** | Injected loader (`assets.py`), browser gates (`tools.py`), loop mixins (`agent_*.py`) |
| **Memory** | Game-type craft the LLM should learn via retrieval (`memory/*.jsonl`, skeletons) |

Trace → fix loop: **§4** below. Batch commands: **`eval/OPERATIONS.md`**.

---

## 1. Source tree — safe to edit (commit to git)

| Area | Paths |
|------|--------|
| Agent loop | `agent.py` + mixins (`agent_helpers.py`, `agent_feedback.py`, `agent_prompts.py`, `agent_compaction.py`, `agent_stream.py`, `agent_gates.py`, `agent_critic.py`, `agent_assets.py`, `agent_probes.py`, `agent_memory.py`), `chat.py`, `coder.py`, `patches.py`, `prompts_v1.py`, `memory.py` |
| Verification | `tools.py`, `vlm_critic.py`, `modality.py` (genre-free rendering-shape detectors) |
| Assets / media | `assets.py`, `sounds.py`, `videos.py` |
| Memory data | `memory/*.jsonl`, `memory/skeletons/` |
| Eval | `eval/*.py`, `eval/*.jsonl`, `eval/fixtures/`, `eval/*.txt` goal lists |
| Tests / scripts | `tests/`, `scripts/`, `system_tests.py` |
| Curated samples | `games/regular/` (promoted via TUI `/goodgame`) |

**Memory vs test prompts (always):** see **[`HARNESS_TUNING.md`](docs/HARNESS_TUNING.md) §2 “Standing rule — game titles vs game classes”** (canonical). Short form: game-specific wording only in `prompt_library` / eval goals; memory pins and harness teach **classes** (fixed-shooter, pinball, …), never a single title.

Use the current numbered catalog title verbatim in game requests and reports. Keep the catalog number when two entries share a title. An older build made from a different brief may be reported as historical evidence under its number.

Do **not** patch random `games/*.html` to fix the agent — change harness/memory and re-run.

---

## 1b. Agent module map (incremental split)

**Rule:** add new logic to the matching mixin — do not grow `run()` inline.

`agent.py` still holds phase orchestration (`_run_phase_a_and_first_build`, `_run_build_iterate_loop`,
`_run_exit_and_finalize`) — ~10.2K lines. Mixins own prefixed method groups below.

| Module | Concern |
|--------|---------|
| [`agent.py`](harness/agent.py) | `GameAgent` shell, `run()` orchestration, public API, re-exports |
| [`agent_helpers.py`](harness/agent_helpers.py) | Pure helpers: seed media scan, HTML normalize/extract regexes, compaction constants |
| [`agent_feedback.py`](harness/agent_feedback.py) | Feedback routing, scope locks, `_apply_scoped_check_to_report` |
| [`agent_prompts.py`](harness/agent_prompts.py) | `_build_fix_prompt`, structured summary, seed HTML for prompts |
| [`agent_compaction.py`](harness/agent_compaction.py) | `_prune_messages`, continuation context reset |
| [`agent_stream.py`](harness/agent_stream.py) | HTML extract, format doctor, stall/repetition recovery |
| [`agent_probes.py`](harness/agent_probes.py) | Probe extract/lint/classify, quarantine, impossible-probe downgrade |
| [`agent_memory.py`](harness/agent_memory.py) | Playbook / opening-book / components / lean budget retrieval |
| [`agent_gates.py`](harness/agent_gates.py) | Report post-processing gates (`_apply_*_to_report` except scoped check) |
| [`agent_critic.py`](harness/agent_critic.py) | VLM / visual playtest / autonomous playtest |
| [`agent_assets.py`](harness/agent_assets.py) | Mid-session asset/sound generation and alignment |
| [`quick_build.py`](harness/quick_build.py) | `/quick`: first version from the fast engine's studio, library in `browser-libs/game-kit.js` |
| [`first_draft.py`](harness/first_draft.py) | `AGENT_FIRST_DRAFT`: repair or enlarge the first page before it is saved |
| [`live_check.py`](harness/live_check.py) | Syntax check of a page while the fast engine writes it (`live_check` in `fast_engine.json`) |

### `run()` section index

Thin `run()` delegates to phase methods. Grep helpers: `GameAgent.run_loop_inspect_source()`.

| Method | Section |
|--------|---------|
| `_run_phase_a_and_first_build` | Phase A planning, seed/skeleton, first-build assets |
| `_run_build_iterate_loop` | Phase B iter: stream → materialize → test → next turn |
| `_run_exit_and_finalize` | Exit decision, critique, final iter test, outcome |

### Method groups on `GameAgent`

| Prefix | Examples | Target mixin |
|--------|----------|--------------|
| `_build_*` | `_build_fix_prompt`, `_build_structured_summary` | `agent_prompts.py` |
| `_apply_*` (gates) | `_apply_undrawn_art_intent_gate` | `agent_gates.py` |
| `_apply_scoped_check_to_report` | scope-lock on test report | `agent_feedback.py` |
| `_feedback_*` / `_route_*` | `_parse_feedback_route_json`, `_route_user_feedback_llm` | `agent_feedback.py` |
| `_prune_*` / `_maybe_reset_*` | `_prune_messages`, `_maybe_reset_continuation_context` | `agent_compaction.py` |
| `_extract_*` / `_run_format_*` | `_extract_html`, `_run_format_doctor` | `agent_stream.py` |
| probe `_extract_*` / `_lint_*` / `_classify_*` | `_extract_probes`, `_lint_probes`, `_classify_probes_dynamic` | `agent_probes.py` |
| `_retrieve_*` (memory) / `_playbook_*` | `_retrieve_playbook_block`, `_retrieve_opening_book_block` | `agent_memory.py` |
| `_run_autonomous_*` / `_queue_visual_*` | visual playtest, VLM critic | `agent_critic.py` |
| `_maybe_generate_*` | mid-session assets/sounds | `agent_assets.py` |

---

## 2. Artifact tree — read for triage, never edit as source

Local game outputs live under games/regular and games/p800. Preserve player projects and explicitly published games.

### Trace and log paths

| Run type | Trace JSONL | Batch log | Monitor |
|----------|-------------|-----------|---------|
| TUI / one-shot `coder.py` | `games/<NAME>/traces/<artifact_id>.jsonl` (legacy: `games/traces/`) | optional `games/traces/*.log` | — |
| Serial tune (`run_XX`) | `games/tune_serial10/run_XX/traces/<label>__run_*.jsonl` | `games/tune_serial10/run_XX/overnight.log` | `games/tune_serial10/run_XX/agent_monitor.json` |
| Checkpoints | — | — | `tune_summary.json`, `tune_checkpoint.json` in same run dir |

**Rule:** traces live at `{html_out_dir}/traces/`.

Per-run scratch notes: `games/tune_serial10/run_XX/triage.md` (gitignored). Copy durable learnings into `HARNESS_TUNING.md` before wiping runs.

### Triage tools

```bash
# TUI / one-shot — substring id under games/traces/ only:
.venv/bin/python scripts/enrich_trace.py <session-id> --timeline

# Tune batch — full path required (or label stem; see enrich_trace --help):
.venv/bin/python scripts/enrich_trace.py games/tune_serial10/run_XX/traces/01_label__run_....jsonl --timeline

.venv/bin/python eval/tune_overnight_monitor.py --out-dir games/tune_serial10/run_XX
tail -f games/tune_serial10/run_XX/overnight.log
```

---

## 3. Curated games — read-only samples

- **`games/regular/`** only — hand-promoted wins, tracked in git.
- Use `/goodgame` to preserve a winner.

---

## 4. Which doc when + trace → fix loop

| Task | Read |
|------|------|
| Commands, env, architecture | `DEV.md` |
| **Tests, scripts, what each suite guards** | **`TEST.md`** |
| Tune harness / traps / batch learnings | `HARNESS_TUNING.md` |
| Trace grep workflow | `HARNESS_DEBUG.md` |
| Serial / overnight eval workflow | **`eval/OPERATIONS.md`** · `eval/PARALLEL_MLX_TESTING.md` (oMLX / mlx-server parallel) |
| Human onboarding | `README.md` |

### Trace evidence → code (canonical loop)

1. **Timeline:** `enrich_trace.py <full-path-or-stem> --timeline`
2. **Classify:** `failure_class` on failed `iter_summary` (`HARNESS_DEBUG.md`)
3. **Route:**

| `failure_class` | First place to edit |
|-----------------|---------------------|
| `harness_bug` | `tools.py` gates · `agent_*.py` loop wiring |
| `memory_gap` | `memory/playbook.jsonl`, skeletons, outlines |
| `local_llm_limit` | `prompts_v1.py`, `agent_compaction.py`, `backend.py` sampling |

4. **Verify:** targeted pytest from `TEST.md` / `eval/OPERATIONS.md`
5. **Persist:** durable trap → `HARNESS_TUNING.md` + optional playbook bullet; ephemeral notes → `triage.md` then OPERATIONS snapshot

**Never** edit `games/*.html` as source — tune harness/memory and re-run.

---

## 5. Cleanup
