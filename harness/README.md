# The program

[chat.py](../chat.py) and [coder.py](../coder.py) start it. `agent.py` runs one game from request to finished page. The other files each do one job.

| Job | Files |
|---|---|
| Run a game build | `agent.py`, `agent_stream.py` (reads the model's answer), `patches.py` (applies edits), `agent_compaction.py` (keeps the context small), `agent_helpers.py` |
| Talk to models | `backend.py`, `ollama_io.py`, `fast_qwen.py` (fast engine), `mlx_cluster_launcher.py`, `gpu_status.py` |
| Word the requests | `prompts_v1.py`, `agent_prompts.py`, `game_guidance.py`, `modality.py` (2D, 3D or wireframe) |
| Use what it knows | `memory.py`, `agent_memory.py`, `prompt_library.py`, `repair_strategies.py`, `asset_library.py` |
| Repair the first version (`/mend`) | `first_draft.py`, `glance.py` (short look), `quiet.js`, `look.js`, `scene.js`, `space.js` (what the look counts), `live_check.py`, `live_check.js` (syntax while writing), `quick_build.py` (`/quick`) |
| Test in a browser | `tools.py`, `agent_gates.py`, `agent_probes.py`, `agent_critic.py`, `vision_judge.py`, `player_review.py`, `scene_review.py`, `campaign_review.py`, `art_evidence.js`, `system_tests.py` |
| Your feedback and documents | `agent_feedback.py`, `document_refs.py`, `document_review.py`, `prompt_references.py` |
| Art, sound and video | `agent_assets.py`, `assets.py`, `sprite_batch.py`, `sounds.py`, `videos.py`, `media_cache.py`, `portable_media.py` |
| Shared tools, AI inside games | `studio_workflow.py`, `browser_ai_support.py`, `browser_game_host.py` |
| Save and continue | `session_progress.py`, `durable_files.py` |
| Game library and help | `game_portal.py`, `game_portal.html`, `game_links.py`, `goodgame.py`, `tui_help.py` |
| P800 board | `p800.py`, `p800_library.py`, `p800_sprites.py` |
| Names for a fork | `overlay_identity.py` |

New code goes into the file for its job, not into `agent.py`. [Development guide](../docs/DEV.md) · [Why a game failed](../docs/HARNESS_DEBUG.md)
