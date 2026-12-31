# Setup, media tools and publishing

| Job | Files |
|---|---|
| Install and update | `setup.sh` (called by [../setup.sh](../setup.sh)), `update.sh`, `install_diffuser.sh`, `setup_media_weights.py`, `requirements*.txt` |
| Art, sound and video | `Asset Studio.command` with `asset_studio.py` and `.html`, `build_stock_sounds.py`, `generate_video.py`, `play_folder.py` |
| Publish games ([guide](../docs/PUBLISHING.md)) | `submit_game.py`, `stage_p800_catalog.py`, `stage_game_catalog.py`, `browser_launcher.py` and `.html`, `build_game_index.py` |
| Read or forget a run | `enrich_trace.py` (timeline), `credit_bullets.py` (which lessons helped), `forget_session.py` |
| Model servers | `serve_qwen4_ada.sh` (Ubuntu), [GLM_CLUSTER.md](GLM_CLUSTER.md) and [two_mac_ergo](two_mac_ergo/) (two Macs), `deepseek_local.py` |
| Check one part by hand | `_smoke_doom.py` (pictures), `_smoke_audio.py` (sound), `_smoke_img2img.py` (animation), `_smoke_asset_decode_settle.py` (browser), `smoke_vlm_facing_sanity.py` (vision), `smoke_cloud_backends.py` (cloud) |
| Old 640 mode | `gen_prompt_640_library.py` refreshes its briefs |
