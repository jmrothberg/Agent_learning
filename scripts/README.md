# Setup and maintenance tools

Use `setup.sh` for installation and `update.sh` to pull the latest `main` into this checkout. This folder also contains asset tools, trace inspection, and smoke checks. See [GLM cluster operations](GLM_CLUSTER.md) for the two-Mac setup.

`build_game_index.py` refreshes the local launcher. `stage_game_catalog.py` takes an empty directory and copies the launcher, its approved games, and the files they need into it for the `gh-pages` branch.

### Publish /800png games

Keep each verified board package in its own folder under `goodgame/800png-*/`. Include the uppercase `.HTML`, matching `.ARTX`, and any `.WAV` files. Then run `.venv/bin/python scripts/stage_p800_catalog.py --publish`. The command refreshes the existing GitHub Pages library, creates a browser player and storage ZIP from each package, and makes a single bootable FAT32 image ZIP with all current titles. Pass a local output directory in place of `--publish` to preview the generated site.
