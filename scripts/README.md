# Setup and maintenance tools

Use `setup.sh` for installation and `update.sh` to pull the latest `main` into this checkout. This folder also contains asset tools, trace inspection, and smoke checks. See [GLM cluster operations](GLM_CLUSTER.md) for the two-Mac setup.

`build_game_index.py` refreshes the local launcher. `stage_game_catalog.py` takes an empty directory and copies the launcher, its approved games, and the files they need into it for the `gh-pages` branch.
