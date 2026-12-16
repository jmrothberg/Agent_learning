# Setup and maintenance tools

Use `setup.sh` for installation and `update.sh` to pull the latest `main` into this checkout. This folder also contains asset tools, trace inspection, and smoke checks. See [GLM cluster operations](GLM_CLUSTER.md) for the two-Mac setup.

`build_game_index.py` builds the publication list. `stage_game_catalog.py` takes an empty directory and copies the launcher, its selected games, and the files they need into it for the `gh-pages` branch.

### Publish games

Use **Submit** beside **Play** in a batch room. The Mac link opens `submit_game.py`. It needs Git push access to Agent_learning. For P800, keep `JMR-JS-CSS-FPGA-COMPUTER` next to this checkout with push access too. Its release tools compile and check the full simulator card before publishing. No hardware is written. A conflicting card filename stops publication.

The publisher stages only the selected release and catalog changes in temporary Git indexes. The two repositories and Pages branch push separately. If interrupted, check the links and resubmit the same release to finish. A clean checkout at the previous revision advances automatically.

### Manual library maintenance

- `games/p800/<game>/` holds the verified uppercase `.HTML`, matching `.ARTX`, and any `.WAV` files.
- `games/regular/<game>/` holds the verified browser `index.html` and any relative assets.

Commit and push the package files to `main`, then use `/publish` in chat or run `.venv/bin/python scripts/stage_p800_catalog.py --publish`. Use `/publish 800png` or `/publish regular` to update one library. The shell equivalent adds `--kind 800png` or `--kind regular`. Use a local output directory in place of `--publish` to preview the selected library.

The published [game library](https://jmrothberg.github.io/Agent_learning/games/) pairs regular and P800 Chrome versions by catalog number. Each publish refreshes the ratings from the saved harness results on this machine and keeps the published snapshot available to other checkouts. The P800 and regular landing pages open with their version selected. The FPGA disk and individual storage downloads are under [P800 storage files](https://jmrothberg.github.io/Agent_learning/800png/storage.html).

Use `.venv/bin/python scripts/stage_p800_catalog.py --publish --kind launcher` to refresh links and ratings. Green requires a review in `games/browser-reviews.json` tied to the played revision. Record the control used and what visibly changed. For a first-person game, check that walking approaches a landmark and turning reveals another wall.
