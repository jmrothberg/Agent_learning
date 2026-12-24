# Open Adventure 1.12

Will Crowther and Don Woods created Adventure. Eric S. Raymond maintains [Open Adventure](COPYING). The C interpreter controls movement, objects, puzzles, hazards and scoring. [bridge.c](bridge.c) sends game state to the 3D client.

From the [game folder](../), run `sh engine/build.sh` for desktop or `sh engine/build-web.sh` with Emscripten for the browser. After editing [adventure.yaml](adventure.yaml), regenerate the dungeon with `make_dungeon.py` from this folder and run `export_world.py` from the game folder.

[License](COPYING) · [Walkthrough used for testing](endgame428.log)
