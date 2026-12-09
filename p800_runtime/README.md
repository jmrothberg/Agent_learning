# P800 for Agent_learning

The Mac and Linux versions of `/800png` use this folder for the KU5P compiler, hardware model, resident Toolbox, Finder and browser player. Keep it beside `p800.py` when copying Agent_learning. The FPGA project is only needed when you want to transfer a game to the board.

Install the matching KU5P bitstream and disk for the 16 MiB art bank. The bundled compiler handles dense grids, fixed records and extra arguments on direct calls. The exporter wraps About text to five lines and reports overflow before launch.

The default model assumes the next heap build with 1,024 elements per ordinary array and 64 fields per ordinary object. The published bitstream still has 255 and 32. [FPGA build instructions](https://github.com/jmrothberg/JMR-JS-CSS-FPGA-COMPUTER/blob/main/P800_HEAP_BUILD.md)

## Run a game

From the top of Agent_learning, run `./scripts/setup.sh` for a fresh install. On an existing install, run `.venv/bin/python -m pip install -r requirements.txt` to pick up the JavaScript parser. Then start `.venv/bin/python chat.py`.

1. Enter `/800png` (alias `/png800`), then `/new <game description>`.
2. The agent compiles the game, runs its first frames on the hardware model and opens the playable `.p800.html` preview. Gameplay probes use Google Chrome when installed or the Chromium browser installed by setup. Use `/open` or double-click `games/<title>.p800.html` to reopen the preview.
3. To transfer a game, copy the uppercase HTML, ARTX and referenced WAV files from `games/<title>/` into the FPGA project's top-level `storage/`. For a direct microSD update with the card in the board, follow the [F8 Host file instructions](../README.md#open-your-games).

Select `/media on`, `/640` or `/640png` before the next `/new` to leave P800 mode.

## Test the runtime

From the top of Agent_learning, run `.venv/bin/python -m pytest tests/test_p800.py -q`. This exercises the compiler, model, browser preview and board-file export.

For game authors, [P800.md](P800.md) covers the native JavaScript commands, the menu-safe play area, asset limits, gameplay probes and differences between the preview and the board.
