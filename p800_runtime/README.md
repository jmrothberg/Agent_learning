# P800 for Agent_learning

The Mac and Linux versions of `/800png` use this folder for the KU5P compiler, hardware model, resident Toolbox, Finder and browser player. Keep it beside `p800.py` when copying Agent_learning. The FPGA project is only needed when you want to transfer a game to the board.

## What the current board supports

Target Rev C bitstream `0365efa5…` and Toolbox `8e0e8657`. Use one 800 × 600 canvas. The menu owns the first 22 rows. The exporter binds sprites, supplies missing session defaults and checks the five-line About box.

- **Ordinary scripts** can call the native Math and Number functions, use hardware exceptions and allocate all eight typed array types. For large maps, allocate once and reuse buffers. The compiler can handle extra locals and extra arguments to direct named functions.
- **Memory** supports wider records and more than 960 live objects. Use `new Array(n)` for large mixed collections up to 65,535 elements. The 1,024-element on-chip rows and 64-field object slots describe fast storage. HyperRAM has separate limits for data, descriptors and artwork.
- **Versioned logic** adds destructuring, spread, collection callbacks and `Set`. Use the [script guide](P800.md#javascript-by-script-block) to choose a block and [the allocation guide](https://github.com/jmrothberg/JMR-JS-CSS-FPGA-COMPUTER/blob/main/P800_HEAP_BUILD.md) to size buffers.

## Run a game

From the top of Agent_learning, run `./scripts/setup.sh` for a fresh install. On an existing install, run `.venv/bin/python -m pip install -r requirements.txt` to pick up the JavaScript parser. Then start `.venv/bin/python chat.py`.

1. Enter `/800png` (alias `/png800`), then `/new <game description>`.
2. The agent compiles the game, runs its first frames on the hardware model and opens the playable `.p800.html` preview. Gameplay probes use Google Chrome when installed or the Chromium browser installed by setup. Use `/open` or double-click `games/<title>.p800.html` to reopen the preview.
3. Copy the verified uppercase `.HTML`, matching `.ARTX` if present and referenced `.WAV` files into the FPGA project's `storage/`. For a direct microSD transfer in the FPGA host GUI, press **F8**, choose **KU5P microSD over FT2232 JTAG → Host file**, then select the uppercase `.HTML`.

Both repositories now include the shared compiler fixes. See the [FPGA compiler handoff](../docs/FPGA_COMPILER.md) for the matching board release and standalone compiler limits.

Use `/800png` for FPGA games. Legacy browser sizes are outside the board format.

## Test the runtime

From the top of Agent_learning, run `.venv/bin/python -m pytest tests/test_p800.py -q`. This exercises the compiler, model, browser preview and board-file export.

For game authors, [P800.md](P800.md) covers the native JavaScript commands, the menu-safe play area, asset limits, gameplay probes and differences between the preview and the board.
