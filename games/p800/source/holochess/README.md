# HoloChess

Amazon Ergo wrote this 800png game in Agent_learning. This folder contains the original source and a standalone Chrome draft. **The FPGA build is unverified.**

## Play in Chrome

Open [CHESS-chrome.p800.html](CHESS-chrome.p800.html) locally. Press Enter, select a light piece and click its destination. The opening pawn move and computer reply were verified in Chrome. A full match has not been checked.

## FPGA inputs

Keep [CHESS.html](CHESS.html), [the sprite atlas](CHESS.p800-atlas.json) and all three PNG sheets together. The source matches the model's saved snapshot byte for byte.

The board preflight stopped at the sprite binding in [line 773](CHESS.html#L773). The game assembles each sprite address at runtime. The packer looks for complete literal addresses to confirm the artwork bindings. A separate warning concerns the drawing script reading collections returned by versioned game logic.

There is no validated board package in this folder. The Chrome draft is for browser testing only. Use the [P800 transfer guide](../../../../p800_runtime/README.md) after board validation produces a matching HTML and ARTX pair.

Source SHA-256 `976aad5ea21c95994c2b6ce2d20f8d4804123a4df4c0ce770ca6d457f6a0895e`
