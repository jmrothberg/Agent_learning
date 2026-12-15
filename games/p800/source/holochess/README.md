# HoloChess

Amazon Ergo wrote this 800png game in Agent_learning. The program fits KU5P memory with 1,456 bytes free. **Runtime testing on the FPGA is still pending.**

## Install the precompiled test build

1. Download [HoloChess-KU5P.zip](HoloChess-KU5P.zip) and unzip it.
2. Power off the board. Mount the existing KU5P microSD card on your computer. Copy all three files from the ZIP to the top level of the card beside CARD.SYS. Keep the filenames CHESS.HTM, CHESS.ART and CHESS.JSH together.
3. Eject the card, reinsert it and start the board. Open CHESS in Finder.

This build targets [KU5P release 66c0074](https://github.com/jmrothberg/JMR-JS-CSS-FPGA-COMPUTER/tree/66c00743df6af4a2b0fce7ebd90494fd0e17e9d0). Use the supplied JSH. F8 **Host file** recompiles HTML with the installed compiler, which may produce an oversized image.

## Play in Chrome

Open [CHESS-chrome.p800.html](CHESS-chrome.p800.html) locally. Press Enter, select a light piece and click its destination. The opening pawn move and computer reply were verified in Chrome. A full match has not been checked.

## FPGA inputs

Keep [CHESS.html](CHESS.html), [the sprite atlas](CHESS.p800-atlas.json) and all three PNG sheets together. The source matches the model's saved snapshot byte for byte.

Agent_learning prepares the desktop session and packs the three sprite sheets. The test build uses the FPGA release compiler with the [compiler size optimization](../../../../docs/KU5P_COMPACT.patch). The unmodified release loader accepted the program format and the resident Toolbox matched. The first hardware test should check pawn selection, legal destinations and the computer reply. Collections shared between logic and drawing scripts may behave differently on the board.

Source SHA-256 `976aad5ea21c95994c2b6ce2d20f8d4804123a4df4c0ce770ca6d457f6a0895e`
