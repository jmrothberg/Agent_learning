# Browser game

[Play](https://jmrothberg.github.io/Agent_learning/regular/jmrs-colossal-cave/) · [Controls](../#start-exploring) · [Local AI](browser_ai/) · [Voice](voice/)

[game.js](game.js) connects the [Three.js](three-LICENSE) scene to the [engine](../engine/). [intent.mjs](intent.mjs) interprets commands. [atlas.mjs](atlas.mjs) and [illuminations.mjs](illuminations.mjs) draw the explored cave.

## Test and publish

Run these checks from the [game folder](../).

- `node test_adventure.mjs` checks commands, puzzles, map recovery and routes with the WebAssembly engine.
- `../../../.venv/bin/python verify.py` checks the running desktop game. Append the [public URL](https://jmrothberg.github.io/Agent_learning/regular/jmrs-colossal-cave/) to check the live game instead.

After pushing tested changes to `main`, maintainers run `../../../.venv/bin/python publish.py` from the game folder to deploy this site and refresh the game library.
