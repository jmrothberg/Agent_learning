# JMR's colossal cave

[**Play JMR's colossal cave**](https://jmrothberg.github.io/Agent_learning/regular/jmrs-colossal-cave/) · [Share on X](https://twitter.com/intent/tweet?text=Play%20JMR%E2%80%99s%20colossal%20cave.%20Explore%20the%20original%20Colossal%20Cave%20Adventure%20in%203D%20and%20talk%20to%20characters%20who%20remember%20you.&url=https%3A%2F%2Fjmrothberg.github.io%2FAgent_learning%2Fregular%2Fjmrs-colossal-cave%2F) · [Share on LinkedIn](https://www.linkedin.com/sharing/share-offsite/?url=https%3A%2F%2Fjmrothberg.github.io%2FAgent_learning%2Fregular%2Fjmrs-colossal-cave%2F) · [Upgrade the LLM](#upgrade-the-llm)

Follow the stream to the steel grate. Get the bird past the snake. Bring the treasures home. **The original Colossal Cave Adventure rules still decide what happens.** This is the 430-point Crowther and Woods adventure as preserved in Open Adventure 1.12, with first-person 3D graphics, animated characters and sound.

[![A lantern illuminates the dragon in the Secret Canyon](site/share.jpg)](https://jmrothberg.github.io/Agent_learning/regular/jmrs-colossal-cave/)

The original engine runs the map, puzzles, objects, hazards, scoring and endgame. You can still type the classic commands and magic words. The new graphics interpret the room descriptions. Walking through a passage can take you to a new scene.

**Talk to the cave.** A small language model runs on your device. It helps interpret everyday phrasing and lets characters answer in their own voices. Each character keeps separate memories of your name, things you tell them and recent conversations. Introduce yourself with `ask Echo my name is Sam`, then try `ask Echo do you remember me?`. Save with **P** to keep those memories between visits. Character dialogue can be imperfect. Only the game engine can move a treasure or award points.

## Play in a browser

[Open the game](https://jmrothberg.github.io/Agent_learning/regular/jmrs-colossal-cave/) in a recent browser with WebGL 2. Play immediately with classic commands, or check **Local AI dialogue & commands** before you start. The optional model needs WebGPU with `shader-f16` and downloads about **1.86 GB** from Hugging Face on first use. Inference happens in your browser. Your commands and conversations stay on your device. Saves belong to the browser profile and site where you played. The public and desktop versions have separate saves.

## Play from this checkout

Run `./setup.sh` from the Agent_learning root once to prepare the environment and default browser model. On a Mac, double-click **JMR's colossal cave.command** in this folder. Leave the Terminal window open while playing. The launcher uses the Agent_learning virtual environment, runs the original 1.12 Adventure interpreter on this Mac, and opens the game in Chrome. The port stays the same so the browser can find a saved game next time.

## Talk and listen

Two buttons sit above the command box. Use either one or both. Press **Escape** first if the mouse is captured.

- **Mic off / on** (**V**) lets you speak commands or questions. Allow microphone access, wait for **Listening**, then say “Go east” or “Ask Echo for a hint.” Watch **You · Live** above the mic button as you speak. The words can change as Whisper hears more. Pause to send the final version. The **You** line stays visible alongside the reply. Switch the mic off mid-sentence to cancel. It keeps listening until you switch it off or hide the tab.
- **Speech off / on** (**R**) reads room descriptions and action results with an installed English narrator. Kokoro gives Echo, the bird, snake, troll, dragon, bear and dwarf their own voices. The game remembers this preference. The mic pauses during playback, so wait until the game finishes speaking before you answer.
- **Effects** (**M**) controls environmental sounds independently.

The microphone starts off. English speech recognition runs locally with [Whisper Tiny](site/voice/whisper-LICENSE), [Transformers.js](site/voice/transformers-LICENSE) and [ONNX Runtime](site/voice/onnx-LICENSE). On the public site the first mic use loads about 65 MB. The desktop copy includes those files. Audio stays in your browser. Both voice controls work without enabling LFM3.

**Try a conversation.** Say “Echo, my name is Sam,” followed by “Echo, my favorite color is violet.” Ask “Echo, what sound do you love most?” Then try “Echo, do you remember my favorite color?” You can address a nearby character by name or select **Talk** and speak a question. A manual save includes each character’s memories. LFM3 can improvise dialogue, but only Adventure can change the world or the score. Hints use the cave’s own game state.

**Voice files.** The game uses the microphone, character memory and Kokoro speech systems adapted from my browser adventure. Common character lines have recordings. For new dialogue, the Mac launcher uses Kokoro MLX in `~/Diffusion_Models/audio/Kokoro-82M-bf16` when installed. The public page loads the quantized Kokoro model from Hugging Face on the first custom spoken reply (roughly 90 MB) and synthesizes it in a local worker. An installed English voice serves as a fallback. [Kokoro JS license](site/voice/kokoro-LICENSE).

## Explore in your own words

You can type or speak. Try **“Enter the building and take all objects on the table.”** The room, surfaces, items, inventory and exits determine what is available. A group request spends a normal game turn for each attempted action. Questions and hazards can interrupt a sequence.

| Try saying | What happens |
| --- | --- |
| “What’s on the table?” | Lists items on the table without spending a turn. |
| “Pick up everything except the food.” | Collects matching loose items in this room. |
| “Drop the keys and the lantern.” | Tries the named items together. |
| “Drink water then fill your water bottle.” | Uses the bottle twice. The cave decides whether there is a water source. |
| “Take the lamp and turn it on.” | Resolves “it” against the last object. |
| “Who can I talk to?” | Lists Echo and the characters nearby. |
| “Show the map.” | Opens your illustrated record of explored rooms. |
| “How do I get back to the well house?” | Opens Help with a return route if you’ve visited it. |

The interpreter checks classic commands and familiar phrases first. For other wording, LFM3 chooses among actions for the current room, including landmarks and object interactions. Confirm a suggested action with **Yes** or reject it with **No**. Use a slash to address the original parser directly.

**Map (M)** draws your discoveries on parchment. Look for your red marker and the footsteps on the most recent passage. Drag, zoom, select a landmark or choose **Find me**. The drawing is schematic. Some passages in the original cave are one-way or change with circumstances.

**Help (H)** contains hints and return directions. Choose a destination you’ve visited. Follow one step at a time. An asterisk marks a reverse exit you have yet to try. The original engine still checks locks, light, hazards and inventory.

**Journal (J)** shows the room, possible actions, nearby speakers, your words and the engine’s replies. **Save journal as text** downloads a local record for review. **P → Save** preserves it with your game. Older saves can recover the map from past commands, but they do not contain the full text of past requests.

## First expedition

Walk through the doorway. Take the keys and lantern, light it, then walk out and follow the stream south. A compass shows which way you face. Click a nearby object or press E while facing it. Your goal is to bring treasures back to the well house and drop them there.

| Control | Action |
| --- | --- |
| W A S D, ↑ ↓ | Walk or strafe |
| Shift | Sprint |
| Drag, ← →, I K | Look around |
| F, Escape | Capture or release mouse |
| E, Space, click | Interact |
| L | Switch the lantern on or off |
| Enter | Type a command or question |
| J or Tab | Journal, paths, objects and clues |
| P | Save, restore, restart |
| V, R | Toggle microphone or spoken replies |
| M | Illustrated map |
| H | Help and return directions |
| Shift + M | Toggle environmental sounds |

Try “take the lantern”, “turn the light on”, “ask bird what scares you?” or “ask Echo for a hint”. Introduce yourself to a creature with “ask bird my name is Jonathan”. You can ask about earlier conversations. A second request for a clue can reveal more. Model suggestions that require interpretation appear for confirmation. Type a slash before a classic command to send it directly to Adventure.

Manual saves include the sequence of commands, view direction, position, route and character memories. Use Continue in the same Chrome profile to resume.

## Upgrade the LLM

The browser model is independent of the larger model you use to write code. The game currently uses [LFM3 1.7B](https://huggingface.co/mlc-ai/LFM3-1.7B-q8f16_1-MLC/tree/da27f38fd202a66dcba74a3ac74d0f6c2be0ad5a). To try a faster or more capable model, leave the Adventure engine and saved games alone.

1. **Choose a browser build.** Find a WebLLM-compatible MLC chat model with a matching WebGPU `.wasm` library. Check its device memory, first download size and license. An MLX or GGUF file alone cannot run in this player.
2. **Install the matching library.** Put the model library and its license in [site/browser_ai](site/browser_ai/). Keep the old files until testing passes. If the model needs newer WebLLM, update `webllm.js` and its notices together. Leave `site/adventure.wasm` alone. That file runs the game rules.
3. **Edit only the model block in [settings.mjs](site/browser_ai/settings.mjs).** Use a distinct model ID to avoid reusing cached weights. Keep `dialogue` and `choose` enabled.

   | Field | What to enter |
   | --- | --- |
   | `id` | Model identifier ending in `-MLC`. This also names the desktop model folder. |
   | `repo`, `revision` | Public Hugging Face `owner/repository` and the exact commit hash for the weights |
   | `wasm` | Exact filename of the matching WebGPU library beside the settings file |
   | `context`, `features` | Supported context length and required WebGPU features for this build |
   | `label`, `download` | Short model name and actual download size shown to players |

4. **For the desktop launcher**, mirror the pinned build under `~/Browser_Models/<id>/resolve/main/`. Include the chat config, tokenizer, parameter index and every listed weight shard. After verifying the files, write the exact revision hash into a plain text file named `ready` in that directory. The launcher checks this before loading. The setup script installs the default model only. Public players fetch the pinned revision automatically.
5. **Test before publishing.** Reload the game, enable AI and check for the new model’s ready label. Test an indirect request in the well house, a conversation, name recall after saving and restoring, and classic commands with AI off. Compare response speed on the slowest device you support. If it fails, restore the previous settings and matching runtime files.
6. **Publish the tested version.** Commit the changes on `main`. From this folder, a maintainer with push access can run `../../../.venv/bin/python publish.py` to update the existing GitHub Pages site and directory. Keep model weights outside Git. Updating the source alone does not replace the live game.

## Engine and verification

[Open Adventure 1.12](engine/COPYING) preserves the work of Will Crowther and Don Woods, maintained by Eric S. Raymond. The bridge exchanges commands and game state with the renderer. A fixed seed allows saves to replay. The desktop launcher builds the C interpreter with the system compiler. The public site uses the same sources compiled to WebAssembly. To rebuild after a C change, activate Emscripten (tested with 7.0.5) and run `sh engine/build-web.sh`.

Run `node test_adventure.mjs` from this directory to check grouped commands, gates, map recovery and return paths using the WebAssembly interpreter. With the launcher running, run `../../../.venv/bin/python verify.py` here. Append the [live game URL](https://jmrothberg.github.io/Agent_learning/regular/jmrs-colossal-cave/) to test the hosted build instead. The [original walkthrough](engine/endgame428.log) exercises 469 inputs through the browser UI and finishes with 428 out of 430 points in 467 turns.

The Blender source and scene export script are included. Run Blender in background mode with `forge.py` from this directory to regenerate the models. Rendering uses [Three.js](site/three-LICENSE), with character rigs, materials and dialogue memory adapted from my browser adventure. See the [WebLLM](site/browser_ai/web-llm-LICENSE) and [LFM](site/browser_ai/LFM-LICENSE.txt) notices.
