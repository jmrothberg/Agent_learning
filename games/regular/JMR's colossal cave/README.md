# JMR's colossal cave

[**Play JMR's colossal cave**](https://jmrothberg.github.io/Agent_learning/regular/jmrs-colossal-cave/) · [Share on X](https://twitter.com/intent/tweet?text=Play%20JMR%E2%80%99s%20colossal%20cave.%20Explore%20the%20original%20Colossal%20Cave%20Adventure%20in%203D%20and%20talk%20to%20characters%20who%20remember%20you.&url=https%3A%2F%2Fjmrothberg.github.io%2FAgent_learning%2Fregular%2Fjmrs-colossal-cave%2F) · [Share on LinkedIn](https://www.linkedin.com/sharing/share-offsite/?url=https%3A%2F%2Fjmrothberg.github.io%2FAgent_learning%2Fregular%2Fjmrs-colossal-cave%2F) · [Upgrade the LLM](#upgrade-the-llm)

Explore **Colossal Cave Adventure** in first-person 3D. Find the treasures and bring them back to the well house. [Open Adventure 1.12](engine/) runs the original puzzles, passages, hazards and 430-point scoring.

[![The dragon in the Secret Canyon by lantern light](site/share.jpg)](https://jmrothberg.github.io/Agent_learning/regular/jmrs-colossal-cave/)

## Start exploring

Try **“Enter the building”**, then **“Take everything from the table except food.”** Each action uses the usual game rules and turns.

| Key | Action |
| --- | --- |
| W A S D or arrows | Move and turn. Drag to look around. |
| E or click · L | Interact · Switch lantern |
| Shift · F · Esc | Sprint · Capture mouse · Release mouse |
| Enter · V · R | Type · Toggle mic and live transcript · Toggle spoken replies |
| M · H | Explore the map · Get hints and directions back |
| J · P | Read or export the journal · Save or restore |
| Shift + M | Toggle environmental sounds |

The parchment map fills in as you explore. Drag to pan, zoom in or choose **Find me**. Footprints mark your last passage.

![Ten discoveries, with footsteps leading to the Bird Chamber](expedition-map.png)

## Talk to the characters

Ask **“Who can I talk to?”** Echo is always available. Tell Echo your name, meet the troll or question the dragon. Save with **P** to keep each character’s memories in this browser. Local and public games have separate saves.

Classic commands and [voice controls](site/voice/) work without the LLM. For flexible phrasing and conversation, enable **Local AI dialogue & commands**. LFM3 runs in your browser and needs WebGPU with `shader-f16` and a 1.86 GB first download.

On Mac, run `./setup.sh` in [Agent_learning](../../../) once, then double-click **JMR's colossal cave.command** here. Leave Terminal open to use the local model files.

## Upgrade the LLM

1. Choose a WebLLM-compatible chat model and its matching WebGPU library.
2. Update [settings.mjs](site/browser_ai/settings.mjs) and the local model files using the [model guide](site/browser_ai/).
3. Test commands, conversation and saved memories with the new model. Check classic play with AI off before [publishing](site/).
