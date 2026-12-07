# Game-writing guidance

prompt_library.jsonl holds numbered game requests. implementation_outlines.jsonl gives the local writer class-specific plans and P800 examples. The other JSONL files cover components, art, feedback and playtests.

For `/games`, put the full game in `prompt` once. Include the actual controls, interactions, progression, failure and recovery rules, visual cues and any required layout or checks. Both regular and `/800png` receive that text verbatim. Use `browser_delivery` and `p800_delivery` only for platform-specific rendering, media and input adapters. Use `effective_prompt` to assemble the selected target. The older 640 modes still use `prompt_640`.

The harness matches each game to a class using its visual playtest recipe and description. In `implementation_outlines.jsonl`, `recipe.browser_tools` gives optional add-on advice for browser builds, such as capsule collision for complex 3D levels and GLB loading for animated models. `/800png` uses the class's `p800` entry for the FPGA. `/640` and `/640png` also skip the browser add-on advice.
