# Game-writing guidance

prompt_library.jsonl holds numbered game requests. implementation_outlines.jsonl gives the local writer class-specific plans and P800 examples. The other JSONL files cover components, art, feedback and playtests.

The harness matches each game to a class using its visual playtest recipe and description. In `implementation_outlines.jsonl`, `recipe.browser_tools` gives optional add-on advice for browser builds, such as capsule collision for complex 3D levels and GLB loading for animated models. `/800png` uses the class's `p800` entry for the FPGA. `/640` and `/640png` also skip the browser add-on advice.
