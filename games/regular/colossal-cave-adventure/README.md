# Colossal Cave Adventure — 3D

**[▶ Play Colossal Cave Adventure](https://jmrothberg.github.io/Agent_learning/regular/colossal-cave-adventure/)　·　[Share on X](https://twitter.com/intent/tweet?text=Play%20Colossal%20Cave%20Adventure%20in%20your%20browser.%20Agent_learning%20built%20this%20adaptation%20with%20Qwen4%2C%20and%20LFM3%20runs%20in%20the%20browser%20to%20interpret%20your%20commands.&url=https%3A%2F%2Fjmrothberg.github.io%2FAgent_learning%2Fregular%2Fcolossal-cave-adventure%2F)　·　[Share on LinkedIn](https://www.linkedin.com/sharing/share-offsite/?url=https%3A%2F%2Fjmrothberg.github.io%2FAgent_learning%2Fregular%2Fcolossal-cave-adventure%2F)**

Follow the stream, find the keys and bring 100 points of treasure back to the brick building. Use the arrow keys, click objects or type a command like “turn on the lantern.”

For natural-language commands, use Chrome with WebGPU. The first visit downloads the LFM3 model from Hugging Face. It runs in your browser.

## About the game

Agent_learning used prompt 68, Qwen4 35B and the original Open Adventure 1.12 world data to build this shorter adaptation. It includes a selection of the original locations and puzzles. The scoring and map differ from the full adventure.

In a browser playthrough, the player collected the keys and lantern, opened the grate, used the bird to get past the snake and returned with 150 points of treasure in 29 turns. The final score and victory message agreed.

## Credits

Based on Open Adventure by Will Crowther, Don Woods and Eric S. Raymond. See the [BSD license and attribution](OPEN-ADVENTURE-LICENSE.txt). The browser runtime includes [WebLLM](browser_ai/web-llm-LICENSE) and uses [LFM3](browser_ai/LFM-LICENSE.txt).
