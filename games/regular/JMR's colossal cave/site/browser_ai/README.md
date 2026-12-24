# Browser AI

[game_ai.mjs](game_ai.mjs) handles conversation and action selection. [inference.mjs](inference.mjs) runs LFM3 1.7B locally through WebLLM. The [engine](../../engine/) decides which actions succeed.

## Change the model

1. Choose an MLC chat build compatible with WebLLM and the target GPU. Put its matching WebGPU `.wasm` and license here. Keep `../adventure.wasm` intact. It runs the game rules.
2. In [settings.mjs](settings.mjs), set `id` (ending in `-MLC`), Hugging Face `repo`, exact commit `revision`, library filename `wasm`, `features`, `context`, `label` and `download`. Keep both `choose` and `dialogue`. Update `webllm.js` and its notices together if needed.
3. Public play fetches the pinned revision. For desktop, copy its chat config, tokenizer, parameter index and every indexed shard into `~/Browser_Models/<id>/resolve/main/`. Verify the files, then write the revision hash into `ready` there. Setup installs the default model only. Keep weights outside Git.
4. Reload, confirm the model label and test a grouped request, name recall after restoring a save and classic commands with AI off. Keep the previous settings and library until those checks pass.

[WebLLM license](web-llm-LICENSE) · [LFM license](LFM-LICENSE.txt) · [Release checks](../)
