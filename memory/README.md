# What the agent knows

One entry per line in each `.jsonl` file. Entries hold for a kind of game, never for one title. Titles belong only in the briefs.

| File | Holds |
|---|---|
| `prompt_library.jsonl` | The numbered game briefs behind `/games` |
| `implementation_outlines.jsonl` | A plan per kind of game, with tested code (`shape`) for the hard parts |
| `components.jsonl` | Ready-made code pieces |
| `playbook.jsonl` | Lessons for writing and repairing |
| `skeletons/` | [Starter pages](skeletons/) |
| `visual_playtests.jsonl`, `playtests.jsonl` | What to check in play |
| `asset_audits.jsonl`, `animation_audits.jsonl` | What to check in art and movement |
| `repair_strategies.jsonl` | Advice after a failed repair |
| `plan_nudges.jsonl`, `feedback_patterns.jsonl` | Hints for planning and for reading your feedback |
| `browser_tools.json` | Which browser library fits which kind of game |
| `browser_ai*.json*` | How a game uses an AI in the player's browser |
| `system_battery.jsonl` | Games for the full system test |
| `learned/`, `goals/`, `asset_library/` | Kept on your machine: lessons, outcomes and reusable art and sound |

## Rules for editing

- **Briefs:** write the full game once in `prompt`: controls, rules, progress, failure and what the player sees. Regular and `/800png` builds receive it word for word. Use `browser_delivery` and `p800_delivery` only for rendering, media and input. The old 640 modes use `prompt_640`.
- **Outlines:** `recipe.browser_tools` advises browser builds only and the `p800` entry is for the board. `recipe.shape` goes into the first request when it contains one of the `shape_words`, in `/mend` mode only.
- **Repair strategies:** each line has an `id`, `signals` and `advice`. Signals are `behavior`, `boundary`, `state`, `runtime`, `syntax`, `regression`, `repeat` and `always`. One match is enough. Name no game, model or expected answer. Advice never counts as a passed check.
