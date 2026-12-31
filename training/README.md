# Training small models

Optional. Nothing here is needed to make games.

| Start | Does |
|---|---|
| `./start.sh` | Trains an add-on (LoRA) for a model you have, with a progress page |
| `./start.sh small` | Trains a small HTML and JavaScript model from [small](small/) |

- `ingest.py`, `rows.py`, `rebuild_corpus.py`, `synth_html.py`, `expand_ideas.py` prepare the training text.
- `train_lora.py`, `run_slices.py` train. `serve_progress.py` and `progress.html` show the progress.
- [checkpoints](checkpoints/) holds the published results, `sync_latest_checkpoints.py` copies new ones there.

[TRAINING.md](TRAINING.md) has the full reference. Training text and most checkpoints live outside this project.
