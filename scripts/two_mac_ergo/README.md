# Ergo on two Macs

Select Ergo with `/models`. Both Macs load the same checkpoint from `~/MLX_Models/Ergo-mlx-mxfp4` and split the layers across the two GPUs.

* Standalone requests use DSpark draft tokens verified by Ergo.
* A suite or `/batch` holds a shared file lock on the host. New requests use MLX-LM continuous batching while any runner owns the lock. Six games can decode with one additional edit. The server processes one prompt at a time and moves interactive edits ahead of waiting suite prompts.
* The host broadcasts the schedule and selected tokens to the worker. Each schedule has its own prefix cache. Closing the final runner releases the lock, even if the process crashes.
* The batch decoder evaluates position counters every 64 steps. Ergo's full-attention layers do not consume these counters. Without periodic evaluation, MLX keeps pending additions alive across successive requests.

The adapter targets MLX 0.32.5 and MLX-LM 0.32.2. On both Macs install the four `ergo_*.py` files beside the existing launcher in `~/.local/share/amazon-ergo/` and install `serve.py` there as `serve-tensor.py`. Reload the paired server once when idle after changing the adapter. Normal mode changes never require a restart. Check the host's `cluster.log` for the active sequence count or DSpark activity.
