# Two-Mac models

## What is installed

The primary Mac runs chat and serves GLM on `http://127.0.0.1:8081`, reachable only from the primary. The worker runs its half of the calculation without opening a second HTTP server. MLX uses the two direct Thunderbolt cables for model traffic and an SSH key to start the worker. You do not type an SSH or administrator password during normal chat use.

The full 8-bit checkpoint uses about **790 GB of disk space on each Mac**. During use, each Mac holds roughly half the weights in unified memory, plus working memory. The server stays loaded so the next request can reuse it. Both Macs keep up to four prompt-cache entries so a short helper request can coexist with the coding conversation. When a later request starts with the same text, they can reuse that work. The cache clears when the server stops.

The cluster settings live in the repo’s local `.env` file, which Git ignores. The `MLX_CLUSTER_MODEL` name controls the picker entry. The URL, launcher, checkpoint path, startup log, and memory allowance use the other `MLX_CLUSTER_*` settings. The launcher, weights, and SSH key are stored outside this repo in the local Codex workspace. The worker’s weights are under `/Users/Shared/MLX/`. Keep the key and credentials out of Git.

## Using GLM in chat

Select **GLM-5.3-MLX-8bit** in the model picker. Chat starts the server and worker automatically, or connects to them if they are already running. If the server cannot be reached, chat reports the connection problem.

For corrections, chat gives GLM your request and the relevant current code. GLM reasons through the request before writing a patch. Chat reports any patch block it could not apply, even if the game's existing checks pass.

Ordinary corrections append to the existing conversation so the server can
reuse the earlier text. The trace records how many prompt tokens were reused.
Chat still applies its existing context limits for very long sessions.

## Using lossless DeepSeek in chat

Select **DeepSeek-V4.1-Flash-1017-Lossless** and send a message. Chat starts both Macs when the model files are ready. It waits for an active GLM request to finish before it frees GLM’s memory. Switching back to GLM follows the same rule. Each model reloads its weights when you switch back.

Lossless DeepSeek uses one direct Thunderbolt link for inference and about **512 GB of model files on each Mac**. Some weights on the main Mac share disk space with the existing Flash checkpoint. The **DeepSeek-V4.1-Flash-1017-oQ4e-mtp** picker entry is the single-Mac build.

The DeepSeek launcher uses mlx-serve’s batched decode with `--max-concurrent 6`. A single chat starts immediately. Overlapping requests can share decode steps across the pair. The startup log records the effective setting as `--max-concurrent=6, batched decode on`.

The DeepSeek picker name, local server address, launcher, and startup log are set by `MLX_DEEPSEEK_CLUSTER_*` in the private `.env` file. `MLX_CLUSTER_SWAP_LOCK` lets chat wait for an active request before switching models. The server waits for the worker to confirm it has the same checkpoint. Both Macs load the existing files from disk.

To disable DeepSeek, finish its current request, quit chat, and stop its launcher on the main Mac with `pkill -TERM -f '/deepseek-lossless/launch-deepseek-rdma[.]sh$'`. Remove the `MLX_DEEPSEEK_CLUSTER_*` lines from `.env` to remove its picker entry. The model files remain on disk.

## Amazon Ergo

Open **Start Agent.command** and type `/models` to select **Amazon-Ergo-1.1T-MXFP4**. The server listens at `http://127.0.0.1:8083`. Each Mac holds a full copy of the [pinned MXFP4 checkpoint](https://huggingface.co/ale-che/Ergo-mlx-mxfp4/tree/b6800e9a25e5785f792fdb77445bdb49cd8ac9a3). The worker processes the first 32 layers and the primary processes the last 32. This setup uses MLX 0.32.5, MLX-LM 0.32.2 and the [Ergo adapter](ergo/serve.py) on both machines. MLX uses JACCL over a direct Thunderbolt link. SSH starts the worker. Each prompt batch contains up to 128 tokens. The adapter keeps the weights resident on both Macs and finishes local GPU work before each transfer. These MLX settings apply only to Ergo.

Set the private `MLX_ERGO_CLUSTER_` variables in `.env`. Use `MODEL` for the picker name, `URL` for the loopback server, `CHECKPOINT` for the absolute primary model directory, `LAUNCHER` for the executable, `READY_FILE` for the verification marker and `STARTUP_LOG` for the server log. All three models share `MLX_CLUSTER_SWAP_LOCK`. The adapter expects `~/MLX_Downloads/Ergo-mlx-mxfp4` on the primary and `/Users/Shared/MLX/Ergo-mlx-mxfp4` on the worker.

The launcher starts both ranks with `mlx.launch` and a private JACCL host file. Keep it in the supervisor process group. Readiness requires both rank messages, the expected checkpoint and a healthy generation thread. A model listing alone cannot establish readiness. Chat checks ownership and active requests before replacing a failed server.

## Thunderbolt settings on both Macs

On both Macs, `/Library/LaunchDaemons/com.local.glm-thunderbolt.plist` restores two local Thunderbolt addresses if they are missing. It runs at boot and checks once a minute. It leaves the existing network services enabled. It does not power on the worker, change the firewall or sharing permissions, or start a model.

## Stop the GLM server

This ends current GLM requests and frees its memory. It leaves the checkpoint on disk, so selecting GLM can start it again. Do this after the GLM work you want to keep has finished. Quit chat first if it has a GLM start or request queued.

On the primary Mac, from the repo:

```sh
cluster_launcher="$(sed -n 's/^MLX_CLUSTER_LAUNCHER=//p' .env)"
cluster_home="$(cd "$(dirname "$cluster_launcher")/.." && pwd)"
worker_ssh="$(.venv/bin/python -c 'import json, sys; print(json.load(open(sys.argv[1]))["hosts"][1]["ssh"])' "$cluster_home/work/glm-tools/hosts.json")"

# Stop only this deployment's GLM processes on the primary and worker.
pkill -TERM -f '^/.*[Pp]ython[^ ]* -m mlx_lm server --model .*/glm53-rdma-tensor( |$)' || true
ssh -i "$cluster_home/work/glm-tools/worker_ed25519" \
  -o IdentitiesOnly=yes -o BatchMode=yes "$worker_ssh" \
  "pkill -TERM -f '^/.*[Pp]ython[^ ]* -m mlx_lm server --model /Users/Shared/MLX/GLM-5[.]3-MLX-8bit-tensor( |$)' || true"
```

The worker SSH address comes from the cluster host file. This stops GLM only. Other model servers and macOS services are separate.

## Disable automatic startup

1. Quit chat and stop GLM using the steps above.
2. In the primary’s local `.env`, remove or comment out the `MLX_CLUSTER_*` lines. This removes GLM’s special picker entry and automatic startup. The rest of the models can still be selected.
3. To also stop macOS from restoring the Thunderbolt addresses, run these two commands **on each Mac**. They need that Mac’s administrator password. An error from the first command can mean the service is already stopped.

   ```sh
   sudo launchctl bootout system/com.local.glm-thunderbolt
   sudo rm -f /Library/LaunchDaemons/com.local.glm-thunderbolt.plist
   ```

The current addresses expire at the next reboot. If you want to remove them immediately, run only the two commands for the Mac you are on:

| Mac | Remove this setup’s addresses |
| --- | --- |
| Primary | `sudo ifconfig en3 inet 10.254.253.1 -alias` and `sudo ifconfig en4 inet 10.254.253.5 -alias` |
| Worker | `sudo ifconfig en4 inet 10.254.253.2 -alias` and `sudo ifconfig en5 inet 10.254.253.6 -alias` |

This leaves the model files and SSH login available. To also revoke the cluster key, remove only the matching public-key line from the worker’s `~/.ssh/authorized_keys` file. The public key is `work/glm-tools/worker_ed25519.pub` in the cluster workspace. Both Macs can still run their other models independently.
