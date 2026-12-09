#!/usr/bin/env bash
# Two independently batched replicas behind vLLM’s local request scheduler.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
runtime="$root/.venv/qwen4-server"
model=${QWEN4_MODEL_DIR:-/run/media/$USER/data/Models_Transformer/Qwen4-35B-A3B-FP8}
if [[ ! -d "$model" && -z "${QWEN4_MODEL_DIR:-}" && -b /dev/disk/by-label/data ]]; then
    udisksctl mount --block-device /dev/disk/by-label/data --no-user-interaction
fi
if [[ ! -r "$model/config.json" ]]; then
    echo "Qwen4 model directory is unavailable: $model" >&2
    exit 1
fi
# The chat picker reuses a worker started with this exact serving profile.
profile_hash=$(sha256sum "${BASH_SOURCE[0]}")
export AGENT_QWEN4_PROFILE_HASH=${profile_hash%% *}
export CUDA_DEVICE_ORDER=PCI_BUS_ID
# PCIe peer access stalls during NCCL initialization on this workstation.
export NCCL_P2P_DISABLE=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
IFS=, read -ra gpu_ids <<< "$CUDA_VISIBLE_DEVICES"
tp=2
dp=2
if (( ${#gpu_ids[@]} != tp * dp )); then
    echo "Qwen4 Ada requires four visible GPUs" >&2
    exit 1
fi
# The FP8 n-gram table fits in GPU memory when the checkpoint is sharded.
engram='{"cpu_offload":false,"dp_shared_memory":false}'
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export CUDA_HOME="$runtime/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$runtime/bin:$CUDA_HOME/bin:$PATH"
exec "$runtime/bin/vllm" serve "$model" \
    --host 127.0.0.1 --port "${QWEN4_PORT:-8014}" \
    --served-model-name Qwen4-35B-A3B-FP8 --trust-remote-code \
    --disable-custom-all-reduce --data-parallel-size "$dp" --tensor-parallel-size "$tp" --max-num-seqs "${QWEN4_MAX_SEQS:-64}" --max-model-len 32768 \
    --max-num-batched-tokens 4096 --gpu-memory-utilization "${QWEN4_GPU_MEMORY:-0.94}" \
    --enable-prefix-caching --disable-flashinfer-autotune \
    --limit-mm-per-prompt '{"image":{"count":2,"width":1024,"height":1024},"video":0}' \
    --mm-processor-cache-gb 1 \
    --engram-config "$engram" \
    --kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8 \
    --compilation-config '{"mode":"NONE","cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[4,8,16,32]}' \
    --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}' \
    --reasoning-parser qwen4 --enable-auto-tool-choice --tool-call-parser qwen4 "$@"
