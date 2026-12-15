#!/usr/bin/env bash
#
# One-shot setup for Agent_learning on a fresh machine.
#
#   ./scripts/setup.sh                   # DEFAULT: core + Chromium + mlx-lm (arm64 Mac)
#                                        #         + FULL GPU stack (torch/diffusers/sprites/audio)
#                                        #         + video cutscenes (Wan2.2 — mlx-gen on Mac)
#   ./scripts/setup.sh --no-gpu          # rare: skip torch/diffusers (no Z-Image / Stable Audio)
#   ./scripts/setup.sh --no-video        # skip the video-generation stack (<videos> disabled)
#   ./scripts/setup.sh --recreate-venv   # nuke .venv and start over (use this
#                                        #   if the venv was created in a
#                                        #   different directory and the
#                                        #   interpreter shim is now stale)
#   ./scripts/setup.sh --skip-playwright # skip `playwright install chromium`
#   ./scripts/setup.sh --skip-tests      # skip the pytest verification step
#   ./scripts/setup.sh --non-interactive # no prompts; use existing Hugging Face credentials
#   ./scripts/setup.sh --no-mlx-tools    # Apple Silicon: skip mlx-lm pip install
#   ./scripts/setup.sh -h | --help
#
set -euo pipefail

# --- locate repo root ------------------------------------------------------

cd "$(dirname "$0")/.."
ROOT="$(pwd)"

# --- arg parsing -----------------------------------------------------------

WITH_GPU="auto"
WITH_VIDEO="auto"
SKIP_PLAYWRIGHT=0
SKIP_TESTS=0
RECREATE_VENV=0
MLX_TOOLS_SKIP=0
NONINTERACTIVE=0

usage() {
    sed -n '2,17p' "$0"
    exit "${1:-0}"
}

for arg in "$@"; do
    case "$arg" in
        --no-gpu)             WITH_GPU="off" ;;
        --gpu|--with-gpu)     WITH_GPU="on"  ;;
        --no-video)           WITH_VIDEO="off" ;;
        --skip-playwright)    SKIP_PLAYWRIGHT=1 ;;
        --skip-tests)         SKIP_TESTS=1 ;;
        --recreate-venv)      RECREATE_VENV=1 ;;
        --no-mlx-tools)       MLX_TOOLS_SKIP=1 ;;
        --non-interactive)    NONINTERACTIVE=1 ;;
        -h|--help)            usage 0 ;;
        *)                    echo "unknown flag: $arg" >&2; usage 1 ;;
    esac
done

# Pipelines / CI have no TTY — skip weight prompts unless forced interactive.
if [ ! -t 0 ]; then
    NONINTERACTIVE=1
fi

# --- helpers ---------------------------------------------------------------

# Pretty step header. `step "1/9" "Description"` prints a numbered banner
# so the user can follow which phase is in flight.
step() {
    printf '\n\033[1;36m[%s] %s\033[0m\n' "$1" "$2"
}

ok() {
    printf '   \033[1;32m✓\033[0m %s\n' "$1"
}

warn() {
    printf '   \033[1;33m!\033[0m %s\n' "$1"
}

die() {
    printf '\n\033[1;31mERROR:\033[0m %s\n' "$1" >&2
    exit 1
}

# Return 0 when the venv's Playwright Chromium binary is on disk.
# IDE sandboxes sometimes set PLAYWRIGHT_BROWSERS_PATH to a temp dir, so
# callers must `env -u PLAYWRIGHT_BROWSERS_PATH` when invoking this.
playwright_chromium_ready() {
    env -u PLAYWRIGHT_BROWSERS_PATH "$VENV_PY" - <<'PY' >/dev/null 2>&1
import os, sys
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    exe = p.chromium.executable_path
    if not os.path.isfile(exe):
        sys.exit(1)
PY
}

# --- platform detect -------------------------------------------------------

OS="$(uname -s)"
case "$OS" in
    Darwin) PLATFORM="macos"  ;;
    Linux)  PLATFORM="linux"  ;;
    *)      PLATFORM="other"  ;;
esac

# `auto` resolves to `on` on Mac+Linux, `off` elsewhere. The user can still
# explicitly opt in or out.
if [ "$WITH_GPU" = "auto" ]; then
    case "$PLATFORM" in
        macos|linux) WITH_GPU="on" ;;
        *)           WITH_GPU="off" ;;
    esac
fi

# Video cutscene stack (<videos> tag, Wan2.2). Follows the GPU switch:
# auto-on when the GPU stack is on, forced off under --no-gpu (the Linux
# backend rides on torch/diffusers from step 6; the Mac backend is
# pointless without the rest of the media stack anyway).
if [ "$WITH_VIDEO" = "auto" ]; then
    WITH_VIDEO="$WITH_GPU"
fi
if [ "$WITH_GPU" = "off" ]; then
    WITH_VIDEO="off"
fi

MLX_TOOLS=0
if [ "$PLATFORM" = "macos" ] && [ "$(uname -m)" = "arm64" ] && [ "$MLX_TOOLS_SKIP" -eq 0 ]; then
    MLX_TOOLS=1
fi

echo "Agent_learning setup"
echo "  repo:       $ROOT"
echo "  platform:   $PLATFORM ($OS)"
echo "  GPU stack:  $WITH_GPU"
echo "  video gen:  $WITH_VIDEO"
echo "  mlx-lm:     $([ $MLX_TOOLS -eq 1 ] && echo on || echo off)"
echo "  playwright: $([ $SKIP_PLAYWRIGHT -eq 0 ] && echo on || echo skipped)"
echo "  tests:      $([ $SKIP_TESTS -eq 0 ] && echo on || echo skipped)"

# --- 1. python check -------------------------------------------------------

step "1/9" "Python 3.10+ check"

if ! command -v python3 >/dev/null 2>&1; then
    if [ "$PLATFORM" = "linux" ]; then
        die "python3 not found. On Ubuntu: sudo apt install python3 python3-venv python3-pip"
    else
        die "python3 not found. Install Python 3.10+ first (https://www.python.org/downloads/)."
    fi
fi

PY_VER="$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
PY_MAJOR="${PY_VER%.*}"
PY_MINOR="${PY_VER#*.}"
if [ "$PY_MAJOR" -lt 3 ] || { [ "$PY_MAJOR" -eq 3 ] && [ "$PY_MINOR" -lt 10 ]; }; then
    die "python3 is $PY_VER, need >= 3.10. Install a newer Python."
fi
ok "python3 $PY_VER at $(command -v python3)"

# --- 2. venv ---------------------------------------------------------------

step "2/9" "Virtual environment (.venv/)"

VENV_PY=".venv/bin/python"
VENV_PIP=".venv/bin/pip"

# Detect a broken venv (interpreter shim points at a path that doesn't
# exist anymore — common after the repo is moved or renamed). If broken,
# rebuild silently rather than confuse the user with a stale shim.
venv_is_broken=0
if [ -d ".venv" ] && [ ! -x "$VENV_PY" ]; then
    venv_is_broken=1
    warn ".venv/ exists but $VENV_PY is missing — venv is broken (probably moved repo). Rebuilding."
fi

if [ $RECREATE_VENV -eq 1 ] || [ $venv_is_broken -eq 1 ]; then
    if [ -d ".venv" ]; then
        rm -rf .venv
        ok "removed old .venv/"
    fi
fi

if [ ! -d ".venv" ]; then
    if ! python3 -m venv .venv 2>/tmp/venv_err.$$; then
        cat /tmp/venv_err.$$ >&2 || true
        rm -f /tmp/venv_err.$$
        if [ "$PLATFORM" = "linux" ]; then
            die "python3 -m venv failed. On Ubuntu, install: sudo apt install python3-venv"
        else
            die "python3 -m venv failed (see error above)."
        fi
    fi
    rm -f /tmp/venv_err.$$
    ok "created .venv/"
else
    ok ".venv/ already present"
fi

# Sanity-check the rebuilt venv before we trust it.
if ! "$VENV_PY" --version >/dev/null 2>&1; then
    die ".venv/bin/python is not runnable. Try: ./scripts/setup.sh --recreate-venv"
fi

# Upgrade pip itself once, quietly. Old pip mishandles some wheels; cheap
# to keep current.
"$VENV_PIP" install --upgrade pip wheel >/dev/null
ok "pip upgraded"

# --- 3. core deps ----------------------------------------------------------

step "3/9" "Core Python deps (requirements.txt)"

"$VENV_PIP" install -r scripts/requirements.txt
ok "core deps installed"

# --- 4. mlx-lm (Apple Silicon arm64) ---------------------------------------

step "4/9" "MLX server package (requirements-mlx.txt)"

if [ $MLX_TOOLS -eq 1 ]; then
    "$VENV_PIP" install -r scripts/requirements-mlx.txt
    ok "mlx-lm installed (mlx_lm.server CLI in this venv)"
fi

# --- 5. playwright ---------------------------------------------------------

step "5/9" "Playwright Chromium"

if [ $SKIP_PLAYWRIGHT -eq 1 ]; then
    warn "skipped (--skip-playwright). Run when ready: env -u PLAYWRIGHT_BROWSERS_PATH $VENV_PY -m playwright install chromium"
else
    # IDE sandboxes sometimes set PLAYWRIGHT_BROWSERS_PATH to a temp dir;
    # unset so browsers land in the normal OS cache (~/.cache/ms-playwright).
    if playwright_chromium_ready; then
        ok "Chromium already cached"
    else
        warn "Chromium missing — downloading (first run or after playwright upgrade) …"
        env -u PLAYWRIGHT_BROWSERS_PATH "$VENV_PY" -m playwright install chromium
    fi
    if ! playwright_chromium_ready; then
        die "Chromium install failed. Re-run: env -u PLAYWRIGHT_BROWSERS_PATH $VENV_PY -m playwright install chromium"
    fi
    ok "Chromium ready"
    if [ "$PLATFORM" = "linux" ]; then
        warn "If launch fails with missing .so libs: sudo env -u PLAYWRIGHT_BROWSERS_PATH $VENV_PY -m playwright install-deps chromium"
    fi
fi

# --- 6. optional GPU stack -------------------------------------------------

step "6/9" "GPU stack — torch + diffusers + sprites + audio (skip with --no-gpu)"

if [ "$WITH_GPU" = "off" ]; then
    warn "skipped (--no-gpu). No Z-Image / Stable Audio — sprite + sound generation unavailable."
else
    # Match PyTorch wheel CUDA tag to the installed NVIDIA driver unless the
    # caller already set TORCH_CUDA. Nightly cu130 needs CUDA 13.x driver;
    # driver 12.x (e.g. 570 + CUDA 12.8) needs stable cu126 wheels.
    if [ -z "${TORCH_CUDA:-}" ] && [ "$PLATFORM" = "linux" ] && command -v nvidia-smi >/dev/null 2>&1; then
        _cuda_drv_major="$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: \([0-9]*\)\.[0-9]*/\1/p' | head -1)"
        case "${_cuda_drv_major:-}" in
            12) export TORCH_CUDA=126 ;;
            13) export TORCH_CUDA=130 ;;
        esac
        if [ -n "${TORCH_CUDA:-}" ]; then
            ok "auto TORCH_CUDA=${TORCH_CUDA} from nvidia-smi (override: TORCH_CUDA=124 ./scripts/setup.sh)"
        fi
    fi
    # One script: torch + diffusers + transformers + requirements-diffuser.txt
    # (soundfile, torchsde) — sprites AND Stable Audio Open deps together.
    bash ./scripts/install_diffuser.sh
    ok "GPU stack installed (sprites + sound pip deps)"
fi

# --- 7. video cutscenes (Wan2.2) -------------------------------------------

step "7/9" "Video cutscenes — Wan2.2-TI2V-5B (skip with --no-video)"

if [ "$WITH_VIDEO" = "off" ]; then
    warn "skipped (--no-video / --no-gpu). The <videos> tag will be a silent no-op."
elif [ "$PLATFORM" = "macos" ] && [ "$(uname -m)" = "arm64" ]; then
    # mlx-gen lives in its OWN venv: it pins its own mlx version, which
    # must never fight the agent's mlx-lm pin in the main .venv.
    VIDEO_VENV="$ROOT/.venv-video"
    if [ ! -x "$VIDEO_VENV/bin/pip" ]; then
        python3 -m venv "$VIDEO_VENV"
        ok "created dedicated video venv at .venv-video/"
    fi
    "$VIDEO_VENV/bin/pip" install -q -U pip mlx-gen
    if [ -x "$VIDEO_VENV/bin/mlxgen" ]; then
        ok "mlx-gen installed"
    else
        die "mlx-gen installation is missing .venv-video/bin/mlxgen"
    fi
elif [ "$PLATFORM" = "linux" ]; then
    ok "Wan uses the installed CUDA diffusers stack"
else
    warn "no supported video backend on this platform — <videos> will be a silent no-op."
fi

if [ "$WITH_GPU" = "on" ]; then
    set -- "$VENV_PY" scripts/setup_media_weights.py
    if [ "$WITH_VIDEO" = "off" ]; then set -- "$@" --no-video; fi
    if [ "$NONINTERACTIVE" -eq 1 ]; then set -- "$@" --non-interactive; fi
    "$@"
fi

# --- 8. tests --------------------------------------------------------------

step "8/9" "Test suite (pytest)"

if [ $SKIP_TESTS -eq 1 ]; then
    warn "skipped (--skip-tests)"
else
    "$VENV_PY" -m pytest tests/ -q
    ok "all tests passed"
fi

# --- 9. next steps ---------------------------------------------------------

step "9/9" "Next steps"

echo "Start Agent_learning with .venv/bin/python chat.py"
# --- macOS / Apple Silicon: MLX wired-memory hint --------------------------
# `mlx_lm.server`'s default Metal allocator cap (`iogpu.wired_limit_mb`) is
# typically ~75% of physical RAM. On big models with long context the
# weights + KV cache can exceed it; the generate thread then dies with
# `[metal::malloc] Resource limit (...) exceeded.` and the HTTP layer
# silently keeps responding to /v1/models with no tokens flowing. Show a
# RAM-aware suggested override here so the user can sysctl it before
# starting mlx_lm.server. We don't run sudo for them — the value persists
# only until reboot, so the user is already going to redo it after every
# reboot, and surfacing the command is just as good.
if [ "$PLATFORM" = "macos" ] && command -v sysctl >/dev/null 2>&1; then
    RAM_BYTES=$(sysctl -n hw.memsize 2>/dev/null || echo 0)
    if [ "$RAM_BYTES" -gt 0 ]; then
        # MB = bytes / 1024 / 1024.   Recommended cap = RAM_MB - 16384
        # (leave 16 GB for the OS + apps). Use bash arithmetic so no
        # awk/python dependency creeps in.
        RAM_MB=$(( RAM_BYTES / 1024 / 1024 ))
        REC_LIMIT_MB=$(( RAM_MB - 16384 ))
        if [ "$REC_LIMIT_MB" -lt 16384 ]; then
            REC_LIMIT_MB=$REC_LIMIT_MB
        fi
        # Display total in human-friendly GB, rounded to 1 decimal.
        RAM_GB=$(( (RAM_MB + 512) / 1024 ))
        cat <<EOF
   MLX on Apple Silicon — raise the Metal wired-memory cap before
   starting mlx_lm.server (per-boot; needs sudo):
     sudo sysctl iogpu.wired_limit_mb=${REC_LIMIT_MB}    # for your ${RAM_GB} GB Mac
   See README §MLX memory limit on Apple Silicon for why and how to persist.

EOF
    fi
fi

echo "   Setup complete."
