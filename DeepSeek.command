#!/bin/bash
set -eu
cd "$(dirname "$0")"
tools="${LOCAL_MCP_ROOT:-$HOME/local_MCP_tools}"
export LOCAL_MCP_ROOT="$tools"
export PATH="$tools/cache/dsh/node_modules/.bin:/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$PATH"
if [[ ! -x ".venv/bin/python" || ! -x "$tools/.venv/bin/python" || ! -f "$tools/deepseek_provider.py" ]]; then
  echo "Update $tools and run its setup.sh first." >&2
  exit 1
fi
if ! command -v dsh >/dev/null; then
  command -v npm >/dev/null || { echo 'Install Node.js with npm first.' >&2; exit 1; }
  npm install --prefix "$tools/cache/dsh" --no-audit --no-fund @deepseek-ai/dsh@0.3.0-rc.4 node@24.24.0
fi
exec ".venv/bin/python" scripts/deepseek_local.py "$@"
