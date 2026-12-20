#!/bin/bash
# Shared installer for Agent_learning and local_MCP_tools.
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -d "$HOME/Agent_learning" || ! . -ef "$HOME/Agent_learning" ]]; then
  echo "Run setup from the checkout at ~/Agent_learning." >&2
  exit 1
fi
tools="$HOME/local_MCP_tools"
if [[ ! -e "$tools" ]]; then
  git clone https://github.com/jmrothberg/local_MCP_tools.git "$tools"
fi
if [[ ( ! -f "$tools/setup_kokoro.sh" || ! -f "$tools/browser_ai/__main__.py" || ! -f "$tools/deepseek_provider.py" ) && -d "$tools/.git" ]] && [[ "$(git -C "$tools" branch --show-current)" == main ]]; then
  git -C "$tools" pull --ff-only origin main
fi
if [[ ! -f "$tools/browser_ai/__main__.py" || ! -f "$tools/deepseek_provider.py" ]] || ! grep -q 'select_setup_mode' "$tools/setup.sh"; then
  echo "Update ~/local_MCP_tools from GitHub, then run ./setup.sh again." >&2
  exit 1
fi
exec bash "$tools/setup.sh" "$@"
