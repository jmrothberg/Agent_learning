#!/bin/bash
set -eu
root="$HOME/local_MCP_tools"
cd "$HOME/Agent_learning"
export PATH="$root/cache/codex/node_modules/.bin:$root/cache/bin:$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
if [[ ! -f "$root/codex_local.py" ]]; then
  echo 'Install or update ~/local_MCP_tools first.'
  exit 1
fi
if ! command -v codex >/dev/null && [[ ! -x /Applications/ChatGPT.app/Contents/Resources/codex-cli/CodexCLI.app/Contents/MacOS/codex ]]; then
  command -v npm >/dev/null || { echo 'Install Node.js with npm or Codex CLI first.'; exit 1; }
  npm install --prefix "$root/cache/codex" --no-audit --no-fund @openai/codex
fi
python="$root/.venv/bin/python"
if [[ ! -x "$python" ]]; then
  if [[ "$(uname -s)" == Darwin ]]; then
    echo 'Run ~/local_MCP_tools/setup.sh --agent first.'
    exit 1
  fi
  python=python3
fi
exec "$python" "$root/codex_local.py" "$@"
