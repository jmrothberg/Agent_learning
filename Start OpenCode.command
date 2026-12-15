#!/bin/zsh
set -eu
root="$HOME/local_MCP_tools"
cd "${0:A:h}"
mkdir -p games
cd games
exec "$root/opencode_launcher.py" "$@"
