#!/bin/zsh
set -eu
root="$HOME/local_MCP_tools"
mkdir -p "$root/workspace"
cd "$root/workspace"
exec "$root/local.py"
