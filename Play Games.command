#!/bin/zsh
set -eu
cd "${0:A:h}"
exec .venv/bin/python harness/game_portal.py
