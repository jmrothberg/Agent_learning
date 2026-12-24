#!/bin/sh
set -eu
cd "$(dirname "$0")"
cc -O2 -DVERSION=\"1.12\" -I. -DADVENT_NOSAVE main.c init.c actions.c misc.c score.c saveresume.c dungeon.c bridge.c -o adventure
