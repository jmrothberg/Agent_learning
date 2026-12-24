#!/bin/sh
set -eu
cd "$(dirname "$0")"
emcc -O2 -DVERSION=\"1.12\" -I. -DADVENT_NOSAVE \
  main.c init.c actions.c misc.c score.c saveresume.c dungeon.c bridge.c \
  -sMODULARIZE -sEXPORT_ES6 -sENVIRONMENT=web,node -sINVOKE_RUN=0 \
  -sEXPORTED_RUNTIME_METHODS=callMain -sALLOW_MEMORY_GROWTH -o ../site/adventure.mjs
cp COPYING ../site/OPEN-ADVENTURE-LICENSE.txt
