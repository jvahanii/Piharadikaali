#!/bin/bash
# Scan clips one process at a time; if the GPU drops out, start again (finished clips are skipped).
cd "$(dirname "$0")"
export PATH="/c/Users/jvaha/AppData/Local/Programs/LosslessCut/resources:$PATH" PYTHONUNBUFFERED=1
for try in 1 2 3 4 5; do
  ../.venv/Scripts/python.exe scan.py "$@" && exit 0
  echo "== scan stopped (exit $?), retry $try"
  sleep 10
done
exit 1
