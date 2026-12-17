#!/bin/bash
set -eu
cd "$(dirname "$0")"
PYTHON="${PYTHON:-/opt/homebrew/Caskroom/miniconda/base/envs/mujoco_env/bin/python}"
export MPLCONFIGDIR="$PWD/experiments/matplotlib"
out="experiments/lesson-$(date +%Y%m%d-%H%M%S)-$$"
"$PYTHON" -m supermimic.lesson
"$PYTHON" -m supermimic demo --out "$out" --rounds 2
"$PYTHON" -m supermimic.plot "$out"
