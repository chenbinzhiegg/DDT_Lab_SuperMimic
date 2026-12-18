#!/usr/bin/env bash
# 四个机位均保留 163 帧原速部分，排除各自长度不同的慢放。
set -euo pipefail
cd "$(dirname "$0")/.."
ffmpeg="${FFMPEG:-ffmpeg}"
if ! command -v "$ffmpeg" >/dev/null; then
    ffmpeg="$(python -c 'import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())')"
fi
inputs=()
for task in high double duck rough; do
    inputs+=(-i "docs/media/demos/egg-$task.mp4")
done
"$ffmpeg" -v error -n "${inputs[@]}" -filter_complex \
    '[0:v][1:v]hstack[top];[2:v][3:v]hstack[bottom];[top][bottom]vstack,scale=1920:1080' \
    -frames:v 163 -c:v libx264 -crf 18 -pix_fmt yuv420p -movflags +faststart "${1:-docs/media/egg-worlds.mp4}"
