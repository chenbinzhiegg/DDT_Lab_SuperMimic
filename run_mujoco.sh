#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
default=/opt/homebrew/Caskroom/miniconda/base/envs/mujoco_env/bin/python
[[ -x "$default" ]] || default=python3
PYTHON="${PYTHON:-$default}"
out="experiments/mj-$(date +%Y%m%d-%H%M%S)-$$"
echo "实验目录 $out"
for task in stairs platform hurdle gap; do
    "$PYTHON" -m supermimic.course "$task" --out "$out/$task"
done
for task in s spin eight; do
    "$PYTHON" -m supermimic play --backend mj --envs 1 --controller feedback --guidance \
        --reference "docs/references/d1h_${task}_reference.csv" --out "$out/$task"
done
if [[ "${1:-}" == "--video" ]]; then
    if [[ -z "${FFMPEG:-}" ]] && ! command -v ffmpeg >/dev/null; then
        FFMPEG="$("$PYTHON" -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')"
        export FFMPEG
    fi
    for task in stairs platform hurdle gap; do
        "$PYTHON" -m supermimic.course_movie "$out/$task" "$out/$task.mp4"
    done
    for task in s spin eight; do
        "$PYTHON" -m supermimic.movie "$out/$task" "$out/$task.mp4"
    done
fi
echo "完成 $out"
