#!/usr/bin/env bash
# 在当前 Python 环境验证 EGG 主配置，不覆盖 Mac 示范。
set -euo pipefail
cd "$(dirname "$0")/.."
export DDT_MODEL_DIR="${DDT_MODEL_DIR:-$PWD/../DDT_Lab_EGG/ddt_ros2_control/urdfs}"
out="experiments/challenges-$(date +%Y%m%d-%H%M%S)-$$"
echo "$out"
for task in high double duck rough; do
    python -m supermimic.challenge "$task" --out "$out/$task"
    python scripts/plot_joints.py "$out/$task" "$out/$task/joints.png"
done
if [[ "${1:-}" == --video ]]; then
    if [[ "$OSTYPE" == linux* ]]; then
        export MUJOCO_GL="${MUJOCO_GL:-egl}"
        export CJK_FONT="${CJK_FONT:-/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc}"
    fi
    if [[ -z "${FFMPEG:-}" ]] && ! command -v ffmpeg >/dev/null; then
        FFMPEG="$(python -c 'import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())')"
        export FFMPEG
    fi
    for task in high double duck rough; do
        python -m supermimic.course_movie "$out/$task" "$out/$task.mp4"
    done
fi
python - "$out" <<'PY'
import json, sys
from pathlib import Path
failed = [p.parent.name for p in Path(sys.argv[1]).glob("*/result.json") if not json.loads(p.read_text())["passed"]]
if failed:
    sys.exit(f"未通过 {failed}")
PY
