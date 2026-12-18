#!/usr/bin/env bash
# 从两个训练检查点重新推理，四项均通过才输出合成视频。
set -euo pipefail
cd "$(dirname "$0")/.."
legs="${1:?六关节模型}"
rough="${2:?差动屈膝模型}"
run="${3:?新实验目录}"
dest="${4:?新 MP4 文件路径}"
mkdir "$run"
if [[ "$OSTYPE" == linux* ]]; then
    export MUJOCO_GL="${MUJOCO_GL:-egl}"
    export CJK_FONT="${CJK_FONT:-/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc}"
fi
if [[ -z "${FFMPEG:-}" ]] && ! command -v ffmpeg >/dev/null; then
    FFMPEG="$(python -c 'import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())')"
    export FFMPEG
fi
python -m supermimic.skills --evaluate "$legs" --out "$run/legs"
python -m supermimic.rough --resume "$rough" --out "$run/rough"
inputs=()
for task in high double duck rough; do
    folder="$run/legs/six-$task"
    if [[ "$task" == rough ]]; then folder="$run/rough/learned-65"; fi
    python - "$folder/result.json" "$task" <<'PY'
import json, sys
from pathlib import Path
r = json.loads(Path(sys.argv[1]).read_text())
if (r["task"] != sys.argv[2] or not r["passed"] or
        r["controller"] != ("learned" if r["task"] == "rough" else "six")):
    sys.exit(f"策略或验收状态不符 {sys.argv[1]}")
PY
    python -m supermimic.course_movie "$folder" "$run/$task.mp4" --sync
    inputs+=(-i "$run/$task.mp4")
done
"${FFMPEG:-ffmpeg}" -v error -n "${inputs[@]}" -filter_complex \
    '[0:v][1:v]hstack[top];[2:v][3:v]hstack[bottom];[top][bottom]vstack,scale=1920:1080' \
    -c:v libx264 -crf 17 -pix_fmt yuv420p -movflags +faststart "$dest"
"${FFMPEG:-ffmpeg}" -v error -n -ss 2.72 -i "$dest" -frames:v 1 -vf scale=1280:-2 "${dest%.mp4}.png"
