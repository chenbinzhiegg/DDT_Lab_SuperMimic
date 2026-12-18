#!/usr/bin/env bash
# 参数为 rough.py 的训练目录与一个新的输出文件名。
set -euo pipefail
cd "$(dirname "$0")/.."
run="${1:?请指定训练结果目录}"
dest="${2:?请指定新的 MP4 路径}"
if [[ "$OSTYPE" == linux* ]]; then
    export MUJOCO_GL="${MUJOCO_GL:-egl}"
    export CJK_FONT="${CJK_FONT:-/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc}"
fi
if [[ -z "${FFMPEG:-}" ]] && ! command -v ffmpeg >/dev/null; then
    FFMPEG="$(python -c 'import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())')"
    export FFMPEG
fi
for method in zero active learned; do
    python -m supermimic.course_movie "$run/$method-65" "$run/$method.mp4"
done
python scripts/rough_movie.py "$run" "$dest"
