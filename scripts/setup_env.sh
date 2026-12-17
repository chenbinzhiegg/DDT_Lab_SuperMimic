# 在 Bash 中 source scripts/setup_env.sh
_ddt_setup() {
    local root
    root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)" || return 1
    if [[ ${CONDA_DEFAULT_ENV:-} != env_isaaclab ]]; then
        source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate env_isaaclab || return 1
    fi
    export DDT_MODEL_DIR="${DDT_MODEL_DIR:-$root/../DDT_Lab_EGG/ddt_ros2_control/urdfs}"
    export PYTHONPATH="$root/source/ddt_lab:$root${PYTHONPATH:+:$PYTHONPATH}"
    python -c 'from supermimic.lab import assets; assets()' || return 1
}
_ddt_setup
