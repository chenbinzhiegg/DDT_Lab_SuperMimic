# 在 Bash 中 source scripts/setup_env.sh
_ddt_setup() {
    local root
    root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)" || return 1
    local env_name=env_isaaclab
    if [[ "$OSTYPE" == darwin* ]]; then env_name=mujoco_env; fi
    if [[ ${CONDA_DEFAULT_ENV:-} != "$env_name" ]]; then
        source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate "$env_name" || return 1
    fi
    export PYTHONPATH="$root/source/ddt_lab:$root${PYTHONPATH:+:$PYTHONPATH}"
    local assets
    assets="$(python -c 'from supermimic.profile import model_dir; print(model_dir())')" || return 1
    export DDT_MODEL_DIR="$assets"
    python -c 'from supermimic.lab import assets; assets()' || return 1
}
_ddt_setup
