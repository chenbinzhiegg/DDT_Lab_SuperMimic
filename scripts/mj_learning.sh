#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
default=/opt/homebrew/Caskroom/miniconda/base/envs/mujoco_env/bin/python
[[ -x "$default" ]] || default=python3
PYTHON="${PYTHON:-$default}"
out="experiments/residual-$(date +%Y%m%d-%H%M%S)-$$"
run() { "$PYTHON" -m supermimic "$@"; }
run collect --backend mj --controller feedback --envs 12 --steps 400 --noise .012 --out "$out/data"
run world --data "$out/data/data.pt" --residual --batch 128 --horizon 8 --rounds 6 --updates 150 --out "$out/world"
run policy --data "$out/data/data.pt" --resume "$out/world/last.pt" --rounds 2 --updates 100 --out "$out/policy"
for method in feedback actor; do
    opts=(--controller feedback)
    if [[ "$method" == actor ]]; then opts=(--resume "$out/policy/last.pt"); fi
    for flag in off on; do
        extra=()
        if [[ "$flag" == on ]]; then extra=(--guidance); fi
        run play --backend mj --envs 1 --reference docs/references/d1h_s_reference.csv \
            "${opts[@]}" ${extra[@]+"${extra[@]}"} --out "$out/$method-$flag"
    done
done
for flag in off on; do
    "$PYTHON" -m supermimic.compare "$out/feedback-$flag" "$out/actor-$flag"
done
echo "完成 $out"
