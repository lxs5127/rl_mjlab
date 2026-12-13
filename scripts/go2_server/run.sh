#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/../.."
export PYTHONPATH="$PWD:$PWD/scripts"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" MUJOCO_GL=egl OMP_NUM_THREADS=1
export RUN_STAMP=$(date +%Y-%m-%d_%H-%M-%S)
out=logs/go2_server
mkdir -p "$out"
exec 9>"$out/queue.lock"
flock -n 9 || { echo "Queue already running"; exit 1; }
case ${1:-} in
    all|eval|check) runs=(H I) ;;
    gait|gait-eval|gait-check) runs=(J M) ;;
    landing|landing-eval|landing-check) runs=(P Q) ;;
    long|long-eval|long-check) runs=(H2 P2 R) ;;
    *) echo "Usage: bash scripts/go2_server/run.sh {all|eval|check|gait|gait-eval|gait-check|landing|landing-eval|landing-check|long|long-eval|long-check}"; exit 2 ;;
esac
for g in "${runs[@]}"; do
    python scripts/go2_server/train_group.py "$g" check
done
case $1 in
    check|gait-check|landing-check|long-check) exit 0 ;;
    all|gait|landing|long)
        for g in "${runs[@]}"; do
            python -u scripts/go2_server/train_group.py "$g" 2>&1 | tee "$out/$RUN_STAMP-$g.log"
        done ;;
esac
python -u scripts/go2_server/compare.py "${runs[@]}" 2>&1 | tee "$out/$RUN_STAMP-eval.log"
