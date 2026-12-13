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
for g in H I; do
    python scripts/go2_server/train_group.py "$g" check
done
if [[ ${1:-} == check ]]; then exit; fi
if [[ ${1:-} == all ]]; then
    for g in H I; do
        python -u scripts/go2_server/train_group.py "$g" 2>&1 | tee "$out/$RUN_STAMP-$g.log"
    done
elif [[ ${1:-} != eval ]]; then
    echo "Usage: bash scripts/go2_server/run.sh all|eval|check"; exit 2
fi
python -u scripts/go2_server/compare.py H I 2>&1 | tee "$out/$RUN_STAMP-eval.log"
