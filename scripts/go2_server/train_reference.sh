#!/bin/bash
# Resume the original 234-input policy. Optional "paired" repeats training at zero scale.
set -euo pipefail
cd "$(dirname "$0")/../.."
mode=${1:-single}
if [[ "$mode" != single && "$mode" != paired ]]; then
  echo "Usage: bash scripts/go2_server/train_reference.sh [single|paired]" >&2
  exit 2
fi
root=logs/rsl_rl/go2_velocity
base=2026-12-10_18-25-59_rough_stairs_rear_step_18k
checkpoint="$root/$base/model_19900.pt"
if [[ ! -s "$checkpoint" ]]; then
  echo "Missing Dec 10 checkpoint: $checkpoint" >&2
  exit 1
fi
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl
tag=$(date +%Y%m%d_%H%M%S)_$$
out="logs/go2_server/ref_$tag"
mkdir -p "$out"
echo "Logs: $out"
models=("$checkpoint")
shopt -s nullglob
train_reference() {
  local name=$1 scale=$2
  local run="server_ref_${name}_$tag"
  python scripts/train.py Unitree-GO2-Descent-Ref \
    --env.scene.num-envs 4096 --agent.resume True --agent.load-run "$base" \
    --agent.load-checkpoint model_19900.pt --agent.max-iterations 2000 \
    --agent.run-name "$run" --agent.logger tensorboard --agent.upload-model False \
    --agent.save-interval 100 --enable-nan-guard True \
    --env.sim.nan-guard.output-dir "$out/nan_$name" \
    --env.observations.actor.nan-policy error --env.observations.critic.nan-policy error \
    --env.rewards.stair-descent-foothold.params.reference-scale "$scale" \
    2>&1 | tee "$out/$name.log"
  local matches=("$root"/*_"$run")
  [[ ${#matches[@]} == 1 && -s "${matches[0]}/model_21900.pt" ]] || return 1
  models+=("${matches[0]}/model_21900.pt")
}
train_reference tracking 0.5
if [[ "$mode" == paired ]]; then
  train_reference control 0.0
fi
python scripts/go2_server/compare.py "${models[@]}" --ablation --trials 60 \
  --output "$out/eval" 2>&1 | tee "$out/eval.log"
echo "Results: $out/eval/results.csv"
