#!/bin/bash
# local10 compares rear guidance against equal-length continuation on 0-10 cm stairs.
# local10-clearance reuses the previous rear run and changes only the calf margin.
# local10-reset continues the 30 mm model, resetting completed descents.
set -euo pipefail
cd "$(dirname "$0")/../.."
mode=${1:-single}
case "$mode" in
  single|paired|local10|local10-clearance|local10-reset) ;;
  *) echo "Usage: bash scripts/go2_server/train_reference.sh [single|paired|local10|local10-clearance|local10-reset]" >&2
     exit 2 ;;
esac
root=logs/rsl_rl/go2_velocity
base=2026-12-10_18-25-59_rough_stairs_rear_step_18k
task=Unitree-GO2-Descent-Ref
start=19900
steps=2000
if [[ "$mode" == local10-reset ]]; then
  base="${CLEARANCE_RUN:-2026-12-17_22-04-15_local_ref10_clearance30mm_20261217_220410_11553}"
  task=Unitree-GO2-Descent-Reset
  start=21900
  steps=6000
fi
checkpoint="$root/$base/model_$start.pt"
if [[ ! -s "$checkpoint" ]]; then
  echo "Missing checkpoint: $checkpoint" >&2
  exit 1
fi
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl
tag=$(date +%Y%m%d_%H%M%S)_$$
out="logs/go2_server/ref_$tag"
prefix=server_ref
envs=4096
experiment=tracking
train_args=()
eval_args=()
if [[ "$mode" == local10-reset ]]; then
  out="logs/local_go2/ref10_reset_$tag"
  prefix=local_ref10
  envs=1024
  experiment=reset
  eval_args=(--height-cm 10 --contact-details)
fi
if [[ "$mode" == local10 || "$mode" == local10-clearance ]]; then
  out="logs/local_go2/ref10_$tag"
  prefix=local_ref10
  envs=1024
  experiment=rear
  train_args=(
    --env.scene.terrain.terrain-generator.sub-terrains.pyramid-stairs.step-height-range '(0.0,0.10)'
    --env.scene.terrain.terrain-generator.sub-terrains.pyramid-stairs-inv.step-height-range '(0.0,0.10)'
    --env.rewards.stair-descent-foothold.params.reference-front-enabled False
  )
  eval_args=(--height-cm 10)
fi
if [[ "$mode" == local10-clearance ]]; then
  previous="${REAR_RUN:-2026-12-17_16-58-15_local_ref10_rear_20261217_165810_57925}"
  iterations=(20400 20900 21400 21900)
  for it in "${iterations[@]}"; do
    if [[ ! -s "$root/$previous/model_$it.pt" ]]; then
      echo "Missing 1.5 cm comparison checkpoint: $root/$previous/model_$it.pt" >&2
      exit 1
    fi
  done
  out="logs/local_go2/ref10_clearance30mm_$tag"
  experiment=clearance30mm
  train_args+=(--env.rewards.stair-descent-calf-clearance.params.clearance-margin 0.03)
  eval_args+=(--contact-details)
  echo "Downstairs calf clearance: 30 mm. Comparing with 15 mm run $previous"
fi
mkdir -p "$out"
echo "Logs: $out"
models=("$checkpoint")
shopt -s nullglob
train_reference() {
  local name=$1 scale=$2
  local run="${prefix}_${name}_$tag"
  echo "Training $name from $checkpoint ($envs environments, $steps iterations)"
  python scripts/train.py "$task" \
    --env.scene.num-envs "$envs" --agent.resume True --agent.load-run "$base" \
    --agent.load-checkpoint "model_$start.pt" --agent.max-iterations "$steps" \
    --agent.run-name "$run" --agent.logger tensorboard --agent.upload-model False \
    --agent.save-interval 100 --enable-nan-guard True \
    --env.sim.nan-guard.output-dir "$out/nan_$name" \
    --env.observations.actor.nan-policy error --env.observations.critic.nan-policy error \
    --env.rewards.stair-descent-foothold.params.reference-scale "$scale" \
    "${train_args[@]}" \
    2>&1 | tee "$out/$name.log"
  local matches=("$root"/*_"$run")
  local last=$((start + steps))
  if [[ ${#matches[@]} != 1 || ! -s "${matches[0]}/model_$last.pt" ]]; then
    echo "Expected one completed training run for $run" >&2
    return 1
  fi
  if [[ "$mode" == local10-reset ]]; then
    for ((it=start+500; it<=last; it+=500)); do
      models+=("${matches[0]}/model_$it.pt")
    done
  elif [[ "$mode" == local10-clearance ]]; then
    for it in "${iterations[@]}"; do
      models+=("$root/$previous/model_$it.pt" "${matches[0]}/model_$it.pt")
    done
  else
    models+=("${matches[0]}/model_$last.pt")
  fi
}
train_reference "$experiment" 0.5
if [[ "$mode" == paired || "$mode" == local10 ]]; then
  train_reference control 0.0
fi
python scripts/go2_server/compare.py "${models[@]}" --ablation --trials 60 "${eval_args[@]}" \
  --output "$out/eval" 2>&1 | tee "$out/eval.log"
echo "Results: $out/eval/results.csv"
