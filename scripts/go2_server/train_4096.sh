#!/bin/bash
set -euo pipefail
mode=${1:-single}
if [[ "$mode" != single && "$mode" != b2 && "$mode" != ablation && "$mode" != c15 ]]; then
  echo "Usage: bash $0 [single|b2|ablation|c15]" >&2
  exit 2
fi
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl
tag=$(date +%Y%m%d_%H%M%S)_$$
out="logs/go2_server/$tag"
echo "Training logs: $out"
mkdir -p "$out"
exec 3>&1
exec > >(tee -a "$out/status.log") 2>&1
trap 'echo "$(date -Is) exit $?"' EXIT
common=(--env.scene.num-envs 4096 --agent.logger tensorboard --agent.upload-model False --agent.save-interval 100 --enable-nan-guard True --env.observations.actor.nan-policy error --env.observations.critic.nan-policy error)
flat_task=Unitree-GO2-Rough-Flat-Pretrain
rough_task=Unitree-GO2-Rough
flat_name=server_flat2k
if [[ "$mode" == b2 ]]; then
  flat_task=Unitree-GO2-B2-Flat-Pretrain
  rough_task=Unitree-GO2-B2-Rough
  flat_name=server_b2_flat2k
elif [[ "$mode" == c15 ]]; then
  flat_task=Unitree-GO2-C15-Flat-Pretrain
  rough_task=Unitree-GO2-C15-Rough
  flat_name=server_c15_flat2k
  common+=(--agent.seed 42)
fi
echo "$(date -Is) Starting $flat_task from scratch"
python scripts/train.py "$flat_task" "${common[@]}" --agent.resume False --agent.max-iterations 2000 --agent.run-name "${flat_name}_$tag" --env.sim.nan-guard.output-dir "$out/nan_flat" 2>&1 | tee "$out/flat.log" >&3
shopt -s nullglob
runs=(logs/rsl_rl/go2_velocity/*_"${flat_name}_$tag")
[[ ${#runs[@]} == 1 && -s "${runs[0]}/model_1999.pt" ]]
train_rough() {
  local name=$1 roll_only=$2
  echo "$(date -Is) Starting $name from ${runs[0]}/model_1999.pt (roll_only=$roll_only)"
  python scripts/train.py "$rough_task" "${common[@]}" \
    --agent.resume True --agent.load-run "${runs[0]##*/}" --agent.load-checkpoint model_1999.pt \
    --agent.max-iterations 18000 --agent.run-name "server_${name}18k_$tag" \
    --env.rewards.body-orientation-l2.params.roll-only "$roll_only" \
    --env.sim.nan-guard.output-dir "$out/nan_$name" 2>&1 | tee "$out/$name.log" >&3
  local matches=(logs/rsl_rl/go2_velocity/*_server_"${name}18k_$tag")
  [[ ${#matches[@]} == 1 && -s "${matches[0]}/model_19999.pt" ]] || return 1
  checkpoints+=("${matches[0]}/model_19999.pt")
  echo "$(date -Is) Completed ${matches[0]}/model_19999.pt"
}

checkpoints=()
if [[ "$mode" == single ]]; then
  train_rough rough True
elif [[ "$mode" == b2 ]]; then
  train_rough b2_rough True
elif [[ "$mode" == c15 ]]; then
  train_rough c15_rough True
  # Keep intermediate snapshots in the comparison in case the gait regresses.
  rough_dir=${checkpoints[0]%/*}
  for height in 10 15; do
    echo "$(date -Is) Evaluating $height cm stairs"
    python scripts/go2_server/compare.py "$rough_dir"/model_{11000,15000,18000,19999}.pt \
      --ablation --height-cm "$height" --speeds 0.6 0.8 1.0 --trials 100 --seed 2026 \
      --contact-details --output "$out/eval_${height}cm" 2>&1 | tee "$out/eval_${height}cm.log" >&3
    echo "Results saved to $out/eval_${height}cm/results.csv"
  done
else
  baseline=logs/rsl_rl/go2_velocity/2026-12-16_01-12-32_server_rough18k_20261216_003953_1443/model_19999.pt
  if [[ -s "$baseline" ]]; then
    checkpoints+=("$baseline")
  else
    echo "Previous checkpoint unavailable. Evaluating the two new policies only."
  fi
  train_rough soft_free_pitch True
  train_rough soft_pitch False
  PYTHONPATH=".:scripts${PYTHONPATH:+:$PYTHONPATH}" python scripts/go2_server/compare.py \
    "${checkpoints[@]}" --ablation --trials 60 --output "$out/eval" 2>&1 | tee "$out/eval.log" >&3
  echo "Results saved to $out/eval/results.csv"
fi
