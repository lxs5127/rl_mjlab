#!/bin/bash
set -euo pipefail
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl
tag=$(date +%Y%m%d_%H%M%S)_$$
out="logs/go2_server/$tag"
echo "Training logs: $out"
mkdir -p "$out"
exec 3>&1
exec > >(tee -a "$out/status.log") 2>&1
trap 'echo "$(date -Is) exit $?"' EXIT
common=(--env.scene.num-envs 4096 --agent.logger tensorboard --agent.upload-model False --agent.save-interval 100 --enable-nan-guard True --env.observations.actor.nan-policy error --env.observations.critic.nan-policy error)
echo "$(date -Is) Starting flat from scratch"
python scripts/train.py Unitree-GO2-Rough-Flat-Pretrain "${common[@]}" --agent.resume False --agent.max-iterations 2000 --agent.run-name "server_flat2k_$tag" --env.sim.nan-guard.output-dir "$out/nan_flat" 2>&1 | tee "$out/flat.log" >&3
shopt -s nullglob
runs=(logs/rsl_rl/go2_velocity/*_server_flat2k_"$tag")
[[ ${#runs[@]} == 1 && -s "${runs[0]}/model_1999.pt" ]]
echo "$(date -Is) Starting rough from ${runs[0]}/model_1999.pt"
python scripts/train.py Unitree-GO2-Rough "${common[@]}" --agent.resume True --agent.load-run "${runs[0]##*/}" --agent.load-checkpoint model_1999.pt --agent.max-iterations 18000 --agent.run-name "server_rough18k_$tag" --env.sim.nan-guard.output-dir "$out/nan_rough" 2>&1 | tee "$out/rough.log" >&3
rough=(logs/rsl_rl/go2_velocity/*_server_rough18k_"$tag")
[[ ${#rough[@]} == 1 && -s "${rough[0]}/model_19999.pt" ]]
echo "$(date -Is) Completed ${rough[0]}/model_19999.pt"
