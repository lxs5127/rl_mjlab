"""Run one group from a common checkpoint, keeping the project defaults intact."""
from pathlib import Path
import os
import sys
import torch
from train import TrainConfig, run_train
from stair_variants import apply_variant

task = "Unitree-GO2-Rough"
label = sys.argv[1]
group = {"H":"A","I":"D"}[label]
name = "server_H_control_4096_1k" if label=="H" else "server_I_reach_4096_3k"
cfg = TrainConfig.from_task(task)
cfg.env.scene.num_envs = 4096
cfg.env.scene.terrain.terrain_generator.seed = 42
cfg.env.curriculum["command_vel"].params["max_forward_speed"] = 1.0
cfg.env.commands["twist"].descent_speed_mix = False
cfg.env.rewards["track_linear_velocity"].params.update(descent_scale=1.0)
cfg.env.rewards["foot_gait"].params.update(descent_hold_steps=0)
cfg.env.rewards["stair_descent_foothold"].params.update(
    support_slip_steps=0, rear_step_scale=0.2
)
apply_variant(cfg.env, group)
agent = cfg.agent
agent.seed = 42
agent.max_iterations = 1000 if label=="H" else 3000
agent.save_interval = 100
agent.logger = "tensorboard"
agent.upload_model = False
agent.resume = True
agent.load_run = "2026-12-10_18-25-59_rough_stairs_rear_step_18k"
agent.load_checkpoint = "model_19900.pt"
agent.run_name = name
root = Path("logs/rsl_rl", agent.experiment_name).resolve()
ckpt = root / agent.load_run / agent.load_checkpoint
log = root / (os.environ["RUN_STAMP"] + "_" + name)
if sys.argv[2:] == ["check"]:
    assert ckpt.is_file() and not log.exists()
    print(label, cfg.env.scene.num_envs, agent.max_iterations, name, cfg.env.commands["twist"].descent_speed_mix, log)
else:
    assert torch.cuda.is_available()
    log.mkdir(exist_ok=False)
    (Path("logs/go2_server") / f"{label}.path").write_text(str(log)+"\n")
    run_train(task, cfg, log, ckpt, advance_resume_iteration=True)
    for step in range(20900, 19901+agent.max_iterations, 1000):
        checkpoint = log / f"model_{step}.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
