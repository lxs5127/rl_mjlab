"""Run the R rewards with the original 18k Rough curriculum and matched evaluation."""
import argparse
import csv
import os
from datetime import datetime
from pathlib import Path

import torch
import compare
from stair_variants import apply_variant
from train import TrainConfig, run_train

TASK = "Unitree-GO2-Rough"
ROOT = compare.original.parent.parent
FLAT = ROOT / "2026-12-09_14-39-44_rough_flat_2k" / "model_1999.pt"


def config(scratch):
    cfg = TrainConfig.from_task(TASK)
    cfg.env.scene.num_envs = 4096
    cfg.env.scene.terrain.terrain_generator.seed = None
    cfg.env.curriculum["command_vel"].params["max_forward_speed"] = 2.0
    cfg.env.commands["twist"].descent_speed_mix = False
    apply_variant(cfg.env, "R")
    agent = cfg.agent
    agent.seed = 42
    agent.max_iterations = 18000
    agent.save_interval = 100
    agent.logger = "tensorboard"
    agent.upload_model = False
    agent.run_name = "R18_scratch" if scratch else "R18_flat2k"
    agent.resume = not scratch
    if not scratch:
        flat = FLAT if FLAT.is_file() else ROOT / "flat" / FLAT.name
        if not flat.is_file():
            raise FileNotFoundError(f"Missing {FLAT} or {flat}")
        agent.load_run, agent.load_checkpoint = flat.parent.name, flat.name
        return cfg, flat
    return cfg, None


def evaluate(run, scratch):
    compare.out = run / "stairs_eval"
    compare.out.mkdir(exist_ok=True)
    models = [("base", compare.original)]
    r2000 = ROOT / "2026-12-13_21-10-03_server_R_impact_gait_4096_3k" / "model_21900.pt"
    if r2000.is_file():
        models.append(("R_2000", r2000))
    # Match the historical train.py resume convention (first iteration = 1999).
    steps = [6000, 10000, 14000, 16000, 17999] if scratch else [8000, 12000, 16000, 18000, 19900, 19998]
    models.extend((f"{run.name}_{i}", run / f"model_{i}.pt") for i in steps)
    compare.e.configure_torch_backends()
    with (compare.out / "results.csv").open("w", newline="") as f:
        writer = None
        for label, path in models:
            if not path.is_file():
                print("Skipping unavailable checkpoint", path)
                continue
            for speed in (0.8, 1.0, 0.4):
                cases = ([("up", h) for h in (10, 12, 15, 20)] if speed == 1.0
                         else [(d, h) for h in (15, 20) for d in ("up", "down")])
                for row in compare.evaluate(label, path, speed, cases, 30, "cuda:0", 12, edges=True):
                    row["checkpoint"] = path.name
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    f.flush()
                    print("RESULT", row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", action="store_true", help="Skip flat pretraining")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--eval-only", type=Path, metavar="RUN_DIR")
    args = parser.parse_args()
    if not compare.original.is_file():
        raise FileNotFoundError(compare.original)
    if args.eval_only:
        if not args.eval_only.is_dir():
            parser.error("Expected an existing R18 training directory")
        evaluate(args.eval_only, args.eval_only.name.endswith("_scratch"))
        return
    cfg, start = config(args.scratch)
    print("Start", start or "random", "envs", cfg.env.scene.num_envs,
          "iterations", cfg.agent.max_iterations, "speed cap",
          cfg.env.curriculum["command_vel"].params["max_forward_speed"],
          "gait scale", cfg.env.rewards["foot_gait"].params["stair_scale"],
          "impact threshold", cfg.env.rewards["stair_descent_foothold"].params["impact_threshold"])
    if args.check:
        return
    if not os.environ.get("CUDA_VISIBLE_DEVICES") or not torch.cuda.is_available():
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES=0 on a GPU host")
    run = ROOT / (datetime.now().strftime("%Y-%m-%d_%H-%M-%S_") + cfg.agent.run_name)
    run.mkdir(exist_ok=False)
    run_train(TASK, cfg, run, start)
    torch.cuda.empty_cache()
    evaluate(run, args.scratch)


if __name__ == "__main__":
    main()
